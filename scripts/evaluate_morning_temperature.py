"""Compare archived Lake Arrowhead morning temperatures with causal baselines."""

import argparse
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from grounded_weather_forecast.clocks import aware_utc
from grounded_weather_forecast.config import Config, load_config
from grounded_weather_forecast.dataset.matrix import build_truth
from grounded_weather_forecast.dataset.truth import truth_minute_grid
from grounded_weather_forecast.health_policy import STATION_ANCHOR_MAX_AGE
from grounded_weather_forecast.leads import hourly_bucket_expr, minutely_bucket_expr
from grounded_weather_forecast.serve.history import load_history
from grounded_weather_forecast.storage import atomic_write_text

_PUBLISHED = re.compile(r"\bpublished (\S+) \((?:ready|degraded)\) as [0-9a-f]+\b")
_CLOCK = pl.Datetime("us", "UTC")
_KEYS = ["issued_at", "valid_time"]


class NoPublicPushesError(ValueError):
    """The input logs contain no successful Open Sun publication records."""


def _issues(history: Path, logs: Sequence[Path]) -> pl.DataFrame:
    published = set()
    for log in logs:
        with log.open(encoding="utf-8") as handle:
            for line in handle:
                if (match := _PUBLISHED.search(line)) and (
                    stamp := aware_utc(match[1])
                ):
                    published.add(stamp)
    if not published:
        raise NoPublicPushesError(
            "no successful Open Sun pushes found: supply the Open Sun publisher "
            "logs with --publish-log"
        )
    archive = history.parent / "served_forecasts"
    rows = []
    for stamp in sorted(published):
        name = stamp.isoformat().replace(":", "-").replace("+", "_")
        path = archive / f"{name}.json"
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            not isinstance(document, dict)
            or aware_utc(document.get("issued_at")) != stamp
        ):
            continue
        observation = aware_utc(document.get("observation_at"))
        anchor = (
            observation is not None
            and timedelta(0) <= stamp - observation < STATION_ANCHOR_MAX_AGE
            and not document.get("observation_source")
        )
        rows.append((stamp, anchor))
    return pl.DataFrame(
        rows, schema={"issued_at": _CLOCK, "station_anchor": pl.Boolean}, orient="row"
    )


def _matches(
    config: Config, logs: Sequence[Path], end: date, days: int
) -> pl.DataFrame:
    zone = config.station.timezone
    issues = _issues(config.predict.history_path, logs)
    minute, hourly, _ = build_truth(config)
    history = (
        load_history(config.predict.history_path)
        .filter(
            pl.col("variable") == "temp_c",
            pl.col("product").is_in(["hourly", "minutely"]),
            pl.col("y_pred").is_finite(),
            pl.col("issued_at") < pl.col("valid_time"),
        )
        .join(issues, on="issued_at")
    )
    local = pl.col("valid_time").dt.convert_time_zone(zone)
    lead_hours = (
        pl.col("valid_time") - pl.col("issued_at")
    ).dt.total_microseconds() / 3_600_000_000
    history = history.with_columns(
        local.dt.date().alias("day"),
        local.dt.hour().alias("hour"),
        pl.when(pl.col("product") == "minutely")
        .then(minutely_bucket_expr(lead_hours))
        .otherwise(hourly_bucket_expr(lead_hours))
        .alias("lead"),
    ).filter(
        pl.col("day").is_between(end - timedelta(days=2 * days), end, closed="left"),
        pl.col("hour").is_between(6, 11),
    )
    minute_truth = (
        truth_minute_grid(minute, ["temp_c"])
        .with_columns(
            pl.lit("minutely").alias("product"),
            pl.lit("inst").alias("truth_semantics"),
        )
        .rename({"temp_c": "observed"})
    )
    hourly_truth = pl.concat(
        [
            hourly.select(
                pl.col("valid_hour").alias("valid_time"),
                pl.col(f"t__temp_c__{semantics}").alias("observed"),
                pl.lit("hourly").alias("product"),
                pl.lit(semantics).alias("truth_semantics"),
            )
            for semantics in ("inst", "mean")
        ]
    )
    truth = pl.concat([minute_truth.select(hourly_truth.columns), hourly_truth])
    persistence = (
        minute.select(
            pl.col("ts").alias("observed_at"), pl.col("temp_c").alias("persistence")
        )
        .filter(pl.col("persistence").is_finite())
        .sort("observed_at")
    )
    return (
        history.join(truth, on=["product", "valid_time", "truth_semantics"])
        .filter(pl.col("observed").is_finite())
        .sort("issued_at")
        .join_asof(
            persistence,
            left_on="issued_at",
            right_on="observed_at",
            tolerance=STATION_ANCHOR_MAX_AGE,
        )
        .with_columns(
            pl.when(
                pl.col("issued_at") - pl.col("observed_at") < STATION_ANCHOR_MAX_AGE
            )
            .then(pl.col("persistence"))
            .alias("persistence")
        )
    )


def _provider_inputs(config: Config) -> pl.DataFrame:
    uri = f"{config.forecasts.db_path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as database:
        completion = pl.DataFrame(
            database.execute("SELECT id, completed_at FROM forecast_runs").fetchall(),
            schema={"run_id": pl.Int64, "completed_at": pl.String},
            orient="row",
        ).with_columns(
            pl.col("completed_at").str.to_datetime(time_zone="UTC", strict=False)
        )
    return (
        pl.scan_parquet(config.dataset.dir / "forecasts_long.parquet")
        .filter(pl.col("source_kind") == "live", pl.col("temp_c").is_finite())
        .select("source", "valid_time", "fetched_at", "temp_c", "run_id")
        .join(completion.lazy(), on="run_id")
        .drop_nulls(["completed_at", "fetched_at"])
        .with_columns(
            pl.max_horizontal("completed_at", "fetched_at").alias("available_at")
        )
        .select(
            "source",
            pl.col("valid_time").alias("provider_hour"),
            "available_at",
            "temp_c",
        )
        .sort("available_at")
        .collect()
    )


def _provider_predictions(matches: pl.DataFrame, inputs: pl.DataFrame) -> pl.DataFrame:
    hour = pl.col("valid_time").dt.truncate("1h")
    grid = (
        matches.select(_KEYS)
        .unique()
        .with_columns(
            hour.alias("lower"),
            pl.when(pl.col("valid_time") == hour)
            .then(hour)
            .otherwise(hour.dt.offset_by("1h"))
            .alias("upper"),
        )
    )
    requests = pl.concat(
        [
            grid.select("issued_at", pl.col(bound).alias("provider_hour"))
            for bound in ("lower", "upper")
        ]
    ).unique()
    available = (
        requests.join(inputs.select("source").unique(), how="cross")
        .sort("issued_at")
        .join_asof(
            inputs,
            left_on="issued_at",
            right_on="available_at",
            by=["source", "provider_hour"],
            check_sortedness=False,
        )
        .drop_nulls("temp_c")
    )
    lower = available.rename({"provider_hour": "lower", "temp_c": "low"}).drop(
        "available_at"
    )
    upper = available.rename({"provider_hour": "upper", "temp_c": "high"}).drop(
        "available_at"
    )
    return (
        grid.join(lower, on=["issued_at", "lower"])
        .join(upper, on=["issued_at", "upper", "source"])
        .with_columns(
            (
                pl.col("low")
                + (pl.col("high") - pl.col("low"))
                * (pl.col("valid_time") - pl.col("lower")).dt.total_seconds()
                / 3600
            ).alias("provider")
        )
        .select(*_KEYS, "source", "provider")
    )


def _metrics(
    rows: pl.DataFrame, comparisons: Sequence[str], total: int
) -> dict[str, object]:
    days = (
        rows.group_by("day")
        .agg(
            *[
                expression
                for model in comparisons
                for expression in (
                    (pl.col(model) - pl.col("observed"))
                    .mean()
                    .alias(f"{model}_bias_c"),
                    (pl.col(model) - pl.col("observed"))
                    .abs()
                    .mean()
                    .alias(f"{model}_mae_c"),
                )
            ]
        )
        .sort("day")
    )
    summary: dict[str, object] = {
        "mornings": days.height,
        "matched": rows.height,
        "eligible": total,
    }
    if days.is_empty():
        return summary
    summary.update(days.drop("day").mean().row(0, named=True))
    generator = np.random.default_rng(42)
    for model in comparisons[1:]:
        delta = (days["y_pred_mae_c"] - days[f"{model}_mae_c"]).to_numpy()
        if delta.size >= 2:
            draws = generator.choice(delta, size=(2000, delta.size), replace=True).mean(
                axis=1
            )
            summary[f"served_minus_{model}_mae_c_95"] = np.quantile(
                draws, [0.025, 0.975]
            ).tolist()
    return summary


def evaluate(
    config: Config, logs: Sequence[Path], end: date, days: int
) -> dict[str, object]:
    matches = _matches(config, logs, end, days)
    providers = _provider_predictions(matches, _provider_inputs(config))
    test_start = end - timedelta(days=days)
    results: dict[str, object] = {}
    for product in ("hourly", "minutely"):
        base = matches.filter(pl.col("product") == product)
        earlier = base.filter(pl.col("day") < test_start).join(providers, on=_KEYS)
        ranked = (
            earlier.group_by("source", "day")
            .agg((pl.col("provider") - pl.col("observed")).abs().mean().alias("error"))
            .group_by("source")
            .agg(pl.col("error").mean(), pl.len().alias("mornings"))
            .filter(pl.col("mornings") >= 5)
            .sort("error", "source")
        )
        source = ranked["source"][0] if ranked.height else None
        test = base.filter(pl.col("day") >= test_start)
        predictions = providers.filter(pl.col("source") == source).drop("source")
        test = test.join(predictions, on=_KEYS, how="left")
        comparisons = ("y_pred", "persistence", "provider")
        cohort = test.drop_nulls(comparisons)
        results[product] = {
            "provider_selected_on_earlier_mornings": source,
            "served": _metrics(test, ("y_pred",), test.height),
            "against_provider": _metrics(
                test.drop_nulls("provider"), ("y_pred", "provider"), test.height
            ),
            "against_persistence": _metrics(
                test.drop_nulls("persistence"),
                ("y_pred", "persistence"),
                test.height,
            ),
            "common_comparison": _metrics(cohort, comparisons, test.height),
            "by_hour_lead_and_anchor": [
                dict(zip(("hour", "lead", "station_anchor"), key, strict=True))
                | {
                    "served": _metrics(group, ("y_pred",), group.height),
                    "against_provider": _metrics(
                        group.drop_nulls("provider"),
                        ("y_pred", "provider"),
                        group.height,
                    ),
                    "against_persistence": _metrics(
                        group.drop_nulls("persistence"),
                        ("y_pred", "persistence"),
                        group.height,
                    ),
                }
                for key, group in test.group_by(
                    "hour", "lead", "station_anchor", maintain_order=True
                )
            ],
        }
    return {
        "start": test_start.isoformat(),
        "end_exclusive": end.isoformat(),
        "units": "degC",
        "products": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--publish-log", type=Path, required=True, action="append")
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    config = load_config(args.config)
    end = (
        args.end
        or datetime.now(UTC).astimezone(ZoneInfo(config.station.timezone)).date()
    )
    try:
        result = evaluate(config, args.publish_log, end, args.days)
    except (NoPublicPushesError,) as error:  # noqa: B013 -- actionable input error
        parser.error(str(error))
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        atomic_write_text(report + "\n", args.out)
    else:
        print(report)


if __name__ == "__main__":
    main()
