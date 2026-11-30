"""Would a calibrated neighbour stand-in have helped short-lead skill? (ADR 0006)

Run this once two or three weeks of station/neighbour overlap exist, before
turning on ``[neighbors].serve_surrogate``. It reads the live hourly matrix
(never writes under the dataset directory, never promotes) and backtests the
observation-reading methods on three evaluation-only variants of the issues
where a calibrated neighbour fill exists:

- ``station``: the matrix as built, the station reporting (the ceiling);
- ``surrogate``: ``obs__`` replaced by the neighbour fill serving would use,
  calibrated each day only from earlier overlap (causal);
- ``blind``: ``obs__`` nulled, what an outage serves without the flag.

Training is a single fold ending where the evaluation issues begin, so every
fit sees only the station's own readings, exactly as serving does. The report
is MAE per method, variable and lead bucket inside 6 h, with coverage.

    uv run python scripts/evaluate_surrogate.py --config config.toml [--out report.json]
"""

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from grounded_weather_forecast.backtest.engine import (
    BacktestRequest,
    run_backtest,
    variables_from_names,
)
from grounded_weather_forecast.config import Config, load_config
from grounded_weather_forecast.contracts import HOURLY_VARIABLES, TruthSemantics
from grounded_weather_forecast.dataset.matrix import matrix_path, obs_col
from grounded_weather_forecast.serve.surrogate import (
    SURROGATE_VARIABLES,
    calibrate,
    fill_with_offsets,
)

METHODS = (
    "persistence",
    "anchored_fitted_grounded",
    "anchored_fitted_ewma",
    "anchored_fitted_ewma_daily10",
    "raft_grounded",
    "seamless_regression",
    "gbm",
    "grounded_equal_weight",  # reads no observation: the floor every variant shares
)
SHORT_LEAD_HOURS = 6.0
_DAY = timedelta(days=1)


def _blinded(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(obs_col(variable))
        for variable in SURROGATE_VARIABLES
        if obs_col(variable) in rows.columns
    )


def surrogate_variants(
    matrix: pl.DataFrame,
    stations: tuple[str, ...],
    timezone_name: str,
    start: datetime,
) -> tuple[pl.DataFrame, pl.DataFrame, list[datetime]]:
    """(surrogate, blind, filled issue times) for issues on or after ``start``.

    Each day's offsets come only from issues before that day, so no fill
    uses a station reading from its own day or later.
    """
    history = matrix.filter(pl.col("issue_time") < start)
    surrogate, blind = [history], [history]
    filled: list[datetime] = []
    late = matrix.filter(pl.col("issue_time") >= start)
    days = late["issue_time"].dt.truncate("1d").unique().sort().to_list()
    for day in days:
        offsets = calibrate(
            matrix.filter(pl.col("issue_time") < day), stations, timezone_name
        )
        rows_today = late.filter(
            (pl.col("issue_time") >= day) & (pl.col("issue_time") < day + _DAY)
        )
        for (issue,), rows in sorted(
            rows_today.partition_by("issue_time", as_dict=True).items()
        ):
            blinded = _blinded(rows)
            blind.append(blinded)
            fill = fill_with_offsets(blinded, offsets, stations, timezone_name, issue)
            surrogate.append(fill.hourly if fill is not None else blinded)
            if fill is not None:
                filled.append(issue)
    return pl.concat(surrogate), pl.concat(blind), filled


def _single_fold(config: Config, matrix: pl.DataFrame, start: datetime) -> Config:
    """Train on everything before ``start`` and test everything after it."""
    first = matrix["issue_time"].min()
    last = matrix["issue_time"].max()
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        msg = "matrix has no issue times"
        raise ValueError(msg)
    train_days = max(1, math.ceil((start - first) / _DAY))
    test_days = max(1, math.ceil((last - start) / _DAY) + 1)
    return replace(
        config,
        backtest=replace(
            config.backtest, initial_train_days=train_days, step_days=test_days
        ),
    )


def _score(
    variant: pl.DataFrame, config: Config, filled: list[datetime], name: str
) -> pl.DataFrame:
    names = [spec.name for spec in HOURLY_VARIABLES if spec.name in SURROGATE_VARIABLES]
    request = BacktestRequest(
        variables=variables_from_names(names, HOURLY_VARIABLES),
        methods=METHODS,
        semantics=TruthSemantics.INSTANTANEOUS,
    )
    scores = run_backtest(variant, request, config)
    return (
        scores.filter(
            pl.col("issue_time").is_in(pl.Series(filled).implode()),
            pl.col("lead_hours") < SHORT_LEAD_HOURS,
            pl.col("y_true").is_not_null(),
        )
        .with_columns(pl.col("y_pred").fill_nan(None))
        .group_by("variable", "lead_bucket", "method_id")
        .agg(
            (pl.col("y_pred") - pl.col("y_true")).abs().mean().alias("mae"),
            pl.col("y_pred").is_not_null().mean().alias("coverage"),
            pl.len().alias("n"),
        )
        .with_columns(pl.lit(name).alias("variant"))
    )


def evaluate(config: Config, start: datetime | None) -> pl.DataFrame:
    stations = config.neighbors.stations
    if not stations:
        msg = "no [neighbors].stations configured"
        raise ValueError(msg)
    matrix = pl.read_parquet(matrix_path(config.dataset.dir, "hourly", "live"))
    if start is None:
        start = _first_overlap(matrix, stations) + timedelta(days=21)
    surrogate, blind, filled = surrogate_variants(
        matrix, stations, config.station.timezone, start
    )
    if not filled:
        msg = f"no calibrated neighbour fill on or after {start.isoformat()}"
        raise ValueError(msg)
    fold = _single_fold(config, matrix, start)
    return pl.concat(
        _score(frame, fold, filled, name)
        for name, frame in (
            ("station", matrix),
            ("surrogate", surrogate),
            ("blind", blind),
        )
    ).sort("variable", "lead_bucket", "method_id", "variant")


def _first_overlap(matrix: pl.DataFrame, stations: tuple[str, ...]) -> datetime:
    prefixes = tuple(f"nbr__{station}__" for station in stations)
    readings = [
        column
        for column in matrix.columns
        if column.startswith(prefixes) and not column.endswith("__age_min")
    ]
    if not readings:
        msg = "the live matrix has no nbr__ columns; rerun build-dataset"
        raise ValueError(msg)
    present = pl.any_horizontal(pl.col(column).is_not_null() for column in readings)
    first = matrix.filter(present)["issue_time"].min()
    if not isinstance(first, datetime):
        msg = "no neighbour reports in the live matrix yet; run ingest-neighbors"
        raise ValueError(msg)
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument(
        "--start",
        type=datetime.fromisoformat,
        default=None,
        help="first evaluated issue (UTC ISO 8601; default: 21 days after "
        "the first neighbour report, enough to calibrate every bin)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write JSON here")
    args = parser.parse_args(argv)
    try:
        report = evaluate(load_config(args.config), args.start)
    except (OSError, ValueError) as exc:
        print(f"surrogate evaluation unavailable: {exc}", file=sys.stderr)
        return 2
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(
            report.pivot(
                on="variant",
                index=["variable", "lead_bucket", "method_id"],
                values="mae",
            )
        )
    if args.out is not None:
        args.out.write_text(json.dumps(report.to_dicts(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
