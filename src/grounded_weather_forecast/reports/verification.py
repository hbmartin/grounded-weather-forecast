"""Self-verification: score what we actually served against what happened.

Joins the emitted-forecast history to the truth that arrived afterwards, so the
leaderboard's backtest estimate can be compared with realized live skill. A gap
between the two is the signal that the serving path has drifted from the
backtested one — the one failure a backtest can never catch by itself.

The served 90% band is scored here too, because it is what readers see: how
often the observation fell inside it, which side it missed on, and how wide it
was. Distinct valid times and local days are counted beside forecast pairs,
since consecutive issues predicting the same hour share that hour's weather.
"""

from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl

from grounded_weather_forecast.contracts import (
    DAILY_VARIABLES,
    HOURLY_VARIABLES,
    PROBABILITY_VARIABLES,
    TargetKind,
    TruthSemantics,
    hourly_variable,
    truth_col,
)
from grounded_weather_forecast.dataset.truth import truth_minute_grid
from grounded_weather_forecast.leads import (
    daily_bucket_expr,
    hourly_bucket_expr,
    minutely_bucket_expr,
)
from grounded_weather_forecast.metrics.deterministic import bias, mae, rmse
from grounded_weather_forecast.metrics.probabilistic import empirical_coverage
from grounded_weather_forecast.metrics.selection_loss import BRIER, MAE
from grounded_weather_forecast.serve.history import (
    collapse_repeated_rows,
    load_history,
    read_station_history,
    station_history,
)
from grounded_weather_forecast.serve.provenance import selection_truth_semantics

# A report's floor per release cohort. The live gate passes ``min_rows=1``
# instead: it pools cohorts first, and a release lives about a day, so a
# per-cohort floor would drop most long-lead evidence before pooling.
_MIN_SCORED = 5
# The published band: the 5th and 95th percentiles of each served row.
INTERVAL_LOWER_LEVEL = "0.05"
INTERVAL_UPPER_LEVEL = "0.95"
# A band around a probability is not a predictive interval for the 0/1
# outcome it is scored against, so probability variables are never banded.
_PROBABILITY_VARIABLES = tuple(
    sorted(
        {
            spec.name
            for spec in (*HOURLY_VARIABLES, *DAILY_VARIABLES)
            if spec.kind is TargetKind.PROBABILITY
        }
    )
)
_COHORT_COLUMNS = (
    "product",
    "variable",
    "truth_semantics",
    "method_id",
    "lead_bucket",
    "dataset_fingerprint",
    "release_id",
)
SCORED_SCHEMA: pl.Schema = pl.Schema(
    {
        "product": pl.String,
        "variable": pl.String,
        "truth_semantics": pl.String,
        "lead_bucket": pl.String,
        "method_id": pl.String,
        "dataset_fingerprint": pl.String,
        "release_id": pl.String,
        "serving_build": pl.String,
        "issued_at": pl.Datetime("us", "UTC"),
        "valid_time": pl.Datetime("us", "UTC"),
        "valid_day": pl.Date,
        "lead_hours": pl.Float64,
        "y_pred": pl.Float64,
        "y_true": pl.Float64,
        "q05": pl.Float64,
        "q95": pl.Float64,
    }
)
INTERVAL_SCHEMA: pl.Schema = pl.Schema(
    {
        "n_interval": pl.Int64,
        "n_interval_valid_times": pl.Int64,
        "n_interval_valid_days": pl.Int64,
        "coverage90": pl.Float64,
        "coverage90_time_weighted": pl.Float64,
        "below90": pl.Float64,
        "above90": pl.Float64,
        "width90_median": pl.Float64,
    }
)
_INTERVAL_COUNTS = tuple(
    name for name in INTERVAL_SCHEMA if name.startswith("n_interval")
)
_INTERVAL_RATES = tuple(
    name for name in INTERVAL_SCHEMA if name not in _INTERVAL_COUNTS
)
_VERIFICATION_SCHEMA: pl.Schema = pl.Schema(
    {
        "product": pl.String,
        "variable": pl.String,
        "truth_semantics": pl.String,
        "lead_bucket": pl.String,
        "method_id": pl.String,
        "dataset_fingerprint": pl.String,
        "release_id": pl.String,
        "latest_scored_issue_at": pl.Datetime("us", "UTC"),
        "n": pl.Int64,
        "live_mae": pl.Float64,
        "live_rmse": pl.Float64,
        "live_bias": pl.Float64,
        "n_valid_times": pl.Int64,
        "n_valid_days": pl.Int64,
        **INTERVAL_SCHEMA,
    }
)


def _truth_column(variable: str, semantics: str) -> str | None:
    try:
        truth_semantics = TruthSemantics(semantics)
    except ValueError:
        return None
    try:
        spec = hourly_variable(variable)
    except KeyError:
        return truth_col(variable)
    if spec.has_dual_semantics:
        return truth_col(variable, truth_semantics)
    return truth_col(variable)


def _scoped_history(
    history_path: Path,
    issued_after: datetime | None,
    issued_before: datetime | None,
    *,
    station_anchored_only: bool,
    history: pl.DataFrame | None = None,
) -> pl.DataFrame:
    def scope(frame: pl.DataFrame) -> pl.DataFrame:
        if issued_after is not None:
            frame = frame.filter(pl.col("issued_at") >= issued_after)
        if issued_before is not None:
            frame = frame.filter(pl.col("issued_at") <= issued_before)
        return frame

    if station_anchored_only:
        # Read here when not given, so a publish landing among the archive
        # reads is seen and the read repeats (2026-12-17 review).
        history = (
            read_station_history(history_path, scope)
            if history is None
            else station_history(scope(history), history_path)
        )
    else:
        history = collapse_repeated_rows(
            scope(load_history(history_path) if history is None else history)
        )
    return history.with_columns(
        pl.col("truth_semantics")
        .fill_null(TruthSemantics.INSTANTANEOUS.value)
        .alias("truth_semantics"),
        pl.when(pl.col("product") == "daily")
        .then(daily_bucket_expr(pl.col("lead_hours") / 24.0))
        .when(pl.col("product") == "minutely")
        .then(minutely_bucket_expr(pl.col("lead_hours")))
        .otherwise(hourly_bucket_expr(pl.col("lead_hours")))
        .alias("lead_bucket"),
    )


def _truth_for(
    product: str,
    variable: str,
    truth_semantics: str,
    truths: tuple[pl.DataFrame, pl.DataFrame | None, pl.DataFrame | None],
) -> tuple[pl.DataFrame, str, str] | None:
    """The truth frame, value column and join key for one served partition."""
    hourly, truth_minute, truth_daily = truths
    match product:
        case "minutely":
            column: str | None = variable
            truth = (
                truth_minute_grid(truth_minute, [variable])
                if truth_minute is not None and variable in truth_minute.columns
                else pl.DataFrame()
            )
            join_key = "valid_time"
        case "daily":
            truth = (
                truth_daily.rename({"date_local": "valid_date"})
                if truth_daily is not None
                else pl.DataFrame()
            )
            column = truth_col(variable)
            join_key = "valid_date"
        case _:
            truth = hourly
            column = _truth_column(variable, truth_semantics)
            join_key = "valid_time"
    if column is None or truth.is_empty() or column not in truth.columns:
        return None
    return truth, column, join_key


def _band_bound(level: str) -> pl.Expr:
    return (
        pl.col("quantiles_json")
        .str.json_path_match(f"$['{level}']")
        .cast(pl.Float64, strict=False)
    )


def _with_band_and_day(frame: pl.DataFrame, timezone: str | None) -> pl.DataFrame:
    """Attach the published 90% band and the local valid day.

    A band counts only when both bounds parse as finite numbers in order and
    the variable is not a probability; anything else (no grid, a grid without
    both levels, malformed JSON) is simply an unbanded row, scored for its
    point but not its interval.
    """
    lower, upper = _band_bound(INTERVAL_LOWER_LEVEL), _band_bound(INTERVAL_UPPER_LEVEL)
    usable = (
        lower.is_finite()
        & upper.is_finite()
        & (lower <= upper)
        & ~pl.col("variable").is_in(_PROBABILITY_VARIABLES)
    )
    valid = pl.col("valid_time")
    local_day = (
        valid.dt.convert_time_zone(timezone).dt.date()
        if timezone is not None
        else valid.dt.date()
    )
    return frame.with_columns(
        pl.when(usable).then(lower).alias("q05"),
        pl.when(usable).then(upper).alias("q95"),
        pl.when(pl.col("product") == "daily")
        .then(pl.coalesce(pl.col("valid_date"), local_day))
        .otherwise(local_day)
        .alias("valid_day"),
    )


def scored_history(
    history_path: Path,
    truth_hourly: pl.DataFrame,
    truth_minute: pl.DataFrame | None = None,
    truth_daily: pl.DataFrame | None = None,
    *,
    timezone: str | None = None,
    issued_after: datetime | None = None,
    issued_before: datetime | None = None,
    station_anchored_only: bool = False,
    history: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Every served row matched to its truth, with its band and local day.

    ``timezone`` sets the local calendar for ``valid_day``; daily rows keep
    their own local date. Without it, days are UTC dates.
    """
    history = _scoped_history(
        history_path,
        issued_after,
        issued_before,
        station_anchored_only=station_anchored_only,
        history=history,
    )
    if history.is_empty():
        return pl.DataFrame(schema=SCORED_SCHEMA)
    hourly = (
        truth_hourly.rename({"valid_hour": "valid_time"})
        if "valid_hour" in truth_hourly.columns
        else pl.DataFrame()
    )
    matched: list[pl.DataFrame] = []
    for key, group in history.partition_by(
        ["product", "variable", "truth_semantics"], as_dict=True
    ).items():
        product, variable, truth_semantics = (str(part) for part in key)
        source = _truth_for(
            product, variable, truth_semantics, (hourly, truth_minute, truth_daily)
        )
        if source is None:
            continue
        truth, column, join_key = source
        joined = (
            group.join(
                truth.select(join_key, pl.col(column).alias("y_true")),
                on=join_key,
                how="inner",
            )
            .drop_nulls(["y_true", "y_pred"])
            .with_columns(pl.col("y_true").cast(pl.Float64))
        )
        if not joined.is_empty():
            matched.append(joined)
    if not matched:
        return pl.DataFrame(schema=SCORED_SCHEMA)
    combined = pl.concat(matched, how="diagonal_relaxed")
    if "serving_build" not in combined.columns:
        combined = combined.with_columns(
            pl.lit(None, dtype=pl.String).alias("serving_build")
        )
    return (
        _with_band_and_day(combined, timezone)
        .select(SCORED_SCHEMA.names())
        .cast(SCORED_SCHEMA, strict=False)
    )


def interval_metrics(scored: pl.DataFrame) -> dict[str, float | int | None]:
    """Coverage, one-sided misses and width of the served 90% band.

    ``coverage90`` weighs every forecast pair once. ``coverage90_time_weighted``
    first averages within each valid time, so an hour predicted by many
    issues counts once. ``below90`` and ``above90`` are the shares of pairs
    whose observation fell under the 5th or over the 95th percentile.
    """
    banded = scored.filter(
        pl.col("q05").is_not_null()
        & pl.col("q95").is_not_null()
        & pl.col("y_true").is_finite()
    )
    if banded.is_empty():
        return dict.fromkeys(_INTERVAL_COUNTS, 0) | dict.fromkeys(_INTERVAL_RATES)
    y = banded["y_true"].to_numpy().astype(np.float64)
    lower = banded["q05"].to_numpy().astype(np.float64)
    upper = banded["q95"].to_numpy().astype(np.float64)
    per_time = (
        banded.with_columns(
            ((pl.col("y_true") >= pl.col("q05")) & (pl.col("y_true") <= pl.col("q95")))
            .cast(pl.Float64)
            .alias("_inside")
        )
        .group_by("valid_time")
        .agg(pl.col("_inside").mean())
    )
    return {
        "n_interval": banded.height,
        "n_interval_valid_times": banded["valid_time"].n_unique(),
        "n_interval_valid_days": banded["valid_day"].n_unique(),
        "coverage90": empirical_coverage(y, lower, upper),
        "coverage90_time_weighted": float(np.mean(per_time["_inside"].to_numpy())),
        "below90": float(np.mean(y < lower)),
        "above90": float(np.mean(y > upper)),
        "width90_median": float(np.median(upper - lower)),
    }


def _cohort_row(
    identity: tuple[object, ...], scored: pl.DataFrame
) -> dict[str, object]:
    product, variable, semantics, method_id, lead_bucket, dataset, release_id = identity
    pred = scored["y_pred"].to_numpy()
    y = scored["y_true"].to_numpy()
    return {
        "product": product,
        "variable": variable,
        "truth_semantics": semantics,
        "lead_bucket": str(lead_bucket),
        "method_id": str(method_id),
        "dataset_fingerprint": dataset,
        "release_id": release_id,
        "latest_scored_issue_at": scored["issued_at"].max(),
        "n": scored.height,
        "live_mae": mae(pred, y),
        "live_rmse": rmse(pred, y),
        "live_bias": bias(pred, y),
        "n_valid_times": scored["valid_time"].n_unique(),
        "n_valid_days": scored["valid_day"].n_unique(),
    } | interval_metrics(scored)


def verify_history(
    history_path: Path,
    truth_hourly: pl.DataFrame,
    truth_minute: pl.DataFrame | None = None,
    truth_daily: pl.DataFrame | None = None,
    *,
    timezone: str | None = None,
    issued_after: datetime | None = None,
    issued_before: datetime | None = None,
    station_anchored_only: bool = False,
    history: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Realized skill scoped to the exact served slice and release cohort.

    ``station_anchored_only`` drops documents whose observation came from a
    neighbour stand-in: they are reported, but never gate evidence (ADR 0006).
    ``history`` is a history the caller already read, so it is not read again.
    """
    scored = scored_history(
        history_path,
        truth_hourly,
        truth_minute,
        truth_daily,
        timezone=timezone,
        issued_after=issued_after,
        issued_before=issued_before,
        station_anchored_only=station_anchored_only,
        history=history,
    )
    return cohort_quality(scored)


def cohort_quality(
    scored: pl.DataFrame, *, min_rows: int = _MIN_SCORED
) -> pl.DataFrame:
    """Aggregate ``scored_history`` rows into release cohorts of ``min_rows`` or more."""
    rows = [
        _cohort_row(identity, cohort)
        for identity, cohort in scored.partition_by(
            list(_COHORT_COLUMNS), as_dict=True
        ).items()
        if cohort.height >= min_rows
    ]
    return pl.DataFrame(rows, schema=_VERIFICATION_SCHEMA).sort(
        "product", "variable", "truth_semantics", "lead_bucket", "live_mae"
    )


def _n_weighted(value: pl.Expr) -> pl.Expr:
    """``n``-weighted mean over the rows where ``value`` is present."""
    present = value.is_not_null() & pl.col("n").is_not_null()
    weight = pl.col("n").filter(present).sum()
    return pl.when(weight > 0).then(
        (value * pl.col("n")).filter(present).sum() / weight
    )


def compare_to_backtest(live: pl.DataFrame, board: pl.DataFrame) -> pl.DataFrame:
    """Live skill beside the backtest's expectation for the same method.

    ``metric`` names the slice's selection loss: ``mae``, or ``brier`` for a
    probability target. ``live_loss`` (live Brier is ``live_rmse`` squared)
    and ``backtest_loss`` are in it, and ``loss_gap`` is their difference: the
    comparison the live gate makes. The MAE columns stay for readers. An MAE
    slice's promise is its MAE, as in the gate, so a board from before the
    ``loss`` column still promises MAE slices and leaves a Brier slice
    without a promise.
    """
    if live.is_empty() or board.is_empty():
        return live
    identity = ["product", "variable", "lead_bucket", "method_id"]
    if "truth_semantics" in live.columns and "truth_semantics" in board.columns:
        identity.insert(2, "truth_semantics")
    promised = pl.col("loss") if "loss" in board.columns else pl.lit(None)
    expected = board.group_by(*identity).agg(
        _n_weighted(pl.col("mae")).alias("backtest_mae"),
        _n_weighted(_selection_promise(promised)).alias("backtest_loss"),
    )
    return _with_loss_gap(live.join(expected, on=identity, how="left"))


def _selection_promise(promised: pl.Expr) -> pl.Expr:
    """A slice's promise as the live gate reads it (``selection._backtest_loss``).

    Brier for a probability target, MAE otherwise. Preferring the recorded
    loss over MAE let a release with ``mae: null`` and a finite loss compare
    on the dashboard while the gate could not judge it (2026-12-17 review).
    """
    brier = pl.col("variable").is_in(sorted(PROBABILITY_VARIABLES))
    return pl.when(brier).then(promised).otherwise(pl.col("mae"))


def _with_loss_gap(compared: pl.DataFrame) -> pl.DataFrame:
    """Add the gate's comparison to rows that carry their promise."""
    brier = pl.col("variable").is_in(sorted(PROBABILITY_VARIABLES))
    metric = pl.when(brier).then(pl.lit(BRIER)).otherwise(pl.lit(MAE))
    live_loss = pl.when(brier).then(pl.col("live_rmse").pow(2)).otherwise("live_mae")
    return (
        compared.with_columns(
            metric.alias("metric"),
            (pl.col("live_mae") - pl.col("backtest_mae")).alias("mae_gap"),
            live_loss.cast(pl.Float64).alias("live_loss"),
        )
        .with_columns((pl.col("live_loss") - pl.col("backtest_loss")).alias("loss_gap"))
        .sort("product", "variable", "lead_bucket", "live_mae")
    )


_PROMISE_SCHEMA = pl.Schema(
    {
        "release_id": pl.String,
        "product": pl.String,
        "variable": pl.String,
        "lead_bucket": pl.String,
        "method_id": pl.String,
        "promised_semantics": pl.String,
        "mae": pl.Float64,
        "loss": pl.Float64,
    }
)


def _finite_or_none(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def release_promises(releases: Iterable[Mapping[str, object]]) -> pl.DataFrame:
    """Each release's recorded promise per slice and approved method."""
    rows = []
    for release in releases:
        release_id = release.get("release_id")
        selections = release.get("selections")
        if not isinstance(release_id, str) or not isinstance(selections, Mapping):
            continue
        for raw_key, selected in selections.items():
            parts = str(raw_key).split(".", maxsplit=2)
            if len(parts) != 3 or not isinstance(selected, Mapping):
                continue
            method_id = selected.get("method_id")
            if not isinstance(method_id, str):
                continue
            # A legacy release records the truth target only in its
            # evaluation context; the shared resolver reads it from there.
            semantics = selection_truth_semantics(
                release, cast("Mapping[str, object]", selected), parts[1]
            )
            rows.append(
                (
                    release_id,
                    *parts,
                    method_id,
                    semantics,
                    _finite_or_none(selected.get("mae")),
                    _finite_or_none(selected.get("loss")),
                )
            )
    return pl.DataFrame(rows, schema=_PROMISE_SCHEMA, orient="row").unique(
        ["release_id", "product", "variable", "lead_bucket", "method_id"], keep="first"
    )


def compare_to_release_promises(
    live: pl.DataFrame, releases: Iterable[Mapping[str, object]]
) -> pl.DataFrame:
    """Live cohorts beside the promise their own release recorded.

    A cohort is one release serving one slice, so its promise is that
    release's recorded loss for the method it served, not a blend of every
    board on disk, which mixed archived evaluations into the promise. A row
    whose method the release did not approve (a pin or a fallback), whose
    truth target differs from the approved one, or whose release recorded no
    truth target at all, has no promise.
    """
    if live.is_empty():
        return live
    keys = ["release_id", "product", "variable", "lead_bucket", "method_id"]
    promises = release_promises(releases).select(
        *keys,
        "promised_semantics",
        pl.col("mae").alias("backtest_mae"),
        _selection_promise(pl.col("loss")).alias("backtest_loss"),
    )
    matched = (
        (pl.col("promised_semantics") == pl.col("truth_semantics")).fill_null(
            value=False
        )
        if "truth_semantics" in live.columns
        else pl.lit(value=True)
    )
    compared = live.join(promises, on=keys, how="left").with_columns(
        pl.when(matched).then(pl.col(column)).alias(column)
        for column in ("backtest_mae", "backtest_loss")
    )
    return _with_loss_gap(compared.drop("promised_semantics"))
