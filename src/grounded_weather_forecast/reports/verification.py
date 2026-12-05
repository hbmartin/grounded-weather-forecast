"""Self-verification: score what we actually served against what happened.

Joins the emitted-forecast history to the truth that arrived afterwards, so the
leaderboard's backtest estimate can be compared with realized live skill. A gap
between the two is the signal that the serving path has drifted from the
backtested one — the one failure a backtest can never catch by itself.
"""

from datetime import datetime
from pathlib import Path

import polars as pl

from grounded_weather_forecast.contracts import (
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
from grounded_weather_forecast.serve.history import load_history, station_history

_MIN_SCORED = 5
_IDENTITY_COLUMNS = (
    "method_id",
    "lead_bucket",
    "dataset_fingerprint",
    "release_id",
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


def verify_history(
    history_path: Path,
    truth_hourly: pl.DataFrame,
    truth_minute: pl.DataFrame | None = None,
    truth_daily: pl.DataFrame | None = None,
    *,
    issued_after: datetime | None = None,
    issued_before: datetime | None = None,
    station_anchored_only: bool = False,
) -> pl.DataFrame:
    """Realized skill scoped to the exact served slice and release cohort.

    ``station_anchored_only`` drops documents whose observation came from a
    neighbour stand-in: they are reported, but never gate evidence (ADR 0006).
    """
    history = load_history(history_path)
    if issued_after is not None:
        history = history.filter(pl.col("issued_at") >= issued_after)
    if issued_before is not None:
        history = history.filter(pl.col("issued_at") <= issued_before)
    if station_anchored_only:
        history = station_history(history, history_path)
    history = history.with_columns(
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
    if history.is_empty():
        return pl.DataFrame(schema=_VERIFICATION_SCHEMA)
    rows: list[dict[str, object]] = []
    hourly = (
        truth_hourly.rename({"valid_hour": "valid_time"})
        if "valid_hour" in truth_hourly.columns
        else pl.DataFrame()
    )
    for key, group in history.partition_by(
        ["product", "variable", "truth_semantics"], as_dict=True
    ).items():
        product, variable, truth_semantics = (str(part) for part in key)
        match product:
            case "minutely":
                column = variable
                truth = (
                    truth_minute_grid(truth_minute, [column])
                    if truth_minute is not None and column in truth_minute.columns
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
            continue
        joined = group.join(
            truth.select(join_key, column), on=join_key, how="inner"
        ).drop_nulls([column, "y_pred"])
        for identity, scored in joined.partition_by(
            list(_IDENTITY_COLUMNS), as_dict=True
        ).items():
            if scored.height < _MIN_SCORED:
                continue
            method_id, lead_bucket, dataset, release_id = identity
            pred = scored["y_pred"].to_numpy()
            y = scored[column].to_numpy()
            rows.append(
                {
                    "product": product,
                    "variable": variable,
                    "truth_semantics": truth_semantics,
                    "lead_bucket": str(lead_bucket),
                    "method_id": str(method_id),
                    "dataset_fingerprint": dataset,
                    "release_id": release_id,
                    "latest_scored_issue_at": scored["issued_at"].max(),
                    "n": scored.height,
                    "live_mae": mae(pred, y),
                    "live_rmse": rmse(pred, y),
                    "live_bias": bias(pred, y),
                }
            )
    return pl.DataFrame(rows, schema=_VERIFICATION_SCHEMA).sort(
        "product", "variable", "truth_semantics", "lead_bucket", "live_mae"
    )


def compare_to_backtest(live: pl.DataFrame, board: pl.DataFrame) -> pl.DataFrame:
    """Live MAE beside the backtest's expectation for the same method."""
    if live.is_empty() or board.is_empty():
        return live
    identity = ["product", "variable", "lead_bucket", "method_id"]
    if "truth_semantics" in live.columns and "truth_semantics" in board.columns:
        identity.insert(2, "truth_semantics")
    expected = (
        board.drop_nulls("mae")
        .group_by(*identity)
        .agg(
            ((pl.col("mae") * pl.col("n")).sum() / pl.col("n").sum()).alias(
                "backtest_mae"
            )
        )
    )
    return (
        live.join(
            expected,
            on=identity,
            how="left",
        )
        .with_columns((pl.col("live_mae") - pl.col("backtest_mae")).alias("mae_gap"))
        .sort("product", "variable", "lead_bucket", "live_mae")
    )
