"""Would a calibrated neighbour stand-in have helped short-lead skill? (ADR 0006)

Run this once two or three weeks of station/neighbour overlap exist, before
turning on ``[neighbors].serve_surrogate``. It reads the live hourly matrix
(never writes under the dataset directory, never promotes) and backtests the
observation-reading methods on three evaluation-only variants of an outage:

- ``station``: the matrix as built, the station reporting (the ceiling);
- ``surrogate``: ``obs__`` replaced by the neighbour fill serving would use,
  calibrated from overlap available before the outage;
- ``blind``: ``obs__`` nulled, what an outage serves without the flag.

Training is a single fold ending where the evaluation issues begin, so every
fit sees the same station history. The report shows paired MAE per method,
variable and lead bucket inside 6 h, with coverage over the outage.

    uv run python scripts/evaluate_surrogate.py --config config.toml [--out report.json]
"""

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from grounded_weather_forecast.backtest.engine import (
    BacktestRequest,
    run_backtest,
    variables_from_names,
)
from grounded_weather_forecast.backtest.splits import (
    holdout_fold,
    hourly_truth_known_at,
)
from grounded_weather_forecast.blenders import available_methods
from grounded_weather_forecast.config import Config, load_config
from grounded_weather_forecast.contracts import HOURLY_VARIABLES, TruthSemantics
from grounded_weather_forecast.dataset.matrix import matrix_path, obs_col
from grounded_weather_forecast.dataset.neighbor_obs import nbr_col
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
_CASE = ["issue_time", "valid_time", "variable", "method_id", "lead_bucket"]


def _blinded(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(
        pl.lit(None, dtype=dtype).alias(column)
        for column, dtype in rows.schema.items()
        if column.startswith("obs__")
    )


def surrogate_variants(
    matrix: pl.DataFrame,
    stations: tuple[str, ...],
    timezone_name: str,
    start: datetime,
) -> tuple[pl.DataFrame, pl.DataFrame, list[datetime]]:
    """Build outage variants using offsets frozen at the holdout boundary."""
    history = matrix.filter(pl.col("issue_time") < start)
    fold = holdout_fold(matrix["issue_time"], hourly_truth_known_at(matrix), start)
    if fold is None:
        raise ValueError("evaluation needs resolved training rows and outage issues")
    offsets = calibrate(matrix[fold.train_rows], stations, timezone_name)
    surrogate = [history]
    filled: list[datetime] = []
    blind = _blinded(matrix[fold.test_rows])
    for (issue,), rows in blind.group_by("issue_time", maintain_order=True):
        fill = fill_with_offsets(rows, offsets, stations, timezone_name, issue)
        surrogate.append(fill.hourly if fill is not None else rows)
        if fill is not None:
            filled.append(issue)
    return pl.concat(surrogate), pl.concat([history, blind]), filled


def _score(variant: pl.DataFrame, config: Config, start: datetime) -> pl.DataFrame:
    names = [spec.name for spec in HOURLY_VARIABLES if spec.name in SURROGATE_VARIABLES]
    request = BacktestRequest(
        variables=variables_from_names(names, HOURLY_VARIABLES),
        methods=tuple(method for method in METHODS if method in available_methods()),
        semantics=TruthSemantics.INSTANTANEOUS,
        holdout_start=start,
    )
    scores = run_backtest(variant, request, config)
    return scores.filter(
        pl.col("lead_hours") < SHORT_LEAD_HOURS, pl.col("y_true").is_finite()
    ).select(
        *_CASE,
        pl.when(pl.col("y_pred").is_finite())
        .then((pl.col("y_pred") - pl.col("y_true")).abs())
        .alias("abs_error"),
    )


def _paired(
    surrogate: pl.DataFrame, reference: pl.DataFrame, name: str
) -> pl.DataFrame:
    joined = surrogate.rename({"abs_error": "surrogate_error"}).join(
        reference.rename({"abs_error": "reference_error"}),
        on=_CASE,
        how="full",
        coalesce=True,
        validate="1:1",
    )
    stand_in = pl.col("surrogate_error")
    baseline = pl.col("reference_error")
    paired = stand_in.is_not_null() & baseline.is_not_null()
    return (
        joined.group_by("variable", "lead_bucket", "method_id")
        .agg(
            pl.len().alias("eligible_n"),
            paired.sum().alias("paired_n"),
            stand_in.is_not_null().mean().alias("surrogate_coverage"),
            baseline.is_not_null().mean().alias("reference_coverage"),
            stand_in.filter(paired).mean().alias("surrogate_mae"),
            baseline.filter(paired).mean().alias("reference_mae"),
            (stand_in - baseline).mean().alias("mae_delta"),
        )
        .with_columns(pl.lit(name).alias("reference"))
    )


def _coverage_mean(series: pl.Series) -> float | None:
    mean = series.is_finite().fill_null(value=False).mean()
    return float(mean) if isinstance(mean, (int, float)) else None


def _fill_coverage(surrogate: pl.DataFrame, start: datetime) -> dict[str, float | None]:
    issues = surrogate.filter(
        pl.col("issue_time") >= start, pl.col("lead_hours") < SHORT_LEAD_HOURS
    ).unique(subset="issue_time")
    return {
        name: _coverage_mean(issues[obs_col(name)])
        if obs_col(name) in issues.columns
        else (0.0 if issues.height else None)
        for name in SURROGATE_VARIABLES
    }


def evaluate(config: Config, start: datetime | None) -> pl.DataFrame:
    stations = config.neighbors.stations
    if not stations:
        msg = "no [neighbors].stations configured"
        raise ValueError(msg)
    matrix = pl.read_parquet(
        matrix_path(config.dataset.dir, "hourly", "live"), glob=False
    )
    if start is None:
        start = _first_overlap(matrix, stations) + timedelta(days=21)
    elif start.utcoffset() is None:
        raise ValueError("--start must be a timezone-aware ISO timestamp")
    start = start.astimezone(UTC)
    surrogate, blind, filled = surrogate_variants(
        matrix, stations, config.station.timezone, start
    )
    if not filled:
        msg = f"no calibrated neighbour fill on or after {start.isoformat()}"
        raise ValueError(msg)
    stand_in = _score(surrogate, config, start)
    if stand_in.is_empty():
        raise ValueError("no resolved short-lead station truth in the holdout")
    return (
        pl.concat(
            _paired(stand_in, _score(frame, config, start), name)
            for name, frame in (("station", matrix), ("blind", blind))
        )
        .with_columns(
            pl.col("variable")
            .replace_strict(_fill_coverage(surrogate, start), return_dtype=pl.Float64)
            .alias("fill_coverage")
        )
        .sort("variable", "lead_bucket", "method_id", "reference")
    )


def _first_overlap(matrix: pl.DataFrame, stations: tuple[str, ...]) -> datetime:
    neighbors = [
        (obs_col(variable), nbr_col(station, variable))
        for station in stations
        for variable in SURROGATE_VARIABLES
        if nbr_col(station, variable) in matrix.columns
    ]
    if not neighbors:
        msg = "the live matrix has no nbr__ columns; rerun build-dataset"
        raise ValueError(msg)
    pairs = [
        pl.col(station).is_finite() & pl.col(neighbor).is_finite()
        for station, neighbor in neighbors
        if station in matrix.columns
    ]
    first = (
        matrix.filter(pl.any_horizontal(pairs))["issue_time"].min() if pairs else None
    )
    if not isinstance(first, datetime):
        msg = "no station and neighbour overlap in the live matrix yet"
        raise ValueError(msg)
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument(
        "--start",
        type=datetime.fromisoformat,
        default=None,
        help="first evaluated issue (aware ISO 8601; default: 21 days after "
        "the first station and neighbour overlap)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write JSON here")
    args = parser.parse_args(argv)
    try:
        report = evaluate(load_config(args.config), args.start)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        print(f"surrogate evaluation unavailable: {exc}", file=sys.stderr)
        return 2
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220):
        print(report)
    if args.out is not None:
        args.out.write_text(json.dumps(report.to_dicts(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
