"""Rolling-origin fold plans keyed by issue time.

Training rows are selected by ``truth_known_at <= origin`` — NOT merely
``issue_time <= origin`` — because a row issued yesterday about tomorrow has
unknown truth today and must not be trained on. Test rows are the snapshots
issued in ``(origin, origin + step]``. Expanding and rolling windows are both
supported and reported side by side.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from grounded_weather_forecast.backtest.outcomes import BacktestDiagnostics
from grounded_weather_forecast.config import BacktestConfig
from grounded_weather_forecast.timeutil import local_day_start_utc

type WindowMode = Literal["expanding", "rolling"]

_HOURLY_TRUTH_DELAY = timedelta(hours=2)
_DAILY_TRUTH_DELAY = timedelta(hours=1)
# The station logs every ~61 s and the collector appends continuously; a
# minute of truth is knowable within its own sampling cadence plus ingest lag.
_MINUTELY_TRUTH_DELAY = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class Fold:
    origin: datetime
    train_rows: npt.NDArray[np.int64]
    test_rows: npt.NDArray[np.int64]


def select_origin(folds: list[Fold], origin: datetime | None) -> list[Fold]:
    """Keep a complete plan or select one unambiguous checkpoint from it."""
    if origin is None:
        return folds
    selected = [fold for fold in folds if fold.origin == origin]
    if len(selected) != 1:
        raise ValueError("expected a unique fold origin")
    return selected


def hourly_truth_known_at(frame: pl.DataFrame) -> pl.Series:
    """Interval truth for hour ``[H, H+1)`` is realized by H+1 (+1h ingest lag)."""
    return frame.select(
        (pl.col("valid_time") + _HOURLY_TRUTH_DELAY).alias("truth_known_at")
    )["truth_known_at"]


def score_truth_known_at(product: str, timezone: str) -> pl.Expr:
    """Availability cutoff for the canonical timestamps stored in score files."""
    valid = pl.col("valid_time")
    if product == "daily":
        local = valid.dt.convert_time_zone(timezone).dt.offset_by("1d")
        return (local + _DAILY_TRUTH_DELAY).dt.convert_time_zone("UTC")
    return valid + _HOURLY_TRUTH_DELAY


def minutely_truth_known_at(frame: pl.DataFrame) -> pl.Series:
    """Per-minute truth is realized almost immediately (+5 min ingest lag)."""
    return frame.select(
        (pl.col("valid_time") + _MINUTELY_TRUTH_DELAY).alias("truth_known_at")
    )["truth_known_at"]


def daily_truth_known_at(frame: pl.DataFrame, timezone: str) -> pl.Series:
    """Daily truth is realized when the local day ends (+1h ingest lag)."""
    dates: list[date] = frame["forecast_date"].to_list()
    known = [
        local_day_start_utc(day + timedelta(days=1), timezone) + _DAILY_TRUTH_DELAY
        for day in dates
    ]
    return pl.Series("truth_known_at", known, dtype=pl.Datetime("us", "UTC"))


_US_PER_DAY = 86_400_000_000


def holdout_fold(
    issue_time: pl.Series, truth_known_at: pl.Series, start: datetime
) -> Fold | None:
    """One holdout on an exact issue boundary with only resolved training truth."""
    if start.utcoffset() is None:
        raise ValueError("holdout start must be timezone-aware")
    train = ((issue_time < start) & (truth_known_at <= start)).fill_null(value=False)
    test = (issue_time >= start).fill_null(value=False)
    if not train.any() or not test.any():
        return None
    return Fold(
        start, np.flatnonzero(train.to_numpy()), np.flatnonzero(test.to_numpy())
    )


def fold_plans(
    issue_time: pl.Series,
    truth_known_at: pl.Series,
    backtest: BacktestConfig,
    window: WindowMode,
    *,
    diagnostics: BacktestDiagnostics | None = None,
) -> list[Fold]:
    """Build inspectable fold plans; may be empty if data is too short."""
    if issue_time.is_empty():
        return []
    if backtest.step_days <= 0:
        msg = f"step_days must be positive, got {backtest.step_days}"
        raise ValueError(msg)
    if backtest.initial_train_days <= 0 or backtest.rolling_window_days <= 0:
        msg = "initial_train_days and rolling_window_days must be positive"
        raise ValueError(msg)
    issues = issue_time.cast(pl.Int64).to_numpy()  # epoch microseconds, UTC
    known = truth_known_at.cast(pl.Int64).to_numpy()
    step_us = backtest.step_days * _US_PER_DAY
    rolling_us = backtest.rolling_window_days * _US_PER_DAY
    start_us = int(issues.min())
    end_us = int(issues.max())
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    folds: list[Fold] = []
    origin_us = start_us + backtest.initial_train_days * _US_PER_DAY
    if diagnostics is not None:
        diagnostics.history_too_short = origin_us >= end_us
    while origin_us < end_us:
        train_mask = known <= origin_us
        if window == "rolling":
            train_mask &= issues > origin_us - rolling_us
        test_mask = (issues > origin_us) & (issues <= origin_us + step_us)
        if train_mask.any() and test_mask.any():
            folds.append(
                Fold(
                    origin=epoch + timedelta(microseconds=origin_us),
                    train_rows=np.flatnonzero(train_mask).astype(np.int64),
                    test_rows=np.flatnonzero(test_mask).astype(np.int64),
                )
            )
        origin_us += step_us
    return folds
