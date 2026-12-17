"""Two-tier provider drift detection: consensus-fast, truth-slow.

A provider silently swapping its backend model is the event the online
experts exist for — and the trap is that truth-based detection lags by the
lead time (a 7-day forecast's error resolves a week late). So:

- **Fast tier** (issue time, no truth needed): each source's deviation from
  the cross-source consensus median. A backend swap is visible against the
  other providers within hours. Alarm on a robust z-score of the recent mean
  deviation against the source's own trailing baseline.
- **Slow tier** (truth-based confirmation): Page-Hinkley on the source's
  grounded-residual series — the sequential change detector that accumulates
  drift beyond a dead-band and alarms when the excursion exceeds lambda.
  Residuals are standardized by a floored robust scale first, and
  near-constant windows (zero-inflated precip in a dry month) are skipped
  with a ``skipped_degenerate`` note row instead of an alarm, so silence
  stays distinguishable from "checked and quiet".

Alarms are written to a report section and ``artifacts/drift.json``; state
resets and automated down-weighting stay manual until alarm precision has a
track record (fixed share already gives graceful re-entry either way).
"""

import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import cast
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import polars as pl

from grounded_weather_forecast.contracts import (
    FloatArray,
    TruthSemantics,
    VariableSpec,
    fx_col,
    truth_col,
)
from grounded_weather_forecast.dataset.truth_qc import quarantine_dates
from grounded_weather_forecast.health_policy import truth_qc_refresh_time
from grounded_weather_forecast.leads import hourly_bucket_expr

_FAST_WINDOW_DAYS = 3.0
_FAST_BASELINE_DAYS = 21.0
_FAST_Z = 6.0
_PH_DELTA = 0.1
_PH_LAMBDA_FLOOR = 25.0
_PH_LAMBDA_SCALE = 4.0  # a driftless walk's excursion range grows like sqrt(n)
# With the lambda floor at 25, no fewer than ~4 consecutive clipped samples
# can alarm — a lone monsoon burst cannot masquerade as a mean shift.
_PH_CLIP_SIGMA = 8.0
_MAD_TO_SIGMA = 1.4826  # sigma-equivalent MAD for a normal distribution
_SCALE_ABS_EPSILON = 1e-3  # metric milliunits: below any weather-scale signal
_SCALE_IQR_FRACTION = 0.1  # per-variable floor as a share of the window IQR
_DEGENERATE_NEAR_SHARE = 0.9  # residual share at the median that disables PH
_MIN_ROWS = 48
# A consensus needs a crowd in the row itself, not just in the schema: a lone
# finite forecast is its own median and reads as a zero deviation.
_MIN_CONSENSUS_SOURCES = 4

RESIDUAL_SKIPPED_TIER = "residual_skipped"
CONSENSUS_SKIPPED_TIER = "consensus_skipped"
COMMON_MODE_TIER = "common_mode"
# Per-source residual rows folded into a common-mode headline keep their
# data but leave the pageable-alert stream.
RESIDUAL_COMMON_TIER = "residual_common"
# A lone residual alarm under a latched station-drift verdict, with no
# truth-free evidence: an amber alarm, never a red page.
RESIDUAL_SUSPECT_TIER = "residual_suspect"
_COMMON_MODE_SHARE = 2.0 / 3.0
_MIN_COMMON_MODE_SOURCES = 3
# When truth is in doubt, a residual alarm stays pageable only if the source
# separated from every peer on forecasts alone, and by far more than the
# other sources did. Two peers is all a three-source wall has. Live
# 2026-12-16: weatherapi temp_c separated 6.3x and 8.8x the other sources'
# median in 1-3h and 12-24h; nothing else on temp_c, humidity_pct or
# wind_speed_ms exceeded 2.7x.
_MIN_PEERS = 2
_STANDOUT_RATIO = 3.0
# A neighbor verdict older than this is not cited as the cause of a wall.
_VERDICT_MAX_AGE = timedelta(days=2)
# The neighbor cross-check judges the station's temperature sensor. Only
# targets whose truth reads it inherit its suspicion: dew point is computed
# from station temperature, and sea-level pressure is reduced from station
# pressure with it (dataset/truth.py; +2 K moves it about -1.1 hPa at
# 1400 m). A wind or rain wall is judged on its own.
_STATION_TEMPERATURE_VARIABLES = frozenset(
    {"temp_c", "dew_point_c", "temp_max_c", "temp_min_c", "pressure_sea_hpa"}
)

# Peer evidence for a residual event is a change across the event: the pair
# needs at least this many shared issues during the event and as many in the
# event length just before it.
_MIN_EVENT_ROWS = 12
# The change Page-Hinkley scores must begin in the event, or no earlier than
# this share of the event length before its start (an early onset counts).
_EVENT_ONSET_TOLERANCE = 0.25
# The level before that change must be settled, not a transient: at least
# this share of the event length before the change lies within this many
# pair scales of its median.
_SETTLED_SHARE = 0.75
_SETTLED_SIGMA = 2.0
# The event's rows must also sit away from that local level, so a split that
# came and went before the event cannot count: by at least this many
# standard errors of the difference of the two medians, ...
_EVENT_LEVEL_SE = 3.0
# ... and never less than this many pair scales. Issues are autocorrelated,
# so the white-noise standard error is optimistic for a long event.
_EVENT_LEVEL_FLOOR_SIGMA = 0.25
# A median's standard error is sqrt(pi/2) times the mean's for normal data.
_MEDIAN_SE_FACTOR = math.sqrt(math.pi / 2)
# The finest step providers publish each variable in: a pair difference that
# never moves more than this is rounding, not separation, even in a bucket
# whose forecasts have no spread (a dry rain bucket has an IQR of 0).
_PAIR_RESOLUTION: Mapping[str, float] = MappingProxyType(
    {
        "temp_c": 0.1,
        "temp_max_c": 0.1,
        "temp_min_c": 0.1,
        "dew_point_c": 0.1,
        "humidity_pct": 1.0,
        "pressure_sea_hpa": 0.1,
        "wind_speed_ms": 0.1,
        "wind_gust_ms": 0.1,
        "precip_mm": 0.1,
        "precip_sum_mm": 0.1,
        "pop": 0.01,
    }
)
# Differences are sums of rounded floats: 20.1 - 20.0 is 0.10000000000000142.
# A change of one published step is still one step within this tolerance.
_RESOLUTION_RTOL = 1e-9
# Lead centring bins: collection snapshots fall on a 10-minute grid.
_LEAD_BINS_PER_HOUR = 6
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)

type IssueSpan = tuple[datetime, datetime]


@dataclass(frozen=True, slots=True)
class DriftAlarm:
    source: str
    lead_bucket: str
    tier: str  # "consensus" | "residual" | "residual_skipped"
    statistic: float
    detail: str
    # Issue times of the Page-Hinkley excursion's start and peak (residual tier).
    event: IssueSpan | None = None


def _ph_lambda(n: int) -> float:
    return max(_PH_LAMBDA_FLOOR, _PH_LAMBDA_SCALE * float(np.sqrt(n)))


@dataclass(frozen=True, slots=True)
class _Excursion:
    """The largest Page-Hinkley rise and where it happened."""

    size: float
    start: int  # index of the running minimum the rise started from
    end: int  # index of its peak


def _upward_excursion(values: FloatArray, delta: float) -> _Excursion:
    best = _Excursion(0.0, 0, 0)
    if values.shape[0] < 2:
        return best
    cumulative = 0.0
    minimum = 0.0
    minimum_at = 0
    running_mean = values[0]
    for index, value in enumerate(values[1:], start=1):
        running_mean += (value - running_mean) / (index + 1)
        cumulative += value - running_mean - delta
        if cumulative < minimum:
            minimum, minimum_at = cumulative, index
        if cumulative - minimum > best.size:
            best = _Excursion(float(cumulative - minimum), minimum_at, index)
    return best


def _upward_page_hinkley(
    values: FloatArray, delta: float = _PH_DELTA, lam: float | None = None
) -> tuple[bool, float]:
    if lam is None:
        lam = _ph_lambda(values.shape[0])
    excursion = _upward_excursion(values, delta)
    return excursion.size > lam, excursion.size


def _change_point(values: FloatArray) -> int:
    """Where a single mean shift most plausibly began (Hinkley 1970).

    The argmax of the absolute CUSUM of deviations from the series mean is
    the last index before the shift. Page-Hinkley's own running minimum is
    a poor estimate: before a change its sum is a walk drifting down by the
    dead-band, so the minimum can sit weeks early.
    """
    if values.shape[0] < 2:
        return 0
    cumulative = np.cumsum(values - values.mean())
    return int(np.argmax(np.abs(cumulative[:-1]))) + 1


def _page_hinkley_event(
    values: FloatArray, delta: float = _PH_DELTA, lam: float | None = None
) -> tuple[bool, _Excursion]:
    """Two-sided Page-Hinkley, with the event window of the larger direction.

    The window runs from the estimated start of the shift that produced the
    excursion (``_change_point`` up to the peak) to the peak itself.
    """
    if lam is None:
        lam = _ph_lambda(values.shape[0])
    upward = _upward_excursion(values, delta)
    downward = _upward_excursion(-values, delta)
    larger = upward if upward.size >= downward.size else downward
    start = _change_point(values[: larger.end + 1])
    return larger.size > lam, _Excursion(larger.size, start, larger.end)


def page_hinkley(
    values: FloatArray, delta: float = _PH_DELTA, lam: float | None = None
) -> tuple[bool, float]:
    """Two-sided sequential mean-shift detector.

    Values should be standardized (unit-scale residuals); ``delta`` is the
    dead-band. Running the upward statistic on both signs gives falling and
    rising provider bias equal treatment.
    """
    alarmed, excursion = _page_hinkley_event(values, delta, lam)
    return alarmed, excursion.size


@dataclass(frozen=True, slots=True)
class _ResidualScale:
    """Robust center/scale for one residual window, with degeneracy verdict."""

    center: float
    scale: float
    mad_sigma: float
    near_median_share: float

    @property
    def degenerate(self) -> bool:
        """Near-constant residuals cannot support a mean-shift statistic."""
        return (
            self.near_median_share > _DEGENERATE_NEAR_SHARE
            or self.mad_sigma < _SCALE_ABS_EPSILON
        )


def _residual_scale(residuals: FloatArray) -> _ResidualScale:
    """MAD scale with a floor: a fraction of the window IQR, then epsilon.

    The floor keeps a near-zero MAD (zero-inflated precip) from exploding
    standardized residuals; the IQR term makes the floor track each
    variable's own spread instead of a one-size absolute constant.
    """
    center = float(np.median(residuals))
    distances = np.abs(residuals - center)
    mad_sigma = float(np.median(distances)) * _MAD_TO_SIGMA
    quartiles = np.quantile(residuals, (0.25, 0.75))
    floor = max(
        _SCALE_IQR_FRACTION * float(quartiles[1] - quartiles[0]), _SCALE_ABS_EPSILON
    )
    return _ResidualScale(
        center=center,
        scale=max(mad_sigma, floor),
        mad_sigma=mad_sigma,
        near_median_share=float(np.mean(distances <= _SCALE_ABS_EPSILON)),
    )


def _with_lead_bucket(matrix: pl.DataFrame) -> pl.DataFrame:
    if "lead_bucket" in matrix.columns:
        return matrix
    return matrix.with_columns(
        hourly_bucket_expr(pl.col("lead_hours")).alias("lead_bucket")
    )


def _fast_deviations(
    matrix: pl.DataFrame, variable: VariableSpec
) -> pl.DataFrame | None:
    matrix = _with_lead_bucket(matrix)
    columns = [c for c in matrix.columns if c.startswith("fx__")]
    sources = sorted(
        {c.split("__")[1] for c in columns if c.endswith(f"__{variable.name}")}
    )
    if len(sources) < _MIN_CONSENSUS_SOURCES:
        return None
    frame = matrix.select(
        "issue_time",
        "lead_bucket",
        *(pl.col(fx_col(source, variable.name)).alias(source) for source in sources),
    )
    values = frame.select(sources).to_numpy().astype(np.float64)
    support = np.isfinite(values).sum(axis=1)
    consensus = _row_median(values)
    deviations = values - consensus[:, np.newaxis]
    deviations[support < _MIN_CONSENSUS_SOURCES] = np.nan
    # numpy turns a missing value into NaN, and a polars mean propagates NaN, so
    # one QC-rejected hour would erase a whole (issue, bucket) cell. Restore
    # missingness so a partly rejected source keeps its remaining deviations.
    return (
        pl.DataFrame(
            {
                "issue_time": frame["issue_time"],
                "lead_bucket": frame["lead_bucket"],
            }
            | {source: deviations[:, index] for index, source in enumerate(sources)}
        )
        .fill_nan(None)
        .group_by("issue_time", "lead_bucket")
        .agg(*(pl.col(source).mean() for source in sources))
        .sort("issue_time", "lead_bucket")
    )


def _row_median(values: FloatArray) -> FloatArray:
    """Median of the finite values in each row; NaN for a row with none."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=1)


def consensus_alarms(matrix: pl.DataFrame, variable: VariableSpec) -> list[DriftAlarm]:
    """Fast tier: recent deviation-from-consensus vs the trailing baseline."""
    deviations = _fast_deviations(matrix, variable)
    if deviations is None or deviations.height < _MIN_ROWS:
        return []
    alarms: list[DriftAlarm] = []
    sources = deviations.columns[2:]
    for bucket_key, bucket_frame in deviations.partition_by(
        "lead_bucket", as_dict=True
    ).items():
        lead_bucket = str(bucket_key[0])
        newest = bucket_frame["issue_time"].max()
        if not isinstance(newest, datetime):
            continue
        recent_edge = newest - timedelta(days=_FAST_WINDOW_DAYS)
        baseline_edge = recent_edge - timedelta(days=_FAST_BASELINE_DAYS)
        for source in sources:
            recent = (
                bucket_frame.filter(pl.col("issue_time") > recent_edge)[source]
                .drop_nulls()
                .to_numpy()
            )
            baseline = (
                bucket_frame.filter(
                    (pl.col("issue_time") <= recent_edge)
                    & (pl.col("issue_time") > baseline_edge)
                )[source]
                .drop_nulls()
                .to_numpy()
            )
            if recent.size < 4 or baseline.size < 24:
                continue
            # The floored robust scale the residual tier already uses: a raw
            # MAD on a near-constant deviation series (zero-inflated precip)
            # produced z-statistics in the tens of thousands for +0.01 mm
            # shifts (future-work #22a).
            robust = _residual_scale(baseline)
            if robust.degenerate:
                alarms.append(
                    _skipped_degenerate_row(
                        source,
                        lead_bucket,
                        baseline,
                        robust,
                        tier=CONSENSUS_SKIPPED_TIER,
                    )
                )
                continue
            center = robust.center
            scale = robust.scale
            z = (float(np.mean(recent)) - center) / (scale / np.sqrt(recent.size))
            if abs(z) > _FAST_Z:
                alarms.append(
                    DriftAlarm(
                        source=source,
                        lead_bucket=lead_bucket,
                        tier="consensus",
                        statistic=round(float(z), 2),
                        detail=(
                            f"recent {_FAST_WINDOW_DAYS:.0f}d deviation from consensus "
                            f"shifted {float(np.mean(recent)) - center:+.2f} "
                            f"{variable.unit} vs its "
                            f"{_FAST_BASELINE_DAYS:.0f}d baseline"
                        ),
                    ),
                )
    return alarms


def _skipped_degenerate_row(
    source: str,
    lead_bucket: str,
    residuals: FloatArray,
    robust: _ResidualScale,
    tier: str = RESIDUAL_SKIPPED_TIER,
) -> DriftAlarm:
    test_name = "Page-Hinkley" if tier == RESIDUAL_SKIPPED_TIER else "consensus z-test"
    return DriftAlarm(
        source=source,
        lead_bucket=lead_bucket,
        tier=tier,
        statistic=round(robust.near_median_share, 3),
        detail=(
            f"skipped_degenerate: {robust.near_median_share:.0%} of "
            f"{residuals.shape[0]} residuals within {_SCALE_ABS_EPSILON:g} of "
            f"the median (MAD-sigma {robust.mad_sigma:.3g}); {test_name} "
            "not run on a near-constant series"
        ),
    )


def _residual_row(
    source: str,
    lead_bucket: str,
    residuals: FloatArray,
    issue_times: list[datetime],
) -> DriftAlarm | None:
    """One report row for a bucket: alarm, skip note, or ``None`` when quiet."""
    robust = _residual_scale(residuals)
    if robust.degenerate:
        return _skipped_degenerate_row(source, lead_bucket, residuals, robust)
    standardized: FloatArray = np.clip(
        (residuals - robust.center) / robust.scale, -_PH_CLIP_SIGMA, _PH_CLIP_SIGMA
    )
    alarmed, excursion = _page_hinkley_event(standardized)
    if not alarmed:
        return None
    return DriftAlarm(
        source=source,
        lead_bucket=lead_bucket,
        tier="residual",
        statistic=round(excursion.size, 2),
        detail=(
            f"two-sided Page-Hinkley excursion {excursion.size:.1f} on "
            f"{residuals.shape[0]} issue-level residuals"
        ),
        event=(issue_times[excursion.start], issue_times[excursion.end]),
    )


def residual_alarms(
    matrix: pl.DataFrame,
    variable: VariableSpec,
    semantics: TruthSemantics = TruthSemantics.INSTANTANEOUS,
) -> list[DriftAlarm]:
    """Slow tier: Page-Hinkley on each source's robustly standardized residuals.

    Residuals are standardized by a floored MAD scale and winsorized at
    ``_PH_CLIP_SIGMA`` before accumulation; near-constant windows are
    reported as ``skipped_degenerate`` rows instead of being scored.
    """
    truth_column = (
        truth_col(variable.name, semantics)
        if variable.has_dual_semantics
        else truth_col(variable.name)
    )
    if truth_column not in matrix.columns:
        return []
    alarms: list[DriftAlarm] = []
    sources = sorted(
        {
            c.split("__")[1]
            for c in matrix.columns
            if c.startswith("fx__") and c.endswith(f"__{variable.name}")
        }
    )
    scored = (
        _with_lead_bucket(matrix)
        .drop_nulls(truth_column)
        .sort("issue_time", "valid_time")
    )
    for source in sources:
        column = fx_col(source, variable.name)
        if column not in scored.columns:
            continue
        issue_residuals = (
            scored.select(
                "issue_time",
                "lead_bucket",
                (pl.col(column) - pl.col(truth_column)).alias("residual"),
            )
            .drop_nulls("residual")
            .group_by("issue_time", "lead_bucket")
            .agg(pl.col("residual").mean())
            .sort("issue_time", "lead_bucket")
        )
        for bucket_key, bucket_frame in issue_residuals.partition_by(
            "lead_bucket", as_dict=True
        ).items():
            present = bucket_frame.drop_nulls("residual")
            residuals = present["residual"].to_numpy().astype(np.float64)
            if residuals.shape[0] < _MIN_ROWS:
                continue
            if (
                row := _residual_row(
                    source,
                    str(bucket_key[0]),
                    residuals,
                    present["issue_time"].to_list(),
                )
            ) is not None:
                alarms.append(row)
    return alarms


def _fresh_drift_verdict(
    truth_qc: Mapping[str, object] | None,
    newest_issue: datetime | None,
    now: datetime,
) -> Mapping[str, object] | None:
    """The neighbor verdict, only when dated and not older than the matrix allows.

    The refresh time is validated as the health check validates it
    (``health_policy.truth_qc_refresh_time``): an undated, unparseable or
    future-dated payload has no usable verdict, so it cannot downgrade a red.
    """
    if not isinstance(truth_qc, Mapping):
        return None
    block = truth_qc.get("drift_verdict")
    if not isinstance(block, Mapping):
        return None
    if (refresh := truth_qc_refresh_time(truth_qc, now)) is None:
        return None
    if newest_issue is not None and newest_issue - refresh.latest > _VERDICT_MAX_AGE:
        return None
    return cast(Mapping[str, object], block)


def _station_drift_latched(verdict: Mapping[str, object] | None) -> bool:
    return (
        verdict is not None
        and bool(verdict.get("latched"))
        and verdict.get("attribution") == "station_drift"
    )


def _common_mode_detail(
    verdict: Mapping[str, object] | None, variable_name: str
) -> str:
    """One interpretable line in place of a wall of per-source alarms."""
    if variable_name not in _STATION_TEMPERATURE_VARIABLES:
        return (
            "the neighbor cross-check covers station temperature (and what is "
            "derived from it) only, so it cannot attribute this wall: check "
            "this variable's station sensor and the providers"
        )
    if verdict is not None:
        if _station_drift_latched(verdict):
            return (
                "suspect station truth: the neighbor cross-check holds a "
                "latched station-drift verdict — do not trust these "
                "residual alarms as provider failures"
            )
        if verdict.get("attribution") == "regime":
            return (
                "regime event: the neighbor network shifted too — expect "
                "NWP to catch up and the alarms to clear"
            )
        if verdict.get("exceeded") is False:
            return (
                "neighbor cross-check is clean — a shared forecast-model "
                "regression or a local regime NWP misses; watch for "
                "reversion (regimes revert, drifts persist)"
            )
    return (
        "no current neighbor cross-check verdict available to arbitrate — run "
        "truth-qc for attribution"
    )


def _variable_sources(matrix: pl.DataFrame, variable_name: str) -> list[str]:
    return sorted(
        {
            column.split("__")[1]
            for column in matrix.columns
            if column.startswith("fx__") and column.endswith(f"__{variable_name}")
        }
    )


def _pair_differences(
    matrix: pl.DataFrame, variable_name: str, sources: list[str]
) -> pl.DataFrame:
    """Per issue and lead bucket, the mean lead-centred difference of each pair.

    Each pair's difference is first centred by its median at that lead, on
    the 10-minute snapshot grid, within its bucket, over the whole window. An
    offset that is stable within each 10-minute lead bin of a bucket then
    contributes nothing, and a bucket's mean does not move when one lead goes
    missing. A bin that straddles a bucket edge (57 and 63 minutes) is
    centred separately on each side, so one bucket's leads never set the
    other's centre. An offset that varies inside a bin (a steep lead curve)
    is only partly removed.
    """
    pairs = [f"{first}|{second}" for first, second in combinations(sources, 2)]
    return (
        _with_lead_bucket(matrix)
        .select(
            "issue_time",
            "lead_bucket",
            (pl.col("lead_hours") * _LEAD_BINS_PER_HOUR).round().alias("_lead"),
            *(
                (
                    pl.col(fx_col(first, variable_name))
                    - pl.col(fx_col(second, variable_name))
                ).alias(f"{first}|{second}")
                for first, second in combinations(sources, 2)
            ),
        )
        .fill_nan(None)
        .with_columns(
            pl.col(pair) - pl.col(pair).median().over("lead_bucket", "_lead")
            for pair in pairs
        )
        .group_by("issue_time", "lead_bucket")
        .agg(pl.col(pairs).mean())
        .sort("issue_time", "lead_bucket")
    )


def _forecast_spread(
    matrix: pl.DataFrame, variable_name: str, sources: list[str]
) -> dict[str, float]:
    """bucket -> a weather-scale floor: a share of the forecasts' IQR."""
    long = (
        _with_lead_bucket(matrix)
        .select("lead_bucket", *(fx_col(source, variable_name) for source in sources))
        .unpivot(index="lead_bucket")
        .filter(pl.col("value").is_finite())
    )
    spread = long.group_by("lead_bucket").agg(
        (pl.col("value").quantile(0.75) - pl.col("value").quantile(0.25)).alias("iqr")
    )
    return {
        str(bucket): _SCALE_IQR_FRACTION * float(iqr)
        for bucket, iqr in spread.iter_rows()
        if iqr is not None
    }


def _pair_scale(
    series: FloatArray, *, spread_floor: float, resolution: float
) -> float | None:
    """A pair's robust scale over its whole history; ``None`` if constant.

    A difference that never moves more than ``resolution`` (two sources
    serving the same model, or rounding) has no separation. A near-constant
    one, such as an identical baseline before a step, is scaled by at least
    ``spread_floor``, so the step counts and rounding blips do not.
    """
    if float(np.ptp(series)) <= resolution * (1 + _RESOLUTION_RTOL):
        return None
    robust = _residual_scale(series)
    scale = max(robust.scale, spread_floor) if robust.degenerate else robust.scale
    return max(scale, resolution)


def _standardized(values: FloatArray, scale: float) -> FloatArray:
    """``values`` about their own median, in ``scale`` units, clipped.

    Centring on the values being tested keeps clipping from hiding a change
    in a pair that already sits far from its usual level.
    """
    centred = (values - float(np.median(values))) / scale
    return np.clip(centred, -_PH_CLIP_SIGMA, _PH_CLIP_SIGMA)


def _scored_excursion(standardized: FloatArray) -> tuple[float, _Excursion]:
    """Page-Hinkley excursion over its own alarm threshold, and the excursion.

    Dividing by the threshold, which grows with the series length, keeps
    pairs with more shared issues from looking more separated.
    """
    _, excursion = _page_hinkley_event(standardized)
    return excursion.size / _ph_lambda(standardized.shape[0]), excursion


def _separation(standardized: FloatArray) -> float:
    return _scored_excursion(standardized)[0]


@dataclass(frozen=True, slots=True)
class _PairSeries:
    """One pair's shared issues in one bucket, prepared once for every event."""

    values: FloatArray
    issue_us: npt.NDArray[np.int64]
    scale: float | None  # None: a constant difference, never separated


def _pair_series(
    frame: pl.DataFrame, column: str, *, spread_floor: float, resolution: float
) -> _PairSeries | None:
    """The pair's rows in one bucket; ``None`` below ``_MIN_ROWS`` issues."""
    present = frame.select("issue_time", column).drop_nulls(column)
    if present.height < _MIN_ROWS:
        return None
    values = present[column].to_numpy().astype(np.float64)
    return _PairSeries(
        values=values,
        issue_us=present["issue_time"].dt.epoch("us").to_numpy(),
        scale=_pair_scale(values, spread_floor=spread_floor, resolution=resolution),
    )


def _epoch_us(moment: datetime) -> int:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return (aware - _EPOCH) // _MICROSECOND


@dataclass(frozen=True, slots=True)
class _EventWindow:
    """Row positions in a pair: baseline ``[baseline, event)``, event
    ``[event, stop)``; the event's start and its length, in microseconds."""

    baseline: int
    event: int
    stop: int
    start_us: int
    span_us: int


def _event_window(
    issue_us: npt.NDArray[np.int64], event: IssueSpan
) -> _EventWindow | None:
    """A pair's rows that measure one residual event; ``None`` if too few.

    The event's own rows, and the baseline: the pair's rows in the event
    length just before it, bounded in time so a forecast gap cannot reach
    back weeks. Each side needs at least ``_MIN_EVENT_ROWS``. The event's
    issues are inclusive at both ends, so twelve issues at one cadence span
    eleven steps; the length adds one step (the median spacing of the
    event's issues), and a baseline at the same cadence also holds twelve.
    """
    start, end = (_epoch_us(moment) for moment in event)
    first = int(np.searchsorted(issue_us, start, side="left"))
    stop = int(np.searchsorted(issue_us, end, side="right"))
    if stop - first < _MIN_EVENT_ROWS:
        return None
    step = int(np.median(np.diff(issue_us[first:stop])))
    span = end - start + step
    baseline = int(np.searchsorted(issue_us, start - span, side="left"))
    if first - baseline < _MIN_EVENT_ROWS:
        return None
    return _EventWindow(
        baseline=baseline, event=first, stop=stop, start_us=start, span_us=span
    )


def _carried_change(
    pair: _PairSeries, window: _EventWindow, change: int, scale: float
) -> bool:
    """Whether the change Page-Hinkley scored is the event's, and held.

    ``change`` is the row where the scored excursion began. It must lie in
    the event, or at most ``_EVENT_ONSET_TOLERANCE`` of the event's length
    before it: a change well before the event (a split that came and went)
    cannot corroborate it. A residual event's start is itself an estimate,
    so a change inside a long event still counts. The level just before the
    change, over one event length of the pair's history, must be settled
    (``_SETTLED_SHARE`` of its rows within ``_SETTLED_SIGMA`` scales of its
    median): the end of a transient is not a change from a level. The
    event's rows from the change on (at least ``_MIN_EVENT_ROWS``) must then
    sit away from that level by ``_EVENT_LEVEL_SE`` standard errors of the
    difference of the two medians, and at least ``_EVENT_LEVEL_FLOOR_SIGMA``.
    A change back to an older level at the event counts; a spike that came
    and went before it does not.
    """
    changed_at = int(pair.issue_us[change])
    if changed_at < window.start_us - _EVENT_ONSET_TOLERANCE * window.span_us:
        return False
    first = int(np.searchsorted(pair.issue_us, changed_at - window.span_us, "left"))
    before = pair.values[first:change]
    if before.shape[0] < _MIN_EVENT_ROWS:
        return False
    level = float(np.median(before))
    settled = float(np.mean(np.abs(before - level) <= _SETTLED_SIGMA * scale))
    if settled < _SETTLED_SHARE:
        return False
    during = pair.values[max(change, window.event) : window.stop]
    if during.shape[0] < _MIN_EVENT_ROWS:
        return False
    gap = abs(float(np.median(during)) - level)
    noise = _MEDIAN_SE_FACTOR * math.sqrt(1 / during.shape[0] + 1 / before.shape[0])
    return gap >= max(_EVENT_LEVEL_FLOOR_SIGMA, _EVENT_LEVEL_SE * noise) * scale


@dataclass(frozen=True, slots=True)
class _PairEvidence:
    """One pair's separation across a window, and whether the event carries it."""

    separation: float
    carried: bool


def _event_evidence(pair: _PairSeries, event: IssueSpan | None) -> _PairEvidence | None:
    """A pair's separation, as evidence for one residual event when given.

    The scale comes from the pair's whole history (at least ``_MIN_ROWS``
    shared issues); the tested rows are centred on their own median. For an
    event, the separation is the change across the event's window, and it is
    *carried* only if that same change began at the event and moved the pair
    off a settled level (``_carried_change``): a split that recovered
    before the event cannot corroborate it, nor can one the pair never
    forecast into (``None``), nor one that broke well before the window and
    stayed broken (no change across it).
    """
    if event is None:
        if pair.scale is None:
            return _PairEvidence(separation=0.0, carried=True)
        separation = _separation(_standardized(pair.values, pair.scale))
        return _PairEvidence(separation=separation, carried=True)
    if (window := _event_window(pair.issue_us, event)) is None:
        return None
    if pair.scale is None:
        return _PairEvidence(separation=0.0, carried=True)
    tested = pair.values[window.baseline : window.stop]
    separation, excursion = _scored_excursion(_standardized(tested, pair.scale))
    change = window.baseline + excursion.start
    return _PairEvidence(
        separation=separation,
        carried=_carried_change(pair, window, change, pair.scale),
    )


def _prepared_pairs(
    frame: pl.DataFrame,
    sources: list[str],
    *,
    spread_floor: float,
    resolution: float,
) -> dict[tuple[str, str], _PairSeries]:
    """Every comparable pair in one bucket, prepared once for all its events."""
    prepared: dict[tuple[str, str], _PairSeries] = {}
    for first, second in combinations(sources, 2):
        pair = _pair_series(
            frame,
            f"{first}|{second}",
            spread_floor=spread_floor,
            resolution=resolution,
        )
        if pair is not None:
            prepared[(first, second)] = pair
    return prepared


@dataclass(frozen=True, slots=True)
class _BucketSeparations:
    """source -> its weakest separation from any comparable peer in one bucket.

    ``window`` counts every pair's change across the window: it is the
    population a source is compared with, so it keeps the bucket's ordinary
    rate of separation. ``carried`` is a judged source's own evidence: a pair
    whose change the event's rows do not carry counts 0.
    """

    window: dict[str, float]
    carried: dict[str, float]


def _weakest_separations(
    prepared: Mapping[tuple[str, str], _PairSeries], event: IssueSpan | None
) -> _BucketSeparations:
    found: dict[str, list[_PairEvidence]] = {}
    for (first, second), pair in prepared.items():
        if (evidence := _event_evidence(pair, event)) is None:
            continue
        found.setdefault(first, []).append(evidence)
        found.setdefault(second, []).append(evidence)
    comparable = {
        source: values for source, values in found.items() if len(values) >= _MIN_PEERS
    }
    return _BucketSeparations(
        window={
            source: min(item.separation for item in values)
            for source, values in comparable.items()
        },
        carried={
            source: min(item.separation if item.carried else 0.0 for item in values)
            for source, values in comparable.items()
        },
    )


def _standout(
    source: str, separations: _BucketSeparations
) -> tuple[float, float] | None:
    """(separation, ratio) when ``source`` separated far more than its peers.

    The source's own value counts only the changes its event carries; the
    others' values are their plain window separations. The gate can only
    remove evidence: screening the population too would drop the typical
    separation to 0 and let any source that passes it stand out. The
    comparison needs a population: at least one other source with an
    observed separation. Only then may every other source at 0 make the
    ratio infinite.
    """
    if (value := separations.carried.get(source)) is None:
        return None
    others = [v for other, v in separations.window.items() if other != source]
    if not others:
        return None
    typical = float(np.median(others))
    ratio = value / typical if typical > 0.0 else float("inf")
    return (value, ratio) if value > 1.0 and ratio >= _STANDOUT_RATIO else None


def peer_standouts(
    matrix: pl.DataFrame,
    variable_name: str,
    events: Mapping[tuple[str, str], IssueSpan] | None = None,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Truth-free evidence that a source broke on its own.

    Returns (source, bucket) -> (separation, ratio). Page-Hinkley runs on the
    per-issue, lead-centred difference between each pair of sources over the
    issues both forecast, and a source's separation is its weakest pair's
    excursion over the alarm threshold. It stands out when that exceeds 1 (it
    separated from every comparable peer, at least ``_MIN_PEERS``) and
    ``_STANDOUT_RATIO`` times the median separation of the other sources in
    the bucket. A shift in the verifying station moves no difference; shared
    rows make issue counts and noise scales irrelevant; and the weakest pair
    keeps one broken source from making the peers it is compared with look
    separated too.

    With ``events`` (a residual alarm's issue span per source and bucket),
    only those keys are judged, each as evidence for its own event: a pair
    counts only for a change across the event's window that the event's rows
    still carry (``_event_evidence``). Each pair is prepared once per
    bucket, and alarms sharing a span share its separations.
    """
    sources = _variable_sources(matrix, variable_name)
    if len(sources) <= _MIN_PEERS:
        return {}
    spread = _forecast_spread(matrix, variable_name, sources)
    resolution = _PAIR_RESOLUTION.get(variable_name, _SCALE_ABS_EPSILON)
    standouts: dict[tuple[str, str], tuple[float, float]] = {}
    for bucket_key, frame in (
        _pair_differences(matrix, variable_name, sources)
        .partition_by("lead_bucket", as_dict=True)
        .items()
    ):
        bucket = str(bucket_key[0])
        judged: list[tuple[str, IssueSpan | None]] = (
            [(source, None) for source in sources]
            if events is None
            else [(s, span) for (s, b), span in events.items() if b == bucket]
        )
        if not judged:
            continue
        prepared = _prepared_pairs(
            frame,
            sources,
            spread_floor=spread.get(bucket, _SCALE_ABS_EPSILON),
            resolution=resolution,
        )
        by_span: dict[IssueSpan | None, _BucketSeparations] = {}
        for source, span in judged:
            if span not in by_span:
                by_span[span] = _weakest_separations(prepared, span)
            if (found := _standout(source, by_span[span])) is not None:
                standouts[(source, bucket)] = found
    return standouts


def _evidence_detail(
    row: dict[str, object],
    standout: tuple[float, float],
    verdict: Mapping[str, object] | None,
) -> str:
    separation, ratio = standout
    times = (
        "every other source separated less"
        if ratio == float("inf")
        else (f"{ratio:.1f}x the other sources in this bucket")
    )
    detail = (
        f"{row['detail']}; also separated from every peer on forecasts alone "
        f"(weakest pair at {separation:.1f}x its Page-Hinkley threshold, "
        f"{times}), so it broke on its own"
    )
    if _station_drift_latched(verdict):
        detail += (
            "; station truth is also suspect (latched station-drift verdict), "
            "so station error can overstate or mask the provider's own break "
            "in the residual size"
        )
    return detail


def _break_start(
    truth_qc: Mapping[str, object] | None, timezone: str
) -> datetime | None:
    """When the latched station break began, at local midnight of its date.

    ``None`` when the verdict names no usable break window: a latch then
    covers every alarm, as before break dates were read.
    """
    if not isinstance(truth_qc, Mapping) or not (dates := quarantine_dates(truth_qc)):
        return None
    return datetime.combine(dates[0], time(), tzinfo=ZoneInfo(timezone))


def _verified_until(matrix: pl.DataFrame, row: Mapping[str, object]) -> datetime | None:
    """The latest valid time verifying a residual alarm's event, if known."""
    event = row.get("event")
    if event is None or "valid_time" not in matrix.columns:
        return None
    start, end = cast(IssueSpan, event)
    latest = (
        _with_lead_bucket(matrix.select("issue_time", "lead_hours", "valid_time"))
        .filter(
            pl.col("issue_time").is_between(start, end)
            & (pl.col("lead_bucket") == str(row["lead_bucket"]))
        )["valid_time"]
        .max()
    )
    return latest if isinstance(latest, datetime) else None


def _latch_covers(
    matrix: pl.DataFrame, row: Mapping[str, object], break_start: datetime | None
) -> bool:
    """Whether a station break can explain this alarm's residuals.

    Truth is quarantined from the break date (``quarantine_dates``). An alarm
    whose verifying observations all precede it was verified against good
    truth, so the latch says nothing about it.
    """
    if break_start is None:
        return True
    verified = _verified_until(matrix, row)
    return verified is None or verified >= break_start


def _judge_residuals(
    rows: list[dict[str, object]],
    standouts: Mapping[tuple[str, str], tuple[float, float]],
    verdict: Mapping[str, object] | None,
    *,
    common: bool,
    covered: frozenset[tuple[str, str]],
) -> None:
    """Keep a residual alarm pageable only with truth-free peer evidence.

    ``covered`` names the (source, bucket) alarms a latched station break
    can explain; outside a wall, an alarm it cannot explain stays red.
    """
    for row in rows:
        key = (str(row["source"]), str(row["lead_bucket"]))
        if (standout := standouts.get(key)) is not None:
            row["detail"] = _evidence_detail(
                row, standout, verdict if key in covered else None
            )
        elif common:
            row["tier"] = RESIDUAL_COMMON_TIER
        elif key in covered:
            row["tier"] = RESIDUAL_SUSPECT_TIER
            row["detail"] = (
                f"{row['detail']}; station truth is suspect (latched "
                "station-drift verdict) and the source did not stand out from "
                "its peers: check the station before the provider"
            )


def _collapse_common_mode(
    rows: list[dict[str, object]],
    matrix: pl.DataFrame,
    truth_qc: Mapping[str, object] | None,
    now: datetime,
    timezone: str = "UTC",
) -> list[dict[str, object]]:
    """Ask residual alarms for truth-free evidence when truth is in doubt.

    Truth is in doubt when most sources alarm on one variable at once (a
    common-mode wall), or when a fresh neighbor verdict says the station
    drifted. The residuals alone cannot then say which source broke, so a
    residual alarm stays pageable (red) only with evidence from
    ``peer_standouts`` in the same lead bucket. Without it, a wall row
    folds into one attributed headline per variable (future-work #24's
    cross-method invariant) and a lone alarm under a station verdict drops
    to the amber ``residual_suspect`` tier, if its verifying observations
    reach the verdict's break date (``timezone`` is the station's).
    """
    newest = matrix["issue_time"].max() if "issue_time" in matrix.columns else None
    verdict = _fresh_drift_verdict(
        truth_qc, newest if isinstance(newest, datetime) else None, now
    )
    break_start = _break_start(truth_qc, timezone) if verdict is not None else None
    by_variable: dict[str, set[str]] = {}
    for row in rows:
        if row["tier"] == "residual":
            by_variable.setdefault(str(row["variable"]), set()).add(str(row["source"]))
    collapsed = list(rows)
    for variable_name, alarmed in sorted(by_variable.items()):
        n_sources = len(_variable_sources(matrix, variable_name))
        common = (
            n_sources >= _MIN_COMMON_MODE_SOURCES
            and len(alarmed) / n_sources >= _COMMON_MODE_SHARE
        )
        scoped = verdict if variable_name in _STATION_TEMPERATURE_VARIABLES else None
        if not (common or _station_drift_latched(scoped)):
            continue
        alarmed_rows = [
            row
            for row in collapsed
            if row["variable"] == variable_name and row["tier"] == "residual"
        ]
        events = {
            (str(row["source"]), str(row["lead_bucket"])): cast(IssueSpan, row["event"])
            for row in alarmed_rows
            if row.get("event") is not None
        }
        latched = _station_drift_latched(scoped)
        _judge_residuals(
            alarmed_rows,
            peer_standouts(matrix, variable_name, events),
            scoped,
            common=common,
            covered=frozenset(
                (str(row["source"]), str(row["lead_bucket"]))
                for row in alarmed_rows
                if latched and _latch_covers(matrix, row, break_start)
            ),
        )
        if not common:
            continue
        collapsed.insert(
            0,
            {
                "variable": variable_name,
                "source": "(common)",
                "lead_bucket": "(all)",
                "tier": COMMON_MODE_TIER,
                "statistic": float(len(alarmed)),
                "detail": (
                    f"{len(alarmed)}/{n_sources} sources threw residual "
                    f"alarms together; {_common_mode_detail(verdict, variable_name)}"
                ),
            },
        )
    return collapsed


def drift_report(
    matrix: pl.DataFrame,
    variables: tuple[VariableSpec, ...],
    truth_qc: Mapping[str, object] | None = None,
    *,
    now: datetime | None = None,
    timezone: str = "UTC",
) -> pl.DataFrame:
    """All alarms and skip notes across both tiers, one row each.

    Empty only when every evaluated bucket ran and stayed quiet — degenerate
    buckets still produce a ``residual_skipped`` row, so an operator can tell
    "checked but unscoreable" apart from silence. When most sources alarm on
    one variable simultaneously the per-source rows collapse into a single
    ``common_mode`` headline attributed by the truth-QC neighbor verdict.
    """
    rows: list[dict[str, object]] = [
        {
            "variable": variable.name,
            "source": alarm.source,
            "lead_bucket": alarm.lead_bucket,
            "tier": alarm.tier,
            "statistic": alarm.statistic,
            "detail": alarm.detail,
            "event": alarm.event,
        }
        for variable in variables
        for alarm in (
            *consensus_alarms(matrix, variable),
            *residual_alarms(matrix, variable),
        )
    ]
    rows = _collapse_common_mode(
        rows, matrix, truth_qc, now or datetime.now(UTC), timezone
    )
    return pl.DataFrame(
        [{key: value for key, value in row.items() if key != "event"} for row in rows],
        schema={
            "variable": pl.String,
            "source": pl.String,
            "lead_bucket": pl.String,
            "tier": pl.String,
            "statistic": pl.Float64,
            "detail": pl.String,
        },
    )


def write_drift_artifact(alarms: pl.DataFrame, path: Path) -> None:
    """Write alarm rows under ``alarms`` and skip notes under ``notes``.

    The split keeps ``skipped_degenerate`` rows out of the alert pipeline
    (every ``alarms`` entry becomes a pageable alert) while the dashboard —
    which treats absence as failure — still sees that the tier was checked.
    """
    is_note = pl.col("tier").is_in(
        [RESIDUAL_SKIPPED_TIER, CONSENSUS_SKIPPED_TIER, RESIDUAL_COMMON_TIER]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "alarms": alarms.filter(~is_note).to_dicts(),
                "notes": alarms.filter(is_note).to_dicts(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
