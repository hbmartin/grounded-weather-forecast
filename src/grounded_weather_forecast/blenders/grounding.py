"""Grounding: per-source correction toward the station, by variable x lead bucket.

Most providers repackage the same global models, so their *shared* bias cannot
be removed by any weighting scheme — only by correcting each source toward the
station. That correction is the single biggest win available here.

The correction is ``y ~ a + b*x``, but the slope is deliberately shrinkable,
and the default is a **bias-only** correction (``b = 1``). That default is not
timidity, it is a lesson from the data: an unconstrained least-squares slope
comes out well below 1 (regression dilution — a noisy predictor gets shrunk
toward the *training* mean). Inside the training distribution that lowers MSE,
but the moment the test period is seasonally different, "shrink toward the
training mean" injects a mean-dependent tilt and re-introduces exactly the bias
grounding exists to remove. A bias-only correction is equivariant to level
shifts and cannot do that. Set ``slope_shrinkage`` above zero to buy the slope
back once the training window is seasonally representative; the leaderboard
carries both variants so the data, not this docstring, decides.

Precipitation amounts are the exception. An intercept turns a dry consensus
into rain: per-source mean(y - x) at lead 0 was 2.2-5.9 mm on eight wet days,
and a 0.0 mm consensus served as 4.4 mm. Amounts get ``y ~ r*x`` through the
origin instead (``fit_ratio``), so zero stays zero.
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from grounded_weather_forecast.blenders.protocol import FittedBuckets, PerBucketFitter
from grounded_weather_forecast.blenders.row_time import time_us
from grounded_weather_forecast.contracts import (
    PRECIP_AMOUNTS,
    FloatArray,
    ForecastMatrix,
    SupervisedSlice,
)
from grounded_weather_forecast.leads import (
    HOURLY_BUCKETS,
    LeadBucket,
    buckets_for_product,
)

IDENTITY: tuple[float, float] = (0.0, 1.0)
BIAS_ONLY = 0.0
FREE_SLOPE = 1.0
_MIN_FIT_ROWS = 24
_MIN_VARIANCE = 1e-9
_MAX_ABS_SLOPE = 5.0
# Ratio grounding: the observed ratio of totals is shrunk toward 1 as if it
# had been joined by this many wet days at ratio 1. Wet days, not wet rows:
# one storm fills many rows, and its total is what the ratio leans on.
_RATIO_PRIOR_WET_DAYS = 10.0
_RATIO_BOUNDS = (0.25, 4.0)
_DAY_US = 86_400_000_000

type InterceptEstimator = Literal["mean", "median"]


def fit_affine(
    x: FloatArray,
    y: FloatArray,
    slope_shrinkage: float = BIAS_ONLY,
    intercept: InterceptEstimator = "mean",
    min_rows: int = _MIN_FIT_ROWS,
) -> tuple[float, float]:
    """Fit ``y ~ a + b*x`` with the slope shrunk toward the identity.

    ``slope_shrinkage`` interpolates between a pure bias correction (0, the
    default) and the unconstrained least-squares slope (1). The mean intercept
    is chosen so the correction passes through the training centroid, fully
    removing the training bias whatever the slope. The ``"median"`` intercept
    minimizes MAE — the metric the leaderboard promotes on — and only exists
    for bias-only grounding, where the residual ``y - x`` is well defined.
    ``min_rows`` is the identity-fallback threshold; callers whose thin fits
    are shrunk toward a global fit afterwards (the per-bucket blend) lower it
    so a thin bucket contributes a genuine local fit instead of the identity.
    """
    n = x.shape[0]
    if intercept == "median" and slope_shrinkage != BIAS_ONLY:
        msg = "median intercept requires bias-only grounding (slope_shrinkage == 0)"
        raise ValueError(msg)
    if n < min_rows:
        return IDENTITY
    if intercept == "median":
        return float(np.median(y - x)), 1.0
    x_mean, y_mean = float(x.mean()), float(y.mean())
    centered = x - x_mean
    sxx = float(centered @ centered)
    if sxx < _MIN_VARIANCE:
        return IDENTITY
    slope_ols = float(centered @ (y - y_mean)) / sxx
    if not np.isfinite(slope_ols) or abs(slope_ols) > _MAX_ABS_SLOPE:
        return IDENTITY
    slope = 1.0 + slope_shrinkage * (slope_ols - 1.0)
    return y_mean - slope * x_mean, slope


def _day_labels(x: ForecastMatrix) -> np.ndarray | None:
    """Each row's valid day: the UTC day of ``valid_time`` (hourly) or the
    ``forecast_date`` (daily), or ``None`` when the matrix carries neither."""
    if (valid := time_us(x, "valid_time")) is not None:
        return valid // _DAY_US
    if (dates := time_us(x, "forecast_date")) is not None:
        return dates // _DAY_US
    return None


def fit_ratio(
    x: FloatArray,
    y: FloatArray,
    days: np.ndarray | None = None,
    min_rows: int = _MIN_FIT_ROWS,
) -> tuple[float, float]:
    """Fit ``y ~ r*x`` through the origin for a zero-inflated amount.

    ``r`` is the ratio of totals, clipped to ``_RATIO_BOUNDS`` and shrunk
    toward 1 by ``d / (d + _RATIO_PRIOR_WET_DAYS)``, where ``d`` counts the
    distinct ``days`` with a wet forecast or observation (wet rows when no
    day labels exist). Returned as ``(0, r)`` so the affine machinery, and
    its bucket blend, keep the intercept at exactly zero.
    """
    if x.shape[0] < min_rows:
        return IDENTITY
    wet = (x > 0.0) | (y > 0.0)
    total_x, total_y = float(x.sum()), float(y.sum())
    if not wet.any() or total_x <= 0.0:
        return IDENTITY
    wet_days = np.unique(days[wet]).shape[0] if days is not None else int(wet.sum())
    ratio = float(np.clip(total_y / total_x, *_RATIO_BOUNDS))
    weight = wet_days / (wet_days + _RATIO_PRIOR_WET_DAYS)
    return 0.0, 1.0 + weight * (ratio - 1.0)


def _blend_affine(
    local: tuple[float, float],
    global_state: tuple[float, float],
    weight: float,
) -> tuple[float, float]:
    """Shrink a bucket's ``(intercept, slope)`` toward the global fit.

    Linear interpolation is sound here because the correction is linear in
    both coefficients: blending them equals blending the two corrections'
    outputs pointwise. This is what stops a thin bucket from serving its
    sampling noise as a constant bias.
    """
    local_intercept, local_slope = local
    global_intercept, global_slope = global_state
    return (
        weight * local_intercept + (1.0 - weight) * global_intercept,
        weight * local_slope + (1.0 - weight) * global_slope,
    )


@dataclass
class AffineGrounding:
    """Fitted per-source, per-lead-bucket corrections toward the station.

    Bucket fits are shrunk toward the global fit via the fitter's
    empirical-Bayes blend, so data-starved buckets stabilise smoothly instead
    of flipping between the global state and a barely-qualified local fit.
    """

    slope_shrinkage: float = BIAS_ONLY
    buckets: tuple[LeadBucket, ...] = HOURLY_BUCKETS
    intercept: InterceptEstimator = "mean"
    _by_source: dict[str, FittedBuckets[tuple[float, float]]] = field(
        default_factory=dict
    )
    _sources: tuple[str, ...] = ()

    def fit(self, train: SupervisedSlice) -> "AffineGrounding":
        self._sources = train.x.sources
        self.buckets = buckets_for_product(train.x.product)
        values, y = train.x.values, train.y
        amount = train.variable.name in PRECIP_AMOUNTS
        days = _day_labels(train.x) if amount else None
        for index, source in enumerate(self._sources):

            def fit_one(rows: np.ndarray, index: int = index) -> tuple[float, float]:
                available = rows[train.x.availability[rows, index]]
                # min_rows=1: the fitter's shrinkage blend, not an identity
                # cliff, is what guards thin buckets here.
                if amount:
                    return fit_ratio(
                        values[available, index],
                        y[available],
                        days[available] if days is not None else None,
                        min_rows=1,
                    )
                return fit_affine(
                    values[available, index],
                    y[available],
                    self.slope_shrinkage,
                    self.intercept,
                    min_rows=1,
                )

            fitter = PerBucketFitter[tuple[float, float]](
                buckets=self.buckets,
                fit_one=fit_one,
                min_rows=_MIN_FIT_ROWS,
                blend=_blend_affine,
            )
            self._by_source[source] = fitter.fit(train.x.lead_hours)
        return self

    def transform(self, x: ForecastMatrix) -> FloatArray:
        """Corrected forecast values; unknown sources pass through unchanged."""
        corrected = x.values.copy()
        for index, source in enumerate(x.sources):
            fitted = self._by_source.get(source)
            if fitted is None:
                continue

            def use(
                state: tuple[float, float], rows: np.ndarray, index: int = index
            ) -> None:
                intercept, slope = state
                corrected[rows, index] = intercept + slope * x.values[rows, index]

            fitted.apply(x.lead_hours, use)
        return corrected

    def to_state(self) -> dict[str, object]:
        """JSON-serializable coefficients for the artifact store."""
        return {
            source: {
                "global": list(fitted.global_state),
                "buckets": {
                    label: list(state) for label, state in fitted.states.items()
                },
            }
            for source, fitted in self._by_source.items()
        }
