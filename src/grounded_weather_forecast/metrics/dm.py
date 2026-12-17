"""Diebold-Mariano equal-predictive-accuracy test with the HLN correction.

Compares two aligned loss series (e.g. absolute errors of two methods on the
same cases). Uses a Bartlett-kernel HAC variance so multi-step forecast
horizons with serially correlated loss differentials are handled, and the
Harvey-Leybourne-Newbold small-sample correction with a Student-t reference.

The HAC bandwidth and the HLN horizon are separate inputs. The bandwidth
covers whatever autocorrelation the losses carry (``hac_lags``, e.g. a day
of weather regime), while HLN corrects only for the forecast horizon
``h``. Passing a 24-lag floor as ``h`` made HLN shrink every short-series
statistic toward zero (p near 1 at n <= 25 hourly).
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from grounded_weather_forecast.contracts import FloatArray

MIN_SAMPLES = 8


@dataclass(frozen=True, slots=True)
class DMResult:
    """``p_value`` is None when the sample is too short for its bandwidth."""

    statistic: float
    p_value: float | None
    n: int
    mean_loss_diff: float

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < 0.05


def _bartlett_hac_variance(diff: FloatArray, bandwidth: int) -> float:
    """Newey-West variance of the mean with ``bandwidth`` lags."""
    n = diff.shape[0]
    centered = diff - diff.mean()
    gamma0 = float(centered @ centered) / n
    variance = gamma0
    for lag in range(1, min(bandwidth, n - 1) + 1):
        gamma = float(centered[lag:] @ centered[:-lag]) / n
        weight = 1.0 - lag / (bandwidth + 1)
        variance += 2.0 * weight * gamma
    return max(variance, 0.0) / n


def _hln_factor(n: int, horizon_steps: int) -> float:
    h = horizon_steps
    adjusted = (n + 1 - 2 * h + h * (h - 1) / n) / n
    return float(np.sqrt(max(adjusted, 0.0)))


def diebold_mariano(
    loss_a: FloatArray,
    loss_b: FloatArray,
    horizon_steps: int = 1,
    *,
    hac_lags: int | None = None,
) -> DMResult:
    """Test H0: equal expected loss. Negative statistic favors method A.

    ``horizon_steps`` is the forecast horizon h. The HAC bandwidth is
    ``max(h - 1, hac_lags)``. With fewer than ``2 * (bandwidth + 1)``
    samples the variance cannot be estimated at that bandwidth, so the
    p-value is None rather than a number that only looks like evidence.
    """
    if loss_a.shape != loss_b.shape:
        msg = f"shape mismatch: {loss_a.shape} vs {loss_b.shape}"
        raise ValueError(msg)
    if horizon_steps < 1:
        msg = f"horizon_steps must be >= 1: {horizon_steps}"
        raise ValueError(msg)
    n = loss_a.shape[0]
    if n < MIN_SAMPLES:
        msg = f"need at least {MIN_SAMPLES} paired losses, got {n}"
        raise ValueError(msg)
    if horizon_steps >= n:
        msg = f"horizon_steps must be less than sample count {n}: {horizon_steps}"
        raise ValueError(msg)
    diff = loss_a - loss_b
    mean_diff = float(diff.mean())
    bandwidth = max(horizon_steps - 1, hac_lags or 0)
    if n < 2 * (bandwidth + 1):
        return DMResult(float("nan"), None, n, mean_diff)
    variance = _bartlett_hac_variance(diff, bandwidth)
    if variance == 0.0:
        statistic = 0.0 if mean_diff == 0.0 else float(np.sign(mean_diff) * np.inf)
        p_value = 1.0 if mean_diff == 0.0 else 0.0
        return DMResult(statistic, p_value, n, mean_diff)
    statistic = mean_diff / float(np.sqrt(variance)) * _hln_factor(n, horizon_steps)
    p_value = 2.0 * float(stats.t.sf(abs(statistic), df=n - 1))
    return DMResult(statistic, p_value, n, mean_diff)
