"""Row instants as epoch microseconds, shared by time-ordered blenders.

Training rows carry ``issue_time`` and, in persisted matrices, the exact
``truth_known_at``. Hand-built contracts may omit it, so resolution falls back
to the valid instant (or the forecast date) plus a conservative delay.
"""

import numpy as np

from grounded_weather_forecast.contracts import ForecastMatrix

HOURLY_RESOLUTION_DELAY_US = 2 * 3_600_000_000
DAILY_RESOLUTION_DELAY_US = 25 * 3_600_000_000
US_PER_DAY = 86_400_000_000


def time_us(x: ForecastMatrix, column: str) -> np.ndarray | None:
    """A time feature as int64 microseconds, or ``None`` when absent."""
    if column not in x.features.columns:
        return None
    values = x.features[column].to_numpy()
    try:
        return values.astype("datetime64[us]").astype(np.int64)
    except (TypeError, ValueError):
        return np.asarray(
            [np.datetime64(value, "us").astype(np.int64) for value in values],
            dtype=np.int64,
        )


def resolution_us(x: ForecastMatrix, issue_us: np.ndarray) -> np.ndarray:
    """When each row's truth became known, as epoch microseconds."""
    if (known := time_us(x, "truth_known_at")) is not None:
        return known
    if (valid := time_us(x, "valid_time")) is not None:
        return valid + HOURLY_RESOLUTION_DELAY_US
    if (forecast_date := time_us(x, "forecast_date")) is not None:
        # Persisted daily matrices carry the exact timezone-aware value. This
        # conservative fallback supports manually constructed contracts.
        return forecast_date + DAILY_RESOLUTION_DELAY_US
    return issue_us + np.rint(x.lead_hours * 3_600_000_000).astype(np.int64)


def resolution_days(x: ForecastMatrix) -> np.ndarray:
    """The UTC day on which each row's truth became known."""
    issue = time_us(x, "issue_time")
    if issue is None:
        issue = np.zeros(x.n_rows, dtype=np.int64)
    return np.floor_divide(resolution_us(x, issue), US_PER_DAY)
