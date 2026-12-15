"""Calendar-day block bootstrap for verification statistics.

Forecasts issued hours apart share the same weather, so their errors are not
independent: one warm afternoon misses every issue that predicted it. The
honest unit of evidence is the local day, and neighbouring days are themselves
correlated through persistent weather. Resampling random-start circular blocks
of consecutive calendar days keeps that dependence inside each replicate.

Days with no data stay in the calendar, so a station outage is not silently
closed up into a run of adjacent days that never were adjacent.
"""

import math
from collections.abc import Sequence
from datetime import date

import numpy as np

BLOCK_DAYS = 3
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261214
INTERVAL_LEVEL = 0.90
_MIN_OBSERVED_DAYS = 2


def calendar_block_interval(
    days: Sequence[date],
    numerator: Sequence[float],
    denominator: Sequence[float] | None = None,
    *,
    block_days: int = BLOCK_DAYS,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = INTERVAL_LEVEL,
) -> tuple[float, float] | None:
    """Equal-tailed interval for a ratio of per-day sums.

    Each day contributes ``numerator[i]`` and ``denominator[i]``; repeated days
    are summed. A replicate's statistic is ``sum(numerator) / sum(denominator)``
    over its resampled days, which is a pooled rate when the denominator counts
    cases (coverage) and a mean of daily values when it is omitted (each
    observed day then weighs one). Returns ``None`` with fewer than two
    observed days or when a block spans the full calendar sample.
    """
    if len(days) != len(numerator) or (
        denominator is not None and len(denominator) != len(days)
    ):
        msg = "days, numerator and denominator must have equal lengths"
        raise ValueError(msg)
    if block_days < 1 or samples < 1 or not 0.0 < level < 1.0:
        msg = "block_days and samples must be positive and level in (0, 1)"
        raise ValueError(msg)
    weights = [1.0] * len(days) if denominator is None else list(denominator)
    observed = {day for day, weight in zip(days, weights, strict=True) if weight > 0}
    if len(observed) < _MIN_OBSERVED_DAYS:
        return None
    first = min(days)
    span = (max(days) - first).days + 1
    if span <= block_days:
        return None
    totals = np.zeros(span, dtype=np.float64)
    counts = np.zeros(span, dtype=np.float64)
    for day, value, weight in zip(days, numerator, weights, strict=True):
        index = (day - first).days
        totals[index] += value
        counts[index] += weight
    block = block_days
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, span, size=(samples, math.ceil(span / block)))
    indices = ((starts[:, :, None] + np.arange(block)) % span).reshape(samples, -1)[
        :, :span
    ]
    replicate_totals = totals[indices].sum(axis=1)
    replicate_counts = counts[indices].sum(axis=1)
    ratios = np.divide(
        replicate_totals,
        replicate_counts,
        out=np.full(samples, np.nan),
        where=replicate_counts > 0,
    )
    if not np.isfinite(ratios).any():
        return None
    tail = (1.0 - level) / 2.0
    lower, upper = np.nanquantile(ratios, [tail, 1.0 - tail])
    return float(lower), float(upper)
