"""Model Confidence Set: the honest replacement for argmin-MAE promotion.

Hansen, Lunde & Nason (2011): instead of crowning whichever method's sample
MAE is lowest — a winner's-curse machine on a 20+-method x 10-bucket grid —
compute the *set* of methods statistically indistinguishable from the best.
Thin data yields a large set, which is the correct answer: keep the
incumbent. Losses arrive already collapsed to one value per valid_time (the
same pseudo-replication fix the DM test uses), and the bootstrap resamples
moving blocks of that time series so serial dependence survives resampling.

This is the t-max variant with a moving-block bootstrap — the compact core
of the published procedure, not a wrapper around a heavyweight dependency.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from types import MappingProxyType
from typing import Final

import numpy as np
import polars as pl

from grounded_weather_forecast.contracts import FloatArray
from grounded_weather_forecast.metrics.selection_loss import point_loss

_DEFAULT_BOOTSTRAP = 500
_MIN_TIMES = 8
_SEED = 20260718
# Collapsed losses tick in the product's own step. Their autocorrelation lasts
# about a day of weather regime: 24 hourly steps, the 60 steps of a minutely
# hour, and about 3 days for daily slices. n ** (1/3) blocks (4-11 on the
# live slices) resampled lag-1 correlations of 0.48-0.95 as if independent.
PRODUCT_BLOCK_LENGTHS: Final[Mapping[str, int]] = MappingProxyType(
    {"hourly": 24, "daily": 3, "minutely": 60}
)
PRODUCT_STEPS: Final[Mapping[str, timedelta]] = MappingProxyType(
    {
        "hourly": timedelta(hours=1),
        "daily": timedelta(days=1),
        "minutely": timedelta(minutes=1),
    }
)
# A moving-block bootstrap is only as good as the number of distinct blocks
# it can draw. Two equal-skill methods at alpha = 0.1 (simulated in
# tests/reports/test_mcs.py) were falsely separated 28-42% of the time with
# two blocks, and 11-22% with eight or more. Blocks are counted in clock
# time, because a slice's valid times have gaps: rows alone overstate them.
MIN_BLOCKS = 8


@dataclass(frozen=True, slots=True)
class McsResult:
    """Surviving method ids and the elimination p-value trail."""

    survivors: tuple[str, ...]
    p_values: dict[str, float]

    def contains(self, method_id: str) -> bool:
        return method_id in self.survivors


def _block_indices(
    rng: np.random.Generator, n_times: int, block_length: int, n_bootstrap: int
) -> np.ndarray:
    n_blocks = int(np.ceil(n_times / block_length))
    starts = rng.integers(0, n_times, size=(n_bootstrap, n_blocks))
    offsets = np.arange(block_length)
    indices = (starts[:, :, np.newaxis] + offsets) % n_times
    return indices.reshape(n_bootstrap, -1)[:, :n_times]


@dataclass(frozen=True, slots=True)
class CollapsedLosses:
    """Common-case losses, one row per valid time, one column per method."""

    losses: FloatArray
    method_ids: tuple[str, ...]
    valid_times: np.ndarray

    def clock_blocks(self, product: str | None, block_length: int | None) -> int:
        """Distinct block-length windows of clock time that hold a row."""
        return clock_blocks(self.valid_times, product, block_length)

    def thin(self, product: str | None, block_length: int | None = None) -> bool:
        """Too few blocks for the bootstrap to be trusted (``too_few_blocks``)."""
        return too_few_blocks(self.valid_times, product, block_length)


def clock_blocks(
    valid_times: np.ndarray, product: str | None, block_length: int | None
) -> int:
    """Distinct block-length windows of clock time that hold a row."""
    if valid_times.shape[0] == 0:
        return 0
    steps = PRODUCT_BLOCK_LENGTHS.get(product or "")
    length = block_length if block_length is not None and block_length > 0 else steps
    step = PRODUCT_STEPS.get(product or "")
    if length is None or step is None:
        # An unknown product has no clock: fall back to row-count blocks.
        rows = valid_times.shape[0]
        return rows // block_length_for(product, rows, block_length)
    span = np.timedelta64(length * step)
    offsets = (valid_times - valid_times.min()) // span
    return int(np.unique(offsets).shape[0])


def too_few_blocks(
    valid_times: np.ndarray, product: str | None, block_length: int | None
) -> bool:
    """Whether a bootstrap over these valid times has too few blocks to trust.

    One rule for every bootstrap gate (the MCS floor, the winner's-curse and
    retention checks, overflow attribution): at least ``MIN_BLOCKS``
    clock-time windows that hold a row, because a slice's valid times have
    gaps, and at least ``MIN_BLOCKS`` blocks of the length the sampler
    actually draws (``block_length_for``), so sparse rows cannot pass on
    clock windows the sampler never sees.
    """
    rows = valid_times.shape[0]
    if rows == 0:
        return True
    sampled = rows // block_length_for(product, rows, block_length)
    return min(clock_blocks(valid_times, product, block_length), sampled) < MIN_BLOCKS


def block_length_for(
    product: str | None, n_times: int, configured: int | None = None
) -> int:
    """Bootstrap block length: configured, else the product default.

    ``configured`` None or non-positive selects the product's default, or
    ``n_times ** (1/3)`` for an unknown product. Either is capped at half the
    series, so the bootstrap always joins at least two blocks.
    """
    if configured is not None and configured > 0:
        chosen = configured
    else:
        chosen = PRODUCT_BLOCK_LENGTHS.get(
            product or "", max(1, round(n_times ** (1.0 / 3.0)))
        )
    return max(1, min(chosen, n_times // 2))


def model_confidence_set(
    losses: FloatArray,
    method_ids: tuple[str, ...],
    alpha: float = 0.1,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP,
    block_length: int | None = None,
    *,
    product: str | None = None,
) -> McsResult:
    """MCS over a (n_times, n_methods) loss matrix (one row per valid time).

    Returns every method the data cannot distinguish from the best at level
    ``alpha``. With fewer than ``_MIN_TIMES`` rows nothing can be eliminated
    and all methods survive — thinness is never evidence. ``block_length``
    None or non-positive selects the ``product``'s default
    (``block_length_for``).
    """
    n_times, n_methods = losses.shape
    if n_methods != len(method_ids):
        msg = f"{n_methods} loss columns for {len(method_ids)} method ids"
        raise ValueError(msg)
    if n_times < _MIN_TIMES or n_methods < 2:
        return McsResult(survivors=tuple(method_ids), p_values={})
    rng = np.random.default_rng(_SEED)
    block_length = block_length_for(product, n_times, block_length)
    indices = _block_indices(rng, n_times, block_length, n_bootstrap)
    active = list(range(n_methods))
    p_values: dict[str, float] = {}
    mcs_p = 0.0
    while len(active) > 1:
        subset = losses[:, active]
        relative = subset - subset.mean(axis=1, keepdims=True)
        means = relative.mean(axis=0)
        boot_means = relative[indices].mean(axis=1)  # (B, k)
        deviations = boot_means - means
        std = np.sqrt(np.mean(deviations**2, axis=0))
        zero_variance = std <= 0.0
        deterministic = np.where(
            means > 0.0, np.inf, np.where(means < 0.0, -np.inf, 0.0)
        )
        t_stats = np.divide(
            means,
            std,
            out=deterministic,
            where=~zero_variance,
        )
        t_max = float(t_stats.max())
        boot_t = np.divide(
            deviations,
            std,
            out=np.zeros_like(deviations),
            where=~zero_variance,
        )
        boot_t_max = boot_t.max(axis=1)
        p_raw = float(np.mean(boot_t_max >= t_max))
        # elimination p-values are non-decreasing along the sequence
        mcs_p = max(mcs_p, p_raw)
        if mcs_p >= alpha:
            break
        worst = int(np.argmax(t_stats))
        p_values[method_ids[active[worst]]] = mcs_p
        active.pop(worst)
    survivors = tuple(method_ids[index] for index in active)
    return McsResult(survivors=survivors, p_values=p_values)


def separated_from_references(
    built: CollapsedLosses,
    candidate_id: str,
    reference_ids: tuple[str, ...],
    alpha: float = 0.1,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP,
    block_length: int | None = None,
    *,
    product: str | None = None,
) -> bool:
    """Whether the candidate alone survives a two-method MCS with each reference.

    A joint MCS over the candidate and every reference asks a different
    question. Its statistic is the largest loss above the *set* average, so
    the references' disagreement among themselves becomes its noise, and a
    candidate that beats all of them can leave every reference standing. A
    pair has no third method to add that noise.

    Beating every reference is an intersection-union test: a false promotion
    needs a false rejection in the pair of the reference that is not worse,
    so testing each pair at ``alpha`` needs no multiplicity correction. All
    pairs read the same common cases, those every method in ``built`` scored.
    """
    if not reference_ids:
        return False
    column = {method_id: index for index, method_id in enumerate(built.method_ids)}
    for reference_id in reference_ids:
        pair = (candidate_id, reference_id)
        result = model_confidence_set(
            built.losses[:, [column[method_id] for method_id in pair]],
            pair,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            block_length=block_length,
            product=product,
        )
        if result.survivors != (candidate_id,):
            return False
    return True


def _slice_loss(slice_scores: pl.DataFrame) -> pl.Expr:
    """The slice variable's selection loss; absolute error without a label."""
    if "variable" not in slice_scores.columns:
        return (pl.col("y_pred") - pl.col("y_true")).abs()
    variables = slice_scores["variable"].unique().to_list()
    if len(variables) > 1:
        msg = f"a loss matrix covers one variable, got {sorted(variables)}"
        raise ValueError(msg)
    return point_loss(str(variables[0])) if variables else pl.lit(0.0)


def collapsed_loss_frame(
    slice_scores: pl.DataFrame,
    *,
    method_ids: tuple[str, ...] | None = None,
) -> tuple[pl.DataFrame, tuple[str, ...]] | None:
    """Common-case losses collapsed per valid_time, one column per method.

    Only cases every method scored enter (MCS compares the set, so its inputs
    must be common) — the leaderboard's own-case scoring is unaffected. The
    ``valid_time`` column is kept so sequential consumers can dedupe against
    a cursor.
    """
    frame = slice_scores.select(
        "method_id", "issue_time", "valid_time", "y_pred", "y_true"
    ).drop_nulls("y_pred")
    if method_ids is not None:
        frame = frame.filter(pl.col("method_id").is_in(method_ids))
    methods = tuple(sorted(frame["method_id"].unique().to_list()))
    if len(methods) < 2:
        return None
    cases = (
        frame.group_by("issue_time", "valid_time")
        .agg(pl.col("method_id").n_unique().alias("k"))
        .filter(pl.col("k") == len(methods))
        .select("issue_time", "valid_time")
    )
    common = frame.join(cases, on=["issue_time", "valid_time"], how="inner")
    if common.is_empty():
        return None
    collapsed = (
        common.with_columns(_slice_loss(slice_scores).alias("loss"))
        .group_by("valid_time", "method_id")
        .agg(pl.col("loss").mean())
        .pivot(on="method_id", index="valid_time", values="loss")
        .sort("valid_time")
        .drop_nulls()
    )
    if collapsed.is_empty():
        return None
    return collapsed, methods


def collapsed_losses(
    slice_scores: pl.DataFrame,
    *,
    method_ids: tuple[str, ...] | None = None,
) -> CollapsedLosses | None:
    """The collapsed common-case losses with the valid time of each row."""
    built = collapsed_loss_frame(slice_scores, method_ids=method_ids)
    if built is None:
        return None
    collapsed, methods = built
    return CollapsedLosses(
        losses=collapsed.select(list(methods)).to_numpy().astype(np.float64),
        method_ids=methods,
        valid_times=naive_times(collapsed["valid_time"]),
    )


def naive_times(column: pl.Series) -> np.ndarray:
    """Valid times as naive UTC ``datetime64[us]`` for clock arithmetic."""
    if isinstance(column.dtype, pl.Datetime) and column.dtype.time_zone is not None:
        column = column.dt.replace_time_zone(None)
    return column.cast(pl.Datetime("us")).to_numpy()


def collapsed_loss_matrix(
    slice_scores: pl.DataFrame,
    *,
    method_ids: tuple[str, ...] | None = None,
) -> tuple[FloatArray, tuple[str, ...]] | None:
    """The collapsed common-case losses as a (n_times, n_methods) array."""
    built = collapsed_losses(slice_scores, method_ids=method_ids)
    return None if built is None else (built.losses, built.method_ids)
