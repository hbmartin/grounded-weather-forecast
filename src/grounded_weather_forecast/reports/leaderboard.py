"""Leaderboards over the scores frame.

Reports ALL the views the shipping criterion might use: absolute errors,
relative skill per variable x lead bucket against reference methods (with
Diebold-Mariano significance and visible n), aggregate-vs-reference, and
consumer-style percent-within-tolerance / PoP hit rate. The leaderboard never
pools live and synthetic scores.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy import stats

from grounded_weather_forecast.backtest.scores import with_default_score_semantics
from grounded_weather_forecast.contracts import (
    MINUTELY_REFERENCES,
    PROBABILITY_VARIABLES,
    TruthSemantics,
    is_probability,
)
from grounded_weather_forecast.selection_decisions import (
    ELIGIBILITY,
    POOLED_SCOPE,
    REFERENCE_OVERFLOW,
    SLICE_SCOPE,
    without_recorded_overflow,
)

if TYPE_CHECKING:
    from grounded_weather_forecast.config import PromotionConfig
    from grounded_weather_forecast.reports.eprocess import EProcessStore
from grounded_weather_forecast.metrics.deterministic import bias, mae, pct_within, rmse
from grounded_weather_forecast.metrics.dm import diebold_mariano
from grounded_weather_forecast.metrics.probabilistic import (
    brier,
    crps_ensemble,
    empirical_coverage,
    pinball_loss,
    pit_from_quantiles,
)
from grounded_weather_forecast.metrics.selection_loss import (
    point_loss,
    selection_metric,
)
from grounded_weather_forecast.reports.score_quantiles import (
    InvalidScoreQuantilesError,
    decode_score_quantiles,
)

# The safety class: a candidate serves only by excluding every reference
# from the confidence set, and gate failures fall back to the best reference.
# damped_grounded_equal_weight joined 2026-08-04 after one clean promoted
# cycle — it contains equal_weight as its alpha -> 1 boundary and stays safe
# at long leads where the raw mean provably is not (the week-2 bias episode,
# research/week2-provider-diagnostic-2026-08-04.md).
DEFAULT_REFERENCES: tuple[str, ...] = (
    "best_provider",
    "equal_weight",
    "damped_grounded_equal_weight",
)


class InvalidScoreBoardError(ValueError):
    """Score rows contain invalid point-score inputs."""


def gate_references(
    variable: str,
    promotion: "PromotionConfig | None",
    product: str = "hourly",
) -> tuple[str, ...]:
    """The reference class the gate holds this variable's candidates against.

    ``[promotion.references]`` overrides per variable: where the raw
    provider-space references are bias-dominated against station truth
    (pressure's ~26 hPa console offset; the sheltered anemometer), grounded
    variants make the gate and its fallback meaningful again. The minutely
    product has its own class — its scores never contain the blender ids, so
    the default references would block every minutely promotion outright.
    """
    if product == "minutely":
        return MINUTELY_REFERENCES
    if promotion is not None:
        override = promotion.references.get(variable)
        if override:
            return tuple(override)
    return DEFAULT_REFERENCES


def union_references(promotion: "PromotionConfig | None") -> tuple[str, ...]:
    """Defaults plus every configured override, defaults-first and deduped.

    ``leaderboard()`` computes skill/DM columns for this union so the pinned
    ``skill_vs_equal_weight``-style columns never change meaning while
    overridden variables still get columns for their own references.
    """
    ordered = list(DEFAULT_REFERENCES)
    if promotion is not None:
        for override in promotion.references.values():
            ordered.extend(method for method in override if method not in ordered)
    return tuple(ordered)


# Consumer-legible "close enough" tolerances, in each variable's metric unit.
CONSUMER_TOLERANCES: Mapping[str, float] = {
    "temp_c": 5.0 / 3.0,  # 3 degF
    "dew_point_c": 5.0 / 3.0,
    "temp_max_c": 5.0 / 3.0,
    "temp_min_c": 5.0 / 3.0,
    "humidity_pct": 10.0,
    "wind_speed_ms": 2.0,
    "wind_gust_ms": 3.0,
    "pressure_sea_hpa": 2.0,
    "precip_mm": 1.0,
    "precip_sum_mm": 2.5,
}

_MIN_DM_SAMPLES = 8
_MIN_PIT_SAMPLES = 50
_PIT_BINS = 10
_PROBABILISTIC_EMPTY: Mapping[str, float | None] = {
    "crps": None,
    "pinball": None,
    "coverage80": None,
    "coverage90": None,
    "pit_chi2_p": None,
    "sharpness": None,
}


def _level_index(levels: Sequence[float], target: float) -> int | None:
    matches = np.flatnonzero(
        np.isclose(np.asarray(levels), target, rtol=0.0, atol=1e-9)
    )
    return int(matches[0]) if matches.size else None


def _interval_metrics(
    y: np.ndarray,
    grids: np.ndarray,
    levels: Sequence[float],
    lower: float,
    upper: float,
) -> tuple[float | None, float | None]:
    lower_index = _level_index(levels, lower)
    upper_index = _level_index(levels, upper)
    if lower_index is None or upper_index is None:
        return None, None
    coverage = empirical_coverage(
        y,
        grids[:, lower_index],
        grids[:, upper_index],
    )
    sharpness = float(np.mean(grids[:, upper_index] - grids[:, lower_index]))
    return coverage, sharpness


def _probabilistic_columns(
    method_scores: pl.DataFrame, *, strict_quantiles: bool
) -> dict[str, float | None]:
    """CRPS/pinball/coverage/PIT/sharpness from stored quantile grids.

    Null for point-only methods. Wired per the improvement program: the
    metrics were implemented and tested long before anything emitted a
    distribution; this is where they finally reach the leaderboard.
    """
    empty = dict(_PROBABILISTIC_EMPTY)
    if "quantiles_json" not in method_scores.columns:
        return empty
    with_quantiles = method_scores.drop_nulls("quantiles_json")
    if with_quantiles.is_empty():
        return empty
    try:
        levels, grids = decode_score_quantiles(
            with_quantiles["quantile_levels_json"].unique().to_list(),
            with_quantiles["quantiles_json"].to_list(),
        )
    except (InvalidScoreQuantilesError,):  # noqa: B013 -- standalone dashboard keeps point scores
        if strict_quantiles:
            raise
        return empty
    if not levels:
        return empty
    y = with_quantiles["y_true"].to_numpy().astype(np.float64)
    usable = np.isfinite(grids).all(axis=1) & np.isfinite(y)
    if int(usable.sum()) < _MIN_DM_SAMPLES:
        return empty
    grids, y = grids[usable], y[usable]
    pinball = float(
        np.mean([pinball_loss(y, grids[:, i], level) for i, level in enumerate(levels)])
    )
    pit = pit_from_quantiles(y, grids, tuple(levels))
    counts, _ = np.histogram(pit, bins=_PIT_BINS, range=(0.0, 1.0))
    coverage80, sharpness = _interval_metrics(y, grids, levels, 0.1, 0.9)
    coverage90, _ = _interval_metrics(y, grids, levels, 0.05, 0.95)
    return {
        # Energy-form ensemble CRPS with the sorted quantile grid as the
        # members: mean|X - y| - mean|X - X'| / 2. Unlike the weighted-pinball
        # rectangle rule it needs no level spacing assumptions; rows already
        # dropped above (no quantiles, non-finite grid) stay null.
        "crps": crps_ensemble(y, np.sort(grids, axis=1)),
        "pinball": pinball,
        "coverage80": coverage80,
        "coverage90": coverage90,
        "pit_chi2_p": (
            float(stats.chisquare(counts).pvalue)
            if y.shape[0] >= _MIN_PIT_SAMPLES
            else None
        ),
        "sharpness": sharpness,
    }


# Minimum Bartlett HAC lags per product, in the product's own step. The
# measured lag-1 autocorrelation of collapsed loss differentials is 0.48-0.95
# even at 0-1h, where the lead-derived lag count was zero.
_DM_LAG_FLOOR: Mapping[str, int] = {"hourly": 24, "minutely": 60, "daily": 2}


def _collapsed_losses(paired: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One mean selection loss per valid_time, in temporal order.

    Dozens of consecutive snapshots forecast the same valid hour, so raw
    per-row losses are massively pseudo-replicated; collapsing makes the DM
    variance see the real effective sample and its true autocorrelation axis.
    """
    collapsed = (
        paired.group_by("valid_time")
        .agg(
            pl.col("loss_method").mean(),
            pl.col("loss_reference").mean(),
        )
        .sort("valid_time")
    )
    return (
        collapsed["loss_method"].to_numpy(),
        collapsed["loss_reference"].to_numpy(),
    )


def _dm_columns(
    slice_scores: pl.DataFrame,
    method_scores: pl.DataFrame,
    reference: str,
    lead_lo: float,
    product: str,
    *,
    variable: str,
    reference_scores: pl.DataFrame | None = None,
) -> tuple[float | None, float | None]:
    """Skill and DM p-value of a method against one reference method.

    Compared on pairwise-common cases only, then collapsed per valid_time,
    on the variable's selection loss (squared error for a probability).
    """
    comparison_columns = ("issue_time", "valid_time", "y_pred", "y_true")
    # Projection avoids unnecessary column/view allocations. Long string
    # payload buffers are normally shared by Polars gathers and joins.
    if reference_scores is None:
        reference_scores = (
            slice_scores.select("method_id", "issue_time", "valid_time", "y_pred")
            .filter(pl.col("method_id") == reference)
            .drop("method_id")
        )
    if reference_scores.is_empty():
        return None, None
    paired = (
        method_scores.select(comparison_columns)
        .join(
            reference_scores,
            on=("issue_time", "valid_time"),
            how="inner",
            suffix="_ref",
        )
        .drop_nulls(["y_pred", "y_pred_ref"])
        .with_columns(
            point_loss(variable).alias("loss_method"),
            point_loss(variable, prediction="y_pred_ref").alias("loss_reference"),
        )
    )
    if paired.height == 0:
        return None, None
    loss_method, loss_reference = _collapsed_losses(paired)
    reference_loss = float(loss_reference.mean())
    skill = 1.0 - float(loss_method.mean()) / reference_loss if reference_loss else None
    if loss_method.shape[0] < _MIN_DM_SAMPLES:
        return skill, None
    # The collapsed loss series ticks in the product's own step (minutes for
    # the minutely product), so the Bartlett HAC horizon must count in that
    # unit too — an hour-based horizon of 1 would understate autocorrelation
    # across a 45-minute overlap.
    match product:
        case "daily":
            lead_steps = lead_lo / 24.0
        case "minutely":
            lead_steps = lead_lo * 60.0
        case _:
            lead_steps = lead_lo
    # Collapsed losses keep about a day of autocorrelation at every lead, so
    # short leads get at least that many HAC lags rather than none. The floor
    # widens the HAC bandwidth only: the HLN correction uses the lead.
    floor = _DM_LAG_FLOOR.get(product, 0)
    lead_lags = min(max(lead_steps, 0.0), max(47, floor), loss_method.shape[0] - 2)
    result = diebold_mariano(
        loss_method,
        loss_reference,
        int(max(0, lead_lags)) + 1,
        hac_lags=floor,
    )
    return skill, result.p_value


def _validate_point_scores(scores: pl.DataFrame) -> None:
    schema = scores.schema
    lead_type = schema.get("lead_hours")
    if lead_type is None or not lead_type.is_numeric():
        raise InvalidScoreBoardError("lead_hours must be numeric")
    valid_leads = pl.col("lead_hours").is_finite().fill_null(value=False)
    if not scores.select(valid_leads.all()).item():
        raise InvalidScoreBoardError("lead_hours must be finite")
    prediction_type = schema.get("y_pred")
    if prediction_type is None or (
        prediction_type != pl.Null and not prediction_type.is_numeric()
    ):
        raise InvalidScoreBoardError("y_pred must be numeric or null")
    if prediction_type.is_float():
        valid_predictions = pl.col("y_pred").is_finite().fill_null(value=True)
        if not scores.select(valid_predictions.all()).item():
            raise InvalidScoreBoardError("y_pred must be finite or null")
    if schema.get("prediction_overflow", pl.Boolean) != pl.Boolean:
        raise InvalidScoreBoardError("prediction_overflow must be Boolean")


def _metric_columns(
    method_scores: pl.DataFrame,
    variable: str,
    *,
    strict_quantiles: bool,
) -> dict[str, float | None]:
    if method_scores.is_empty():
        return {
            **dict.fromkeys(("mae", "rmse", "bias", "pct_within", "brier", "loss")),
            **_PROBABILISTIC_EMPTY,
        }
    pred = method_scores["y_pred"].to_numpy()
    y = method_scores["y_true"].to_numpy()
    tolerance = CONSUMER_TOLERANCES.get(variable)
    point = {
        "mae": mae(pred, y),
        "rmse": rmse(pred, y),
        "bias": bias(pred, y),
        "pct_within": pct_within(pred, y, tolerance) if tolerance is not None else None,
        "brier": brier(pred, y) if is_probability(variable) else None,
    }
    return {
        **point,
        # The selection loss every gate ranks on: Brier for a probability.
        "loss": point[selection_metric(variable)],
        **_probabilistic_columns(method_scores, strict_quantiles=strict_quantiles),
    }


def leaderboard(
    scores: pl.DataFrame,
    references: tuple[str, ...] = DEFAULT_REFERENCES,
    *,
    strict_quantiles: bool = True,
) -> pl.DataFrame:
    """Per (product, variable, lead bucket, method): every reported view."""
    columns = (
        "product",
        "variable",
        "semantics",
        "lead_bucket",
        "method_id",
        "issue_time",
        "valid_time",
        "lead_hours",
        "y_pred",
        "y_true",
        "prediction_overflow",
        "quantile_levels_json",
        "quantiles_json",
    )
    scores = scores.select([name for name in columns if name in scores.columns])
    scores = with_default_score_semantics(scores)
    # A row without finite truth is not a score case for any method. Current
    # runners drop these rows at the source, but historical persisted frames
    # may still contain them; exclude them before defining n_total/coverage or
    # computing any deterministic, probabilistic, or pairwise metric.
    scores = scores.filter(pl.col("y_true").is_finite())
    if "lead_bucket" in scores.columns:
        # Historical score files may carry rows past the last bucket edge
        # (14-16-day provider dailies before the matrix-level filter landed);
        # a null-bucket slice can never serve and only pollutes the board.
        scores = scores.filter(pl.col("lead_bucket").is_not_null())
    if scores.is_empty():
        return pl.DataFrame()
    _validate_point_scores(scores)
    if "prediction_overflow" not in scores.columns:
        scores = scores.with_columns(pl.lit(value=False).alias("prediction_overflow"))
    rows: list[dict[str, object]] = []
    # Semantics joins the slice identity so a concatenated frame cannot pool
    # two truth targets into one row; per-evaluation frames are unaffected.
    slice_keys = (
        ("product", "variable", "semantics", "lead_bucket")
        if "semantics" in scores.columns
        else ("product", "variable", "lead_bucket")
    )
    cases = ["issue_time", "valid_time"]
    for slice_key, slice_scores in scores.partition_by(
        list(slice_keys), as_dict=True
    ).items():
        parts = dict(zip(slice_keys, (str(part) for part in slice_key), strict=True))
        product = parts["product"]
        variable = parts["variable"]
        lead_bucket = parts["lead_bucket"]
        methods = slice_scores["method_id"].unique().sort().to_list()
        n_total = slice_scores.select(cases).unique().height
        lead_lo = float(np.min(slice_scores["lead_hours"].to_numpy()))
        reference_input = slice_scores.select(
            "method_id", "issue_time", "valid_time", "y_pred"
        )
        reference_frames = {
            reference: reference_input.filter(pl.col("method_id") == reference).drop(
                "method_id"
            )
            for reference in references
        }
        for method_id in methods:
            # Each method is scored on its own non-null cases; only the DM
            # comparison inside _dm_columns restricts to pairwise-common ones.
            method_rows = slice_scores.filter(pl.col("method_id") == method_id)
            n_overflow = method_rows["prediction_overflow"].sum()
            method_scores = method_rows.drop_nulls("y_pred")
            no_predictions = method_scores.is_empty()
            if no_predictions and not n_overflow:
                continue
            row: dict[str, object] = {
                "product": product,
                "variable": variable,
                "truth_semantics": parts.get(
                    "semantics", TruthSemantics.INSTANTANEOUS.value
                ),
                "lead_bucket": lead_bucket,
                "method_id": method_id,
                "n": method_scores.height,
                "n_overflow": n_overflow,
                "n_total": n_total,
                "n_valid_times": method_scores["valid_time"].n_unique(),
                "coverage": method_scores.height / n_total if n_total else 0.0,
                **_metric_columns(
                    method_scores, variable, strict_quantiles=strict_quantiles
                ),
            }
            for reference in references:
                skill, p_value = (
                    (None, None)
                    if no_predictions or method_id == reference
                    else _dm_columns(
                        slice_scores,
                        method_scores,
                        reference,
                        lead_lo,
                        product,
                        variable=variable,
                        reference_scores=reference_frames[reference],
                    )
                )
                row[f"skill_vs_{reference}"] = skill
                row[f"dm_p_vs_{reference}"] = p_value
            rows.append(row)
    if not rows:
        return pl.DataFrame()
    # Nullable metric columns (pct_within, brier, skill/DM p-values) may hold
    # None for every early row; scan all rows so a late float still unifies.
    return pl.DataFrame(
        rows,
        infer_schema_length=None,
        schema_overrides={"mae": pl.Float64, "rmse": pl.Float64, "loss": pl.Float64},
    ).sort("product", "variable", "lead_bucket", "loss", nulls_last=True)


def aggregate_leaderboard(board: pl.DataFrame) -> pl.DataFrame:
    """Rank clean methods by n-weighted MAE, then list overflow diagnostics."""
    if board.is_empty():
        return board
    group_columns = ["product", "variable"]
    if "truth_semantics" in board.columns:
        group_columns.append("truth_semantics")
    group_columns.append("method_id")
    # Equal scores must not inherit the nondeterministic group-by row order.
    overflow = (
        pl.col("n_overflow").sum()
        if "n_overflow" in board.columns
        else pl.lit(0, dtype=pl.Int64)
    )
    total = pl.col("n").sum()
    scored = pl.when(total > 0)
    return (
        board.group_by(*group_columns)
        .agg(
            total.alias("n"),
            overflow.alias("n_overflow"),
            scored.then((pl.col("mae") * pl.col("n")).sum() / total).alias("mae"),
            scored.then(
                ((pl.col("rmse") ** 2 * pl.col("n")).sum() / total).sqrt()
            ).alias("rmse"),
        )
        .sort(
            "product",
            "variable",
            pl.col("n_overflow") > 0,
            "mae",
            *group_columns[2:],
            nulls_last=True,
        )
    )


def _legacy_gate(
    candidate: dict[str, object], reference: dict[str, object]
) -> dict[str, object]:
    reference_id = str(reference["method_id"])
    skill = candidate.get(f"skill_vs_{reference_id}")
    p_value = candidate.get(f"dm_p_vs_{reference_id}")
    strong = (
        isinstance(skill, (int, float))
        and skill > 0.0
        and isinstance(p_value, (int, float))
        and p_value < 0.05
    )
    return candidate if strong else reference


def _reference_fallback(
    references: tuple[dict[str, object], ...],
) -> dict[str, object] | None:
    """The best reference by selection loss; equal_weight only breaks exact ties.

    Preferring the incumbent by name defeated the point of a multi-member
    safety class: with damped_grounded_equal_weight as a reference, a gate
    failure at long leads should serve the damped blend, not the raw mean
    whose shared provider bias motivated it.
    """

    def rank(row: dict[str, object]) -> tuple[float, int]:
        # A hand-built row without a loss column ranks on MAE, as boards do.
        value = row.get("loss", row.get("mae"))
        loss = float(value) if isinstance(value, (int, float)) else float("inf")
        return (loss, 0 if row["method_id"] == "equal_weight" else 1)

    return min(
        (row for row in references if not row.get("n_overflow")),
        key=rank,
        default=None,
    )


_CASE_KEYS = ("issue_time", "valid_time")


@dataclass(frozen=True)
class _ReferenceAvailability:
    """Case presence for attributing a shortfall independently of its losses."""

    cases: pl.DataFrame | None
    short_references: frozenset[str]

    def common_valid_times(
        self, methods: tuple[str, ...], *, restore: bool
    ) -> pl.Series:
        """Valid times at which every one of ``methods`` has a case."""
        if self.cases is None:
            return pl.Series("valid_time", [], dtype=pl.Datetime("us", "UTC"))
        scope = self.cases.filter(pl.col("method_id").is_in(methods))
        if not restore:
            scope = scope.filter(pl.col("observed"))
        return (
            scope.group_by(*_CASE_KEYS)
            .agg(pl.col("method_id").n_unique().alias("methods"))
            .filter(pl.col("methods") == len(methods))["valid_time"]
            .unique()
            .sort()
        )

    def common_times(self, methods: tuple[str, ...], *, restore: bool) -> int:
        return self.common_valid_times(methods, restore=restore).len()

    def reason(
        self,
        methods: tuple[str, ...],
        otherwise: str,
        *,
        product: str | None,
        block_length: int | None,
    ) -> str:
        """Overflow, when restoring the overflowed cases would clear the floor.

        The restored common valid times must pass the same rule as the gate
        itself (``_MIN_DM_SAMPLES`` rows and ``mcs.too_few_blocks``), or the
        thinness, not the overflow, is the reason.
        """
        from grounded_weather_forecast.reports.mcs import (  # noqa: PLC0415
            naive_times,
            too_few_blocks,
        )

        restored = self.common_valid_times(methods, restore=True)
        if restored.len() >= _MIN_DM_SAMPLES and not too_few_blocks(
            naive_times(restored), product, block_length
        ):
            return REFERENCE_OVERFLOW
        return otherwise


_NO_OVERFLOW_EVIDENCE = _ReferenceAvailability(None, frozenset())


def _reference_availability(
    scores: pl.DataFrame | None,
    overflowed: frozenset[str],
    reference_board: pl.DataFrame,
    missing: frozenset[str],
) -> _ReferenceAvailability:
    if scores is None or not overflowed or "prediction_overflow" not in scores.columns:
        return _NO_OVERFLOW_EVIDENCE
    observed = pl.col("y_pred").is_finite().fill_null(value=False)
    restored = pl.col("prediction_overflow") & pl.col("method_id").is_in(overflowed)
    cases = scores.filter(pl.col("y_true").is_finite() & (observed | restored)).select(
        "method_id", *_CASE_KEYS, observed.alias("observed")
    )
    short_references: set[str] = set()
    for row in reference_board.filter(
        pl.col("method_id").is_in(missing & overflowed)
    ).iter_rows(named=True):
        total = row.get("n_total")
        available = cases.filter(pl.col("method_id") == row["method_id"])
        if (
            isinstance(total, int)
            and total > 0
            and available.height / total >= 0.8
            and available["valid_time"].n_unique() >= _MIN_DM_SAMPLES
        ):
            short_references.add(str(row["method_id"]))
    return _ReferenceAvailability(cases, frozenset(short_references))


def _slice_product(slice_scores: pl.DataFrame) -> str | None:
    """The single product a slice's scores belong to, when they say."""
    if "product" not in slice_scores.columns or slice_scores.is_empty():
        return None
    return str(slice_scores["product"][0])


def _mcs_gate(
    candidate: dict[str, object],
    references: tuple[dict[str, object], ...],
    slice_scores: pl.DataFrame,
    eligible_methods: tuple[str, ...],
    alpha: float,
    n_bootstrap: int = 500,
    block_length: int | None = None,
    *,
    availability: _ReferenceAvailability = _NO_OVERFLOW_EVIDENCE,
) -> tuple[dict[str, object] | None, str | None]:
    """Promote only when every reference is excluded from the MCS.

    Thin common-case evidence defers the challenger. An overflowing reference
    can supply comparisons. Only healthy references are serving fallbacks.
    """
    from grounded_weather_forecast.reports.mcs import (  # noqa: PLC0415
        collapsed_losses,
        model_confidence_set,
    )

    fallback = _reference_fallback(references)
    product = _slice_product(slice_scores)
    built = collapsed_losses(slice_scores, method_ids=eligible_methods)
    if built is None or set(built.method_ids) != set(eligible_methods):
        return fallback, availability.reason(
            eligible_methods,
            "mcs_no_matrix",
            product=product,
            block_length=block_length,
        )
    if built.losses.shape[0] < _MIN_DM_SAMPLES or built.thin(product, block_length):
        return fallback, availability.reason(
            eligible_methods,
            "mcs_thin_matrix",
            product=product,
            block_length=block_length,
        )
    result = model_confidence_set(
        built.losses,
        built.method_ids,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        block_length=block_length,
        product=product,
    )
    candidate_id = str(candidate["method_id"])
    reference_ids = tuple(str(reference["method_id"]) for reference in references)
    if result.contains(candidate_id) and all(
        not result.contains(reference_id) for reference_id in reference_ids
    ):
        if availability.short_references:
            return fallback, REFERENCE_OVERFLOW
        return candidate, None
    return fallback, "mcs_not_separated"


# Far daily buckets sit below the 8-valid-times eligibility floor for weeks
# (n_valid_times 7/4/4 on 2026-08-05) and the MCS has its own >= 8 collapsed
# times requirement, so lowering the board floor could not promote anything.
# Pooling D3-10 for the GATE ONLY (scoring and selection stay per fine
# bucket) reaches 15 unique dates today.
_DAILY_GATE_POOL: Mapping[str, tuple[str, ...]] = {
    "D3-4": ("D3-4", "D5-7", "D8-10"),
    "D5-7": ("D3-4", "D5-7", "D8-10"),
    "D8-10": ("D3-4", "D5-7", "D8-10"),
}
_POOLED_GATE = POOLED_SCOPE
_POOLABLE_REASONS = frozenset(
    {"mcs_thin_matrix", "mcs_no_matrix", "seq_no_matrix", REFERENCE_OVERFLOW}
)


@dataclass(frozen=True, slots=True)
class _GateDecision:
    winner: dict[str, object] | None
    reason: str | None = None
    references_below_floors: bool = False

    @property
    def poolable(self) -> bool:
        return self.references_below_floors or self.reason in _POOLABLE_REASONS


def pooled_daily_scores(parts: Mapping[str, str], scores: pl.DataFrame) -> pl.DataFrame:
    """Point rows in the same daily gate scope as the requested bucket."""
    pool = _DAILY_GATE_POOL[parts["lead_bucket"]]
    pooled = scores.filter(
        (pl.col("product") == "daily")
        & (pl.col("variable") == parts["variable"])
        & pl.col("lead_bucket").is_in(pool)
    )
    if "truth_semantics" in parts and "semantics" in scores.columns:
        pooled = pooled.filter(pl.col("semantics") == parts["truth_semantics"])
    # The gate compares point losses. Fine buckets can have different grids.
    return pooled.drop(
        "quantiles_json", "quantile_levels_json", strict=False
    ).with_columns(pl.lit(_POOLED_GATE.removeprefix("pooled_")).alias("lead_bucket"))


def _pooled_daily_gate(
    parts: Mapping[str, str],
    normalized_scores: pl.DataFrame | None,
    references: tuple[str, ...],
    settings: "_GateSettings",
) -> tuple[dict[str, object], str] | None:
    """Gate a far daily bucket on pooled D3-10 evidence."""
    if (
        parts.get("lead_bucket") not in _DAILY_GATE_POOL
        or parts.get("product") != "daily"
        or normalized_scores is None
        or settings.rule == "legacy"
    ):
        return None
    scores = pooled_daily_scores(parts, normalized_scores)
    board = leaderboard(scores, references=references)
    if board.is_empty():
        return None
    eligible = eligible_board_rows(board).sort("loss")
    if eligible.is_empty():
        return None
    if settings.rule == "seq_mcs" and settings.eprocess_store is None:
        settings = replace(settings, rule="mcs")
    decision = _gated_candidate(
        eligible.row(0, named=True),
        board,
        references,
        scores,
        {**parts, "lead_bucket": _POOLED_GATE.removeprefix("pooled_")},
        settings,
    )
    if decision.winner is None:
        return None
    return decision.winner, decision.reason or _POOLED_GATE


def _seq_gate(
    candidate: dict[str, object],
    references: tuple[dict[str, object], ...],
    slice_scores: pl.DataFrame,
    key_parts: Mapping[str, str],
    alpha: float,
    store: "EProcessStore",
    availability: _ReferenceAvailability,
) -> tuple[dict[str, object] | None, str | None]:
    """Promote when the candidate's e-process beats 1/alpha vs EVERY reference.

    Anytime-valid across nightly re-runs (Ville's inequality on the betting
    supermartingale): consulting the gate after every backtest refresh needs
    no alpha bookkeeping, and a promotion, once earned, does not flap on one
    night's noise. Updates are cursor-deduped inside the store, so calling
    this twice on the same scores is a no-op.
    """
    from grounded_weather_forecast.reports.eprocess import (  # noqa: PLC0415
        pair_key,
    )
    from grounded_weather_forecast.reports.mcs import (  # noqa: PLC0415
        collapsed_loss_frame,
    )

    fallback = _reference_fallback(references)
    candidate_id = str(candidate["method_id"])
    threshold = math.log(1.0 / alpha)
    comparisons: list[tuple[str, pl.DataFrame]] = []
    lacks_matrix = False
    overflow_gap = False
    for reference in references:
        reference_id = str(reference["method_id"])
        pair = (candidate_id, reference_id)
        built = collapsed_loss_frame(slice_scores, method_ids=pair)
        minimum = _MIN_DM_SAMPLES if reference.get("n_overflow") else 1
        if (
            built is not None
            and built[0].height >= minimum
            and reference_id not in availability.short_references
        ):
            comparisons.append((reference_id, built[0]))
        elif reference.get("n_overflow") and (
            availability.common_times(pair, restore=True) >= _MIN_DM_SAMPLES
        ):
            overflow_gap = True
        else:
            lacks_matrix = True

    if lacks_matrix and not overflow_gap:
        return fallback, "seq_no_matrix"
    # Incomplete gates can still see a decisive comparison, without banking bets.
    advance = store.preview_pair if overflow_gap else store.update_pair
    worst_log_e = math.inf
    for reference_id, collapsed in comparisons:
        key = pair_key(
            key_parts.get("product", ""),
            key_parts.get("variable", ""),
            key_parts.get("truth_semantics", ""),
            key_parts.get("lead_bucket", ""),
            candidate_id,
            reference_id,
        )
        entry = advance(
            key,
            collapsed[candidate_id].to_numpy().astype(np.float64),
            collapsed[reference_id].to_numpy().astype(np.float64),
            collapsed["valid_time"].to_list(),
        )
        worst_log_e = min(worst_log_e, entry.log_e)
    if worst_log_e < threshold:
        return fallback, "seq_e_below_threshold"
    if lacks_matrix:
        return fallback, "seq_no_matrix"
    if overflow_gap:
        return fallback, REFERENCE_OVERFLOW
    return candidate, None


@dataclass(frozen=True)
class _GateSettings:
    """Statistical-gate configuration threaded through the per-slice helpers."""

    rule: str
    alpha: float
    n_bootstrap: int
    block_length: int | None
    eprocess_store: "EProcessStore | None"


def _slice_scores(
    normalized_scores: pl.DataFrame | None, parts: Mapping[str, str]
) -> pl.DataFrame | None:
    if normalized_scores is None:
        return None
    subset = normalized_scores.filter(
        (pl.col("product") == parts["product"])
        & (pl.col("variable") == parts["variable"])
        & (pl.col("lead_bucket") == parts["lead_bucket"])
    )
    if "truth_semantics" in parts and "semantics" in normalized_scores.columns:
        subset = subset.filter(pl.col("semantics") == parts["truth_semantics"])
    return subset


def _gated_candidate(
    candidate: dict[str, object],
    board: pl.DataFrame,
    references: tuple[str, ...],
    slice_scores: pl.DataFrame | None,
    parts: Mapping[str, str],
    settings: _GateSettings,
) -> _GateDecision:
    """Test the candidate against all references with usable comparison evidence."""
    if candidate["method_id"] in references:
        return _GateDecision(candidate)
    reference_board = board.filter(pl.col("method_id").is_in(references))
    comparator_rows = tuple(
        _sample_eligible_rows(reference_board).sort("loss").iter_rows(named=True)
    )
    missing = frozenset(references) - {str(row["method_id"]) for row in comparator_rows}
    overflowed = frozenset(
        str(row["method_id"])
        for row in reference_board.iter_rows(named=True)
        if row.get("n_overflow")
    )
    availability = _reference_availability(
        slice_scores, overflowed, reference_board, missing
    )
    if missing - availability.short_references:
        fallback = _reference_fallback(comparator_rows)
        return _GateDecision(
            fallback,
            "missing_reference",
            references_below_floors=missing.issubset(reference_board["method_id"]),
        )
    if missing:
        comparator_rows += tuple(
            reference_board.filter(pl.col("method_id").is_in(missing)).iter_rows(
                named=True
            )
        )
    if overflowed and slice_scores is not None:
        slice_scores = slice_scores.filter(
            pl.col("y_true").is_finite() & pl.col("y_pred").is_finite()
        )
    if settings.rule == "mcs" and slice_scores is not None:
        # Restrict the common-case matrix to the candidate and its references.
        return _GateDecision(
            *_mcs_gate(
                candidate,
                comparator_rows,
                slice_scores,
                (str(candidate["method_id"]), *references),
                settings.alpha,
                n_bootstrap=settings.n_bootstrap,
                block_length=settings.block_length,
                availability=availability,
            )
        )
    if (
        settings.rule == "seq_mcs"
        and slice_scores is not None
        and settings.eprocess_store is not None
    ):
        return _GateDecision(
            *_seq_gate(
                candidate,
                comparator_rows,
                slice_scores,
                parts,
                settings.alpha,
                settings.eprocess_store,
                availability,
            )
        )
    return _GateDecision(*_legacy_candidate(candidate, comparator_rows, availability))


def _legacy_candidate(
    candidate: dict[str, object],
    references: tuple[dict[str, object], ...],
    availability: _ReferenceAvailability,
) -> tuple[dict[str, object] | None, str | None]:
    overflow_gap = False
    for reference in references:
        reference_id = str(reference["method_id"])
        short = reference_id in availability.short_references
        if not short and _legacy_gate(candidate, reference) is candidate:
            continue
        p_column = f"dm_p_vs_{reference_id}"
        pair = (str(candidate["method_id"]), reference_id)
        if (
            reference.get("n_overflow")
            and p_column in candidate
            and (short or candidate[p_column] is None)
            and (
                short
                or availability.common_times(pair, restore=False) < _MIN_DM_SAMPLES
            )
            and availability.common_times(pair, restore=True) >= _MIN_DM_SAMPLES
        ):
            overflow_gap = True
        else:
            return _reference_fallback(references), "dm_not_significant"
    if overflow_gap:
        return _reference_fallback(references), REFERENCE_OVERFLOW
    return candidate, None


def _pooled_winner(
    parts: dict[str, str],
    best: dict[str, object] | None,
    eligible: pl.DataFrame,
    normalized_scores: pl.DataFrame | None,
    references: tuple[str, ...],
    settings: _GateSettings,
) -> dict[str, object] | None:
    """A far daily bucket's pooled-gate fallback winner, already annotated."""
    pooled = _pooled_daily_gate(
        parts,
        normalized_scores,
        references,
        settings,
    )
    if pooled is None:
        return None
    pooled_candidate, pooled_gate = pooled
    return _annotate_winner(
        {**pooled_candidate, **parts}, best, eligible, pooled_gate, infer_gate=False
    )


def _sample_eligible_rows(board: pl.DataFrame) -> pl.DataFrame:
    return board.filter(
        (pl.col("coverage") >= 0.8)
        & (pl.col("n") >= 8)
        & (pl.col("n_valid_times") >= 8)
    )


def eligible_board_rows(board: pl.DataFrame) -> pl.DataFrame:
    """Serving eligibility for challengers, fallbacks and incumbent renewal."""
    return _sample_eligible_rows(without_recorded_overflow(board))


def _slice_choice(
    parts: dict[str, str],
    group: pl.DataFrame,
    scores: pl.DataFrame | None,
    references: tuple[str, ...],
    settings: _GateSettings,
) -> dict[str, object] | None:
    clean = without_recorded_overflow(group).drop_nulls("loss").sort("loss")
    best = clean.row(0, named=True) if not clean.is_empty() else None
    eligible = _sample_eligible_rows(clean)
    if eligible.is_empty():
        # An overflow-only slice supplies diagnostics and can still use its pool.
        return _pooled_winner(parts, best, eligible, scores, references, settings)
    decision = _gated_candidate(
        eligible.row(0, named=True),
        group,
        references,
        _slice_scores(scores, parts),
        parts,
        settings,
    )
    if decision.poolable:
        pooled = _pooled_winner(parts, best, eligible, scores, references, settings)
        if pooled is not None and pooled["decision_gate"] != "missing_reference":
            return pooled
    if decision.winner is None:
        return None
    return _annotate_winner(decision.winner, best, eligible, decision.reason)


def with_selection_loss(board: pl.DataFrame) -> pl.DataFrame:
    """Add the ``loss`` column a board built without it ranks on.

    Brier for a probability target, MAE otherwise, as ``leaderboard`` sets it.
    """
    if "loss" in board.columns or "mae" not in board.columns:
        return board
    loss = pl.col("mae").cast(pl.Float64)
    if "brier" in board.columns:
        loss = (
            pl.when(pl.col("variable").is_in(sorted(PROBABILITY_VARIABLES)))
            .then(pl.col("brier").cast(pl.Float64))
            .otherwise(loss)
        )
    return board.with_columns(loss.alias("loss"))


def slice_winners(
    board: pl.DataFrame,
    scores: pl.DataFrame | None = None,
    rule: str = "legacy",
    alpha: float = 0.1,
    *,
    promotion: "PromotionConfig | None" = None,
    eprocess_store: "EProcessStore | None" = None,
) -> pl.DataFrame:
    """Promote a challenger only past the configured statistical gate.

    ``rule="mcs"`` (with the raw ``scores``) uses the Model Confidence Set;
    ``rule="seq_mcs"`` (with ``scores`` and an ``eprocess_store``) the
    anytime-valid betting e-process; ``"legacy"`` keeps the single-DM gate.
    Coverage and effective-n floors apply to every rule. Only methods without
    recorded overflow can serve. A reference can still supply finite paired
    comparisons after overflow. ``promotion`` supplies reference overrides and
    MCS bootstrap parameters.
    """
    if board.is_empty():
        # A young archive's board is a bare frame with no columns at all;
        # returning it verbatim broke every consumer that filters winner
        # columns (the dashboard's reference-fallback stat, most visibly).
        empty_keys = ["product", "variable", "lead_bucket"]
        if "truth_semantics" in board.columns:
            empty_keys.insert(2, "truth_semantics")
        return _empty_winners(empty_keys)
    board = with_selection_loss(board)
    normalized_scores = (
        with_default_score_semantics(scores) if scores is not None else None
    )
    settings = _GateSettings(
        rule=rule,
        alpha=alpha,
        n_bootstrap=promotion.mcs_bootstrap if promotion is not None else 500,
        block_length=promotion.mcs_block_length if promotion is not None else None,
        eprocess_store=eprocess_store,
    )
    winners: list[dict[str, object]] = []
    keys = ["product", "variable", "lead_bucket"]
    if "truth_semantics" in board.columns:
        keys.insert(2, "truth_semantics")
    output_columns = (
        *keys,
        "method_id",
        "n",
        "mae",
        "loss",
        "best_method_id",
        "best_mae",
        "best_n",
        "mae_gap",
        "gap_ratio",
        "gate",
        "decision_gate",
        "board_minimum_ineligible",
        "evidence_scope",
    )
    for slice_key, group in board.partition_by(keys, as_dict=True).items():
        parts = dict(zip(keys, (str(part) for part in slice_key), strict=True))
        references = gate_references(
            parts["variable"], promotion, product=parts["product"]
        )
        winner = _slice_choice(parts, group, normalized_scores, references, settings)
        if winner is not None:
            winners.append(winner)
    if not winners:
        return _empty_winners(keys)
    return (
        pl.DataFrame(winners, infer_schema_length=None)
        .with_columns(
            pl.col("best_method_id").cast(pl.String),
            pl.col("best_n").cast(pl.Int64),
            pl.col("gate").cast(pl.String),
            pl.col("decision_gate").cast(pl.String),
            pl.col("best_mae").cast(pl.Float64),
            pl.col("mae_gap").cast(pl.Float64),
            pl.col("gap_ratio").cast(pl.Float64),
        )
        .select(*output_columns)
        .sort(*keys)
    )


def _annotate_winner(
    candidate: dict[str, object],
    best: dict[str, object] | None,
    eligible: pl.DataFrame,
    gate: str | None,
    *,
    infer_gate: bool = True,
) -> dict[str, object]:
    """Attach the served-vs-board-minimum gap and the gate that caused it.

    ``infer_gate=False`` preserves a caller-supplied label (the pooled daily
    gate), which the best-vs-eligible inference would otherwise overwrite.
    ``decision_gate`` retains that original decision independently of the
    eligibility context. Statistical decisions always retain precedence.
    """
    decision_gate = gate
    best_id = str(best["method_id"]) if best is not None else None
    minimum_ineligible = (
        best_id is not None and not (eligible["method_id"] == best_id).any()
    )
    if (
        infer_gate
        and gate is None
        and str(candidate["method_id"]) != best_id
        and minimum_ineligible
    ):
        # The board minimum never even reached the statistical gates.
        gate = ELIGIBILITY
    best_mae = _finite_metric(best, "mae")
    served_mae = _finite_metric(candidate, "mae")
    mae_gap = (
        float(served_mae) - float(best_mae)
        if served_mae is not None and best_mae is not None
        else None
    )
    # The relative gap is in the selection loss that chose the board minimum:
    # MAE, or Brier for a probability target, whose minimum may have more MAE.
    best_loss = _finite_metric(best, "loss")
    served_loss = _finite_metric(candidate, "loss")
    gap_ratio = (
        served_loss / best_loss - 1.0
        if served_loss is not None and best_loss is not None and best_loss > 0
        else None
    )
    return {
        **candidate,
        "best_method_id": best_id,
        "best_mae": best_mae,
        "best_n": best["n"] if best is not None else None,
        "mae_gap": mae_gap,
        "gap_ratio": gap_ratio,
        "gate": gate,
        "decision_gate": decision_gate,
        "board_minimum_ineligible": minimum_ineligible,
        "evidence_scope": SLICE_SCOPE if infer_gate else POOLED_SCOPE,
    }


def _finite_metric(row: Mapping[str, object] | None, column: str) -> float | None:
    value = row.get(column) if row is not None else None
    return float(value) if isinstance(value, (int, float)) else None


def _empty_winners(keys: list[str]) -> pl.DataFrame:
    """Typed empty frame: the winner columns no longer all exist on the board."""
    return pl.DataFrame(
        schema={
            **dict.fromkeys(keys, pl.String),
            "method_id": pl.String,
            "n": pl.Int64,
            "mae": pl.Float64,
            "loss": pl.Float64,
            "best_method_id": pl.String,
            "best_mae": pl.Float64,
            "best_n": pl.Int64,
            "mae_gap": pl.Float64,
            "gap_ratio": pl.Float64,
            "gate": pl.String,
            "decision_gate": pl.String,
            "board_minimum_ineligible": pl.Boolean,
            "evidence_scope": pl.String,
        }
    )


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """BH step-up adjusted q-values; NaN passes through untouched."""
    q_values = np.full(p_values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(p_values))
    m = finite.size
    if m == 0:
        return q_values
    order = np.argsort(p_values[finite])
    ranked = p_values[finite][order]
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q_values[finite[order]] = np.clip(adjusted, 0.0, 1.0)
    return q_values


def bh_adjusted(board: pl.DataFrame) -> pl.DataFrame:
    """Board plus ``dm_q_vs_*`` columns: BH-FDR across the slice family.

    Each reference's DM p-values form one family over the whole board (the
    winner's-curse surface future-work #21 names); the q-value is the
    smallest FDR at which that row would survive. Report-layer only — the
    gate is unchanged.
    """
    if board.is_empty():
        return board
    result = board
    for column in board.columns:
        if not column.startswith("dm_p_vs_"):
            continue
        p_values = board[column].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        q_values = _benjamini_hochberg(np.asarray(p_values, dtype=np.float64))
        q_column = column.replace("dm_p_vs_", "dm_q_vs_")
        result = result.with_columns(
            pl.Series(q_column, q_values).replace(float("nan"), None)
        )
    return result


def ebh_adjusted(
    board: pl.DataFrame, store: "EProcessStore", *, alpha: float
) -> pl.DataFrame:
    """Board plus ``e_vs_*`` / ``ebh_sig_vs_*``: e-BH beside the p-value BH.

    The mutually exclusive alternative multiplicity correction (Wang &
    Ramdas, arXiv:2009.02824): one hypothesis per tracked (slice, candidate,
    reference) pair, e-value = current e-process wealth read at report time
    (a fixed calendar time is a stopping time, so anytime validity survives
    the nightly re-read; arXiv:2502.08539). Sort the K finite e-values
    descending and reject the top k* = max{k : k * e_[k] / K >= 1/alpha};
    FDR <= alpha under arbitrary dependence — the property the DM p-value
    family only approximates. Untracked pairs stay null (they are not
    hypotheses), never merged and never max-pooled. ``ebh_threshold_vs_*``
    is the wealth a pair must reach to be a discovery at the current k*
    (K/alpha when nothing rejects) — the bar that explains why a
    Ville-passing pair may still not be an FDR discovery. Report-layer
    only; the serving gate is unchanged.
    """
    from grounded_weather_forecast.reports.eprocess import pair_key  # noqa: PLC0415

    if board.is_empty():
        return board
    result = board
    references = [
        column.removeprefix("dm_p_vs_")
        for column in board.columns
        if column.startswith("dm_p_vs_")
    ]
    for reference in references:
        e_values = np.full(board.height, np.nan)
        for index, row in enumerate(board.iter_rows(named=True)):
            if row["method_id"] == reference:
                continue
            key = pair_key(
                str(row["product"]),
                str(row["variable"]),
                str(row.get("truth_semantics") or ""),
                str(row["lead_bucket"]),
                str(row["method_id"]),
                reference,
            )
            if key in store.entries:
                e_values[index] = math.exp(store.log_e(key))
        finite = np.isfinite(e_values)
        family_size = int(finite.sum())
        significant = np.zeros(board.height, dtype=bool)
        threshold = None
        if family_size:
            ranked = np.sort(e_values[finite])[::-1]
            ranks = np.arange(1, family_size + 1)
            passing = ranks * ranked / family_size >= 1.0 / alpha
            k_star = int(ranks[passing].max()) if passing.any() else 0
            threshold = family_size / (alpha * max(k_star, 1))
            if k_star:
                significant = finite & (e_values >= ranked[k_star - 1])
        result = result.with_columns(
            pl.Series(f"e_vs_{reference}", e_values).replace(float("nan"), None),
            pl.Series(f"ebh_sig_vs_{reference}", significant),
            pl.lit(threshold).alias(f"ebh_threshold_vs_{reference}"),
        )
    return result


def blocked_promotions(winners: pl.DataFrame, threshold: float = 0.15) -> pl.DataFrame:
    """Score-gate choices measurably above the board minimum, worst first.

    The gate may be right or wrong per slice — thin data is a legitimate
    reason to hold a reference — but a 46 % gap should never be silent.
    """
    if winners.is_empty() or "gate" not in winners.columns:
        return winners
    return winners.filter(
        pl.col("gate").is_not_null()
        & (
            (pl.col("gap_ratio") > threshold)
            | (pl.col("gap_ratio").is_null() & (pl.col("mae_gap") > 0.0))
        )
    ).sort("gap_ratio", descending=True, nulls_last=True)
