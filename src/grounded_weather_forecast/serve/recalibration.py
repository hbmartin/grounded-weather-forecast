"""Serve-layer application of the configured quantile-recalibration mode.

The offline report (``reports.recalibration``) fits PIT remapping and CQR
margins side by side on a holdout and shows which one repairs each emitter;
``[predict].quantile_recalibration`` applies the chosen transform to
natively-emitted quantiles at serve time, routed per product — a bare
string routes every product, a ``[predict.quantile_recalibration]`` table
sets each product's mode (the A/B found daily favors cqr while hourly
favors raw, the documented norm across aggregation levels). Dressed rows are
untouched — their bands are already split-conformal, and correcting them
twice would double-count the residual archive.

Provenance guards mirror ``serve.dressing.ResidualDresser``: only live rows
whose dataset/config fingerprints and code identity match the running
process contribute, only the newest evaluation is pooled, and the first IO
or schema failure disables the transform for the run — recalibration can
never fail ``predict``.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from grounded_weather_forecast.blenders.protocol import finalize_quantiles
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    FloatArray,
    TruthSemantics,
    VariableSpec,
)
from grounded_weather_forecast.reports.recalibration import (
    MIN_FIT_ROWS,
    apply_cqr_margins,
    apply_pit_levels,
    fit_cqr_margins,
    fit_pit_levels,
)
from grounded_weather_forecast.reports.score_quantiles import (
    InvalidScoreQuantilesError,
    decode_score_grid,
    decode_score_levels,
)
from grounded_weather_forecast.serve.row_mask import normalize_eligible_rows
from grounded_weather_forecast.serve.score_pool import PoolContext, collect_live_pool
from grounded_weather_forecast.serve.selection import Selection

MODES = ("none", "pit", "cqr")

_REQUIRED_COLUMNS = frozenset(
    {
        "source_kind",
        "dataset_fingerprint",
        "config_fingerprint",
        "code_version",
        "evaluation_id",
        "evaluation_created_at",
        "method_id",
        "variable",
        "semantics",
        "lead_bucket",
        "y_true",
        "quantiles_json",
        "quantile_levels_json",
    }
)
_POOL_COLUMNS = (
    "method_id",
    "lead_bucket",
    "y_true",
    "quantiles_json",
    "quantile_levels_json",
)

# fitted transform: (levels, per-level parameter vector, fit scope)
type _Levels = tuple[float, ...]
type _Fitted = tuple[_Levels, FloatArray, str]


@dataclass(frozen=True)
class _CalibrationCases:
    buckets: npt.NDArray[np.object_]
    y: FloatArray
    grids: FloatArray


type _CalibrationPool = dict[str, dict[_Levels, _CalibrationCases]]


@dataclass
class QuantileRecalibrator:
    """Per-run cache of fingerprint-compatible fitted level transforms."""

    scores_dir: Path
    product: str
    config: Config
    mode: str
    context: PoolContext | None = None
    _pools: dict[tuple[str, str, frozenset[str]], _CalibrationPool] = field(
        default_factory=dict
    )
    _fits: dict[
        tuple[str, str, frozenset[str], str, str | None, _Levels], _Fitted | None
    ] = field(default_factory=dict)
    _disabled: bool = False

    def fitted_for(
        self,
        variable: VariableSpec,
        semantics: TruthSemantics,
        method_ids: frozenset[str],
        method_id: str,
        lead_bucket: str | None,
        levels: _Levels,
    ) -> _Fitted | None:
        if self._disabled:
            return None
        key = (
            variable.name,
            semantics.value,
            method_ids,
            method_id,
            lead_bucket,
            levels,
        )
        if key not in self._fits:
            self._fits[key] = self._fit(
                variable, semantics, method_ids, method_id, lead_bucket, levels
            )
        return self._fits[key]

    def _fit(
        self,
        variable: VariableSpec,
        semantics: TruthSemantics,
        method_ids: frozenset[str],
        method_id: str,
        lead_bucket: str | None,
        expected_levels: _Levels,
    ) -> _Fitted | None:
        cases_by_level = self._pool(variable, semantics, method_ids).get(method_id, {})
        levels = _matching_levels(expected_levels, cases_by_level)
        if levels is None:
            return None
        cases = cases_by_level[levels]
        if cases.y.size < MIN_FIT_ROWS:
            return None
        bucket = cases.buckets == lead_bucket
        if lead_bucket is not None and np.count_nonzero(bucket) >= MIN_FIT_ROWS:
            y, grids, scope = cases.y[bucket], cases.grids[bucket], "bucket"
        else:
            y, grids, scope = cases.y, cases.grids, "variable"
        parameters = (
            fit_pit_levels(y, grids, levels)
            if self.mode == "pit"
            else fit_cqr_margins(y, grids, levels)
        )
        return (levels, parameters, scope)

    def _pool(
        self,
        variable: VariableSpec,
        semantics: TruthSemantics,
        method_ids: frozenset[str],
    ) -> _CalibrationPool:
        key = (variable.name, semantics.value, method_ids)
        if key not in self._pools:
            try:
                frame = self._collect(variable, semantics, method_ids)
                self._pools[key] = _calibration_cases(frame)
            except (OSError, ValueError, pl.exceptions.PolarsError):
                self._disabled = True
                self._pools[key] = {}
        return self._pools[key]

    def _collect(
        self,
        variable: VariableSpec,
        semantics: TruthSemantics,
        method_ids: frozenset[str],
    ) -> pl.DataFrame | None:
        return collect_live_pool(
            self.scores_dir,
            self.product,
            self.config,
            variable,
            semantics,
            method_ids,
            required_columns=_REQUIRED_COLUMNS,
            pool_columns=_POOL_COLUMNS,
            value_predicate=pl.col("y_true").is_finite()
            & ~pl.col("quantiles_json").str.contains("null", literal=True)
            & (pl.col("quantile_levels_json") != "[]"),
            context=self.context,
        )


def _calibration_cases(scores: pl.DataFrame | None) -> _CalibrationPool:
    """Collect finite rows by method and decoded grid, isolating malformed rows."""
    if scores is None or scores.is_empty():
        return {}
    grouped: dict[tuple[str, _Levels], list[tuple[str | None, float, list[float]]]] = {}
    for (method, payload), scores_for_levels in scores.partition_by(
        "method_id", "quantile_levels_json", as_dict=True
    ).items():
        try:
            levels = decode_score_levels(payload)
        except (InvalidScoreQuantilesError,):  # noqa: B013 -- reject only this payload
            continue
        if not levels:
            continue
        for bucket, truth, grid_payload in scores_for_levels.select(
            "lead_bucket", "y_true", "quantiles_json"
        ).iter_rows():
            try:
                grid = decode_score_grid(grid_payload, len(levels))
            except (InvalidScoreQuantilesError,):  # noqa: B013 -- keep other fit rows
                continue
            if isfinite(truth) and all(map(isfinite, grid)):
                grouped.setdefault((method, levels), []).append((bucket, truth, grid))

    pool: _CalibrationPool = {}
    for (method, levels), rows in grouped.items():
        buckets, truths, grids = zip(*rows, strict=True)
        pool.setdefault(method, {})[levels] = _CalibrationCases(
            buckets=np.asarray(buckets, dtype=object),
            y=np.asarray(truths, dtype=np.float64),
            grids=np.asarray(grids, dtype=np.float64),
        )
    return pool


def _matching_levels(
    expected: _Levels, cases: dict[_Levels, _CalibrationCases]
) -> _Levels | None:
    if expected in cases:
        return expected
    compatible = [
        levels
        for levels in cases
        if len(levels) == len(expected)
        and np.allclose(levels, expected, rtol=1e-5, atol=1e-8)
    ]
    return compatible[0] if len(compatible) == 1 else None


def _row_levels(quantiles: dict[str, float]) -> tuple[float, ...]:
    return tuple(sorted(float(level) for level in quantiles))


def recalibrate_variable(
    recalibrator: QuantileRecalibrator,
    variable: VariableSpec,
    semantics: TruthSemantics,
    chosen: "list[Selection]",
    lead_buckets: list[str | None],
    quantiles: list[dict[str, float]],
    existing_sources: tuple[str | None, ...] | None,
    *,
    eligible_rows: Sequence[bool] | None = None,
) -> tuple[str | None, ...]:
    """Transform native quantile rows in place; return provenance labels.

    Rows already labeled by dressing keep their label and values — dressed
    bands are split-conformal already and must not be corrected twice.
    """
    eligible = normalize_eligible_rows(eligible_rows, len(chosen))
    method_ids = frozenset(
        selection.method_id
        for selection, allowed in zip(chosen, eligible, strict=True)
        if allowed
    )
    labels: list[str | None] = (
        list(existing_sources) if existing_sources is not None else [None] * len(chosen)
    )
    for row, (selection, bucket) in enumerate(zip(chosen, lead_buckets, strict=True)):
        if not eligible[row] or labels[row] is not None or not quantiles[row]:
            continue
        row_levels = _row_levels(quantiles[row])
        fitted = recalibrator.fitted_for(
            variable, semantics, method_ids, selection.method_id, bucket, row_levels
        )
        if fitted is None:
            continue
        levels, parameters, scope = fitted
        values = np.asarray([quantiles[row][str(level)] for level in row_levels])[
            np.newaxis, :
        ]
        transformed = (
            apply_pit_levels(values, levels, parameters)
            if recalibrator.mode == "pit"
            else apply_cqr_margins(values, parameters)
        )
        finalized = finalize_quantiles(transformed, variable.kind, variable)
        quantiles[row] = {
            str(level): float(finalized[0, index])
            for index, level in enumerate(row_levels)
        }
        labels[row] = f"recalibrated_{recalibrator.mode}_{scope}"
    return tuple(labels)
