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

Only provenance-compatible live scores from one evaluation per method enter a
fit. An I/O or Polars error in pool collection, preparation, or fitting disables
recalibration for the product for the rest of the forecast. A ``ValueError``
from pool collection also disables it. After collection, a fitting or application
``ValueError`` rolls back only the current variable. ``predict`` handles these
errors and keeps the variable's original bands and source labels.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import numpy as np
import polars as pl

from grounded_weather_forecast.blenders.protocol import finalize_quantiles
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    FloatArray,
    MixedProvenanceError,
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
from grounded_weather_forecast.serve.score_pool import (
    CalibrationIntegrityError,
    PoolContext,
    collect_live_pool,
)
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
type _PoolKey = tuple[str, str, frozenset[str]]


@dataclass(frozen=True)
class _VariableFit:
    has_cases: bool
    parameters: FloatArray | None


@dataclass
class _MethodScores:
    rows: pl.DataFrame
    payloads: dict[_Levels, list[str]]
    single_grid: bool
    variable_fits: dict[_Levels, _VariableFit] = field(default_factory=dict)
    matches: dict[_Levels, _Levels | None] = field(default_factory=dict)

    @classmethod
    def from_rows(cls, rows: pl.DataFrame) -> "_MethodScores":
        encoded = rows["quantile_levels_json"].unique()
        payloads = _level_payloads(encoded)
        # Avoid filtering the whole method on each bucket when its rows all match.
        single_grid = len(payloads) == 1 and len(next(iter(payloads.values()))) == len(
            encoded
        )
        return cls(rows, payloads, single_grid)

    def _rows_for_levels(self, levels: _Levels) -> pl.DataFrame:
        if self.single_grid:
            return self.rows
        return self.rows.filter(
            pl.col("quantile_levels_json").is_in(self.payloads[levels])
        )

    def _has_cases(self, levels: _Levels) -> bool:
        if levels in self.variable_fits:
            return self.variable_fits[levels].has_cases
        return (
            next(_valid_cases(self._rows_for_levels(levels), len(levels)), None)
            is not None
        )

    def _close_match(self, expected: _Levels) -> _Levels | None:
        close = [
            levels
            for levels in self.payloads
            if levels != expected
            and len(levels) == len(expected)
            and np.allclose(levels, expected, rtol=1e-5, atol=1e-8)
        ]
        if len(close) > 1:
            close = [levels for levels in close if self._has_cases(levels)]
        return close[0] if len(close) == 1 else None

    def fit(self, expected: _Levels, bucket: str | None, mode: str) -> _Fitted | None:
        if expected not in self.matches:
            if expected in self.payloads:
                fitted = self._fit_levels(expected, bucket, mode)
                if fitted is not None or self.variable_fits[expected].has_cases:
                    self.matches[expected] = expected
                    return fitted
            self.matches[expected] = self._close_match(expected)
        match = self.matches[expected]
        return self._fit_levels(match, bucket, mode) if match is not None else None

    def _fit_levels(
        self, levels: _Levels, bucket: str | None, mode: str
    ) -> _Fitted | None:
        fit_parameters = fit_pit_levels if mode == "pit" else fit_cqr_margins
        fallback = self.variable_fits.get(levels)
        fallback_parameters = fallback.parameters if fallback is not None else None
        if fallback is not None and fallback_parameters is None:
            return None
        if bucket is None and fallback_parameters is not None:
            return levels, fallback_parameters, "variable"
        rows = self._rows_for_levels(levels)
        if bucket is None:
            y, grids = _decode_cases(rows, len(levels))
        else:
            in_bucket = (pl.col("lead_bucket") == bucket).fill_null(value=False)
            bucket_rows = rows.filter(in_bucket)
            if fallback_parameters is not None and bucket_rows.height < MIN_FIT_ROWS:
                return levels, fallback_parameters, "variable"
            y, grids = _decode_cases(bucket_rows, len(levels))
            if y.size >= MIN_FIT_ROWS:
                return levels, fit_parameters(y, grids, levels), "bucket"
            if fallback_parameters is not None:
                return levels, fallback_parameters, "variable"
            donor_y, donor_grids = _decode_cases(rows.filter(~in_bucket), len(levels))
            y = np.concatenate((y, donor_y))
            grids = np.concatenate((grids, donor_grids))

        parameters = (
            fit_parameters(y, grids, levels) if y.size >= MIN_FIT_ROWS else None
        )
        self.variable_fits[levels] = _VariableFit(y.size > 0, parameters)
        return (levels, parameters, "variable") if parameters is not None else None


@dataclass
class QuantileRecalibrator:
    """Per-run cache of fingerprint-compatible fitted level transforms."""

    scores_dir: Path
    product: str
    config: Config
    mode: str
    context: PoolContext | None = None
    # Retain raw rows for the active variable and fitted parameters for the run.
    _pool_key: _PoolKey | None = None
    _pool: pl.DataFrame | None = None
    _methods: dict[str, _MethodScores] = field(default_factory=dict)
    _fits: dict[tuple[_PoolKey, str, str | None, _Levels], _Fitted | None] = field(
        default_factory=dict
    )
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
        pool_key = (variable.name, semantics.value, method_ids)
        key = (pool_key, method_id, lead_bucket, levels)
        if key not in self._fits:
            try:
                method = self._method_scores(
                    pool_key, variable, semantics, method_ids, method_id
                )
                self._fits[key] = (
                    method.fit(levels, lead_bucket, self.mode)
                    if method is not None
                    else None
                )
            except (OSError, pl.exceptions.PolarsError):
                self._disabled = True
                self._pool = None
                self._methods.clear()
                raise  # The caller discards the variable's staged bands and labels.
        return self._fits[key]

    def _method_scores(
        self,
        key: _PoolKey,
        variable: VariableSpec,
        semantics: TruthSemantics,
        method_ids: frozenset[str],
        method_id: str,
    ) -> _MethodScores | None:
        if key != self._pool_key:
            self._pool_key = key
            self._pool = None
            self._methods.clear()
            try:
                self._pool = self._collect(variable, semantics, method_ids)
            except (MixedProvenanceError, CalibrationIntegrityError):
                raise
            except (OSError, ValueError, pl.exceptions.PolarsError):
                self._disabled = True
                return None
        if self._pool is None:
            return None
        if method_id not in self._methods:
            rows = self._pool.filter(pl.col("method_id") == method_id)
            self._methods[method_id] = _MethodScores.from_rows(rows)
        return self._methods[method_id]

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


def _level_payloads(encoded: pl.Series) -> dict[_Levels, list[str]]:
    payloads: dict[_Levels, list[str]] = {}
    for payload in encoded:
        try:
            levels = decode_score_levels(payload)
        except (InvalidScoreQuantilesError,):  # noqa: B013 -- reject only this payload
            continue
        if levels:
            payloads.setdefault(levels, []).append(payload)
    return payloads


def _valid_cases(rows: pl.DataFrame, width: int) -> Iterator[tuple[float, list[float]]]:
    for truth, payload in rows.select("y_true", "quantiles_json").iter_rows():
        try:
            grid = decode_score_grid(payload, width)
        except (InvalidScoreQuantilesError,):  # noqa: B013 -- keep other fit rows
            continue
        if isfinite(truth) and all(map(isfinite, grid)):
            yield truth, grid


def _decode_cases(rows: pl.DataFrame, width: int) -> tuple[FloatArray, FloatArray]:
    y = np.empty(rows.height, dtype=np.float64)
    grids = np.empty((rows.height, width), dtype=np.float64)
    count = 0
    for truth, grid in _valid_cases(rows, width):
        y[count] = truth
        grids[count] = grid
        count += 1
    return y[:count], grids[:count]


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
    """Commit transformed native quantile rows after every row succeeds.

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
    updated = quantiles.copy()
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
        updated[row] = {
            str(level): float(finalized[0, index])
            for index, level in enumerate(row_levels)
        }
        labels[row] = f"recalibrated_{recalibrator.mode}_{scope}"
    quantiles[:] = updated
    return tuple(labels)
