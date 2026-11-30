"""Ensemble means as extra daily sources at long leads.

Past about four days a single deterministic run's errors are dominated by
unpredictable synoptic detail, which an ensemble mean averages away. The
daily matrix carries each ensemble model's local-day extremes of its hourly
mean temperature (``ens__{model}__temp_{max,min}_c__mean``); this blender
appends them as sources on rows at or beyond ``ENSEMBLE_MIN_LEAD_HOURS`` and
then delegates to the bias-only grounded equal weight, so every appended
source gets its own per-lead-bucket offset like any provider.

Only models with enough long-lead training rows are appended, and only those
are read at predict time: an ungrounded ensemble source (the max of a mean
path runs cold on highs) must never pass through into the blend.
"""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import polars as pl

from grounded_weather_forecast.blenders.combine import GroundedEqualWeight
from grounded_weather_forecast.blenders.registry import register
from grounded_weather_forecast.contracts import (
    BlendResult,
    FloatArray,
    ForecastMatrix,
    SupervisedSlice,
)

ENSEMBLE_MIN_LEAD_HOURS = 96.0
ENSEMBLE_MIN_TRAINING_ROWS = 30
ENSEMBLE_DAILY_VARIABLES = frozenset({"temp_max_c", "temp_min_c"})


def ensemble_columns(x: ForecastMatrix, variable_name: str) -> list[str]:
    """The daily ensemble-mean feature columns for one variable, sorted."""
    suffix = f"__{variable_name}__mean"
    return sorted(
        column
        for column in x.features.columns
        if column.startswith("ens__") and column.endswith(suffix)
    )


def _long_lead_block(x: ForecastMatrix, columns: tuple[str, ...]) -> FloatArray:
    """The columns as values, blanked below the long-lead threshold."""
    if not columns:
        return np.empty((x.n_rows, 0))
    block = (
        x.features.select(columns)
        .cast(dict.fromkeys(columns, pl.Float64))  # type: ignore[arg-type]
        .to_numpy()
        .astype(np.float64)
    )
    block[x.lead_hours < ENSEMBLE_MIN_LEAD_HOURS] = np.nan
    return block


def _augmented(x: ForecastMatrix, columns: tuple[str, ...]) -> ForecastMatrix:
    block = _long_lead_block(x, columns)
    return ForecastMatrix(
        sources=(*x.sources, *(f"ens:{column.split('__')[1]}" for column in columns)),
        values=np.column_stack([x.values, block]),
        availability=np.column_stack([x.availability, ~np.isnan(block)]),
        lead_hours=x.lead_hours,
        features=x.features,
        product=x.product,
    )


@dataclass
class EnsembleAugmentedGrounded:
    """Grounded equal weight over providers plus long-lead ensemble means."""

    method_id: str = "ens_grounded_equal_weight"
    _columns: tuple[str, ...] = ()
    _inner: GroundedEqualWeight = field(default_factory=GroundedEqualWeight)

    def fit(self, train: SupervisedSlice) -> Self:
        candidates = tuple(ensemble_columns(train.x, train.variable.name))
        block = _long_lead_block(train.x, candidates)
        rows = np.isfinite(block).sum(axis=0)
        self._columns = tuple(
            column
            for column, count in zip(candidates, rows, strict=True)
            if count >= ENSEMBLE_MIN_TRAINING_ROWS
        )
        augmented = SupervisedSlice(
            x=_augmented(train.x, self._columns),
            y=train.y,
            variable=train.variable,
            source_kind=train.source_kind,
        )
        self._inner = GroundedEqualWeight(method_id=self.method_id).fit(augmented)
        return self

    def predict(self, x: ForecastMatrix) -> BlendResult:
        present = tuple(column for column in self._columns if column in x.features)
        return self._inner.predict(_augmented(x, present))

    def to_state(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "ensemble_columns": list(self._columns),
            "min_lead_hours": ENSEMBLE_MIN_LEAD_HOURS,
            "grounding": self._inner.to_state()["grounding"],
        }


register(
    "ens_grounded_equal_weight",
    EnsembleAugmentedGrounded,
    variables=ENSEMBLE_DAILY_VARIABLES,
)
