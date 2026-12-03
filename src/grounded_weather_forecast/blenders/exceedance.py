"""Ensemble member exceedance as a probability of precipitation.

Vendor PoP is a probability-shaped score; the fraction of an ensemble's
members at or above the PoP threshold is a probability by construction, for
exactly the event the matrix scores (``[dataset].pop_threshold_mm``, hourly or
on the local-day total). The ensemble ingest stores it as
``ens__{model}__precip_mm__pexc`` (hourly) and
``ens__{model}__precip_sum_mm__pexc`` (member day sums, daily).

- ``ens_exceedance_pop`` serves the mean across models as-is.
- ``ens_exceedance_platt`` passes the same mean through the per-bucket Platt
  map of ``pop_calibration``, which stays the identity until a bucket holds
  enough wet and dry labels: members under-disperse, and a 0.254 mm
  threshold at a mountain station is sensitive to orographic under-forecast.

Both abstain (NaN) wherever no model reports, so the coverage bar keeps them
out of slices before the forward-only stores fill.
"""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import polars as pl

from grounded_weather_forecast.blenders.pop_calibration import PopCalibrator
from grounded_weather_forecast.blenders.protocol import finalize_point, masked_average
from grounded_weather_forecast.blenders.registry import register
from grounded_weather_forecast.contracts import (
    BlendResult,
    ForecastMatrix,
    Product,
    SupervisedSlice,
    TargetKind,
    VariableSpec,
)

EXCEEDANCE_VARIABLES = frozenset({"pop"})
_PRECIP_FEATURE = {Product.HOURLY: "precip_mm", Product.DAILY: "precip_sum_mm"}


def exceedance_columns(x: ForecastMatrix) -> list[str]:
    """The member-exceedance feature columns for the matrix's product, sorted."""
    if (variable := _PRECIP_FEATURE.get(x.product)) is None:
        return []
    suffix = f"__{variable}__pexc"
    return sorted(
        column
        for column in x.features.columns
        if column.startswith("ens__") and column.endswith(suffix)
    )


def exceedance_matrix(x: ForecastMatrix) -> ForecastMatrix:
    """Each model's exceedance fraction as a source, NaN where it is absent."""
    columns = exceedance_columns(x)
    values = (
        x.features.select(columns)
        .cast(dict.fromkeys(columns, pl.Float64))  # type: ignore[arg-type]
        .to_numpy()
        .astype(np.float64)
        if columns
        else np.empty((x.n_rows, 0))
    )
    return ForecastMatrix.build(
        sources=tuple(f"ens:{column.split('__')[1]}" for column in columns),
        values=values,
        lead_hours=x.lead_hours,
        features=x.features,
        product=x.product,
    )


@dataclass
class EnsembleExceedancePop:
    """Mean member-exceedance fraction across the reporting models."""

    method_id: str = "ens_exceedance_pop"
    _variable: VariableSpec | None = None

    def fit(self, train: SupervisedSlice) -> Self:
        self._variable = train.variable
        return self

    def predict(self, x: ForecastMatrix) -> BlendResult:
        members = exceedance_matrix(x)
        point = masked_average(members.values, members.availability)
        return BlendResult(
            point=finalize_point(point, TargetKind.PROBABILITY, self._variable)
        )

    def to_state(self) -> dict[str, object]:
        return {"method_id": self.method_id, "input": "mean ens__*__pexc"}


@dataclass
class EnsembleExceedancePlatt:
    """Per-bucket Platt recalibration of the mean member exceedance."""

    method_id: str = "ens_exceedance_platt"
    _inner: PopCalibrator = field(
        default_factory=lambda: PopCalibrator("pop_platt", require_bucket_support=True)
    )

    def fit(self, train: SupervisedSlice) -> Self:
        self._inner.fit(
            SupervisedSlice(
                x=exceedance_matrix(train.x),
                y=train.y,
                variable=train.variable,
                source_kind=train.source_kind,
            )
        )
        return self

    def predict(self, x: ForecastMatrix) -> BlendResult:
        return self._inner.predict(exceedance_matrix(x))

    def to_state(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "input": "mean ens__*__pexc",
            "calibration": self._inner.to_state(),
        }


register("ens_exceedance_pop", EnsembleExceedancePop, variables=EXCEEDANCE_VARIABLES)
register(
    "ens_exceedance_platt", EnsembleExceedancePlatt, variables=EXCEEDANCE_VARIABLES
)
