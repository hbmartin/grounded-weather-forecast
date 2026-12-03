"""Orographic scaling of the provider-mean precipitation amount.

Gridded models smooth the San Bernardino Mountains' south face, so they
under-forecast how much of a storm's water reaches a gauge on it. Over 190 wet
days in 2022-2026 the Crestline 1.4 ESE CoCoRaHS gauge caught 1.24x the
Open-Meteo ``best_match`` forecast at its own coordinates (90% bootstrap
interval 1.16-1.34, every full water year 1.09-1.31; see
``scripts/orographic_prior.py`` and docs/research/orographic-prior-2026-11-30.md).

``orographic_equal_weight`` multiplies the equal-weight provider mean by one
scale per fit, the ratio of observed to forecast totals over the training
rows, shrunk toward that prior:

    scale = (sum y + prior_scale * PRIOR_FORECAST_MM) / (sum x + PRIOR_FORECAST_MM)

Sums run over distinct targets (valid hours or local days), each averaged over
the issues that forecast it, so the prior is worth the same 100 mm of forecast
rain hourly and daily. A dry training window therefore serves the prior, and a
wet season moves it toward the station. A ratio of totals weights storms by
size, which is what an amount bias is; dry-dry rows add nothing to it.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
import polars as pl

from grounded_weather_forecast.blenders.protocol import finalize_point, masked_average
from grounded_weather_forecast.blenders.registry import register
from grounded_weather_forecast.contracts import (
    OROGRAPHIC_SCALE_BOUNDS,
    BlendResult,
    FloatArray,
    ForecastMatrix,
    Product,
    SupervisedSlice,
    TargetKind,
    VariableSpec,
)

OROGRAPHIC_METHOD_ID = "orographic_equal_weight"
PRIOR_FORECAST_MM = 100.0
MIN_SCALE, MAX_SCALE = OROGRAPHIC_SCALE_BOUNDS
OROGRAPHIC_VARIABLES = frozenset({"precip_mm", "precip_sum_mm"})


def _target_key(x: ForecastMatrix) -> pl.Series:
    column = "forecast_date" if x.product is Product.DAILY else "valid_time"
    if column in x.features.columns:
        return x.features[column]
    return pl.Series(np.arange(x.n_rows))


def target_totals(x: ForecastMatrix, y: FloatArray) -> tuple[float, float]:
    """(observed, forecast) totals over distinct targets with both present."""
    paired = pl.DataFrame(
        {
            "target": _target_key(x),
            "forecast": masked_average(x.values, x.availability),
            "observed": y,
        }
    ).filter(pl.col("forecast").is_finite() & pl.col("observed").is_finite())
    if paired.is_empty():
        return 0.0, 0.0
    per_target = paired.group_by("target").agg(
        pl.col("observed").mean(), pl.col("forecast").mean()
    )
    return float(per_target["observed"].sum()), float(per_target["forecast"].sum())


def shrunk_scale(observed_mm: float, forecast_mm: float, prior_scale: float) -> float:
    scale = (observed_mm + prior_scale * PRIOR_FORECAST_MM) / (
        forecast_mm + PRIOR_FORECAST_MM
    )
    return float(np.clip(scale, MIN_SCALE, MAX_SCALE))


@dataclass
class OrographicEqualWeight:
    """Equal-weight provider precipitation times a shrunk orographic scale."""

    method_id: str = OROGRAPHIC_METHOD_ID
    prior_scale: float | None = None
    scale: float | None = None
    _observed_mm: float = 0.0
    _forecast_mm: float = 0.0
    _variable: VariableSpec | None = None

    def fit(self, train: SupervisedSlice) -> Self:
        self._variable = train.variable
        if self.prior_scale is not None:
            self._observed_mm, self._forecast_mm = target_totals(train.x, train.y)
            self.scale = shrunk_scale(
                self._observed_mm, self._forecast_mm, self.prior_scale
            )
        return self

    def predict(self, x: ForecastMatrix) -> BlendResult:
        point = (
            masked_average(x.values, x.availability) * self.scale
            if self.scale is not None
            else np.full(x.n_rows, np.nan)
        )
        return BlendResult(
            point=finalize_point(point, TargetKind.CONTINUOUS, self._variable)
        )

    def to_state(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "scale": self.scale,
            "prior_scale": self.prior_scale,
            "prior_forecast_mm": PRIOR_FORECAST_MM,
            "observed_mm": self._observed_mm,
            "forecast_mm": self._forecast_mm,
        }


register(OROGRAPHIC_METHOD_ID, OrographicEqualWeight, variables=OROGRAPHIC_VARIABLES)
