"""Ensemble means appended as daily sources at long leads."""

import numpy as np
import polars as pl
import pytest

from grounded_weather_forecast.blenders import get_factory
from grounded_weather_forecast.blenders.ensemble_sources import (
    ENSEMBLE_MIN_LEAD_HOURS,
)
from grounded_weather_forecast.blenders.registry import supports_product
from grounded_weather_forecast.contracts import (
    ForecastMatrix,
    Product,
    SourceKind,
    SupervisedSlice,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.metrics.deterministic import mae

TMAX = daily_variable("temp_max_c")
ENS = "ens__gefs__temp_max_c__mean"


def ensemble_slice(n=600, seed=5, ens_rows=None):
    """Providers lose skill with lead; a cold-biased ensemble mean does not."""
    rng = np.random.default_rng(seed)
    lead_days = rng.integers(0, 10, n)
    truth = 25.0 + rng.normal(0.0, 4.0, n)
    provider_sd = 0.5 + 0.6 * lead_days
    values = np.column_stack(
        [truth + 1.0 + rng.normal(0.0, provider_sd) for _ in range(2)]
    )
    ensemble = truth - 2.0 + rng.normal(0.0, 0.8, n)
    if ens_rows is not None:
        ensemble[ens_rows:] = np.nan
    x = ForecastMatrix.build(
        sources=("p0", "p1"),
        values=values,
        lead_hours=lead_days * 24.0,
        features=pl.DataFrame({ENS: ensemble, "valid_hour_local": [0] * n}),
        product=Product.DAILY,
    )
    return SupervisedSlice(x=x, y=truth, variable=TMAX, source_kind=SourceKind.LIVE)


def with_features(train, features):
    x = ForecastMatrix.build(
        sources=train.x.sources,
        values=train.x.values,
        lead_hours=train.x.lead_hours,
        features=features,
        product=Product.DAILY,
    )
    return SupervisedSlice(
        x=x, y=train.y, variable=train.variable, source_kind=train.source_kind
    )


class TestEnsembleAugmentedGrounded:
    def test_scoped_to_daily_temperature_extremes(self):
        assert supports_product("ens_grounded_equal_weight", Product.DAILY, TMAX)
        assert not supports_product(
            "ens_grounded_equal_weight", Product.HOURLY, hourly_variable("temp_c")
        )

    def test_grounded_ensemble_wins_at_long_leads_only(self):
        train = ensemble_slice()
        augmented = get_factory("ens_grounded_equal_weight")().fit(train)
        baseline = get_factory("grounded_equal_weight")().fit(train)
        point = augmented.predict(train.x).point
        base = baseline.predict(train.x).point
        long_lead = train.x.lead_hours >= ENSEMBLE_MIN_LEAD_HOURS
        assert mae(point[long_lead], train.y[long_lead]) < 0.8 * mae(
            base[long_lead], train.y[long_lead]
        )
        np.testing.assert_allclose(point[~long_lead], base[~long_lead])
        state = augmented.to_state()
        assert state["ensemble_columns"] == [ENS]

    def test_unseen_ensemble_never_passes_through_ungrounded(self):
        train = ensemble_slice()
        without = with_features(train, train.x.features.drop(ENS))
        fitted = get_factory("ens_grounded_equal_weight")().fit(without)
        baseline = get_factory("grounded_equal_weight")().fit(without)
        np.testing.assert_allclose(
            fitted.predict(train.x).point, baseline.predict(train.x).point
        )

    def test_thin_ensemble_history_is_not_appended(self):
        train = ensemble_slice(ens_rows=20)
        fitted = get_factory("ens_grounded_equal_weight")().fit(train)
        assert fitted.to_state()["ensemble_columns"] == []

    def test_missing_at_predict_time_falls_back_to_providers(self):
        train = ensemble_slice()
        fitted = get_factory("ens_grounded_equal_weight")().fit(train)
        stripped = with_features(train, train.x.features.drop(ENS))
        point = fitted.predict(stripped.x).point
        assert np.isfinite(point).all()

    @pytest.mark.parametrize(
        "method_id",
        ["ens_grounded_equal_weight", "daily_marginal_emos", "daily_path_extreme"],
    )
    def test_daily_methods_invariant_to_all_nan_source(self, method_id):
        """The registry-wide ghost-source check skips daily-only methods."""
        train = ensemble_slice()
        baseline = get_factory(method_id)().fit(train).predict(train.x).point
        x = train.x
        padded = ForecastMatrix.build(
            sources=(*x.sources, "ghost"),
            values=np.column_stack([x.values, np.full(x.n_rows, np.nan)]),
            lead_hours=x.lead_hours,
            features=x.features,
            product=Product.DAILY,
        )
        refit = get_factory(method_id)().fit(
            SupervisedSlice(
                x=padded, y=train.y, variable=TMAX, source_kind=SourceKind.LIVE
            )
        )
        np.testing.assert_allclose(
            refit.predict(padded).point, baseline, equal_nan=True
        )
