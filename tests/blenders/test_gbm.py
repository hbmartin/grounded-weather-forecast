import numpy as np
import polars as pl
import pytest
from conftest import synthetic_hourly_matrix

from grounded_weather_forecast.blenders import available_methods, get_factory
from grounded_weather_forecast.contracts import ForecastMatrix, hourly_variable
from grounded_weather_forecast.dataset.matrix import to_supervised_slice
from grounded_weather_forecast.metrics.deterministic import mae

lightgbm = pytest.importorskip("lightgbm")

from grounded_weather_forecast.blenders.gbm import (  # noqa: E402
    QUANTILE_LEVELS,
    GbmQuantile,
    GbmStacker,
    build_features,
)

TEMP = hourly_variable("temp_c")


def hour_dependent_bias_matrix(days=40, seed=4):
    """Sources carry an hour-of-day-dependent bias no affine bucket can fix."""
    matrix = synthetic_hourly_matrix(days=days, noise_sd=0.3, seed=seed)
    hours = matrix["valid_hour_local"].to_numpy().astype(float)
    wobble = 4.0 * np.sin(2 * np.pi * hours / 24.0 + 1.0)
    return matrix.with_columns(
        (pl.col("fx__alpha__temp_c") + pl.Series(wobble)).alias("fx__alpha__temp_c"),
        (pl.col("fx__beta__temp_c") + pl.Series(wobble)).alias("fx__beta__temp_c"),
    )


class TestGbmStacker:
    def test_registered(self):
        assert "gbm" in available_methods()

    def test_beats_grounding_on_nonlinear_bias(self):
        matrix = hour_dependent_bias_matrix()
        train = to_supervised_slice(matrix, TEMP)
        grounded = get_factory("grounded_equal_weight")().fit(train)
        gbm = get_factory("gbm")().fit(train)
        grounded_mae = mae(grounded.predict(train.x).point, train.y)
        gbm_mae = mae(gbm.predict(train.x).point, train.y)
        assert gbm_mae < 0.75 * grounded_mae

    def test_state_round_trip(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        fitted = GbmStacker().fit(train)
        restored = GbmStacker.from_state(fitted.to_state())
        np.testing.assert_allclose(
            restored.predict(train.x).point, fitted.predict(train.x).point
        )

    def test_feature_alignment_on_missing_columns(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        fitted = GbmStacker().fit(train)
        stripped = ForecastMatrix.build(
            sources=train.x.sources,
            values=train.x.values,
            lead_hours=train.x.lead_hours,
            features=train.x.features.drop("obs__temp_c"),
        )
        result = fitted.predict(stripped)
        assert result.point.shape == (train.x.n_rows,)
        assert np.isfinite(result.point).all()

    def test_build_features_names(self):
        matrix = synthetic_hourly_matrix(days=2)
        train = to_supervised_slice(matrix, TEMP)
        features, names = build_features(train.x)
        assert features.shape == (train.x.n_rows, len(names))
        assert names[0] == "src__alpha"
        assert "lead_hours" in names
        assert "source_spread" in names
        assert "n_available" in names
        assert "blend_mean" in names

    def test_blend_mean_is_monotone_when_every_other_feature_is_fixed(self):
        matrix = hour_dependent_bias_matrix()
        train = to_supervised_slice(matrix, TEMP)
        fitted = GbmStacker().fit(train)
        features, names = build_features(train.x)
        column = names.index("blend_mean")
        sweep = np.repeat(features[[0]], 50, axis=0)
        base = sweep[0, column]
        sweep[:, column] = np.linspace(base - 5.0, base + 5.0, 50)
        predictions = np.asarray(fitted._booster.predict(sweep))
        assert (np.diff(predictions) >= -1e-9).all()


class TestMinFitRowsFloor:
    def test_abstains_below_floor(self):
        matrix = synthetic_hourly_matrix(days=10, seed=2)
        train = to_supervised_slice(matrix, TEMP)
        stacker = GbmStacker(min_fit_rows=10_000).fit(train)
        result = stacker.predict(train.x)
        assert np.isnan(result.point).all()
        state = stacker.observability_state()
        assert state["fit_status"] == "insufficient_rows"
        assert state["training_rows"] == train.x.n_rows
        assert "model" not in stacker.to_state()

    def test_default_floor_fits_normal_folds(self):
        matrix = synthetic_hourly_matrix(days=10, seed=2)
        train = to_supervised_slice(matrix, TEMP)
        state = GbmStacker().fit(train).observability_state()
        assert state["fit_status"] == "fit"
        assert state["training_rows"] == train.x.n_rows


class TestGbmQuantile:
    def test_registered(self):
        assert "gbm_quantile" in available_methods()

    def test_quantiles_shape_monotone_and_median_point(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        result = get_factory("gbm_quantile")().fit(train).predict(train.x)
        assert result.quantiles is not None
        assert result.quantiles.shape == (train.x.n_rows, len(QUANTILE_LEVELS))
        assert result.quantile_levels == QUANTILE_LEVELS
        assert (np.diff(result.quantiles, axis=1) >= -1e-9).all()
        np.testing.assert_allclose(
            result.point, result.quantiles[:, QUANTILE_LEVELS.index(0.5)]
        )
        # in-sample sanity: the q05-q95 band should cover most of the truth
        inside = (train.y >= result.quantiles[:, 0]) & (
            train.y <= result.quantiles[:, -1]
        )
        assert inside.mean() > 0.6

    def test_state_round_trip(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        fitted = GbmQuantile().fit(train)
        restored = GbmQuantile.from_state(fitted.to_state())
        original = fitted.predict(train.x)
        rebuilt = restored.predict(train.x)
        np.testing.assert_allclose(rebuilt.point, original.point)
        np.testing.assert_allclose(rebuilt.quantiles, original.quantiles)

    def test_state_rejects_booster_level_count_mismatch(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        state = GbmQuantile().fit(train).to_state()
        state["models"] = state["models"][:-1]
        with pytest.raises(ValueError, match="booster count"):
            GbmQuantile.from_state(state)

    def test_empty_persisted_grid_is_not_replaced_by_the_default(self):
        matrix = synthetic_hourly_matrix(days=15, seed=1)
        train = to_supervised_slice(matrix, TEMP)
        state = GbmQuantile().fit(train).to_state()
        state["quantile_levels"] = []
        with pytest.raises(ValueError, match="booster count"):
            GbmQuantile.from_state(state)

    def test_abstains_below_floor(self):
        matrix = synthetic_hourly_matrix(days=10, seed=2)
        train = to_supervised_slice(matrix, TEMP)
        stacker = GbmQuantile(min_fit_rows=10_000).fit(train)
        result = stacker.predict(train.x)
        assert np.isnan(result.point).all()
        assert result.quantiles is None
        assert "models" not in stacker.to_state()
        assert stacker.observability_state()["fit_status"] == "insufficient_rows"


def test_observability_state_is_compact():
    matrix = hour_dependent_bias_matrix()
    train = to_supervised_slice(matrix, TEMP)
    state = get_factory("gbm")().fit(train).observability_state()
    assert "model" not in state
    assert state["num_trees"] > 0
    assert set(state["importance_gain"]) == set(state["feature_names"])
    assert set(state["importance_split"]) == set(state["feature_names"])
    assert "src__alpha" in state["feature_names"]


def _warm_season(matrix, shift=15.0):
    """The same weather, shifted into a month and level training never saw."""
    shifted = [
        "t__temp_c__inst",
        "t__temp_c__mean",
        "obs__temp_c",
        "fx__alpha__temp_c",
        "fx__beta__temp_c",
    ]
    return matrix.with_columns(
        *(pl.col(column) + shift for column in shifted),
        pl.lit(7).alias("valid_month"),
    )


class TestGbmResidual:
    def test_registered_for_continuous_variables_only(self):
        from grounded_weather_forecast.blenders.registry import supports_product
        from grounded_weather_forecast.contracts import Product

        assert "gbm_residual" in available_methods()
        assert supports_product("gbm_residual", Product.HOURLY, TEMP)
        assert not supports_product(
            "gbm_residual", Product.HOURLY, hourly_variable("pop")
        )

    def test_follows_an_unseen_season_the_level_model_cannot(self):
        biases = {"alpha": 2.0, "beta": -1.0}
        train = to_supervised_slice(
            synthetic_hourly_matrix(days=30, biases=biases, seed=3), TEMP
        )
        test = to_supervised_slice(
            _warm_season(synthetic_hourly_matrix(days=5, biases=biases, seed=9)),
            TEMP,
        )
        level = get_factory("gbm")().fit(train)
        residual = get_factory("gbm_residual")().fit(train)
        level_mae = mae(level.predict(test.x).point, test.y)
        residual_mae = mae(residual.predict(test.x).point, test.y)
        assert residual_mae < 1.0
        assert residual_mae < 0.25 * level_mae

    def test_excludes_month_and_round_trips(self):
        from grounded_weather_forecast.blenders.gbm import GbmResidual

        train = to_supervised_slice(synthetic_hourly_matrix(days=15, seed=1), TEMP)
        fitted = GbmResidual().fit(train)
        state = fitted.to_state()
        assert "valid_month" not in state["feature_names"]
        assert state["target"] == "residual_to_blend_mean"
        restored = GbmResidual.from_state(state)
        np.testing.assert_allclose(
            restored.predict(train.x).point, fitted.predict(train.x).point
        )

    def test_no_sources_means_no_forecast(self):
        from grounded_weather_forecast.blenders.gbm import GbmResidual

        train = to_supervised_slice(synthetic_hourly_matrix(days=15, seed=1), TEMP)
        fitted = GbmResidual().fit(train)
        blank = ForecastMatrix.build(
            sources=train.x.sources,
            values=np.full_like(train.x.values, np.nan),
            lead_hours=train.x.lead_hours,
            features=train.x.features,
        )
        assert np.isnan(fitted.predict(blank).point).all()

    def test_abstains_below_floor(self):
        from grounded_weather_forecast.blenders.gbm import GbmResidual

        train = to_supervised_slice(synthetic_hourly_matrix(days=2, seed=1), TEMP)
        fitted = GbmResidual().fit(train)
        assert np.isnan(fitted.predict(train.x).point).all()
        assert fitted.to_state()["fit_status"] == "insufficient_rows"
