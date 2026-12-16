import numpy as np
import polars as pl
import pytest
from conftest import synthetic_hourly_matrix

from grounded_weather_forecast.blenders import get_factory
from grounded_weather_forecast.blenders.grounding import (
    BIAS_ONLY,
    FREE_SLOPE,
    AffineGrounding,
    fit_affine,
    fit_ratio,
)
from grounded_weather_forecast.blenders.registry import supports_product
from grounded_weather_forecast.contracts import (
    Product,
    TruthSemantics,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.dataset.matrix import (
    to_supervised_slice,
    truth_column_for,
)
from grounded_weather_forecast.metrics.deterministic import mae

TEMP = hourly_variable("temp_c")


class TestFitAffine:
    def test_free_slope_recovers_bias_and_scale(self):
        rng = np.random.default_rng(0)
        x = rng.normal(10, 5, 500)
        y = 2.0 + 0.9 * x + rng.normal(0, 0.01, 500)
        intercept, slope = fit_affine(x, y, FREE_SLOPE)
        assert intercept == pytest.approx(2.0, abs=0.05)
        assert slope == pytest.approx(0.9, abs=0.01)

    def test_bias_only_is_the_default(self):
        rng = np.random.default_rng(0)
        x = rng.normal(10, 5, 500)
        y = x - 3.0 + rng.normal(0, 0.01, 500)
        intercept, slope = fit_affine(x, y)
        assert slope == 1.0
        assert intercept == pytest.approx(-3.0, abs=0.05)

    def test_bias_only_ignores_slope_and_removes_mean_error(self):
        rng = np.random.default_rng(1)
        x = rng.normal(10, 5, 500)
        y = 2.0 + 0.5 * x  # a real slope the bias-only fit must not chase
        intercept, slope = fit_affine(x, y, BIAS_ONLY)
        assert slope == 1.0
        # the correction still removes the training bias exactly
        assert float(np.mean(intercept + slope * x - y)) == pytest.approx(0.0, abs=1e-9)

    def test_shrinkage_interpolates(self):
        rng = np.random.default_rng(2)
        x = rng.normal(10, 5, 500)
        y = 2.0 + 0.6 * x + rng.normal(0, 0.01, 500)
        _, half = fit_affine(x, y, 0.5)
        assert half == pytest.approx(0.8, abs=0.01)  # halfway between 1.0 and 0.6

    def test_thin_data_is_identity(self):
        assert fit_affine(np.ones(5), np.ones(5), FREE_SLOPE) == (0.0, 1.0)

    def test_degenerate_variance_is_identity(self):
        x = np.full(100, 7.0)
        y = np.arange(100.0)
        assert fit_affine(x, y, FREE_SLOPE) == (0.0, 1.0)


class TestSeasonalRegimeShift:
    """The reason bias-only is the default: a free slope shrinks toward the
    training mean, so a seasonally unrepresentative training window makes the
    correction re-introduce the very bias it exists to remove."""

    def make(self, level, n=800, seed=3):
        rng = np.random.default_rng(seed)
        truth = rng.normal(level, 4.0, n)
        forecast = truth + rng.normal(2.0, 3.0, n)  # +2 warm bias, noisy
        return forecast, truth

    def test_free_slope_injects_bias_under_regime_shift(self):
        warm_x, warm_y = self.make(level=21.0)  # summer training window
        cold_x, cold_y = self.make(level=13.0, seed=4)  # cooler test window

        affine = fit_affine(warm_x, warm_y, FREE_SLOPE)
        bias_only = fit_affine(warm_x, warm_y, BIAS_ONLY)
        assert affine[1] < 0.95  # regression dilution: slope lands below 1

        affine_bias = float(np.mean(affine[0] + affine[1] * cold_x - cold_y))
        bias_only_bias = float(np.mean(bias_only[0] + bias_only[1] * cold_x - cold_y))
        raw_bias = float(np.mean(cold_x - cold_y))
        assert abs(bias_only_bias) < 0.3  # level-shift equivariant: still clean
        assert affine_bias > 1.0  # tilted toward the warm training mean
        assert abs(bias_only_bias) < abs(raw_bias)  # and it beat no correction


class TestAffineGrounding:
    def test_removes_known_bias(self):
        matrix = synthetic_hourly_matrix(
            days=30, biases={"alpha": 4.0, "beta": -2.0}, noise_sd=0.2
        )
        train = to_supervised_slice(matrix, TEMP)
        grounding = AffineGrounding().fit(train)
        corrected = grounding.transform(train.x)
        raw_bias_alpha = float(np.nanmean(train.x.values[:, 0] - train.y))
        corrected_bias_alpha = float(np.nanmean(corrected[:, 0] - train.y))
        assert abs(raw_bias_alpha) > 3.5
        assert abs(corrected_bias_alpha) < 0.2
        corrected_bias_beta = float(np.nanmean(corrected[:, 1] - train.y))
        assert abs(corrected_bias_beta) < 0.2

    def test_unknown_source_passes_through(self):
        matrix = synthetic_hourly_matrix(days=10)
        train = to_supervised_slice(matrix, TEMP)
        grounding = AffineGrounding().fit(train)
        renamed = to_supervised_slice(matrix, TEMP)
        object.__setattr__(renamed.x, "sources", ("ghost_a", "ghost_b"))
        untouched = grounding.transform(renamed.x)
        np.testing.assert_array_equal(untouched, renamed.x.values)

    def test_state_is_json_shaped(self):
        matrix = synthetic_hourly_matrix(days=15)
        train = to_supervised_slice(matrix, TEMP)
        state = AffineGrounding().fit(train).to_state()
        assert set(state) == {"alpha", "beta"}
        assert len(state["alpha"]["global"]) == 2


class TestGroundedBlenders:
    def test_grounding_beats_raw_equal_weight_on_biased_sources(self):
        matrix = synthetic_hourly_matrix(
            days=40, biases={"alpha": 4.0, "beta": 3.0}, noise_sd=0.3, seed=5
        )
        train = to_supervised_slice(matrix, TEMP)
        raw = get_factory("equal_weight")().fit(train).predict(train.x)
        grounded = get_factory("grounded_equal_weight")().fit(train).predict(train.x)
        assert mae(grounded.point, train.y) < 0.5 * mae(raw.point, train.y)

    def test_inverse_mse_downweights_noisy_source(self):
        matrix = synthetic_hourly_matrix(
            days=40,
            noise_sd={"alpha": 4.0, "beta": 0.3},
            seed=6,
        )
        train = to_supervised_slice(matrix, TEMP)
        equal = get_factory("grounded_equal_weight")().fit(train).predict(train.x)
        weighted = get_factory("inverse_mse")().fit(train).predict(train.x)
        assert mae(weighted.point, train.y) < mae(equal.point, train.y)


class TestMedianIntercept:
    def test_median_resists_one_sided_spikes(self):
        rng = np.random.default_rng(5)
        x = rng.normal(10, 5, 500)
        spikes = np.where(rng.random(500) < 0.1, 12.0, 0.0)  # asymmetric noise
        y = x + 2.0 + spikes
        median_intercept, slope = fit_affine(x, y, intercept="median")
        mean_intercept, _ = fit_affine(x, y)
        assert slope == 1.0
        assert median_intercept == pytest.approx(2.0, abs=0.05)
        assert mean_intercept > 3.0  # the mean chased the spikes

    def test_median_requires_bias_only(self):
        x = np.arange(100.0)
        with pytest.raises(ValueError, match="median intercept"):
            fit_affine(x, x, 0.5, "median")

    def test_thin_data_is_identity(self):
        x = np.ones(5)
        assert fit_affine(x, x + 3.0, intercept="median") == (0.0, 1.0)

    def test_registered_variant_removes_bias(self):
        matrix = synthetic_hourly_matrix(
            days=20, biases={"alpha": 2.0, "beta": 2.0}, noise_sd=0.3
        )
        train = to_supervised_slice(matrix, TEMP)
        blender = get_factory("grounded_median_equal_weight")().fit(train)
        point = blender.predict(train.x).point
        assert abs(float(np.nanmean(point - train.y))) < 0.3


class TestInverseMae:
    def test_downweights_noisy_source(self):
        matrix = synthetic_hourly_matrix(
            days=40, noise_sd={"alpha": 4.0, "beta": 0.3}, seed=7
        )
        train = to_supervised_slice(matrix, TEMP)
        equal = get_factory("grounded_equal_weight")().fit(train).predict(train.x)
        weighted = get_factory("inverse_mae")().fit(train).predict(train.x)
        assert mae(weighted.point, train.y) < mae(equal.point, train.y)


PRECIP = hourly_variable("precip_mm")


def precip_matrix(days: int = 30) -> pl.DataFrame:
    """Mostly dry hours; on storm days alpha forecasts half the rain, beta 80%."""
    base = synthetic_hourly_matrix(days=days)
    storm = (pl.col("valid_time").dt.day() % 7 == 0) & (pl.col("valid_hour_local") < 6)
    truth = pl.when(storm).then(2.0).otherwise(0.0)
    return base.drop(
        [column for column in base.columns if "temp_c" in column]
    ).with_columns(
        truth.alias(truth_column_for(PRECIP, TruthSemantics.INSTANTANEOUS)),
        (truth * 0.5).alias("fx__alpha__precip_mm"),
        (truth * 0.8).alias("fx__beta__precip_mm"),
    )


class TestRatioGrounding:
    def test_ratio_of_totals_is_shrunk_toward_one(self):
        x = np.array([0.0, 1.0, 0.0, 1.0])
        y = np.array([0.0, 2.0, 0.0, 2.0])
        days = np.array([1, 1, 2, 3])
        # Two wet days at ratio 2: weight 2 / (2 + 10).
        assert fit_ratio(x, y, days, min_rows=1) == pytest.approx((0.0, 1.0 + 2 / 12))

    def test_dry_training_is_identity(self):
        assert fit_ratio(np.zeros(50), np.zeros(50)) == (0.0, 1.0)

    def test_extreme_ratios_are_clipped(self):
        x = np.full(200, 0.1)
        y = np.full(200, 10.0)
        _, slope = fit_ratio(x, y, np.arange(200), min_rows=1)
        assert slope == pytest.approx(1.0 + (200 / 210) * 3.0)

    def test_additive_fit_would_invent_rain(self):
        """The defect this replaces: a positive intercept on dry rows."""
        train = to_supervised_slice(precip_matrix(), PRECIP)
        intercept, _ = fit_affine(train.x.values[:, 0], train.y)
        assert intercept > 0.0

    def test_dry_consensus_stays_dry(self):
        train = to_supervised_slice(precip_matrix(), PRECIP)
        grounding = AffineGrounding().fit(train)
        corrected = grounding.transform(train.x)
        dry = (train.x.values == 0.0) & train.x.availability
        assert dry.any()
        np.testing.assert_array_equal(corrected[dry], 0.0)
        wet = (train.x.values > 0.0) & train.x.availability
        assert (corrected[wet] > train.x.values[wet]).all()

    def test_grounded_blend_serves_zero_when_every_source_is_dry(self):
        matrix = precip_matrix()
        train = to_supervised_slice(matrix, PRECIP)
        blender = get_factory("grounded_equal_weight")().fit(train)
        dry = to_supervised_slice(
            matrix.with_columns(
                pl.lit(0.0).alias("fx__alpha__precip_mm"),
                pl.lit(0.0).alias("fx__beta__precip_mm"),
            ),
            PRECIP,
        )
        np.testing.assert_array_equal(blender.predict(dry.x).point, 0.0)

    def test_temperature_keeps_the_additive_bias(self):
        train = to_supervised_slice(
            synthetic_hourly_matrix(days=20, biases={"alpha": 3.0, "beta": 0.0}), TEMP
        )
        corrected = AffineGrounding().fit(train).transform(train.x)
        assert float(np.nanmean(corrected[:, 0] - train.y)) == pytest.approx(
            0.0, abs=0.2
        )


@pytest.mark.parametrize(
    "method_id",
    [
        "affine_equal_weight",
        "conformal_ewma",
        "ewma_daily10_equal_weight",
        "ewma_daily40_equal_weight",
        "ewma_grounded_equal_weight",
        "ewma_inverse_mae",
        "grounded_median_equal_weight",
        "harmonic_grounded_equal_weight",
    ],
)
def test_amount_duplicates_and_additive_grounding_are_withheld(method_id):
    assert not supports_product(method_id, Product.HOURLY, PRECIP)
    assert not supports_product(
        method_id, Product.DAILY, daily_variable("precip_sum_mm")
    )
    assert supports_product(method_id, Product.HOURLY, TEMP)


def test_daily_ratio_counts_forecast_dates_not_issues():
    """Many issues forecast the same date; the wet-day count must not see them."""
    variable = daily_variable("precip_sum_mm")
    dates = np.repeat(np.arange(30), 24).astype("datetime64[D]")
    truth = np.where(np.arange(dates.shape[0]) // 24 % 10 == 0, 4.0, 0.0)
    frame = pl.DataFrame(
        {
            "issue_time": np.arange(dates.shape[0])
            .astype("datetime64[h]")
            .astype("datetime64[us]"),
            "forecast_date": dates,
            "lead_days": np.zeros(dates.shape[0], dtype=np.int64),
            "source_kind": ["live"] * dates.shape[0],
            truth_column_for(variable, TruthSemantics.INSTANTANEOUS): truth,
            "fxd__alpha__precip_sum_mm": truth / 2.0,
        }
    )
    train = to_supervised_slice(frame, variable, daily=True)
    state = AffineGrounding().fit(train).to_state()
    # Three wet dates at ratio 2: weight 3 / (3 + 10), not 72 / 82.
    assert state["alpha"]["global"] == pytest.approx([0.0, 1.0 + 3 / 13])
