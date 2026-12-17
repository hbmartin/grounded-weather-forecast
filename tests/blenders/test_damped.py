"""Damped blend: alpha must follow where provider skill actually lives.

The fixture gives truth a per-valid-time weather anomaly the providers track
(climatology cannot), then destroys provider signal beyond 24 h — so the
fitted damping must stay near 1 at short leads and collapse toward
climatology in the far bucket.
"""

import numpy as np
import polars as pl
import pytest
from conftest import synthetic_hourly_matrix

from grounded_weather_forecast.blenders import available_methods, get_factory
from grounded_weather_forecast.blenders.baselines import HarmonicClimatology
from grounded_weather_forecast.blenders.damped import _ALPHA_GRID, DampedBlend
from grounded_weather_forecast.contracts import (
    ForecastMatrix,
    Product,
    SourceKind,
    SupervisedSlice,
    VariableSpec,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.dataset.matrix import to_supervised_slice
from grounded_weather_forecast.metrics.deterministic import mae

TEMP = hourly_variable("temp_c")
PRECIP = hourly_variable("precip_mm")
FX_COLUMNS = ("fx__alpha__temp_c", "fx__beta__temp_c")
TRUTH_COLUMNS = ("t__temp_c__inst", "t__temp_c__mean")


def weather_matrix(days=30, seed=3, far_noise_sd=8.0):
    """Anomaly-tracking providers that turn to noise beyond 24 h lead."""
    matrix = synthetic_hourly_matrix(days=days, noise_sd=0.3, seed=seed)
    rng = np.random.default_rng(seed + 1)
    times = matrix["valid_time"].unique().sort()
    anomaly = pl.DataFrame(
        {"valid_time": times, "anomaly": rng.normal(0.0, 3.0, times.len())}
    )
    matrix = (
        matrix.join(anomaly, on="valid_time")
        .with_columns(
            *(
                (pl.col(column) + pl.col("anomaly")).alias(column)
                for column in (*FX_COLUMNS, *TRUTH_COLUMNS)
            )
        )
        .drop("anomaly")
    )
    far = pl.col("lead_hours") > 24.0
    far_noise = rng.normal(0.0, far_noise_sd, matrix.height)
    return matrix.with_columns(
        *(
            pl.when(far)
            .then(pl.col(column) + pl.Series(far_noise))
            .otherwise(pl.col(column))
            .alias(column)
            for column in FX_COLUMNS
        )
    )


class TestDampedBlend:
    def test_registered(self):
        assert "damped_grounded_equal_weight" in available_methods()

    def test_alpha_collapses_where_providers_break(self):
        train = to_supervised_slice(weather_matrix(), TEMP)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        alpha = fitted.to_state()["alpha"]["buckets"]
        assert alpha["12-24h"] > 0.8
        assert alpha["24-48h"] < 0.5
        assert alpha["24-48h"] < alpha["12-24h"]

    def test_beats_base_when_far_leads_are_noise(self):
        train = to_supervised_slice(weather_matrix(seed=5), TEMP)
        damped = get_factory("damped_grounded_equal_weight")().fit(train)
        base = get_factory("grounded_equal_weight")().fit(train)
        far = train.x.lead_hours > 24.0
        damped_mae = mae(damped.predict(train.x).point[far], train.y[far])
        base_mae = mae(base.predict(train.x).point[far], train.y[far])
        assert damped_mae < base_mae

    def test_rows_without_sources_fall_back_to_climatology(self):
        n = 240
        rng = np.random.default_rng(0)
        leads = np.where(np.arange(n) < 120, 2.0, 300.0)
        y = 10.0 + rng.normal(0.0, 1.0, n)
        values = np.where(leads[:, np.newaxis] < 24.0, y[:, np.newaxis] + 0.1, np.nan)
        x = ForecastMatrix.build(
            sources=("s0",),
            values=values,
            lead_hours=leads,
            features=pl.DataFrame({"valid_hour_local": [0] * n}),
        )
        train = SupervisedSlice(x=x, y=y, variable=TEMP, source_kind=SourceKind.LIVE)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        point = fitted.predict(x).point
        assert np.isfinite(point).all()
        far = leads >= 240.0
        assert np.allclose(point[far], point[far][0])
        assert abs(point[far][0] - y.mean()) < 1.0


def _amount_slice(variable, n=480, seed=11):
    """Providers carry no signal, so the fitted damping leans on climatology."""
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < 0.4, rng.exponential(2.0, n), 0.0)
    values = rng.exponential(2.0, (n, 2))
    x = ForecastMatrix.build(
        sources=("s0", "s1"),
        values=values,
        lead_hours=np.full(n, 2.0),
        features=pl.DataFrame({"valid_hour_local": np.arange(n) % 24}),
    )
    return SupervisedSlice(x=x, y=y, variable=variable, source_kind=SourceKind.LIVE)


def _rows(values):
    n = values.shape[0]
    return ForecastMatrix.build(
        sources=("s0", "s1"),
        values=values,
        lead_hours=np.full(n, 2.0),
        features=pl.DataFrame({"valid_hour_local": np.arange(n) % 24}),
    )


class TestAmountZeroConsensus:
    """A dry consensus stays dry; only a row with no providers is climatology."""

    def test_zero_consensus_is_served_as_zero(self):
        train = _amount_slice(PRECIP)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        assert fitted.to_state()["alpha"]["global"] < 1.0
        dry = fitted.predict(_rows(np.zeros((24, 2)))).point
        assert dry.tolist() == [0.0] * 24

    def test_no_providers_still_falls_back_to_climatology(self):
        train = _amount_slice(PRECIP)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        missing = fitted.predict(_rows(np.full((24, 2), np.nan))).point
        assert np.isfinite(missing).all()
        assert (missing > 0.0).any()

    def test_continuous_zero_consensus_is_still_damped(self):
        train = _amount_slice(TEMP)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        assert fitted.to_state()["alpha"]["global"] < 1.0
        point = fitted.predict(_rows(np.zeros((24, 2)))).point
        assert (point > 0.0).any()


def _old_residual_alpha(base, climatology, truth):
    """The pre-2026-12 fit: MAE of the weighted residual sum, first minimum."""
    losses = [
        float(
            np.mean(
                np.abs(alpha * (base - truth) + (1.0 - alpha) * (climatology - truth))
            )
        )
        for alpha in _ALPHA_GRID
    ]
    return float(_ALPHA_GRID[int(np.argmin(losses))])


def _served_alpha(base, climatology, truth):
    """The rejected fit: MAE of what predict serves, a zero consensus kept at zero."""
    losses = []
    for alpha in _ALPHA_GRID:
        served = np.where(base == 0.0, 0.0, alpha * base + (1.0 - alpha) * climatology)
        losses.append(float(np.mean(np.abs(served - truth))))
    return float(_ALPHA_GRID[int(np.argmin(losses))])


def _components(train):
    """The base and climatology points the damped fit sees, usable rows only."""
    base = get_factory("grounded_equal_weight")().fit(train).predict(train.x).point
    climatology = HarmonicClimatology().fit(train).predict(train.x).point
    usable = np.isfinite(base) & np.isfinite(climatology)
    return base[usable], climatology[usable], train.y[usable]


def _mixed_amount_slice(variable: VariableSpec, seed: int, n: int = 480):
    """Half the rows have a dry consensus and dry truth; the rest are noise.

    The dry rows punish any damping under the residual-sum loss (mixing in
    positive climatology turns them wet), but the served expression keeps
    them at zero whatever alpha is: the two fits disagree here.
    """
    product = Product.DAILY if variable.name == "precip_sum_mm" else Product.HOURLY
    rng = np.random.default_rng(seed)
    dry = rng.random(n) < 0.5
    wet_truth = np.where(rng.random(n) < 0.7, rng.exponential(2.0, n), 0.0)
    y = np.where(dry, 0.0, wet_truth)
    values = np.where(dry[:, np.newaxis], 0.0, rng.exponential(2.0, (n, 2)))
    x = ForecastMatrix.build(
        sources=("s0", "s1"),
        values=values,
        lead_hours=np.full(n, 30.0 if product is Product.DAILY else 2.0),
        features=pl.DataFrame({"valid_hour_local": np.arange(n) % 24}),
        product=product,
    )
    return SupervisedSlice(x=x, y=y, variable=variable, source_kind=SourceKind.LIVE)


class TestAlphaFitLoss:
    """Every target keeps the residual-sum fit; amounts only serve zero as zero.

    The served-expression fit for amounts was replayed on live data and moved
    the hourly 48-96 h election toward a worse method (2026-12-16), so it was
    not shipped.
    """

    @pytest.mark.parametrize(
        "variable",
        [hourly_variable("precip_mm"), daily_variable("precip_sum_mm")],
        ids=["hourly-precip_mm", "daily-precip_sum_mm"],
    )
    @pytest.mark.parametrize("seed", [11, 12])
    def test_amount_alpha_is_the_residual_sum_fit_on_dry_rows_too(self, variable, seed):
        train = _mixed_amount_slice(variable, seed)
        base, climatology, truth = _components(train)
        assert (base == 0.0).any()
        assert (base > 0.0).any()
        # A case where the rejected served-expression fit would damp hard.
        assert _served_alpha(base, climatology, truth) < 0.5
        expected = _old_residual_alpha(base, climatology, truth)
        assert expected == 1.0
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        assert fitted.to_state()["alpha"]["global"] == expected
        served = fitted.predict(train.x).point
        dry = get_factory("grounded_equal_weight")().fit(train).predict(train.x).point
        assert (served[dry == 0.0] == 0.0).all()

    @pytest.mark.parametrize("seed", [3, 5, 7])
    def test_non_amount_alpha_is_the_residual_sum_fit(self, seed):
        train = to_supervised_slice(weather_matrix(seed=seed), TEMP)
        fitted = get_factory("damped_grounded_equal_weight")().fit(train)
        expected = _old_residual_alpha(*_components(train))
        assert fitted.to_state()["alpha"]["global"] == expected

    @pytest.mark.parametrize("seed", [1, 6, 9])
    def test_non_amount_tie_keeps_the_undamped_blend(self, seed):
        # A base identical to climatology ties every alpha exactly; the
        # served-expression arithmetic breaks that tie by rounding (it moved
        # a temperature fit from 1.0 to 0.65), the residual sum keeps 1.0.
        n = 240
        rng = np.random.default_rng(seed)
        y = np.round(10.0 + rng.normal(0.0, 3.0, n), 1)
        x = ForecastMatrix.build(
            sources=("s0",),
            values=np.round(y + rng.normal(0.0, 1.0, n), 1)[:, np.newaxis],
            lead_hours=np.full(n, 2.0),
            features=pl.DataFrame({"valid_hour_local": np.arange(n) % 24}),
        )
        train = SupervisedSlice(x=x, y=y, variable=TEMP, source_kind=SourceKind.LIVE)
        fitted = DampedBlend(HarmonicClimatology, "tie_probe").fit(train)
        alpha = fitted.to_state()["alpha"]
        assert alpha["global"] == 1.0
        assert set(alpha["buckets"].values()) <= {1.0}
