"""Orographic scaling: the prior serves a dry window, wet data moves it."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from grounded_weather_forecast.blenders.orographic import (
    MAX_SCALE,
    PRIOR_FORECAST_MM,
    OrographicEqualWeight,
    shrunk_scale,
    target_totals,
)
from grounded_weather_forecast.contracts import (
    ForecastMatrix,
    Product,
    SourceKind,
    SupervisedSlice,
    daily_variable,
    hourly_variable,
)

START = datetime(2026, 12, 1, tzinfo=UTC)
PRIOR_SCALE = 1.24


def hourly_matrix(values, valid_times):
    values = np.asarray(values, dtype=np.float64)
    return ForecastMatrix.build(
        sources=("a", "b"),
        values=values,
        lead_hours=np.ones(values.shape[0]),
        features=pl.DataFrame(
            {"valid_time": valid_times},
            schema={"valid_time": pl.Datetime("us", "UTC")},
        ),
    )


def train(x, y, variable="precip_mm"):
    spec = (
        daily_variable(variable)
        if x.product is Product.DAILY
        else hourly_variable(variable)
    )
    return SupervisedSlice(
        x=x,
        y=np.asarray(y, dtype=np.float64),
        variable=spec,
        source_kind=SourceKind.LIVE,
    )


def test_a_dry_window_serves_the_prior():
    x = hourly_matrix([[0.0, 0.0]] * 3, [START + timedelta(hours=h) for h in range(3)])
    blender = OrographicEqualWeight(prior_scale=PRIOR_SCALE).fit(
        train(x, [0.0, 0.0, 0.0])
    )
    assert blender.scale == pytest.approx(PRIOR_SCALE)
    wet = hourly_matrix([[2.0, 4.0]], [START])
    assert blender.predict(wet).point == pytest.approx([3.0 * PRIOR_SCALE])


def test_wet_evidence_moves_the_scale_toward_the_station():
    hours = [START + timedelta(hours=h) for h in range(100)]
    x = hourly_matrix([[1.0, 1.0]] * 100, hours)
    blender = OrographicEqualWeight(prior_scale=PRIOR_SCALE).fit(train(x, [2.0] * 100))
    expected = (200.0 + PRIOR_SCALE * PRIOR_FORECAST_MM) / (100.0 + PRIOR_FORECAST_MM)
    assert blender.scale == pytest.approx(expected)
    assert blender.to_state()["observed_mm"] == pytest.approx(200.0)


def test_each_target_counts_once_however_many_issues_forecast_it():
    """Overlapping issues must not inflate the evidence against the prior."""
    once = hourly_matrix([[1.0, 1.0]], [START])
    many = hourly_matrix([[1.0, 1.0], [3.0, 3.0]] * 24, [START] * 48)
    assert target_totals(once, np.array([2.0])) == (2.0, 1.0)
    assert target_totals(many, np.full(48, 2.0)) == (2.0, 2.0)


def test_daily_rows_dedupe_by_local_date():
    x = ForecastMatrix.build(
        sources=("a",),
        values=np.array([[10.0], [12.0], [5.0]]),
        lead_hours=np.array([24.0, 48.0, 24.0]),
        features=pl.DataFrame(
            {"forecast_date": [date(2026, 12, 2), date(2026, 12, 2), date(2026, 12, 3)]}
        ),
        product=Product.DAILY,
    )
    assert target_totals(x, np.array([20.0, 20.0, 0.0])) == (20.0, 16.0)


def test_rows_without_providers_or_truth_are_ignored_and_abstain():
    x = hourly_matrix(
        [[np.nan, np.nan], [1.0, np.nan]], [START, START + timedelta(hours=1)]
    )
    assert target_totals(x, np.array([5.0, np.nan])) == (0.0, 0.0)
    point = (
        OrographicEqualWeight(prior_scale=PRIOR_SCALE)
        .fit(train(x, [0.0, 0.0]))
        .predict(x)
        .point
    )
    assert np.isnan(point[0])
    assert point[1] == pytest.approx(shrunk_scale(0.0, 1.0, PRIOR_SCALE))


def test_the_scale_is_bounded():
    assert shrunk_scale(1e6, 1.0, PRIOR_SCALE) == MAX_SCALE
    assert shrunk_scale(0.0, 1e6, PRIOR_SCALE) == pytest.approx(0.5)


def test_unconfigured_orographic_method_abstains():
    x = hourly_matrix([[2.0, 4.0]], [START])
    assert np.isnan(OrographicEqualWeight().fit(train(x, [1.0])).predict(x).point[0])
