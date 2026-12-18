from copy import deepcopy
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from conftest import canonical_minute_frame, utc, write_config

from grounded_weather_forecast.contracts import TruthSemantics, hourly_variable
from grounded_weather_forecast.dataset.truth import observed_rainfall
from grounded_weather_forecast.leads import HOURLY_HORIZON_HOURS
from grounded_weather_forecast.serve.predict import (
    UnsupportedMethodError,
    _blend_variable,
)
from grounded_weather_forecast.serve.rainfall import (
    ACCUMULATION_FLOOR,
    HOURLY_SUM,
    RainfallEffects,
    RainfallTimeline,
    fill_minutely_rain,
    native_rainfall,
    rainfall_selections,
    rainfall_status_reason,
    reconcile_daily_rain,
    reconcile_hourly_rain,
)
from grounded_weather_forecast.serve.schema import (
    DailyPoint,
    HourlyPoint,
    MinutelyPoint,
)
from grounded_weather_forecast.serve.selection import Selection
from grounded_weather_forecast.timeutil import local_day_start_utc

NOW = utc(2026, 10, 11, 14)


def test_rain_amounts_change_only_with_an_effective_station_prior(tmp_path):
    plain = write_config(tmp_path)
    opted_in = write_config(
        tmp_path,
        extra_toml=f"[precipitation.orographic_prior]\nscale = 1.24\neffective_at = {NOW.isoformat()}\n",
    )
    training = pl.DataFrame(
        {
            "source_kind": ["live"],
            "valid_time": [NOW - timedelta(hours=5)],
            "lead_hours": [1.0],
            "t__pop": [0.0],
            "t__precip_mm": [0.0],
            "fx__nws__precip_mm": [0.0],
        }
    )
    snapshot = pl.DataFrame(
        {
            "valid_time": [NOW + timedelta(hours=1)],
            "lead_hours": [1.0],
            "fx__nws__precip_mm": [2.0],
        }
    )

    def blend(config, issue, method=None):
        return _blend_variable(
            training,
            snapshot,
            hourly_variable("precip_mm"),
            {},
            config,
            daily=False,
            semantics=TruthSemantics.INSTANTANEOUS,
            issue_time=issue,
            force_method=method,
        )

    unscaled = blend(plain, NOW)
    prior = blend(opted_in, NOW)
    assert unscaled.point.tolist() == [2.0]
    assert unscaled.methods == ["equal_weight"]
    assert prior.point.tolist() == [2.48]
    assert prior.methods == ["orographic_equal_weight"]
    with pytest.raises(UnsupportedMethodError, match="effective by the issue time"):
        blend(opted_in, NOW - timedelta(seconds=1), "orographic_equal_weight")


def hour(t, amount=1.0, pop=0.6):
    return HourlyPoint(
        t.isoformat(),
        1.0,
        values={"precip_mm": amount, "pop": pop},
        methods={"precip_mm": "damped", "pop": "damped"},
        quantiles={"precip_mm": {"0.5": 0.0}},
        quantiles_source={"precip_mm": "residual"},
        release_ids={"precip_mm": "old", "temp_c": "valid"},
    )


def minutes(start, count=60, rate=6.0, pop=0.8):
    return [
        MinutelyPoint(
            (start + timedelta(minutes=i)).isoformat(),
            i,
            precip_intensity_mmh=rate,
            pop=pop,
        )
        for i in range(1, count + 1)
    ]


def daily(day, amount=0.0, pop=0.0):
    return DailyPoint(str(day), 1, values={"precip_sum_mm": amount, "pop": pop})


def reconcile(days, hours, mins=(), *, issue=NOW, observed=None):
    reconcile_daily_rain(
        days,
        hours,
        list(mins),
        issue_time=issue,
        timezone="America/Los_Angeles",
        observed_today_mm=observed,
        threshold_mm=0.254,
    )


@pytest.mark.parametrize("is_daily", [False, True])
def test_wet_evidence_counts_days_not_repeated_forecast_vintages(is_daily):
    dates = [NOW + timedelta(days=i) for i in range(4)]
    data = {"t__pop": [1.0] * 40}
    if is_daily:
        data.update(lead_days=[1] * 40, forecast_date=[d.date() for d in dates] * 10)
        bucket = "D1"
    else:
        data.update(lead_hours=[2.0] * 40, valid_time=dates * 10)
        bucket = "1-3h"
    selection = Selection("damped_equal_weight", reason="selected", release_id="old")
    guarded = rainfall_selections(
        pl.DataFrame(data),
        [selection],
        [bucket],
        daily=is_daily,
        timezone="America/Los_Angeles",
        variable="pop",
    )[0]
    assert guarded.method_id == "equal_weight"
    assert guarded.release_id is None
    assert "4 wet local days" in guarded.reason
    amount = "precip_sum_mm" if is_daily else "precip_mm"
    scaled = rainfall_selections(
        pl.DataFrame(data),
        [selection],
        [bucket],
        daily=is_daily,
        timezone="America/Los_Angeles",
        variable=amount,
        rain_prior_available=True,
    )[0]
    assert scaled.method_id == "orographic_equal_weight"
    assert scaled.degraded
    assert scaled.release_id is None
    assert "orographic prior" in scaled.reason
    pinned = Selection("damped_equal_weight", reason="pinned", pinned=True)
    assert (
        rainfall_selections(
            pl.DataFrame(data),
            [pinned],
            [bucket],
            daily=is_daily,
            timezone="America/Los_Angeles",
            variable="pop",
        )[0]
        is pinned
    )


def test_five_wet_days_allow_calibrated_selection():
    frame = pl.DataFrame(
        {
            "t__pop": [1.0] * 5,
            "lead_hours": [2.0] * 5,
            "valid_time": [NOW + timedelta(days=i) for i in range(5)],
        }
    )
    choice = Selection("grounded_equal_weight", reason="selected")
    assert rainfall_selections(
        frame,
        [choice],
        ["1-3h"],
        daily=False,
        timezone="America/Los_Angeles",
        variable="precip_mm",
    ) == [choice]


def test_native_paths_interpolate_latest_vintage_without_extrapolation():
    frame = pl.DataFrame(
        {
            "source": ["a"] * 5 + ["b"] * 2,
            "fetched_at": [NOW - timedelta(hours=1)] * 2 + [NOW] * 3 + [NOW] * 2,
            "valid_time": [
                NOW,
                NOW + timedelta(minutes=30),
                NOW,
                NOW + timedelta(minutes=15),
                NOW + timedelta(minutes=40),
                NOW,
                NOW + timedelta(minutes=15),
            ],
            "precip_intensity_mmh": [99.0, 99.0, 0.0, 6.0, 3.0, 2.0, 2.0],
            "pop": [1.0, 1.0, 0.4, 0.8, None, 0.6, 0.6],
        }
    )
    path = native_rainfall(frame)
    assert path[NOW + timedelta(minutes=5)][0] == pytest.approx(2.0)
    assert path[NOW + timedelta(minutes=5)][1] == pytest.approx(17 / 30)
    assert NOW + timedelta(minutes=16) not in path
    assert NOW + timedelta(minutes=30) not in path
    assert NOW - timedelta(minutes=1) not in path
    assert path[NOW + timedelta(minutes=40)] == (3.0, None)
    assert native_rainfall(pl.DataFrame()) == {}


def test_native_invalid_values_are_missing_and_bounds_are_clipped():
    frame = pl.DataFrame(
        {
            "source": ["a", "a"],
            "fetched_at": [NOW, NOW],
            "valid_time": [NOW, NOW + timedelta(minutes=1)],
            "precip_intensity_mmh": [float("nan"), -1.0],
            "pop": [float("inf"), 2.0],
        }
    )
    assert native_rainfall(frame) == {NOW + timedelta(minutes=1): (0.0, 1.0)}


@pytest.mark.parametrize("source", ["open_meteo", "open_meteo_ecmwf_ifs025"])
def test_open_meteo_minute_disaggregation_preserves_each_preceding_interval(source):
    frame = pl.DataFrame(
        {
            "source": [source] * 2,
            "fetched_at": [NOW] * 2,
            "valid_time": [NOW + timedelta(minutes=15), NOW + timedelta(minutes=30)],
            "precip_intensity_mmh": [4.0, 8.0],
            "pop": [0.5, 0.8],
        }
    )
    path = native_rainfall(frame)
    assert sum(
        path[NOW + timedelta(minutes=i)][0] / 60 for i in range(1, 16)
    ) == pytest.approx(1.0)
    assert sum(
        path[NOW + timedelta(minutes=i)][0] / 60 for i in range(16, 31)
    ) == pytest.approx(2.0)
    assert NOW not in path
    assert NOW + timedelta(minutes=31) not in path


def test_hourly_floor_integrates_all_sixty_minutes_and_clears_old_distribution():
    parent = hour(NOW, 0.001, 0.0)
    reconcile_hourly_rain([parent], minutes(NOW))
    assert parent.values["precip_mm"] == pytest.approx(6.0)
    assert parent.values["pop"] == 0.8
    assert parent.methods["precip_mm"] == "minutely_rainfall_floor"
    assert "precip_mm" not in parent.quantiles
    assert "precip_mm" not in parent.quantiles_source
    assert parent.release_ids == {"temp_c": "valid"}
    higher = hour(NOW, 10.0, 0.9)
    reconcile_hourly_rain([higher], minutes(NOW))
    assert higher.values == {"precip_mm": 10.0, "pop": 0.9}


def test_fallback_keeps_native_fields_and_uses_correct_hour_at_boundary():
    points = minutes(NOW, count=61, rate=None, pop=None)
    points[0] = MinutelyPoint(points[0].valid_time, 1, pop=0.9)
    fill_minutely_rain(
        points, [hour(NOW, 2.0, 0.5), hour(NOW + timedelta(hours=1), 4.0)]
    )
    assert points[0].pop == 0.9
    assert points[0].precip_intensity_mmh == 2.0
    assert points[59].precip_intensity_mmh == 2.0
    assert points[60].precip_intensity_mmh == 4.0
    assert points[0].methods["precip_intensity_mmh"] == "hourly_rainfall_fallback"
    fill_minutely_rain(points, [])


@pytest.mark.parametrize(
    ("day", "count"), [(utc(2026, 3, 8).date(), 23), (utc(2026, 11, 1).date(), 25)]
)
def test_complete_daily_sum_uses_dst_calendar_and_max_probability(day, count):
    start = local_day_start_utc(day, "America/Los_Angeles")
    points = [hour(start + timedelta(hours=i), 1.0, 0.6) for i in range(count)]
    parent = daily(day, amount=100.0)
    reconcile([parent], points, issue=start - timedelta(days=1))
    assert parent.values == {"precip_sum_mm": float(count), "pop": 0.6}
    assert parent.methods["precip_sum_mm"] == "hourly_rainfall_sum"


def test_current_day_includes_observed_rain_and_partial_hour_once():
    issue = NOW + timedelta(minutes=30)
    mins = minutes(issue, rate=6.0)
    hours = [hour(NOW + timedelta(hours=1), 2.0)]
    parent = daily(NOW.date())
    reconcile([parent], hours, mins, issue=issue, observed=3.0)
    assert parent.values["precip_sum_mm"] == pytest.approx(8.0)
    assert parent.values["pop"] == 1.0
    assert parent.methods["pop"] == "observed_daily_occurrence"
    # Partial hourly coverage is a lower bound; it cannot reduce a provider total.
    parent = daily(NOW.date(), amount=12.0)
    reconcile([parent], hours, mins, issue=issue, observed=3.0)
    assert parent.values["precip_sum_mm"] == 12.0


@pytest.mark.parametrize("complete", [True, False])
def test_a_repeated_hourly_start_gives_no_sum_and_no_floor(complete):
    """The completeness check compared sets of starts, so a repeated start
    passed and both of its rows were summed (2026-12-17 review)."""
    day = utc(2026, 4, 2).date()
    start = local_day_start_utc(day, "America/Los_Angeles")
    hours = 24 if complete else 12
    points = [hour(start + timedelta(hours=i), 1.0, 0.6) for i in range(hours)]
    points.append(hour(start, 5.0, 0.9))
    parent = daily(day, amount=2.0)
    reconcile([parent], points, issue=start - timedelta(days=1))
    assert parent.values["precip_sum_mm"] == 2.0
    assert "precip_sum_mm" not in parent.methods
    assert parent.values["pop"] == 0.9


def test_a_repeated_start_keeps_the_rain_observed_today():
    """Refusing every floor on a repeated start dropped today's observed rain:
    8 mm had fallen, yet the day kept its 2 mm forecast while its PoP said
    rain was certain (2026-12-17 review)."""
    today = NOW.astimezone(ZoneInfo("America/Los_Angeles")).date()
    later = NOW.replace(minute=0) + timedelta(hours=3)
    parent = daily(today, amount=2.0)
    reconcile([parent], [hour(later, 0.0), hour(later, 0.0)], observed=8.0)
    assert parent.values["precip_sum_mm"] == 8.0
    assert parent.methods["precip_sum_mm"] == ACCUMULATION_FLOOR
    assert parent.values["pop"] == 1.0


def test_a_repeated_start_keeps_the_native_minute_prefix():
    """The repeated-start floor kept only the observed rain, dropping the
    native minute rain before the first hourly start: 8 mm observed and 3 mm
    of minute rain gave 8 mm (2026-12-17 review)."""
    today = NOW.astimezone(ZoneInfo("America/Los_Angeles")).date()
    issue = NOW + timedelta(minutes=30)
    later = NOW + timedelta(hours=1)
    parent = daily(today, amount=2.0)
    reconcile(
        [parent],
        [hour(later, 0.0), hour(later, 0.0)],
        minutes(issue, count=30, rate=6.0),
        issue=issue,
        observed=8.0,
    )
    assert parent.values["precip_sum_mm"] == pytest.approx(11.0)
    assert parent.methods["precip_sum_mm"] == ACCUMULATION_FLOOR
    assert "native minute rain" in parent.selection_reasons["precip_sum_mm"]


def test_missing_hours_do_not_become_a_complete_zero_day():
    tomorrow = (NOW + timedelta(days=1)).date()
    parent = daily(tomorrow, amount=5.0)
    reconcile(
        [parent],
        [hour(local_day_start_utc(tomorrow, "America/Los_Angeles"), None, None)],
    )
    assert parent.values["precip_sum_mm"] == 5.0
    assert parent.values["pop"] == 0.0


def test_observed_rain_is_causal_local_day_sum_not_event_counter(tmp_path):
    config = write_config(tmp_path)
    midnight = utc(2026, 10, 11, 7)
    ts = [
        midnight - timedelta(minutes=1),
        midnight,
        midnight + timedelta(minutes=1),
        midnight + timedelta(minutes=2),
        midnight + timedelta(minutes=3),
        midnight + timedelta(minutes=4),
    ]
    frame = canonical_minute_frame(
        ts, rain_counter_mm=[10.0, 10.2, 10.1, 10.2, 0.1, 100.0]
    )
    result = observed_rainfall(frame, ts[4], config)
    assert result["rain_observed_today_mm"] == pytest.approx(0.3)
    stale = observed_rainfall(
        frame.filter(pl.col("ts") <= ts[4]), ts[4] + timedelta(hours=2), config
    )
    assert stale["rain_observed_today_mm"] == pytest.approx(0.3)
    assert observed_rainfall(frame.head(0), ts[4], config) == {}
    assert observed_rainfall(frame.drop("rain_counter_mm"), ts[4], config) == {}


def test_observed_rain_does_not_attribute_counter_jumps_across_missing_samples(
    tmp_path,
):
    config = write_config(tmp_path)
    frame = canonical_minute_frame(
        [NOW - timedelta(minutes=20), NOW], rain_counter_mm=[0.0, 5.0]
    )
    assert observed_rainfall(frame, NOW, config)["rain_observed_today_mm"] == 0.0


def test_observed_rain_retains_counter_maximum_from_before_midnight(tmp_path):
    config = write_config(tmp_path)
    midnight = utc(2026, 10, 11, 7)
    frame = canonical_minute_frame(
        [midnight - timedelta(minutes=1), midnight, midnight + timedelta(minutes=1)],
        rain_counter_mm=[10.0, 9.8, 10.0],
    )
    assert observed_rainfall(frame, midnight + timedelta(minutes=1), config) == {
        "rain_observed_today_mm": 0.0
    }


@pytest.mark.parametrize(
    ("amount", "rate", "expected", "fallback"),
    [
        (2.0, 4.0, 2.0, 0.0),
        (4.0, 4.0, 4.0, 4.0),
        (2.0, 6.0, 3.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
    ],
)
def test_partial_native_path_cannot_inflate_its_own_parent(
    amount, rate, expected, fallback
):
    parent = hour(NOW, amount)
    points = minutes(NOW, count=30, rate=rate) + minutes(
        NOW + timedelta(minutes=30), count=30, rate=None, pop=None
    )
    fill_minutely_rain(points, [parent])
    assert [p.precip_intensity_mmh for p in points[:30]] == [rate] * 30
    assert [p.precip_intensity_mmh for p in points[30:]] == [fallback] * 30
    reconcile_hourly_rain([parent], points)
    assert parent.values["precip_mm"] == pytest.approx(expected)
    assert sum(p.precip_intensity_mmh / 60 for p in points) == pytest.approx(expected)


def test_partial_output_horizon_keeps_unshown_slots_share_of_budget():
    parent = hour(NOW, 3.0)
    points = minutes(NOW, count=10, rate=6.0) + minutes(
        NOW + timedelta(minutes=10), count=10, rate=None, pop=None
    )
    fill_minutely_rain(points, [parent])
    assert points[-1].precip_intensity_mmh == pytest.approx(2.4)
    assert sum(p.precip_intensity_mmh / 60 for p in points) == pytest.approx(1.4)
    reconcile_hourly_rain([parent], points)
    assert parent.values["precip_mm"] == 3.0


def test_missing_parent_amount_does_not_impute_missing_minutes_as_dry():
    parent = hour(NOW, None, None)
    points = minutes(NOW, count=30) + minutes(
        NOW + timedelta(minutes=30), count=30, rate=None, pop=None
    )
    fill_minutely_rain(points, [parent])
    assert points[-1].precip_intensity_mmh is None
    assert points[-1].pop is None
    reconcile_hourly_rain([parent], points)
    assert parent.values["precip_mm"] == 3.0


def test_hourly_derived_minutes_are_not_independent_floor_evidence():
    parent = hour(NOW, 2.0, 0.2)
    points = minutes(NOW, rate=10.0, pop=0.9)
    for point in points:
        point.methods.update(
            precip_intensity_mmh="hourly_rainfall_fallback",
            pop="hourly_rainfall_fallback",
        )
    reconcile_hourly_rain([parent], points)
    assert parent.values == {"precip_mm": 2.0, "pop": 0.2}


def test_future_hour_is_not_borrowed_into_the_daily_prefix():
    issue = NOW + timedelta(minutes=30)
    points = minutes(issue, rate=None, pop=None)
    hours = [hour(NOW + timedelta(hours=1), 2.0, 0.2)]
    fill_minutely_rain(points, hours)
    assert all(point.precip_intensity_mmh is None for point in points[:30])
    assert all(point.pop is None for point in points[:30])
    parent = daily(issue.date(), amount=2.0, pop=0.2)
    reconcile_hourly_rain(hours, points)
    reconcile([parent], hours, points, issue=issue)
    assert parent.values == {"precip_sum_mm": 2.0, "pop": 0.2}


def test_native_prefix_probability_is_a_daily_floor_even_without_hourly_pop():
    issue = NOW + timedelta(minutes=30)
    points = minutes(issue, count=30, rate=None, pop=0.9)
    parent = daily(issue.date(), pop=0.2)
    reconcile(
        [parent], [hour(NOW + timedelta(hours=1), 2.0, None)], points, issue=issue
    )
    assert parent.values["pop"] == 0.9
    assert "native minute" in parent.selection_reasons["pop"]
    # A minute ending at local midnight belongs to the preceding day.
    midnight = local_day_start_utc(
        issue.date() + timedelta(days=1), "America/Los_Angeles"
    )
    following = daily(issue.date() + timedelta(days=1), pop=0.2)
    reconcile(
        [following],
        [],
        minutes(midnight - timedelta(minutes=1), count=1, pop=0.9),
        issue=issue,
    )
    assert following.values["pop"] == 0.2


@pytest.mark.parametrize("difference", [0.0, 5e-13])
def test_unchanged_complete_day_keeps_original_distribution_and_release(difference):
    day = (NOW + timedelta(days=1)).date()
    start = local_day_start_utc(day, "America/Los_Angeles")
    parent = DailyPoint(
        str(day),
        1,
        values={"precip_sum_mm": 24.0 + difference, "pop": 0.9},
        methods={"precip_sum_mm": "csgd"},
        quantiles={"precip_sum_mm": {"0.5": 24.0}},
        quantiles_source={"precip_sum_mm": "native"},
        release_ids={"precip_sum_mm": "daily-release"},
        selection_reasons={"precip_sum_mm": "promoted"},
    )
    before = deepcopy(parent)
    reconcile([parent], [hour(start + timedelta(hours=i)) for i in range(24)])
    assert parent == before


def test_changed_daily_amount_clears_only_its_own_attribution():
    day = (NOW + timedelta(days=1)).date()
    start = local_day_start_utc(day, "America/Los_Angeles")
    parent = DailyPoint(
        str(day),
        1,
        values={"precip_sum_mm": 25.0, "pop": 0.9},
        methods={"precip_sum_mm": "csgd", "pop": "pop_calibration"},
        quantiles={"precip_sum_mm": {"0.5": 25.0}, "pop": {"0.5": 0.9}},
        quantiles_source={"precip_sum_mm": "native", "pop": "native"},
        release_ids={"precip_sum_mm": "daily-release", "pop": "pop-release"},
    )
    reconcile([parent], [hour(start + timedelta(hours=i)) for i in range(24)])
    assert parent.values["precip_sum_mm"] == 24.0
    assert parent.release_ids == {"pop": "pop-release"}
    assert parent.quantiles == {"pop": {"0.5": 0.9}}
    assert parent.quantiles_source == {"pop": "native"}
    assert parent.methods["pop"] == "pop_calibration"


def test_a_reconciled_value_keeps_the_method_it_replaced():
    """A reconciled pinned amount kept only its pin's reason, so a pin
    changed since passed for the one that chose it (2026-12-18 review)."""
    day = (NOW + timedelta(days=1)).date()
    start = local_day_start_utc(day, "America/Los_Angeles")
    parent = DailyPoint(
        str(day),
        1,
        values={"precip_sum_mm": 25.0},
        methods={"precip_sum_mm": "gbm"},
        selection_reasons={"precip_sum_mm": "pinned in config"},
    )
    reconcile([parent], [hour(start + timedelta(hours=i)) for i in range(24)])
    assert parent.methods["precip_sum_mm"] == HOURLY_SUM
    assert parent.selection_reasons["precip_sum_mm"].endswith(
        "; original selection: gbm: pinned in config"
    )


def test_status_names_wet_guard_before_reconciliation_and_otherwise_abstains():
    parent = hour(NOW, 0.0)
    effects = RainfallEffects()
    assert rainfall_status_reason(effects) is None
    reconcile_hourly_rain([parent], minutes(NOW), effects=effects)
    assert "reconciliation changed served values" in rainfall_status_reason(effects)
    effects.guarded_release_removed = True
    assert "fewer than 5 wet local days" in rainfall_status_reason(effects)


@pytest.mark.parametrize(
    ("original", "release", "removed"),
    [
        (0.0, "old", True),
        (0.0, None, False),
        (None, "old", False),
        (float("nan"), "old", False),
        (6.0 + 5e-13, "old", False),
    ],
)
def test_effects_require_changed_finite_released_values(original, release, removed):
    parent = hour(NOW, original)
    parent.release_ids.clear()
    if release:
        parent.release_ids["precip_mm"] = release
    effects = RainfallEffects()
    reconcile_hourly_rain([parent], minutes(NOW), effects=effects)
    assert effects.reconciled_release_removed is removed
    assert bool(rainfall_status_reason(effects)) is removed


def test_daily_reconciliation_records_only_actual_attribution_loss():
    parent = daily(NOW.date())
    parent.release_ids["precip_sum_mm"] = "daily-release"
    effects = RainfallEffects()
    reconcile_daily_rain(
        [parent],
        [hour(NOW, 2.0)],
        [],
        issue_time=NOW,
        timezone="America/Los_Angeles",
        observed_today_mm=None,
        threshold_mm=0.254,
        effects=effects,
    )
    assert effects.reconciled_release_removed
    assert parent.values["precip_sum_mm"] == 2.0
    assert "precip_sum_mm" not in parent.release_ids
    # The reconciled value names the approved release it replaced, so a
    # verifier can tell it from a value that never had one (2026-12-17 review).
    assert parent.replaced_release_ids == {"precip_sum_mm": "daily-release"}


def test_native_probability_crossing_half_hour_midnight_floors_following_day():
    issue = utc(2026, 10, 11, 17, 45)
    hours = [hour(utc(2026, 10, 11, h), 0.0, 0.2) for h in (18, 19)]
    points = minutes(utc(2026, 10, 11, 18, 34), count=1, rate=None, pop=0.9)
    following = daily("2026-10-12", pop=0.2)
    reconcile_hourly_rain(hours, points)
    reconcile_daily_rain(
        [following],
        hours,
        points,
        issue_time=issue,
        timezone="Asia/Kolkata",
        observed_today_mm=None,
        threshold_mm=0.254,
    )
    assert hours[0].values["pop"] == 0.9
    assert hours[1].values["pop"] == 0.2
    assert following.values["pop"] == 0.9


def test_shared_timeline_parses_each_point_once(monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    import grounded_weather_forecast.serve.rainfall as module

    hours = [hour(NOW + timedelta(hours=i)) for i in range(96)]
    points = minutes(NOW)
    calls = []

    def parse(value):
        calls.append(value)
        return datetime.fromisoformat(value)

    monkeypatch.setattr(module, "datetime", SimpleNamespace(fromisoformat=parse))
    timeline = RainfallTimeline.build(hours, points)
    fill_minutely_rain(points, hours, timeline=timeline)
    reconcile_hourly_rain(hours, points, timeline=timeline)
    days = [daily((NOW + timedelta(days=i)).date()) for i in range(5)]
    reconcile_daily_rain(
        days,
        hours,
        points,
        issue_time=NOW,
        timezone="America/Los_Angeles",
        observed_today_mm=None,
        threshold_mm=0.254,
        timeline=timeline,
    )
    assert len(calls) == len(hours) + len(points)
    assert hours[0].values["precip_mm"] == pytest.approx(6.0)


def test_shared_timeline_keeps_interval_boundaries_after_minute_replacements():
    parent = hour(NOW, 2.0)
    points = minutes(NOW - timedelta(minutes=1), count=1, rate=None, pop=None)
    points += minutes(NOW, count=30, rate=4.0, pop=0.2)
    points += minutes(NOW + timedelta(minutes=30), count=31, rate=None, pop=None)
    timeline = RainfallTimeline.build([parent], points)
    before = deepcopy(parent)
    fill_minutely_rain(points, [parent], timeline=timeline)
    assert points[0].precip_intensity_mmh is None
    assert points[60].precip_intensity_mmh == 0.0
    assert points[61].precip_intensity_mmh is None
    assert points[60].pop == 0.6
    reconcile_hourly_rain([parent], points, timeline=timeline)
    assert parent == before
    assert sum(
        p.precip_intensity_mmh / 60
        for p in points
        if p.precip_intensity_mmh is not None
    ) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("issue", "old_filter_completed_day4"),
    [(utc(2026, 12, 17, 7), True), (utc(2026, 12, 17, 6, 45), False)],
)
def test_served_horizon_leaves_the_day_holding_lead_96_a_lower_bound(
    issue, old_filter_completed_day4
):
    """Hourly points stop below 96 h, so a 23:00-local issue cannot complete D+4.

    Lead 96 is the last hour of that local day. An issue at :45 never had it
    (its leads run 0.25 to 95.25), so only a manual issue on the hour changes.
    """
    path = [utc(2026, 12, 17, 7) + timedelta(hours=i) for i in range(100)]

    def reconciled(keep):
        parents = [daily(date(2026, 12, 19)), daily(date(2026, 12, 20))]
        hours = [
            hour(t, 1.0, 0.6) for t in path if keep((t - issue).total_seconds() / 3600)
        ]
        reconcile(parents, hours, issue=issue)
        return parents

    day3, day4 = reconciled(lambda lead: lead < HOURLY_HORIZON_HOURS)
    assert day3.methods["precip_sum_mm"] == HOURLY_SUM
    assert day3.values["precip_sum_mm"] == pytest.approx(24.0)
    assert day4.methods["precip_sum_mm"] == ACCUMULATION_FLOOR
    assert day4.values["precip_sum_mm"] == pytest.approx(23.0)
    _, old_day4 = reconciled(lambda lead: lead <= HOURLY_HORIZON_HOURS)
    old_complete = old_day4.methods["precip_sum_mm"] == HOURLY_SUM
    assert old_complete is old_filter_completed_day4


def _reconciled_day4(issue, existing_mm=0.0):
    """D+4 (2026-12-20 local) from a 1 mm/h hourly path served below lead 96."""
    parent = daily(date(2026, 12, 20), amount=existing_mm)
    path = [utc(2026, 12, 17, 7) + timedelta(hours=i) for i in range(100)]
    hours = [
        hour(t, 1.0, 0.6)
        for t in path
        if 0.0 <= (t - issue).total_seconds() / 3600 < HOURLY_HORIZON_HOURS
    ]
    reconcile([parent], hours, issue=issue)
    return parent


def test_a_2345_issue_completes_the_day_holding_lead_96():
    # 23:45 local: D+4's last hour starts at lead 95.25, inside the served
    # horizon, so the day holding lead 96 is complete and summed exactly.
    day4 = _reconciled_day4(utc(2026, 12, 17, 7, 45))
    assert day4.methods["precip_sum_mm"] == HOURLY_SUM
    assert day4.values["precip_sum_mm"] == pytest.approx(24.0)


@pytest.mark.parametrize(
    ("issue", "day", "served_hours", "method"),
    [
        # Fall back: 2026-11-01 has 25 hours. From 23:45 PDT on Oct 28 its
        # last hour starts at lead 96.25, past the served horizon, so a
        # 23:45 issue leaves it 24 of 25 hours: a lower bound.
        (utc(2026, 10, 29, 6, 45), date(2026, 11, 1), 24, ACCUMULATION_FLOOR),
        # Spring forward: 2026-03-08 has 23 hours. From 23:00 PST on Mar 4 its
        # last hour starts at lead 95, so even an on-the-hour 23:00 issue
        # completes it: an exact 23-hour sum.
        (utc(2026, 3, 5, 7), date(2026, 3, 8), 23, HOURLY_SUM),
    ],
)
def test_dst_moves_the_issue_that_completes_the_day_holding_lead_96(
    issue, day, served_hours, method
):
    """Completeness is every hour of the local day starting before lead 96,
    not "after 23:00": a DST change in between moves the day's end by an hour
    (2026-12-16 review)."""
    parent = daily(day)
    first = issue.replace(minute=0)
    hours = [
        hour(t, 1.0, 0.6)
        for t in (first + timedelta(hours=i) for i in range(101))
        if 0.0 <= (t - issue).total_seconds() / 3600 < HOURLY_HORIZON_HOURS
    ]
    reconcile([parent], hours, issue=issue)
    assert parent.methods["precip_sum_mm"] == method
    assert parent.values["precip_sum_mm"] == pytest.approx(float(served_hours))


def served_path(issue, amount=1.0, pop=0.6):
    """Hourly points on whole UTC hours, from the issue to below lead 96."""
    first = issue.replace(minute=0)
    return [
        hour(t, amount, pop)
        for t in (first + timedelta(hours=i) for i in range(HOURLY_HORIZON_HOURS + 2))
        if 0.0 <= (t - issue).total_seconds() / 3600 < HOURLY_HORIZON_HOURS
    ]


def reconcile_in(zone, days, hours, issue):
    reconcile_daily_rain(
        days,
        hours,
        [],
        issue_time=issue,
        timezone=zone,
        observed_today_mm=None,
        threshold_mm=0.254,
    )


@pytest.mark.parametrize(
    ("zone", "issue", "expected"),
    [
        ("Asia/Kolkata", utc(2026, 7, 1, 6, 45), [ACCUMULATION_FLOOR] * 4),
        ("Asia/Kathmandu", utc(2026, 7, 1, 6, 45), [ACCUMULATION_FLOOR] * 4),
        # +10:30 standard offset.
        ("Australia/Lord_Howe", utc(2026, 7, 1, 6, 45), [ACCUMULATION_FLOOR] * 4),
        # +11:00 summer offset, issued 17:45 local: D+4 ends past lead 96.
        (
            "Australia/Lord_Howe",
            utc(2026, 1, 10, 6, 45),
            [HOURLY_SUM, HOURLY_SUM, HOURLY_SUM, ACCUMULATION_FLOOR],
        ),
        # 23:45 PDT: D+4's last hour starts at lead 95.25, inside the horizon.
        ("America/Los_Angeles", utc(2026, 7, 1, 6, 45), [HOURLY_SUM] * 4),
    ],
    ids=["kolkata", "kathmandu", "lord-howe-standard", "lord-howe-summer", "la"],
)
def test_a_fractional_offset_never_sums_a_future_day_exactly(zone, issue, expected):
    """Hourly points start on whole UTC hours, so where local midnight is not
    one, every future day is a lower bound (2026-12-17 review). The served
    path runs to lead 95.25 h, as serving does (2026-12-17 second review)."""
    today = issue.astimezone(ZoneInfo(zone)).date()
    days = [daily(today + timedelta(days=offset)) for offset in range(1, 5)]
    reconcile_in(zone, days, served_path(issue), issue)
    assert [day.methods["precip_sum_mm"] for day in days] == expected


@pytest.mark.parametrize(
    ("day", "hours_long"),
    [(date(2026, 4, 5), 24.5), (date(2026, 10, 4), 23.5)],
    ids=["dst-ends", "dst-starts"],
)
def test_a_lord_howe_half_hour_change_day_is_a_lower_bound(day, hours_long):
    """The 24.5-hour day was summed from 24 hours with its last half-hour
    uncovered, replacing 30 mm with 24 mm (2026-12-17 review)."""
    zone = "Australia/Lord_Howe"
    span = local_day_start_utc(day + timedelta(days=1), zone) - local_day_start_utc(
        day, zone
    )
    assert span == timedelta(hours=hours_long)
    # 23:15 local, four days before.
    issue = datetime.combine(
        day - timedelta(days=4), time(23, 15), ZoneInfo(zone)
    ).astimezone(UTC)
    parent = daily(day, amount=30.0)
    reconcile_in(zone, [parent], served_path(issue), issue)
    assert parent.methods.get("precip_sum_mm") != HOURLY_SUM
    assert parent.values["precip_sum_mm"] == 30.0


def test_an_hour_across_local_midnight_raises_neither_date():
    """Kolkata midnight is 18:30 UTC: rain forecast for 18:00-19:00 UTC was
    all assigned to the earlier date as a guaranteed floor, though all of it
    could fall after midnight (2026-12-17 review)."""
    zone = "Asia/Kolkata"
    issue = utc(2026, 7, 1, 6, 45)
    path = served_path(issue, amount=0.0, pop=0.0)
    straddling = next(
        point for point in path if point.valid_time == utc(2026, 7, 2, 18).isoformat()
    )
    straddling.values.update(precip_mm=10.0, pop=0.9)
    days = [daily(date(2026, 7, 2)), daily(date(2026, 7, 3))]
    reconcile_in(zone, days, path, issue)
    assert [day.values["precip_sum_mm"] for day in days] == [0.0, 0.0]
    assert [day.values["pop"] for day in days] == [0.0, 0.0]


def test_a_2300_lower_bound_keeps_a_higher_daily_forecast():
    # 23:00 local: lead 96 is D+4's last hour start and is not served, so its
    # 23 served hours are only a lower bound; 23 mm cannot lower 30 mm.
    day4 = _reconciled_day4(utc(2026, 12, 17, 7), existing_mm=30.0)
    assert day4.values["precip_sum_mm"] == 30.0
    assert day4.methods.get("precip_sum_mm") != ACCUMULATION_FLOOR
