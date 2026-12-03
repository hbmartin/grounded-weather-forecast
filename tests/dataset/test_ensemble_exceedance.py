"""Member-exceedance PoP: hourly pexc, the daily member-sum store, the blenders."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from conftest import write_config

from grounded_weather_forecast.blenders.exceedance import (
    EnsembleExceedancePlatt,
    EnsembleExceedancePop,
    exceedance_columns,
)
from grounded_weather_forecast.blenders.registry import get_factory
from grounded_weather_forecast.contracts import (
    ForecastMatrix,
    Product,
    SourceKind,
    SupervisedSlice,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.dataset.ensembles import (
    append_ensembles,
    append_ensembles_daily,
    ensemble_daily_features,
    ensemble_features,
    ensembles_daily_path,
    ensembles_path,
    ingest_ensembles,
    load_ensembles,
    parse_ensemble,
    parse_ensemble_daily,
)
from grounded_weather_forecast.dataset.matrix import (
    active_ensembles,
    active_ensembles_daily,
)

TZ = "America/Los_Angeles"
THRESHOLD = 0.254
FETCHED = datetime(2026, 12, 1, 6, 30, tzinfo=UTC)


def hourly_payload(start, hours, members):
    """``members`` is a list of per-member hourly precipitation lists."""
    times = [
        (start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)
    ]
    block = {"time": times, "temperature_2m": [10.0] * hours}
    for index, values in enumerate(members):
        name = "precipitation" if index == 0 else f"precipitation_member{index:02d}"
        block[name] = list(values)
    return {"hourly": block}


def snapshots(*times):
    return pl.DataFrame(
        {"issue_time": list(times)}, schema={"issue_time": pl.Datetime("us", "UTC")}
    )


class TestHourlyExceedance:
    def test_precipitation_gets_the_member_fraction_and_nothing_else_does(self):
        payload = hourly_payload(
            datetime(2026, 12, 1, 8, tzinfo=UTC),
            2,
            [[0.0, 1.0], [0.3, 1.0], [0.1, 0.0], [0.254, 2.0]],
        )
        frame = parse_ensemble(
            payload,
            "gefs",
            FETCHED,
            ("temp_c", "precip_mm"),
            pop_threshold_mm=THRESHOLD,
        )
        rain = frame.filter(pl.col("variable") == "precip_mm").sort("valid_time")
        assert rain["pexc"].to_list() == [pytest.approx(0.5), pytest.approx(0.75)]
        assert frame.filter(pl.col("variable") == "temp_c")["pexc"].null_count() == 2

    def test_without_a_threshold_pexc_stays_null(self):
        payload = hourly_payload(datetime(2026, 12, 1, 8, tzinfo=UTC), 1, [[1.0]])
        frame = parse_ensemble(payload, "gefs", FETCHED, ("precip_mm",))
        assert frame["pexc"].null_count() == frame.height

    def test_only_precipitation_gets_a_pexc_feature_column(self):
        payload = hourly_payload(
            datetime(2026, 12, 1, 8, tzinfo=UTC), 2, [[0.0, 1.0], [1.0, 1.0]]
        )
        frame = parse_ensemble(
            payload,
            "gefs",
            FETCHED,
            ("temp_c", "precip_mm"),
            pop_threshold_mm=THRESHOLD,
        )
        wide = ensemble_features(frame, snapshots(FETCHED + timedelta(hours=1)), 12.0)
        assert "ens__gefs__precip_mm__pexc" in wide.columns
        assert not [c for c in wide.columns if c.startswith("ens__gefs__temp_c__pexc")]

    def test_a_store_written_before_pexc_loads_and_appends(self, tmp_path):
        path = tmp_path / "ensembles.parquet"
        payload = hourly_payload(datetime(2026, 12, 1, 8, tzinfo=UTC), 1, [[1.0]])
        old = parse_ensemble(payload, "gefs", FETCHED, ("precip_mm",)).drop("pexc")
        old.write_parquet(path)
        loaded = load_ensembles(path)
        assert loaded["pexc"].null_count() == loaded.height
        fresh = parse_ensemble(
            payload,
            "gefs",
            FETCHED + timedelta(hours=1),
            ("precip_mm",),
            pop_threshold_mm=THRESHOLD,
        )
        new_rows, total = append_ensembles(path, fresh)
        assert (new_rows, total) == (1, 2)
        assert load_ensembles(path)["pexc"].drop_nulls().to_list() == [1.0]


class TestDailyMemberSums:
    def test_rejects_non_hour_aligned_days_and_duplicate_hours(self):
        start = datetime(2026, 12, 1, 0, tzinfo=UTC)
        whole = hourly_payload(start, 49, [[1.0] * 49])
        assert parse_ensemble_daily(
            whole,
            "gefs",
            FETCHED,
            timezone_name="Asia/Kolkata",
            pop_threshold_mm=THRESHOLD,
        ).is_empty()
        duplicate = hourly_payload(start + timedelta(hours=1), 24, [[1.0] * 24])
        duplicate["hourly"]["time"][1] = duplicate["hourly"]["time"][0]
        assert parse_ensemble_daily(
            duplicate, "gefs", FETCHED, timezone_name="UTC", pop_threshold_mm=THRESHOLD
        ).is_empty()

    def test_spring_forward_day_uses_its_23_intervals(self):
        start = datetime(2026, 3, 8, 9, tzinfo=UTC)
        payload = hourly_payload(start, 23, [[1.0] * 23])
        result = parse_ensemble_daily(
            payload, "gefs", FETCHED, timezone_name=TZ, pop_threshold_mm=THRESHOLD
        )
        assert result["forecast_date"].to_list() == [date(2026, 3, 8)]
        assert result["mean"].to_list() == [23.0]

    def test_only_fully_covered_local_days_are_kept(self):
        # 2026-12-02 PST runs 08:00Z..08:00Z; precipitation at t covers the
        # hour ending at t, so the day's rows are 09:00Z..08:00Z next day.
        start = datetime(2026, 12, 1, 0, tzinfo=UTC)
        hours = 24 * 3
        payload = hourly_payload(
            start, hours, [[0.1] * hours, [0.0] * hours, [0.02] * hours]
        )
        daily = parse_ensemble_daily(
            payload, "gefs", FETCHED, timezone_name=TZ, pop_threshold_mm=THRESHOLD
        )
        assert daily["forecast_date"].to_list() == [
            date(2026, 12, 1),
            date(2026, 12, 2),
        ]
        row = daily.row(0, named=True)
        assert row["mean"] == pytest.approx((2.4 + 0.0 + 0.48) / 3)
        assert row["pexc"] == pytest.approx(2 / 3)
        assert row["n_members"] == 3
        assert row["variable"] == "precip_sum_mm"

    def test_a_member_missing_an_hour_drops_out_of_that_day(self):
        start = datetime(2026, 12, 1, 9, tzinfo=UTC)
        broken = [1.0] * 24
        broken[5] = None
        payload = hourly_payload(start, 24, [[0.0] * 24, broken])
        daily = parse_ensemble_daily(
            payload, "gefs", FETCHED, timezone_name=TZ, pop_threshold_mm=THRESHOLD
        )
        assert daily.row(0, named=True)["n_members"] == 1
        assert daily.row(0, named=True)["pexc"] == 0.0

    def test_the_fall_back_day_needs_its_25_hours(self):
        # 2026-11-01 PDT->PST: 07:00Z to 08:00Z next day, 25 hourly intervals.
        start = datetime(2026, 11, 1, 8, tzinfo=UTC)
        full = parse_ensemble_daily(
            hourly_payload(start, 25, [[0.1] * 25]),
            "gefs",
            FETCHED,
            timezone_name=TZ,
            pop_threshold_mm=THRESHOLD,
        )
        assert full["forecast_date"].to_list() == [date(2026, 11, 1)]
        assert full["mean"].item() == pytest.approx(2.5)
        short = parse_ensemble_daily(
            hourly_payload(start, 24, [[0.1] * 24]),
            "gefs",
            FETCHED,
            timezone_name=TZ,
            pop_threshold_mm=THRESHOLD,
        )
        assert short.is_empty()

    def test_ingest_returns_both_stores_and_the_daily_one_appends(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml='[ensembles]\nmodels = ["gefs"]\n'
            'variables = ["temp_c", "precip_mm"]\n',
        )
        payload = hourly_payload(
            datetime(2026, 12, 1, 0, tzinfo=UTC), 72, [[0.5] * 72, [0.0] * 72]
        )
        result = ingest_ensembles(config, fetcher=lambda _url: payload, now=FETCHED)
        assert result.hourly.filter(pl.col("variable") == "precip_mm")[
            "pexc"
        ].to_list()[0] == pytest.approx(0.5)
        assert result.daily.height == 2
        path = tmp_path / "daily.parquet"
        assert append_ensembles_daily(path, result.daily) == (2, 2)
        assert append_ensembles_daily(path, result.daily) == (0, 2)

    def test_no_daily_rows_without_precipitation(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml='[ensembles]\nmodels = ["gefs"]\nvariables = ["temp_c"]\n',
        )
        payload = hourly_payload(datetime(2026, 12, 1, 0, tzinfo=UTC), 72, [[0.5] * 72])
        assert ingest_ensembles(config, fetcher=lambda _url: payload).daily.is_empty()

    def test_daily_features_are_as_of_the_fetch(self):
        payload = hourly_payload(
            datetime(2026, 12, 1, 0, tzinfo=UTC), 72, [[0.5] * 72, [0.0] * 72]
        )
        daily = parse_ensemble_daily(
            payload, "gefs", FETCHED, timezone_name=TZ, pop_threshold_mm=THRESHOLD
        )
        wide = ensemble_daily_features(
            daily, snapshots(FETCHED + timedelta(minutes=5)), 12.0
        )
        assert {"ens__gefs__precip_sum_mm__mean", "ens__gefs__precip_sum_mm__pexc"} <= (
            set(wide.columns)
        )
        assert wide["ens__gefs__precip_sum_mm__pexc"].to_list() == [0.5, 0.5]
        assert ensemble_daily_features(
            daily, snapshots(FETCHED - timedelta(minutes=5)), 12.0
        ).is_empty()


def matrix(product, columns, lead_hours):
    n = len(lead_hours)
    return ForecastMatrix.build(
        sources=("nws",),
        values=np.full((n, 1), 0.3),
        lead_hours=np.asarray(lead_hours, dtype=np.float64),
        features=pl.DataFrame(columns, schema=dict.fromkeys(columns, pl.Float64)),
        product=product,
    )


class TestExceedanceBlenders:
    def test_hourly_reads_hourly_pexc_and_averages_the_models(self):
        x = matrix(
            Product.HOURLY,
            {
                "ens__gefs__precip_mm__pexc": [0.2, None, None],
                "ens__aifs__precip_mm__pexc": [0.6, 0.4, None],
                "ens__gefs__precip_sum_mm__pexc": [0.9, 0.9, 0.9],
            },
            [1.0, 2.0, 3.0],
        )
        assert exceedance_columns(x) == [
            "ens__aifs__precip_mm__pexc",
            "ens__gefs__precip_mm__pexc",
        ]
        blender = EnsembleExceedancePop()
        point = blender.predict(x).point
        assert point[:2] == pytest.approx([0.4, 0.4])
        assert np.isnan(point[2])

    def test_daily_reads_the_member_day_sums(self):
        x = matrix(
            Product.DAILY,
            {
                "ens__gefs__precip_mm__pexc": [0.1],
                "ens__gefs__precip_sum_mm__pexc": [0.8],
            },
            [24.0],
        )
        assert EnsembleExceedancePop().predict(x).point == pytest.approx([0.8])

    def test_no_ensemble_columns_abstains(self):
        x = matrix(Product.HOURLY, {"other": [1.0]}, [1.0])
        assert np.isnan(EnsembleExceedancePop().predict(x).point).all()

    def test_platt_is_the_identity_until_both_classes_have_labels(self):
        x = matrix(Product.HOURLY, {"ens__gefs__precip_mm__pexc": [0.3] * 4}, [1.0] * 4)
        train = SupervisedSlice(
            x=x,
            y=np.zeros(4),
            variable=hourly_variable("pop"),
            source_kind=SourceKind.LIVE,
        )
        blender = EnsembleExceedancePlatt().fit(train)
        assert blender.predict(x).point == pytest.approx([0.3] * 4)
        assert blender.to_state()["input"] == "mean ens__*__pexc"

    def test_sparse_bucket_has_exact_identity_even_with_a_global_fit(self):
        feature = "ens__gefs__precip_mm__pexc"
        x = matrix(
            Product.HOURLY,
            {feature: [None] * 100 + [0.8] * 50},
            [0.5] * 100 + [6.0] * 50,
        )
        train = SupervisedSlice(
            x=x,
            y=np.array([0.0] * 100 + [1.0] * 10 + [0.0] * 40),
            variable=hourly_variable("pop"),
            source_kind=SourceKind.LIVE,
        )
        inputs = matrix(
            Product.HOURLY, {feature: [0.0, 0.8, 1.0, 0.8]}, [0.5] * 3 + [6.0]
        )
        point = EnsembleExceedancePlatt().fit(train).predict(inputs).point
        np.testing.assert_array_equal(point[:3], [0.0, 0.8, 1.0])
        assert point[3] == pytest.approx(0.2, abs=0.01)

    def test_registered_for_pop_on_both_products(self):
        assert daily_variable("pop").name == "pop"
        for method_id in ("ens_exceedance_pop", "ens_exceedance_platt"):
            assert get_factory(method_id)().method_id == method_id


def test_daily_matrix_rows_gain_the_as_of_member_sum_features(tmp_path):
    from grounded_weather_forecast.dataset.matrix import _join_daily_ensembles

    config = write_config(tmp_path)
    payload = hourly_payload(
        datetime(2026, 12, 1, 0, tzinfo=UTC), 72, [[0.5] * 72, [0.0] * 72]
    )
    daily = parse_ensemble_daily(
        payload, "gefs", FETCHED, timezone_name=TZ, pop_threshold_mm=THRESHOLD
    )
    issue = FETCHED + timedelta(minutes=5)
    wide = pl.DataFrame(
        {
            "issue_time": [issue, issue, issue],
            "forecast_date": [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)],
        },
        schema={"issue_time": pl.Datetime("us", "UTC"), "forecast_date": pl.Date()},
    )
    joined = _join_daily_ensembles(wide, daily, snapshots(issue), config)
    assert joined.height == 3
    assert joined["ens__gefs__precip_sum_mm__pexc"].to_list() == [0.5, 0.5, None]
    assert _join_daily_ensembles(wide, None, snapshots(issue), config).equals(wide)


def test_active_stores_filter_unverifiable_event_metadata(tmp_path):
    config = write_config(
        tmp_path,
        extra_toml='[ensembles]\nenabled = true\nmodels = ["gefs"]\nvariables = ["precip_mm"]\n',
    )
    start = datetime(2026, 12, 1, 0, tzinfo=UTC)
    payload = hourly_payload(start, 72, [[0.5] * 72])
    for offset, threshold in enumerate((1.0, THRESHOLD, THRESHOLD)):
        fetched = FETCHED + timedelta(hours=offset)
        hourly = parse_ensemble(
            payload, "gefs", fetched, ("precip_mm",), pop_threshold_mm=threshold
        )
        if offset == 2:
            hourly = hourly.drop("pexc_threshold_mm")
        append_ensembles(ensembles_path(config), hourly)
        daily = parse_ensemble_daily(
            payload,
            "gefs",
            fetched,
            timezone_name=TZ if offset < 2 else "UTC",
            pop_threshold_mm=threshold,
        )
        append_ensembles_daily(ensembles_daily_path(config), daily)
    hourly = active_ensembles(config)
    assert hourly is not None
    assert hourly["mean"].null_count() == 0
    assert hourly["pexc"].drop_nulls().to_list() == [1.0] * 72
    daily = active_ensembles_daily(config)
    assert daily is not None
    assert daily["aggregation_timezone"].unique().to_list() == [TZ]
    assert daily["pexc"].null_count() == 2
    assert daily["pexc"].drop_nulls().to_list() == [1.0, 1.0]
