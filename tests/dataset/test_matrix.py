import json
import os
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import (
    canonical_minute_frame,
    make_forecast_db,
    make_station_db,
    minute_series,
    unblocked_pipe,
    utc,
    write_config,
)

import grounded_weather_forecast.dataset.matrix as matrix_module
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    Product,
    SourceKind,
    TruthSemantics,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.dataset.matrix import (
    _apply_variable_exclusions,
    _drop_capped_leads,
    _equal_weight_daily_aggregates,
    _observation_trends,
    assert_single_kind,
    build_daily_matrix,
    build_hourly_matrix,
    matrix_path,
    matrix_sources,
    to_forecast_matrix,
    to_supervised_slice,
    write_dataset,
)
from grounded_weather_forecast.dataset.providers import (
    read_daily_long,
    read_hourly_long,
    read_run_completions,
)
from grounded_weather_forecast.dataset.snapshots import snapshot_times
from grounded_weather_forecast.dataset.truth import truth_daily, truth_hourly
from grounded_weather_forecast.storage import dataset_lock
from grounded_weather_forecast.serve.dataset_snapshot import (
    DatasetIntegrityError,
    load_live_snapshot,
)

FETCH = "2026-03-22T11:30:00+00:00"
ISSUE = utc(2026, 3, 22, 12, 0, 30)
VALID = utc(2026, 3, 22, 18, 0)


def build_fixture(tmp_path):
    make_forecast_db(
        tmp_path / "fx.sqlite",
        [
            {
                "completed_at": "2026-03-22T12:00:30+00:00",
                "results": [
                    {
                        "provider": "nws",
                        "fetched_at": FETCH,
                        "hourly": [
                            (VALID, {"temperature": 10.0, "wind_speed": 3.0}),
                            (
                                utc(2026, 3, 22, 19),
                                {"temperature": 11.0, "wind_speed": 4.0},
                            ),
                        ],
                        "daily": [
                            (
                                "2026-03-23",
                                {"temperature_max": 15.0, "temperature_min": 2.0},
                            )
                        ],
                    },
                    {
                        "provider": "open_meteo",
                        "model": "best_match",
                        "fetched_at": FETCH,
                        "hourly": [(VALID, {"temperature": 12.0})],
                    },
                ],
            }
        ],
    )
    return write_config(tmp_path, min_hour_coverage=0.1, min_day_coverage=0.01)


@pytest.fixture
def fixture_config(tmp_path):
    return build_fixture(tmp_path)


def truth_frames(config):
    ts = minute_series(ISSUE - timedelta(minutes=10), 10) + minute_series(
        VALID - timedelta(minutes=5), 11
    )
    temps = [5.0] * 10 + [9.0] * 11
    minute = canonical_minute_frame(ts, temp_c=temps, wind_speed_ms=[1.0] * 21)
    return minute, truth_hourly(minute, config), truth_daily(minute, config)


class TestBuildHourlyMatrix:
    def test_wide_shape_and_values(self, fixture_config):
        config = fixture_config
        hourly_long = read_hourly_long(config.forecasts)
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, _ = truth_frames(config)
        matrix = build_hourly_matrix(
            hourly_long, snapshots, hourly_truth, minute, config
        )
        assert matrix.height == 2  # two valid hours
        row = matrix.filter(pl.col("valid_time") == VALID).row(0, named=True)
        assert row["fx__nws__temp_c"] == 10.0
        assert row["fx__open_meteo__temp_c"] == 12.0
        assert row["fx__nws__wind_speed_ms"] == 3.0
        assert row["fx__open_meteo__wind_speed_ms"] is None
        assert row["age__nws"] == pytest.approx(0.5083, abs=0.001)
        assert row["lead_hours"] == pytest.approx(5.99, abs=0.02)
        assert row["lead_bucket"] == "3-6h"
        assert row["source_kind"] == "live"
        assert row["valid_hour_local"] == 11  # 18 UTC = 11:00 PDT
        assert row["obs__temp_c"] == pytest.approx(5.0)  # issue-time obs
        assert row["t__temp_c__inst"] == pytest.approx(9.0)  # valid-time truth

    def test_trends_use_clock_time_on_irregular_observations(self):
        minutes = (0, 1, 2, 4, 5, 6, 10, 11, 12, 14, 15)
        times = [ISSUE + timedelta(minutes=minute) for minute in minutes]
        frame = canonical_minute_frame(
            times, temp_c=[float(minute) for minute in minutes]
        )

        trends = _observation_trends(frame)

        final = trends.filter(pl.col("ts") == times[-1]).row(0, named=True)
        assert final["obs__temp_c__trend15m"] == pytest.approx(60.0)

    def test_trends_are_null_across_observation_gap(self):
        minutes = (0, 1, 2, 20, 21, 22)
        times = [ISSUE + timedelta(minutes=minute) for minute in minutes]
        frame = canonical_minute_frame(
            times, temp_c=[float(minute) for minute in minutes]
        )

        trends = _observation_trends(frame)

        final = trends.filter(pl.col("ts") == times[-1]).row(0, named=True)
        assert final["obs__temp_c__trend15m"] is None

    def test_trends_support_regular_five_minute_cadence(self):
        times = [ISSUE + timedelta(minutes=minute) for minute in range(0, 31, 5)]
        frame = canonical_minute_frame(
            times, temp_c=[float(minute) for minute in range(0, 31, 5)]
        )

        trends = _observation_trends(frame)

        final = trends.filter(pl.col("ts") == times[-1]).row(0, named=True)
        assert final["obs__temp_c__trend15m"] == pytest.approx(60.0)

    def test_trends_require_three_observations_across_span(self):
        times = [ISSUE, ISSUE + timedelta(minutes=10)]
        frame = canonical_minute_frame(times, temp_c=[0.0, 10.0])

        trends = _observation_trends(frame)

        final = trends.filter(pl.col("ts") == times[-1]).row(0, named=True)
        assert final["obs__temp_c__trend15m"] is None

    def test_empty_long_gives_empty_matrix(self, fixture_config):
        config = fixture_config
        empty = read_hourly_long(config.forecasts).clear()
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, _ = truth_frames(config)
        matrix = build_hourly_matrix(empty, snapshots, hourly_truth, minute, config)
        assert matrix.is_empty()

    def test_provider_qc_does_not_mix_historical_vintages(self, tmp_path):
        sources = ("alpha", "beta", "gamma", "delta", "epsilon")
        fetched_times = (
            utc(2026, 3, 22, 6),
            utc(2026, 3, 22, 7),
            utc(2026, 3, 22, 8),
            utc(2026, 3, 22, 9),
            utc(2026, 3, 22, 11, 30),
        )
        make_forecast_db(
            tmp_path / "fx.sqlite",
            [
                {
                    "completed_at": (fetched_at + timedelta(minutes=5)).isoformat(),
                    "results": [
                        {
                            "provider": source,
                            "fetched_at": fetched_at.isoformat(),
                            "hourly": [
                                (
                                    VALID,
                                    {
                                        "pressure_sea": 1040.0
                                        if fetched_at == fetched_times[-1]
                                        else 1010.0
                                    },
                                )
                            ],
                        }
                        for source in sources
                    ],
                }
                for fetched_at in fetched_times
            ],
        )
        config = write_config(tmp_path, sources=sources, min_hour_coverage=0.1)
        snapshots = pl.DataFrame(
            {"issue_time": [ISSUE]},
            schema={"issue_time": pl.Datetime("us", "UTC")},
        )
        minute, hourly_truth, _ = truth_frames(config)

        matrix = build_hourly_matrix(
            read_hourly_long(config.forecasts),
            snapshots,
            hourly_truth,
            minute,
            config,
        )

        row = matrix.row(0, named=True)
        assert {row[f"fx__{source}__pressure_sea_hpa"] for source in sources} == {
            1040.0
        }


class TestProvenance:
    def test_mixed_kinds_rejected(self):
        frame = pl.DataFrame({"source_kind": ["live", "synthetic"]})
        with pytest.raises(MixedProvenanceError):
            assert_single_kind(frame)

    def test_allow_mixed(self):
        frame = pl.DataFrame({"source_kind": ["live", "synthetic"]})
        assert assert_single_kind(frame, allow_mixed=True) == "mixed"

    def test_empty_defaults_live(self):
        assert assert_single_kind(pl.DataFrame({"source_kind": []})) == "live"


class TestSupervisedSlice:
    def test_slice_shapes_and_availability(self, fixture_config):
        config = fixture_config
        hourly_long = read_hourly_long(config.forecasts)
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, _ = truth_frames(config)
        matrix = build_hourly_matrix(
            hourly_long, snapshots, hourly_truth, minute, config
        )
        s = to_supervised_slice(
            matrix,
            hourly_variable("temp_c"),
            semantics=TruthSemantics.INSTANTANEOUS,
        )
        # only VALID hour has truth (the second hour has no station samples)
        assert s.x.n_rows == 1
        assert s.x.sources == ("nws", "open_meteo")
        assert s.y[0] == pytest.approx(9.0)
        assert s.x.values[0].tolist() == [10.0, 12.0]
        assert bool(s.x.availability.all())
        assert s.source_kind is SourceKind.LIVE
        assert all(not c.startswith("t__") for c in s.x.features.columns)
        assert not any(c.endswith("_cov") for c in s.x.features.columns)
        assert s.x.features["valid_time"][0] == VALID
        assert s.x.features["truth_known_at"][0] == VALID + timedelta(hours=2)

    def test_matrix_sources(self, fixture_config):
        config = fixture_config
        hourly_long = read_hourly_long(config.forecasts)
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, _ = truth_frames(config)
        matrix = build_hourly_matrix(
            hourly_long, snapshots, hourly_truth, minute, config
        )
        assert matrix_sources(matrix) == ("nws", "open_meteo")


class TestBuildDailyMatrix:
    def test_daily_matrix(self, fixture_config):
        config = fixture_config
        hourly_long = read_hourly_long(config.forecasts)
        daily_long = read_daily_long(config.forecasts)
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, daily_truth = truth_frames(config)
        hourly_matrix = build_hourly_matrix(
            hourly_long, snapshots, hourly_truth, minute, config
        )
        daily_matrix = build_daily_matrix(
            daily_long, snapshots, hourly_matrix, daily_truth, config
        )
        assert daily_matrix.height == 1
        row = daily_matrix.row(0, named=True)
        assert row["fxd__nws__temp_max_c"] == 15.0
        assert row["lead_days"] == 1  # issue Mar 22 local -> target Mar 23
        assert row["lead_bucket"] == "D1"
        assert row["source_kind"] == "live"
        # rows past the last bucket edge are dropped, never a None slice
        assert daily_matrix["lead_bucket"].null_count() == 0
        # per-source hourly-path extreme features ride along for the daily heads
        assert any(
            column.startswith("path__") and column.endswith("__max")
            for column in daily_matrix.columns
        )
        contract = to_forecast_matrix(
            daily_matrix, daily_variable("temp_max_c"), daily=True
        )
        assert contract.product is Product.DAILY
        assert contract.lead_hours[0] == 24.0
        assert contract.features["forecast_date"][0].isoformat() == "2026-03-23"
        assert contract.features["truth_known_at"][0] == utc(2026, 3, 24, 8)
        # ...and reach the blender contract, not just the matrix
        assert any(
            column.startswith("path__") and column.endswith("__max")
            for column in contract.features.columns
        )

    def test_ewagg_from_hourly(self, fixture_config):
        config = fixture_config
        hourly_long = read_hourly_long(config.forecasts)
        daily_long = read_daily_long(config.forecasts)
        snapshots = snapshot_times(read_run_completions(config.forecasts))
        minute, hourly_truth, daily_truth = truth_frames(config)
        hourly_matrix = build_hourly_matrix(
            hourly_long, snapshots, hourly_truth, minute, config
        )
        # target Mar 22 local: both forecast hours fall on it (11:00, 12:00 PDT)
        daily_matrix = build_daily_matrix(
            daily_long, snapshots, hourly_matrix, daily_truth, config
        ).join(
            hourly_matrix.select(pl.first("issue_time")).unique(),
            on="issue_time",
            how="inner",
        )
        agg = daily_matrix  # nothing on Mar 22 in daily_long, so check directly
        ew = _equal_weight_daily_aggregates(hourly_matrix, config)
        row = ew.row(0, named=True)
        # hour 1: mean(10, 12) = 11; hour 2: mean(11) = 11
        assert row["ewagg__temp_max_c"] == pytest.approx(11.0)
        assert row["ewagg__temp_min_c"] == pytest.approx(11.0)
        assert agg.height >= 0

    def test_ewagg_coverage_uses_dst_day_length(self, tmp_path):
        config = write_config(tmp_path)
        start = utc(2026, 3, 8, 8)
        hourly = pl.DataFrame(
            {
                "issue_time": [utc(2026, 3, 8)] * 23,
                "valid_time": [start + timedelta(hours=hour) for hour in range(23)],
                "fx__nws__temp_c": [10.0] * 23,
                "fx__nws__pop": [0.0] * 23,
                "fx__nws__precip_mm": [0.0] * 23,
            },
            schema_overrides={
                "issue_time": pl.Datetime("us", "UTC"),
                "valid_time": pl.Datetime("us", "UTC"),
            },
        )
        row = _equal_weight_daily_aggregates(hourly, config).row(0, named=True)
        assert row["ewagg__coverage_frac"] == pytest.approx(1.0)

    def test_ensemble_mean_extremes_need_most_of_the_day(self, tmp_path):
        config = write_config(tmp_path)
        start = utc(2026, 3, 10, 7)  # local midnight PDT
        hours = 24
        full = [5.0 + hour * 0.5 for hour in range(hours)]
        sparse = [7.0] * 12 + [None] * 12
        hourly = pl.DataFrame(
            {
                "issue_time": [utc(2026, 3, 9)] * hours,
                "valid_time": [start + timedelta(hours=hour) for hour in range(hours)],
                "fx__nws__temp_c": [10.0] * hours,
                "fx__nws__pop": [0.0] * hours,
                "fx__nws__precip_mm": [0.0] * hours,
                "ens__gefs__temp_c__mean": full,
                "ens__gefs__temp_c__sd": [1.0] * hours,
                "ens__aifs__temp_c__mean": sparse,
            },
            schema_overrides={
                "issue_time": pl.Datetime("us", "UTC"),
                "valid_time": pl.Datetime("us", "UTC"),
                "ens__aifs__temp_c__mean": pl.Float64,
            },
        )
        row = _equal_weight_daily_aggregates(hourly, config).row(0, named=True)
        assert row["ens__gefs__temp_max_c__mean"] == pytest.approx(16.5)
        assert row["ens__gefs__temp_min_c__mean"] == pytest.approx(5.0)
        # half a day of members cannot see the real extreme
        assert row["ens__aifs__temp_max_c__mean"] is None
        assert row["ens__aifs__temp_min_c__mean"] is None
        # only the mean path becomes a daily source; spread stays hourly
        assert not any("temp_max_c__sd" in column for column in row)


class TestWriteDataset:
    def test_snapshot_rejects_live_file_without_manifest(self, tmp_path):
        config = write_config(tmp_path)
        config.dataset.dir.mkdir(parents=True, exist_ok=True)
        (config.dataset.dir / "truth_minute.parquet").write_bytes(b"partial")
        with pytest.raises(DatasetIntegrityError, match="without a manifest"):
            load_live_snapshot(config)

    def test_end_to_end(self, tmp_path):
        config = build_fixture(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [
                ("2026-03-22 17:56:00", {"outTemp": 48.0, "outHumi": 50.0}),
                ("2026-03-22 17:57:00", {"outTemp": 48.2, "outHumi": 50.0}),
            ],
        )
        manifest = write_dataset(config)
        assert set(manifest.files) == {
            "truth_minute",
            "truth_hourly",
            "truth_daily",
            "forecasts_long",
            "daily_long",
            "minutely_long",
            "hourly_matrix",
            "daily_matrix",
        }
        live_matrix = matrix_path(config.dataset.dir, "hourly", "live")
        assert live_matrix.exists()
        assert (config.dataset.dir / "manifest.json").exists()
        matrix = pl.read_parquet(live_matrix)
        assert matrix.height == 2
        assert manifest.files["forecasts_long"].rows == 3

    def test_configured_neighbors_become_as_of_features(self, tmp_path):
        from dataclasses import replace

        from grounded_weather_forecast.config import NeighborsConfig
        from grounded_weather_forecast.dataset.neighbor_obs import (
            append_neighbor_obs,
            neighbor_store_path,
            parse_observations,
        )

        config = build_fixture(tmp_path)
        config = replace(config, neighbors=NeighborsConfig(stations=("E9934", "HHPC1")))
        make_station_db(
            tmp_path / "station.db",
            [("2026-03-22 17:56:00", {"outTemp": 48.0})],
        )
        report = {
            "properties": {
                "timestamp": "2026-03-22T11:40:00+00:00",
                "temperature": {"value": 8.5, "unitCode": "wmoUnit:degC"},
            }
        }
        path = neighbor_store_path(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        append_neighbor_obs(
            path,
            parse_observations(
                {"features": [report]}, "E9934", utc(2026, 3, 22, 11, 50)
            ),
        )
        write_dataset(config)
        matrix = pl.read_parquet(matrix_path(config.dataset.dir, "hourly", "live"))
        assert matrix["nbr__E9934__temp_c"].to_list() == [8.5, 8.5]
        assert matrix["nbr__HHPC1__temp_c"].null_count() == matrix.height
        contract = to_forecast_matrix(matrix, hourly_variable("temp_c"))
        assert "nbr__E9934__age_min" in contract.features.columns

    def test_fingerprint_stable_across_rebuilds(self, tmp_path):
        config = build_fixture(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [("2026-03-22 17:56:00", {"outTemp": 48.0})],
        )
        first = write_dataset(config)
        second = write_dataset(config)
        assert first.fingerprint == second.fingerprint

    def test_snapshot_rejects_corrupt_parquet_and_manifest_mismatch(self, tmp_path):
        config = build_fixture(tmp_path)
        make_station_db(
            tmp_path / "station.db", [("2026-03-22 17:56:00", {"outTemp": 48.0})]
        )
        write_dataset(config)
        assert load_live_snapshot(config).hourly.height == 2
        matrix = matrix_path(config.dataset.dir, "hourly", "live")
        matrix.write_bytes(b"invalid parquet")
        with pytest.raises(DatasetIntegrityError, match="hourly_matrix differs"):
            load_live_snapshot(config)

    def test_snapshot_refuses_partial_dataset_publication(self, tmp_path, monkeypatch):
        config = build_fixture(tmp_path)
        make_station_db(
            tmp_path / "station.db", [("2026-03-22 17:56:00", {"outTemp": 48.0})]
        )
        write_dataset(config)
        paths = matrix_module.DatasetPaths.in_dir(config.dataset.dir)
        original_replace = Path.replace
        replacements = 0

        def fail_after_first(path, target):
            nonlocal replacements
            replacements += 1
            if replacements == 2:
                raise OSError("injected publication failure")
            return original_replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_after_first)
        frames = {
            name: (getattr(paths, name), pl.DataFrame({"new_generation": [1]}))
            for name in (
                "truth_minute",
                "truth_hourly",
                "truth_daily",
                "forecasts_long",
                "daily_long",
                "minutely_long",
                "hourly_matrix",
                "daily_matrix",
            )
        }
        with pytest.raises(OSError, match="injected publication failure"):
            matrix_module._publish_dataset(
                frames, paths.manifest, sources=("alpha",), snapshots=1
            )
        monkeypatch.setattr(Path, "replace", original_replace)
        with pytest.raises(DatasetIntegrityError, match="differs"):
            load_live_snapshot(config)


class TestDatasetPublication:
    def test_reader_sees_old_or_complete_new_generation(self, tmp_path, monkeypatch):
        first_path = tmp_path / "first.parquet"
        second_path = tmp_path / "second.parquet"
        manifest_path = tmp_path / "manifest.json"
        pl.DataFrame({"generation": [0]}).write_parquet(first_path)
        pl.DataFrame({"generation": [0]}).write_parquet(second_path)
        manifest_path.write_text('{"fingerprint": "old"}', encoding="utf-8")
        attempted = threading.Event()
        real_lock = matrix_module.dataset_lock

        @contextmanager
        def observed_lock(directory, timeout=None):
            attempted.set()
            with real_lock(directory, timeout=timeout):
                yield

        monkeypatch.setattr(matrix_module, "dataset_lock", observed_lock)
        result = []

        def publish():
            result.append(
                matrix_module._publish_dataset(
                    {
                        "first": (first_path, pl.DataFrame({"generation": [1]})),
                        "second": (second_path, pl.DataFrame({"generation": [1]})),
                    },
                    manifest_path,
                    sources=("alpha",),
                    snapshots=1,
                )
            )

        with dataset_lock(tmp_path):
            thread = threading.Thread(target=publish)
            thread.start()
            assert attempted.wait(timeout=2)
            assert pl.read_parquet(first_path)["generation"].to_list() == [0]
            assert pl.read_parquet(second_path)["generation"].to_list() == [0]
            assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
                "fingerprint": "old"
            }
        thread.join(timeout=2)

        assert not thread.is_alive()
        assert len(result) == 1
        assert pl.read_parquet(first_path)["generation"].to_list() == [1]
        assert pl.read_parquet(second_path)["generation"].to_list() == [1]
        assert (
            json.loads(manifest_path.read_text(encoding="utf-8"))["fingerprint"]
            == result[0].fingerprint
        )
        assert not list(tmp_path.glob(".*.tmp"))

    def test_reader_blocks_until_manifest_last_publication_finishes(
        self, tmp_path, monkeypatch
    ):
        first_path = tmp_path / "first.parquet"
        second_path = tmp_path / "second.parquet"
        manifest_path = tmp_path / "manifest.json"
        pl.DataFrame({"generation": [0]}).write_parquet(first_path)
        pl.DataFrame({"generation": [0]}).write_parquet(second_path)
        manifest_path.write_text('{"fingerprint": "old"}', encoding="utf-8")
        first_replaced = threading.Event()
        finish_publication = threading.Event()
        reader_attempted = threading.Event()
        reader_finished = threading.Event()
        replacement_order = []
        original_replace = Path.replace

        def tracked_replace(path, target):
            replacement_order.append(Path(target).name)
            result = original_replace(path, target)
            if Path(target) == first_path:
                first_replaced.set()
                assert finish_publication.wait(timeout=2)
            return result

        monkeypatch.setattr(Path, "replace", tracked_replace)
        published = []
        observed = []

        def publish():
            published.append(
                matrix_module._publish_dataset(
                    {
                        "first": (first_path, pl.DataFrame({"generation": [1]})),
                        "second": (second_path, pl.DataFrame({"generation": [1]})),
                    },
                    manifest_path,
                    sources=("alpha",),
                    snapshots=1,
                )
            )

        def read():
            reader_attempted.set()
            with dataset_lock(tmp_path):
                observed.append(
                    (
                        pl.read_parquet(first_path)["generation"].item(),
                        pl.read_parquet(second_path)["generation"].item(),
                        json.loads(manifest_path.read_text(encoding="utf-8"))[
                            "fingerprint"
                        ],
                    )
                )
            reader_finished.set()

        publisher = threading.Thread(target=publish)
        publisher.start()
        assert first_replaced.wait(timeout=2)
        reader = threading.Thread(target=read)
        reader.start()
        assert reader_attempted.wait(timeout=2)
        assert not reader_finished.wait(timeout=0.05)
        finish_publication.set()
        publisher.join(timeout=2)
        reader.join(timeout=2)

        assert not publisher.is_alive()
        assert not reader.is_alive()
        assert replacement_order[-1] == "manifest.json"
        assert observed == [(1, 1, published[0].fingerprint)]
        assert not list(tmp_path.glob(".*.tmp"))

    def test_staged_files_are_cleaned_when_staging_fails(self, tmp_path, monkeypatch):
        original = matrix_module.stage_parquet
        calls = 0

        def fail_second(frame, path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("boom")
            return original(frame, path)

        monkeypatch.setattr(matrix_module, "stage_parquet", fail_second)
        with pytest.raises(OSError, match="boom"):
            matrix_module._publish_dataset(
                {
                    "first": (tmp_path / "first.parquet", pl.DataFrame({"x": [1]})),
                    "second": (
                        tmp_path / "second.parquet",
                        pl.DataFrame({"x": [2]}),
                    ),
                },
                tmp_path / "manifest.json",
                sources=(),
                snapshots=0,
            )
        assert not list(tmp_path.glob(".*.tmp"))


class TestSourceLimits:
    """Per-variable exclusion and per-source lead caps on the long frame."""

    def snap(self):
        return pl.DataFrame(
            {
                "source": ["nws", "nws", "weatherapi", "weatherapi"],
                "lead_hours": [12.0, 200.0, 12.0, 200.0],
                "temp_c": [10.0, 11.0, 12.0, 13.0],
                "dew_point_c": [5.0, 6.0, 7.0, 8.0],
            }
        )

    def test_exclusion_nulls_only_the_named_pair(self):
        out = _apply_variable_exclusions(
            self.snap(),
            (("weatherapi", "dew_point_c"),),
            ("temp_c", "dew_point_c"),
        )
        weatherapi = out.filter(pl.col("source") == "weatherapi")
        assert weatherapi["dew_point_c"].to_list() == [None, None]
        assert weatherapi["temp_c"].to_list() == [12.0, 13.0]
        assert out.filter(pl.col("source") == "nws")["dew_point_c"].to_list() == [
            5.0,
            6.0,
        ]

    def test_exclusion_ignores_unknown_variable(self):
        out = _apply_variable_exclusions(
            self.snap(), (("nws", "not_a_variable"),), ("temp_c", "dew_point_c")
        )
        assert out.equals(self.snap())

    def test_lead_cap_drops_only_the_named_source(self):
        out = _drop_capped_leads(
            self.snap(), {"weatherapi": 100.0}, pl.col("lead_hours")
        )
        assert out.filter(pl.col("source") == "weatherapi")["lead_hours"].to_list() == [
            12.0
        ]
        assert out.filter(pl.col("source") == "nws")["lead_hours"].to_list() == [
            12.0,
            200.0,
        ]

    def test_no_caps_is_identity(self):
        assert _drop_capped_leads(self.snap(), {}, pl.col("lead_hours")).equals(
            self.snap()
        )


@pytest.mark.parametrize("synthetic", [False, True])
def test_build_records_observation_read_clock_once(
    fixture_config, monkeypatch, synthetic
):
    config = fixture_config
    read_clock = utc(2026, 3, 22, 18, 59, 30)
    published_clock = read_clock + timedelta(seconds=60)
    ticks = iter([read_clock, published_clock])

    class Clock:
        @staticmethod
        def now(tz):
            return next(ticks)

    monkeypatch.setattr(matrix_module, "datetime", Clock)
    make_station_db(config.station.db_path, [(ISSUE.isoformat(), {"outTemp": 41.0})])
    observations = matrix_module.read_observations(config.station)
    reads = []

    def read(_station):
        reads.append(True)
        return observations

    monkeypatch.setattr(matrix_module, "read_observations", read)
    if synthetic:
        long = read_hourly_long(config.forecasts).with_columns(
            pl.lit("synthetic").alias("source_kind")
        )
        matrix_module.write_synthetic_matrix(config, long)
        path = config.dataset.dir / "manifest_synthetic.json"
    else:
        matrix_module.write_dataset(config)
        path = config.dataset.dir / "manifest.json"
    raw = json.loads(path.read_text())
    assert raw["truth_snapshot_at"] == read_clock.isoformat()
    assert raw["created_at"] == published_clock.isoformat()
    assert reads == [True]


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b'{"incomplete_publication": "2026-03-01T00:00:00+00:00"}', True),
        (b'{"created_at": "2026-03-01T00:00:00+00:00", "files": {}}', False),
        (b'["incomplete_publication"]', False),
        (b"not json", False),
        (b"\x80\x81", False),
        (b"[" * 100_000 + b"]" * 100_000, False),
    ],
    ids=[
        "placeholder",
        "committed",
        "not an object",
        "not json",
        "not text",
        "too deeply nested",
    ],
)
def test_is_placeholder_recognises_only_an_unfinished_publication(
    tmp_path, data, expected
):
    manifest = tmp_path / "manifest_synthetic.json"
    manifest.write_bytes(data)

    assert matrix_module.is_placeholder(manifest) is expected


def test_is_placeholder_lets_a_read_error_through(tmp_path):
    with pytest.raises(FileNotFoundError):
        matrix_module.is_placeholder(tmp_path / "manifest_synthetic.json")


def a_named_pipe(path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes on this platform")
    os.mkfifo(path)


def a_directory(path):
    path.mkdir()


def a_symbolic_link(path):
    target = path.with_name("target.json")
    target.write_text(json.dumps({matrix_module.INCOMPLETE_PUBLICATION: "now"}))
    try:
        path.symlink_to(target)
    except (NotImplementedError, OSError) as error:
        pytest.skip(f"no symbolic links here: {error}")


@pytest.mark.parametrize(
    "make", [a_named_pipe, a_directory, a_symbolic_link], ids=lambda make: make.__name__
)
def test_is_placeholder_refuses_anything_but_a_regular_file(tmp_path, make):
    """Nothing blocks the lock-holder: a named pipe is refused, never opened."""
    manifest = tmp_path / "manifest_synthetic.json"
    make(manifest)

    with (
        unblocked_pipe(manifest) as opened,
        pytest.raises(OSError, match="expected a regular file at"),
    ):
        matrix_module.is_placeholder(manifest)

    assert not opened.is_set()
