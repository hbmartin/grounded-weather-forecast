from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import (
    canonical_minute_frame,
    make_forecast_db,
    make_station_db,
    minute_series,
    write_config,
)

from grounded_weather_forecast.config import EnsemblesConfig
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.dataset.ensembles import (
    ENSEMBLE_MEAN_SUFFIX,
    EnsembleError,
    append_ensembles,
    backfill_ensembles,
    build_ensemble_backfill_url,
    build_ensemble_url,
    ensemble_features,
    ensemble_mean_model,
    ingest_ensembles,
    parse_ensemble,
    parse_ensemble_mean_runs,
    trim_backfill_to_live,
)
from grounded_weather_forecast.dataset.matrix import (
    active_ensembles,
    build_hourly_matrix,
    to_supervised_slice,
)
from grounded_weather_forecast.dataset.providers import read_hourly_long
from grounded_weather_forecast.dataset.truth import truth_hourly
from grounded_weather_forecast.serve.predict import build_snapshot
from grounded_weather_forecast.timeutil import utc

FETCHED = utc(2026, 3, 22, 11, 30)
ISSUE = utc(2026, 3, 22, 12, 0, 30)
VALID = utc(2026, 3, 22, 18, 0)
VARIABLES = ("temp_c", "wind_speed_ms")


def payload(times=("2026-03-22T18:00", "2026-03-22T19:00")):
    n = len(times)
    return {
        "hourly": {
            "time": list(times),
            "temperature_2m": [10.0] * n,
            "temperature_2m_member01": [12.0] * n,
            "temperature_2m_member02": [14.0] * n,
            "wind_speed_10m": [3.0] * n,
            "wind_speed_10m_member01": [None] * n,
        }
    }


class TestParseEnsemble:
    def test_statistics_over_members(self):
        frame = parse_ensemble(payload(), "gefs", FETCHED, VARIABLES)
        temp = frame.filter(
            (pl.col("variable") == "temp_c") & (pl.col("valid_time") == VALID)
        ).row(0, named=True)
        members = np.array([10.0, 12.0, 14.0])
        assert temp["mean"] == pytest.approx(12.0)
        assert temp["sd"] == pytest.approx(float(members.std(ddof=1)))
        assert temp["p50"] == pytest.approx(12.0)
        assert temp["p10"] == pytest.approx(float(np.quantile(members, 0.1)))
        assert temp["n_members"] == 3

    def test_null_members_excluded(self):
        frame = parse_ensemble(payload(), "gefs", FETCHED, VARIABLES)
        wind = frame.filter(pl.col("variable") == "wind_speed_ms").row(0, named=True)
        assert wind["n_members"] == 1
        assert wind["mean"] == pytest.approx(3.0)
        assert wind["sd"] is None  # a single member has no spread

    def test_missing_hourly_block_raises(self):
        with pytest.raises(EnsembleError, match=r"hourly\.time"):
            parse_ensemble({}, "gefs", FETCHED, VARIABLES)

    def test_no_requested_variables_raises(self):
        with pytest.raises(EnsembleError, match="no requested variables"):
            parse_ensemble(payload(), "gefs", FETCHED, ("pressure_sea_hpa",))


class TestIngestAndAppend:
    def make_config(self, tmp_path):
        return write_config(
            tmp_path,
            extra_toml='[ensembles]\nmodels = ["gefs", "aifs"]\n',
        )

    def test_url_carries_model_and_variables(self, tmp_path):
        config = self.make_config(tmp_path)
        url = build_ensemble_url(config, "gefs")
        assert "models=gefs" in url
        assert "temperature_2m" in url
        assert "wind_speed_unit=ms" in url

    def test_ingest_fetches_every_model(self, tmp_path):
        config = self.make_config(tmp_path)
        seen: list[str] = []

        def fetcher(url):
            seen.append(url)
            return payload()

        frame = ingest_ensembles(config, fetcher=fetcher, now=FETCHED).hourly
        assert len(seen) == 2
        assert sorted(frame["model"].unique().to_list()) == ["aifs", "gefs"]

    def test_each_model_is_stamped_after_its_fetch(self, tmp_path, monkeypatch):
        config = self.make_config(tmp_path)
        stamps = iter(
            (
                utc(2026, 3, 22, 11, 31),
                utc(2026, 3, 22, 11, 32),
            )
        )

        class TickingDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                del tz
                return next(stamps)

        monkeypatch.setattr(
            "grounded_weather_forecast.dataset.ensembles.datetime",
            TickingDateTime,
        )
        frame = ingest_ensembles(config, fetcher=lambda _url: payload()).hourly
        fetched = {
            model: group["fetched_at"][0]
            for (model,), group in frame.group_by("model", maintain_order=True)
        }
        assert fetched == {
            "gefs": utc(2026, 3, 22, 11, 31),
            "aifs": utc(2026, 3, 22, 11, 32),
        }

    def test_no_models_raises(self, tmp_path):
        config = write_config(tmp_path)
        with pytest.raises(EnsembleError, match="models"):
            ingest_ensembles(config, fetcher=lambda _url: payload())

    def test_append_is_idempotent(self, tmp_path):
        config = self.make_config(tmp_path)
        frame = ingest_ensembles(
            config, fetcher=lambda _url: payload(), now=FETCHED
        ).hourly
        store = tmp_path / "data" / "ensembles.parquet"
        first_new, first_total = append_ensembles(store, frame)
        second_new, second_total = append_ensembles(store, frame)
        assert first_new == frame.height
        assert second_new == 0
        assert first_total == second_total == frame.height

    def test_concurrent_appends_do_not_lose_models(self, tmp_path):
        store = tmp_path / "data" / "ensembles.parquet"
        models = tuple(f"model-{index}" for index in range(6))
        frames = tuple(
            parse_ensemble(payload(), model, FETCHED, VARIABLES) for model in models
        )
        barrier = Barrier(len(frames))

        def append(frame):
            barrier.wait()
            return append_ensembles(store, frame)

        with ThreadPoolExecutor(max_workers=len(frames)) as executor:
            tuple(executor.map(append, frames))

        saved = pl.read_parquet(store)
        assert set(saved["model"].unique()) == set(models)
        assert saved.height == sum(frame.height for frame in frames)

    def test_failed_atomic_append_preserves_existing_store(self, tmp_path, monkeypatch):
        store = tmp_path / "data" / "ensembles.parquet"
        first = parse_ensemble(payload(), "first", FETCHED, VARIABLES)
        append_ensembles(store, first)

        def fail_write(_frame, _path):
            raise OSError("disk full")

        monkeypatch.setattr(
            "grounded_weather_forecast.dataset.ensembles.atomic_write_parquet",
            fail_write,
        )
        second = parse_ensemble(payload(), "second", FETCHED, VARIABLES)
        with pytest.raises(OSError, match="disk full"):
            append_ensembles(store, second)

        assert pl.read_parquet(store).equals(first)


def mean_runs_payload(times=("2026-07-01T00:00", "2026-07-01T01:00"), days=(1, 2)):
    n = len(times)
    hourly = {"time": list(times)}
    for day in days:
        hourly[f"temperature_2m_previous_day{day}"] = [20.0 + day] * n
        hourly[f"temperature_2m_spread_previous_day{day}"] = [0.5 * day] * n
    return {"hourly": hourly}


class TestEnsembleMeanBackfill:
    def test_url_uses_pseudo_model_and_spread_fields(self, tmp_path):
        config = replace(
            write_config(tmp_path),
            ensembles=EnsemblesConfig(models=("ncep_gefs025",), variables=("temp_c",)),
        )
        url = build_ensemble_backfill_url(
            config, "ncep_gefs025", FETCHED.date(), FETCHED.date()
        )
        assert f"ncep_gefs025{ENSEMBLE_MEAN_SUFFIX}" in url
        # A slug already ending in _ensemble must not double the suffix.
        assert (
            ensemble_mean_model("ecmwf_aifs025_ensemble")
            == "ecmwf_aifs025_ensemble_mean"
        )
        assert "temperature_2m_previous_day1" in url
        assert "temperature_2m_spread_previous_day1" in url
        assert "previous-runs-api.open-meteo.com" in url

    def test_offsets_become_run_vintages(self):
        frame = parse_ensemble_mean_runs(
            mean_runs_payload(), "ncep_gefs025", ("temp_c",)
        )
        day2 = frame.filter(
            (pl.col("fetched_at") == utc(2026, 6, 29, 0, 0))
            & (pl.col("valid_time") == utc(2026, 7, 1, 0, 0))
        ).row(0, named=True)
        assert day2["model"] == "ncep_gefs025"
        assert day2["mean"] == pytest.approx(22.0)
        assert day2["sd"] == pytest.approx(1.0)
        assert day2["p50"] is None  # archived stats carry no percentiles
        assert day2["n_members"] is None

    def test_no_usable_offsets_raises(self):
        with pytest.raises(EnsembleError, match="no usable offsets"):
            parse_ensemble_mean_runs({"hourly": {"time": []}}, "m", ("temp_c",))

    def test_backfill_never_shadows_the_live_polled_era(self):
        live = parse_ensemble(payload(), "ncep_gefs025", FETCHED, VARIABLES)
        backfill = parse_ensemble_mean_runs(
            mean_runs_payload(
                times=("2026-03-22T12:00", "2026-07-01T00:00"), days=(1,)
            ),
            "ncep_gefs025",
            ("temp_c",),
        )
        trimmed = trim_backfill_to_live(backfill, live)
        # The vintage fetched after the model's first live poll is dropped;
        # the pre-live one survives, and unknown models pass through.
        assert trimmed["fetched_at"].to_list() == [utc(2026, 3, 21, 12, 0)]
        other = backfill.with_columns(pl.lit("other_model").alias("model"))
        assert trim_backfill_to_live(other, live).height == other.height

    def test_backfill_fetches_a_model_named_twice_once(self, tmp_path):
        config = replace(
            write_config(tmp_path),
            ensembles=EnsemblesConfig(models=("ncep_gefs025",), variables=("temp_c",)),
        )
        calls = []

        def fetch(url):
            calls.append(url)
            return mean_runs_payload()

        frame = backfill_ensembles(
            config,
            FETCHED.date(),
            FETCHED.date(),
            fetcher=fetch,
            models=("ncep_gefs025", "ncep_gefs025"),
        )

        assert len(calls) == 1
        assert frame.height == 4

    def test_backfill_appends_into_the_live_store(self, tmp_path):
        config = replace(
            write_config(tmp_path),
            ensembles=EnsemblesConfig(models=("ncep_gefs025",), variables=("temp_c",)),
        )
        frame = backfill_ensembles(
            config,
            FETCHED.date(),
            FETCHED.date(),
            fetcher=lambda _url: mean_runs_payload(),
        )
        store = tmp_path / "ensembles.parquet"
        new_rows, total = append_ensembles(store, frame)
        assert new_rows == total == frame.height == 4
        features = ensemble_features(
            pl.read_parquet(store),
            _snapshots(utc(2026, 6, 30, 0, 30)),
            max_age_hours=48.0,
        )
        assert any(
            column.startswith("ens__ncep_gefs025__temp_c__")
            for column in features.columns
        )


def _snapshots(*times):
    return pl.DataFrame(
        {"issue_time": list(times)},
        schema={"issue_time": pl.Datetime("us", "UTC")},
    )


class TestEnsembleFeatures:
    @pytest.mark.parametrize("backfill", [False, True])
    def test_rain_interval_alignment_preserves_availability_and_state_times(
        self, backfill
    ):
        data = payload()
        data["hourly"]["precipitation"] = [2.0, 3.0]
        data["hourly"]["precipitation_member01"] = [4.0, 5.0]
        if backfill:
            data["hourly"].update(
                precipitation_previous_day1=[3.0, 4.0],
                precipitation_spread_previous_day1=[1.0, 1.0],
                temperature_2m_previous_day1=[12.0, 13.0],
            )
            raw = parse_ensemble_mean_runs(
                data, "gefs", ("temp_c", "precip_mm"), previous_days=1
            )
            issue = VALID - timedelta(days=1)
        else:
            raw = parse_ensemble(data, "gefs", FETCHED, ("temp_c", "precip_mm"))
            issue = ISSUE
        before = raw.clone()
        wide = ensemble_features(raw, _snapshots(issue), 12.0)
        rain = wide.filter(pl.col("valid_time") == VALID - timedelta(hours=1)).row(
            0, named=True
        )
        state = wide.filter(pl.col("valid_time") == VALID).row(0, named=True)
        assert rain["ens__gefs__precip_mm__mean"] == 3.0
        assert rain["ens__gefs__temp_c__mean"] is None
        assert state["ens__gefs__temp_c__mean"] == 12.0
        assert raw.equals(before)
        assert ensemble_features(raw, _snapshots(issue), 12.0).equals(wide)
        assert ensemble_features(
            raw, _snapshots(raw["fetched_at"].min() - timedelta(seconds=1)), 12.0
        ).is_empty()

    def make_long(self, fetched_at=FETCHED):
        return parse_ensemble(payload(), "gefs", fetched_at, VARIABLES)

    def test_wide_columns_and_values(self):
        wide = ensemble_features(self.make_long(), _snapshots(ISSUE), 12.0)
        assert "ens__gefs__temp_c__mean" in wide.columns
        assert "ens__gefs__temp_c__sd" in wide.columns
        row = wide.filter(pl.col("valid_time") == VALID).row(0, named=True)
        assert row["issue_time"] == ISSUE
        assert row["ens__gefs__temp_c__mean"] == pytest.approx(12.0)

    def test_future_fetch_is_invisible(self):
        late = self.make_long(fetched_at=ISSUE + timedelta(minutes=5))
        wide = ensemble_features(late, _snapshots(ISSUE), 12.0)
        assert wide.is_empty()

    def test_staleness_cap_ages_runs_out(self):
        stale = self.make_long(fetched_at=ISSUE - timedelta(hours=20))
        wide = ensemble_features(stale, _snapshots(ISSUE), 12.0)
        assert wide.is_empty()

    def test_as_of_prefers_latest_visible_run(self):
        early = self.make_long(fetched_at=ISSUE - timedelta(hours=6))
        late = self.make_long(fetched_at=FETCHED).with_columns(
            (pl.col("mean") + 100.0).alias("mean")
        )
        combined = pl.concat([early, late.select(early.columns)])
        wide = ensemble_features(combined, _snapshots(ISSUE), 12.0)
        row = wide.filter(pl.col("valid_time") == VALID).row(0, named=True)
        assert row["ens__gefs__temp_c__mean"] == pytest.approx(112.0)

    def test_dataset_uses_only_currently_configured_rows(self, tmp_path):
        config = write_config(tmp_path)
        store = tmp_path / "data" / "ensembles.parquet"
        active = parse_ensemble(payload(), "gefs", FETCHED, VARIABLES)
        stale = parse_ensemble(payload(), "retired", FETCHED, VARIABLES)
        append_ensembles(store, pl.concat([active, stale]))

        assert active_ensembles(config) is None

        configured = replace(
            config,
            ensembles=EnsemblesConfig(models=("gefs",), variables=("temp_c",)),
        )
        selected = active_ensembles(configured)
        assert selected is not None
        assert set(selected["model"]) == {"gefs"}
        assert set(selected["variable"]) == {"temp_c"}


class TestMatrixIntegration:
    def build(self, tmp_path):
        make_forecast_db(
            tmp_path / "fx.sqlite",
            [
                {
                    "completed_at": "2026-03-22T12:00:30+00:00",
                    "results": [
                        {
                            "provider": "nws",
                            "fetched_at": "2026-03-22T11:30:00+00:00",
                            "hourly": [
                                (VALID, {"temperature": 10.0, "wind_speed": 3.0})
                            ],
                        }
                    ],
                }
            ],
        )
        return write_config(tmp_path, min_hour_coverage=0.1)

    def test_matrix_carries_leakage_safe_ens_features(self, tmp_path):
        config = self.build(tmp_path)
        ts = minute_series(VALID - timedelta(minutes=5), 11)
        minute = canonical_minute_frame(ts, temp_c=[9.0] * 11)
        hourly_truth = truth_hourly(minute, config)
        matrix = build_hourly_matrix(
            read_hourly_long(config.forecasts),
            _snapshots(ISSUE),
            hourly_truth,
            minute,
            config,
            ensembles=parse_ensemble(payload(), "gefs", FETCHED, VARIABLES),
        )
        assert "ens__gefs__temp_c__mean" in matrix.columns
        slice_ = to_supervised_slice(matrix, hourly_variable("temp_c"))
        assert "ens__gefs__temp_c__mean" in slice_.x.features.columns

    def test_rain_feature_alignment_agrees_in_training_and_serving(self, tmp_path):
        config = replace(
            self.build(tmp_path),
            ensembles=EnsemblesConfig(
                models=("gefs",), variables=("temp_c", "precip_mm")
            ),
        )
        data = payload()
        data["hourly"].update(
            precipitation=[2.0, 3.0], precipitation_member01=[4.0, 5.0]
        )
        raw = parse_ensemble(data, "gefs", FETCHED, config.ensembles.variables)
        store = config.dataset.dir / "ensembles.parquet"
        append_ensembles(store, raw)
        stored_bytes = store.read_bytes()
        times = minute_series(VALID - timedelta(minutes=5), 11)
        make_station_db(
            tmp_path / "station.db",
            [
                (time.strftime("%Y-%m-%d %H:%M:%S"), {"outTemp": 50.0 + index / 10.0})
                for index, time in enumerate(times)
            ],
        )
        minute = canonical_minute_frame(times, temp_c=[9.0] * 11)
        training = build_hourly_matrix(
            read_hourly_long(config.forecasts),
            _snapshots(ISSUE),
            truth_hourly(minute, config),
            minute,
            config,
            ensembles=raw,
        )
        serving = build_snapshot(config, ISSUE).hourly
        columns = [
            "valid_time",
            *(name for name in training.columns if name.startswith("ens__")),
        ]
        assert training.select(columns).equals(serving.select(columns))
        assert serving["ens__gefs__precip_mm__mean"].to_list() == [4.0]
        assert serving["ens__gefs__temp_c__mean"].to_list() == [12.0]
        assert store.read_bytes() == stored_bytes


class TestTrainServeSymmetry:
    """Serving must resolve the same ensemble rows the dataset build does.

    EMOS resolves its spread predictor by scanning `ens__*__sd` columns at
    call time, so if training filters retired models and serving does not,
    the coefficient is fitted against one predictor and applied to another.
    """

    def test_build_snapshot_uses_the_configured_rows(self, tmp_path, monkeypatch):
        import grounded_weather_forecast.serve.predict as predict

        config = replace(
            write_config(tmp_path),
            ensembles=EnsemblesConfig(models=("gefs",), variables=("temp_c",)),
        )
        store = tmp_path / "data" / "ensembles.parquet"
        append_ensembles(
            store,
            pl.concat(
                [
                    parse_ensemble(payload(), "gefs", FETCHED, VARIABLES),
                    parse_ensemble(payload(), "retired", FETCHED, VARIABLES),
                ]
            ),
        )

        class Reached(Exception):
            """Short-circuit once the argument under test has been captured."""

        seen: list[pl.DataFrame | None] = []
        empty = pl.DataFrame()

        # Stub only what build_snapshot needs to reach the ensembles seam.
        monkeypatch.setattr(predict, "read_observations", lambda _station: empty)
        monkeypatch.setattr(
            predict, "build_truth", lambda _config, **_kwargs: (empty, empty, empty)
        )
        monkeypatch.setattr(
            predict, "build_observation_features", lambda _config, **_kwargs: empty
        )
        monkeypatch.setattr(
            predict,
            "read_forecast_archive",
            lambda _forecasts: SimpleNamespace(
                hourly=empty, daily=empty, minutely=empty, completions=empty
            ),
        )

        def spy(*_args, ensembles=None, **_kwargs):
            seen.append(ensembles)
            raise Reached

        monkeypatch.setattr(predict, "build_hourly_matrix", spy)
        with pytest.raises(Reached):
            predict.build_snapshot(config, issue_time=ISSUE)

        assert seen, "build_hourly_matrix was never reached"
        used = seen[0]
        assert used is not None
        assert set(used["model"].unique()) == {"gefs"}, (
            "serving must apply the same [ensembles].models filter as the "
            "dataset build, or EMOS is fitted and served on different spreads"
        )
