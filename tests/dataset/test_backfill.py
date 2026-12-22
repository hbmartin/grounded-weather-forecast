import sqlite3
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from conftest import make_station_db, minute_series, utc, write_config

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    SourceKind,
    hourly_variable,
)
from grounded_weather_forecast.dataset.backfill import (
    BACKFILL_VARIABLES,
    MAX_PREVIOUS_DAYS,
    BackfillError,
    backfill_long,
    build_url,
    parse_previous_runs,
)
from grounded_weather_forecast.dataset import matrix as matrix_module
from grounded_weather_forecast.dataset.matrix import (
    assert_single_kind,
    matrix_path,
    to_supervised_slice,
    write_synthetic_matrix,
)

START = utc(2026, 3, 1)
HOURS = 96


def fake_payload(hours=HOURS, previous_days=MAX_PREVIOUS_DAYS):
    """Previous Runs-shaped payload: each day offset shifts the value slightly."""
    times = [(START + timedelta(hours=h)).replace(tzinfo=None) for h in range(hours)]
    hourly: dict[str, object] = {"time": [t.isoformat() for t in times]}
    for variable in BACKFILL_VARIABLES:
        for day in range(1, previous_days + 1):
            # older runs are progressively more wrong: value + day
            hourly[f"{variable}_previous_day{day}"] = [
                float(h % 24) + float(day) for h in range(hours)
            ]
    return {"latitude": 34.28, "longitude": -117.17, "hourly": hourly}


def fetcher_for(payload):
    calls: list[str] = []

    def fetch(url: str):
        calls.append(url)
        return payload

    return fetch, calls


class TestBuildUrl:
    def test_requests_only_previous_day_offsets(self, tmp_path):
        config = write_config(tmp_path)
        url = build_url(config, "gfs_seamless", date(2026, 1, 1), date(2026, 1, 31))
        assert "previous-runs-api.open-meteo.com" in url
        assert "temperature_2m_previous_day1" in url
        assert "temperature_2m_previous_day7" in url
        # the unsuffixed field is an analysis, not a forecast: never requested
        assert "hourly=temperature_2m%2C" not in url
        assert "temperature_2m%2Ctemperature_2m_previous" not in url
        assert "models=gfs_seamless" in url
        assert "wind_speed_unit=ms" in url
        assert "start_date=2026-01-01" in url


class TestParsePreviousRuns:
    def test_leads_are_exact_day_multiples(self):
        frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        leads = sorted(frame["lead_hours"].unique().to_list())
        assert leads == [24.0 * d for d in range(1, MAX_PREVIOUS_DAYS + 1)]
        assert frame["source"].unique().to_list() == ["open_meteo_gfs_seamless"]
        assert frame["source_kind"].unique().to_list() == [SourceKind.SYNTHETIC.value]

    def test_issue_time_is_valid_minus_offset(self):
        frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        row = frame.filter(
            (pl.col("valid_time") == START) & (pl.col("lead_hours") == 48.0)
        ).row(0, named=True)
        assert row["fetched_at"] == START - timedelta(days=2)
        assert row["temp_c"] == 2.0  # value + day offset from the fixture

    def test_canonical_columns_present(self):
        frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        for canonical in ("temp_c", "wind_speed_ms", "precip_mm", "pop"):
            assert canonical in frame.columns
        # Previous Runs has no probability field: pop is present but all-null
        assert frame["pop"].null_count() == frame.height

    def test_missing_hourly_block_raises(self):
        with pytest.raises(BackfillError, match=r"no hourly\.time"):
            parse_previous_runs({}, "gfs_seamless")

    def test_no_offsets_raises(self):
        payload = {"hourly": {"time": ["2026-03-01T00:00"]}}
        with pytest.raises(BackfillError, match="no usable day offsets"):
            parse_previous_runs(payload, "gfs_seamless")


class TestBackfillLong:
    def test_fetches_each_model_and_chunk(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml=(
                "\n[backfill.open_meteo]\n"
                'models = ["gfs_seamless", "ecmwf_ifs025"]\n'
                "start_date = 2026-01-01\n"
            ),
        )
        fetch, calls = fetcher_for(fake_payload())
        frame = backfill_long(config, date(2026, 3, 1), fetcher=fetch, chunk_days=30)
        assert len(calls) == 2 * 2  # 2 models x 2 chunks over 60 days
        assert set(frame["source"].unique()) == {
            "open_meteo_gfs_seamless",
            "open_meteo_ecmwf_ifs025",
        }
        assert assert_single_kind(frame) == SourceKind.SYNTHETIC.value

    def test_requires_start_date(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml='\n[backfill.open_meteo]\nmodels = ["gfs_seamless"]\n',
        )
        fetch, _ = fetcher_for(fake_payload())
        with pytest.raises(BackfillError, match="start_date"):
            backfill_long(config, date(2026, 3, 1), fetcher=fetch)

    def test_explicit_start_overrides_config(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml=(
                "\n[backfill.open_meteo]\n"
                'models = ["gfs_seamless"]\n'
                "start_date = 2026-01-01\n"
            ),
        )
        fetch, calls = fetcher_for(fake_payload())

        backfill_long(
            config,
            date(2026, 3, 1),
            fetcher=fetch,
            start=date(2026, 2, 1),
        )

        assert len(calls) == 1
        assert "start_date=2026-02-01" in calls[0]

    def test_requires_models(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml="\n[backfill.open_meteo]\nmodels = []\nstart_date = 2026-01-01\n",
        )
        fetch, _ = fetcher_for(fake_payload())
        with pytest.raises(BackfillError, match="models"):
            backfill_long(config, date(2026, 3, 1), fetcher=fetch)

    def test_rejects_nonpositive_chunk_size(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml=(
                "\n[backfill.open_meteo]\n"
                'models = ["gfs_seamless"]\n'
                "start_date = 2026-01-01\n"
            ),
        )
        fetch, _ = fetcher_for(fake_payload())
        with pytest.raises(BackfillError, match="positive integer"):
            backfill_long(config, date(2026, 3, 1), fetcher=fetch, chunk_days=0)


class TestSyntheticMatrix:
    def test_matrix_is_tagged_and_scored(self, tmp_path):
        config = write_config(tmp_path, min_hour_coverage=0.05)
        # station truth covering the fixture's valid hours
        rows = [
            (ts.strftime("%Y-%m-%d %H:%M:%S"), {"outTemp": 50.0 + (ts.hour % 24)})
            for ts in minute_series(START - timedelta(minutes=5), HOURS * 12, 300)
        ]
        make_station_db(tmp_path / "station.db", rows)

        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        path, count = write_synthetic_matrix(config, long_frame)
        assert path == matrix_path(config.dataset.dir, "hourly", "synthetic")
        assert path.exists()
        assert count > 0
        assert matrix_path(config.dataset.dir, "daily", "synthetic").exists()
        from grounded_weather_forecast.dataset.evaluation_snapshot import (
            evaluation_snapshot,
        )

        assert (config.dataset.dir / "manifest_synthetic.json").exists()
        assert (
            evaluation_snapshot(config.dataset.dir, "hourly", "synthetic") is not None
        )
        assert evaluation_snapshot(config.dataset.dir, "daily", "synthetic") is not None

        matrix = pl.read_parquet(path)
        assert matrix["source_kind"].unique().to_list() == ["synthetic"]
        # Interval-start rain leads are one hour below the native day offsets.
        buckets = set(matrix["lead_bucket"].unique().to_list())
        assert buckets <= {"12-24h", "24-48h", "48-96h", "96-168h", "168-240h"}
        assert "0-1h" not in buckets

        issue = START - timedelta(days=1)
        rain = matrix.filter(
            (pl.col("issue_time") == issue)
            & (pl.col("valid_time") == START - timedelta(hours=1))
        ).row(0, named=True)
        state = matrix.filter(
            (pl.col("issue_time") == issue) & (pl.col("valid_time") == START)
        ).row(0, named=True)
        assert rain["lead_hours"] == 23.0
        assert rain["fx__open_meteo_gfs_seamless__precip_mm"] == 1.0
        assert rain["fx__open_meteo_gfs_seamless__temp_c"] is None
        assert state["lead_hours"] == 24.0
        assert state["fx__open_meteo_gfs_seamless__temp_c"] == 1.0
        # Existing stores retain native timestamps. Rebuilding from the old
        # store alone must normalize once and produce identical artifacts.
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        assert pl.read_parquet(archive).equals(long_frame)
        archive_bytes, matrix_bytes = archive.read_bytes(), path.read_bytes()
        write_synthetic_matrix(config, long_frame.head(0))
        assert archive.read_bytes() == archive_bytes
        assert path.read_bytes() == matrix_bytes

        scored = to_supervised_slice(matrix, hourly_variable("temp_c"))
        assert scored.source_kind is SourceKind.SYNTHETIC
        assert scored.x.n_rows > 0

    def test_never_pools_with_live(self, tmp_path):
        config = write_config(tmp_path, min_hour_coverage=0.05)
        make_station_db(
            tmp_path / "station.db",
            [(START.strftime("%Y-%m-%d %H:%M:%S"), {"outTemp": 50.0})],
        )
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        path, _ = write_synthetic_matrix(config, long_frame)
        synthetic = pl.read_parquet(path)
        live = synthetic.with_columns(pl.lit("live").alias("source_kind"))
        with pytest.raises(MixedProvenanceError):
            assert_single_kind(pl.concat([synthetic, live]))


def write_station_truth(tmp_path, offset_f=0.0):
    """Station temperatures covering the fixture's valid hours, replaced whole."""
    path = tmp_path / "station.db"
    path.unlink(missing_ok=True)
    rows = [
        (ts.strftime("%Y-%m-%d %H:%M:%S"), {"outTemp": 50.0 + offset_f + ts.hour})
        for ts in minute_series(START - timedelta(minutes=5), HOURS * 12, 300)
    ]
    make_station_db(path, rows)


class TestBuildDatasetRefreshesSynthetic:
    """build-dataset rebuilds stored synthetic matrices against current truth."""

    @pytest.fixture
    def config(self, tmp_path, monkeypatch):
        manifest = SimpleNamespace(fingerprint="f", sources=(), snapshots=0, files={})
        monkeypatch.setattr(matrix_module, "write_dataset", lambda _config: manifest)
        write_station_truth(tmp_path)
        return write_config(tmp_path, min_hour_coverage=0.05)

    @staticmethod
    def build(tmp_path):
        return main(["--config", str(tmp_path / "config.toml"), "build-dataset"])

    @staticmethod
    def backfill(config):
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        path, _ = write_synthetic_matrix(config, long_frame)
        return path

    def test_truth_change_reaches_the_synthetic_matrices(
        self, tmp_path, config, capsys
    ):
        path = self.backfill(config)
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        archive_bytes = archive.read_bytes()
        before = pl.read_parquet(path)
        write_station_truth(tmp_path, offset_f=9.0)

        assert self.build(tmp_path) == 0

        assert "synthetic matrix:" in capsys.readouterr().out
        assert archive.read_bytes() == archive_bytes
        truth = "t__temp_c__inst"
        shifts = (
            before.select("issue_time", "valid_time", truth)
            .join(
                pl.read_parquet(path).select("issue_time", "valid_time", truth),
                on=["issue_time", "valid_time"],
                suffix="_after",
            )
            .drop_nulls()
            .select((pl.col(f"{truth}_after") - pl.col(truth)).alias("shift"))
        )
        assert shifts.height > 0
        assert shifts["shift"].to_list() == pytest.approx([5.0] * shifts.height)

    def test_without_an_archive_writes_no_synthetic_matrix(
        self, tmp_path, config, capsys
    ):
        assert self.build(tmp_path) == 0

        assert "synthetic matrix" not in capsys.readouterr().out
        assert not matrix_path(config.dataset.dir, "hourly", "synthetic").exists()
        assert not matrix_path(config.dataset.dir, "daily", "synthetic").exists()

    def test_failed_refresh_keeps_previous_matrices(
        self, tmp_path, config, capsys, monkeypatch
    ):
        path = self.backfill(config)
        matrix_bytes = path.read_bytes()

        def refuse(_config, _long):
            raise OSError("no space left on device")

        monkeypatch.setattr(matrix_module, "write_synthetic_matrix", refuse)

        assert self.build(tmp_path) == 0

        captured = capsys.readouterr()
        assert "synthetic matrices not refreshed: no space left" in captured.err
        assert "synthetic matrix:" not in captured.out
        assert path.read_bytes() == matrix_bytes
        assert not list(config.dataset.dir.glob(".*.keep"))

    def test_publication_failing_partway_restores_the_whole_generation(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        generation = sorted(
            [
                *config.dataset.dir.glob("*_synthetic.parquet"),
                config.dataset.dir / "manifest_synthetic.json",
            ]
        )
        before = {path: path.read_bytes() for path in generation}
        write_station_truth(tmp_path, offset_f=9.0)
        daily = matrix_path(config.dataset.dir, "daily", "synthetic")
        replace = Path.replace

        def fail_daily_publication(source, target):
            # The hourly matrix is already in place when the daily one fails.
            if Path(target) == daily and source.name.endswith(".tmp"):
                raise OSError("simulated rename failure")
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", fail_daily_publication)

        assert self.build(tmp_path) == 0

        assert "simulated rename failure" in capsys.readouterr().err
        assert {path: path.read_bytes() for path in generation} == before
        assert not list(config.dataset.dir.glob(".*.keep"))

    def test_locked_station_database_only_warns(
        self, tmp_path, config, capsys, monkeypatch
    ):
        path = self.backfill(config)
        matrix_bytes = path.read_bytes()

        def locked(_station):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(matrix_module, "read_observations", locked)

        assert self.build(tmp_path) == 0

        assert "not refreshed: database is locked" in capsys.readouterr().err
        assert path.read_bytes() == matrix_bytes

    def test_failed_restore_says_synthetic_evaluation_refuses_them(
        self, tmp_path, config, capsys, monkeypatch
    ):
        from grounded_weather_forecast import storage

        self.backfill(config)

        def refuse(_config, _long):
            raise OSError("no space left on device")

        def unavailable(_directory, timeout=None):
            raise OSError("lock unavailable")

        monkeypatch.setattr(matrix_module, "write_synthetic_matrix", refuse)
        monkeypatch.setattr(storage, "dataset_lock", unavailable)

        assert self.build(tmp_path) == 0

        err = capsys.readouterr().err
        assert "restoring the previous ones also failed (lock unavailable)" in err
        assert "synthetic evaluation refuses them" in err
        assert not list(config.dataset.dir.glob(".*.keep"))
