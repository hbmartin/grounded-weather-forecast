import errno
import hashlib
import json
import os
import stat
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import (
    make_forecast_db,
    make_station_db,
    minute_series,
    unblocked_pipe,
    utc,
    write_config,
)

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    SourceKind,
    hourly_variable,
)
from grounded_weather_forecast.dataset import backfill as backfill_module
from grounded_weather_forecast.dataset import file_swap as file_swap_module
from grounded_weather_forecast.dataset import matrix as matrix_module
from grounded_weather_forecast.dataset.backfill import (
    BACKFILL_VARIABLES,
    MAX_PREVIOUS_DAYS,
    BackfillError,
    backfill_long,
    build_url,
    parse_previous_runs,
)
from grounded_weather_forecast.dataset.evaluation_snapshot import evaluation_snapshot
from grounded_weather_forecast.dataset.matrix import (
    INCOMPLETE_PUBLICATION,
    assert_single_kind,
    matrix_path,
    to_supervised_slice,
    write_synthetic_matrix,
)
from grounded_weather_forecast.storage import dataset_lock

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

    @pytest.mark.parametrize("where", ["flag", "config"])
    def test_a_model_named_twice_is_fetched_once(self, tmp_path, where):
        models = (
            '["gfs_seamless", "gfs_seamless"]'
            if where == "config"
            else '["gfs_seamless"]'
        )
        config = write_config(
            tmp_path,
            extra_toml=(
                f"\n[backfill.open_meteo]\nmodels = {models}\nstart_date = 2026-02-01\n"
            ),
        )
        fetch, calls = fetcher_for(fake_payload())
        repeated = ("gfs_seamless", "gfs_seamless") if where == "flag" else None

        frame = backfill_long(config, date(2026, 3, 1), fetcher=fetch, models=repeated)

        assert len(calls) == 1
        assert (
            frame.height == parse_previous_runs(fake_payload(), "gfs_seamless").height
        )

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
        written = write_synthetic_matrix(config, long_frame)
        path, count = written.path, written.rows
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
        path = write_synthetic_matrix(config, long_frame).path
        synthetic = pl.read_parquet(path)
        live = synthetic.with_columns(pl.lit("live").alias("source_kind"))
        with pytest.raises(MixedProvenanceError):
            assert_single_kind(pl.concat([synthetic, live]))

    def test_live_rows_are_refused_before_deduplication(self, tmp_path):
        config = write_config(tmp_path, min_hour_coverage=0.05)
        write_station_truth(tmp_path)
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        live = long_frame.with_columns(pl.lit("live").alias("source_kind"))

        with pytest.raises(MixedProvenanceError, match="include live rows"):
            write_synthetic_matrix(config, live)
        assert not config.dataset.dir.exists() or not list(config.dataset.dir.iterdir())

    def test_a_merge_refuses_an_archive_holding_live_rows(self, tmp_path):
        """The new rows win every key, which would hide the archive's live rows."""
        config = write_config(tmp_path, min_hour_coverage=0.05)
        write_station_truth(tmp_path)
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        write_synthetic_matrix(config, long_frame)
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        long_frame.with_columns(pl.lit("live").alias("source_kind")).write_parquet(
            archive
        )

        with pytest.raises(MixedProvenanceError, match="mixes source kinds"):
            write_synthetic_matrix(config, long_frame)

    def test_a_first_archive_keeps_one_row_per_forecast(self, tmp_path):
        config = write_config(tmp_path, min_hour_coverage=0.05)
        write_station_truth(tmp_path)
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")

        write_synthetic_matrix(config, pl.concat([long_frame, long_frame]))

        directory = config.dataset.dir
        archive = pl.read_parquet(directory / "forecasts_long_synthetic.parquet")
        assert archive.height == long_frame.height
        manifest = json.loads((directory / "manifest_synthetic.json").read_text())
        assert manifest["files"]["forecasts_long"]["rows"] == long_frame.height


def write_station_truth(tmp_path, offset_f=0.0):
    """Station temperatures covering the fixture's valid hours, replaced whole."""
    path = tmp_path / "station.db"
    path.unlink(missing_ok=True)
    rows = [
        (ts.strftime("%Y-%m-%d %H:%M:%S"), {"outTemp": 50.0 + offset_f + ts.hour})
        for ts in minute_series(START - timedelta(minutes=5), HOURS * 12, 300)
    ]
    make_station_db(path, rows)


QUARANTINED = date(2026, 3, 2)


@contextmanager
def failing_release(_directory, timeout=None):
    """A dataset lock whose release always fails."""
    try:
        yield
    finally:
        raise OSError("lock release failed")


def latch_station_drift(config):
    """A latched station-drift verdict that quarantines one local day."""
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    verdict = {
        "latched": True,
        "attribution": "station_drift",
        "break_date": QUARANTINED.isoformat(),
        "as_of_date": QUARANTINED.isoformat(),
    }
    (config.artifacts_dir / "truth_qc.json").write_text(
        json.dumps({"drift_verdict": verdict})
    )


def local_date(column):
    return pl.col(column).dt.convert_time_zone("America/Los_Angeles").dt.date()


class TestBuildDatasetRefreshesSynthetic:
    """build-dataset rebuilds stored synthetic matrices on the live build's truth."""

    @pytest.fixture
    def config(self, tmp_path):
        # An empty forecast store: the real live writer runs, without forecasts.
        make_forecast_db(tmp_path / "fx.sqlite", [])
        write_station_truth(tmp_path)
        return write_config(tmp_path, min_hour_coverage=0.05)

    @staticmethod
    def build(tmp_path):
        return main(["--config", str(tmp_path / "config.toml"), "build-dataset"])

    @staticmethod
    def backfill(config):
        long_frame = parse_previous_runs(fake_payload(), "gfs_seamless")
        return write_synthetic_matrix(config, long_frame).path

    @staticmethod
    def generation(config):
        directory = config.dataset.dir
        paths = [
            *directory.glob("*_synthetic.parquet"),
            directory / "manifest_synthetic.json",
        ]
        return {path: path.read_bytes() for path in sorted(paths)}

    @staticmethod
    def copies(config):
        return sorted(config.dataset.dir.glob(".*.keep"))

    @pytest.mark.parametrize("order", ["live last", "live first", "live only"])
    def test_an_archive_holding_live_rows_is_never_refreshed(
        self, tmp_path, config, capsys, order
    ):
        """Deduplication must not hide live rows behind synthetic ones, or the reverse."""
        self.backfill(config)
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        synthetic = pl.read_parquet(archive)
        live = synthetic.with_columns(pl.lit("live").alias("source_kind"))
        frames = {
            "live last": [synthetic, live],
            "live first": [live, synthetic],
            "live only": [live],
        }[order]
        pl.concat(frames).write_parquet(archive)
        before = self.generation(config)
        capsys.readouterr()

        assert self.build(tmp_path) == 0

        err = capsys.readouterr().err
        assert err.startswith("synthetic matrices not refreshed: ")
        assert "the previous synthetic files are unchanged" in err
        assert self.generation(config) == before

    def test_an_unverifiable_rollback_says_the_outcome_is_unknown(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        write_station_truth(tmp_path, offset_f=9.0)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        replace = Path.replace
        onto_manifest = []

        def failing(source, target):
            if Path(target).name == "daily_matrix_synthetic.parquet" and (
                source.name.endswith(".tmp")
            ):
                raise OSError("simulated rename failure")
            if Path(target) == manifest:
                onto_manifest.append(source)
                if len(onto_manifest) == 2:  # the spare placeholder
                    raise OSError("read-only")
            return replace(source, target)

        identify = file_swap_module._file_id

        def unreadable(path):
            if path == manifest:
                raise PermissionError("Operation not permitted")
            return identify(path)

        monkeypatch.setattr(Path, "replace", failing)
        monkeypatch.setattr(file_swap_module, "_file_id", unreadable)
        capsys.readouterr()

        assert self.build(tmp_path) == 0

        err = capsys.readouterr().err
        assert err.startswith(
            "synthetic publication outcome unknown: simulated rename failure; "
        )
        assert "is unknown; their previous copies are kept: " in err

    def test_a_manifest_that_is_not_a_regular_file_never_holds_the_lock(
        self, tmp_path, config, capsys
    ):
        """A named pipe is refused, never opened, so live serving never waits on it."""
        if not hasattr(os, "mkfifo"):
            pytest.skip("no named pipes on this platform")
        self.backfill(config)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        manifest.unlink()
        os.mkfifo(manifest)
        capsys.readouterr()

        with unblocked_pipe(manifest) as opened:
            assert self.build(tmp_path) == 0

        assert not opened.is_set()
        assert (
            f"synthetic matrices not refreshed: expected a regular file at {manifest}; "
            "the previous synthetic files are unchanged"
        ) in capsys.readouterr().err
        assert stat.S_ISFIFO(manifest.lstat().st_mode)
        assert not self.copies(config)
        with dataset_lock(directory, timeout=0):
            pass

    @pytest.mark.parametrize(
        "later_failure", [False, True], ids=["alone", "with a later failure"]
    )
    def test_a_dangling_manifest_link_stops_the_refresh_unchanged(
        self, tmp_path, config, capsys, monkeypatch, later_failure
    ):
        """It is never taken for a missing manifest, so no rollback removes it."""
        self.backfill(config)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        manifest.unlink()
        manifest.symlink_to(directory / "missing.json")
        matrices = {
            path: path.read_bytes() for path in directory.glob("*_synthetic.parquet")
        }
        if later_failure:
            replace = Path.replace

            def failing(source, target):
                if Path(target).name == "daily_matrix_synthetic.parquet":
                    raise OSError("simulated rename failure")
                return replace(source, target)

            monkeypatch.setattr(Path, "replace", failing)
        capsys.readouterr()

        assert self.build(tmp_path) == 0

        assert (
            f"synthetic matrices not refreshed: expected a regular file at {manifest}; "
            "the previous synthetic files are unchanged"
        ) in capsys.readouterr().err
        monkeypatch.undo()
        assert manifest.is_symlink()
        assert not manifest.exists()
        assert {
            path: path.read_bytes() for path in directory.glob("*_synthetic.parquet")
        } == matrices
        assert not self.copies(config)
        for product in ("hourly", "daily"):
            with pytest.raises(ValueError, match="dangling link"):
                evaluation_snapshot(directory, product, "synthetic")

    def test_a_manifest_too_deeply_nested_to_decode_is_replaced(
        self, tmp_path, config, capsys
    ):
        self.backfill(config)
        directory = config.dataset.dir
        nested = b"[" * 100_000 + b"]" * 100_000
        (directory / "manifest_synthetic.json").write_bytes(nested)
        capsys.readouterr()

        assert self.build(tmp_path) == 0

        captured = capsys.readouterr()
        assert "synthetic matrix:" in captured.out
        assert "synthetic" not in captured.err
        for product in ("hourly", "daily"):
            assert evaluation_snapshot(directory, product, "synthetic") is not None
        assert not self.copies(config)

    def test_truth_change_reaches_the_synthetic_matrices(
        self, tmp_path, config, capsys
    ):
        path = self.backfill(config)
        before = pl.read_parquet(path)
        write_station_truth(tmp_path, offset_f=9.0)

        assert self.build(tmp_path) == 0

        assert "synthetic matrix:" in capsys.readouterr().out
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
        assert not self.copies(config)

    def test_the_archive_is_only_read(self, tmp_path, config):
        self.backfill(config)
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        stored = pl.read_parquet(archive)
        # Bytes the current writer would not produce, holding each row twice,
        # as a repeated --models value used to store them.
        pl.concat([stored, stored]).write_parquet(archive, compression="uncompressed")
        data, inode = archive.read_bytes(), archive.stat().st_ino

        assert self.build(tmp_path) == 0

        assert (archive.read_bytes(), archive.stat().st_ino) == (data, inode)
        manifest = json.loads(
            (config.dataset.dir / "manifest_synthetic.json").read_text()
        )
        assert manifest["files"]["forecasts_long"] == {
            "rows": 2 * stored.height,
            "sha256_16": hashlib.sha256(data).hexdigest()[:16],
        }

    def test_quarantined_labels_reach_the_synthetic_matrices(self, tmp_path, capsys):
        make_forecast_db(tmp_path / "fx.sqlite", [])
        write_station_truth(tmp_path)
        # Five-minute readings cover a fifth of each day: enough for daily truth.
        config = write_config(
            tmp_path,
            min_hour_coverage=0.05,
            min_day_coverage=0.1,
            extra_toml="\n[truth_qc]\ngate_fitting = true\n",
        )
        latch_station_drift(config)
        self.backfill(config)
        capsys.readouterr()

        assert self.build(tmp_path) == 0

        # One station read labels both provenances.
        assert capsys.readouterr().out.count("truth quarantine:") == 1
        directory = config.dataset.dir
        truth = "t__temp_c__inst"
        live = pl.read_parquet(directory / "truth_hourly.parquet")
        hourly = pl.read_parquet(matrix_path(directory, "hourly", "synthetic"))
        labels = hourly.select("valid_time", truth).join(
            live.select(pl.col("valid_hour").alias("valid_time"), truth),
            on="valid_time",
            suffix="_live",
            nulls_equal=True,
        )
        assert labels.height == hourly.height
        assert labels.filter(
            pl.col(truth).ne_missing(pl.col(f"{truth}_live"))
        ).is_empty()
        on_quarantined = local_date("valid_time") == QUARANTINED
        assert hourly.filter(on_quarantined)[truth].null_count() > 0
        assert hourly.filter(on_quarantined)[truth].drop_nulls().is_empty()
        assert hourly.filter(~on_quarantined)[truth].drop_nulls().len() > 0
        daily = pl.read_parquet(matrix_path(directory, "daily", "synthetic"))
        day = pl.col("forecast_date") == QUARANTINED
        assert daily.filter(day).height > 0
        assert daily.filter(day)["t__temp_max_c"].drop_nulls().is_empty()
        assert daily.filter(~day)["t__temp_max_c"].drop_nulls().len() > 0

    def test_backfill_labels_carry_the_quarantine(self, tmp_path):
        write_station_truth(tmp_path)
        config = write_config(
            tmp_path,
            min_hour_coverage=0.05,
            extra_toml="\n[truth_qc]\ngate_fitting = true\n",
        )
        latch_station_drift(config)

        hourly = pl.read_parquet(self.backfill(config))

        quarantined = hourly.filter(local_date("valid_time") == QUARANTINED)
        assert quarantined.height > 0
        assert quarantined["t__temp_c__inst"].drop_nulls().is_empty()

    def test_without_an_archive_writes_no_synthetic_matrix(
        self, tmp_path, config, capsys
    ):
        assert self.build(tmp_path) == 0

        assert "synthetic matrix" not in capsys.readouterr().out
        assert not matrix_path(config.dataset.dir, "hourly", "synthetic").exists()
        assert not matrix_path(config.dataset.dir, "daily", "synthetic").exists()

    def test_failure_before_publication_changes_nothing(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        before = self.generation(config)

        def refuse(*_args):
            raise OSError("no space left on device")

        monkeypatch.setattr(matrix_module, "_synthetic_daily_matrix", refuse)

        assert self.build(tmp_path) == 0

        captured = capsys.readouterr()
        assert (
            "synthetic matrices not refreshed: no space left on device; "
            "the previous synthetic files are unchanged"
        ) in captured.err
        assert "synthetic matrix:" not in captured.out
        assert self.generation(config) == before
        assert not self.copies(config)

    @pytest.mark.parametrize(
        "error",
        [
            OSError(errno.EIO, "Input/output error"),
            PermissionError(errno.EPERM, "Operation not permitted"),
        ],
    )
    def test_an_unreadable_archive_only_warns(
        self, tmp_path, config, capsys, monkeypatch, error
    ):
        self.backfill(config)
        before = self.generation(config)
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        read_bytes = Path.read_bytes

        def unreadable(path):
            if path == archive:
                raise error
            return read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable)

        assert self.build(tmp_path) == 0

        assert error.strerror in capsys.readouterr().err
        monkeypatch.undo()
        assert self.generation(config) == before

    def test_publication_failing_partway_restores_the_whole_generation(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        before = self.generation(config)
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

        assert (
            "simulated rename failure; the previous files are back in place"
            in capsys.readouterr().err
        )
        assert self.generation(config) == before
        assert not self.copies(config)

    def test_cancellation_puts_the_generation_back_first(
        self, tmp_path, config, monkeypatch
    ):
        self.backfill(config)
        before = self.generation(config)
        write_station_truth(tmp_path, offset_f=9.0)
        daily = matrix_path(config.dataset.dir, "daily", "synthetic")
        replace = Path.replace

        def interrupt(source, target):
            if Path(target) == daily and source.name.endswith(".tmp"):
                raise KeyboardInterrupt
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", interrupt)

        with pytest.raises(KeyboardInterrupt):
            self.build(tmp_path)

        assert self.generation(config) == before
        assert not self.copies(config)

    def test_a_file_that_cannot_be_put_back_keeps_its_copy(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        before = self.generation(config)
        write_station_truth(tmp_path, offset_f=9.0)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        hourly = matrix_path(directory, "hourly", "synthetic")
        replace = Path.replace
        manifest_replacements = []

        def fail(source, target):
            if Path(target) == manifest:
                manifest_replacements.append(source)
                if len(manifest_replacements) == 2:  # the placeholder went in
                    raise OSError("simulated commit failure")
            if Path(target) == hourly and source.name.endswith(".keep"):
                raise OSError("simulated restore failure")
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", fail)

        assert self.build(tmp_path) == 0

        err = capsys.readouterr().err
        assert "simulated commit failure" in err
        assert (
            f"{hourly.name}, {manifest.name} could not be put back, "
            "so readers refuse these files"
        ) in err
        copies = {path.name.split(".")[1]: path for path in self.copies(config)}
        assert set(copies) == {"hourly_matrix_synthetic", "manifest_synthetic"}
        assert all(str(path) in err for path in copies.values())
        assert copies["hourly_matrix_synthetic"].read_bytes() == before[hourly]
        assert copies["manifest_synthetic"].read_bytes() == before[manifest]
        daily = matrix_path(directory, "daily", "synthetic")
        assert daily.read_bytes() == before[daily]
        assert INCOMPLETE_PUBLICATION in json.loads(manifest.read_text())
        with pytest.raises(ValueError, match="has not committed"):
            evaluation_snapshot(directory, "daily", "synthetic")

    def test_a_publication_that_cannot_be_undone_is_refused(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        hourly = matrix_path(directory, "hourly", "synthetic")
        daily = matrix_path(directory, "daily", "synthetic")
        for path in (hourly, daily, manifest):
            path.unlink()  # only the retained archive is left
        replace, unlink = Path.replace, Path.unlink
        manifest_replacements = []

        def fail_commit(source, target):
            if Path(target) == manifest:
                manifest_replacements.append(source)
                if len(manifest_replacements) == 2:  # the placeholder went in
                    raise OSError("simulated commit failure")
            return replace(source, target)

        def fail_rollback(path, missing_ok=False):
            if path == hourly:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            return unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "replace", fail_commit)
        monkeypatch.setattr(Path, "unlink", fail_rollback)

        assert self.build(tmp_path) == 0

        monkeypatch.undo()
        assert "readers refuse these files" in capsys.readouterr().err
        assert hourly.exists()
        assert INCOMPLETE_PUBLICATION in json.loads(manifest.read_text())
        for product in ("hourly", "daily"):
            with pytest.raises(ValueError, match="has not committed"):
                evaluation_snapshot(directory, product, "synthetic")
        # The next build replaces the placeholder with a committed generation.
        assert self.build(tmp_path) == 0
        assert evaluation_snapshot(directory, "hourly", "synthetic") is not None

    def test_cleanup_failure_after_publication_only_warns(
        self, tmp_path, config, capsys, monkeypatch
    ):
        self.backfill(config)
        unlink = Path.unlink

        def stuck(path, missing_ok=False):
            if path.name.endswith(".keep"):
                raise PermissionError(errno.EPERM, "Operation not permitted")
            return unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", stuck)

        assert self.build(tmp_path) == 0

        monkeypatch.undo()
        captured = capsys.readouterr()
        assert "synthetic matrix:" in captured.out
        assert "synthetic matrices published; could not remove" in captured.err
        assert all(str(path) in captured.err for path in self.copies(config))
        assert evaluation_snapshot(config.dataset.dir, "hourly", "synthetic")

    def test_duplicate_archive_rows_do_not_change_other_providers(
        self, tmp_path, config
    ):
        """A repeated row counted as a fourth source and let QC null an outlier."""
        long = parse_previous_runs(fake_payload(), "gfs_seamless")
        providers = [
            long.with_columns(
                pl.lit(name).alias("source"),
                pl.when(pl.col("temp_c").is_not_null())
                .then(pl.lit(temp))
                .otherwise(None)
                .alias("temp_c"),
            )
            for name, temp in (("alpha", 10.0), ("beta", 10.0), ("gamma", 30.0))
        ]
        write_synthetic_matrix(config, pl.concat(providers))
        hourly = matrix_path(config.dataset.dir, "hourly", "synthetic")
        unique = pl.read_parquet(hourly)
        assert unique["fx__gamma__temp_c"].drop_nulls().len() > 0
        archive = config.dataset.dir / "forecasts_long_synthetic.parquet"
        pl.concat([*providers, providers[0]]).write_parquet(archive)

        assert self.build(tmp_path) == 0

        assert pl.read_parquet(hourly).equals(unique)
        recorded = json.loads(
            (config.dataset.dir / "manifest_synthetic.json").read_text()
        )["files"]["forecasts_long"]
        assert recorded["rows"] == 4 * long.height

    def test_an_interrupt_after_the_commit_refuses_what_it_cannot_put_back(
        self, tmp_path, config, monkeypatch
    ):
        self.backfill(config)
        write_station_truth(tmp_path, offset_f=9.0)
        directory = config.dataset.dir
        manifest = directory / "manifest_synthetic.json"
        hourly = matrix_path(directory, "hourly", "synthetic")
        replace = Path.replace
        manifest_replacements = []

        def interrupt_after_commit(source, target):
            if Path(target) == hourly and source.name.endswith(".keep"):
                raise OSError("simulated restore failure")
            result = replace(source, target)
            if Path(target) == manifest:
                manifest_replacements.append(source)
                if len(manifest_replacements) == 2:  # the commit took effect
                    raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", interrupt_after_commit)

        with pytest.raises(KeyboardInterrupt):
            self.build(tmp_path)

        monkeypatch.undo()
        assert INCOMPLETE_PUBLICATION in json.loads(manifest.read_text())
        for product in ("hourly", "daily"):
            with pytest.raises(ValueError, match="has not committed"):
                evaluation_snapshot(directory, product, "synthetic")

    def test_a_lock_release_error_after_publication_says_it_published(
        self, tmp_path, config, capsys, monkeypatch
    ):
        path = self.backfill(config)
        before = path.read_bytes()
        write_station_truth(tmp_path, offset_f=9.0)
        monkeypatch.setattr(file_swap_module, "dataset_lock", failing_release)

        assert self.build(tmp_path) == 0

        captured = capsys.readouterr()
        assert "synthetic matrix:" in captured.out
        assert (
            "synthetic matrices published, but releasing the dataset lock "
            "failed: lock release failed"
        ) in captured.err
        assert "unchanged" not in captured.err
        assert path.read_bytes() != before
        assert evaluation_snapshot(config.dataset.dir, "hourly", "synthetic")


class TestBackfillCommand:
    @staticmethod
    def run(tmp_path, *extra):
        return main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                "backfill",
                "--provider",
                "open_meteo",
                "--end",
                "2026-03-04",
                *extra,
            ]
        )

    @pytest.fixture
    def fetched(self, tmp_path, monkeypatch):
        write_station_truth(tmp_path)
        write_config(tmp_path, min_hour_coverage=0.05)
        calls = []

        def fetch(_config, _end, *, models, **_kwargs):
            calls.append(models)
            return parse_previous_runs(fake_payload(), "gfs_seamless")

        monkeypatch.setattr(backfill_module, "backfill_long", fetch)
        return calls

    def test_a_failed_publication_exits_nonzero_and_says_what_was_put_back(
        self, tmp_path, fetched, capsys, monkeypatch
    ):
        replace = Path.replace

        def fail_daily(source, target):
            if Path(target).name == "daily_matrix_synthetic.parquet":
                raise OSError("simulated rename failure")
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", fail_daily)

        assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        assert (
            "backfill not published: simulated rename failure; "
            "the previous files are back in place"
        ) in capsys.readouterr().out
        assert not (tmp_path / "data" / "hourly_matrix_synthetic.parquet").exists()

    @pytest.mark.parametrize("failure", ["staging", "station"])
    def test_a_failure_before_publication_exits_nonzero_and_changes_nothing(
        self, tmp_path, fetched, capsys, monkeypatch, failure
    ):
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        directory = tmp_path / "data"
        generation = sorted(
            [
                *directory.glob("*_synthetic.parquet"),
                directory / "manifest_synthetic.json",
            ]
        )
        before = {path: path.read_bytes() for path in generation}
        capsys.readouterr()
        if failure == "staging":

            def full(_frame, _path):
                raise OSError(errno.ENOSPC, "No space left on device")

            monkeypatch.setattr(matrix_module, "stage_parquet", full)
            expected = "No space left on device"
        else:
            (tmp_path / "station.db").unlink()
            expected = "cannot open station database"

        assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        out = capsys.readouterr().out
        assert out.startswith("backfill not published: ")
        assert expected in out
        assert "; the previous synthetic files are unchanged" in out
        assert {path: path.read_bytes() for path in generation} == before

    @staticmethod
    def fail_daily_and_hourly_restore(monkeypatch, tmp_path, error):
        """The daily rename fails, then putting the hourly matrix back fails."""
        hourly = tmp_path / "data" / "hourly_matrix_synthetic.parquet"
        replace = Path.replace

        def failing(source, target):
            if Path(target).name == "daily_matrix_synthetic.parquet" and (
                source.name.endswith(".tmp")
            ):
                raise error
            if Path(target) == hourly and source.name.endswith(".keep"):
                raise OSError("simulated restore failure")
            return replace(source, target)

        monkeypatch.setattr(Path, "replace", failing)
        monkeypatch.setattr(file_swap_module, "dataset_lock", failing_release)

    def test_a_lock_release_error_never_hides_a_failed_rollback(
        self, tmp_path, fetched, capsys, monkeypatch
    ):
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        capsys.readouterr()
        self.fail_daily_and_hourly_restore(
            monkeypatch, tmp_path, OSError("simulated rename failure")
        )

        assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        out = capsys.readouterr().out
        assert out.startswith(
            "backfill not published: simulated rename failure; "
            "hourly_matrix_synthetic.parquet, manifest_synthetic.json could not be "
            "put back, so readers refuse these files until the next publication; "
            "their previous copies are kept: "
        )
        assert "; releasing the dataset lock also failed: lock release failed" in out
        assert "unchanged" not in out
        monkeypatch.undo()
        for product in ("hourly", "daily"):
            with pytest.raises(ValueError, match="has not committed"):
                evaluation_snapshot(tmp_path / "data", product, "synthetic")

    def test_a_lock_release_error_never_swallows_an_interruption(
        self, tmp_path, fetched, capsys, monkeypatch
    ):
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        self.fail_daily_and_hourly_restore(monkeypatch, tmp_path, KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt) as raised:
            self.run(tmp_path, "--models", "gfs_seamless")

        notes = raised.value.__notes__
        assert "could not be put back, so readers refuse" in notes[0]
        assert notes[1] == "releasing the dataset lock also failed: lock release failed"

    def test_a_commit_that_cannot_be_undone_is_reported_as_published(
        self, tmp_path, fetched, capsys, monkeypatch
    ):
        manifest = tmp_path / "data" / "manifest_synthetic.json"
        replace = Path.replace
        onto_manifest = []

        def commit_then_fail(source, target):
            if Path(target) != manifest:
                return replace(source, target)
            onto_manifest.append(source)
            if len(onto_manifest) == 3:  # the spare placeholder
                raise OSError("read-only")
            result = replace(source, target)
            if len(onto_manifest) == 2:  # the committing rename took effect
                raise OSError("simulated failure after the commit")
            return result

        monkeypatch.setattr(Path, "replace", commit_then_fail)

        assert self.run(tmp_path, "--models", "gfs_seamless") == 0

        captured = capsys.readouterr()
        assert "synthetic matrix: " in captured.out
        assert (
            "synthetic matrices published, but simulated failure after the commit; "
            "the placeholder manifest could not go back, so the new files stand"
        ) in captured.err
        monkeypatch.undo()
        for product in ("hourly", "daily"):
            assert evaluation_snapshot(tmp_path / "data", product, "synthetic")

    @staticmethod
    def published(directory):
        paths = [
            *directory.glob("*_synthetic.parquet"),
            directory / "manifest_synthetic.json",
        ]
        return {path: path.read_bytes() for path in sorted(paths)}

    @pytest.mark.parametrize(
        ("landing", "failed_checks"),
        [(2, 0), (3, 1)],
        ids=["spare placeholder", "previous manifest, first check failing"],
    )
    def test_a_manifest_rename_that_lands_before_its_error_finishes_the_rollback(
        self, tmp_path, fetched, capsys, monkeypatch, landing, failed_checks
    ):
        """Renames onto the manifest: 1 placeholder, 2 spare, 3 previous manifest."""
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        directory = tmp_path / "data"
        before = self.published(directory)
        manifest = directory / "manifest_synthetic.json"
        replace = Path.replace
        identify = file_swap_module._file_id
        onto_manifest, checks = [], []

        def lands_then_fails(source, target):
            if Path(target).name == "daily_matrix_synthetic.parquet" and (
                source.name.endswith(".tmp")
            ):
                raise OSError("simulated rename failure")
            result = replace(source, target)
            if Path(target) == manifest:
                onto_manifest.append(source)
                if len(onto_manifest) == landing:
                    raise OSError("simulated failure after the rename")
            return result

        def flaky(path):
            if path == manifest:
                checks.append(path)
                if len(checks) <= failed_checks:
                    raise OSError("stale file handle")
            return identify(path)

        monkeypatch.setattr(Path, "replace", lands_then_fails)
        monkeypatch.setattr(file_swap_module, "_file_id", flaky)
        capsys.readouterr()

        assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        assert capsys.readouterr().out.startswith(
            "backfill not published: simulated rename failure; "
            "the previous files are back in place"
        )
        monkeypatch.undo()
        assert self.published(directory) == before
        assert not list(directory.glob(".*.keep"))
        for product in ("hourly", "daily"):
            assert evaluation_snapshot(directory, product, "synthetic") is not None

    @pytest.mark.usefixtures("fetched")
    def test_a_dangling_manifest_link_is_not_published(self, tmp_path, capsys):
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        directory = tmp_path / "data"
        manifest = directory / "manifest_synthetic.json"
        manifest.unlink()
        manifest.symlink_to(directory / "missing.json")
        capsys.readouterr()

        assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        assert capsys.readouterr().out.startswith(
            f"backfill not published: expected a regular file at {manifest}; "
            "the previous synthetic files are unchanged"
        )
        assert manifest.is_symlink()
        assert not manifest.exists()
        assert not list(directory.glob(".*.keep"))

    @pytest.mark.parametrize("retry", ["replaces nothing", "puts everything back"])
    def test_a_retry_over_an_unfinished_publication_says_readers_still_refuse(
        self, tmp_path, fetched, capsys, monkeypatch, retry
    ):
        assert self.run(tmp_path, "--models", "gfs_seamless") == 0
        directory = tmp_path / "data"
        manifest = directory / "manifest_synthetic.json"
        hourly = directory / "hourly_matrix_synthetic.parquet"
        replace = Path.replace

        def fails_daily(source, target):
            return Path(target).name == "daily_matrix_synthetic.parquet" and (
                source.name.endswith(".tmp")
            )

        def leave_unfinished(source, target):
            if fails_daily(source, target):
                raise OSError("simulated rename failure")
            if Path(target) == hourly and source.name.endswith(".keep"):
                raise OSError("simulated restore failure")
            return replace(source, target)

        def retry_fails(source, target):
            """Both placeholders fail, or the daily matrix does and all goes back."""
            match retry:
                case "replaces nothing":
                    failing = Path(target) == manifest
                case _:
                    failing = fails_daily(source, target)
            if failing:
                raise OSError("simulated rename failure")
            return replace(source, target)

        with monkeypatch.context() as patched:
            patched.setattr(Path, "replace", leave_unfinished)
            assert self.run(tmp_path, "--models", "gfs_seamless") == 1
        assert "could not be put back" in capsys.readouterr().out
        placeholder = manifest.read_bytes()

        with monkeypatch.context() as patched:
            patched.setattr(Path, "replace", retry_fails)
            assert self.run(tmp_path, "--models", "gfs_seamless") == 1

        assert capsys.readouterr().out.startswith(
            "backfill not published: simulated rename failure; the files are still "
            "as an earlier publication that never committed left them, so readers "
            "refuse them until the next publication"
        )
        assert manifest.read_bytes() == placeholder
        for product in ("hourly", "daily"):
            with pytest.raises(ValueError, match="has not committed"):
                evaluation_snapshot(directory, product, "synthetic")
