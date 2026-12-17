"""End-to-end CLI flow on synthesized fixture databases:
build-dataset -> backtest -> report."""

import errno
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import timedelta
from http.client import BadStatusLine, IncompleteRead
from pathlib import Path

import polars as pl
import pytest
from conftest import make_forecast_db, make_station_db, utc, write_config

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.dataset import neighbor_obs

DAYS = 15
START = utc(2026, 2, 1)
SCORE_FIXTURES = Path(__file__).with_name("backtest") / "fixtures"


def invalid_footer_text(path):
    data = bytearray(path.read_bytes())
    footer_start = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    name = data.index(b"evaluation_id", footer_start)
    data[name] = 0xFF
    return data


def write_changed_truth(config):
    """Publish a different truth digest without changing predictors or the request."""
    manifest_path = config.dataset.dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    truth = config.dataset.dir / "truth_hourly.parquet"
    pl.read_parquet(truth).with_columns(
        (pl.col("t__humidity_pct__inst") + 1).alias("t__humidity_pct__inst")
    ).write_parquet(truth)
    manifest["files"]["truth_hourly"]["sha256_16"] = hashlib.sha256(
        truth.read_bytes()
    ).hexdigest()[:16]
    files = {
        name: [info["rows"], info["sha256_16"]]
        for name, info in manifest["files"].items()
    }
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()
    ).hexdigest()[:16]
    manifest_path.write_text(json.dumps(manifest))


def temp_f(dt):
    # simple diurnal cycle in Fahrenheit for the station DB
    return 50.0 + 18.0 * ((dt.hour - 14) % 24 - 12) / 12.0


@pytest.fixture
def e2e_config(tmp_path):
    station_rows = []
    for day in range(DAYS):
        for hour in range(24):
            hour_start = START + timedelta(days=day, hours=hour)
            for minute_offset in (-8, -4, -2, 0, 2, 4, 8):
                ts = hour_start + timedelta(minutes=minute_offset)
                if ts < START:
                    continue
                station_rows.append(
                    (
                        ts.strftime("%Y-%m-%d %H:%M:%S"),
                        {"outTemp": temp_f(ts), "outHumi": 50.0},
                    )
                )
    make_station_db(tmp_path / "station.db", station_rows)

    runs = []
    for day in range(DAYS):
        issue = START + timedelta(days=day, hours=12)
        fetched = issue - timedelta(minutes=20)
        results = []
        for provider, bias in (("nws", 0.0), ("open_meteo", 4.0)):
            hourly = []
            for lead in range(1, 37):
                valid = issue.replace(minute=0) + timedelta(hours=lead)
                truth_c = (temp_f(valid) - 32.0) * 5.0 / 9.0
                hourly.append((valid, {"temperature": truth_c + bias}))
            results.append(
                {
                    "provider": provider,
                    "fetched_at": fetched.isoformat(),
                    "hourly": hourly,
                }
            )
        runs.append({"completed_at": issue.isoformat(), "results": results})
    make_forecast_db(tmp_path / "fx.sqlite", runs)

    write_config(
        tmp_path,
        min_hour_coverage=0.05,
        min_day_coverage=0.05,
        extra_toml="\n[backtest]\ninitial_train_days = 5\nstep_days = 3\n",
    )
    return tmp_path


class TestEndToEnd:
    def test_build_backtest_report(self, e2e_config, capsys):
        config_arg = ["--config", str(e2e_config / "config.toml")]

        assert main([*config_arg, "build-dataset"]) == 0
        out = capsys.readouterr().out
        assert "hourly_matrix" in out

        assert (
            main(
                [
                    *config_arg,
                    "backtest",
                    "--methods",
                    "equal_weight,best_provider,climatology",
                    "--hourly-variables",
                    "temp_c",
                    "--products",
                    "hourly",
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "score rows" in out

        assert main([*config_arg, "report"]) == 0
        out = capsys.readouterr().out
        assert "wrote" in out
        leaderboards = list((e2e_config / "reports").glob("leaderboard_*.md"))
        assert leaderboards
        text = leaderboards[0].read_text()
        assert "equal_weight" in text
        assert "Per-slice gate results" in text
        assert "Approved-method backtest gaps" in text
        # the unbiased provider should be discoverable by best_provider
        assert "best_provider" in text
        dashboard = (e2e_config / "reports" / "dashboard.html").read_text()
        assert 'id="zone-A"' in dashboard
        assert 'id="zone-G"' in dashboard
        assert "equal_weight" in dashboard

    def test_backtest_without_dataset(self, tmp_path, capsys):
        write_config(tmp_path)
        code = main(["--config", str(tmp_path / "config.toml"), "backtest"])
        assert code == 1
        assert "run build-dataset first" in capsys.readouterr().out

    def test_report_without_scores(self, tmp_path, capsys):
        write_config(tmp_path)
        code = main(["--config", str(tmp_path / "config.toml"), "report"])
        assert code == 1
        assert "run backtest first" in capsys.readouterr().out
        dashboard = (tmp_path / "reports" / "dashboard.html").read_text()
        assert 'id="zone-A"' in dashboard
        assert "no backtest scores yet" in dashboard


def append_forecast_beyond_truth(root):
    """One more issue whose only lead is past the last truth."""
    issue = START + timedelta(days=DAYS + 1, hours=12)
    with (
        closing(sqlite3.connect(root / "fx.sqlite")) as connection,
        connection,
    ):
        run = connection.execute(
            "INSERT INTO forecast_runs (latitude, longitude, completed_at) VALUES (34, -117, ?)",
            (issue.isoformat(),),
        ).lastrowid
        for provider in ("nws", "open_meteo"):
            result = connection.execute(
                "INSERT INTO provider_results (run_id, provider, status, fetched_at) "
                "VALUES (?, ?, 'success', ?)",
                (run, provider, issue.isoformat()),
            ).lastrowid
            source = connection.execute(
                "INSERT INTO source_forecasts (provider_result_id, provider, model) VALUES (?, ?, ?)",
                (result, provider, provider),
            ).lastrowid
            connection.execute(
                "INSERT INTO hourly_points (source_forecast_id, timestamp_unix, temperature) "
                "VALUES (?, ?, 15.0)",
                (source, int((issue + timedelta(hours=1)).timestamp())),
            )


class TestBacktestSkip:
    """Scheduled maintenance must not re-score identical truth every day."""

    REQUEST = [
        "backtest",
        "--methods",
        "equal_weight,best_provider,damped_grounded_equal_weight",
        "--hourly-variables",
        "temp_c",
        "--products",
        "hourly",
    ]

    def run(self, root, *extra):
        return main(
            [
                "--config",
                str(root / "config.toml"),
                *self.REQUEST,
                *extra,
                "--skip-if-truth-unchanged",
            ]
        )

    def test_identical_inputs_skip_and_any_change_reruns(self, e2e_config, capsys):
        from grounded_weather_forecast.backtest.skip import skip_record_path
        from grounded_weather_forecast.config import load_config

        config = load_config(e2e_config / "config.toml")
        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        assert skip_record_path(config).exists()

        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

        # Another request is never satisfied by this record.
        assert self.run(e2e_config, "--window", "rolling") == 0
        assert "score rows" in capsys.readouterr().out

        # Restore the original request before changing the truth-only input.
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out
        write_changed_truth(config)
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    def test_an_invalid_pin_fails_the_skip_without_rescoring(self, e2e_config, capsys):
        """A pin edit no longer rotates the scoring inputs; re-election
        refuses it, and the backtest fails as a promotion-only failure."""
        config_path = e2e_config / "config.toml"
        assert main(["--config", str(config_path), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        capsys.readouterr()
        with config_path.open("a") as handle:
            handle.write('\n[predict.methods]\n"hourly.pop" = "gbm_quantile"\n')
        assert self.run(e2e_config) == 1
        captured = capsys.readouterr()
        assert "score rows" not in captured.out  # nothing was re-scored
        assert "backtest skipped" not in captured.out
        assert "configuration cannot be served" in captured.err

    def test_a_skip_is_never_reported_under_unservable_config(
        self, e2e_config, capsys, monkeypatch
    ):
        from grounded_weather_forecast.serve import selection

        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        capsys.readouterr()
        monkeypatch.setattr(
            selection,
            "servable_config_problems",
            lambda _config: {"[predict.methods] hourly.temp_c": "withdrawn"},
        )
        assert self.run(e2e_config) == 1
        captured = capsys.readouterr()
        assert "backtest skipped" not in captured.out
        assert "withdrawn" in captured.err

    def test_missing_score_file_forces_a_run(self, e2e_config, capsys):
        from grounded_weather_forecast.backtest.skip import skip_record_path
        from grounded_weather_forecast.config import load_config

        config = load_config(e2e_config / "config.toml")
        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        record = json.loads(skip_record_path(config).read_text())
        for score in record["score_files"]:
            (config.dataset.dir / "scores" / score["filename"]).unlink()
        capsys.readouterr()
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out

    def test_a_verified_skip_needs_no_free_space(self, e2e_config, capsys, monkeypatch):
        """Only a run that will write scores is held to the capacity check."""
        import shutil

        from grounded_weather_forecast import cli

        (runtime := e2e_config / "runtime" / "scratch").mkdir(parents=True)
        monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime.parent))
        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        scores = e2e_config / "data" / "scores"
        largest = max(p.stat().st_size for p in scores.glob("scores_*.parquet"))
        usage = shutil.disk_usage(scores)
        short = usage._replace(free=2 * largest - 1)
        monkeypatch.setattr(cli.shutil, "disk_usage", lambda _path: short)
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out
        assert self.run(e2e_config, "--window", "rolling") == 1
        assert f"{2 * largest - 1} bytes free" in capsys.readouterr().err

    def test_without_the_flag_the_backtest_always_runs(self, e2e_config, capsys):
        config_arg = ["--config", str(e2e_config / "config.toml")]
        assert main([*config_arg, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        capsys.readouterr()
        assert main([*config_arg, *self.REQUEST]) == 0
        assert "score rows" in capsys.readouterr().out

    def test_semantics_and_historical_predictors_invalidate_skip(
        self, e2e_config, capsys
    ):
        from grounded_weather_forecast.config import load_config

        command = ["--config", str(e2e_config / "config.toml")]
        config = load_config(e2e_config / "config.toml")
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out
        (config.artifacts_dir / "alignment.json").write_text(
            json.dumps({"recommended": {"temp_c": "mean"}})
        )
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

        with (
            closing(sqlite3.connect(e2e_config / "fx.sqlite")) as connection,
            connection,
        ):
            connection.execute(
                "UPDATE hourly_points SET temperature = temperature + 2 "
                "WHERE source_forecast_id IN "
                "(SELECT id FROM source_forecasts WHERE provider = 'nws')"
            )
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out

    def seed_retained_score(self, root):
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config

        config = load_config(root / "config.toml")
        assert main(["--config", str(root / "config.toml"), "build-dataset"]) == 0
        assert self.run(root) == 0
        record = read_record(config)
        assert record is not None
        return config, config.dataset.dir / "scores" / record.scores[0].filename

    def maintain(self, root, monkeypatch):
        from grounded_weather_forecast.dataset import neighbors

        stations_url = "https://fixture.invalid/stations"

        def no_neighbors(url):
            if url == stations_url:
                return {"features": []}
            return {"properties": {"observationStations": stations_url}}

        monkeypatch.setattr(neighbors, "resolve_token", lambda _value: None)
        monkeypatch.setattr(neighbors, "nws_http_fetcher", no_neighbors)
        return main(
            [
                "--config",
                str(root / "config.toml"),
                "maintain",
                *self.REQUEST[1:],
                "--skip-if-truth-unchanged",
            ]
        )

    @pytest.mark.parametrize("damage", ["none", "footer", "page", "footer_utf8"])
    def test_replaced_scores_force_a_run(self, e2e_config, capsys, monkeypatch, damage):
        from pyarrow.parquet import ParquetFile, read_metadata

        _, original = self.seed_retained_score(e2e_config)
        command = ["--config", str(e2e_config / "config.toml")]
        damaged = b"not parquet"
        if damage == "page":
            column = read_metadata(original).row_group(0).column(0)
            offset = column.dictionary_page_offset or column.data_page_offset
            damaged = bytearray(original.read_bytes())
            damaged[offset : offset + 32] = b"\xff" * 32
        if damage == "footer_utf8":
            damaged = invalid_footer_text(original)
        if damage != "none":
            original.write_bytes(damaged)
        else:
            pl.read_parquet(original).with_columns(
                (pl.col("y_pred") + 1).alias("y_pred")
            ).write_parquet(original)
        capsys.readouterr()
        if damage in ("page", "footer_utf8"):
            if damage == "page":
                with (
                    ParquetFile(original, page_checksum_verification=True) as parquet,
                    pytest.raises(OSError, match="deserialize thrift"),
                ):
                    list(parquet.iter_batches())
            else:
                with pytest.raises(UnicodeDecodeError):
                    with ParquetFile(original) as parquet:
                        _ = parquet.schema_arrow.names
            assert self.maintain(e2e_config, monkeypatch) == 0
        else:
            assert self.run(e2e_config) == 0
        output = capsys.readouterr().out
        assert "score rows" in output
        if damage in ("page", "footer_utf8"):
            assert "pipeline step: truth-qc" in output
            assert "pipeline step: report" in output
        if damage != "none":
            assert "quarantined corrupt score file" in output
            assert not original.exists()
            archived = next((original.parent / "quarantine").glob(f"*/{original.name}"))
            assert archived.read_bytes() == damaged
            assert archived.with_suffix(".receipt.json").exists()
        else:
            assert original.is_file()
        assert main([*command, "report"]) == 0

    @pytest.mark.parametrize(
        ("fixture", "archive", "decoder"),
        [
            ("malformed-schema", "corrupt", "Malformed schema"),
            (
                "ambiguous-footer",
                "unreadable-legacy",
                "Parquet schema had multiple nodes but root had no children",
            ),
        ],
    )
    def test_legacy_score_archived_before_maintenance_rescores(
        self, e2e_config, capsys, monkeypatch, fixture, archive, decoder
    ):
        from pyarrow.parquet import ParquetFile

        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.skip import (
            read_record,
            skip_record_path,
        )

        config, path = self.seed_retained_score(e2e_config)
        receipt = receipt_path(path)
        receipt_bytes = receipt.read_bytes()
        damaged = (SCORE_FIXTURES / f"retained-score-{fixture}.parquet").read_bytes()
        path.write_bytes(damaged)
        with pytest.raises(OSError, match=decoder):
            ParquetFile(path)
        skip_record_path(config).write_text(json.dumps({"score_files": [str(path)]}))
        capsys.readouterr()

        assert self.maintain(e2e_config, monkeypatch) == 0
        output = capsys.readouterr().out
        for message in (
            decoder,
            "score rows",
            "pipeline step: truth-qc",
            "pipeline step: report",
        ):
            assert message in output
        assert not path.exists()
        assert not receipt.exists()
        archived = next((path.parent / "quarantine").glob(f"{archive}-*/{path.name}"))
        assert archived.read_bytes() == damaged
        assert receipt_path(archived).read_bytes() == receipt_bytes
        refreshed = read_record(config)
        assert refreshed is not None
        assert refreshed.scores[0].filename != path.name
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    @pytest.mark.parametrize("damage", ["arrow_invalid", "utf8", "known_message"])
    def test_decoder_failure_with_matching_checksum_preserves_evidence(
        self, e2e_config, capsys, damage
    ):
        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.skip import skip_record_path

        config, path = self.seed_retained_score(e2e_config)
        damaged = b"not parquet"
        if damage == "utf8":
            damaged = invalid_footer_text(path)
        if damage == "known_message":
            damaged = (
                SCORE_FIXTURES / "retained-score-malformed-schema.parquet"
            ).read_bytes()
        path.write_bytes(damaged)
        receipt = receipt_path(path)
        original_receipt = receipt.read_bytes()
        record = skip_record_path(config)
        payload = json.loads(record.read_text())
        payload["score_files"][0]["sha256"] = hashlib.sha256(damaged).hexdigest()
        original_record = json.dumps(payload)
        record.write_text(original_record)
        capsys.readouterr()

        assert self.run(e2e_config) == 1
        captured = capsys.readouterr()
        assert f"could not decode {path.name} with matching SHA-256" in captured.err
        assert "score rows" not in captured.out
        assert record.read_text() == original_record
        assert receipt.read_bytes() == original_receipt
        assert path.read_bytes() == damaged
        assert not (path.parent / "quarantine").exists()

    def test_retained_score_permission_failure_keeps_the_record(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast.backtest import skip

        config, original = self.seed_retained_score(e2e_config)
        record = skip.read_record(config)
        capsys.readouterr()

        def denied(*_args, **_kwargs):
            raise PermissionError(errno.EACCES, "cannot read score", original)

        monkeypatch.setattr(skip, "_validate_score", denied)
        assert self.run(e2e_config) == 1
        assert "could not verify retained backtest scores" in capsys.readouterr().err
        assert skip.read_record(config) == record
        assert original.is_file()
        assert not (original.parent / "quarantine").exists()

    def test_decoder_failure_still_checks_later_retained_scores(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast import runs
        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.skip import skip_record_path

        config, first = self.seed_retained_score(e2e_config)
        first.write_bytes(b"undecodable with matching digest")
        receipt_before = receipt_path(first).read_bytes()
        later_id = "0" * 16
        later = first.with_name(f"scores_daily_live_expanding_{later_id}.parquet")
        later.write_bytes(b"undecodable with changed digest")
        receipt_path(later).write_text("later receipt")
        record = skip_record_path(config)
        payload = json.loads(record.read_text())
        payload["score_files"][0]["sha256"] = hashlib.sha256(
            first.read_bytes()
        ).hexdigest()
        payload["score_files"].append(
            {
                "filename": later.name,
                "product": "daily",
                "evaluation_id": later_id,
                "sha256": hashlib.sha256(b"old score").hexdigest(),
            }
        )
        original = json.dumps(payload)
        record.write_text(original)
        outcomes = []
        monkeypatch.setattr(
            runs, "append_run", lambda outcome, _path: outcomes.append(outcome)
        )

        capsys.readouterr()
        assert self.run(e2e_config) == 1

        captured = capsys.readouterr()
        assert outcomes[-1].failure_kind == "retained_scores_unreadable"
        assert first.name in captured.err
        assert "quarantined corrupt score file" in captured.out
        assert "score rows" not in captured.out
        assert record.read_text() == original
        assert first.read_bytes() == b"undecodable with matching digest"
        assert receipt_path(first).read_bytes() == receipt_before
        assert not later.exists() and not receipt_path(later).exists()
        (archived,) = later.parent.glob(f"quarantine/corrupt-*/{later.name}")
        assert archived.read_bytes() == b"undecodable with changed digest"
        assert receipt_path(archived).read_text() == "later receipt"

    @pytest.mark.parametrize("terminal", ["io", "contention"])
    def test_fatal_verification_reports_earlier_decoder_failure(
        self, e2e_config, monkeypatch, capsys, terminal
    ):
        from grounded_weather_forecast import runs
        from grounded_weather_forecast.backtest import skip
        from grounded_weather_forecast.backtest.score_storage import (
            ScoreCoordinationTimeout,
        )
        from grounded_weather_forecast.status import EXIT_CONTENTION

        config, score = self.seed_retained_score(e2e_config)
        marker = skip.skip_record_path(config)
        payload = json.loads(marker.read_text())
        payload["score_files"] *= 2
        marker.write_text(json.dumps(payload))
        first = skip._RetainedScoreDecodeError(
            f"earlier decoder failure for {score.name}"
        )
        final = (
            OSError(errno.EIO, "terminal fixture")
            if terminal == "io"
            else ScoreCoordinationTimeout("terminal fixture")
        )
        errors = iter((first, final))

        def verify(*_args):
            raise next(errors)

        monkeypatch.setattr(skip, "_verify_score", verify)
        capsys.readouterr()
        assert self.run(e2e_config) == (1 if terminal == "io" else EXIT_CONTENTION)
        output = capsys.readouterr()
        assert "earlier decoder failure" in output.err
        assert "terminal fixture" in output.err
        row = (
            runs.read_runs(runs.runs_path(config))
            .filter(pl.col("command") == "backtest")
            .sort("started_at")
            .row(-1, named=True)
        )
        detail = row["error_detail"]
        assert f" | earlier decoder failure for {score.name}" in detail
        assert "terminal fixture" in detail
        if terminal == "contention":
            (diagnostic,) = json.loads(row["failure_details_json"])
            assert diagnostic["stage"] == "coordination"
            assert diagnostic["detail"] == detail
        assert marker.exists()

    @pytest.mark.parametrize("location", ["symlink", "dangling-symlink", "file"])
    def test_quarantine_path_without_pending_work_allows_skip(
        self, e2e_config, capsys, location
    ):
        _, score = self.seed_retained_score(e2e_config)
        quarantine = score.parent / "quarantine"
        if location == "file":
            quarantine.write_text("placeholder")
        else:
            target = quarantine.with_name("other-quarantine")
            if location == "symlink":
                target.mkdir()
                (target / ".pending").mkdir()
            quarantine.symlink_to(target, target_is_directory=True)

        capsys.readouterr()
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    @pytest.mark.parametrize("fault", ["malformed", "symlink", "contention"])
    def test_pending_quarantine_diagnostics(
        self, e2e_config, monkeypatch, capsys, fault
    ):
        from grounded_weather_forecast import runs
        from grounded_weather_forecast.backtest import score_quarantine, skip
        from grounded_weather_forecast.backtest.score_storage import (
            ScoreCoordinationTimeout,
        )
        from grounded_weather_forecast.status import EXIT_CONTENTION

        config, score = self.seed_retained_score(e2e_config)
        record = skip.skip_record_path(config)
        original = record.read_bytes()
        quarantine = score.parent / "quarantine"
        if fault == "symlink":
            target = quarantine.with_name("other-quarantine")
            target.mkdir()
            quarantine.symlink_to(target, target_is_directory=True)
        pending = quarantine / ".pending"
        pending.mkdir(parents=True)
        marker = pending / f"{score.name}.json"
        marker.write_text("malformed")
        outcomes = []
        monkeypatch.setattr(
            runs, "append_run", lambda outcome, _path: outcomes.append(outcome)
        )

        def busy(directory):
            raise ScoreCoordinationTimeout(str(directory))

        if fault == "contention":
            monkeypatch.setattr(score_quarantine, "score_write_lock", busy)

        capsys.readouterr()
        assert self.run(e2e_config) == (EXIT_CONTENTION if fault == "contention" else 1)

        captured = capsys.readouterr()
        assert "score rows" not in captured.out
        assert "could not verify retained backtest scores" not in captured.err
        if fault == "contention":
            assert "score directory coordination timed out" in captured.err
        else:
            assert "could not recover score quarantine" in captured.err
            assert outcomes[-1].failure_kind == "quarantine_recovery_failed"
            assert str(quarantine if fault == "symlink" else marker) in captured.err
        assert marker.read_text() == "malformed"
        assert record.read_bytes() == original
        assert score.is_file()

    def test_historical_lock_timeout_survives_failed_pending_recheck(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast import runs
        from grounded_weather_forecast.backtest import score_quarantine, skip
        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.score_storage import (
            ScoreCoordinationTimeout,
        )
        from grounded_weather_forecast.status import EXIT_CONTENTION

        config, retained = self.seed_retained_score(e2e_config)
        record = skip.skip_record_path(config)
        original = record.read_bytes()
        scores = retained.parent
        pending = scores / "quarantine" / ".pending"
        pending.mkdir(parents=True)
        orphan = receipt_path(
            scores / "scores_hourly_live_expanding_0000000000000000.parquet"
        )
        orphan.write_text("{}")
        rechecking = False
        iterdir = Path.iterdir

        def busy(directory):
            nonlocal rechecking
            assert directory == scores
            rechecking = True
            raise ScoreCoordinationTimeout("fixture score lock")

        def fail_pending_listing(path):
            if path == pending and rechecking:
                raise OSError(errno.EIO, "fixture pending recheck failed", path)
            return iterdir(path)

        monkeypatch.setattr(score_quarantine, "score_write_lock", busy)
        monkeypatch.setattr(Path, "iterdir", fail_pending_listing)
        capsys.readouterr()
        assert self.run(e2e_config) == EXIT_CONTENTION

        contended = runs.read_runs(runs.runs_path(config)).filter(
            pl.col("exit_code") == EXIT_CONTENTION
        )
        assert contended.height == 1
        stderr = capsys.readouterr().err
        assert "score directory coordination timed out" in stderr
        for detail in (stderr, contended["error_detail"].item()):
            assert "fixture score lock" in detail
            assert "could not recheck pending quarantine records" in detail
            assert "fixture pending recheck failed" in detail
        assert record.read_bytes() == original
        assert retained.is_file() and orphan.read_text() == "{}"

    def test_pending_retirement_reports_both_io_errors(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast import runs
        from grounded_weather_forecast.backtest import score_quarantine

        config, retained = self.seed_retained_score(e2e_config)
        score = retained.with_name(
            "scores_hourly_live_expanding_0000000000000000.parquet"
        )
        score.write_bytes(b"damaged older scores")
        signature = score_quarantine.regular_signature(score)
        assert signature is not None
        replace = Path.replace

        def defer_move(path, destination):
            if path == score:
                raise PermissionError(errno.EACCES, "fixture move denied", path)
            return replace(path, destination)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", defer_move)
            with pytest.raises(PermissionError, match="fixture move denied"):
                score_quarantine.quarantine_score(
                    score, signature, kind="corrupt", detail="fixture damaged score"
                )

        marker = score.parent / "quarantine" / ".pending" / f"{score.name}.json"
        unlink, regular_signature = Path.unlink, score_quarantine.regular_signature
        retirement_failed = False

        def fail_unlink(path, *args, **kwargs):
            nonlocal retirement_failed
            if path == marker:
                retirement_failed = True
                raise OSError(errno.EIO, "fixture unlink failed", path)
            return unlink(path, *args, **kwargs)

        def fail_recheck(path):
            if path == marker and retirement_failed:
                raise PermissionError(errno.EACCES, "fixture stat denied", path)
            return regular_signature(path)

        monkeypatch.setattr(Path, "unlink", fail_unlink)
        monkeypatch.setattr(score_quarantine, "regular_signature", fail_recheck)
        capsys.readouterr()
        assert self.run(e2e_config) == 1

        errors = runs.read_runs(runs.runs_path(config)).filter(
            pl.col("failure_kind") == "quarantine_recovery_failed"
        )
        assert errors.height == 1
        for detail in (capsys.readouterr().err, errors["error_detail"].item()):
            assert "could not verify quarantine record identity" in detail
            assert f"[Errno {errno.EACCES}]: fixture stat denied" in detail
            assert f"[Errno {errno.EIO}]: fixture unlink failed" in detail
            assert detail.count(str(marker)) == 1
            assert detail.count("[Errno ") == 2
        assert marker.is_file() and retained.is_file()

    def test_quarantine_does_not_move_a_concurrent_replacement(
        self, e2e_config, monkeypatch
    ):
        from grounded_weather_forecast.backtest import skip

        config, original = self.seed_retained_score(e2e_config)
        record = skip.read_record(config)
        assert record is not None
        replacement = original.with_suffix(".replacement")
        original_bytes = original.read_bytes()
        replacement.write_bytes(original_bytes)
        original.write_bytes(b"unreadable bytes with a different digest")
        inode = replacement.stat().st_ino

        def replaced(*_args, **_kwargs):
            replacement.replace(original)
            raise OSError("Couldn't deserialize thrift: damaged page header")

        monkeypatch.setattr(skip, "_validate_score", replaced)
        assert not skip.verify_retained_scores(config, record)
        assert original.stat().st_ino == inode
        assert original.read_bytes() == original_bytes
        assert not (original.parent / "quarantine").exists()

    def test_quarantine_lock_contention_leaves_the_run_retryable(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast.backtest import score_quarantine, skip
        from grounded_weather_forecast.backtest.score_storage import (
            SCORE_WRITE_LOCK,
            ScoreCoordinationTimeout,
        )
        from grounded_weather_forecast.status import EXIT_CONTENTION

        config, score = self.seed_retained_score(e2e_config)
        record = skip.read_record(config)
        assert record is not None
        score.write_bytes(b"not parquet")
        capsys.readouterr()

        def busy(directory):
            raise ScoreCoordinationTimeout(str(directory / SCORE_WRITE_LOCK))

        with monkeypatch.context() as patch:
            patch.setattr(score_quarantine, "score_write_lock", busy)
            assert self.run(e2e_config) == EXIT_CONTENTION
        output = capsys.readouterr()
        assert "score directory coordination timed out" in output.err
        assert "score rows" not in output.out
        assert skip.read_record(config) == record
        assert score.read_bytes() == b"not parquet"
        assert not (score.parent / "quarantine").exists()

        assert self.run(e2e_config) == 0
        assert "quarantined corrupt score file" in capsys.readouterr().out
        assert not score.exists()
        assert skip.read_record(config) != record

    @pytest.mark.parametrize("fault", ["metadata", "rename"])
    def test_receipt_io_failure_during_quarantine_is_retryable(
        self, e2e_config, monkeypatch, capsys, fault
    ):
        from grounded_weather_forecast.backtest import skip
        from grounded_weather_forecast.backtest.score_receipt import receipt_path

        config, score = self.seed_retained_score(e2e_config)
        receipt = receipt_path(score)
        receipt_bytes = receipt.read_bytes()
        score.write_bytes(b"not parquet")
        record = skip.skip_record_path(config)
        record_bytes = record.read_bytes()
        quarantine = score.parent / "quarantine"
        lstat = Path.lstat
        replace_path = Path.replace

        def deny_metadata(path):
            if path == receipt:
                raise OSError(errno.EIO, "receipt metadata failed", path)
            return lstat(path)

        def deny_rename(source, target):
            if source == receipt:
                raise PermissionError(errno.EACCES, "receipt rename failed", source)
            return replace_path(source, target)

        capsys.readouterr()
        with monkeypatch.context() as patch:
            if fault == "metadata":
                patch.setattr(Path, "lstat", deny_metadata)
            else:
                patch.setattr(Path, "replace", deny_rename)
            assert self.run(e2e_config) == 1
        assert f"receipt {fault} failed" in capsys.readouterr().err
        assert record.read_bytes() == record_bytes
        assert receipt.read_bytes() == receipt_bytes
        assert score.exists() is (fault == "metadata")
        attempts = list(quarantine.glob(".pending/*.json"))
        assert len(attempts) == (1 if fault == "rename" else 0)
        archives = list(quarantine.glob(f"corrupt-*/{score.name}"))
        if fault == "rename":
            (marker,) = attempts
            pending = json.loads(marker.read_text())
            pending["receipt"][4] -= 1
            marker.write_text(json.dumps(pending))

        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        (archived,) = quarantine.glob(f"corrupt-*/{score.name}")
        if archives:
            assert archives == [archived]
        assert archived.read_bytes() == b"not parquet"
        assert receipt_path(archived).read_bytes() == receipt_bytes
        assert not receipt.exists()
        assert not list(quarantine.glob(".pending/*.json"))
        assert record.read_bytes() != record_bytes

    @pytest.mark.parametrize("failure", ["archive-list", "publish"])
    def test_historical_receipt_repair_failure_allows_maintenance_to_report(
        self, e2e_config, monkeypatch, capsys, failure
    ):
        from grounded_weather_forecast.backtest import score_quarantine
        from grounded_weather_forecast.backtest.score_receipt import (
            PUBLICATION_KEY,
            receipt_path,
        )

        _, score = self.seed_retained_score(e2e_config)
        evaluation = "0000000000000000"
        old_score = score.with_name(
            f"scores_hourly_live_expanding_{evaluation}.parquet"
        )
        archive = score.parent / "quarantine" / "corrupt-historical"
        archive.mkdir(parents=True)
        token = "fixture-token"
        pl.DataFrame({"value": [1]}).write_parquet(
            archive / old_score.name, metadata={PUBLICATION_KEY: token}
        )
        orphan = receipt_path(old_score)
        orphan.write_text(
            json.dumps(
                {
                    "version": 1,
                    "evaluation_id": evaluation,
                    "product": "hourly",
                    "token": token,
                }
            )
        )
        destination = receipt_path(archive / old_score.name)

        def deny_repair(target, payload, mode):
            assert target == destination
            raise OSError(errno.EIO, "historical repair blocked", target)

        iterdir = Path.iterdir

        def deny_listing(path):
            if path == archive.parent:
                raise OSError(errno.EIO, "fixture archive listing failed", path)
            return iterdir(path)

        if failure == "publish":
            monkeypatch.setattr(
                score_quarantine, "_publish_historical_receipt", deny_repair
            )
        else:
            monkeypatch.setattr(Path, "iterdir", deny_listing)
        capsys.readouterr()
        assert self.maintain(e2e_config, monkeypatch) == 0
        captured = capsys.readouterr()
        if failure == "publish":
            assert "historical repair blocked" in captured.err
        else:
            assert "fixture archive listing failed" in captured.err
            assert "deferred historical repair for 1 score receipt(s)" in captured.err
        assert "pipeline step: report" in captured.out
        assert orphan.is_file()
        assert not receipt_path(archive / old_score.name).exists()

    @pytest.mark.parametrize("files", [[], None, "truth"])
    def test_bad_manifest_shape_falls_through_to_evaluation(
        self, e2e_config, capsys, files
    ):
        from grounded_weather_forecast.backtest.skip import read_record

        config, _ = self.seed_retained_score(e2e_config)
        path = config.dataset.dir / "manifest.json"
        original = path.read_text()
        manifest = json.loads(original)
        manifest["files"] = files
        path.write_text(json.dumps(manifest))
        capsys.readouterr()
        assert self.run(e2e_config) == 1
        assert "hourly: evaluation failed" in capsys.readouterr().err
        assert read_record(config) is None
        path.write_text(original)
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out

    def test_receipt_write_failure_prevents_reuse_and_other_products_finish(
        self, e2e_config, monkeypatch, capsys
    ):
        from grounded_weather_forecast.backtest import score_receipt, skip
        from grounded_weather_forecast.config import load_config

        command = ["--config", str(e2e_config / "config.toml")]
        config = load_config(e2e_config / "config.toml")
        assert main([*command, "build-dataset"]) == 0
        capsys.readouterr()

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "receipt disk full")

        with monkeypatch.context() as patch:
            patch.setattr(score_receipt, "atomic_write_text", full)
            assert self.run(e2e_config, "--products", "hourly,minutely") == 1
        output = capsys.readouterr()
        assert "hourly: evaluation failed" in output.err
        assert "receipt disk full" in output.err
        assert "minutely: " in output.out
        scores_dir = config.dataset.dir / "scores"
        hourly = next(scores_dir.glob("scores_hourly_live_*.parquet"))
        assert pl.read_parquet(hourly).height > 0
        assert not score_receipt.receipt_path(hourly).exists()
        assert skip.read_record(config) is None

        assert self.run(e2e_config) == 0
        assert skip.read_record(config) is not None
        capsys.readouterr()
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "damage", ["missing", "json", "token", "product", "evaluation_id"]
    )
    def test_incomplete_receipt_invalidates_an_existing_skip_record(
        self, e2e_config, capsys, damage
    ):
        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.skip import read_record

        config, score = self.seed_retained_score(e2e_config)
        receipt = receipt_path(score)
        if damage == "missing":
            receipt.unlink()
        elif damage == "json":
            receipt.write_text("{")
        else:
            payload = json.loads(receipt.read_text())
            payload[damage] = "daily" if damage == "product" else "different"
            receipt.write_text(json.dumps(payload))
        capsys.readouterr()
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out
        record = read_record(config)
        assert record is not None
        refreshed = score.parent / record.scores[0].filename
        assert refreshed != score
        assert receipt_path(refreshed).is_file()
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    @pytest.mark.parametrize("failure", [errno.EACCES, errno.EIO])
    def test_receipt_read_io_errors_leave_the_record_retryable(
        self, e2e_config, monkeypatch, capsys, failure
    ):
        from grounded_weather_forecast.backtest.score_receipt import (
            read_receipt,
            receipt_path,
        )
        from grounded_weather_forecast.backtest.skip import read_record

        config, score = self.seed_retained_score(e2e_config)
        record = read_record(config)
        assert record is not None
        receipt = receipt_path(score)
        real_open = os.open

        def fail_receipt(path, *args, **kwargs):
            if Path(path) == receipt:
                raise OSError(failure, "could not read receipt", path)
            return real_open(path, *args, **kwargs)

        capsys.readouterr()
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", fail_receipt)
            assert (
                read_receipt(score) is None
            )  # Serving treats the receipt as optional.
            assert self.run(e2e_config) == 1
        output = capsys.readouterr()
        assert "could not read receipt" in output.err
        assert "score rows" not in output.out
        assert read_record(config) == record
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    def test_nonregular_receipt_path_keeps_skip_record(self, e2e_config, capsys):
        from grounded_weather_forecast.backtest.score_receipt import receipt_path
        from grounded_weather_forecast.backtest.skip import read_record

        config, score = self.seed_retained_score(e2e_config)
        record = read_record(config)
        assert record is not None
        receipt = receipt_path(score)
        target = receipt.rename(receipt.with_suffix(".original"))
        receipt.symlink_to(target)

        capsys.readouterr()
        assert self.run(e2e_config) == 1
        output = capsys.readouterr()
        assert "expected a regular score receipt" in output.err
        assert "score rows" not in output.out
        assert read_record(config) == record

        receipt.unlink()
        target.replace(receipt)
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    def test_missing_approval_forces_a_run(self, e2e_config, capsys):
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config

        command = ["--config", str(e2e_config / "config.toml")]
        config = load_config(e2e_config / "config.toml")
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        assert read_record(config) is not None
        (config.artifacts_dir / "releases").rename(
            config.artifacts_dir / "saved-releases"
        )
        capsys.readouterr()
        assert self.run(e2e_config) == 0
        assert "score rows" in capsys.readouterr().out

    def test_appending_forecasts_beyond_truth_keeps_the_skip(self, e2e_config, capsys):
        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        capsys.readouterr()
        append_forecast_beyond_truth(e2e_config)
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    def test_a_promotion_change_elects_the_retained_scores_again(
        self, e2e_config, capsys, monkeypatch
    ):
        """2026-12-16 review: changing only mcs to legacy skipped the backtest
        and left the old approval serving."""
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config
        from grounded_weather_forecast.evaluation import (
            dataset_fingerprint,
            election_identity,
        )
        from grounded_weather_forecast.serve import selection

        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        published = load_config(e2e_config / "config.toml")
        evaluated_on = dataset_fingerprint(published)
        # A later generation whose scoring inputs are unchanged (a forecast
        # past the last truth) keeps the skip under a new fingerprint; the
        # skip reads per-file digests, so only the fingerprint is rewritten.
        # The re-election must ask for the dataset the scores were made on.
        manifest = published.dataset.dir / "manifest.json"
        generation = json.loads(manifest.read_text())
        generation["fingerprint"] = "0123456789abcdef"
        manifest.write_text(json.dumps(generation))
        assert dataset_fingerprint(published) != evaluated_on
        elections = []
        promote = selection.promote_methods

        def spy(config, scores_dir, **options):
            files = options.get("files")
            elections.append(
                (
                    config.promotion.rule,
                    options.get("dataset_id"),
                    options.get("evaluations"),
                    None if files is None else sorted(path.name for path in files),
                )
            )
            return promote(config, scores_dir, **options)

        monkeypatch.setattr(selection, "promote_methods", spy)
        with (e2e_config / "config.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[promotion]\nrule = "legacy"\n')
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        out = capsys.readouterr().out
        assert "electing them again" in out
        assert "backtest skipped" in out
        assert "score rows" not in out
        config = load_config(e2e_config / "config.toml")
        record = read_record(config)
        assert record is not None
        # Exactly the verified evaluations, never a newer one with the same
        # identity (2026-12-16 review).
        verified = frozenset(score.evaluation_id for score in record.scores)
        # ...read from exactly the files the skip verified (2026-12-17 review).
        files = sorted(score.filename for score in record.scores)
        assert elections == [("legacy", evaluated_on, verified, files)]
        assert record.election == election_identity(config)

        assert self.run(e2e_config) == 0
        out = capsys.readouterr().out
        assert "backtest skipped" in out
        assert "electing them again" not in out
        assert len(elections) == 1

    def test_retained_scores_that_change_before_their_election_rerun(
        self, e2e_config, capsys, monkeypatch
    ):
        from grounded_weather_forecast.serve import selection
        from grounded_weather_forecast.serve.score_scan import (
            VerifiedScoresChangedError,
        )

        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        promote = selection.promote_methods

        def changed(config, scores_dir, **options):
            if options.get("files") is not None:
                raise VerifiedScoresChangedError("verified score changed: test")
            return promote(config, scores_dir, **options)

        monkeypatch.setattr(selection, "promote_methods", changed)
        with (e2e_config / "config.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[promotion]\nrule = "legacy"\n')
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        out = capsys.readouterr().out
        assert "retained scores cannot be elected again" in out
        assert "backtest skipped" not in out
        assert "score rows" in out

    def test_a_reference_the_retained_run_never_scored_is_warned_every_run(
        self, e2e_config, capsys
    ):
        """Changing a gate reference to a method outside --methods left the
        variable with nothing electable, and the skip passed silently while
        its old approval kept serving (2026-12-17 reviews). A fresh fit of
        the same inputs elects nothing either, so each run says so instead."""
        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        config_path = e2e_config / "config.toml"
        original = config_path.read_text(encoding="utf-8")
        config_path.write_text(
            original + '\n[promotion.references]\ntemp_c = ["climatology"]\n',
            encoding="utf-8",
        )
        capsys.readouterr()
        undecided = (
            "warning: the current promotion policy decided nothing for "
            "hourly.temp_c 1-3h, 3-6h, 6-12h, 12-24h, 24-48h (gate "
            "references not scored: climatology); their "
            "previous approvals keep serving"
        )
        missing_reference = (
            "promotion cannot elect hourly.temp_c from this run: --methods lacks"
            " its gate references climatology"
        )

        assert self.run(e2e_config) == 0
        captured = capsys.readouterr()
        assert "electing them again" in captured.out
        assert "backtest skipped" in captured.out
        assert "score rows" not in captured.out
        assert undecided in captured.err
        assert missing_reference in captured.err

        # The record keeps the outcome, so the next skip warns again.
        assert self.run(e2e_config) == 0
        captured = capsys.readouterr()
        assert "backtest skipped" in captured.out
        assert "electing them again" not in captured.out
        assert undecided in captured.err

        # A policy that decides it again clears the warning.
        config_path.write_text(original, encoding="utf-8")
        assert self.run(e2e_config) == 0
        captured = capsys.readouterr()
        assert "electing them again" in captured.out
        assert "decided nothing" not in captured.err

    def test_a_retained_file_damaged_before_its_election_is_quarantined_first(
        self, e2e_config, capsys, monkeypatch
    ):
        """A truncated retained file sent the run to a fresh fit with the skip
        record already deleted; promotion then reopened it and crashed after
        hours of work (2026-12-17 review)."""
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config
        from grounded_weather_forecast.serve import selection

        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        config = load_config(e2e_config / "config.toml")
        promote = selection.promote_methods

        def truncate_then_promote(config, scores_dir, **options):
            if (files := options.get("files")) is not None:
                damaged = sorted(files)[0]
                damaged.write_bytes(damaged.read_bytes()[:64])
            return promote(config, scores_dir, **options)

        monkeypatch.setattr(selection, "promote_methods", truncate_then_promote)
        with (e2e_config / "config.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[promotion]\nrule = "legacy"\n')
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        out = capsys.readouterr().out
        assert "retained scores cannot be elected again" in out
        assert "score rows" in out
        quarantine = config.dataset.dir / "scores" / "quarantine"
        assert list(quarantine.glob("corrupt-*/*.parquet"))
        assert read_record(config) is not None
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    @pytest.mark.skipif(
        os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions"
    )
    def test_a_retained_file_unreadable_at_reverification_keeps_the_record(
        self, e2e_config, capsys, monkeypatch
    ):
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config
        from grounded_weather_forecast.serve import selection
        from grounded_weather_forecast.serve.score_scan import (
            VerifiedScoresChangedError,
        )

        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        config = load_config(e2e_config / "config.toml")
        record = read_record(config)
        locked: list[Path] = []

        def unreadable(_config, _scores_dir, **options):
            locked.append(sorted(options["files"])[0])
            locked[0].chmod(0)
            raise VerifiedScoresChangedError("verified score changed: test")

        monkeypatch.setattr(selection, "promote_methods", unreadable)
        with (e2e_config / "config.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[promotion]\nrule = "legacy"\n')
        capsys.readouterr()
        try:
            assert self.run(e2e_config) == 1
        finally:
            for path in locked:
                path.chmod(0o600)
        captured = capsys.readouterr()
        assert "could not verify retained backtest scores" in captured.err
        assert "score rows" not in captured.out
        assert read_record(config) == record

    @pytest.mark.parametrize("damage", ["truncated", "unreadable"])
    def test_a_file_damaged_before_its_dataset_read_is_classified_first(
        self, e2e_config, capsys, monkeypatch, damage
    ):
        """The re-election's dataset-fingerprint read turned a read error into
        "no dataset", which cleared the record before any re-verification: a
        truncated file escaped quarantine and an unreadable one lost its
        retry record, each after a full fresh fit (2026-12-17 review)."""
        if damage == "unreadable" and (os.name != "posix" or os.geteuid() == 0):
            pytest.skip("POSIX permissions")
        from grounded_weather_forecast.backtest import skip
        from grounded_weather_forecast.config import load_config

        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        config = load_config(e2e_config / "config.toml")
        record = skip.read_record(config)
        assert record is not None
        damaged = config.dataset.dir / "scores" / record.scores[0].filename
        read_datasets = skip.retained_datasets

        def damage_then_read(config, record):
            if damage == "truncated":
                damaged.write_bytes(damaged.read_bytes()[:64])
            else:
                damaged.chmod(0)
            return read_datasets(config, record)

        monkeypatch.setattr(skip, "retained_datasets", damage_then_read)
        with (e2e_config / "config.toml").open("a", encoding="utf-8") as handle:
            handle.write('\n[promotion]\nrule = "legacy"\n')
        capsys.readouterr()
        try:
            code = self.run(e2e_config)
        finally:
            if damaged.exists():
                damaged.chmod(0o600)
        captured = capsys.readouterr()
        assert "retained scores cannot be elected again" in captured.out
        if damage == "unreadable":
            assert code == 1
            assert "could not verify retained backtest scores" in captured.err
            assert "score rows" not in captured.out
            assert skip.read_record(config) == record
            return
        assert code == 0
        assert "score rows" in captured.out
        quarantine = config.dataset.dir / "scores" / "quarantine"
        assert list(quarantine.glob("corrupt-*/*.parquet"))
        monkeypatch.setattr(skip, "retained_datasets", read_datasets)
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

    def test_a_record_without_an_election_elects_once(self, e2e_config, capsys):
        from grounded_weather_forecast.backtest.skip import skip_record_path
        from grounded_weather_forecast.config import load_config

        config = load_config(e2e_config / "config.toml")
        assert main(["--config", str(e2e_config / "config.toml"), "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        path = skip_record_path(config)
        record = json.loads(path.read_text())
        # A record from before either field was kept.
        del record["election"]
        del record["undecided"]
        path.write_text(json.dumps(record))
        capsys.readouterr()

        assert self.run(e2e_config) == 0
        out = capsys.readouterr().out
        assert "electing them again" in out
        assert "backtest skipped" in out
        assert self.run(e2e_config) == 0
        assert "electing them again" not in capsys.readouterr().out

    def test_minutely_historical_input_invalidates_skip(self, e2e_config, capsys):
        command = ["--config", str(e2e_config / "config.toml")]
        assert main([*command, "build-dataset"]) == 0
        extra = ("--products", "minutely")
        assert self.run(e2e_config, *extra) == 0
        assert self.run(e2e_config, *extra) == 0
        assert "backtest skipped" in capsys.readouterr().out
        with (
            closing(sqlite3.connect(e2e_config / "fx.sqlite")) as connection,
            connection,
        ):
            connection.execute("UPDATE hourly_points SET temperature = temperature + 1")
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config, *extra) == 0
        assert "minutely: " in capsys.readouterr().out


class TestIngestNeighbors:
    """`ingest-neighbors` appends what it can and fails only when nothing works."""

    @staticmethod
    def configure(tmp_path, stations=('"E9934"', '"F0025"')):
        write_config(
            tmp_path, extra_toml=f"[neighbors]\nstations = [{', '.join(stations)}]\n"
        )
        return ["--config", str(tmp_path / "config.toml"), "ingest-neighbors"]

    @staticmethod
    def payload(url):
        if "F0025" in url:
            raise OSError("timed out")
        return {
            "features": [
                {
                    "properties": {
                        "timestamp": "2026-11-30T20:00:00+00:00",
                        "temperature": {"value": 9.4, "unitCode": "wmoUnit:degC"},
                    }
                }
            ]
        }

    def test_partial_failure_still_appends(self, tmp_path, monkeypatch, capsys):
        import polars as pl

        from grounded_weather_forecast.dataset import neighbor_obs

        monkeypatch.setattr(neighbor_obs, "nws_http_fetcher", self.payload)
        assert main(self.configure(tmp_path)) == 0
        output = capsys.readouterr().out
        assert "neighbor F0025 failed: page 1: OSError: timed out" in output
        assert "+1 new rows" in output
        stored = pl.read_parquet(tmp_path / "data" / neighbor_obs.NEIGHBOR_STORE)
        assert stored["stid"].to_list() == ["E9934"]

    def test_every_station_failing_is_a_failed_run(self, tmp_path, monkeypatch):
        from grounded_weather_forecast.dataset import neighbor_obs

        monkeypatch.setattr(neighbor_obs, "nws_http_fetcher", self.payload)
        assert main(self.configure(tmp_path, stations=('"F0025"',))) == 1

    @pytest.mark.parametrize("error_type", [IncompleteRead, BadStatusLine])
    def test_truncated_page_preserves_results_and_continues_polling(
        self, tmp_path, monkeypatch, capsys, error_type
    ):
        cursor = "https://api.weather.gov/fixture-page2"

        def fetch(url):
            if url == cursor:
                raise error_type(b"truncated")
            payload = self.payload(url)
            return (
                payload | {"pagination": {"next": cursor}}
                if "E9934" in url
                else payload
            )

        monkeypatch.setattr(neighbor_obs, "nws_http_fetcher", fetch)
        assert main(self.configure(tmp_path, stations=('"E9934"', '"KSBD"'))) == 0
        output = capsys.readouterr().out
        assert f"neighbor E9934 failed: page 2: {error_type.__name__}:" in output
        store = tmp_path / "data" / neighbor_obs.NEIGHBOR_STORE
        assert neighbor_obs.load_neighbor_obs(store)["stid"].to_list() == [
            "E9934",
            "KSBD",
        ]

    @pytest.mark.parametrize("write_fails", [False, True])
    def test_later_page_failure_keeps_rows_and_reports_both_errors(
        self, tmp_path, monkeypatch, capsys, write_fails
    ):
        from grounded_weather_forecast.dataset import neighbor_obs

        next_page = "https://api.weather.gov/fixture-page2"

        def fetch(url):
            if url == next_page:
                raise OSError("fixture page failed")
            return self.payload(url) | {"pagination": {"next": next_page}}

        def fail_write(*_args):
            raise OSError("fixture write failed")

        monkeypatch.setattr(neighbor_obs, "nws_http_fetcher", fetch)
        if write_fails:
            monkeypatch.setattr(neighbor_obs, "append_neighbor_obs", fail_write)
        assert main(self.configure(tmp_path, stations=('"E9934"',))) == int(write_fails)
        output = capsys.readouterr().out
        assert "neighbor E9934 failed: page 2: OSError: fixture page failed" in output
        if write_fails:
            assert "neighbor store write failed: fixture write failed" in output
        else:
            store = tmp_path / "data" / neighbor_obs.NEIGHBOR_STORE
            assert neighbor_obs.load_neighbor_obs(store)["stid"].to_list() == ["E9934"]

    def test_unconfigured_is_a_quiet_no_op(self, tmp_path, capsys):
        write_config(tmp_path)
        assert (
            main(["--config", str(tmp_path / "config.toml"), "ingest-neighbors"]) == 0
        )
        assert "no [neighbors].stations" in capsys.readouterr().out
