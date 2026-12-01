"""End-to-end CLI flow on synthesized fixture databases:
build-dataset -> backtest -> report."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import make_forecast_db, make_station_db, utc, write_config

from grounded_weather_forecast.cli import main

DAYS = 15
START = utc(2026, 2, 1)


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
        assert "Per-slice winners" in text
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

    @pytest.mark.parametrize("corrupt", [False, True])
    def test_replaced_scores_force_a_run(self, e2e_config, capsys, corrupt):
        from grounded_weather_forecast.backtest.skip import read_record
        from grounded_weather_forecast.config import load_config

        command = ["--config", str(e2e_config / "config.toml")]
        config = load_config(e2e_config / "config.toml")
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        record = read_record(config)
        assert record is not None
        scores_dir = config.dataset.dir / "scores"
        original = scores_dir / record.scores[0].filename
        if corrupt:
            original.write_bytes(b"not parquet")
        else:
            pl.read_parquet(original).with_columns(
                (pl.col("y_pred") + 1).alias("y_pred")
            ).write_parquet(original)
        capsys.readouterr()
        assert self.run(e2e_config) == 0
        output = capsys.readouterr().out
        assert "score rows" in output
        if corrupt:
            assert "quarantined corrupt score file" in output
            assert not original.exists()
            archived = next((scores_dir / "quarantine").glob(f"*/{original.name}"))
            assert archived.read_bytes() == b"not parquet"
            assert archived.with_suffix(".receipt.json").exists()
        else:
            assert original.is_file()
        assert main([*command, "report"]) == 0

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
        issue = START + timedelta(days=DAYS + 1, hours=12)
        with (
            closing(sqlite3.connect(e2e_config / "fx.sqlite")) as connection,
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
        assert main([*command, "build-dataset"]) == 0
        assert self.run(e2e_config) == 0
        assert "backtest skipped" in capsys.readouterr().out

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
