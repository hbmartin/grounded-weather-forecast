"""Realized-quality evaluation must not depend on a completed backtest."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from conftest import make_station_db, minute_series, write_config

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.reports import evidence
from grounded_weather_forecast.serve.history import HISTORY_SCHEMA
from grounded_weather_forecast.storage import pipeline_lock


def inputs(tmp_path, *, matched=6):
    config = write_config(
        tmp_path,
        extra_toml=f'[predict]\nhistory_path = "{tmp_path}/history.parquet"\n',
    )
    start = datetime(2026, 12, 1, 8, tzinfo=UTC)
    make_station_db(
        config.station.db_path,
        [
            (stamp.strftime("%Y-%m-%d %H:%M:%S.%f"), {"outTemp": 68.0 + index / 100})
            for index, stamp in enumerate(minute_series(start, 121))
        ],
    )
    rows = [
        {
            "issued_at": start + timedelta(minutes=index),
            "valid_time": start + timedelta(hours=1),
            "lead_hours": 1.0,
            "product": "hourly",
            "variable": "temp_c",
            "truth_semantics": "mean",
            "method_id": "equal_weight",
            "dataset_fingerprint": "served-dataset",
            "release_id": "active-release",
            "y_pred": 20.0,
        }
        for index in range(matched)
    ]
    # The later, unrealized forecast cannot count as a match or advance the
    # scored-issue clock just because a historical model score exists.
    rows.append(
        rows[0]
        | {
            "issued_at": start + timedelta(days=1),
            "valid_time": start + timedelta(days=2),
        }
    )
    pl.DataFrame(rows, schema=HISTORY_SCHEMA).write_parquet(config.predict.history_path)
    config.dataset.dir.mkdir(parents=True)
    return config, start


def test_entry_point_refreshes_attributed_quality_while_pipeline_is_locked(tmp_path):
    config, start = inputs(tmp_path)
    before = config.predict.history_path.read_bytes()
    with pipeline_lock(config.dataset.dir):
        result = subprocess.run(  # noqa: S603 -- fixed CLI argv and scratch fixture
            [
                sys.executable,
                "-m",
                "grounded_weather_forecast.cli",
                "--config",
                str(tmp_path / "config.toml"),
                "verify-served",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    assert "verified 1 served cohorts (6 matched forecasts)" in result.stdout
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    saved = pl.read_parquet(path)
    assert saved["release_id"].to_list() == ["active-release"]
    assert saved["dataset_fingerprint"].to_list() == ["served-dataset"]
    assert saved["latest_scored_issue_at"].to_list() == [start + timedelta(minutes=5)]
    assert saved["live_mae"].is_finite().all()
    assert saved["backtest_mae"].to_list() == [None]
    assert saved["mae_gap"].to_list() == [None]
    assert config.predict.history_path.read_bytes() == before
    assert not (config.dataset.dir / "scores").exists()
    assert not (config.artifacts_dir / "releases").exists()


def test_insufficient_matched_truth_remains_pending(tmp_path, capsys):
    config, _ = inputs(tmp_path, matched=4)
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 0
    assert "served verification pending" in capsys.readouterr().out
    assert not evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER).exists()


def test_corrupt_existing_quality_ledger_is_preserved_and_reported(tmp_path, capsys):
    config, _ = inputs(tmp_path)
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unreadable existing evidence")
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 1
    assert "served verification failed" in capsys.readouterr().err
    assert path.read_bytes() == b"unreadable existing evidence"


def test_quality_write_failure_is_not_reported_as_success(
    tmp_path, capsys, monkeypatch
):
    config, _ = inputs(tmp_path)

    def fail_write(*_args, **_kwargs):
        raise OSError("injected disk failure")

    monkeypatch.setattr(evidence, "atomic_write_parquet", fail_write)
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 1
    assert "injected disk failure" in capsys.readouterr().err
    assert not evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER).exists()


@pytest.mark.parametrize("missing", ["station", "history"])
def test_bad_input_is_an_actionable_cli_failure(tmp_path, capsys, missing):
    config, _ = inputs(tmp_path)
    path = (
        config.station.db_path if missing == "station" else config.predict.history_path
    )
    path.write_bytes(b"invalid input")
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 1
    assert "served verification failed" in capsys.readouterr().err
