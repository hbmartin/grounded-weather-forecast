"""Realized-quality evaluation must not depend on a completed backtest."""

import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace

import polars as pl
import pytest
from conftest import (
    make_station_db,
    minute_series,
    synthetic_hourly_matrix,
    write_config,
)
from polars.testing import assert_frame_equal

from grounded_weather_forecast import runs
from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.backtest.scores import scores_path, write_scores
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.dashboard.zones.quality_history import (
    _served_promise_panel,
)
from grounded_weather_forecast.reports import evidence
from grounded_weather_forecast.serve.history import HISTORY_SCHEMA
from grounded_weather_forecast.storage import locked_path, pipeline_lock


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
    assert "no cohort has five matched forecasts" in capsys.readouterr().out
    assert not evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER).exists()


def test_absent_history_identifies_the_configured_path(tmp_path, capsys):
    config, _ = inputs(tmp_path)
    history = config.predict.history_path
    history.unlink()
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 0
    assert (
        f"pending: waiting for served history at {history}" in capsys.readouterr().out
    )
    assert not evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER).exists()


@pytest.fixture
def report_inputs(tmp_path):
    config, start = inputs(tmp_path)
    history = config.predict.history_path
    pl.read_parquet(history).with_columns(
        pl.lit(100.0).alias("y_pred"), pl.lit("inst").alias("truth_semantics")
    ).write_parquet(history)
    backtest_config = replace(
        config, backtest=replace(config.backtest, initial_train_days=10, step_days=5)
    )
    scores = run_backtest(
        synthetic_hourly_matrix(days=25, biases={"alpha": 3.0}),
        BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=("equal_weight", "best_provider"),
        ),
        backtest_config,
    )
    write_scores(scores, scores_path(config.dataset.dir / "scores", "hourly", "live"))
    return config, start


@pytest.mark.parametrize("first", ["verify-served", "report"])
def test_report_and_verify_share_the_first_daily_sample(
    tmp_path, report_inputs, capsys, monkeypatch, first
):
    config, start = report_inputs
    monkeypatch.setattr(
        evidence,
        "record_served_quality",
        partial(evidence.record_served_quality, now=start + timedelta(days=2)),
    )
    history = config.predict.history_path
    argv = ["--config", str(tmp_path / "config.toml")]
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    assert main([*argv, first]) == 0
    original = pl.read_parquet(ledger)
    assert original["n"].to_list() == [6]
    assert original["backtest_mae"].is_null().item() is (first == "verify-served")

    saved_history = pl.read_parquet(history)
    more = saved_history.head(1).with_columns(
        pl.lit(start + timedelta(minutes=6)).alias("issued_at"),
        pl.lit(20.0).alias("y_pred"),
    )
    pl.concat([saved_history, more]).write_parquet(history)
    second = "report" if first == "verify-served" else "verify-served"
    assert main([*argv, second]) == 0
    completed = pl.read_parquet(ledger)
    fields = ["backtest_mae", "mae_gap"]
    assert_frame_equal(completed.drop(fields), original.drop(fields))
    assert completed["backtest_mae"].is_finite().item()
    assert completed["mae_gap"].item() == pytest.approx(
        completed["live_mae"].item() - completed["backtest_mae"].item()
    )
    panel = _served_promise_panel(
        SimpleNamespace(config=config, evidence_history={"served_quality": completed})
    )
    assert panel.status == "red"

    capsys.readouterr()
    previous_bytes = ledger.read_bytes()
    assert main([*argv, "verify-served"]) == 0
    assert "7 matched forecasts), added 0 new cohorts" in capsys.readouterr().out
    assert ledger.read_bytes() == previous_bytes


def test_new_comparison_keeps_completed_and_nonmatching_cohorts(tmp_path):
    config, _ = inputs(tmp_path)
    now = datetime(2026, 12, 3, 15, tzinfo=UTC)
    served = pl.DataFrame(
        {
            "product": ["hourly", "hourly"],
            "variable": ["temp_c", "temp_c"],
            "truth_semantics": ["inst", "inst"],
            "lead_bucket": ["1-3h", "1-3h"],
            "method_id": ["equal_weight", "equal_weight"],
            "dataset_fingerprint": ["served-dataset", "served-dataset"],
            "release_id": [None, "other"],
            "n": [6, 7],
            "live_mae": [3.0, 4.0],
            "live_rmse": [3.0, 4.0],
            "live_bias": [3.0, 4.0],
        }
    )
    assert (
        evidence.record_served_quality(config, served, now=now - timedelta(days=1)) == 2
    )
    assert evidence.record_served_quality(config, served, now=now) == 2
    later = served.head(1).with_columns(
        pl.lit(12).alias("n"),
        pl.lit(15.0).alias("live_mae"),
        pl.lit(1.0).alias("backtest_mae"),
        pl.lit(14.0).alias("mae_gap"),
    )
    assert evidence.record_served_quality(config, later, now=now) == 0
    different_comparison = later.with_columns(pl.lit(8.0).alias("backtest_mae"))
    assert evidence.record_served_quality(config, different_comparison, now=now) == 0
    saved = pl.read_parquet(
        evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    )
    assert saved.select("n", "live_mae", "backtest_mae", "mae_gap").rows() == [
        (6, 3.0, None, None),
        (7, 4.0, None, None),
        (6, 3.0, 1.0, 2.0),
        (7, 4.0, None, None),
    ]


def test_corrupt_existing_quality_ledger_is_preserved_and_reported(tmp_path, capsys):
    config, _ = inputs(tmp_path)
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unreadable existing evidence")
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 1
    assert "served verification failed" in capsys.readouterr().err
    assert path.read_bytes() == b"unreadable existing evidence"


def test_report_preserves_corrupt_served_quality_and_writes_outputs(
    tmp_path, report_inputs, capsys
):
    config, _ = report_inputs
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    path.parent.mkdir(parents=True)
    original = b"unreadable existing evidence"
    path.write_bytes(original)

    assert main(["--config", str(tmp_path / "config.toml"), "report"]) == 0
    assert f"could not record served quality in {path}" in capsys.readouterr().err
    assert path.read_bytes() == original
    assert (config.reports_dir / "dashboard.html").is_file()
    (report,) = config.reports_dir.glob("leaderboard_hourly_live*.md")
    assert "Self-verification (served vs realized)" in report.read_text()


def test_quality_ledger_contention_is_retryable(tmp_path, capsys, monkeypatch):
    config, _ = inputs(tmp_path)
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    monkeypatch.setattr(evidence, "_LOCK_TIMEOUT_SECONDS", 0)
    with locked_path(ledger):
        assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 75
    assert "served verification busy" in capsys.readouterr().err
    assert not ledger.exists()
    invocations = pl.read_parquet(runs.runs_path(config))
    assert invocations.filter(pl.col("command") == "verify-served")[
        "exit_code"
    ].to_list() == [75]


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


@pytest.mark.parametrize("corrupt", ["station", "history"])
def test_bad_input_is_an_actionable_cli_failure(tmp_path, capsys, corrupt):
    config, _ = inputs(tmp_path)
    path = (
        config.station.db_path if corrupt == "station" else config.predict.history_path
    )
    path.write_bytes(b"invalid input")
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 1
    assert "served verification failed" in capsys.readouterr().err
