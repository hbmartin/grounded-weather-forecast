"""Realized-quality evaluation must not depend on a completed backtest."""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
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

from grounded_weather_forecast import cli, runs
from grounded_weather_forecast.backtest import scores as score_io
from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.backtest.scores import scores_path, write_scores
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.config import PublicationArchiveConfig
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.dashboard.context import DashboardContext
from grounded_weather_forecast.dashboard.zones.quality_history import (
    _served_promise_panel,
)
from grounded_weather_forecast.evaluation import ModelRelease, config_fingerprint
from grounded_weather_forecast.reports import (
    evidence,
    recalibration,
    score_quantiles,
    verification,
)
from grounded_weather_forecast.reports.served_comparison import (
    BACKTEST_PROVENANCE,
    ComparisonFault,
    ServedComparisonCatalog,
)
from grounded_weather_forecast.serve.evidence import evaluation_contexts
from grounded_weather_forecast.serve.history import HISTORY_SCHEMA
from grounded_weather_forecast.serve.publications import (
    PublicationIndex,
    PublicationScan,
)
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


def test_verify_served_scores_published_bands_and_writes_the_report(
    tmp_path, capsys, monkeypatch
):
    config, start = inputs(tmp_path)
    verify = cli._cmd_verify_served
    monkeypatch.setattr(
        cli,
        "_cmd_verify_served",
        lambda config: verify(config, now=start + timedelta(days=2)),
    )
    history = config.predict.history_path
    pl.read_parquet(history).with_columns(
        pl.lit(json.dumps({"0.05": 19.0, "0.95": 21.0})).alias("quantiles_json")
    ).write_parquet(history)
    assert main(["--config", str(tmp_path / "config.toml"), "verify-served"]) == 0
    out = capsys.readouterr().out
    assert "served 90% band hourly temp_c (mean): 100.0% inside" in out
    assert "1 days, 1 valid times, 6 pairs (thin)" in out
    report = config.reports_dir / "served_intervals.md"
    assert f"wrote {report}" in out
    assert "# Served 90% interval calibration" in report.read_text()
    saved = pl.read_parquet(
        evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    )
    assert saved["n_interval"].to_list() == [6]
    assert saved["n_interval_valid_times"].to_list() == [1]
    assert saved["n_interval_valid_days"].to_list() == [1]
    assert saved["coverage90"].to_list() == [1.0]
    assert saved["n_valid_times"].to_list() == [1]
    assert saved["n_valid_days"].to_list() == [1]


@pytest.mark.parametrize("failure", ["index", "archive"])
def test_public_archive_problems_are_reported_and_local_verification_completes(
    tmp_path, capsys, monkeypatch, failure
):
    config, start = inputs(tmp_path)
    archive = PublicationArchiveConfig(tmp_path / "archive", "origin", "data")

    def scan(index, now, *, rebuild):
        assert (
            index.config == archive and now == start + timedelta(days=2) and not rebuild
        )
        if failure == "archive":
            raise OSError("archive unreadable")
        return PublicationScan(archive, rejected=("stray.json: invalid",))

    monkeypatch.setattr(PublicationIndex, "scan", scan)
    monkeypatch.setattr(PublicationIndex, "save", lambda *_: "read-only")
    configured = replace(config, publication_archive=archive)
    assert cli._cmd_verify_served(configured, now=start + timedelta(days=2)) == 0
    captured = capsys.readouterr()
    assert "confirmed Open Sun interval coverage pending" in captured.out
    match failure:
        case "index":
            assert "public forecast evidence skipped: stray.json: invalid" in (
                captured.err
            )
            assert "public forecast index not updated: read-only" in captured.err
        case "archive":
            assert "public forecast evidence skipped: archive unreadable" in (
                captured.err
            )
            assert "index not updated" not in captured.err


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
        pl.lit(100.0).alias("y_pred"),
        pl.lit("inst").alias("truth_semantics"),
        pl.lit(None, dtype=pl.String()).alias("release_id"),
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
    scores = scores.with_columns(
        pl.lit(config_fingerprint(config)).alias("config_fingerprint"),
        pl.lit("served-dataset").alias("dataset_fingerprint"),
        pl.lit(start + timedelta(days=1)).alias("evaluation_created_at"),
    )
    write_scores(scores, scores_path(config.dataset.dir / "scores", "hourly", "live"))
    return config, start


def set_quality_clock(monkeypatch, now):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now().astimezone(tz)

    monkeypatch.setattr(cli, "datetime", Clock)
    monkeypatch.setattr(evidence, "datetime", Clock)


def add_evaluation(config, scores, created_at, ident, window, mae):
    frame = scores.with_columns(
        pl.lit(ident).alias("evaluation_id"),
        pl.lit(created_at).alias("evaluation_created_at"),
        pl.lit(window).alias("window"),
        (pl.col("y_true") + mae).alias("y_pred"),
    )
    write_scores(
        frame,
        scores_path(config.dataset.dir / "scores", "hourly", "live", window, ident),
    )
    return frame


@pytest.mark.parametrize("first", ["verify-served", "report"])
def test_report_and_verify_share_the_first_daily_sample(
    tmp_path, report_inputs, capsys, monkeypatch, first
):
    config, start = report_inputs
    set_quality_clock(monkeypatch, lambda: start + timedelta(days=2))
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
    fields = ["backtest_mae", "mae_gap", *BACKTEST_PROVENANCE.names()]
    assert_frame_equal(completed.drop(fields), original.drop(fields))
    assert completed["backtest_mae"].is_finite().item()
    assert completed["backtest_evaluation_id"].item()
    assert completed["mae_gap"].item() == pytest.approx(
        completed["live_mae"].item() - completed["backtest_mae"].item()
    )
    context = DashboardContext(
        config, start, evidence_history={"served_quality": completed}
    )
    panel = _served_promise_panel(context)
    warned = _served_promise_panel(
        replace(
            context,
            served_comparison_failures=(
                ComparisonFault("hourly", "scores_bad.parquet", "unreadable"),
            ),
        )
    )
    assert panel.status == "red"
    assert warned.status == "red"
    assert warned.chart == panel.chart
    assert "scores_bad.parquet" in warned.intro

    capsys.readouterr()
    previous_bytes = ledger.read_bytes()
    assert main([*argv, "verify-served"]) == 0
    assert "7 matched forecasts), added 0 new cohorts" in capsys.readouterr().out
    assert ledger.read_bytes() == previous_bytes


def test_new_comparison_keeps_completed_and_nonmatching_cohorts(tmp_path, monkeypatch):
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
        pl.lit("evaluation-1").alias("backtest_evaluation_id"),
        pl.lit(now).alias("backtest_evaluation_created_at"),
        pl.lit("score-dataset").alias("backtest_dataset_fingerprint"),
        pl.lit("score-config").alias("backtest_config_fingerprint"),
        pl.lit("score-code").alias("backtest_code_version"),
    )
    with monkeypatch.context() as patch:
        patch.setattr(evidence, "code_identity", lambda: "new-recorder-build")
        assert evidence.record_served_quality(config, later, now=now) == 0
    different_config = replace(config, backtest=replace(config.backtest, step_days=8))
    assert evidence.record_served_quality(different_config, later, now=now) == 0
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    assert pl.read_parquet(ledger)["backtest_mae"].is_null().all()
    assert evidence.record_served_quality(config, later, now=now) == 0
    different_comparison = later.with_columns(
        pl.lit(8.0).alias("backtest_mae"),
        pl.lit("evaluation-2").alias("backtest_evaluation_id"),
    )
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
    assert saved["backtest_evaluation_id"].to_list() == [
        None,
        None,
        "evaluation-1",
        None,
    ]


def test_report_selects_newest_compatible_board_even_after_midnight(
    tmp_path, report_inputs, monkeypatch
):
    config, start = report_inputs
    midnight = (start + timedelta(days=2)).replace(hour=0)
    clock = [midnight - timedelta(seconds=1)]
    set_quality_clock(monkeypatch, lambda: clock[0])
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    add_evaluation(
        config, scores, midnight - timedelta(days=2), "f" * 16, "expanding", 10.0
    )
    add_evaluation(
        config, scores, midnight - timedelta(days=1), "0" * 16, "rolling", 1.0
    )
    for column, value, ident in (
        ("dataset_fingerprint", "other-dataset", "1" * 16),
        ("config_fingerprint", "other-config", "2" * 16),
        ("code_version", "other-code", "3" * 16),
    ):
        add_evaluation(
            config,
            scores.with_columns(pl.lit(value).alias(column)),
            midnight - timedelta(hours=2),
            ident,
            "rolling",
            20.0,
        )
    argv = ["--config", str(tmp_path / "config.toml")]
    assert main([*argv, "verify-served"]) == 0
    verify_calls = []
    verify = verification.verify_history
    read = score_io.load_scores

    def load(path, **kwargs):
        clock[0] = midnight + timedelta(seconds=1)
        return read(path, **kwargs)

    def counted_verify(*args, **kwargs):
        verify_calls.append(1)
        return verify(*args, **kwargs)

    monkeypatch.setattr(score_io, "load_scores", load)
    monkeypatch.setattr(verification, "verify_history", counted_verify)
    assert main([*argv, "report"]) == 0
    assert len(verify_calls) == 1
    saved = pl.read_parquet(
        evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    )
    assert saved.select(
        "as_of_date", "backtest_evaluation_id", "backtest_mae"
    ).rows() == [
        ((midnight - timedelta(days=1)).date(), "0" * 16, 1.0),
    ]


def test_report_skips_a_product_with_failed_aggregation_and_keeps_outputs(
    tmp_path, report_inputs, monkeypatch, capsys
):
    config, start = report_inputs
    now = start + timedelta(days=3)
    set_quality_clock(monkeypatch, lambda: now)
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    add_evaluation(
        config, scores, start + timedelta(days=1), "a" * 16, "expanding", 4.0
    )
    broken = scores_path(directory, "hourly", "live", "rolling", "b" * 16)
    write_scores(
        scores.with_columns(
            pl.lit(42).alias("evaluation_id"),
            pl.lit(start + timedelta(days=2)).alias("evaluation_created_at"),
        ),
        broken,
    )
    daily_slice = {
        "product": "daily",
        "variable": "temp_max_c",
        "lead_bucket": "D1",
    }
    daily_id = "c" * 16
    write_scores(
        scores.filter(pl.col("lead_bucket") == "1-3h").with_columns(
            *(pl.lit(value).alias(name) for name, value in daily_slice.items()),
            pl.lit(daily_id).alias("evaluation_id"),
            (pl.col("y_true") + 2.0).alias("y_pred"),
        ),
        scores_path(directory, "daily", "live", "expanding", daily_id),
    )
    hourly = cli._report_verified_history(config)
    assert hourly is not None
    assert hourly.height > 0
    daily = hourly.with_columns(
        pl.lit(value).alias(name) for name, value in daily_slice.items()
    )
    monkeypatch.setattr(
        cli, "_report_verified_history", lambda _: pl.concat([hourly, daily])
    )
    assert main(["--config", str(tmp_path / "config.toml"), "report"]) == 0
    output = capsys.readouterr()
    assert f"served-quality comparison skipped for {broken}" in output.err
    dashboard = (config.reports_dir / "dashboard.html").read_text()
    assert (
        f"Comparisons paused this run. hourly (dataset/scores/{broken.name})"
        in dashboard
    )
    assert len(list(config.reports_dir.glob("leaderboard_*_live*.md"))) == 3
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    assert pl.read_parquet(ledger).sort("product").select(
        "product", "n", "backtest_evaluation_id", "backtest_mae"
    ).rows() == [("daily", 6, daily_id, 2.0), ("hourly", 6, None, None)]


@pytest.fixture
def nested_score_json(monkeypatch):
    payload = "[" * 200 + "1" + "]" * 200

    def loads(value):
        if value == payload:
            raise RecursionError("nested score payload")
        return json.loads(value)

    monkeypatch.setattr(score_quantiles, "json", SimpleNamespace(loads=loads))
    return payload


@pytest.mark.parametrize("fault", ["type-error", "nested-json"])
def test_report_recalibration_failure_keeps_point_evidence(
    tmp_path, report_inputs, monkeypatch, capsys, nested_score_json, fault
):
    config, start = report_inputs
    set_quality_clock(monkeypatch, lambda: start + timedelta(days=3))
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    reference = scores.filter(pl.col("method_id") == "equal_weight")
    evaluation_id = "a" * 16
    evaluation = add_evaluation(
        config,
        pl.concat(
            [
                scores,
                reference.with_columns(
                    pl.lit("damped_grounded_equal_weight").alias("method_id")
                ),
                reference.with_columns(pl.lit("challenger").alias("method_id")),
            ]
        ),
        start + timedelta(days=2),
        evaluation_id,
        "expanding",
        2.0,
    )
    path = scores_path(directory, "hourly", "live", "expanding", evaluation_id)
    evaluation = evaluation.with_columns(
        pl.when(pl.col("method_id") == "challenger")
        .then(pl.col("y_true") + 0.5)
        .otherwise(pl.col("y_pred"))
        .alias("y_pred")
    )
    message = "injected A/B failure"
    if fault == "nested-json":
        # This old row has no point prediction, so only the A/B reads its grid.
        older_than_recent = evaluation["valid_time"].min() - timedelta(days=30)
        evaluation = pl.concat(
            [
                evaluation,
                evaluation.head(1).with_columns(
                    pl.lit(older_than_recent).alias("valid_time"),
                    pl.lit(None, dtype=pl.Float64).alias("y_pred"),
                    pl.lit("[0.5]").alias("quantile_levels_json"),
                    pl.lit(nested_score_json).alias("quantiles_json"),
                ),
            ]
        )
        message = "invalid JSON in quantiles_json: nested score payload"
    else:

        def fail(_scores):
            raise TypeError(message)

        monkeypatch.setattr(recalibration, "recalibration_report", fail)

    write_scores(evaluation, path)
    argv = ["--config", str(tmp_path / "config.toml")]
    assert main([*argv, "verify-served"]) == 0
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    assert pl.read_parquet(ledger)["backtest_mae"].to_list() == [None]
    assert main([*argv, "report"]) == 1
    stderr = capsys.readouterr().err
    assert f"recalibration failed for {path.name}: {message}" in stderr
    assert "invalid score board" not in stderr

    dashboard = (config.reports_dir / "dashboard.html").read_text()
    h4 = dashboard.split('id="panel-h4"', maxsplit=1)[1].split(
        "</section>", maxsplit=1
    )[0]
    assert f"Recalibration A/B failed this run: dataset/scores/{path.name}." in h4
    assert str(directory) not in h4
    assert "Comparisons paused this run." not in dashboard
    assert "Leaderboard — hourly_live_expanding_" in dashboard
    markdown = (
        config.reports_dir / f"leaderboard_hourly_live_expanding_{evaluation_id}.md"
    ).read_text()
    assert "Per-slice leaderboard" in markdown
    assert "Promotion rule comparison" in markdown
    assert "Quantile recalibration" not in markdown
    store = config.artifacts_dir / "eprocess" / "hourly_live.json"
    assert any(
        entry["t"] > 0 for entry in json.loads(store.read_text())["entries"].values()
    )
    assert evidence.ledger_path(config, evidence.EPROCESS_WEALTH_LEDGER).is_file()
    verdicts = pl.read_parquet(evidence.ledger_path(config, evidence.VERDICTS_LEDGER))
    assert "gate_agree_rate" in verdicts["name"]
    assert not verdicts["name"].str.starts_with("recalib_").any()
    assert pl.read_parquet(ledger).select(
        "n", "backtest_evaluation_id", "backtest_mae"
    ).rows() == [(6, evaluation_id, 2.0)]


@pytest.mark.parametrize("obsolete", [False, True])
def test_only_current_evidence_advances_eprocess_wealth(
    tmp_path, report_inputs, monkeypatch, obsolete
):
    """2026-12-16 review: report banked 3,168 bets into an empty store from a
    live board stamped with an obsolete evaluation identity."""
    config, start = report_inputs
    set_quality_clock(monkeypatch, lambda: start + timedelta(days=3))
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    reference = scores.filter(pl.col("method_id") == "equal_weight")
    board = pl.concat(
        [
            scores,
            reference.with_columns(
                pl.lit("damped_grounded_equal_weight").alias("method_id")
            ),
            reference.with_columns(pl.lit("challenger").alias("method_id")),
        ]
    )
    evaluation = add_evaluation(
        config, board, start + timedelta(days=2), "a" * 16, "expanding", 2.0
    ).with_columns(
        pl.when(pl.col("method_id") == "challenger")
        .then(pl.col("y_true") + 0.5)
        .otherwise(pl.col("y_pred"))
        .alias("y_pred")
    )
    if obsolete:
        evaluation = evaluation.with_columns(
            pl.lit("0.0.0+000000000000").alias("code_version")
        )
    write_scores(
        evaluation,
        scores_path(directory, "hourly", "live", "expanding", "a" * 16),
    )

    assert main(["--config", str(tmp_path / "config.toml"), "report"]) == 0

    store = config.artifacts_dir / "eprocess" / "hourly_live.json"
    entries = json.loads(store.read_text())["entries"] if store.exists() else {}
    assert any(entry["t"] > 0 for entry in entries.values()) is not obsolete
    wealth = evidence.ledger_path(config, evidence.EPROCESS_WEALTH_LEDGER)
    assert wealth.is_file() is not obsolete
    # The obsolete board is still compared and reported.
    assert (
        config.reports_dir / f"leaderboard_hourly_live_expanding_{'a' * 16}.md"
    ).is_file()


@pytest.mark.parametrize(
    ("fault", "first_status", "paused"),
    [
        ("corrupt", 1, True),
        ("vanished", 0, True),
        ("dataset_fingerprint", 0, True),
        ("evaluation_created_at", 0, True),
        ("evaluation_id", 0, True),
        ("y_true", 1, True),
        ("legacy", 0, False),
        ("empty", 0, False),
        ("synthetic", 1, False),
        ("invalid-json", 1, True),
        ("nested-json", 1, True),
        ("oversized-json-number", 1, True),
        ("null-levels", 1, True),
        ("short-grid", 1, True),
        ("null-lead", 1, True),
        ("nan-lead", 1, True),
        ("infinite-lead", 1, True),
        ("text-prediction", 1, True),
        ("nan-prediction", 1, True),
        ("positive-infinite-prediction", 1, True),
        ("negative-infinite-prediction", 1, True),
    ],
)
def test_report_only_completes_comparison_once_live_scores_are_available(
    tmp_path,
    report_inputs,
    monkeypatch,
    capsys,
    nested_score_json,
    fault,
    first_status,
    paused,
):
    config, start = report_inputs
    set_quality_clock(monkeypatch, lambda: start + timedelta(days=3))
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    older_id, newer_id = "a" * 16, "b" * 16
    bad_prediction = {
        "nan-prediction": float("nan"),
        "positive-infinite-prediction": float("inf"),
        "negative-infinite-prediction": float("-inf"),
    }
    older_window, newer_window = (
        ("rolling", "expanding")
        if fault in bad_prediction
        else ("expanding", "rolling")
    )
    add_evaluation(
        config, scores, start + timedelta(days=1), older_id, older_window, 4.0
    )
    latest = add_evaluation(
        config, scores, start + timedelta(days=2), newer_id, newer_window, 1.0
    )
    path = scores_path(directory, "hourly", "live", newer_window, newer_id)
    malformed = {
        "invalid-json": ("[0.1,0.5,0.9]", "{"),
        "nested-json": ("[0.5]", nested_score_json),
        "oversized-json-number": ("[0.1,0.5,0.9]", f"[{'9' * 5000},1,2]"),
        "null-levels": ("null", "[0,1,2]"),
        "short-grid": ("[0.1,0.5,0.9]", "[0]"),
    }
    bad_lead = {
        "null-lead": None,
        "nan-lead": float("nan"),
        "infinite-lead": float("inf"),
    }
    if fault == "synthetic":
        path.unlink()
        scores_path(directory, "hourly", "synthetic", "rolling", newer_id).write_bytes(
            b"broken"
        )
    elif fault == "corrupt":
        path.write_bytes(b"broken")
    elif fault == "vanished":
        loader = score_io.load_scores

        def vanish(candidate, **kwargs):
            if candidate == path:
                candidate.unlink()
            return loader(candidate, **kwargs)

        monkeypatch.setattr(score_io, "load_scores", vanish)
    elif fault == "empty":
        latest.clear().drop("dataset_fingerprint").write_parquet(path)
    elif fault == "legacy":
        path.unlink()
        latest.drop("evaluation_id").write_parquet(
            scores_path(directory, "hourly", "live", "rolling")
        )
    elif fault in malformed:
        levels, grid = malformed[fault]
        latest.with_columns(
            pl.lit(levels).alias("quantile_levels_json"),
            pl.lit(grid).alias("quantiles_json"),
        ).write_parquet(path)
    elif fault in bad_lead:
        latest.with_columns(
            pl.lit(bad_lead[fault], dtype=pl.Float64).alias("lead_hours")
        ).write_parquet(path)
    elif fault == "text-prediction":
        latest.with_columns(pl.col("y_pred").cast(pl.String)).write_parquet(path)
    elif fault in bad_prediction:
        latest.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit(bad_prediction[fault]))
            .otherwise(pl.col("y_pred"))
            .alias("y_pred")
        ).write_parquet(path)
    else:
        latest.drop(fault).write_parquet(path)
    argv = ["--config", str(tmp_path / "config.toml"), "report"]
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    dashboard = config.reports_dir / "dashboard.html"
    fields = ("backtest_evaluation_id", "backtest_mae")
    assert main(argv) == first_status
    initial = pl.read_parquet(ledger)
    assert initial["n"].to_list() == [6]
    assert initial.select(*fields).rows() == (
        [(None, None)] if paused else [(older_id, 4.0)]
    )
    rendered = dashboard.read_text()
    assert (
        f"Comparisons paused this run. hourly (dataset/scores/{path.name})" in rendered
    ) is paused
    if fault == "legacy":
        assert (config.reports_dir / "leaderboard_hourly_live_rolling.md").is_file()
    if (
        fault in malformed
        or fault in bad_lead
        or fault in bad_prediction
        or fault == "text-prediction"
    ):
        h3 = rendered.split('id="panel-h3"', maxsplit=1)[1].split(
            "</section>", maxsplit=1
        )[0]
        assert "invalid score board" in h3
        assert str(directory) not in h3
        assert (
            f"Invalid score boards skipped this run: dataset/scores/{path.name}"
            in rendered
        )
        assert (
            config.reports_dir / f"leaderboard_hourly_live_{older_window}_{older_id}.md"
        ).is_file()
        assert (
            "In score paths, dataset/ denotes the configured dataset root ([dataset].dir)."
            in rendered
        )
        stderr = capsys.readouterr().err
        if fault in bad_lead:
            assert "invalid score board: lead_hours must be finite" in stderr
        if fault == "text-prediction":
            assert "invalid score board: y_pred must be numeric or null" in stderr
        if fault in bad_prediction:
            assert "invalid score board: y_pred must be finite or null" in stderr
            latest = latest.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(None)
                .otherwise(pl.col("y_pred"))
                .alias("y_pred")
            )
    if paused:
        if fault == "vanished":
            monkeypatch.setattr(score_io, "load_scores", loader)
        latest.write_parquet(path)
        assert main(argv) == 0
        assert pl.read_parquet(ledger).select(*fields).rows() == [(newer_id, 1.0)]
        assert "Comparisons paused this run." not in dashboard.read_text()


def test_failed_aggregation_leaves_no_partial_evaluation(report_inputs, monkeypatch):
    config, start = report_inputs
    now = start + timedelta(days=3)
    scores = pl.read_parquet(
        scores_path(config.dataset.dir / "scores", "hourly", "live")
    )
    older_id, newer_id = "a" * 16, "b" * 16
    previous = add_evaluation(config, scores, start, older_id, "expanding", 4.0)
    next_scores = add_evaluation(
        config, scores, start + timedelta(days=1), newer_id, "rolling", 2.0
    )
    served = cli._report_verified_history(config)
    assert served is not None
    assert served.height > 0
    catalog = ServedComparisonCatalog()
    catalog.add_live_scores("hourly", previous)
    group_by = pl.DataFrame.group_by

    def fail_on_slice_aggregation(frame, *by, **kwargs):
        if by == ("evaluation_id", "variable", "semantics", "lead_bucket", "method_id"):
            raise pl.exceptions.ComputeError("fixture aggregation failure")
        return group_by(frame, *by, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pl.DataFrame, "group_by", fail_on_slice_aggregation)
        with pytest.raises(pl.exceptions.ComputeError, match="fixture aggregation"):
            catalog.add_live_scores("hourly", next_scores)
    fields = ("backtest_evaluation_id", "backtest_mae")
    assert catalog.compare(config, served, now).select(*fields).rows() == [
        (older_id, 4.0)
    ]
    catalog.add_live_scores("hourly", next_scores)
    assert catalog.compare(config, served, now).select(*fields).rows() == [
        (newer_id, 2.0)
    ]


@pytest.mark.parametrize(
    ("selection_changes", "missing_context", "expected_mae"),
    [
        pytest.param({}, None, 4.0, id="inline"),
        pytest.param({"dataset_fingerprint": None}, None, 4.0, id="dataset-fallback"),
        pytest.param({"code_version": None}, None, 4.0, id="code-fallback"),
        pytest.param({"truth_semantics": None}, None, 4.0, id="semantics-fallback"),
        pytest.param(
            {"dataset_fingerprint": "different"}, None, None, id="dataset-conflict"
        ),
        pytest.param({"code_version": "different"}, None, None, id="code-conflict"),
        pytest.param({"truth_semantics": "mean"}, None, None, id="semantics-conflict"),
        pytest.param(
            {"dataset_fingerprint": None},
            "evaluation_created_at",
            None,
            id="missing-clock",
        ),
        pytest.param(
            {"dataset_fingerprint": None},
            "dataset_fingerprint",
            None,
            id="missing-context-dataset",
        ),
    ],
)
def test_released_cohort_requires_its_own_evaluation_and_exact_slice(
    tmp_path,
    report_inputs,
    monkeypatch,
    selection_changes,
    missing_context,
    expected_mae,
):
    config, start = report_inputs
    now = start + timedelta(days=3)
    set_quality_clock(monkeypatch, lambda: now)
    directory = config.dataset.dir / "scores"
    template = scores_path(directory, "hourly", "live")
    scores = pl.read_parquet(template)
    template.unlink()
    evaluation_id = "a" * 16
    created_at = start + timedelta(days=1)
    named = add_evaluation(config, scores, created_at, evaluation_id, "expanding", 4.0)
    add_evaluation(config, scores, start + timedelta(days=2), "b" * 16, "rolling", 1.0)
    config_id = config_fingerprint(config)
    selection = {
        "evaluation_id": evaluation_id,
        "method_id": "equal_weight",
        "truth_semantics": "inst",
        "code_version": named["code_version"][0],
        "dataset_fingerprint": "served-dataset",
        "mae": 400.0,
    }
    for name, value in selection_changes.items():
        if value is None:
            del selection[name]
        else:
            selection[name] = value
    contexts = evaluation_contexts((named,))
    if missing_context is not None:
        del contexts[0][missing_context]
    release = ModelRelease.create(
        dataset="release-dataset"
        if selection_changes == {"dataset_fingerprint": None}
        and missing_context is None
        else "served-dataset",
        configuration=config_id,
        evaluation_ids=(evaluation_id,),
        evaluation_contexts=contexts,
        training_cutoff=created_at,
        promoted_at=created_at,
        selections={"hourly.temp_c.1-3h": selection},
    )
    release.write(config.artifacts_dir / "releases")
    history = config.predict.history_path
    rows = pl.read_parquet(history).with_columns(
        pl.lit(release.release_id).alias("release_id")
    )
    rows.write_parquet(history)
    argv = ["--config", str(tmp_path / "config.toml"), "report"]
    ledger = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    assert main(argv) == 0
    assert pl.read_parquet(ledger).select(
        "backtest_evaluation_id", "backtest_mae"
    ).rows() == [
        (evaluation_id if expected_mae is not None else None, expected_mae),
    ]
    if selection_changes:
        return
    ledger.unlink()
    named.filter(pl.col("lead_bucket") != "1-3h").write_parquet(
        scores_path(directory, "hourly", "live", "expanding", evaluation_id)
    )
    assert main(argv) == 0
    assert pl.read_parquet(ledger)["backtest_mae"].is_null().item()


def test_legacy_comparison_is_preserved_but_excluded_from_h3(
    tmp_path, report_inputs, monkeypatch
):
    config, start = report_inputs
    now = start + timedelta(days=2)
    set_quality_clock(monkeypatch, lambda: now)
    argv = ["--config", str(tmp_path / "config.toml")]
    assert main([*argv, "verify-served"]) == 0
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    legacy = (
        pl.read_parquet(path)
        .drop(BACKTEST_PROVENANCE.names())
        .with_columns(
            pl.lit(99.0).alias("backtest_mae"), pl.lit(-19.0).alias("mae_gap")
        )
    )
    legacy.write_parquet(path)
    before = path.read_bytes()
    assert main([*argv, "report"]) == 0
    assert path.read_bytes() == before
    panel = _served_promise_panel(
        DashboardContext(
            config=config,
            now=start,
            evidence_history={
                "served_quality": evidence.load_ledger(
                    path, evidence.SERVED_QUALITY_SCHEMA
                ),
            },
        )
    )
    assert panel.status == "info"
    assert panel.chart is None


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
    config, start = report_inputs
    directory = config.dataset.dir / "scores"
    scores = pl.read_parquet(scores_path(directory, "hourly", "live"))
    add_evaluation(config, scores, start + timedelta(days=1), "9" * 16, "rolling", 5.0)
    path = evidence.ledger_path(config, evidence.SERVED_QUALITY_LEDGER)
    path.parent.mkdir(parents=True)
    original = b"unreadable existing evidence"
    path.write_bytes(original)

    assert main(["--config", str(tmp_path / "config.toml"), "report"]) == 0
    assert (
        capsys.readouterr().err.count(f"could not record served quality in {path}") == 1
    )
    assert path.read_bytes() == original
    assert (config.reports_dir / "dashboard.html").is_file()
    reports = list(config.reports_dir.glob("leaderboard_hourly_live*.md"))
    assert len(reports) == 2
    assert all(
        "Self-verification (served vs realized)" in report.read_text()
        for report in reports
    )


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
