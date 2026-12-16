import json
import sqlite3
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from conftest import make_station_db, write_config

from grounded_weather_forecast import __version__
from grounded_weather_forecast import cli as cli_module
from grounded_weather_forecast.backtest.engine import BacktestRequest
from grounded_weather_forecast.cli import build_parser, main
from grounded_weather_forecast.contracts import HOURLY_VARIABLES, TruthSemantics
from grounded_weather_forecast.dataset.neighbors import NeighborChecks
from grounded_weather_forecast.runs import LedgerIssue, load_runs
from grounded_weather_forecast.serve.predict import UnsupportedMethodError


def test_backfill_start_and_truth_qc_days_are_parsed():
    parser = build_parser()
    backfill = parser.parse_args(
        ["backfill", "--provider", "open_meteo", "--start", "2026-02-01"]
    )
    truth_qc = parser.parse_args(["truth-qc", "--days", "45"])

    assert backfill.start == date(2026, 2, 1)
    assert truth_qc.days == 45


def test_invalid_qc_arguments_record_detail_without_touching_artifact(tmp_path):
    import argparse
    from grounded_weather_forecast.cli import _cmd_truth_qc
    from conftest import write_config

    config = write_config(tmp_path)
    config.artifacts_dir.mkdir(parents=True)
    artifact = config.artifacts_dir / "truth_qc.json"
    artifact.write_bytes(b"previous artifact")
    args = argparse.Namespace(days=0, _error_detail="stale detail")
    result = _cmd_truth_qc(config, args)
    assert result.exit_code == 1
    assert result.error_detail == "--days must be a positive integer"
    assert vars(args)["_error_detail"] == "stale detail"
    assert artifact.read_bytes() == b"previous artifact"


@pytest.mark.parametrize("unexpected", [False, True])
def test_cli_failure_detail_normalizes_once_at_persistence(
    tmp_path, monkeypatch, unexpected
):
    from grounded_weather_forecast import runs

    config = write_config(tmp_path)
    calls = []
    normalize = runs.normalize_error_detail

    def count(detail):
        calls.append(detail)
        return normalize(detail)

    monkeypatch.setattr(runs, "normalize_error_detail", count)
    argv = ["--config", str(tmp_path / "config.toml"), "truth-qc", "--days", "0"]
    if unexpected:
        raw = "  neighbor\n unavailable\t" + "x" * 500

        def fail(*_args):
            raise RuntimeError(raw)

        monkeypatch.setattr(cli_module, "_cmd_truth_qc", fail)
        with pytest.raises(RuntimeError):
            main(argv)
    else:
        raw = "--days must be a positive integer"
        assert main(argv) == 1
    assert calls == [raw]
    record = load_runs(runs.runs_path(config)).row(0, named=True)
    assert record["error"] == ("RuntimeError" if unexpected else None)
    if unexpected:
        assert record["error_detail"].startswith("neighbor unavailable ")
        assert len(record["error_detail"]) == 400
        assert record["error_detail"].endswith("...")
    else:
        assert record["error_detail"] == raw


@pytest.mark.parametrize("unexpected", [False, True])
def test_recorder_uses_explicit_metadata_and_active_exception_precedence(
    tmp_path, unexpected
):
    import argparse
    from datetime import UTC, datetime
    from grounded_weather_forecast import runs

    config = write_config(tmp_path)
    args = argparse.Namespace(
        command="truth-qc",
        days=17,
        _failure_kind="must not inherit",
        _error_detail="must not inherit",
    )
    started = datetime.now(UTC)
    if unexpected:
        with pytest.raises(RuntimeError, match="active exception detail"):
            try:
                raise RuntimeError("active exception detail")
            except (RuntimeError,) as exc:
                cli_module._record_run(
                    config,
                    args,
                    started_at=started,
                    exit_code=None,
                    failure_kind="explicit-kind",
                    error_detail="handled detail",
                    error=exc,
                )
                raise
    else:
        cli_module._record_run(config, args, started_at=started, exit_code=1)
    record = load_runs(runs.runs_path(config)).row(0, named=True)
    assert record["failure_kind"] == ("explicit-kind" if unexpected else None)
    assert record["error_detail"] == ("active exception detail" if unexpected else None)


def test_mean_semantics_binds_only_dual_semantics_variables(tmp_path: Path) -> None:
    config = write_config(tmp_path)

    semantics = cli_module._semantics_by_variable(config, "mean", HOURLY_VARIABLES)

    assert semantics["temp_c"] is TruthSemantics.INTERVAL_MEAN
    assert semantics["wind_gust_ms"] is TruthSemantics.INSTANTANEOUS
    assert semantics["precip_mm"] is TruthSemantics.INSTANTANEOUS
    assert semantics["pop"] is TruthSemantics.INSTANTANEOUS
    # Selection filters evidence on this map while the engine records
    # semantics_for; any disagreement strands that variable's evidence on the
    # no-evidence fallback whenever --semantics mean is requested.
    request = BacktestRequest(
        variables=HOURLY_VARIABLES,
        methods=("equal_weight",),
        semantics=semantics,
    )
    recorded = {
        variable.name: request.semantics_for(variable) for variable in HOURLY_VARIABLES
    }
    assert recorded == semantics


class TestQcCommand:
    def test_qc_happy_path(self, tmp_path, capsys):
        write_config(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [
                ("2026-07-13 19:21:03", {"outTemp": 70.0, "outHumi": 50.0}),
                ("2026-07-13 19:22:03", {"outTemp": 71.0, "outHumi": 51.0}),
            ],
        )
        code = main(["--config", str(tmp_path / "config.toml"), "qc"])
        out = capsys.readouterr().out
        assert code == 0
        assert "observations: 2 samples" in out
        assert "hourly truth" in out

    def test_qc_empty_db(self, tmp_path, capsys):
        write_config(tmp_path)
        sqlite3.connect(tmp_path / "station.db").close()
        code = main(["--config", str(tmp_path / "config.toml"), "qc"])
        assert code == 1
        assert "no observations" in capsys.readouterr().out

    def test_bad_config(self, tmp_path, capsys):
        (tmp_path / "config.toml").write_text("[station]\n", encoding="utf-8")
        code = main(["--config", str(tmp_path / "config.toml"), "qc"])
        assert code == 2
        assert "config error" in capsys.readouterr().out

    def test_truth_qc_reports_unknown_verdicts_without_failing(
        self, tmp_path, capsys, monkeypatch
    ):
        config = write_config(
            tmp_path,
            extra_toml='[truth_qc]\nsynoptic_token = "test-token"\n',
        )
        make_station_db(
            tmp_path / "station.db",
            [("2026-07-13 19:21:03", {"outTemp": 70.0, "avgwind": 1.0})],
        )
        empty_daily = pl.DataFrame(
            schema={"date": pl.Date(), "station_minus_consensus_c": pl.Float64()}
        )
        empty_correlation = pl.DataFrame(
            schema={
                "valid_hour": pl.Datetime("us", "UTC"),
                "correlation": pl.Float64(),
            }
        )
        empty_comparison = pl.DataFrame(
            schema={
                "valid_hour": pl.Datetime("us", "UTC"),
                "t__temp_c__inst": pl.Float64(),
                "consensus_c": pl.Float64(),
                "difference": pl.Float64(),
            }
        )
        checks = NeighborChecks(
            daily_drift=empty_daily,
            rolling_correlation=empty_correlation,
            comparison=empty_comparison,
            drift_alert=None,
            correlation_alert=None,
            n_neighbors=0,
            overlap_hours=0,
            drift_reason="no overlap",
            correlation_reason="no overlap",
        )
        monkeypatch.setattr(
            "grounded_weather_forecast.dataset.neighbors.fetch_neighbor_checks",
            lambda *_args, **_kwargs: checks,
        )

        code = main(
            ["--config", str(tmp_path / "config.toml"), "truth-qc", "--days", "30"]
        )

        artifact = json.loads(
            (config.artifacts_dir / "truth_qc.json").read_text(encoding="utf-8")
        )
        # A cold start has no neighbour overlap yet. That is a normal state,
        # not a failure: the shipped `maintain` cron chains truth-qc, so a
        # non-zero exit would report the whole nightly job as broken for the
        # first week, and the run ledger would record it as a real fault.
        assert code == 0
        assert artifact["schema_version"] == 3
        from datetime import datetime

        assert (
            datetime.fromisoformat(artifact["generated_at"]).utcoffset().total_seconds()
            == 0
        )
        assert artifact["drift_alert"] is None
        assert artifact["correlation_alert"] is None
        assert artifact["shield_alert"] is None
        output = capsys.readouterr().out
        assert "overlap: 0 hours" in output
        assert "no check is evaluable yet" in output


@pytest.mark.parametrize("synoptic", [False, True])
def test_truth_qc_handles_truncated_response(
    tmp_path, capsys, truncated_http_response, synoptic
):
    extra = '[truth_qc]\nsynoptic_token = "fixture-token"\n' if synoptic else ""
    config = write_config(tmp_path, extra_toml=extra)
    make_station_db(
        config.station.db_path, [("2026-07-13 19:21:03", {"outTemp": 70.0})]
    )
    config.artifacts_dir.mkdir()
    artifact = config.artifacts_dir / "truth_qc.json"
    artifact.write_text("previous truth QC")
    assert main(["--config", str(tmp_path / "config.toml"), "truth-qc"]) == 1
    (url,) = truncated_http_response
    assert ("api.synopticdata.com" in url) is synoptic
    captured = capsys.readouterr()
    assert "truth-qc failed: HTTP response failed: IncompleteRead" in captured.out
    assert "fixture-token" not in captured.out
    assert artifact.read_text() == "previous truth QC"


def test_predict_reports_unsupported_method_without_traceback(
    tmp_path, capsys, monkeypatch
):
    write_config(tmp_path)

    def unsupported(*_args, **_kwargs):
        raise UnsupportedMethodError(
            "method 'persistence' does not support daily.temp_max_c"
        )

    monkeypatch.setattr(
        "grounded_weather_forecast.serve.predict.predict",
        unsupported,
    )

    code = main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "predict",
            "--method",
            "persistence",
            "--no-history",
        ]
    )

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot predict: method 'persistence'" in captured.err


def test_ensemble_store_failure_is_an_actionable_cli_error(
    tmp_path, capsys, monkeypatch
):
    write_config(tmp_path)
    from grounded_weather_forecast.dataset.ensembles import EnsembleIngest

    monkeypatch.setattr(
        "grounded_weather_forecast.dataset.ensembles.ingest_ensembles",
        lambda _config: EnsembleIngest(
            hourly=pl.DataFrame({"model": ["gefs"]}), daily=pl.DataFrame()
        ),
    )

    def fail_append(_path, _fresh):
        raise OSError("disk full")

    monkeypatch.setattr(
        "grounded_weather_forecast.dataset.ensembles.append_ensembles",
        fail_append,
    )

    code = main(["--config", str(tmp_path / "config.toml"), "ingest-ensembles"])

    assert code == 1
    assert "ensemble ingest failed: disk full" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("failing_stage", "exception"),
    [
        ("build_truth", OSError("truth unavailable")),
        ("verify_history", ValueError("history invalid")),
        ("compare_to_backtest", ValueError("comparison invalid")),
    ],
)
def test_report_skips_any_self_verification_failure(
    tmp_path, capsys, monkeypatch, failing_stage, exception
):
    config = write_config(tmp_path)
    scores_dir = config.dataset.dir / "scores"
    scores_dir.mkdir(parents=True)
    (scores_dir / "scores_hourly_live.parquet").touch()
    config.predict.history_path.parent.mkdir(parents=True, exist_ok=True)
    config.predict.history_path.touch()
    scores = pl.DataFrame({"source_kind": ["live"]})
    empty = pl.DataFrame()
    written_sections = []

    # Import the collector before mocking the underlying loader, so teardown
    # restores its real binding even when this is the first collector import.
    monkeypatch.setattr(
        "grounded_weather_forecast.dashboard.context.load_scores",
        lambda _path, **_kwargs: scores,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.backtest.scores.load_scores",
        lambda _path, **_kwargs: scores,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.leaderboard.leaderboard",
        lambda _scores, **_kwargs: empty,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.leaderboard.aggregate_leaderboard",
        lambda _board: empty,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.leaderboard.slice_winners",
        lambda *_args, **_kwargs: empty,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.eprocess.promotion_comparison",
        lambda *_args, **_kwargs: empty,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.render.print_summary",
        lambda *_args, **_kwargs: None,
    )

    def write_report(_directory, name, _title, sections):
        written_sections.append(sections)
        return tmp_path / f"{name}.md"

    monkeypatch.setattr(
        "grounded_weather_forecast.reports.render.write_markdown_report",
        write_report,
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.dashboard.write_dashboard",
        lambda _config, **_kwargs: tmp_path / "dashboard.html",
    )

    def maybe_fail(stage, result):
        if failing_stage == stage:
            raise exception
        return result

    monkeypatch.setattr(
        "grounded_weather_forecast.dataset.matrix.build_truth",
        lambda _config: maybe_fail("build_truth", (empty, empty, empty)),
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.verification.verify_history",
        lambda *_args, **_kwargs: maybe_fail("verify_history", empty),
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.verification.compare_to_backtest",
        lambda *_args, **_kwargs: maybe_fail("compare_to_backtest", empty),
    )

    assert cli_module._cmd_report(config) == 0
    assert "self-verification skipped" in capsys.readouterr().out
    assert all(
        title != "Self-verification (served vs realized)"
        for sections in written_sections
        for title, _frame in sections
    )


class TestRunLedger:
    def test_successful_run_is_recorded(self, tmp_path):
        config = write_config(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [
                ("2026-07-13 19:21:03", {"outTemp": 70.0, "outHumi": 50.0}),
                ("2026-07-13 19:22:03", {"outTemp": 71.0, "outHumi": 51.0}),
            ],
        )
        code = main(["--config", str(tmp_path / "config.toml"), "qc"])
        assert code == 0
        frame = load_runs(config.dataset.dir / "runs.parquet")
        assert frame.height == 1
        row = frame.row(0, named=True)
        assert row["command"] == "qc"
        assert row["exit_code"] == 0
        assert row["error"] is None
        assert row["dataset_fingerprint"] == "unknown"
        assert row["code_version"] == __version__
        assert row["duration_ms"] >= 0

    def test_config_error_has_no_configured_ledger_destination(self, tmp_path):
        (tmp_path / "config.toml").write_text("[station]\n", encoding="utf-8")
        code = main(["--config", str(tmp_path / "config.toml"), "qc"])
        assert code == 2
        assert not (tmp_path / "data" / "runs.parquet").exists()

    def test_raised_command_is_recorded_and_propagates(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)

        def interrupt(_config):
            raise KeyboardInterrupt

        monkeypatch.setattr("grounded_weather_forecast.cli._cmd_qc", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(["--config", str(tmp_path / "config.toml"), "qc"])
        row = load_runs(config.dataset.dir / "runs.parquet").row(0, named=True)
        assert row["error"] == "KeyboardInterrupt"
        assert row["exit_code"] is None

    def test_run_that_dies_unrecorded_leaves_its_started_row(
        self, tmp_path, monkeypatch
    ):
        config = write_config(tmp_path)
        seen = []

        def killed(_config):
            # The started row is on disk while the command runs.
            seen.extend(load_runs(config.dataset.dir / "runs.parquet")["record_kind"])
            raise SystemExit(137)

        monkeypatch.setattr("grounded_weather_forecast.cli._cmd_qc", killed)
        monkeypatch.setattr(cli_module, "_record_run", lambda *_a, **_k: None)
        with pytest.raises(SystemExit):
            main(["--config", str(tmp_path / "config.toml"), "qc"])
        assert seen == ["started"]
        row = load_runs(config.dataset.dir / "runs.parquet").row(0, named=True)
        assert (row["command"], row["record_kind"], row["ended_at"]) == (
            "qc",
            "started",
            None,
        )

    def test_ledger_failure_is_reported_on_stderr(self, tmp_path, monkeypatch, capsys):
        write_config(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [("2026-07-13 19:21:03", {"outTemp": 70.0, "outHumi": 50.0})],
        )
        monkeypatch.setattr(
            "grounded_weather_forecast.runs.append_run",
            lambda *_a, **_k: LedgerIssue("OSError: Operation not permitted"),
        )
        assert main(["--config", str(tmp_path / "config.toml"), "qc"]) == 0
        warnings = [
            line
            for line in capsys.readouterr().err.splitlines()
            if line.startswith("run ledger not updated")
        ]
        assert len(warnings) == 2  # the started row and the terminal row
        assert all(
            line.endswith("OSError: Operation not permitted") for line in warnings
        )

    def test_fingerprint_captured_from_manifest(self, tmp_path):
        config = write_config(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [("2026-07-13 19:21:03", {"outTemp": 70.0, "outHumi": 50.0})],
        )
        config.dataset.dir.mkdir(parents=True, exist_ok=True)
        (config.dataset.dir / "manifest.json").write_text(
            json.dumps({"fingerprint": "feedface00000000"}), encoding="utf-8"
        )
        main(["--config", str(tmp_path / "config.toml"), "qc"])
        row = load_runs(config.dataset.dir / "runs.parquet").row(0, named=True)
        assert row["dataset_fingerprint"] == "feedface00000000"
        assert row["config_fingerprint"] not in ("", "unknown")

    def test_unexpected_telemetry_error_does_not_break_command(
        self, tmp_path, monkeypatch
    ):
        write_config(tmp_path)
        make_station_db(
            tmp_path / "station.db",
            [
                ("2026-07-13 19:21:03", {"outTemp": 70.0, "outHumi": 50.0}),
                ("2026-07-13 19:22:03", {"outTemp": 71.0, "outHumi": 51.0}),
            ],
        )

        def fail_run_id(_command, _started_at):
            raise RuntimeError("unexpected telemetry bug")

        monkeypatch.setattr(
            "grounded_weather_forecast.runs.run_id_for",
            fail_run_id,
        )

        assert main(["--config", str(tmp_path / "config.toml"), "qc"]) == 0


def test_report_writes_evidence_ledgers_and_churn(tmp_path, capsys):

    from conftest import synthetic_hourly_matrix, utc

    from grounded_weather_forecast.backtest.engine import run_backtest
    from grounded_weather_forecast.backtest.scores import scores_path, write_scores
    from grounded_weather_forecast.contracts import hourly_variable

    config = write_config(
        tmp_path,
        extra_toml="\n[backtest]\ninitial_train_days = 10\nstep_days = 5\n",
    )
    matrix = synthetic_hourly_matrix(days=25, biases={"alpha": 3.0})
    scores = run_backtest(
        matrix,
        BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=(
                "equal_weight",
                "grounded_equal_weight",
                "best_provider",
                "damped_grounded_equal_weight",
            ),
        ),
        config,
    )
    write_scores(scores, scores_path(config.dataset.dir / "scores", "hourly", "live"))
    releases = config.artifacts_dir / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    for name, when, method in (
        ("relA", utc(2026, 8, 1), "equal_weight"),
        ("relB", utc(2026, 8, 2), "grounded_equal_weight"),
    ):
        (releases / f"{name}.json").write_text(
            json.dumps(
                {
                    "release_id": name,
                    "promoted_at": when.isoformat(),
                    "dataset_fingerprint": "ds1",
                    "config_fingerprint": "cfg1",
                    "selections": {
                        "hourly.temp_c.0-1h": {
                            "method_id": method,
                            "reason": "test",
                            "evaluation_id": "eval1",
                            "code_version": "code1",
                            "n": 100,
                            "mae": 1.0,
                            "truth_semantics": "mean",
                        }
                    },
                }
            )
        )

    assert cli_module._cmd_report(config) == 0
    quality_path = config.artifacts_dir / "history" / "quality.parquet"
    assert quality_path.exists()
    first_height = pl.read_parquet(quality_path).height
    assert first_height > 0
    assert (config.reports_dir / "selection_churn.md").exists()
    churn_path = config.artifacts_dir / "history" / "churn.parquet"
    churn_height = pl.read_parquet(churn_path).height
    # the operations tail runs on the same report: freshness row, catalog
    # row for the scores file, and the pipeline-health markdown
    pipeline_path = config.artifacts_dir / "history" / "pipeline.parquet"
    assert pl.read_parquet(pipeline_path).height == 1
    catalog_path = config.artifacts_dir / "history" / "evaluations.parquet"
    catalog = pl.read_parquet(catalog_path)
    assert catalog.height == 1
    assert catalog["product"].to_list() == ["hourly"]
    assert catalog["n_folds"][0] > 0
    assert (config.reports_dir / "pipeline_health.md").exists()
    capsys.readouterr()

    # a second run must be a complete no-op on every ledger
    assert cli_module._cmd_report(config) == 0
    assert pl.read_parquet(quality_path).height == first_height
    assert pl.read_parquet(churn_path).height == churn_height
    assert pl.read_parquet(pipeline_path).height == 1
    assert pl.read_parquet(catalog_path).height == 1


def test_report_writes_overflow_only_board_without_making_a_quality_claim(tmp_path):
    from score_fixtures import scores

    from grounded_weather_forecast.backtest.scores import scores_path, write_scores

    config = write_config(tmp_path)
    board = scores(methods=("equal_weight",)).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("y_pred"),
        pl.lit(True).alias("prediction_overflow"),
    )
    path = scores_path(config.dataset.dir / "scores", "hourly", "live")
    write_scores(board, path)

    assert cli_module._cmd_report(config) == 0
    report = (config.reports_dir / "leaderboard_hourly_live.md").read_text()
    assert "n_overflow" in report
    assert "equal_weight" in report
    quality = pl.read_parquet(config.artifacts_dir / "history" / "quality.parquet")
    assert quality["method_id"].unique().to_list() == ["equal_weight"]
    assert quality["n"].unique().to_list() == [0]
    assert quality["n_overflow"].sum() == board.height
    assert quality["mae"].null_count() == quality.height
    assert quality["recent_mae"].null_count() == quality.height


def test_report_without_scores_still_records_pipeline_health(tmp_path, capsys):
    write_config(tmp_path)
    code = main(["--config", str(tmp_path / "config.toml"), "report"])
    assert code == 1
    output = capsys.readouterr().out
    assert "PIPELINE ALARMS" in output
    pipeline_path = tmp_path / "artifacts" / "history" / "pipeline.parquet"
    assert pl.read_parquet(pipeline_path).height == 1


def test_prune_scores_cli_respects_dry_run(tmp_path, capsys):
    import os

    from grounded_weather_forecast.reports.evidence import (
        EVALUATIONS_LEDGER,
        append_ledger,
        ledger_path,
    )

    config = write_config(tmp_path)
    scores_dir = config.dataset.dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    receipt_stage = (
        scores_dir / "quarantine" / "corrupt-example" / ".receipt-abandoned.tmp"
    )
    receipt_stage.parent.mkdir(parents=True)
    receipt_stage.write_bytes(b"x" * 200_000)
    published_receipt = receipt_stage.parent / "published.receipt.json"
    published_payload = b"y" * 500_000
    published_receipt.write_bytes(published_payload)
    linked_stage = receipt_stage.with_name(".receipt-linked.tmp")
    os.link(published_receipt, linked_stage)
    stage_paths = [
        path.relative_to(scores_dir) for path in (receipt_stage, linked_stage)
    ]
    names = [f"scores_hourly_live_expanding_e{i}.parquet" for i in range(5)]
    for age, name in enumerate(reversed(names)):
        path = scores_dir / name
        path.write_bytes(b"x" * 1000)
        os.utime(path, times=(1_700_000_000 - age * 86_400,) * 2)
    append_ledger(
        pl.DataFrame(
            [
                {
                    column: {"evaluation_id": f"e{i}", "file_name": name}.get(column)
                    for column in EVALUATIONS_LEDGER.schema.names()
                }
                for i, name in enumerate(names)
            ],
            schema=dict(EVALUATIONS_LEDGER.schema),
        ),
        ledger_path(config, EVALUATIONS_LEDGER),
        EVALUATIONS_LEDGER,
    )
    base = ["--config", str(tmp_path / "config.toml"), "prune-scores"]
    assert main([*base, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert "would delete 2 scores files" in preview
    for path in stage_paths:
        assert f"would delete abandoned historical receipt stage {path}" in preview
    assert "would delete 2 abandoned temporary files (0.2 MB)" in preview
    assert receipt_stage.is_file() and linked_stage.is_file()
    assert published_receipt.read_bytes() == published_payload
    assert len(list(scores_dir.glob("*.parquet"))) == 5
    assert main(base) == 0
    applied = capsys.readouterr().out
    assert "deleted 2 scores files" in applied
    for path in stage_paths:
        assert f"deleted abandoned historical receipt stage {path}" in applied
    assert "deleted 2 abandoned temporary files (0.2 MB)" in applied
    assert not receipt_stage.exists() and not linked_stage.exists()
    assert published_receipt.read_bytes() == published_payload
    assert len(list(scores_dir.glob("*.parquet"))) == 3


@pytest.mark.parametrize("dry_run", [False, True])
def test_prune_scores_unreadable_release_is_a_protection_skip(
    tmp_path, capsys, dry_run
):
    config = write_config(tmp_path)
    scores_dir = config.dataset.dir / "scores"
    scores_dir.mkdir(parents=True)
    for index in range(4):
        (scores_dir / f"scores_hourly_live_expanding_e{index}.parquet").write_bytes(
            b"published scores"
        )
    release = config.artifacts_dir / "releases" / "unreadable.json"
    release.parent.mkdir(parents=True)
    release.write_text("{broken")
    before = {path: path.read_bytes() for path in scores_dir.glob("*.parquet")}

    arguments = ["--config", str(tmp_path / "config.toml"), "prune-scores"]
    assert main([*arguments, *(["--dry-run"] if dry_run else [])]) == 0

    output = capsys.readouterr()
    assert "score protection could not be verified" in output.out
    assert "audit: artifacts/history/pruning_verifications/" in output.out
    assert "artifacts/releases/unreadable.json" in output.out
    assert "invalid JSON" in output.out
    assert str(tmp_path) not in output.out
    assert "0 scores files (0.0 MB), kept 4" in output.out
    assert output.err == ""
    assert before == {path: path.read_bytes() for path in scores_dir.glob("*.parquet")}


def test_report_served_ledger_records_only_the_products_own_rows(tmp_path, monkeypatch):
    from conftest import synthetic_hourly_matrix

    from grounded_weather_forecast.backtest.engine import run_backtest
    from grounded_weather_forecast.backtest.scores import scores_path, write_scores
    from grounded_weather_forecast.contracts import hourly_variable

    config = write_config(
        tmp_path,
        extra_toml="\n[backtest]\ninitial_train_days = 10\nstep_days = 5\n",
    )
    matrix = synthetic_hourly_matrix(days=25, biases={"alpha": 3.0})
    scores = run_backtest(
        matrix,
        BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=("equal_weight", "best_provider"),
        ),
        config,
    )
    write_scores(scores, scores_path(config.dataset.dir / "scores", "hourly", "live"))
    config.predict.history_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"placeholder": [1]}).write_parquet(config.predict.history_path)
    # Whole-history verify frame spanning two products: the report loop only
    # has an HOURLY board here, so a daily row reaching the ledger would be
    # the cross-product poisoning regression (first-write-wins dedupe then
    # blocks the correct rows forever).
    live = pl.DataFrame(
        {
            "product": ["hourly", "daily"],
            "variable": ["temp_c", "temp_max_c"],
            "truth_semantics": ["mean", "inst"],
            "lead_bucket": ["0-1h", "D1"],
            "method_id": ["equal_weight", "equal_weight"],
            "dataset_fingerprint": ["ds1", "ds1"],
            "release_id": ["relA", "relA"],
            "n": [10, 10],
            "live_mae": [1.0, 1.0],
            "live_rmse": [1.0, 1.0],
            "live_bias": [0.0, 0.0],
        }
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.dataset.matrix.build_truth",
        lambda _config: (pl.DataFrame(), pl.DataFrame(), pl.DataFrame()),
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.reports.verification.verify_history",
        lambda *_args, **_kwargs: live,
    )

    assert cli_module._cmd_report(config) == 0
    served_path = config.artifacts_dir / "history" / "served_quality.parquet"
    assert served_path.exists()
    served = pl.read_parquet(served_path)
    assert served.height > 0
    assert set(served["product"].to_list()) == {"hourly"}


def test_truth_qc_drift_streak_latches_after_three_days(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from grounded_weather_forecast.dataset.neighbors import DriftVerdict

    config = write_config(tmp_path)
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    verdict = DriftVerdict(
        statistic_name="snht",
        statistic=15.0,
        critical=8.05,
        exceeded=True,
        snht_statistic=15.0,
        pettitt_p=0.001,
        attribution="station_drift",
        break_date="2026-08-04",
        days_used=30,
        inversion_days_excluded=1,
        neighbors_used=6,
        series=pl.DataFrame(
            schema={
                "date": pl.Date(),
                "difference": pl.Float64(),
                "cusum": pl.Float64(),
            }
        ),
        reason="test",
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.dataset.neighbors.drift_verdict",
        lambda *_args, **_kwargs: verdict,
    )
    checks = SimpleNamespace(neighbors=pl.DataFrame({"stid": ["N1"]}))
    truth = pl.DataFrame()

    first = cli_module._drift_verdict_block(config, checks, truth)
    assert first["streak"] == 1
    assert first["latched"] is False

    # a same-day re-run must not advance the latch
    (config.artifacts_dir / "truth_qc.json").write_text(
        json.dumps({"drift_verdict": first})
    )
    again = cli_module._drift_verdict_block(config, checks, truth)
    assert again["streak"] == 1

    # two prior days of exceedance -> today's run latches
    seeded = dict(first)
    seeded["streak"] = 2
    seeded["as_of_date"] = "2000-01-01"
    (config.artifacts_dir / "truth_qc.json").write_text(
        json.dumps({"drift_verdict": seeded})
    )
    third = cli_module._drift_verdict_block(config, checks, truth)
    assert third["streak"] == 3
    assert third["latched"] is True
