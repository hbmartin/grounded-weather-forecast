import errno
import json
from dataclasses import replace
from pathlib import Path
from datetime import UTC, datetime, timedelta

import polars as pl
from filelock import FileLock

from grounded_weather_forecast import runs as runs_module
from grounded_weather_forecast.run_health import open_runs
from grounded_weather_forecast.runs import (
    RUNS_SCHEMA,
    RunRecord,
    append_run,
    load_runs,
    run_id_for,
)

TEST_NOW = datetime(2026, 7, 19, tzinfo=UTC)


def test_component_diagnostics_are_bounded_and_legacy_rows_remain_readable(tmp_path):
    from grounded_weather_forecast.status import (
        ComponentDiagnostic,
        failure_details_json,
    )

    path = tmp_path / "runs.parquet"
    detail = failure_details_json(
        (
            ComponentDiagnostic("daily", 1, "backtest_product_failed", "long\n" * 200),
            ComponentDiagnostic(
                "promotion", 1, "promotion_evidence_conflict", "conflict"
            ),
        )
    )
    append_run(replace(_record(), failure_details_json=detail), path, now=TEST_NOW)
    decoded = json.loads(load_runs(path)["failure_details_json"][0])
    assert len(decoded[0]["detail"]) <= 400 and "\n" not in decoded[0]["detail"]
    assert decoded[1]["detail"] == "conflict"
    load_runs(path).drop("failure_details_json").write_parquet(path)
    assert load_runs(path)["failure_details_json"].to_list() == [None]


def _record(command="qc", exit_code=0, error=None, offset_s=0):
    started = datetime(2026, 7, 18, 12, 0, tzinfo=UTC) + timedelta(seconds=offset_s)
    ended = started + timedelta(milliseconds=1500)
    return RunRecord(
        run_id=run_id_for(command, started),
        command=command,
        args_json="{}",
        started_at=started,
        ended_at=ended,
        exit_code=exit_code,
        error=error,
        dataset_fingerprint="unknown",
        config_fingerprint="abc123",
        code_version="0.0.0-test",
    )


def test_append_and_load_round_trip(tmp_path):
    path = tmp_path / "runs.parquet"
    append_run(_record(), path, now=TEST_NOW)
    frame = load_runs(path)
    assert frame.height == 1
    row = frame.row(0, named=True)
    assert row["command"] == "qc"
    assert row["exit_code"] == 0
    assert row["error"] is None
    assert row["error_detail"] is None
    assert row["duration_ms"] == 1500


def test_append_is_additive_and_ordered(tmp_path):
    path = tmp_path / "runs.parquet"
    append_run(_record(command="qc"), path, now=TEST_NOW)
    append_run(_record(command="report", offset_s=60), path, now=TEST_NOW)
    assert load_runs(path)["command"].to_list() == ["qc", "report"]


def test_load_missing_file_returns_empty_schema_frame(tmp_path):
    frame = load_runs(tmp_path / "absent.parquet")
    assert frame.is_empty()
    assert frame.schema == RUNS_SCHEMA


def test_load_null_fills_missing_columns(tmp_path):
    path = tmp_path / "runs.parquet"
    pl.DataFrame({"run_id": ["x"], "command": ["qc"]}).write_parquet(path)
    frame = load_runs(path)
    assert frame["exit_code"].to_list() == [None]
    assert frame["error_detail"].to_list() == [None]
    assert frame.schema == RUNS_SCHEMA


def test_error_detail_round_trip_is_bounded_and_single_line(tmp_path):
    from dataclasses import replace

    detail = "  HTTP\n unavailable\t" + "x" * 500
    record = replace(_record(exit_code=1), error_detail=detail)
    path = tmp_path / "runs.parquet"
    append_run(record, path, now=TEST_NOW)
    row = load_runs(path).row(0, named=True)
    assert row["error"] is None
    assert row["error_detail"].startswith("HTTP unavailable ")
    assert len(row["error_detail"]) == 400
    assert row["error_detail"].endswith("...")


def test_load_corrupt_parquet_returns_empty_schema_frame(tmp_path):
    path = tmp_path / "runs.parquet"
    path.write_bytes(b"not a parquet file")

    frame = load_runs(path)

    assert frame.is_empty()
    assert frame.schema == RUNS_SCHEMA


class TestStrictRewrite:
    """A writer never replaces rows it could not read (2026-12-16 review)."""

    def test_an_unreadable_ledger_is_left_untouched(self, tmp_path):
        path = tmp_path / "runs.parquet"
        append_run(_record(command="qc"), path, now=TEST_NOW)
        before = path.read_bytes()
        path.chmod(0)
        try:
            issue = append_run(_record(command="report"), path, now=TEST_NOW)
        finally:
            path.chmod(0o644)
        assert issue is not None
        assert not issue.recorded
        assert issue.reason.startswith("PermissionError")
        assert path.read_bytes() == before
        assert load_runs(path)["command"].to_list() == ["qc"]

    def test_an_io_error_reported_as_missing_leaves_the_ledger(
        self, tmp_path, monkeypatch
    ):
        # Python 3.14's Path.exists() reports a stat EIO as a missing file.
        path = tmp_path / "runs.parquet"
        append_run(_record(command="qc"), path, now=TEST_NOW)
        before = path.read_bytes()
        exists, read_bytes = Path.exists, Path.read_bytes

        def failing(self):
            if self == path:
                raise OSError(errno.EIO, "Input/output error")
            return read_bytes(self)

        with monkeypatch.context() as patched:
            patched.setattr(
                Path, "exists", lambda self, **kw: self != path and exists(self, **kw)
            )
            patched.setattr(Path, "read_bytes", failing)
            issue = append_run(_record(command="report"), path, now=TEST_NOW)
        assert issue is not None
        assert not issue.recorded
        assert issue.reason.startswith("OSError")
        assert path.read_bytes() == before
        assert not list(tmp_path.glob("runs.unreadable-*"))

    def test_a_directory_at_the_ledger_path_is_left_alone(self, tmp_path):
        path = tmp_path / "runs.parquet"
        path.mkdir()
        issue = append_run(_record(), path, now=TEST_NOW)
        assert issue is not None
        assert not issue.recorded
        assert path.is_dir()
        assert not list(tmp_path.glob("runs.unreadable-*"))

    def test_an_unparseable_ledger_is_archived(self, tmp_path):
        path = tmp_path / "runs.parquet"
        path.write_bytes(b"not a parquet file")
        issue = append_run(_record(), path, now=TEST_NOW)
        aside = tmp_path / "runs.unreadable-20260719T000000000000Z.parquet"
        assert issue is not None
        assert issue.recorded
        assert str(aside) in issue.reason
        assert issue.reason.endswith("and started a new one")
        assert aside.read_bytes() == b"not a parquet file"
        assert load_runs(path).height == 1

    def test_two_quarantines_in_one_instant_keep_both_archives(self, tmp_path):
        path = tmp_path / "runs.parquet"
        for content in (b"first corrupt ledger", b"second corrupt ledger"):
            path.write_bytes(content)
            issue = append_run(_record(), path, now=TEST_NOW)
            assert issue is not None
            assert issue.recorded
        archives = sorted(tmp_path.glob("runs.unreadable-*.parquet"))
        assert len(archives) == 2
        assert {archive.read_bytes() for archive in archives} == {
            b"first corrupt ledger",
            b"second corrupt ledger",
        }

    def test_a_failed_replacement_keeps_the_ledger_and_names_the_archive(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "runs.parquet"
        path.write_bytes(b"not a parquet file")

        def full(_frame, _path):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(runs_module, "atomic_write_parquet", full)
        issue = append_run(_record(), path, now=TEST_NOW)
        (aside,) = tmp_path.glob("runs.unreadable-*.parquet")
        assert path.read_bytes() == b"not a parquet file"  # never missing
        assert issue is not None
        assert not issue.recorded
        assert str(aside) in issue.reason
        assert "the old ledger was left in place" in issue.reason
        assert "started a new one" not in issue.reason

    def test_a_cleanup_fault_after_the_replacement_still_records(
        self, tmp_path, monkeypatch
    ):
        """An EIO unlinking the already-renamed stage reported the new ledger
        as not written and the old one as left in place (2026-12-17
        review)."""
        path = tmp_path / "runs.parquet"
        path.write_bytes(b"not a parquet file")
        unlink = Path.unlink

        def failing(self, *args, **kwargs):
            if self.name.endswith(".tmp"):
                raise OSError(errno.EIO, "fixture unlink failure")
            return unlink(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", failing)
        issue = append_run(_record(), path, now=TEST_NOW)
        (aside,) = tmp_path.glob("runs.unreadable-*.parquet")
        assert issue is not None
        assert issue.recorded
        assert issue.reason.endswith("and started a new one")
        assert aside.read_bytes() == b"not a parquet file"
        assert load_runs(path).height == 1


def test_load_normalization_failure_returns_empty_schema_frame(tmp_path, monkeypatch):
    class BrokenFrame:
        columns = RUNS_SCHEMA.names()

        @staticmethod
        def with_columns(*_expressions):
            raise pl.exceptions.ComputeError("corrupt schema")

    path = tmp_path / "runs.parquet"
    path.touch()
    monkeypatch.setattr(
        runs_module.pl, "read_parquet", lambda _source, **_kwargs: BrokenFrame()
    )

    frame = load_runs(path)

    assert frame.is_empty()
    assert frame.schema == RUNS_SCHEMA


def test_write_failure_is_swallowed(tmp_path, monkeypatch):
    def boom(frame, path):
        raise OSError("disk full")

    monkeypatch.setattr(runs_module, "atomic_write_parquet", boom)
    append_run(_record(), tmp_path / "runs.parquet", now=TEST_NOW)
    assert not (tmp_path / "runs.parquet").exists()


def test_lock_timeout_is_swallowed(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_module, "_LOCK_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(runs_module, "_LOCK_TIMEOUT_SECONDS", 0.05)
    path = tmp_path / "runs.parquet"
    with FileLock(path.with_suffix(".parquet.lock")):
        append_run(_record(), path, now=TEST_NOW)
    assert not path.exists()


class TestRetention:
    """The ledger is rewritten in full on every append, so it must stay bounded."""

    def test_rows_past_the_retention_horizon_are_dropped(self):
        from grounded_weather_forecast.runs import RUNS_SCHEMA, prune_runs

        now = datetime(2026, 7, 19, tzinfo=UTC)
        frame = pl.DataFrame(
            {
                "run_id": ["old", "recent"],
                "command": ["predict", "predict"],
                "args_json": ["{}", "{}"],
                "started_at": [now - timedelta(days=200), now - timedelta(days=1)],
                "ended_at": [now - timedelta(days=200), now - timedelta(days=1)],
                "duration_ms": [1, 1],
                "exit_code": [0, 0],
                "error": [None, None],
                "dataset_fingerprint": ["f", "f"],
                "config_fingerprint": ["c", "c"],
                "code_version": ["0.4.0", "0.4.0"],
                "record_kind": ["invocation", "invocation"],
                "parent_run_id": [None, None],
                "failure_kind": [None, None],
                "error_detail": [None, None],
                "failure_details_json": [None, None],
            },
            schema=RUNS_SCHEMA,
        )
        assert prune_runs(frame, now=now)["run_id"].to_list() == ["recent"]

    def test_appending_does_not_grow_without_bound(self, tmp_path):
        from grounded_weather_forecast import runs

        path = tmp_path / "runs.parquet"
        base = datetime(2026, 7, 19, tzinfo=UTC)
        for index in range(5):
            stamp = base - timedelta(days=365 if index < 3 else 0)
            runs.append_run(
                runs.RunRecord(
                    run_id=f"r{index}",
                    command="predict",
                    args_json="{}",
                    started_at=stamp,
                    ended_at=stamp,
                    exit_code=0,
                    error=None,
                    dataset_fingerprint="f",
                    config_fingerprint="c",
                    code_version="0.4.0",
                ),
                path,
                now=base,
            )
        # The three year-old rows are pruned; only the two recent ones survive.
        assert runs.load_runs(path)["run_id"].to_list() == ["r3", "r4"]


def test_prune_keeps_rows_whose_started_at_is_null():
    """`load_runs` promises older schemas load null-filled; pruning must agree."""
    from datetime import UTC, datetime

    import polars as pl

    from grounded_weather_forecast.runs import RUNS_SCHEMA, prune_runs

    now = datetime(2026, 7, 19, 12, 0, tzinfo=UTC)
    frame = pl.DataFrame({column: [None] for column in RUNS_SCHEMA}, schema=RUNS_SCHEMA)
    assert prune_runs(frame, now=now).height == 1


def test_a_naive_timestamp_still_writes_a_row(tmp_path):
    """Regression: a naive started_at silently wrote nothing at all.

    `_to_frame` reinterpreted it as UTC, `prune_runs` then raised SchemaError
    comparing the tz-aware column to a tz-naive literal, and `append_run`
    swallowed it -- so the ledger never appeared and nothing said why.
    """
    from datetime import datetime

    from grounded_weather_forecast.runs import RunRecord, append_run, load_runs

    naive = datetime(2026, 7, 19, 12, 0)
    path = tmp_path / "runs.parquet"
    append_run(
        RunRecord(
            run_id="r1",
            command="predict",
            args_json="{}",
            started_at=naive,
            ended_at=naive,
            exit_code=0,
            error=None,
            dataset_fingerprint="fp",
            config_fingerprint="cfg",
            code_version="0.4.0",
        ),
        path,
        now=datetime(2026, 7, 19, 12, 0, tzinfo=UTC),
    )

    assert path.exists(), "a naive timestamp must not silently drop the row"
    assert load_runs(path).height == 1


def test_mixed_timestamp_awareness_is_normalized_before_duration(tmp_path):
    path = tmp_path / "runs.parquet"
    started = datetime(2026, 7, 19, 12, 0)
    ended = datetime(2026, 7, 19, 12, 0, 1, 500_000, tzinfo=UTC)

    append_run(
        RunRecord(
            run_id="mixed",
            command="predict",
            args_json="{}",
            started_at=started,
            ended_at=ended,
            exit_code=0,
            error=None,
            dataset_fingerprint="fp",
            config_fingerprint="cfg",
            code_version="0.4.0",
        ),
        path,
        now=ended,
    )

    row = load_runs(path).row(0, named=True)
    assert row["started_at"] == started.replace(tzinfo=UTC)
    assert row["ended_at"] == ended
    assert row["duration_ms"] == 1500


def test_future_timestamp_does_not_move_the_retention_horizon(tmp_path):
    path = tmp_path / "runs.parquet"
    recent = _record(command="recent")
    future = RunRecord(
        run_id="future",
        command="predict",
        args_json="{}",
        started_at=TEST_NOW + timedelta(days=365),
        ended_at=TEST_NOW + timedelta(days=365),
        exit_code=0,
        error=None,
        dataset_fingerprint="f",
        config_fingerprint="c",
        code_version="0.4.0",
    )

    append_run(recent, path, now=TEST_NOW)
    append_run(future, path, now=TEST_NOW)

    assert load_runs(path)["run_id"].to_list() == [recent.run_id, "future"]


class TestStartedRows:
    """A started row marks a run until its terminal row replaces it."""

    def test_terminal_row_replaces_its_started_row(self, tmp_path):
        path = tmp_path / "runs.parquet"
        terminal = _record(command="backtest")
        started = replace(
            terminal,
            ended_at=None,
            exit_code=None,
            record_kind=runs_module.STARTED_KIND,
        )
        other = replace(_record(command="predict", offset_s=5), record_kind="started")
        assert append_run(started, path, now=TEST_NOW) is None
        assert append_run(other, path, now=TEST_NOW) is None
        row = load_runs(path).filter(pl.col("command") == "backtest").row(0, named=True)
        assert row["record_kind"] == "started"
        assert row["ended_at"] is None
        assert row["duration_ms"] is None
        assert append_run(terminal, path, now=TEST_NOW) is None
        frame = load_runs(path)
        assert frame.select("command", "record_kind").rows() == [
            ("predict", "started"),
            ("backtest", "invocation"),
        ]

    def test_busy_lock_is_retried_then_reported(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runs_module, "_LOCK_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(runs_module, "_LOCK_BACKOFF_SECONDS", 0.0)
        attempts = []
        rewrite = runs_module._rewrite

        def counted(*args):
            attempts.append(1)
            return rewrite(*args)

        monkeypatch.setattr(runs_module, "_rewrite", counted)
        path = tmp_path / "runs.parquet"
        with FileLock(path.with_suffix(".parquet.lock")):
            reason = append_run(_record(), path, now=TEST_NOW)
        assert reason == runs_module.LedgerIssue("ledger lock busy after 3 attempts")
        assert len(attempts) == 3

    def test_write_failure_is_reported(self, tmp_path, monkeypatch):
        def boom(frame, path):
            raise OSError("Operation not permitted")

        monkeypatch.setattr(runs_module, "atomic_write_parquet", boom)
        reason = append_run(_record(), tmp_path / "runs.parquet", now=TEST_NOW)
        assert reason == runs_module.LedgerIssue("OSError: Operation not permitted")


class TestOpenRuns:
    def frame(self, *rows):
        return pl.DataFrame(
            [
                {
                    "command": command,
                    "started_at": TEST_NOW - timedelta(hours=age_h),
                    "record_kind": kind,
                }
                for command, age_h, kind in rows
            ],
            schema={
                "command": pl.String,
                "started_at": pl.Datetime("us", "UTC"),
                "record_kind": pl.String,
            },
        )

    def test_age_limit_depends_on_the_command(self):
        frame = self.frame(
            ("backtest", 25, "started"),
            ("predict", 7, "started"),
            ("backtest", 7, "started"),
            ("predict", 1, "started"),
            ("predict", 30, "invocation"),
        )
        result = open_runs(frame, TEST_NOW)
        assert result.select("command", "state").rows() == [
            ("backtest", "abandoned"),
            ("predict", "abandoned"),
            ("backtest", "running"),
            ("predict", "running"),
        ]

    def test_recover_and_backfill_have_the_long_limit(self):
        """Both rerun a backtest, which has taken 8.5 h (2026-12-16 review)."""
        frame = self.frame(
            ("recover", 8.5, "started"),
            ("backfill", 8.5, "started"),
            ("recover", 25, "started"),
        )
        result = open_runs(frame, TEST_NOW)
        assert result.select("command", "state").rows() == [
            ("recover", "abandoned"),
            ("recover", "running"),
            ("backfill", "running"),
        ]

    def test_a_later_finished_run_supersedes_a_started_row(self):
        """A killed run stops alarming once the same command finishes again."""

        def row(command, age_h, kind, ended_h):
            return {
                "command": command,
                "started_at": TEST_NOW - timedelta(hours=age_h),
                "ended_at": None
                if ended_h is None
                else TEST_NOW - timedelta(hours=ended_h),
                "record_kind": kind,
            }

        frame = pl.DataFrame(
            [
                row("maintain", 40, "started", None),
                row("backtest", 40, "started", None),
                row("maintain", 30, "invocation", 22),
                row("report", 10, "invocation", 9),
            ],
            schema={
                "command": pl.String,
                "started_at": pl.Datetime("us", "UTC"),
                "ended_at": pl.Datetime("us", "UTC"),
                "record_kind": pl.String,
            },
        )
        assert open_runs(frame, TEST_NOW).select("command", "state").rows() == [
            ("backtest", "abandoned")
        ]
        # Read as of before the later run ended, the killed run is still open.
        before = TEST_NOW - timedelta(hours=23)
        assert open_runs(frame, before).select("command", "state").rows() == [
            ("maintain", "running"),
            ("backtest", "running"),
        ]

    @staticmethod
    def work_frame(*rows):
        """Rows of (command, age_h, kind, ended_h, args_json, exit_code)."""
        return pl.DataFrame(
            [
                {
                    "command": command,
                    "started_at": TEST_NOW - timedelta(hours=age_h),
                    "ended_at": None
                    if ended_h is None
                    else TEST_NOW - timedelta(hours=ended_h),
                    "record_kind": kind,
                    "args_json": args_json,
                    "exit_code": exit_code,
                }
                for command, age_h, kind, ended_h, args_json, exit_code in rows
            ],
            schema={
                "command": pl.String,
                "started_at": pl.Datetime("us", "UTC"),
                "ended_at": pl.Datetime("us", "UTC"),
                "record_kind": pl.String,
                "args_json": pl.String,
                "exit_code": pl.Int64,
            },
        )

    def test_only_a_run_of_the_same_work_supersedes(self):
        live = '{"source": "live", "window": "expanding"}'
        synthetic = '{"source": "synthetic", "window": "expanding"}'
        frame = self.work_frame(
            ("backtest", 40, "started", None, live, None),
            ("backtest", 30, "invocation", 29, synthetic, 0),
        )
        assert open_runs(frame, TEST_NOW).select("command", "state").rows() == [
            ("backtest", "abandoned")
        ]
        # A later live backtest, with or without the skip flag, does clear it.
        skipping = (
            '{"skip_if_truth_unchanged": true, "source": "live", "window": "expanding"}'
        )
        cleared = pl.concat(
            [frame, self.work_frame(("backtest", 20, "invocation", 12, skipping, 0))]
        )
        assert open_runs(cleared, TEST_NOW).is_empty()

    def test_shadow_observation_preserves_the_underlying_work(self):
        plain = '{"out":"forecast.json"}'
        observed = '{"out":"forecast.json", "shadow_journal":"trial"}'
        for command in ("predict", "publish"):
            for first, later in ((plain, observed), (observed, plain)):
                frame = self.work_frame(
                    (command, 12, "started", None, first, None),
                    (command, 4, "invocation", 3, later, 0),
                )
                assert open_runs(frame, TEST_NOW).is_empty()

    def test_a_contention_exit_supersedes_nothing(self):
        live = '{"source": "live"}'
        frame = self.work_frame(
            ("backtest", 2, "started", None, live, None),
            ("backtest", 1, "invocation", 1, live, 75),
        )
        assert open_runs(frame, TEST_NOW).select("command", "state").rows() == [
            ("backtest", "running")
        ]

    def test_a_failed_retry_leaves_the_crash_open(self):
        live = '{"source": "live"}'
        frame = self.work_frame(
            ("backtest", 40, "started", None, live, None),
            ("backtest", 30, "invocation", 29, live, 1),
            ("backtest", 20, "stage", 19, live, 70),
        )
        assert open_runs(frame, TEST_NOW).select("command", "state").rows() == [
            ("backtest", "abandoned")
        ]

    def test_a_backtest_with_no_folds_yet_did_its_work(self):
        live = '{"source": "live"}'
        frame = self.work_frame(
            ("backtest", 40, "started", None, live, None),
            ("backtest", 30, "stage", 29, live, 3),
        )
        assert open_runs(frame, TEST_NOW).is_empty()

    def test_a_failure_storm_is_judged_without_a_product_join(self):
        # 6,000 crashed starts and 6,000 failed retries of one command: the
        # old join built their 36 million-row product before filtering.
        live = '{"source": "live"}'
        storm = [
            row
            for minute in range(6_000)
            for row in (
                ("backtest", 30 + minute / 600, "started", None, live, None),
                ("backtest", 30 + minute / 600 - 0.01, "stage", 29, live, 1),
            )
        ]
        frame = self.work_frame(*storm, ("backtest", 1, "invocation", 0.5, live, 0))
        assert open_runs(frame, TEST_NOW).is_empty()
        crashed = self.work_frame(*storm)
        assert open_runs(crashed, TEST_NOW).height == 6_000

    def test_rows_without_arguments_match_on_the_command(self):
        frame = self.work_frame(
            ("maintain", 40, "started", None, None, None),
            ("maintain", 30, "invocation", 22, "{}", 0),
        )
        assert open_runs(frame, TEST_NOW).is_empty()

    def test_ledgers_without_started_rows_have_no_open_runs(self):
        assert open_runs(pl.DataFrame(), TEST_NOW).columns == [
            "command",
            "started_at",
            "state",
        ]
        legacy = self.frame(("predict", 30, "invocation")).drop("record_kind")
        assert open_runs(legacy, TEST_NOW).is_empty()
