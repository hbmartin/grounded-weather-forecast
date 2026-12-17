"""Pure eligibility, chronology, and uncertainty rules for CLI run evidence."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from grounded_weather_forecast.clocks import aware_utc
from grounded_weather_forecast.status import EXIT_NO_FOLDS

STARTED_KIND = "started"
# A started row older than this, with no terminal row, is abandoned. Backtest,
# report and maintain runs have taken up to 9 h; recover and backfill rerun a
# backtest. Nothing else takes 1 h.
_LONG_COMMANDS = frozenset({"backfill", "backtest", "maintain", "recover", "report"})
_LONG_RUN_LIMIT = timedelta(hours=24)
_RUN_LIMIT = timedelta(hours=6)
# Arguments that decide whether a run does its work, not which work it is: a
# scheduled backtest that may skip unchanged truth and a restore that always
# evaluates do the same work.
_NON_WORK_ARGS = frozenset({"skip_if_truth_unchanged"})
_OPEN_RUNS_SCHEMA = pl.Schema(
    {
        "command": pl.String(),
        "started_at": pl.Datetime("us", "UTC"),
        "state": pl.String(),
    }
)


def aware_moment(value: object) -> datetime | None:
    """Compatibility adapter for the shared, strictly aware clock validator."""
    return aware_utc(value)


def eligible_run(row: Mapping[str, Any], command: str | None = None) -> bool:
    return (command is None or row.get("command") == command) and row.get(
        "record_kind"
    ) in (None, "invocation", "stage")


def completed_at(row: Mapping[str, Any], now: datetime) -> datetime | None:
    """Validate relevant evidence; valid incomplete/future runs are excluded."""
    ended = aware_moment(row.get("ended_at"))
    if ended is not None and ended > now:
        return None
    if row.get("exit_code") is not None and type(row["exit_code"]) is not int:
        raise ValueError("invalid_run_exit_code")
    if row.get("failure_kind") is not None and not isinstance(row["failure_kind"], str):
        raise ValueError("invalid_run_failure_kind")
    if row.get("ended_at") is None:
        return None
    if ended is None:
        raise ValueError("invalid_run_ended_at")
    if (started := aware_moment(row.get("started_at"))) is None or started > ended:
        raise ValueError("invalid_run_started_at")
    return ended


@dataclass(frozen=True, slots=True)
class RunAttempt:
    ended_at: datetime
    row: Mapping[str, Any]
    position: int

    @property
    def order(self) -> tuple[datetime, datetime, int]:
        return (
            self.ended_at,
            aware_moment(self.row["started_at"]) or self.ended_at,
            self.position,
        )


@dataclass(frozen=True, slots=True)
class AttemptAssessment:
    attempts: tuple[RunAttempt, ...] = ()
    invalid_ended: tuple[datetime | None, ...] = ()

    @property
    def latest(self) -> RunAttempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def unresolved(self) -> bool:
        latest = self.latest
        return any(
            clock is None or latest is None or clock >= latest.ended_at
            for clock in self.invalid_ended
        )

    @property
    def superseded(self) -> bool:
        return bool(self.invalid_ended) and not self.unresolved


def assess_attempts(
    runs: pl.DataFrame, command: str, now: datetime
) -> AttemptAssessment:
    """Keep damaged relevant rows visible; exact valid ties use ledger order."""
    cutoff = aware_moment(now)
    if cutoff is None:
        raise ValueError("run cutoff must be timezone-aware")
    if runs.is_empty():
        return AttemptAssessment()
    if not {"command", "started_at", "ended_at", "exit_code"}.issubset(runs.columns):
        return AttemptAssessment(invalid_ended=(None,))
    attempts: list[RunAttempt] = []
    invalid: list[datetime | None] = []
    for position, row in enumerate(
        runs.filter(pl.col("command") == command).iter_rows(named=True)
    ):
        if not eligible_run(row, command):
            continue
        try:
            if (ended := completed_at(row, cutoff)) is not None:
                attempts.append(RunAttempt(ended, row, position))
        except (ValueError, TypeError, OverflowError):
            ended = aware_moment(row.get("ended_at"))
            if ended is None or ended <= cutoff:
                invalid.append(ended)
    return AttemptAssessment(
        tuple(sorted(attempts, key=lambda attempt: attempt.order)), tuple(invalid)
    )


def latest_attempt(
    runs: pl.DataFrame, command: str, now: datetime
) -> Mapping[str, Any] | None:
    assessment = assess_attempts(runs, command, now)
    return (
        assessment.latest.row
        if assessment.latest is not None and not assessment.unresolved
        else None
    )


def open_run_limits() -> str:
    """The abandonment limits, as alert and report text."""
    hours = int(_RUN_LIMIT.total_seconds() // 3600)
    long_hours = int(_LONG_RUN_LIMIT.total_seconds() // 3600)
    return f"{hours} h; {long_hours} h for {', '.join(sorted(_LONG_COMMANDS))}"


def work_key(args_json: object) -> str | None:
    """What a run evaluated, from its recorded arguments; ``None`` if unknown."""
    if not isinstance(args_json, str):
        return None
    try:
        arguments = json.loads(args_json)
    except (ValueError,):  # noqa: B013 -- project exception style
        return None
    if not isinstance(arguments, dict):
        return None
    return json.dumps(
        {key: value for key, value in arguments.items() if key not in _NON_WORK_ARGS},
        sort_keys=True,
    )


def _with_work(frame: pl.DataFrame) -> pl.DataFrame:
    if "args_json" not in frame.columns:
        return frame.with_columns(pl.lit(None, dtype=pl.String).alias("_work"))
    return frame.with_columns(
        pl.col("args_json")
        .map_elements(work_key, return_dtype=pl.String, skip_nulls=False)
        .alias("_work")
    )


# Exits that mean the work was done: success, or a backtest with no fold
# to score yet. A failure, a crash or a lock-contention exit (75) did not do
# it, so the run it follows stays open.
_WORK_DONE_EXITS = (0, EXIT_NO_FOLDS)


def _terminal_runs(frame: pl.DataFrame, cutoff: datetime) -> pl.DataFrame:
    """Runs that finished their work by ``cutoff`` and so supersede a start.

    Only a run that did the work counts (``_WORK_DONE_EXITS``). A failed
    retry of a crashed run, such as a storage failure, leaves the crash
    open; so does a run that exited on lock contention, which never started.
    A null exit code is a command that raised or was cancelled (the CLI
    records the exception name instead), so it never supersedes either.
    """
    ended = (
        pl.col("ended_at").is_not_null() & (pl.col("ended_at") <= cutoff)
        if "ended_at" in frame.columns
        else pl.lit(value=True)
    )
    done = (
        pl.col("exit_code").is_in(_WORK_DONE_EXITS).fill_null(value=False)
        if "exit_code" in frame.columns
        else pl.lit(value=True)
    )
    return frame.filter(
        (pl.col("record_kind").is_null() | (pl.col("record_kind") != STARTED_KIND))
        & ended
        & done
    ).select(
        "command",
        pl.col("started_at").alias("_terminal_started"),
        pl.col("_work").alias("_terminal_work"),
    )


def _superseded(starts: pl.DataFrame, terminal: pl.DataFrame) -> pl.DataFrame:
    """Row ids of starts a later finished run of the same work replaced.

    The same work is the same command with the same work-selecting arguments
    (``work_key``); a row without recorded arguments matches on the command
    alone, as every row did before arguments were compared.

    Each start is compared with the newest matching finish, aggregated
    before the join: per command the newest finish of any work and the
    newest without arguments, and per (command, work) the newest. Joining
    every start to every finish of its command first grew as their product,
    which a failure storm (thousands of retries) turned into millions of
    rows.
    """
    finished = pl.col("_terminal_started")
    by_command = terminal.group_by("command").agg(
        finished.max().alias("_any_work"),
        finished.filter(pl.col("_terminal_work").is_null()).max().alias("_no_work"),
    )
    by_work = (
        terminal.filter(pl.col("_terminal_work").is_not_null())
        .group_by("command", "_terminal_work")
        .agg(finished.max().alias("_same_work"))
    )
    newest = (
        pl.when(pl.col("_work").is_null())
        .then(pl.col("_any_work"))
        .otherwise(pl.max_horizontal("_no_work", "_same_work"))
    )
    return (
        starts.join(by_command, on="command", how="left")
        .join(
            by_work,
            left_on=["command", "_work"],
            right_on=["command", "_terminal_work"],
            how="left",
        )
        .filter((newest > pl.col("started_at")).fill_null(value=False))
        .select("_row")
    )


def open_runs(frame: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """Started rows with no terminal row, with ``state`` running or abandoned.

    The ledger replaces a ``started`` row with its terminal row under one
    lock, so any ``started`` row left is a run with no recorded end. Once a
    later run of the same work (``_superseded``) has recorded its end, the
    old row is superseded and no longer listed: the failure it records has
    been followed by a run that did the work. A failed retry or a
    lock-contention exit is not such a run.
    """
    if frame.is_empty() or not {"record_kind", "started_at", "command"}.issubset(
        frame.columns
    ):
        return pl.DataFrame(schema=_OPEN_RUNS_SCHEMA)
    cutoff = aware_moment(now)
    if cutoff is None:
        raise ValueError("open-run cutoff must be timezone-aware")
    limit = (
        pl.when(pl.col("command").is_in(_LONG_COMMANDS))
        .then(pl.lit(_LONG_RUN_LIMIT))
        .otherwise(pl.lit(_RUN_LIMIT))
    )
    with_work = _with_work(frame)
    starts = with_work.filter(pl.col("record_kind") == STARTED_KIND).with_row_index(
        "_row"
    )
    superseded = _superseded(starts, _terminal_runs(with_work, cutoff))
    return (
        starts.join(superseded, on="_row", how="anti")
        .select(
            "command",
            "started_at",
            pl.when(pl.lit(cutoff) - pl.col("started_at") > limit)
            .then(pl.lit("abandoned"))
            .otherwise(pl.lit("running"))
            .alias("state"),
        )
        .sort("started_at")
    )
