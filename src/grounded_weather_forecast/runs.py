"""Rolling ledger of every CLI invocation, for the operator dashboard.

Bounded by age (90 days) and row count (50,000) so the 10-minute `predict`
cadence cannot grow it without limit.

Each invocation writes a ``started`` row at launch, and its terminal row
replaces it under the same lock. A ``started`` row that survives therefore
marks a run that is still going or that died without recording an end (an
OOM kill, a lost volume, a power cut). ``run_health.open_runs`` tells the two
apart by age.
"""

import hashlib
import io
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
from filelock import Timeout

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.run_health import STARTED_KIND
from grounded_weather_forecast.storage import atomic_write_parquet, locked_path

_LOCK_TIMEOUT_SECONDS = 5.0
_LOCK_ATTEMPTS = 3
# Suffixes tried for an unreadable-ledger archive before giving up.
_ARCHIVE_ATTEMPTS = 100
_LOCK_BACKOFF_SECONDS = 0.5
_RETENTION_DAYS = 90
_MAX_ROWS = 50_000
ERROR_DETAIL_MAX_CHARS = 400

RUNS_SCHEMA = pl.Schema(
    {
        "run_id": pl.String(),
        "command": pl.String(),
        "args_json": pl.String(),
        "started_at": pl.Datetime("us", "UTC"),
        "ended_at": pl.Datetime("us", "UTC"),
        "duration_ms": pl.Int64(),
        "exit_code": pl.Int64(),
        "error": pl.String(),
        "dataset_fingerprint": pl.String(),
        "config_fingerprint": pl.String(),
        "code_version": pl.String(),
        "record_kind": pl.String(),
        "parent_run_id": pl.String(),
        "failure_kind": pl.String(),
        "error_detail": pl.String(),
        "failure_details_json": pl.String(),
    }
)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One CLI invocation: what ran, when, and against which artifacts."""

    run_id: str
    command: str
    args_json: str
    started_at: datetime
    ended_at: datetime | None
    exit_code: int | None
    error: str | None
    dataset_fingerprint: str
    config_fingerprint: str
    code_version: str
    record_kind: str = "invocation"
    parent_run_id: str | None = None
    failure_kind: str | None = None
    error_detail: str | None = None
    failure_details_json: str | None = None


def normalize_error_detail(detail: object) -> str | None:
    if detail is None:
        return None
    text = " ".join(str(detail).split())
    if len(text) > ERROR_DETAIL_MAX_CHARS:
        text = text[: ERROR_DETAIL_MAX_CHARS - 3] + "..."
    return text or None


def run_id_for(command: str, started_at: datetime) -> str:
    seed = f"{command}|{started_at.isoformat()}|{os.getpid()}"
    return hashlib.sha256(seed.encode()).hexdigest()[:16]


def runs_path(config: Config) -> Path:
    return config.dataset.dir / "runs.parquet"


def _as_utc(moment: datetime) -> datetime:
    """A timezone-aware UTC instant.

    A naive ``RunRecord`` timestamp used to lose the whole row: ``_to_frame``
    silently reinterpreted it as UTC, then ``prune_runs`` raised SchemaError
    comparing a tz-aware column against a tz-naive literal, and ``append_run``
    swallowed that — so the ledger was never written and nothing said so.
    """
    return (
        moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)
    )


def prune_runs(frame: pl.DataFrame, *, now: datetime) -> pl.DataFrame:
    """Bound the ledger by age, then by row count as a burst backstop.

    A null ``started_at`` has no age to judge, so it is kept and left to the
    row-count backstop rather than silently dropped — ``load_runs`` promises
    that older schemas load null-filled, and pruning must honour that.
    """
    if frame.is_empty():
        return frame
    horizon = _as_utc(now) - timedelta(days=_RETENTION_DAYS)
    return frame.filter(
        pl.col("started_at").is_null() | (pl.col("started_at") >= horizon)
    ).tail(_MAX_ROWS)


@dataclass(frozen=True, slots=True)
class LedgerIssue:
    """Something the caller must report about one ledger append.

    ``recorded`` is true when the row was written anyway, into a new ledger
    because the old one could not be parsed and was moved aside.
    """

    reason: str
    recorded: bool = False


def append_run(
    record: RunRecord, path: Path, *, now: datetime | None = None
) -> LedgerIssue | None:
    """Append one ledger row; return what went wrong, or ``None``.

    Telemetry failures never reach the command, but they are no longer silent:
    the caller reports the returned reason. A busy lock is retried with
    backoff before giving up. The ledger that is there is read strictly: one
    that cannot be opened is left untouched and the row is not recorded, and
    one that cannot be parsed is moved aside, so its rows are never silently
    replaced by this one.
    """
    try:
        fresh = _to_frame(record)
        path.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        return LedgerIssue(f"{type(error).__name__}: {error}")
    for attempt in range(_LOCK_ATTEMPTS):
        if attempt:
            time.sleep(_LOCK_BACKOFF_SECONDS * 2 ** (attempt - 1))
        try:
            note = _rewrite(path, record, fresh, now or datetime.now(tz=UTC))
        except (Timeout,):  # noqa: B013 -- retried below
            continue
        except (OSError, ValueError, pl.exceptions.PolarsError) as error:
            return LedgerIssue(
                " ".join(
                    (
                        f"{type(error).__name__}: {error}",
                        *getattr(error, "__notes__", ()),
                    )
                )
            )
        return None if note is None else LedgerIssue(note, recorded=True)
    return LedgerIssue(f"ledger lock busy after {_LOCK_ATTEMPTS} attempts")


def _rewrite(
    path: Path, record: RunRecord, fresh: pl.DataFrame, now: datetime
) -> str | None:
    """Rewrite the ledger with ``fresh`` added; return a note if one was moved."""
    with locked_path(path, timeout=_LOCK_TIMEOUT_SECONDS):
        existing, archived = _existing_rows(path, now)
        if record.record_kind != STARTED_KIND:
            existing = existing.filter(
                (pl.col("run_id") != record.run_id)
                | (pl.col("record_kind") != STARTED_KIND)
                | pl.col("record_kind").is_null()
            )
        combined = pl.concat([existing, fresh])
        # The whole file is rewritten under the lock anyway, so pruning is
        # free here — and without it the ledger grows without bound at the
        # documented 10-minute `predict` cadence. The horizon comes from
        # the wall clock, never from `record`: one row carrying a skewed
        # future timestamp would otherwise set a horizon in the future and
        # delete every genuinely recent row along with it.
        try:
            atomic_write_parquet(prune_runs(combined, now=now), path)
        except (OSError, ValueError, pl.exceptions.PolarsError) as error:
            if archived is not None:
                error.add_note(f"{archived}; the old ledger was left in place")
            raise
    return None if archived is None else f"{archived} and started a new one"


def _archive_unreadable(path: Path, now: datetime) -> Path:
    """Hard-link the ledger to a name no earlier archive holds.

    ``os.link`` never replaces an existing file, so two quarantines in the
    same microsecond take the next suffix instead of overwriting each
    other. The ledger itself stays in place until its replacement is
    written atomically, so the canonical path is never missing.
    """
    stamp = _as_utc(now).strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(_ARCHIVE_ATTEMPTS):
        suffix = f"-{attempt}" if attempt else ""
        aside = path.with_name(f"{path.stem}.unreadable-{stamp}{suffix}{path.suffix}")
        try:
            os.link(path, aside)
        except (FileExistsError,):  # noqa: B013 -- name taken: try the next
            continue
        return aside
    raise FileExistsError(f"no free archive name for {path} after {_ARCHIVE_ATTEMPTS}")


def _existing_rows(path: Path, now: datetime) -> tuple[pl.DataFrame, str | None]:
    """The ledger's rows, read strictly; call under the ledger lock.

    An absent ledger is empty. An ``OSError`` (permissions, a lost volume,
    an I/O error) propagates so the file is left as it is. A file that reads
    but does not parse is archived under a unique name before it is
    replaced, and the second value says where; the caller says whether the
    replacement was written.
    """
    try:
        return read_runs(path), None
    except (pl.exceptions.PolarsError,) as error:  # noqa: B013 -- unparseable
        aside = _archive_unreadable(path, now)
        return pl.DataFrame(schema=RUNS_SCHEMA), (
            f"could not parse the ledger ({type(error).__name__}: {error}); "
            f"archived it as {aside}"
        )


def read_runs(path: Path) -> pl.DataFrame:
    """Read and normalize the ledger, raising when an existing file is unusable.

    Only a missing file reads as empty. The bytes are read before they are
    parsed, so an I/O error raises ``OSError`` and only a file that reads
    but does not parse raises ``PolarsError``: the writer leaves the first
    alone and archives the second. No ``exists()`` check: on Python 3.14 it
    reports any ``stat`` error, such as EIO, as a missing file.
    """
    try:
        data = path.read_bytes()
    except (FileNotFoundError,):  # noqa: B013 -- project exception style
        return pl.DataFrame(schema=RUNS_SCHEMA)
    frame = pl.read_parquet(io.BytesIO(data))
    missing = [
        pl.lit(None, dtype=dtype).alias(column)
        for column, dtype in RUNS_SCHEMA.items()
        if column not in frame.columns
    ]
    return (
        frame.with_columns(*missing)
        .select(RUNS_SCHEMA.names())
        .cast(RUNS_SCHEMA, strict=False)
    )


def load_runs(path: Path) -> pl.DataFrame:
    """Read the ledger; absent files and older schemas load as null-filled.

    A file that exists but cannot be read also reads as empty, so a corrupt
    ledger never fails a reader. Writers do not use this: ``append_run``
    reads strictly and never replaces rows it could not read.
    """
    try:
        return read_runs(path)
    except (OSError, pl.exceptions.PolarsError):
        return pl.DataFrame(schema=RUNS_SCHEMA)


def _to_frame(record: RunRecord) -> pl.DataFrame:
    started_at = _as_utc(record.started_at)
    ended_at = _as_utc(record.ended_at) if record.ended_at is not None else None
    duration_ms = (
        int((ended_at - started_at).total_seconds() * 1000)
        if ended_at is not None
        else None
    )
    row = {
        "run_id": record.run_id,
        "command": record.command,
        "args_json": record.args_json,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_ms": duration_ms,
        "exit_code": record.exit_code,
        "error": record.error,
        "dataset_fingerprint": record.dataset_fingerprint,
        "config_fingerprint": record.config_fingerprint,
        "code_version": record.code_version,
        "record_kind": record.record_kind,
        "parent_run_id": record.parent_run_id,
        "failure_kind": record.failure_kind,
        "error_detail": (
            normalize_error_detail(record.error_detail)
            if record.error_detail is not None
            else None
        ),
        "failure_details_json": record.failure_details_json,
    }
    return pl.DataFrame([row], schema=RUNS_SCHEMA)
