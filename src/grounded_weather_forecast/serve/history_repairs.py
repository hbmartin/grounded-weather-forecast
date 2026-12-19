"""Served documents whose history could not be completed when they were served.

``append_history`` queues a document here when its rows or its archive
cannot be written, and completes every queued document, in order, the next
time any document is appended. The hourly wrapper ships the forecast
through Open Sun's publisher, which never appends history, so without the
queue nothing retried the issue it had just shipped (2026-12-17 review).

Each entry keeps the exact served text and the serving build that produced
it, so a repair records the document as it was served, not as the running
build would render it. Its name starts with its place in the publication
order, taken while the history lock is held, so every publication that
failed keeps its own place: keeping one entry per document let a document
served again after another one keep its first place, and the other one won
(2026-12-18 review).
"""

import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from grounded_weather_forecast.storage import atomic_write_text

REPAIR_DIRECTORY = "history_repairs"
# ``archive_before`` of an issue that had no archive when its entry was queued.
ARCHIVE_ABSENT = "absent"
# ``archive_before`` covers the issue's legacy-named files too. Entries
# without it were written before that was recorded (round 11, 513dfb5,
# fingerprinted the canonical name alone), so their ``absent`` may hide a
# legacy file (2026-12-18 review).
ARCHIVE_SCOPE = "issue"
# Why an issue was last held back, beside the queue, when its entry could
# not be rewritten (a read-only queue directory): the alert otherwise kept
# the error from when the entry was queued (2026-12-18 review). Keyed by the
# entry's file name, so a later entry of the issue starts without one.
HELD_BACK_NOTES = "history_repairs.notes.json"
COMPLETED = "completed"
DROPPED = "dropped"
RECORDED = "recorded"  # rows recorded; a later entry archives the issue
ARCHIVE_UNCHANGED = "unchanged"  # completed, and wrote no archive
# ``write_evidence`` of a write this build records: ``f"{WRITE_EVIDENCE}:{stamp}"``
# bound to the exact ``digest@time`` of the staged file it installed (read before
# the install). Binding the stamp prevents an earlier build (such as #249) from
# overwriting ``archive_written`` via ``raw | changes`` while leaving a bare
# version marker intact (2026-12-19 review). An earlier build's record has none,
# and its ``digest@time`` could be another build's file.
WRITE_EVIDENCE = 2


def write_evidence_for(stamp: str) -> str:
    """The ``write_evidence`` token proving this build recorded ``stamp``."""
    return f"{WRITE_EVIDENCE}:{stamp}"


OUTCOMES = (COMPLETED, DROPPED, RECORDED)
_ENTRY_NAME = re.compile(
    r"(?P<sequence>\d{20})--(?P<stem>.+)--(?P<digest>[0-9a-f]{16})\.json"
)


class HistoryRepair(NamedTuple):
    """One queued document; ``document`` is ``None`` when it cannot be used.

    ``sequence`` and ``stem`` come from the entry's name (``None`` for a
    file not named as an entry), so an unreadable entry keeps its place and
    its issue. ``archive_before`` is the digest of the issue's archive when
    the entry was queued (``ARCHIVE_ABSENT`` without one, ``None`` when it
    could not be read). ``error`` is why it was queued; ``last_error`` why
    its issue was held back at the last attempt, and ``last_tried_at`` when
    (``note_attempt``). ``archive_scope`` is ``ARCHIVE_SCOPE`` when
    ``archive_before`` covers the issue's legacy-named files; ``None`` for
    an entry written before that was recorded. ``outcome`` is
    ``"completed"``, ``"dropped"`` or ``"recorded"`` once the entry ran
    (``record_outcome``), so an entry that could not be removed is never run
    again; any other value makes the entry unusable, never finished. A
    completed entry also records ``archive_written``: ``digest@time`` of the
    file it installed, or ``"unchanged"`` when it wrote none; ``None`` for
    one completed before that was recorded. A pending entry's
    ``archive_written`` is the stamp of the file it was about to install
    (``note_archive_write``); a bare digest there, as an earlier build
    noted, says only that a write began. ``write_evidence`` is
    ``write_evidence_for(archive_written)`` when this build recorded a
    timed ``archive_written``; a record without that matching token (from
    an earlier build, or after an earlier build overwrote ``archive_written``)
    proves no write.
    ``time_unread`` marks a ``baseline_unread`` entry queued when the
    archive's bytes were read but not its time: the archive held its
    baseline then, so a different document found later came after it. ``records_outcome`` is
    true for an entry queued by a build that records outcomes: one without
    it may have run already, unrecorded. ``baseline_unread`` marks an entry
    queued while the archive could not be read, for the same document as a
    pending entry, whose baseline it keeps: whether it was served before or
    after a document found in the archive later cannot be told.
    ``archive_stamp`` is ``baseline@time``: the baseline and the
    modification time, in nanoseconds, of the issue's canonical archive
    file when it was queued, when that file existed. The build a rollback
    returns to rewrites the archive at every serving, even with the same
    bytes, so a later time shows a serving the digest cannot.
    """

    path: Path
    sequence: int | None
    stem: str | None
    issue: str | None
    queued_at: str
    serving_build: str | None
    archive_before: str | None
    error: str
    document: str | None
    last_error: str | None = None
    last_tried_at: str | None = None
    archive_scope: str | None = None
    outcome: str | None = None
    records_outcome: bool = False
    baseline_unread: bool = False
    archive_stamp: str | None = None
    archive_written: str | None = None
    time_unread: bool = False
    write_evidence: str | None = None


def repair_directory(history_path: Path) -> Path:
    return history_path.parent / REPAIR_DIRECTORY


def document_digest(text: str) -> str:
    """The digest of a document's text, as its archive's bytes hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def queue_repair(
    history_path: Path,
    *,
    issue: str,
    stem: str,
    document: str,
    serving_build: str | None,
    archive_before: str | None,
    error: str,
    after: int | None,
    baseline_unread: bool = False,
    archive_stamp: str | None = None,
    time_unread: bool = False,
) -> Path:
    """Queue ``document`` after every listed entry; durable once returned.

    ``after`` is the newest listed entry's sequence, ``None`` when the
    queue is empty; the caller holds the history lock and listed the queue,
    so the sequence is the publication order even after the clock steps
    back.
    """
    sequence = max(time.time_ns(), 0 if after is None else after + 1)
    digest = document_digest(document)[:16]
    target = repair_directory(history_path) / f"{sequence:020d}--{stem}--{digest}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "issued_at": issue,
        "queued_at": datetime.now(UTC).isoformat(timespec="microseconds"),
        "serving_build": serving_build,
        "archive_before": archive_before,
        "archive_scope": ARCHIVE_SCOPE,
        "records_outcome": True,
        "error": error,
        "document": document,
    }
    if baseline_unread:
        entry["baseline_unread"] = True
    if archive_stamp is not None:
        entry["archive_stamp"] = archive_stamp
    if time_unread:
        entry["time_unread"] = True
    atomic_write_text(json.dumps(entry, sort_keys=True), target, durable=True)
    return target


def note_attempt(
    repair: HistoryRepair, cause: str, *, now: datetime | None = None
) -> str | None:
    """Record why its issue was held back, and when; best effort, returning
    why the note could not be kept anywhere.

    The alert showed the error from when the entry was queued, long after
    another cause held it back (2026-12-18 review). Nothing else in the
    entry changes, and a failure leaves it as it was. An entry that cannot
    be rewritten (a read-only queue directory) gets its note beside the
    queue instead, in ``HELD_BACK_NOTES``, which ``with_held_back_notes``
    reads (2026-12-18 review).
    """
    moment = (now or datetime.now(UTC)).isoformat(timespec="microseconds")
    try:
        _rewrite(repair, {"last_error": cause, "last_tried_at": moment})
    except (OSError, ValueError) as error:  # a note, never a failure
        entry_error = f"{type(error).__name__}: {error}"
    else:
        return None
    try:
        _note_beside_queue(repair, cause, moment)
    except (OSError, ValueError) as error:
        return f"{entry_error}; beside the queue: {type(error).__name__}: {error}"
    return None


def _note_beside_queue(repair: HistoryRepair, cause: str, moment: str) -> None:
    """Keep the note under the entry's own name: keyed by issue, a later
    entry of the issue showed an earlier entry's note (2026-12-18 review)."""
    notes_path = repair.path.parent.parent / HELD_BACK_NOTES
    queued = _entry_names(repair.path.parent)
    notes = {
        name: note
        for name, note in _held_back_notes(notes_path).items()
        if name in queued
    }
    notes[repair.path.name] = {"last_error": cause, "last_tried_at": moment}
    atomic_write_text(json.dumps(notes, sort_keys=True), notes_path)


def _entry_names(directory: Path) -> set[str]:
    with os.scandir(directory) as entries:
        return {entry.name for entry in entries if entry.name.endswith(".json")}


def retire_held_back_notes(history_path: Path) -> None:
    """Drop the notes beside the queue whose entries are gone, and the file
    once none is left; best effort, every file operation included: a failed
    lookup of the notes file deferred a healthy history append (2026-12-18
    review)."""
    try:
        _retire_notes(history_path)
    except (OSError, ValueError):  # a note, never a failure
        return


def _retire_notes(history_path: Path) -> None:
    notes_path = history_path.parent / HELD_BACK_NOTES
    if not notes_path.exists():
        return
    try:
        queued = _entry_names(repair_directory(history_path))
    except (FileNotFoundError,):  # noqa: B013 -- the queue is empty
        queued = set()
    notes = _held_back_notes(notes_path)
    kept = {name: note for name, note in notes.items() if name in queued}
    if not kept:
        notes_path.unlink(missing_ok=True)
    elif kept != notes:
        atomic_write_text(json.dumps(kept, sort_keys=True), notes_path)


def _held_back_notes(path: Path) -> dict[str, dict[str, str]]:
    """The notes beside the queue; any that cannot be read count as none."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # none written, or none usable: a note
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        key: {"last_error": note["last_error"], "last_tried_at": note["last_tried_at"]}
        for key, note in raw.items()
        if isinstance(note, dict)
        and isinstance(note.get("last_error"), str)
        and isinstance(note.get("last_tried_at"), str)
    }


def with_held_back_notes(
    history_path: Path, repairs: tuple[HistoryRepair, ...]
) -> tuple[HistoryRepair, ...]:
    """``repairs``, each entry's note replaced by a newer one kept beside
    the queue for that entry (``note_attempt``)."""
    notes = _held_back_notes(history_path.parent / HELD_BACK_NOTES)
    if not notes:
        return repairs
    return tuple(_newer_note(repair, notes) for repair in repairs)


def _newer_note(
    repair: HistoryRepair, notes: dict[str, dict[str, str]]
) -> HistoryRepair:
    note = notes.get(repair.path.name)
    if note is None or (repair.last_tried_at or "") >= note["last_tried_at"]:
        return repair
    return repair._replace(
        last_error=note["last_error"], last_tried_at=note["last_tried_at"]
    )


def record_outcome(
    repair: HistoryRepair,
    outcome: str,
    *,
    now: datetime | None = None,
    archive_written: str | None = None,
) -> None:
    """Durably record that ``repair`` ran, and how; raises ``OSError`` or
    ``ValueError`` when it cannot be.

    A retry of entries that ran but could not be removed inferred their
    progress from the archive's digest, which cannot tell where a valid
    A, B, A sequence stands: it rewrote a later archive with an earlier
    document, and recorded a dropped document after newer revisions
    (2026-12-18 review). An entry with an outcome never runs again.
    """
    moment = (now or datetime.now(UTC)).isoformat(timespec="microseconds")
    changes: dict[str, str | None] = {"outcome": outcome, "outcome_at": moment}
    if archive_written is None:
        changes |= {"archive_written": None, "write_evidence": None}
    elif archive_written == ARCHIVE_UNCHANGED:
        changes |= {"archive_written": ARCHIVE_UNCHANGED, "write_evidence": None}
    else:
        changes |= {
            "archive_written": archive_written,
            "write_evidence": write_evidence_for(archive_written),
        }
    _rewrite(repair, changes)


def note_archive_write(repair: HistoryRepair, stamp: str) -> None:
    """Durably record, before a repair installs the archive, the
    ``digest@time`` of the staged file it is about to install
    (``archive_written`` while it is pending); raises ``OSError`` or
    ``ValueError`` when it cannot be, and nothing is installed.

    A repair interrupted after its write, flushing or recording its
    outcome, found its document archived when it ran again and recorded no
    write, so the next entry took the queue's own write for another
    build's, and was dropped (2026-12-18 review)."""
    _rewrite(
        repair,
        {"archive_written": stamp, "write_evidence": write_evidence_for(stamp)},
    )


def rebaseline(repair: HistoryRepair, archive_before: str) -> HistoryRepair:
    """The entry, durably rewritten to expect ``archive_before`` over the
    whole issue (``ARCHIVE_SCOPE``); raises ``OSError`` or ``ValueError``
    when it cannot be."""
    _rewrite(repair, {"archive_before": archive_before, "archive_scope": ARCHIVE_SCOPE})
    return repair._replace(archive_before=archive_before, archive_scope=ARCHIVE_SCOPE)


def _rewrite(repair: HistoryRepair, changes: dict[str, str | None]) -> None:
    """Replace the entry with ``changes`` applied, as durably as it was
    queued: the entry is the only copy of its document, and a note written
    without a sync could lose it in a crash (2026-12-18 review). Keys set
    to ``None`` in ``changes`` are removed; existing ``None`` fields in the
    entry are preserved."""
    raw = json.loads(repair.path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{repair.path} is not a repair entry")
    updated = {
        key: value
        for key, value in (raw | changes).items()
        if not (key in changes and value is None)
    }
    atomic_write_text(json.dumps(updated, sort_keys=True), repair.path, durable=True)


def pending_repairs(history_path: Path) -> tuple[HistoryRepair, ...]:
    """Queued documents in publication order; raises ``OSError`` when unlistable.

    Files not named as entries come last: they have no place in the order.
    """
    directory = repair_directory(history_path)
    try:
        with os.scandir(directory) as entries:
            names = [
                entry.name
                for entry in entries
                if entry.name.endswith(".json") and not entry.name.startswith(".")
            ]
    except (FileNotFoundError,):  # noqa: B013 -- nothing was ever queued
        return ()
    repairs = [_read_repair(directory / name) for name in names]
    return tuple(sorted(repairs, key=_queue_order))


def _queue_order(repair: HistoryRepair) -> tuple[bool, int, str]:
    return repair.sequence is None, repair.sequence or 0, repair.path.name


def remove_repair(repair: HistoryRepair) -> None:
    repair.path.unlink(missing_ok=True)


def _read_repair(path: Path) -> HistoryRepair:
    named = _ENTRY_NAME.fullmatch(path.name)
    sequence = None if named is None else int(named["sequence"])
    stem = None if named is None else named["stem"]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("a repair entry must be a JSON object")
        if named is None:
            raise ValueError("not named as a repair entry")
        return HistoryRepair(
            path=path,
            sequence=sequence,
            stem=stem,
            issue=_text(raw["issued_at"]),
            queued_at=_text(raw["queued_at"]),
            serving_build=_optional_text(raw.get("serving_build")),
            archive_before=_optional_text(raw.get("archive_before")),
            error=str(raw.get("error") or ""),
            document=_text(raw["document"]),
            last_error=_note(raw.get("last_error")),
            last_tried_at=_note(raw.get("last_tried_at")),
            archive_scope=_note(raw.get("archive_scope")),
            outcome=_outcome(raw.get("outcome")),
            records_outcome=raw.get("records_outcome") is True,
            baseline_unread=raw.get("baseline_unread") is True,
            archive_stamp=_note(raw.get("archive_stamp")),
            archive_written=_note(raw.get("archive_written")),
            time_unread=raw.get("time_unread") is True,
            write_evidence=_evidence(raw.get("write_evidence")),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return HistoryRepair(
            path=path,
            sequence=sequence,
            stem=stem,
            issue=None,
            queued_at="",
            serving_build=None,
            archive_before=None,
            error=f"unreadable repair entry: {type(error).__name__}: {error}",
            document=None,
        )


def _outcome(value: object) -> str | None:
    """An entry's recorded outcome. Any other value is malformed, not
    finished: accepted as it was, a mistyped outcome made the next drain
    remove a pending entry without running it (2026-12-18 review)."""
    match value:
        case None:
            return None
        case str() if value in OUTCOMES:
            return value
    raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}, not {value!r}")


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected a string")
    return value


def _optional_text(value: object) -> str | None:
    return None if value is None else _text(value)


def _evidence(value: object) -> str | None:
    """A write-evidence token that is not a string proves no write."""
    return value if isinstance(value, str) else None


def _note(value: object) -> str | None:
    """A note never makes its entry unusable."""
    return value if isinstance(value, str) else None
