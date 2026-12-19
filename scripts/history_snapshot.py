"""Save and restore the served history as one set, across a rollback.

The rollback runbook (docs/launchd/runtime-cutover.md) saves the set before
an older writer runs, and restores it to roll forward, with every job that
writes the history stopped:

    HISTORY=$(uv run python scripts/history_snapshot.py where --project PROJECT)
    uv run python scripts/history_snapshot.py save --history "$HISTORY" --snapshot SNAP
    uv run python scripts/history_snapshot.py restore --history "$HISTORY" \\
      --snapshot SNAP --away AWAY

``where`` prints the history the jobs of PROJECT write, resolved as they
resolve it; ``--history`` must be absolute. The set is
``served_history_set``: the history, its surrogate-issue index,
``served_forecasts/``, ``history_repairs/`` and the notes beside the queue,
each of which may be absent, and none of which may be a link.

``save`` records the set's exact inventory (every path's type, every
file's size and SHA-256, and each archive's modification time in
nanoseconds; an absent member as absent), copies the members that exist,
checks the copy, flushes it, and writes ``COMPLETE`` last. ``restore``
refuses a snapshot without ``COMPLETE``, or whose content differs from its
inventory in any way, stages a copy beside the live files, gives its
archives their recorded times and checks it, times included, then renames
every live member into AWAY and the staged members into place, and checks
the result, times included. Times are compared where the inventory records
them. Where it records none (a save by 9a2f6f3), a queued repair whose
stamp names an archive's bytes at another time, in the snapshot or as
staged, stops the restore before the swap, each archive listed with the
remedy for where its time differs, unless ``--accept-archive-times`` is
given (which still refuses an archive whose snapshot time differed from
the stamp while staging rounded it back to the stamp, since installing it
would hide a later serving). A repair whose document is the archived bytes
is not counted: it completes without a write, whatever the time. A failure or an exception at
any point of the swap, its check included, undoes every rename, newest
first; SIGINT, SIGTERM and SIGHUP wait until the swap ends. When an undo
fails, it stops there and writes the moves that remain to AWAY/RECOVERY.json,
which ``recover --plan`` makes one at a time, each only onto a vacant path,
recording each, stopping at the first failure and resuming there. Every
command takes the history lock without waiting: a job holding it means the
jobs are not stopped. Paths are compared as the file system compares them.

Exit status: 0 done; 1 stopped, with the live set as it was; 3 stopped with
the live set split, and how to recover printed.
"""

import argparse
import errno
import hashlib
import json
import os
import secrets
import shlex
import shutil
import signal
import stat
import sys
import threading
import unicodedata
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import NamedTuple, NoReturn

from filelock import Timeout

from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.serve.history import (
    canonical_archive,
    flush_to_storage,
    queued_repairs,
    served_history_set,
)
from grounded_weather_forecast.serve.history_repairs import (
    HistoryRepair,
    document_digest,
)
from grounded_weather_forecast.storage import atomic_write_text, locked_path

INVENTORY = "INVENTORY.json"
COMPLETE = "COMPLETE"
ABSENT = "absent"
ARCHIVES = "served_forecasts/"  # whose files' times repairs compare
TIMED = " mtime "
RECOVERY_PLAN = "RECOVERY.json"
DEFERRED_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGHUP")
    if hasattr(signal, name)
)
STRANDED_EXIT = 3


class SnapshotError(Exception):
    """Why a save or restore stopped; a restore left the live set as it was."""


class StrandedError(SnapshotError):
    """A restore that stopped with the live set split."""


class Outcome(NamedTuple):
    inventory: dict[str, str]
    notes: tuple[str, ...] = ()


Move = tuple[Path, Path]


class Swap(NamedTuple):
    """A restore's swap: where its staged copies and the replaced set go,
    and the live set's inventory before it, for a recovery plan."""

    history: Path
    staging: Path
    away: Path
    before: dict[str, str]


def where(project: Path) -> Path:
    """The history the jobs of ``project`` write: its configured
    ``[predict] history_path``, a relative one from the project directory,
    where the jobs run with ``--config PROJECT/config.toml``. Resolved from
    another checkout, a relative path named another runtime, and a save
    there recorded every member absent (2026-12-18 review)."""
    project = project.resolve()
    configured = load_config(project / "config.toml").predict.history_path
    return configured if configured.is_absolute() else project / configured


def _history(history: Path) -> Path:
    if not history.is_absolute():
        raise SnapshotError(
            f"--history must be absolute, not {history}: the jobs resolve a"
            " relative history_path from their project directory; take it"
            " from `where --project PROJECT`"
        )
    return history


def _hold(stack: ExitStack, history: Path) -> None:
    """Take the history lock, or stop: a job holds it."""
    try:
        stack.enter_context(locked_path(history, timeout=0))
    except (Timeout,) as error:  # noqa: B013 -- the one refusal expected
        raise SnapshotError(
            f"the history lock of {history} is held: stop every job that"
            " writes the history first"
        ) from error


def members(history: Path) -> tuple[str, ...]:
    """The set's names, all beside the history."""
    paths = served_history_set(history)
    if any(path.parent != history.parent for path in paths):
        raise SnapshotError("the served-history set is not in one directory")
    return tuple(path.name for path in paths)


def _outside(path: Path, history: Path, names: Sequence[str], what: str) -> None:
    """Refuse ``path`` as a member or inside one: a snapshot there copied
    into itself, or created the queue directory (2026-12-18 review)."""
    for name in names:
        if _within(path, history.parent / name):
            raise SnapshotError(
                f"{what} {path} is in the served-history set ({name}), as the"
                " file system compares names"
            )


def _apart(snapshot: Path, away: Path) -> None:
    if _within(away, snapshot) or _within(snapshot, away):
        raise SnapshotError(f"{away} and {snapshot} overlap")


def _within(path: Path, container: Path) -> bool:
    """Whether ``path`` is ``container`` or lies inside it, as the file
    system sees it: one of its existing ancestors is ``container`` itself,
    however spelt, or, for parts not created yet, its names match without
    regard to case or Unicode normalization, as macOS volumes compare them.
    Compared as strings, a case variant of an absent history became a
    snapshot directory at the live history's path, and ``Snapshot/away``
    went inside ``snapshot`` (2026-12-18 review)."""
    path, container = path.resolve(), container.resolve()
    if _present(container):
        identity = _identity(container)
        if any(
            _present(candidate) and _identity(candidate) == identity
            for candidate in (path, *path.parents)
        ):
            return True
    folded = _folded(container)
    return _folded(path)[: len(folded)] == folded


def _identity(path: Path) -> tuple[int, int]:
    found = path.stat()
    return found.st_dev, found.st_ino


def _folded(path: Path) -> tuple[str, ...]:
    return tuple(unicodedata.normalize("NFC", part).casefold() for part in path.parts)


def inventory(root: Path, names: Sequence[str]) -> dict[str, str]:
    """Every member's content under ``root``, path by path; a member that
    does not exist is ``absent``. Only a missing member counts as absent:
    any other error reading it is raised (``Path.exists`` answers ``False``
    for one it cannot stat, on Python 3.14)."""
    entries: dict[str, str] = {}
    for name in names:
        if _present(root / name):
            entries.update(_walk(root, name))
        else:
            entries[name] = ABSENT
    return dict(sorted(entries.items()))


def _walk(root: Path, relative: str) -> dict[str, str]:
    path = root / relative
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        return {relative: f"link {path.readlink()}"}
    if stat.S_ISREG(mode):
        return {relative: _file(path, relative)}
    if stat.S_ISDIR(mode):
        entries = {relative: "dir"}
        for child in sorted(entry.name for entry in path.iterdir()):
            entries.update(_walk(root, f"{relative}/{child}"))
        return entries
    raise SnapshotError(f"{path} is not a file, a directory or a link")


def _file(path: Path, relative: str) -> str:
    """A file's inventory: its size and digest, and an archive's time.

    The repair queue compares an archive's modification time with the one
    its entries recorded, and a later time drops an entry as served again:
    a snapshot whose archive times changed restored as a success, and the
    next drain dropped the pending forecast (2026-12-18 review)."""
    found = path.lstat()
    kind = f"file {found.st_size} {_digest(path)}"
    if not relative.startswith(ARCHIVES):
        return kind
    return f"{kind}{TIMED}{found.st_mtime_ns}"


def _untimed(entries: dict[str, str]) -> dict[str, str]:
    """The inventory without times: what a snapshot must hold, on any
    volume and after any copy; restore gives the times back (``_retime``)."""
    return {path: kind.split(TIMED)[0] for path, kind in entries.items()}


def _retime(root: Path, recorded: dict[str, str]) -> None:
    """Give each archive under ``root`` its recorded modification time."""
    for relative, kind in recorded.items():
        if TIMED in kind:
            target = root / relative
            moment = int(kind.rsplit(TIMED, 1)[1])
            os.utime(target, ns=(target.lstat().st_atime_ns, moment))


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _no_links(found: dict[str, str], holder: str) -> None:
    """Refuse links: saved, a link is the link, not what it names, so the
    older writer wrote through it into the live set, the snapshot and AWAY
    alike, and a restore reported success with its documents in place
    (2026-12-18 review)."""
    if links := [path for path, kind in found.items() if kind.startswith("link ")]:
        raise SnapshotError(
            f"{holder} holds links ({', '.join(links[:5])}): replace each with"
            " what it names first"
        )


def differences(expected: dict[str, str], found: dict[str, str]) -> list[str]:
    """How ``found`` differs from ``expected``, path by path."""
    return [
        f"{path}: expected {expected.get(path, 'nothing')},"
        f" found {found.get(path, 'nothing')}"
        for path in sorted(expected.keys() | found.keys())
        if expected.get(path) != found.get(path)
    ]


def _raise_differences(problems: list[str], what: str) -> None:
    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise SnapshotError(f"{what} does not match the inventory:\n  {shown}{more}")


def _check(
    expected: dict[str, str],
    root: Path,
    names: Sequence[str],
    what: str,
    *,
    timed: bool = True,
) -> None:
    found = inventory(root, names)
    if not timed:
        expected, found = _untimed(expected), _untimed(found)
    _raise_differences(differences(expected, _as_recorded(expected, found)), what)


def _as_recorded(expected: dict[str, str], found: dict[str, str]) -> dict[str, str]:
    """``found``, with a time only where ``expected`` records one. Every
    path, type, size and digest is still compared; a snapshot or recovery
    plan from a build that recorded no times (9a2f6f3) failed every check
    against the times found, and could be neither restored nor recovered
    (2026-12-18 review)."""
    return {
        path: kind if TIMED in expected.get(path, "") else kind.split(TIMED)[0]
        for path, kind in found.items()
    }


def _check_snapshot(
    recorded: dict[str, str], snapshot: Path, names: Sequence[str]
) -> None:
    """The snapshot holds what its inventory records and nothing else, at
    its top level too."""
    kept = {INVENTORY, COMPLETE} | {name for name in names if recorded[name] != ABSENT}
    extras = [
        f"{entry.name}: expected nothing, found it"
        for entry in sorted(snapshot.iterdir())
        if entry.name not in kept
    ]
    found = _untimed(inventory(snapshot, names))
    _raise_differences(extras + differences(_untimed(recorded), found), "the snapshot")


def _copy_member(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def _flush_saved(snapshot: Path, saved: dict[str, str]) -> None:
    """Flush every path the checked inventory records, deepest first, then
    the snapshot and the directory that holds it. Walking the copy instead
    passed over a directory it could not list, and ``COMPLETE`` followed
    without its archives on disk (2026-12-18 review)."""
    copied = [path for path, kind in saved.items() if kind != ABSENT]
    for relative in sorted(copied, key=lambda path: path.count("/"), reverse=True):
        flush_to_storage(snapshot / relative)
    flush_to_storage(snapshot)
    flush_to_storage(snapshot.parent)


def _publish(path: Path, text: str) -> None:
    """Write ``path``, which must not exist: a pending file, flushed, then
    renamed into place, and its directory flushed."""
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("x") as stream:
        stream.write(text)
    flush_to_storage(pending)
    _rename_new(pending, path)
    flush_to_storage(path.parent)


def _discard(path: Path) -> bool:
    """Remove ``path``; whether it is gone."""
    with suppress(OSError):
        path.unlink(missing_ok=True)
    return not _present(path)


def _mark_complete(snapshot: Path, recorded: str) -> None:
    """Write ``COMPLETE`` last, naming the inventory. A failure flushing it
    after the rename left a marker that a restore accepted, though the save
    exited 1 (2026-12-18 review): when its publication fails anywhere, it
    is removed, and a save without one is never restored."""
    marker = snapshot / COMPLETE
    try:
        _publish(marker, hashlib.sha256(recorded.encode()).hexdigest() + "\n")
    except BaseException as error:
        _discard(marker.with_name(f".{COMPLETE}.pending"))
        if not _discard(marker):
            raise SnapshotError(
                f"{COMPLETE} could not be confirmed ({error}), nor removed:"
                f" delete {snapshot}, which must not be restored"
            ) from error
        raise


def save(history: Path, snapshot: Path) -> Outcome:
    """Copy the set into ``snapshot``, a new directory, and record it."""
    history, snapshot = _history(history), snapshot.absolute()
    names = members(history)
    _outside(snapshot, history, names, "the snapshot")
    if _present(snapshot):
        raise SnapshotError(
            f"{snapshot} already exists: save to a new directory. An existing"
            " one is left as it is: it may be a completed save"
        )
    with ExitStack() as stack:
        _hold(stack, history)
        live = inventory(history.parent, names)
        _no_links(live, "the served-history set")
        snapshot.mkdir(mode=0o700, parents=True)
        try:
            _fill(history.parent, snapshot, names, live)
        except (OSError, SnapshotError) as error:
            if _present(snapshot / COMPLETE):
                raise  # it says to delete the snapshot
            raise SnapshotError(
                f"{error}; {snapshot}, which this save created, has no"
                f" {COMPLETE} and is never restored: delete it and save again"
            ) from error
        return Outcome(live)


def _fill(
    root: Path, snapshot: Path, names: Sequence[str], live: dict[str, str]
) -> None:
    for name in names:
        if live[name] != ABSENT:
            _copy_member(root / name, snapshot / name)
    _check(live, snapshot, names, "the copy", timed=False)
    _flush_saved(snapshot, live)
    recorded = json.dumps(live, indent=1, sort_keys=True)
    _publish(snapshot / INVENTORY, recorded)
    _mark_complete(snapshot, recorded)


def recorded_inventory(snapshot: Path) -> dict[str, str]:
    """The inventory a completed save recorded; a save that did not finish
    has no ``COMPLETE`` that names it."""
    try:
        recorded = (snapshot / INVENTORY).read_text()
        complete = (snapshot / COMPLETE).read_text().strip()
    except (FileNotFoundError,) as error:  # noqa: B013 -- named on purpose
        raise SnapshotError(f"{snapshot} is not a completed save: {error}") from None
    if hashlib.sha256(recorded.encode()).hexdigest() != complete:
        raise SnapshotError(f"{snapshot}: {COMPLETE} does not name {INVENTORY}")
    return json.loads(recorded)


def restore(
    history: Path, snapshot: Path, away: Path, *, accept_archive_times: bool = False
) -> Outcome:
    """Put the saved set back, moving the live one into ``away``."""
    history, snapshot, away = _history(history), snapshot.absolute(), away.absolute()
    names = members(history)
    root = history.parent
    _outside(snapshot, history, names, "the snapshot")
    _outside(away, history, names, "AWAY")
    _apart(snapshot, away)
    recorded = recorded_inventory(snapshot)
    if sorted(name for name in recorded if "/" not in name) != sorted(names):
        raise SnapshotError(f"{snapshot} saved another set: {sorted(recorded)}")
    _no_links(recorded, str(snapshot))
    _check_snapshot(recorded, snapshot, names)
    if _present(away):
        raise SnapshotError(f"{away} already exists; give a new directory")
    if away.parent.stat().st_dev != root.stat().st_dev:
        raise SnapshotError(f"{away} must be on the same volume as {root}")
    with ExitStack() as stack:
        _hold(stack, history)
        staging = root / f".restore-{secrets.token_hex(4)}"
        staging.mkdir(mode=0o700)
        try:
            for name in names:
                if recorded[name] != ABSENT:
                    _copy_member(snapshot / name, staging / name)
            _retime(staging, recorded)
            _check(recorded, staging, names, "the staged copy")
            retimed = _retimed(snapshot, staging, history, recorded)
            if retimed.refused(accept_archive_times=accept_archive_times):
                raise SnapshotError(_retimed_message(snapshot, retimed))
            swap = Swap(history, staging, away, inventory(root, names))
            away.mkdir(mode=0o700)
            with _deferred_signals() as received:
                _install(swap, names, recorded)
        except StrandedError:
            raise  # the staging directory may hold a member
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            with suppress(OSError):
                away.rmdir()  # only when empty: nothing moved, or all undone
            raise
        with suppress(OSError):
            staging.rmdir()
        held = tuple(
            f"{signal.Signals(number).name} arrived during the swap and waited"
            " until it ended"
            for number in received
        )
        return Outcome(recorded, held)


class _Mismatch(NamedTuple):
    """A pending repair whose stamp names the bytes an archive holds, where
    the inventory records no time, at another time than the stamp's: in the
    snapshot, as staged, or both."""

    archive: str
    entry: str
    stamped: str
    in_snapshot: str
    as_staged: str

    def kind(self) -> str:
        """``masked``, ``copied`` or ``staged`` (``_Retimed``)."""
        match (self.in_snapshot == self.stamped, self.as_staged == self.stamped):
            case (False, True):
                return "masked"
            case (False, False):
                return "copied"
            case _:
                return "staged"

    def line(self) -> str:
        return (
            f"{self.archive}: {self.entry} recorded {self.stamped}; the snapshot"
            f" has {self.in_snapshot}, the staged copy {self.as_staged}"
        )


class _Retimed(NamedTuple):
    """The mismatches found before the swap, by where the time differs.

    ``masked``: the snapshot holds another time, and staging rounded it
    back to the stamp. Installed, it would let the next drain replace a
    later serving instead of dropping the repair, so even
    ``--accept-archive-times`` refuses it. ``copied``: the snapshot holds
    another time, and the staged copy kept it. ``staged``: the snapshot
    holds the stamp's time, and staging changed it. Each has its own remedy:
    one listing and one remedy for a mixed batch named archives "rounded
    back" whose staged time differed, and told the operator to retime
    sources that already had the stamp's time (2026-12-19 review).
    """

    masked: tuple[_Mismatch, ...] = ()
    copied: tuple[_Mismatch, ...] = ()
    staged: tuple[_Mismatch, ...] = ()

    def refused(self, *, accept_archive_times: bool) -> bool:
        """Whether the restore stops before the swap."""
        return bool(self.masked) or (
            not accept_archive_times and bool(self.copied or self.staged)
        )


def _retimed(
    snapshot: Path, staging: Path, history: Path, recorded: dict[str, str]
) -> _Retimed:
    """Pending repairs in the inventory-verified staged copy whose stamp
    names the bytes their archive holds at another time than it has in the
    snapshot or as staged, where the inventory records no time to give back.

    A save by 9a2f6f3 recorded no times while its entries recorded stamps:
    copied without its times (``cp -R``), it restored as a success, and the
    next drain took the new times for another build serving the issue and
    dropped the pending forecast (2026-12-18 review). Giving the archive
    the stamp's time would hide a republication that did happen, so the
    restore stops for an operator. Both are checked once staged, just
    before the swap: the staged copy alone was rounded by a coarse copy
    back to the stamp of a snapshot that held a later serving, and the
    snapshot alone missed a time the staging copy changed, or a source
    retimed after its check (2026-12-18 reviews)."""
    if not any(
        name.startswith(ARCHIVES) and kind.startswith("file ") and TIMED not in kind
        for name, kind in recorded.items()
    ):
        return _Retimed()
    saved = staging / history.name
    found = [
        mismatch
        for entry in queued_repairs(saved)
        if (mismatch := _mismatch(snapshot, staging, saved, recorded, entry))
        is not None
    ]
    return _Retimed(
        masked=tuple(mismatch for mismatch in found if mismatch.kind() == "masked"),
        copied=tuple(mismatch for mismatch in found if mismatch.kind() == "copied"),
        staged=tuple(mismatch for mismatch in found if mismatch.kind() == "staged"),
    )


def _mismatch(
    snapshot: Path,
    staging: Path,
    saved: Path,
    recorded: dict[str, str],
    entry: HistoryRepair,
) -> _Mismatch | None:
    """How ``entry``'s stamp disagrees with its archive's time, where the
    next drain's decision for it turns on that time; ``None`` otherwise.

    An entry whose document is the archived bytes completes without a
    write at any time, leaving the archive's bytes and time as they are:
    refused when staging rounded a later time back to its stamp, a safe
    same-document retry could not be restored (2026-12-19 review)."""
    if entry.outcome is not None or entry.archive_stamp is None or not entry.issue:
        return None
    archive = canonical_archive(saved, entry.issue)
    if not archive.is_relative_to(staging):
        return None
    relative = archive.relative_to(staging).as_posix()
    kind = recorded.get(relative, "")
    stamped, _, moment = entry.archive_stamp.rpartition("@")
    if TIMED in kind or kind.split()[2:3] != [stamped]:
        return None  # its time is given back, or the stamp names other bytes
    if entry.document is not None and document_digest(entry.document) == stamped:
        return None
    mismatch = _Mismatch(
        archive=relative,
        entry=entry.path.name,
        stamped=moment,
        in_snapshot=str((snapshot / relative).lstat().st_mtime_ns),
        as_staged=str(archive.lstat().st_mtime_ns),
    )
    if mismatch.in_snapshot == mismatch.as_staged == moment:
        return None
    return mismatch


_SET_TIME = (
    "uv run python -c 'import os, sys; os.utime(sys.argv[1],"
    " ns=(int(sys.argv[2]),) * 2)' ARCHIVE TIME"
)
_GIVE_RECORDED_TIME = (
    "If no other build served these issues after the repairs were queued,"
    f" give each archive in the snapshot its recorded time ({_SET_TIME}) and"
    " restore again."
)
# A heading and a remedy for each kind, in ``_Retimed``'s field order.
_SECTIONS = (
    (
        "In the snapshot at another time, which staging rounded back to the stamp:",
        "Restored so, the next drain would see the stamp's time and replace a"
        " later serving instead of dropping the repair, so"
        " --accept-archive-times cannot accept these. Restore onto a volume"
        f" that keeps nanosecond times. {_GIVE_RECORDED_TIME}",
    ),
    (
        "In the snapshot at another time, which staging kept (a copy that"
        " does not keep times to the nanosecond changes them: cp -R; rsync,"
        " which rounds them to the second on macOS):",
        "Restore the original snapshot, or a copy made with nanosecond times"
        f" (cp -pR, ditto). {_GIVE_RECORDED_TIME} If another build did serve"
        " them, --accept-archive-times restores the times as they are and"
        " leaves the usual repair decisions in effect: the next drain takes"
        " each such archive as served again, dropping a stamped entry and"
        " holding an unread retry of it for an operator.",
    ),
    (
        "In the snapshot at the recorded time, which staging changed (a"
        " volume or copy that rounds times):",
        "The snapshot needs no change: restore onto a volume that keeps"
        " nanosecond times. --accept-archive-times would install the changed"
        " time, and the next drain would take each for another build serving"
        " the issue.",
    ),
)


def _retimed_message(snapshot: Path, retimed: _Retimed) -> str:
    """Each kind of mismatch found, listed under its own heading with its
    own remedy."""
    sections = [
        f"{heading}\n  " + "\n  ".join(each.line() for each in found) + f"\n{remedy}"
        for (heading, remedy), found in zip(_SECTIONS, retimed, strict=True)
        if found
    ]
    return (
        f"{snapshot} records no archive times, and queued repairs recorded"
        " another time for the bytes these archives hold. Nothing was moved;"
        " restored with a changed time, the next drain would take it for"
        " another build serving the issue.\n" + "\n".join(sections)
    )


@contextmanager
def _deferred_signals() -> Iterator[list[int]]:
    """Hold SIGINT, SIGTERM and SIGHUP until the block ends, noting each:
    an interrupt between two renames split the set, and the cleanup then
    deleted the staged copies (2026-12-18 review)."""
    received: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield received
        return
    previous = {
        number: signal.signal(number, lambda number, _: received.append(number))
        for number in DEFERRED_SIGNALS
    }
    try:
        yield received
    finally:
        for number, handler in previous.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)


def _install(swap: Swap, names: Sequence[str], recorded: dict[str, str]) -> None:
    """Rename every live member into ``away``, every staged one into place,
    and check the result. Any failure or exception, the check's included,
    undoes every rename: a failed check had reported a stop after the set
    was replaced (2026-12-18 review)."""
    root = swap.history.parent
    moves: list[Move] = []
    try:
        for name in names:
            if _present(root / name):
                _rename(root / name, swap.away / name, moves)
        for name in names:
            if recorded[name] != ABSENT:
                _rename(swap.staging / name, root / name, moves)
        _check(recorded, root, names, "the restored set")
    except BaseException as error:
        _revert(swap, moves, error)


def _revert(swap: Swap, moves: list[Move], error: BaseException) -> NoReturn:
    cause = str(error) or type(error).__name__
    if left := _undo(moves):
        raise StrandedError(
            f"the restore stopped ({cause}), and so did undoing it, so the live"
            f" set is split. {_recovery(swap, left)}"
        ) from error
    raise SnapshotError(
        f"the restore stopped ({cause}); every rename was undone, so the live"
        " set is as it was: fix the cause and run the restore again"
    ) from error


def _recovery(swap: Swap, left: list[Move]) -> str:
    """Write the plan that puts the set back, and say how to run it.

    Printed ``mv`` commands had no guard: run under ``sh``, a failed move
    let the later ones go on, the shell exited 0, and running them again
    lost the live index; an occupied target nests a directory inside it
    (2026-12-18 review). ``recover`` moves only onto a vacant path, records
    each move, stops at the first failure, and resumes there."""
    plan = {
        "history": str(swap.history),
        "staging": str(swap.staging),
        "away": str(swap.away),
        "before": swap.before,
        "moves": [[str(now), str(then)] for now, then in left],
        "done": 0,
    }
    text = json.dumps(plan, indent=1)
    path = swap.away / RECOVERY_PLAN
    command = "uv run python scripts/history_snapshot.py recover --plan"
    try:
        atomic_write_text(text, path, durable=True)
    except (OSError,) as error:  # noqa: B013 -- the plan goes on stderr instead
        return (
            f"Its recovery plan could not be written to {path} ({error}): save"
            " the plan below as a file outside the history's directory and,"
            f" with the jobs still stopped, run `{command} FILE`:\n{text}"
        )
    return (
        f"With the jobs still stopped, run:\n  {command} {shlex.quote(str(path))}\n"
        "It moves each member back only onto a vacant path, stops at the"
        " first move that fails, and resumes there when run again; then run"
        " the restore again"
    )


def recover(plan_path: Path) -> Outcome:
    """Put back the set a stranded restore split, from its plan."""
    plan_path = plan_path.absolute()
    plan = json.loads(plan_path.read_text())
    history = _history(Path(plan["history"]))
    names = members(history)
    with ExitStack() as stack:
        _hold(stack, history)
        moves = [(Path(now), Path(then)) for now, then in plan["moves"]]
        for index in range(int(plan["done"]), len(moves)):
            now, then = moves[index]
            try:
                _move_back(now, then)
                plan["done"] = index + 1
                atomic_write_text(json.dumps(plan, indent=1), plan_path, durable=True)
            except (OSError, SnapshotError) as error:
                raise StrandedError(
                    f"recovery stopped moving {now} to {then} ({error}); no later"
                    " move was made: fix the cause and run the same command"
                    " again, which resumes there"
                ) from error
        try:
            _check(plan["before"], history.parent, names, "the recovered set")
        except SnapshotError as error:
            raise StrandedError(f"{error}\n{plan['staging']} is kept") from error
        shutil.rmtree(plan["staging"])
        _discard(plan_path)
        with suppress(OSError):
            Path(plan["away"]).rmdir()
    return Outcome(plan["before"])


def _move_back(now: Path, then: Path) -> None:
    """One move of a recovery plan. Its first move left to make may have
    been made already, before the plan recorded it."""
    match _present(now), _present(then):
        case True, False:
            _rename_new(now, then)
        case False, True:
            return
        case both, _:
            raise SnapshotError("both exist" if both else "neither exists")


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- absence alone
        return False
    return True


def _rename_new(source: Path, target: Path) -> None:
    """Rename ``source`` to ``target``, which must not exist: a rename
    replaces an existing file without a word."""
    if _present(target):
        raise FileExistsError(errno.EEXIST, "already exists", str(target))
    source.rename(target)


def _rename(source: Path, target: Path, moves: list[Move]) -> None:
    _rename_new(source, target)
    moves.append((source, target))


def _undo(moves: list[Move]) -> list[Move]:
    """Undo ``moves``, newest first. At the first that cannot be undone,
    stop, and return it and the older ones as (where it is now, where it
    goes), in the order to move them: going on had put a live member back
    on a path the failed undo still held, and the move left to make then
    took it away again (2026-12-18 review)."""
    for index in range(len(moves) - 1, -1, -1):
        source, target = moves[index]
        try:
            _rename_new(target, source)
        except (OSError,):  # noqa: B013 -- stops the undo
            return [(now, then) for then, now in reversed(moves[: index + 1])]
    return []


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    locating = commands.add_parser("where", help="print the jobs' history path")
    locating.add_argument("--project", type=Path, required=True)
    saving = commands.add_parser("save", help="copy the set into a new snapshot")
    restoring = commands.add_parser(
        "restore",
        help="put a snapshot's set back",
        description=(
            "Put a snapshot's set back: stage a copy beside the live files,"
            " give its archives their recorded times and check it, then swap"
            " it in by rename with undo. A snapshot that records no archive"
            " times (a save by 9a2f6f3) is checked against its queued"
            " repairs, in the snapshot and as staged: where a pending"
            " repair's stamp names an archive's bytes at another time, the"
            " restore stops before the swap and lists each archive under"
            " its remedy. A repair whose document is the archived bytes is"
            " not counted."
        ),
    )
    for command in (saving, restoring):
        command.add_argument("--history", type=Path, required=True)
        command.add_argument("--snapshot", type=Path, required=True)
    restoring.add_argument("--away", type=Path, required=True)
    restoring.add_argument(
        "--accept-archive-times",
        action="store_true",
        help=(
            "for a snapshot without recorded times: restore its archives at"
            " the times they have once staged, even where a pending repair"
            " recorded another, leaving the next drain to take each as"
            " served again; still refused where the snapshot holds another"
            " time and staging rounded it back to the repair's stamp, since"
            " the next drain would then replace that later serving"
        ),
    )
    recovering = commands.add_parser(
        "recover", help="put back a set a stranded restore split"
    )
    recovering.add_argument("--plan", type=Path, required=True)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> str:
    match args.command:
        case "where":
            return str(where(args.project))
        case "save":
            outcome = save(args.history, args.snapshot)
            verb = f"saved {args.snapshot.absolute()}"
        case "recover":
            outcome = recover(args.plan)
            verb = "recovered the set as it was before the restore; run it again"
        case _:
            outcome = restore(
                args.history,
                args.snapshot,
                args.away,
                accept_archive_times=args.accept_archive_times,
            )
            verb = (
                f"restored {args.snapshot.absolute()};"
                f" the replaced set is in {args.away.absolute()}"
            )
    for note in outcome.notes:
        print(f"note: {note}", file=sys.stderr)
    found = outcome.inventory
    absent = [name for name, kind in found.items() if kind == ABSENT]
    return f"{verb} ({len(found) - len(absent)} paths; absent: {absent or 'none'})"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        print(_run(args))
    except StrandedError as error:
        print(f"RECOVERY NEEDED: {error}", file=sys.stderr)
        return STRANDED_EXIT
    except (SnapshotError, OSError, ValueError) as error:  # ConfigError too
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
