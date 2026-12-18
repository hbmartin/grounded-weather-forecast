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

``save`` records the set's exact inventory (every path's type, and every
file's size and SHA-256; an absent member as absent), copies the members
that exist, checks the copy, flushes it, and writes ``COMPLETE`` last.
``restore`` refuses a snapshot without ``COMPLETE``, or whose content
differs from its inventory in any way, stages a copy beside the live files
and checks it, then renames every live member into AWAY and the staged
members into place, and checks the result. A failure or an exception at
any point of the swap, its check included, undoes every rename, newest
first; SIGINT, SIGTERM and SIGHUP wait until the swap ends. When an undo
fails, it stops there and prints the moves that remain, in order. Both take
the history lock without waiting: a job holding it means the jobs are not
stopped.

Exit status: 0 done; 1 stopped, with the live set as it was; 3 stopped with
the live set split, and the moves to put it back printed.
"""

import argparse
import errno
import hashlib
import json
import secrets
import shlex
import shutil
import signal
import stat
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import NamedTuple, NoReturn

from filelock import Timeout

from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.serve.history import (
    flush_to_storage,
    served_history_set,
)
from grounded_weather_forecast.storage import locked_path

INVENTORY = "INVENTORY.json"
COMPLETE = "COMPLETE"
ABSENT = "absent"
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
    resolved = path.resolve()
    for name in names:
        member = (history.parent / name).resolve()
        if resolved == member or member in resolved.parents:
            raise SnapshotError(f"{what} {path} is in the served-history set ({name})")


def _apart(snapshot: Path, away: Path) -> None:
    one, other = snapshot.resolve(), away.resolve()
    if one == other or one in other.parents or other in one.parents:
        raise SnapshotError(f"{away} and {snapshot} overlap")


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
        return {relative: f"file {path.stat().st_size} {_digest(path)}"}
    if stat.S_ISDIR(mode):
        entries = {relative: "dir"}
        for child in sorted(entry.name for entry in path.iterdir()):
            entries.update(_walk(root, f"{relative}/{child}"))
        return entries
    raise SnapshotError(f"{path} is not a file, a directory or a link")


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
    expected: dict[str, str], root: Path, names: Sequence[str], what: str
) -> None:
    _raise_differences(differences(expected, inventory(root, names)), what)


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
    found = inventory(snapshot, names)
    _raise_differences(extras + differences(recorded, found), "the snapshot")


def _copy_member(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def _flush_tree(root: Path) -> None:
    """Flush every file and directory under ``root``, deepest first, and
    the directory that holds it."""
    for directory, _, files in root.walk(top_down=False):
        for name in files:
            flush_to_storage(directory / name)
        flush_to_storage(directory)
    flush_to_storage(root.parent)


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
                f"{error}; {snapshot} has no {COMPLETE} and is never restored:"
                " delete it and save again"
            ) from error
        return Outcome(live)


def _fill(
    root: Path, snapshot: Path, names: Sequence[str], live: dict[str, str]
) -> None:
    for name in names:
        if live[name] != ABSENT:
            _copy_member(root / name, snapshot / name)
    _check(live, snapshot, names, "the copy")
    _flush_tree(snapshot)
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


def restore(history: Path, snapshot: Path, away: Path) -> Outcome:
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
            _check(recorded, staging, names, "the staged copy")
            away.mkdir(mode=0o700)
            with _deferred_signals() as received:
                _install(root, staging, away, names, recorded)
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


def _install(
    root: Path,
    staging: Path,
    away: Path,
    names: Sequence[str],
    recorded: dict[str, str],
) -> None:
    """Rename every live member into ``away``, every staged one into place,
    and check the result. Any failure or exception, the check's included,
    undoes every rename: a failed check had reported a stop after the set
    was replaced (2026-12-18 review)."""
    moves: list[Move] = []
    try:
        for name in names:
            if _present(root / name):
                _rename(root / name, away / name, moves)
        for name in names:
            if recorded[name] != ABSENT:
                _rename(staging / name, root / name, moves)
        _check(recorded, root, names, "the restored set")
    except BaseException as error:
        _revert(moves, error, staging)


def _revert(moves: list[Move], error: BaseException, staging: Path) -> NoReturn:
    cause = str(error) or type(error).__name__
    if left := _undo(moves):
        steps = "\n  ".join(
            f"mv {shlex.quote(str(now))} {shlex.quote(str(then))}" for now, then in left
        )
        raise StrandedError(
            f"the restore stopped ({cause}), and so did undoing it, so the live"
            " set is split. With the jobs still stopped, run in this order:\n"
            f"  {steps}\nthen remove {shlex.quote(str(staging))}, which holds"
            " only copies of the snapshot, and run the restore again with a new"
            " --away"
        ) from error
    raise SnapshotError(
        f"the restore stopped ({cause}); every rename was undone, so the live"
        " set is as it was: fix the cause and run the restore again"
    ) from error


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
    on a path the failed undo still held, and the printed move then took
    it away again (2026-12-18 review)."""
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
    restoring = commands.add_parser("restore", help="put a snapshot's set back")
    for command in (saving, restoring):
        command.add_argument("--history", type=Path, required=True)
        command.add_argument("--snapshot", type=Path, required=True)
    restoring.add_argument("--away", type=Path, required=True)
    return parser.parse_args(argv)


def _run(args: argparse.Namespace) -> str:
    match args.command:
        case "where":
            return str(where(args.project))
        case "save":
            outcome = save(args.history, args.snapshot)
            verb = f"saved {args.snapshot.absolute()}"
        case _:
            outcome = restore(args.history, args.snapshot, args.away)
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
