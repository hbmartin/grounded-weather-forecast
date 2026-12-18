"""Save and restore the served history as one set, across a rollback.

The rollback runbook (docs/launchd/runtime-cutover.md) saves the set before
an older writer runs, and restores it to roll forward, with every job that
writes the history stopped:

    uv run python scripts/history_snapshot.py save --history HISTORY --snapshot SNAP
    uv run python scripts/history_snapshot.py restore --history HISTORY \\
      --snapshot SNAP --away AWAY

The set is ``served_history_set``: the history, its surrogate-issue index,
``served_forecasts/``, ``history_repairs/`` and the notes beside the queue,
each of which may be absent. ``save`` records the set's exact inventory
(every path's type, and every file's size and SHA-256; an absent member as
absent), copies the members that exist, checks the copy against that
inventory, and writes ``COMPLETE`` last. ``restore`` refuses a snapshot
without ``COMPLETE`` or whose content differs from its inventory in any way
(a missing, extra, changed or retyped path), stages the copy beside the live
files and checks it again, then renames every live member into AWAY and the
staged members into place, and checks the result. Each step stops at the
first failure; a failed rename undoes the renames before it, so the live set
is either the old one or the restored one, and when even the undo fails,
where every member is is printed. Both take the history lock without
waiting: a job holding it means the jobs are not stopped.

Shell commands in the runbook did this before, and could report success
after a failed copy or move, accept a snapshot whose save failed, install
files no check covered, split the set on a word boundary in zsh, and lose a
relative snapshot path after changing directory (2026-12-18 reviews).
"""

import argparse
import hashlib
import json
import secrets
import shutil
import stat
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from filelock import Timeout

from grounded_weather_forecast.serve.history import served_history_set
from grounded_weather_forecast.storage import atomic_write_text, locked_path

INVENTORY = "INVENTORY.json"
COMPLETE = "COMPLETE"
ABSENT = "absent"


class SnapshotError(Exception):
    """Why a save or restore stopped."""


class StrandedError(SnapshotError):
    """A restore that stopped with members out of place."""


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


def inventory(root: Path, names: Sequence[str]) -> dict[str, str]:
    """Every member's content under ``root``, path by path; a member that
    does not exist is ``absent``. Only a missing member counts as absent:
    any other error reading it is raised (``Path.exists`` answers ``False``
    for one it cannot stat, on Python 3.14)."""
    entries: dict[str, str] = {}
    for name in names:
        try:
            (root / name).lstat()
        except (FileNotFoundError,):  # noqa: B013 -- absence alone
            entries[name] = ABSENT
            continue
        entries.update(_walk(root, name))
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


def differences(expected: dict[str, str], found: dict[str, str]) -> list[str]:
    """How ``found`` differs from ``expected``, path by path."""
    return [
        f"{path}: expected {expected.get(path, 'nothing')},"
        f" found {found.get(path, 'nothing')}"
        for path in sorted(expected.keys() | found.keys())
        if expected.get(path) != found.get(path)
    ]


def _copy_member(source: Path, target: Path) -> None:
    mode = source.lstat().st_mode
    if stat.S_ISLNK(mode):
        target.symlink_to(source.readlink())
    elif stat.S_ISDIR(mode):
        shutil.copytree(source, target, symlinks=True)
    else:
        shutil.copy2(source, target)


def _check(
    expected: dict[str, str], root: Path, names: Sequence[str], what: str
) -> None:
    if problems := differences(expected, inventory(root, names)):
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise SnapshotError(f"{what} does not match the inventory:\n  {shown}{more}")


def save(history: Path, snapshot: Path) -> dict[str, str]:
    """Copy the set into ``snapshot``, a new directory, and record it."""
    history, snapshot = history.absolute(), snapshot.absolute()
    names = members(history)
    with ExitStack() as stack:
        _hold(stack, history)
        live = inventory(history.parent, names)
        snapshot.mkdir(mode=0o700, parents=True)
        for name in names:
            if live[name] != ABSENT:
                _copy_member(history.parent / name, snapshot / name)
        _check(live, snapshot, names, "the copy")
        recorded = json.dumps(live, indent=1, sort_keys=True)
        atomic_write_text(recorded, snapshot / INVENTORY, durable=True)
        digest = hashlib.sha256(recorded.encode()).hexdigest()
        atomic_write_text(digest + "\n", snapshot / COMPLETE, durable=True)
    return live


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


def restore(history: Path, snapshot: Path, away: Path) -> dict[str, str]:
    """Put the saved set back, moving the live one into ``away``."""
    history, snapshot, away = history.absolute(), snapshot.absolute(), away.absolute()
    names = members(history)
    root = history.parent
    recorded = recorded_inventory(snapshot)
    if sorted(name for name in recorded if "/" not in name) != sorted(names):
        raise SnapshotError(f"{snapshot} saved another set: {sorted(recorded)}")
    _check(recorded, snapshot, names, "the snapshot")
    if away.exists() or away.is_symlink():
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
            _swap(root, staging, away, names, recorded)
        except StrandedError:
            raise  # the staging directory may hold a member
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            if away.is_dir() and not any(away.iterdir()):
                away.rmdir()
            raise
        staging.rmdir()
        _check(recorded, root, names, "the restored set")
    return recorded


def _swap(
    root: Path,
    staging: Path,
    away: Path,
    names: Sequence[str],
    recorded: dict[str, str],
) -> None:
    """Rename every live member into ``away``, then every staged one into
    place; on a failure, undo the renames done, newest first."""
    done: list[tuple[Path, Path]] = []
    try:
        for name in names:
            if _present(root / name):
                _rename(root / name, away / name, done)
        for name in names:
            if recorded[name] != ABSENT:
                _rename(staging / name, root / name, done)
    except OSError as error:
        stranded = _undo(done)
        if stranded:
            raise StrandedError(
                f"a rename failed ({error}), and so did undoing it; with the"
                " jobs still stopped, move each back:\n  "
                + "\n  ".join(f"mv {now} {then}" for now, then in stranded)
            ) from error
        raise SnapshotError(
            f"a rename failed ({error}); the live set is as it was"
        ) from error


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- absence alone
        return False
    return True


def _rename(source: Path, target: Path, done: list[tuple[Path, Path]]) -> None:
    source.rename(target)
    done.append((source, target))


def _undo(done: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """Undo ``done``, newest first; the renames that could not be undone,
    as (where it is now, where it was)."""
    stranded: list[tuple[Path, Path]] = []
    for source, target in reversed(done):
        try:
            target.rename(source)
        except OSError:
            stranded.append((target, source))
    return stranded


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    saving = commands.add_parser("save", help="copy the set into a new snapshot")
    restoring = commands.add_parser("restore", help="put a snapshot's set back")
    for command in (saving, restoring):
        command.add_argument("--history", type=Path, required=True)
        command.add_argument("--snapshot", type=Path, required=True)
    restoring.add_argument("--away", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "save":
            found = save(args.history, args.snapshot)
            verb = f"saved {args.snapshot.absolute()}"
        else:
            found = restore(args.history, args.snapshot, args.away)
            verb = (
                f"restored {args.snapshot.absolute()};"
                f" the replaced set is in {args.away.absolute()}"
            )
    except (SnapshotError, OSError, ValueError) as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 1
    absent = [name for name, kind in found.items() if kind == ABSENT]
    print(f"{verb} ({len(found) - len(absent)} paths; absent: {absent or 'none'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
