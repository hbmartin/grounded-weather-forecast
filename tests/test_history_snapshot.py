"""``scripts/history_snapshot.py``: the rollback runbook's save and restore
of the served-history set."""

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "history_snapshot.py"
RUNBOOK = ROOT / "docs" / "launchd" / "runtime-cutover.md"
HISTORY_NAME = "predict history.parquet"  # a space must not split the set
INDEX_NAME = "predict history.surrogate-issues.json"
NOTES = "history_repairs.notes.json"


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    return importlib.import_module("history_snapshot")


def _runtime(root: Path) -> Path:
    """A runtime as bf1547e leaves it: no repair queue, no notes file."""
    data = root / "data"
    (data / "served_forecasts").mkdir(parents=True)
    (data / HISTORY_NAME).write_text("history before")
    (data / INDEX_NAME).write_text("[]")
    (data / "served_forecasts" / "2026-03-22T17-00-00_00-00.json").write_text("20")
    return data / HISTORY_NAME


def _roll_back(history: Path) -> None:
    """What an older writer and a queue leave behind."""
    data = history.parent
    history.write_text("history during")
    (data / "served_forecasts" / "2026-03-22T18-00-00_00-00.json").write_text("21")
    (data / "history_repairs").mkdir()
    (data / "history_repairs" / "e.json").write_text("{}")
    (data / NOTES).write_text("{}")


def _members(snapshot, history):
    return snapshot.inventory(history.parent, snapshot.members(history))


def _run(*args, cwd):
    return subprocess.run(  # noqa: S603 -- this interpreter, a local script
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _rolled_back(snapshot, tmp_path):
    """A saved runtime, rolled back; its history and the set meanwhile."""
    history = _runtime(tmp_path)
    snapshot.save(history, tmp_path / "snap")
    _roll_back(history)
    return history, _members(snapshot, history)


def _left_as_it_was(snapshot, history, during, away):
    assert _members(snapshot, history) == during
    assert not away.exists()
    assert not list(history.parent.glob(".restore-*"))


def test_a_rollback_restores_the_set_and_its_absences(tmp_path, snapshot):
    history = _runtime(tmp_path)
    saved = snapshot.save(history, tmp_path / "snap").inventory
    assert [name for name, kind in saved.items() if kind == "absent"] == [
        "history_repairs",
        NOTES,
    ]
    _roll_back(history)
    during = _members(snapshot, history)
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert _members(snapshot, history) == saved
    assert snapshot.inventory(tmp_path / "away", snapshot.members(history)) == during
    assert not list(history.parent.glob(".restore-*"))


def test_relative_snapshot_and_away_survive_the_round_trip(tmp_path):
    """A relative snapshot path resolved against the history directory at
    the final check, after the live files had moved (2026-12-18 review)."""
    history = _runtime(tmp_path)
    saved = _run("save", "--history", str(history), "--snapshot", "snap", cwd=tmp_path)
    assert saved.returncode == 0, saved.stderr
    _roll_back(history)
    restored = _run(
        "restore",
        *("--history", str(history), "--snapshot", "snap", "--away", "away"),
        cwd=tmp_path,
    )
    assert restored.returncode == 0, restored.stderr
    assert history.read_text() == "history before"
    assert (tmp_path / "away" / NOTES).exists()


def test_a_relative_history_is_refused(tmp_path, snapshot, monkeypatch):
    """From another checkout, a relative history named another runtime: the
    save recorded every member absent, and its restore emptied the real one
    (2026-12-18 review)."""
    _runtime(tmp_path)
    monkeypatch.chdir(tmp_path)
    for attempt in (
        lambda: snapshot.save(Path("data") / HISTORY_NAME, tmp_path / "snap"),
        lambda: snapshot.restore(
            Path("data") / HISTORY_NAME, tmp_path / "snap", tmp_path / "away"
        ),
    ):
        with pytest.raises(snapshot.SnapshotError, match="must be absolute"):
            attempt()
    assert not (tmp_path / "snap").exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_where_resolves_the_history_as_the_jobs_do(tmp_path, absolute):
    project = tmp_path / "deployed"
    project.mkdir()
    config = (ROOT / "config.example.toml").read_text()
    configured = 'history_path = "data/predict_history.parquet"'
    assert configured in config
    expected = project / "data" / "predict_history.parquet"
    if absolute:
        expected = tmp_path / "elsewhere" / "history.parquet"
        config = config.replace(configured, f'history_path = "{expected}"')
    (project / "config.toml").write_text(config)
    other = tmp_path / "other-checkout"
    other.mkdir()
    found = _run("where", "--project", "../deployed", cwd=other)
    assert found.returncode == 0, found.stderr
    assert Path(found.stdout.strip()) == expected.absolute()


def test_a_runtime_with_no_history_round_trips(tmp_path, snapshot):
    """A clean runtime has no member at all, and an empty checksum list was
    refused (2026-12-18 review)."""
    history = tmp_path / "data" / HISTORY_NAME
    history.parent.mkdir()
    saved = snapshot.save(history, tmp_path / "snap").inventory
    assert set(saved.values()) == {"absent"}
    _runtime(tmp_path)
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert set(_members(snapshot, history).values()) == {"absent"}


def test_a_save_that_failed_is_never_restored(tmp_path, snapshot, monkeypatch):
    """A failed last copy left a truncated notes file in the snapshot; the
    save exited 1, and the restore installed it (2026-12-18 review)."""
    history = _runtime(tmp_path)
    (history.parent / NOTES).write_text('{"a": 1}')
    real_copy = shutil.copy2

    def truncated(source, target, *args, **kwargs):
        if Path(source).name == NOTES:
            Path(target).write_text('{"a"')
            raise OSError(28, "No space left on device")
        return real_copy(source, target, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "copy2", truncated)
        with pytest.raises(snapshot.SnapshotError, match="delete it and save again"):
            snapshot.save(history, tmp_path / "snap")
    before = _members(snapshot, history)
    with pytest.raises(snapshot.SnapshotError, match="not a completed save"):
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    _left_as_it_was(snapshot, history, before, tmp_path / "away")


def test_a_marker_that_cannot_be_confirmed_is_removed(tmp_path, snapshot, monkeypatch):
    """The directory flush after the marker's rename failed: the save
    exited 1, and the marker it left was restored (2026-12-18 review)."""
    history = _runtime(tmp_path)
    saved = tmp_path / "snap"
    real_flush = snapshot.flush_to_storage

    def failing(target):
        if Path(target) == saved and (saved / "COMPLETE").exists():
            raise OSError(5, "Input/output error")
        real_flush(target)

    with monkeypatch.context() as patched:
        patched.setattr(snapshot, "flush_to_storage", failing)
        with pytest.raises(snapshot.SnapshotError, match="has no COMPLETE"):
            snapshot.save(history, saved)
    assert not (saved / "COMPLETE").exists()
    with pytest.raises(snapshot.SnapshotError, match="not a completed save"):
        snapshot.restore(history, saved, tmp_path / "away")


def test_everything_is_flushed_before_the_marker(tmp_path, snapshot, monkeypatch):
    history = _runtime(tmp_path)
    saved = tmp_path / "snap"
    real_flush = snapshot.flush_to_storage
    flushed: list[Path] = []

    def recording(target):
        if not (saved / "COMPLETE").exists():
            flushed.append(Path(target))
        real_flush(target)

    monkeypatch.setattr(snapshot, "flush_to_storage", recording)
    found = snapshot.save(history, saved).inventory
    copied = {saved / path for path, kind in found.items() if kind != "absent"}
    assert copied <= set(flushed)
    assert {saved, tmp_path, saved / ".INVENTORY.json.pending"} <= set(flushed)


@pytest.mark.parametrize("damage", ["extra", "truncated", "retyped", "top level"])
def test_a_snapshot_unlike_its_inventory_restores_nothing(tmp_path, snapshot, damage):
    """An archive under a second spelling of an issue passed the checksum
    checks, and the restored issue lost every station row to the conflict
    (2026-12-18 review). The snapshot must hold exactly what was saved."""
    history = _runtime(tmp_path)
    saved = tmp_path / "snap"
    snapshot.save(history, saved)
    served = saved / "served_forecasts"
    match damage:
        case "extra":
            (served / "2026-03-22T17:00:00+00:00.json").write_text("21")
        case "truncated":
            (served / "2026-03-22T17-00-00_00-00.json").write_text("2")
        case "retyped":
            (saved / NOTES).mkdir()
        case "top level":
            (saved / "notes.txt").write_text("unrelated")
    _roll_back(history)
    during = _members(snapshot, history)
    with pytest.raises(snapshot.SnapshotError, match="the snapshot does not match"):
        snapshot.restore(history, saved, tmp_path / "away")
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


@pytest.mark.parametrize("linked", ["served_forecasts", "an archive"])
def test_a_linked_member_is_refused(tmp_path, snapshot, linked):
    """Through a linked ``served_forecasts/``, the older writer wrote into
    the live set, the snapshot and AWAY at once, and the restore reported
    success with its documents in place (2026-12-18 review)."""
    history = _runtime(tmp_path)
    served = history.parent / "served_forecasts"
    match linked:
        case "served_forecasts":
            served.rename(tmp_path / "archives")
            served.symlink_to(tmp_path / "archives")
        case "an archive":
            (served / "2026-03-22T19-00-00_00-00.json").symlink_to(tmp_path)
    with pytest.raises(snapshot.SnapshotError, match="holds links"):
        snapshot.save(history, tmp_path / "snap")
    assert not (tmp_path / "snap").exists()


@pytest.mark.parametrize("inside", ["served_forecasts/snap", "history_repairs"])
def test_a_snapshot_inside_the_set_is_refused(tmp_path, snapshot, inside):
    """A snapshot inside ``served_forecasts/`` copied into itself; one at the
    absent ``history_repairs/`` created a live queue holding its inventory
    (2026-12-18 review)."""
    history = _runtime(tmp_path)
    before = _members(snapshot, history)
    with pytest.raises(snapshot.SnapshotError, match="in the served-history set"):
        snapshot.save(history, history.parent / inside)
    assert _members(snapshot, history) == before


def test_away_inside_the_snapshot_is_refused(tmp_path, snapshot):
    history, during = _rolled_back(snapshot, tmp_path)
    away = tmp_path / "snap" / "away"
    with pytest.raises(snapshot.SnapshotError, match="overlap"):
        snapshot.restore(history, tmp_path / "snap", away)
    _left_as_it_was(snapshot, history, during, away)


def _failing_rename(monkeypatch, fails):
    """Make ``Path.rename`` raise what ``fails(source, target, count)``
    returns, if anything."""
    real_rename = Path.rename
    calls = []

    def rename(self, target):
        calls.append(self)
        if (error := fails(self, Path(target), len(calls))) is not None:
            raise error
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)


def test_a_rename_that_fails_midway_puts_the_set_back(tmp_path, snapshot, monkeypatch):
    """A failure on the third move left the history and its index in AWAY
    and the archives live, and the next command mixed the sets (2026-12-18
    review). The renames done are undone, and the restore can run again."""
    history, during = _rolled_back(snapshot, tmp_path)
    away = tmp_path / "away"
    with monkeypatch.context() as patched:
        _failing_rename(
            patched,
            lambda *call: OSError(16, "Resource busy") if call[2] == 3 else None,
        )
        with pytest.raises(snapshot.SnapshotError, match="every rename was undone"):
            snapshot.restore(history, tmp_path / "snap", away)
    _left_as_it_was(snapshot, history, during, away)
    snapshot.restore(history, tmp_path / "snap", away)
    assert history.read_text() == "history before"


def test_an_exception_during_the_swap_puts_the_set_back(
    tmp_path, snapshot, monkeypatch
):
    """A ``KeyboardInterrupt`` after the first rename left the history in
    AWAY and its index live, and the cleanup deleted the staged copies
    (2026-12-18 review)."""
    history, during = _rolled_back(snapshot, tmp_path)
    away = tmp_path / "away"
    with monkeypatch.context() as patched:
        _failing_rename(
            patched, lambda *call: KeyboardInterrupt() if call[2] == 2 else None
        )
        with pytest.raises(snapshot.SnapshotError, match="KeyboardInterrupt"):
            snapshot.restore(history, tmp_path / "snap", away)
    _left_as_it_was(snapshot, history, during, away)


def test_a_signal_during_the_swap_waits_until_it_ends(tmp_path, snapshot, monkeypatch):
    history, _ = _rolled_back(snapshot, tmp_path)
    before = signal.getsignal(signal.SIGINT)

    def interrupt(_source, _target, count):
        if count == 2:
            os.kill(os.getpid(), signal.SIGINT)

    with monkeypatch.context() as patched:
        _failing_rename(patched, interrupt)
        outcome = snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert outcome.notes == (
        "SIGINT arrived during the swap and waited until it ended",
    )
    assert history.read_text() == "history before"
    assert signal.getsignal(signal.SIGINT) is before


def test_a_failed_check_after_the_swap_puts_the_set_back(
    tmp_path, snapshot, monkeypatch
):
    """A check that failed after the swap reported a stop with the
    replacement installed (2026-12-18 review)."""
    history, during = _rolled_back(snapshot, tmp_path)
    real_check = snapshot._check

    def failing(expected, root, names, what):
        if what == "the restored set":
            raise snapshot.SnapshotError("the restored set does not match")
        real_check(expected, root, names, what)

    monkeypatch.setattr(snapshot, "_check", failing)
    with pytest.raises(snapshot.SnapshotError, match="every rename was undone"):
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


def test_an_undo_that_fails_prints_the_moves_that_put_it_back(
    tmp_path, snapshot, monkeypatch, capsys
):
    """An install failed, one undo failed, a later undo renamed the original
    onto the path that undo still held, and the printed move then took the
    original away (2026-12-18 review). The undo stops at its first failure,
    and the moves printed, in order and quoted, put the set back."""
    history, during = _rolled_back(snapshot, tmp_path)

    def stuck(source, target, _count):
        staged = source.parent.name.startswith(".restore-")
        if staged and source.name == "served_forecasts":
            return OSError(16, "Resource busy")
        if target.parent.name.startswith(".restore-") and source.name == INDEX_NAME:
            return OSError(16, "Resource busy")
        return None

    arguments = ["--history", str(history), "--snapshot", str(tmp_path / "snap")]
    with monkeypatch.context() as patched:
        _failing_rename(patched, stuck)
        code = snapshot.main(["restore", *arguments, "--away", str(tmp_path / "a")])
    assert code == 3
    printed = capsys.readouterr().err
    assert printed.startswith("RECOVERY NEEDED:")
    moves = [line.strip() for line in printed.splitlines() if line.startswith("  mv ")]
    assert moves[0].startswith(f"mv '{history.parent / INDEX_NAME}'")
    assert len(moves) == 7
    for move in moves:
        subprocess.run(["/bin/sh", "-c", move], check=True)  # noqa: S603 -- printed moves
    (staging,) = history.parent.glob(".restore-*")
    shutil.rmtree(staging)
    assert _members(snapshot, history) == during
    assert snapshot.main(["restore", *arguments, "--away", str(tmp_path / "b")]) == 0
    assert history.read_text() == "history before"


def test_a_job_holding_the_history_lock_stops_both(tmp_path, snapshot):
    history = _runtime(tmp_path)
    lock = FileLock(history.with_suffix(".parquet.lock"), timeout=0)
    with lock, pytest.raises(snapshot.SnapshotError, match=r"lock .* is held"):
        snapshot.save(history, tmp_path / "snap")
    assert not (tmp_path / "snap").exists()
    snapshot.save(history, tmp_path / "snap")
    _roll_back(history)
    during = _members(snapshot, history)
    with lock, pytest.raises(snapshot.SnapshotError, match=r"lock .* is held"):
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


def test_the_runbook_saves_and_restores_with_the_script():
    text = RUNBOOK.read_text()
    section = text[
        text.index("## Keep history across a rollback") : text.index(
            "## Recover an interrupted prediction"
        )
    ]
    for command in ("where --project", "save --history", "restore --history"):
        assert f"scripts/history_snapshot.py {command}" in section
    assert "sh -eu" not in section


def test_the_inventory_names_every_path(tmp_path, snapshot):
    history = _runtime(tmp_path)
    found = _members(snapshot, history)
    assert found["served_forecasts"] == "dir"
    archive = found["served_forecasts/2026-03-22T17-00-00_00-00.json"]
    assert archive.startswith("file 2 ")
    json.dumps(found)  # recorded as JSON
