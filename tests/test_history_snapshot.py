"""``scripts/history_snapshot.py``: the rollback runbook's save and restore
of the served-history set."""

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "history_snapshot.py"
RUNBOOK = ROOT / "docs" / "launchd" / "runtime-cutover.md"
HISTORY_NAME = "predict history.parquet"  # a space must not split the set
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
    (data / "predict history.surrogate-issues.json").write_text("[]")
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


def test_a_rollback_restores_the_set_and_its_absences(tmp_path, snapshot):
    history = _runtime(tmp_path)
    saved = snapshot.save(history, tmp_path / "snap")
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


def test_relative_paths_survive_the_whole_round_trip(tmp_path):
    """A relative snapshot path resolved against the history directory at
    the final check, after the live files had moved (2026-12-18 review)."""
    history = _runtime(tmp_path)

    def run(*args):
        return subprocess.run(  # noqa: S603 -- this interpreter, a local script
            [sys.executable, str(SCRIPT), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

    saved = run("save", "--history", str(history), "--snapshot", "snap")
    assert saved.returncode == 0, saved.stderr
    _roll_back(history)
    restored = run(
        "restore", "--history", str(history), "--snapshot", "snap", "--away", "away"
    )
    assert restored.returncode == 0, restored.stderr
    assert (history.parent / HISTORY_NAME).read_text() == "history before"
    assert (tmp_path / "away" / NOTES).exists()


def test_a_runtime_with_no_history_round_trips(tmp_path, snapshot):
    """A clean runtime has no member at all, and an empty checksum list was
    refused (2026-12-18 review)."""
    history = tmp_path / "data" / HISTORY_NAME
    history.parent.mkdir()
    saved = snapshot.save(history, tmp_path / "snap")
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
        with pytest.raises(OSError, match="No space"):
            snapshot.save(history, tmp_path / "snap")
    before = _members(snapshot, history)
    with pytest.raises(snapshot.SnapshotError, match="not a completed save"):
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert _members(snapshot, history) == before
    assert not (tmp_path / "away").exists()


@pytest.mark.parametrize("damage", ["extra", "truncated", "retyped"])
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
    _roll_back(history)
    during = _members(snapshot, history)
    with pytest.raises(snapshot.SnapshotError, match="the snapshot does not match"):
        snapshot.restore(history, saved, tmp_path / "away")
    assert _members(snapshot, history) == during
    assert not (tmp_path / "away").exists()


def test_a_rename_that_fails_midway_puts_the_set_back(tmp_path, snapshot, monkeypatch):
    """A failure on the third move left the history and its index in AWAY
    and the archives live, and the next command mixed the sets (2026-12-18
    review). The renames done are undone, and the restore can run again."""
    history = _runtime(tmp_path)
    snapshot.save(history, tmp_path / "snap")
    _roll_back(history)
    during = _members(snapshot, history)
    real_rename = Path.rename
    calls: list[Path] = []

    def third_fails(self, target):
        calls.append(self)
        if len(calls) == 3:
            raise OSError(16, "Resource busy")
        return real_rename(self, target)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "rename", third_fails)
        with pytest.raises(snapshot.SnapshotError, match="the live set is as it was"):
            snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert _members(snapshot, history) == during
    assert not (tmp_path / "away").exists()
    assert not list(history.parent.glob(".restore-*"))
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert (history.parent / HISTORY_NAME).read_text() == "history before"


def test_an_undo_that_fails_says_where_each_member_is(tmp_path, snapshot, monkeypatch):
    history = _runtime(tmp_path)
    snapshot.save(history, tmp_path / "snap")
    _roll_back(history)
    real_rename = Path.rename
    calls: list[Path] = []

    def stuck(self, target):
        calls.append(self)
        if len(calls) >= 3:
            raise OSError(16, "Resource busy")
        return real_rename(self, target)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "rename", stuck)
        with pytest.raises(snapshot.StrandedError) as raised:
            snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert f"mv {tmp_path / 'away' / HISTORY_NAME} {history}" in str(raised.value)


def test_a_job_holding_the_history_lock_stops_both(tmp_path, snapshot):
    history = _runtime(tmp_path)
    with (
        FileLock(history.with_suffix(".parquet.lock"), timeout=0),
        pytest.raises(snapshot.SnapshotError, match=r"lock .* is held"),
    ):
        snapshot.save(history, tmp_path / "snap")
    assert not (tmp_path / "snap").exists()


def test_the_runbook_saves_and_restores_with_the_script():
    text = RUNBOOK.read_text()
    section = text[
        text.index("## Keep history across a rollback") : text.index(
            "## Recover an interrupted prediction"
        )
    ]
    assert "scripts/history_snapshot.py save" in section
    assert "scripts/history_snapshot.py restore" in section
    assert "sh -eu" not in section


def test_the_inventory_names_every_path(tmp_path, snapshot):
    history = _runtime(tmp_path)
    found = _members(snapshot, history)
    assert found["served_forecasts"] == "dir"
    archive = found["served_forecasts/2026-03-22T17-00-00_00-00.json"]
    assert archive.startswith("file 2 ")
    json.dumps(found)  # recorded as JSON
