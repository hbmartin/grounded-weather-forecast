"""``scripts/history_snapshot.py``: the rollback runbook's save and restore
of the served-history set."""

import hashlib
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import utc
from filelock import FileLock

from grounded_weather_forecast.serve.history import (
    append_history,
    canonical_archive,
)
from grounded_weather_forecast.serve.history_repairs import (
    document_digest,
    queue_repair,
)
from grounded_weather_forecast.serve.schema import (
    DailyPoint,
    Forecast,
    HourlyPoint,
    MinutelyPoint,
)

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


def test_a_flush_that_fails_leaves_the_snapshot_incomplete(
    tmp_path, snapshot, monkeypatch
):
    """Walking the copy to flush it skipped a directory it could not list,
    and the save published ``COMPLETE`` without flushing its archives
    (2026-12-18 review). The flush follows the checked inventory, and any
    failure stops the save."""
    history = _runtime(tmp_path)
    saved = tmp_path / "snap"
    real_flush = snapshot.flush_to_storage

    def failing(target):
        if Path(target) == saved / "served_forecasts":
            raise OSError(5, "Input/output error")
        real_flush(target)

    with monkeypatch.context() as patched:
        patched.setattr(snapshot, "flush_to_storage", failing)
        patched.setattr(Path, "walk", None)  # no listing is needed
        with pytest.raises(snapshot.SnapshotError, match="has no COMPLETE"):
            snapshot.save(history, saved)
    assert not (saved / "COMPLETE").exists()


def test_an_existing_snapshot_is_left_as_it_is(tmp_path, snapshot):
    """Saving again to a completed snapshot failed, and the docs said to
    delete a snapshot after a failed save (2026-12-18 review)."""
    history = _runtime(tmp_path)
    saved = tmp_path / "snap"
    snapshot.save(history, saved)
    complete = (saved / "COMPLETE").read_text()
    with pytest.raises(snapshot.SnapshotError, match="already exists") as raised:
        snapshot.save(history, saved)
    assert "delete" not in str(raised.value)
    assert (saved / "COMPLETE").read_text() == complete
    _roll_back(history)
    snapshot.restore(history, saved, tmp_path / "away")
    assert history.read_text() == "history before"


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


def test_a_case_variant_of_an_absent_member_is_refused(tmp_path, snapshot):
    """On case-insensitive storage, a snapshot at PREDICT HISTORY.PARQUET,
    with the history absent, became a directory at the history's path, and
    the next append found snapshot files there (2026-12-18 review)."""
    history = tmp_path / "data" / HISTORY_NAME
    history.parent.mkdir()
    with pytest.raises(snapshot.SnapshotError, match="in the served-history set"):
        snapshot.save(history, history.parent / HISTORY_NAME.upper())
    assert list(history.parent.iterdir()) == []


def test_a_case_variant_of_the_snapshot_is_refused_as_away(tmp_path, snapshot):
    """A restore from Snapshot to snapshot/away succeeded, and the next one
    refused the snapshot, now holding AWAY (2026-12-18 review)."""
    history, during = _rolled_back(snapshot, tmp_path)
    (tmp_path / "snap").rename(tmp_path / "Snapshot")
    away = tmp_path / "snapshot" / "away"
    with pytest.raises(snapshot.SnapshotError, match="overlap"):
        snapshot.restore(history, tmp_path / "Snapshot", away)
    _left_as_it_was(snapshot, history, during, away)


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


def _stuck(source, target, _count):
    """The third install and then the first undo fail: the set is split."""
    if source.parent.name.startswith(".restore-") and source.name == "served_forecasts":
        return OSError(16, "Resource busy")
    if target.parent.name.startswith(".restore-") and source.name == INDEX_NAME:
        return OSError(16, "Resource busy")
    return None


def _stranded(snapshot, tmp_path, monkeypatch, capsys):
    """A restore stranded by ``_stuck``; the history, the set before it, and
    the recovery plan's path."""
    history, during = _rolled_back(snapshot, tmp_path)
    arguments = ["--history", str(history), "--snapshot", str(tmp_path / "snap")]
    with monkeypatch.context() as patched:
        _failing_rename(patched, _stuck)
        code = snapshot.main(["restore", *arguments, "--away", str(tmp_path / "away")])
    assert code == 3
    printed = capsys.readouterr().err
    assert printed.startswith("RECOVERY NEEDED:")
    assert "mv " not in printed
    plan = tmp_path / "away" / "RECOVERY.json"
    assert f"recover --plan {plan}" in printed
    assert _members(snapshot, history) != during
    return history, during, plan


def _recovered(snapshot, history, during, tmp_path):
    assert _members(snapshot, history) == during
    assert not list(history.parent.glob(".restore-*"))
    assert not (tmp_path / "away").exists()
    restored = snapshot.main(
        [
            "restore",
            "--history",
            str(history),
            "--snapshot",
            str(tmp_path / "snap"),
            "--away",
            str(tmp_path / "away"),
        ]
    )
    assert restored == 0
    assert history.read_text() == "history before"


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes where permissions forbid")
def test_a_recovery_that_fails_stops_and_resumes(
    tmp_path, snapshot, monkeypatch, capsys
):
    """Printed moves run under ``sh`` went on after one failed, the shell
    exited 0, and running them again lost the live index (2026-12-18
    review). Recovery stops at the failure, moving nothing after it, and
    resumes there."""
    history, during, plan = _stranded(snapshot, tmp_path, monkeypatch, capsys)
    split = _members(snapshot, history)
    (staging,) = history.parent.glob(".restore-*")
    staging.chmod(0o500)
    try:
        assert snapshot.main(["recover", "--plan", str(plan)]) == 3
        assert "recovery stopped moving" in capsys.readouterr().err
        assert _members(snapshot, history) == split
    finally:
        staging.chmod(0o700)
    assert snapshot.main(["recover", "--plan", str(plan)]) == 0
    _recovered(snapshot, history, during, tmp_path)


def test_a_recovery_cut_short_resumes_where_it_stopped(
    tmp_path, snapshot, monkeypatch, capsys
):
    history, during, plan = _stranded(snapshot, tmp_path, monkeypatch, capsys)
    with monkeypatch.context() as patched:
        _failing_rename(
            patched,
            lambda *call: OSError(5, "Input/output error") if call[2] == 4 else None,
        )
        assert snapshot.main(["recover", "--plan", str(plan)]) == 3
    assert json.loads(plan.read_text())["done"] == 3
    assert snapshot.main(["recover", "--plan", str(plan)]) == 0
    _recovered(snapshot, history, during, tmp_path)


def test_a_recovery_never_moves_onto_an_occupied_path(
    tmp_path, snapshot, monkeypatch, capsys
):
    """``mv`` onto an existing directory nests the member inside it."""
    history, _, plan = _stranded(snapshot, tmp_path, monkeypatch, capsys)
    now, then = json.loads(plan.read_text())["moves"][0]
    Path(then).mkdir()
    split = _members(snapshot, history)
    assert snapshot.main(["recover", "--plan", str(plan)]) == 3
    assert "both exist" in capsys.readouterr().err
    assert _members(snapshot, history) == split
    assert Path(now).exists()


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
    moment = (history.parent / "served_forecasts/2026-03-22T17-00-00_00-00.json").stat()
    assert archive.endswith(f" mtime {moment.st_mtime_ns}")
    assert " mtime " not in found[HISTORY_NAME]
    json.dumps(found)  # recorded as JSON


def test_restore_gives_archives_their_saved_times(tmp_path, snapshot):
    """The repair queue reads a later archive time as another build serving
    the issue: a snapshot whose archive times changed restored as a success,
    and the next drain dropped the pending forecast (2026-12-18 review)."""
    history = _runtime(tmp_path)
    archive = history.parent / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    saved_time = archive.stat().st_mtime_ns
    snapshot.save(history, tmp_path / "snap")
    copied = tmp_path / "snap" / "served_forecasts" / archive.name
    os.utime(copied, ns=(saved_time, saved_time + 1_000_000_000))
    _roll_back(history)
    os.utime(archive, ns=(saved_time, saved_time + 2_000_000_000))
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert archive.stat().st_mtime_ns == saved_time


def test_a_staged_archive_without_its_time_restores_nothing(
    tmp_path, snapshot, monkeypatch
):
    history, during = _rolled_back(snapshot, tmp_path)
    archive = tmp_path / "snap" / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    moment = archive.stat().st_mtime_ns + 1_000_000_000
    os.utime(archive, ns=(moment, moment))
    monkeypatch.setattr(snapshot, "_retime", lambda *_: None)
    with pytest.raises(snapshot.SnapshotError, match="the staged copy does not match"):
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


def _untimed(entries):
    return {path: kind.split(" mtime ")[0] for path, kind in entries.items()}


def test_a_snapshot_saved_without_times_restores(tmp_path, snapshot):
    """A snapshot from a build that recorded no times (9a2f6f3) failed the
    staged check against the times found (2026-12-18 review). Times are
    compared where the inventory records them; everything else still is."""
    history = _runtime(tmp_path)
    saved = snapshot.save(history, tmp_path / "snap").inventory
    recorded = json.dumps(_untimed(saved), indent=1, sort_keys=True)
    (tmp_path / "snap" / "INVENTORY.json").write_text(recorded)
    (tmp_path / "snap" / "COMPLETE").write_text(
        hashlib.sha256(recorded.encode()).hexdigest() + "\n"
    )
    _roll_back(history)
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert _members(snapshot, history) == saved


def test_a_recovery_plan_without_times_recovers(
    tmp_path, snapshot, monkeypatch, capsys
):
    """A plan written by a build that recorded no times moved every member
    back, then failed its check, and kept failing (2026-12-18 review)."""
    history, during, plan = _stranded(snapshot, tmp_path, monkeypatch, capsys)
    raw = json.loads(plan.read_text())
    raw["before"] = _untimed(raw["before"])
    plan.write_text(json.dumps(raw, indent=1))
    assert snapshot.main(["recover", "--plan", str(plan)]) == 0
    _recovered(snapshot, history, during, tmp_path)


ARCHIVE_NAME = "2026-03-22T17-00-00_00-00.json"


def _stamped_repair(history, archive_name, sequence, document="{}"):
    """Queue a repair of ``archive_name``'s issue stamped with the archive's
    bytes and time, as 9a2f6f3 queued it; its stamp's time."""
    archive = history.parent / "served_forecasts" / archive_name
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    stamped = archive.stat().st_mtime_ns
    stem = archive_name.removesuffix(".json")
    entry = {
        "issued_at": f"{stem[:10]}T{stem[11:19].replace('-', ':')}+00:00",
        "queued_at": "2026-03-22T17:05:00+00:00",
        "archive_before": digest,
        "archive_stamp": f"{digest}@{stamped}",
        "records_outcome": True,
        "error": "OSError: No space left on device",
        "document": document,
    }
    queue = history.parent / "history_repairs"
    queue.mkdir(exist_ok=True)
    name = f"{sequence:020d}--{stem}--{'0' * 16}.json"
    (queue / name).write_text(json.dumps(entry))
    return stamped


def _save_untimed(snapshot, history, tmp_path):
    """Save as 9a2f6f3 did, recording no archive times."""
    saved = snapshot.save(history, tmp_path / "snap").inventory
    recorded = json.dumps(_untimed(saved), indent=1, sort_keys=True)
    (tmp_path / "snap" / "INVENTORY.json").write_text(recorded)
    (tmp_path / "snap" / "COMPLETE").write_text(
        hashlib.sha256(recorded.encode()).hexdigest() + "\n"
    )


def _legacy_save_with_a_stamped_repair(snapshot, tmp_path):
    """A save as 9a2f6f3 made it, with no archive times, of a runtime whose
    queue holds a repair stamped with the archive's time."""
    history = _runtime(tmp_path)
    stamped = _stamped_repair(history, ARCHIVE_NAME, 1)
    _save_untimed(snapshot, history, tmp_path)
    return history, stamped


@pytest.mark.parametrize("resolution", ["stopped", "accepted", "given its time"])
def test_a_retimed_snapshot_without_times_stops_before_the_swap(
    tmp_path, snapshot, resolution
):
    """A 9a2f6f3 save copied without its times restored as a success, and
    the next drain took the archive's new time for another build serving
    the issue and dropped the pending forecast (2026-12-18 review). The
    restore stops before the swap, for an operator to decide."""
    history, stamped = _legacy_save_with_a_stamped_repair(snapshot, tmp_path)
    copied = tmp_path / "snap" / "served_forecasts" / ARCHIVE_NAME
    os.utime(copied, ns=(stamped, stamped + 1_000_000_000))  # as cp -R leaves it
    history.write_text("history during")
    during = _members(snapshot, history)
    arguments = [
        "restore",
        "--history",
        str(history),
        "--snapshot",
        str(tmp_path / "snap"),
        "--away",
        str(tmp_path / "away"),
    ]
    match resolution:
        case "stopped":
            with pytest.raises(
                snapshot.SnapshotError, match="records no archive times"
            ) as stopped:
                snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
            _left_as_it_was(snapshot, history, during, tmp_path / "away")
            _guides_honestly(str(stopped.value))
        case "accepted":
            assert snapshot.main([*arguments, "--accept-archive-times"]) == 0
            assert history.read_text() == "history before"
        case "given its time":
            os.utime(copied, ns=(stamped, stamped))
            assert snapshot.main(arguments) == 0
            archive = history.parent / "served_forecasts" / ARCHIVE_NAME
            assert archive.stat().st_mtime_ns == stamped


def _guides_honestly(message):
    """The copies named keep nanoseconds, and the override is not said to
    decide the repairs: rsync rounds times to the second on macOS, and the
    drain after an accepted restore dropped the stamped entry but held its
    unread retry (2026-12-18 review)."""
    assert "cp -pR, ditto" in message
    assert "rsync -t" not in message
    assert "leaves the usual repair decisions in effect" in message
    assert "the next drain drops those repairs" not in message


HEADINGS = {
    "masked": "In the snapshot at another time, which staging rounded back",
    "copied": "In the snapshot at another time, which staging kept",
    "staged": "In the snapshot at the recorded time, which staging changed",
}


def _sections(message):
    """The listed lines under each heading of a refusal, by kind."""
    found = {}
    kind = None
    for line in message.splitlines():
        if (
            heading := next(
                (k for k, h in HEADINGS.items() if line.startswith(h)), None
            )
        ) is not None:
            kind = heading
            found[kind] = []
        elif line.startswith("  "):
            found[kind].append(line.strip())
    return found


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ("rounded while staged", "staged"),
        ("retimed after the check", "copied"),
        ("a later source rounded to its stamp", "masked"),
    ],
)
def test_a_legacy_archive_retimed_while_staged_stops_before_the_swap(
    tmp_path, snapshot, monkeypatch, change, kind
):
    """Checked in the snapshot alone, a copy rounding times to the second,
    or a source retimed between the check and the copy, restored as a
    success, and the next drain dropped the served forecast; checked in
    the staged copy alone, a snapshot holding a later serving, rounded back
    to the queue's stamp by a coarse copy, restored too, and the next drain
    replaced that serving (2026-12-18 reviews). Both are checked once
    staged, before the swap."""
    history, stamped = _legacy_save_with_a_stamped_repair(snapshot, tmp_path)
    source = tmp_path / "snap" / "served_forecasts"
    if change == "a later source rounded to its stamp":
        os.utime(source / ARCHIVE_NAME, ns=(stamped, stamped + 123_456_789))
    history.write_text("history during")
    during = _members(snapshot, history)
    real_copy = snapshot._copy_member

    def copy(member, target):
        if member == source and change == "retimed after the check":
            os.utime(member / ARCHIVE_NAME, ns=(stamped, stamped + 1))
        real_copy(member, target)
        if member != source:
            return
        match change:
            case "rounded while staged":
                whole = stamped - (stamped % 1_000_000_000 or 1_000_000_000)
                os.utime(target / ARCHIVE_NAME, ns=(whole, whole))
            case "a later source rounded to its stamp":
                os.utime(target / ARCHIVE_NAME, ns=(stamped, stamped))

    monkeypatch.setattr(snapshot, "_copy_member", copy)
    with pytest.raises(
        snapshot.SnapshotError, match="records no archive times"
    ) as raised:
        snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    message = str(raised.value)
    ((listed_kind, (line,)),) = _sections(message).items()
    assert listed_kind == kind
    assert line.startswith(f"served_forecasts/{ARCHIVE_NAME}: ")
    assert f" recorded {stamped}; the snapshot has " in line
    match kind:
        case "staged":
            assert "The snapshot needs no change" in message
            assert "os.utime" not in message
        case "copied":
            _guides_honestly(message)
        case "masked":
            assert "replace a later serving" in message
            assert "--accept-archive-times cannot accept" in message
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


@pytest.mark.parametrize(
    ("change", "allowed"),
    [
        ("a later source rounded to its stamp", False),
        ("rounded while staged", True),
        ("retimed after the check", True),
    ],
)
def test_accept_archive_times_refuses_a_later_source_rounded_to_its_stamp(
    tmp_path, snapshot, monkeypatch, change, allowed
):
    """``--accept-archive-times`` must still refuse a legacy snapshot whose
    archive held another time while staging rounded it back to the repair's
    stamp: installing that staged file would let the next drain replace the
    later serving instead of dropping the repair."""
    history, stamped = _legacy_save_with_a_stamped_repair(snapshot, tmp_path)
    source = tmp_path / "snap" / "served_forecasts"
    if change == "a later source rounded to its stamp":
        os.utime(source / ARCHIVE_NAME, ns=(stamped, stamped + 123_456_789))
    history.write_text("history during")
    during = _members(snapshot, history)
    real_copy = snapshot._copy_member

    def copy(member, target):
        if member == source and change == "retimed after the check":
            os.utime(member / ARCHIVE_NAME, ns=(stamped, stamped + 1))
        real_copy(member, target)
        if member != source:
            return
        match change:
            case "rounded while staged":
                whole = stamped - (stamped % 1_000_000_000 or 1_000_000_000)
                os.utime(target / ARCHIVE_NAME, ns=(whole, whole))
            case "a later source rounded to its stamp":
                os.utime(target / ARCHIVE_NAME, ns=(stamped, stamped))

    monkeypatch.setattr(snapshot, "_copy_member", copy)
    if allowed:
        snapshot.restore(
            history, tmp_path / "snap", tmp_path / "away", accept_archive_times=True
        )
        assert history.read_text() == "history before"
    else:
        with pytest.raises(
            snapshot.SnapshotError, match="--accept-archive-times cannot accept"
        ):
            snapshot.restore(
                history, tmp_path / "snap", tmp_path / "away", accept_archive_times=True
            )
        _left_as_it_was(snapshot, history, during, tmp_path / "away")


def test_retimed_skips_malformed_entry_with_absolute_issued_at(tmp_path, snapshot):
    """A malformed queued repair whose ``issued_at`` is an absolute path must
    not crash ``restore`` with an uncaught ``ValueError`` from ``relative_to``."""
    history = _runtime(tmp_path)
    archive = history.parent / "served_forecasts" / ARCHIVE_NAME
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    stamped = archive.stat().st_mtime_ns
    queue = history.parent / "history_repairs"
    queue.mkdir()
    entry = {
        "issued_at": "/etc/passwd",
        "queued_at": "2026-03-22T17:05:00+00:00",
        "archive_before": digest,
        "archive_stamp": f"{digest}@{stamped}",
        "records_outcome": True,
        "error": "OSError: No space left on device",
        "document": "{}",
    }
    name = f"{1:020d}--2026-03-22T17-00-00_00-00--{'0' * 16}.json"
    (queue / name).write_text(json.dumps(entry))
    saved = snapshot.save(history, tmp_path / "snap").inventory
    recorded = json.dumps(_untimed(saved), indent=1, sort_keys=True)
    (tmp_path / "snap" / "INVENTORY.json").write_text(recorded)
    (tmp_path / "snap" / "COMPLETE").write_text(
        hashlib.sha256(recorded.encode()).hexdigest() + "\n"
    )
    history.write_text("history during")
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    assert history.read_text() == "history before"


LATER_ARCHIVE = "2026-03-22T18-00-00_00-00.json"


def _rounded(moment):
    """``moment`` rounded down to a whole second, never to itself."""
    return moment - (moment % 1_000_000_000 or 1_000_000_000)


@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.parametrize("first", ["masked", "copied"])
def test_a_mixed_batch_lists_each_archive_under_its_own_remedy(
    tmp_path, snapshot, monkeypatch, first, accept
):
    """17:00's archive held a later time in the snapshot, which staging
    rounded back to the stamp (or kept), and 18:00's changed only while
    staged. Both were listed as rounded back to the stamp, under one remedy
    that said to retime 18:00's source, which already had its time
    (2026-12-19 review; CodeRabbit). Each is listed under its own heading
    and remedy; ``--accept-archive-times`` accepts all but the masked one."""
    history = _runtime(tmp_path)
    (history.parent / "served_forecasts" / LATER_ARCHIVE).write_text("21")
    stamped = _stamped_repair(history, ARCHIVE_NAME, 1)
    later = _stamped_repair(history, LATER_ARCHIVE, 2)
    _save_untimed(snapshot, history, tmp_path)
    source = tmp_path / "snap" / "served_forecasts"
    os.utime(source / ARCHIVE_NAME, ns=(stamped, stamped + 123_456_789))
    history.write_text("history during")
    during = _members(snapshot, history)
    real_copy = snapshot._copy_member

    def copy(member, target):
        real_copy(member, target)
        if member != source:
            return
        if first == "masked":
            os.utime(target / ARCHIVE_NAME, ns=(stamped, stamped))
        os.utime(target / LATER_ARCHIVE, ns=(later, _rounded(later)))

    monkeypatch.setattr(snapshot, "_copy_member", copy)
    restoring = (history, tmp_path / "snap", tmp_path / "away")
    if accept and first == "copied":
        snapshot.restore(*restoring, accept_archive_times=True)
        assert history.read_text() == "history before"
        return
    with pytest.raises(snapshot.SnapshotError) as raised:
        snapshot.restore(*restoring, accept_archive_times=accept)
    message = str(raised.value)
    sections = _sections(message)
    assert list(sections) == [first, "staged"]
    (listed,) = sections[first]
    assert listed.startswith(f"served_forecasts/{ARCHIVE_NAME}: ")
    (changed,) = sections["staged"]
    assert changed.startswith(f"served_forecasts/{LATER_ARCHIVE}: ")
    assert f"; the snapshot has {later}, the staged copy {_rounded(later)}" in changed
    retime, staged = message.split(HEADINGS["staged"])
    assert "os.utime" in retime
    assert "os.utime" not in staged
    assert "The snapshot needs no change" in staged
    assert ("cannot accept these" in retime) == (first == "masked")
    _left_as_it_was(snapshot, history, during, tmp_path / "away")


def _forecast(temp, hour=17):
    issued = utc(2026, 3, 22, hour).isoformat()
    return Forecast(
        schema_version=1,
        issued_at=issued,
        latitude=34.28,
        longitude=-117.17,
        dataset_fingerprint="abc123",
        sources=["nws"],
        observation_at=issued,
        minutely=[MinutelyPoint(valid_time=issued, minutes_ahead=1)],
        hourly=[
            HourlyPoint(
                valid_time=utc(2026, 3, 22, hour + 1).isoformat(),
                lead_hours=1.0,
                lead_bucket="1-3h",
                values={"temp_c": temp},
                methods={"temp_c": "grounded_equal_weight"},
            )
        ],
        daily=[
            DailyPoint(
                date_local="2026-03-23",
                lead_days=1,
                values={"temp_max_c": 25.0},
                methods={"temp_max_c": "gbm"},
            )
        ],
        timezone="America/Los_Angeles",
    )


def _served_with_a_retry(tmp_path, *, another):
    """A runtime this build served 20 to, with a pending retry of 20 stamped
    with the archive's bytes and time, and with ``another`` a document
    queued behind it against the same stamp; its archive and the stamp's
    time."""
    history = tmp_path / "data" / HISTORY_NAME
    history.parent.mkdir(parents=True)
    served = _forecast(20.0)
    append_history(served, history, serving_build="a")
    archive = canonical_archive(history, served.issued_at)
    digest = document_digest(served.to_json())
    stamped = archive.stat().st_mtime_ns
    after = None
    for document in [served.to_json()] + ([another.to_json()] if another else []):
        queued = queue_repair(
            history,
            issue=served.issued_at,
            stem=archive.stem,
            document=document,
            serving_build="a",
            archive_before=digest,
            error="OSError: [Errno 5] Input/output error",
            after=after,
            archive_stamp=f"{digest}@{stamped}",
        )
        after = int(queued.name[:20])
    return history, archive, stamped


@pytest.mark.parametrize("kind", ["masked", "copied", "staged"])
def test_a_same_document_retry_restores_whatever_its_time(
    tmp_path, snapshot, monkeypatch, kind
):
    """A pending retry of the very document archived completes without a
    write at any archive time, keeping the archive's bytes and time, yet a
    legacy snapshot whose staging rounded a later time back to its stamp
    was refused even with ``--accept-archive-times`` (2026-12-19 review).
    It restores without the flag, and the next drain completes it."""
    history, archive, stamped = _served_with_a_retry(tmp_path, another=None)
    _save_untimed(snapshot, history, tmp_path)
    copied = tmp_path / "snap" / "served_forecasts" / archive.name
    if kind != "staged":
        os.utime(copied, ns=(stamped, stamped + 123_456_789))
    real_copy = snapshot._copy_member

    def copy(member, target):
        real_copy(member, target)
        if member.name != "served_forecasts":
            return
        staged = target / archive.name
        match kind:
            case "masked":
                os.utime(staged, ns=(stamped, stamped))
            case "staged":
                os.utime(staged, ns=(stamped, _rounded(stamped)))

    monkeypatch.setattr(snapshot, "_copy_member", copy)
    snapshot.restore(history, tmp_path / "snap", tmp_path / "away")
    restored = archive.stat().st_mtime_ns
    seen = []
    append_history(_forecast(20.0, hour=18), history, notify=seen.append)
    assert seen == [
        "completed the queued history of 2026-03-22T17:00:00+00:00 (build a)"
    ]
    assert archive.read_text() == _forecast(20.0).to_json()
    assert archive.stat().st_mtime_ns == restored


def test_another_document_behind_a_same_document_retry_still_stops(
    tmp_path, snapshot, monkeypatch
):
    """The retry's own decision does not turn on the time, but 22's,
    stamped with the same bytes, does: rounded back to its stamp, the next
    drain would archive 22 over a later serving. Only 22 is listed."""
    history, archive, stamped = _served_with_a_retry(tmp_path, another=_forecast(22.0))
    _save_untimed(snapshot, history, tmp_path)
    copied = tmp_path / "snap" / "served_forecasts" / archive.name
    os.utime(copied, ns=(stamped, stamped + 123_456_789))
    real_copy = snapshot._copy_member

    def copy(member, target):
        real_copy(member, target)
        if member.name == "served_forecasts":
            os.utime(target / archive.name, ns=(stamped, stamped))

    monkeypatch.setattr(snapshot, "_copy_member", copy)
    with pytest.raises(snapshot.SnapshotError) as raised:
        snapshot.restore(
            history, tmp_path / "snap", tmp_path / "away", accept_archive_times=True
        )
    sections = _sections(str(raised.value))
    assert list(sections) == ["masked"]
    (listed,) = sections["masked"]
    *_, behind = sorted((history.parent / "history_repairs").iterdir())
    assert f": {behind.name} recorded {stamped};" in listed
