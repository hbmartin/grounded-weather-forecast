import json
import subprocess
import sys
from pathlib import Path

import pytest

from grounded_weather_forecast.journal import Fact, JournalError, digest
from grounded_weather_forecast.journal_recovery import Stores, export_dataset
from grounded_weather_forecast.lab_catalog import ingest_evidence


def _calibration(stores):
    key = "a" * 64
    folder = stores.runtime.path.parent / "calibration" / key
    folder.mkdir(parents=True)
    member = folder / "scores_hourly.parquet"
    member.write_bytes(b"retained")
    stores.runtime.commit(
        [
            Fact.json(
                "calibration/" + key,
                "calibration",
                "installed",
                {member.name: digest(member.read_bytes())},
            )
        ]
    )
    return member


def test_recovery_works_after_losing_original_and_moving_backup(tmp_path):
    root = tmp_path / "source"
    original = Stores.create(root, "fixture")
    member = _calibration(original)
    ingest_evidence(original.lab, original.runtime)
    backup = tmp_path / "snapshot"
    original.backup(backup)
    assert not (backup / "runtime.json").exists()
    moved = backup.rename(tmp_path / "offline")
    root.rename(tmp_path / "unavailable")
    path = tmp_path / "restored"
    copy = Stores.restore(moved, path)
    assert Stores.open(path) == copy
    assert (path / member.relative_to(root)).read_bytes() == b"retained"
    for db, prior in ((copy.runtime, original.runtime), (copy.lab, original.lab)):
        assert (
            db.database_id == prior.database_id
            and db.generation == prior.generation + 1
        )
        assert db.verify() == 1
    assert ingest_evidence(copy.lab, copy.runtime) == 1
    assert not (path / "forecast.json").exists()
    with pytest.raises(FileExistsError):
        Stores.restore(moved, path)
    with pytest.raises(JournalError, match="unknown dataset"):
        export_dataset(copy.lab, "never", tmp_path / "missing")
    with pytest.raises(JournalError, match="separate"):
        copy.backup(path / "nested")


def test_incomplete_backup_and_wrong_binding_do_not_enable_writer(tmp_path):
    root = tmp_path / "root"
    stores = Stores.create(root, "fixture")
    member = _calibration(stores)
    snapshot = tmp_path / "backup"
    stores.backup(snapshot)
    destination = tmp_path / "target"
    (snapshot / member.relative_to(root)).write_bytes(b"drift")
    with pytest.raises(JournalError, match="calibration"):
        Stores.restore(snapshot, destination)
    assert not destination.exists()
    changed = stores.lab.binding("lab") | {"path": str(snapshot / "lab.sqlite")}
    (root / "lab.json").write_text(json.dumps(changed))
    with pytest.raises(JournalError, match="outside"):
        Stores.open(root)


def test_snapshot_requires_matching_lineage_and_station(tmp_path):
    stores = Stores.create(tmp_path / "root", "fixture")
    snapshot = tmp_path / "backup"
    stores.backup(snapshot)
    path = snapshot / "snapshot.json"
    status = json.loads(path.read_bytes())
    status["runtime"]["lineage"] = "other"
    path.write_text(json.dumps(status))
    with pytest.raises(JournalError, match="snapshot mismatch"):
        Stores.restore(snapshot, tmp_path / "unused")
    with pytest.raises(JournalError, match="empty station"):
        Stores.create(tmp_path / "unknown", " ")
    other = Stores.create(tmp_path / "other", "other")
    with pytest.raises(JournalError, match="mismatched"):
        Stores(stores.lab, other.runtime).audit()


def test_operator_command(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/option_b.py"
    root = tmp_path / "operator"

    def run(*args):
        return subprocess.run(
            [sys.executable, str(script), "--root", str(root), *args],
            capture_output=True,
            timeout=90,
        )

    created = run("init", "--station", "fixture")
    assert created.returncode == 0, created.stderr
    assert json.loads(created.stdout) == Stores.open(root).audit()
    assert run("init", "--station", "other").returncode == 1
    assert run("audit").stdout == created.stdout
    assert run("replay", "--issue", "2020-01-01T00:00:00Z").returncode == 1
