import base64
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
from test_journal import document
from grounded_weather_forecast import delivery
from grounded_weather_forecast.delivery import deliver, check_projection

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


def test_restore_local_floor_and_resume_new_delivery(tmp_path):
    stores = Stores.create(tmp_path / "original", "fixture")
    deliver(stores.runtime, "before", document())
    snapshot = tmp_path / "snapshot"
    stores.backup(snapshot)
    root = tmp_path / "recovered"
    recovered = Stores.restore(snapshot, root)
    runtime = recovered.runtime
    prior = runtime.position()
    assert not (root / "forecast.json").exists()
    assert recovered.resume_local() == recovered.resume_local()
    assert (root / "forecast.json").read_bytes() == document().to_json().encode()
    assert runtime.position() == prior and check_projection(runtime) == prior
    assert deliver(runtime, "after", document(12.0)) == "confirmed"
    with pytest.raises(JournalError, match="unadvanced"):
        recovered.resume_local()
    assert (root / "forecast.json").read_bytes() == document(12.0).to_json().encode()
    other = Stores.restore(snapshot, tmp_path / "collision")
    target = other.runtime.path.parent / "forecast.json"
    target.write_bytes(b"foreign")
    with pytest.raises(JournalError, match="conflicts"):
        other.resume_local()
    assert target.read_bytes() == b"foreign"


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


def test_retire_fenced_attempt_requires_reason_and_never_confirms_it(
    tmp_path, monkeypatch
):
    stores = Stores.create(tmp_path / "original", "fixture")
    deliver(stores.runtime, "before", document())
    with monkeypatch.context() as scoped:

        def fail(*args, **kwargs):
            raise OSError("interrupted")

        scoped.setattr(delivery, "atomic_write_text", fail)
        with pytest.raises(OSError):
            deliver(stores.runtime, "lost", document(12.0))
    stores.backup(tmp_path / "backup")
    recovered = Stores.restore(tmp_path / "backup", tmp_path / "copy")
    with pytest.raises(JournalError, match="unresolved"):
        recovered.resume_local()
    position = recovered.runtime.position()
    with pytest.raises(JournalError):
        recovered.retire_local(position, "")
    retired = recovered.retire_local(position, "previous writer stopped")
    assert retired == recovered.retire_local(position, "previous writer stopped")
    with pytest.raises(JournalError, match="conflicting"):
        recovered.retire_local(position, "different")
    assert recovered.runtime.at(retired).data()["outcome"] == "unknown"
    assert recovered.resume_local() < position
    assert (
        tmp_path / "copy/forecast.json"
    ).read_bytes() == document().to_json().encode()
    assert len(list(recovered.runtime.scan(stream="local"))) == 1


def test_operator_compares_all_three_shadow_views(tmp_path):
    from reports.test_publications import REMOTE, payload, receipt
    from grounded_weather_forecast.delivery_views import observe
    from grounded_weather_forecast.serve.history import append_history
    from grounded_weather_forecast.evaluation import serving_identity

    script = Path(__file__).resolve().parents[1] / "scripts/option_b.py"
    operator = runpy.run_path(str(script))
    root = tmp_path / "shadow"

    def run(*args):
        parsed = operator["parser"]().parse_args(["--root", str(root), *args])
        return operator["execute"](parsed)

    run("shadow-init", "--station", "fixture")
    target = tmp_path / "output"
    target.write_text(document().to_json())
    observe(root / "shadow.json", document(), target, "predict")
    history = tmp_path / "history.parquet"
    append_history(document(), history, serving_build=serving_identity())
    public = tmp_path / "public"
    public.mkdir()
    expected = receipt(payload())
    evidence = tmp_path / "receipt.json"
    evidence.write_text(json.dumps(expected))
    (public / "expected.json").write_bytes(
        base64.b64decode(expected["forecast_base64"])
    )
    destination = ("--remote", REMOTE, "--branch", "data")
    compare = (
        "shadow-compare",
        "--history",
        str(history),
        "--public",
        str(public),
        *destination,
    )
    with pytest.raises(JournalError, match="public"):
        run(*compare)
    assert run("shadow-receipt", "--receipt", str(evidence), *destination) == {
        "receipt": 2
    }
    assert run(*compare) == {
        "through": 2,
        "issues": 1,
        "local": 1,
        "station": 1,
        "public": 1,
    }
    observe(root / "shadow.json", document(11.0), target, "predict")
    with pytest.raises(JournalError, match="unconfirmed 1"):
        run(*compare)
    assert run(*compare, "--through", "2")["station"] == 1


def test_operator_resolves_in_place_and_records_proven_refusal(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/option_b.py"
    operator = runpy.run_path(str(script))
    root = tmp_path / "operator"
    runtime = Stores.create(root, "fixture").runtime

    def run(*args):
        parsed = operator["parser"]().parse_args(["--root", str(root), *args])
        return operator["execute"](parsed)

    def lose_confirmation(*args, **kwargs):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_confirm", lose_confirmation)
        with pytest.raises(OSError):
            deliver(runtime, "local", document())
    (attempt,) = run("pending")["pending"]
    assert attempt["request"] == "local"
    assert attempt["candidate_sha256"] == digest((root / "forecast.json").read_bytes())
    resolved = run(
        "resolve-local",
        "--position",
        str(attempt["seq"]),
        "--reason",
        "inspected output",
    )
    assert runtime.at(resolved["resolved"]).fact.kind == "confirmed"
    assert run("rebuild")["projection"] == runtime.position()
    assert (
        run("replay", "--issue", document().issued_at) == document().to_json().encode()
    )
    with pytest.raises(OSError):
        delivery.dispatch(runtime, "local", "publisher", "branch", lose_confirmation)
    pending = run("pending")
    (attempt,) = pending["pending"]
    evidence = {
        "outcome": "not_sent",
        "database_id": pending["database_id"],
        "dispatch": attempt["seq"],
        "authority": "offline publisher",
        "evidence": "record #1, rejected before send",
        **{k: attempt[k] for k in ("request", "branch", "remote", "source_sha256")},
    }
    proof = tmp_path / "refusal.json"
    proof.write_text(json.dumps(evidence))
    response = run(
        "refuse-dispatch", "--position", str(attempt["seq"]), "--evidence", str(proof)
    )
    assert runtime.at(response["refused"]).data() == evidence
    assert not run("pending")["pending"]
    assert not runtime.head("public")


def test_recovery_with_multiple_destinations_allows_local_replay(tmp_path):
    from reports.test_publications import REMOTE
    from test_delivery import _receipt

    source = Stores.create(tmp_path / "source", "fixture")
    doc = document()
    deliver(source.runtime, "first", doc)
    for branch in ("data", "next"):
        delivery.dispatch(
            source.runtime,
            "first",
            REMOTE,
            branch,
            lambda raw, request, name=branch: _receipt(doc, name),
        )
    source.backup(tmp_path / "snapshot")
    root = tmp_path / "restored"
    recovered = Stores.restore(tmp_path / "snapshot", root)
    assert check_projection(recovered.runtime) == recovered.runtime.position()
    script = Path(__file__).resolve().parents[1] / "scripts/option_b.py"
    operator = runpy.run_path(str(script))
    args = operator["parser"]().parse_args(
        ["--root", str(root), "replay", "--issue", doc.issued_at]
    )
    assert operator["execute"](args) == doc.to_json().encode()


def test_refusal_cannot_override_an_unacknowledged_receipt(tmp_path):
    from reports.test_publications import REMOTE
    from test_delivery import _receipt
    from grounded_weather_forecast.delivery_views import confirm_public, unresolved

    runtime = Stores.create(tmp_path / "source", "fixture").runtime
    doc = document()
    deliver(runtime, "publish", doc)
    record = _receipt(doc, "data")

    def crash_after_receipt(raw, request):
        confirm_public(runtime, REMOTE, "data", record, source=raw)
        raise OSError("lost acknowledgement")

    with pytest.raises(OSError):
        delivery.dispatch(runtime, "publish", REMOTE, "data", crash_after_receipt)
    (pending,) = unresolved(runtime, runtime.position())
    evidence = {
        "request": "publish",
        "remote": REMOTE,
        "branch": "data",
        "source_sha256": record["source_sha256"],
        "dispatch": pending.seq,
        "database_id": runtime.database_id,
        "outcome": "not_sent",
        "authority": "offline mock",
        "evidence": "contradictory log entry",
    }
    with pytest.raises(JournalError, match="matching public receipt"):
        delivery.refuse_dispatch(runtime, pending.seq, evidence)
    assert unresolved(runtime, runtime.position()) == (pending,)
    delivery.reconcile(runtime, "publish", REMOTE, "data", record)
    assert not unresolved(runtime, runtime.position())
