import base64
import hashlib
import importlib.util
import json
import runpy
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import polars as pl
import pytest
from filelock import Timeout
from test_journal import document

from grounded_weather_forecast import delivery
from grounded_weather_forecast.dataset.matrix import (
    DatasetManifest,
    DatasetPaths,
    FileInfo,
)
from grounded_weather_forecast.delivery import check_projection, deliver
from grounded_weather_forecast.journal import (
    BusyError,
    Fact,
    Journal,
    JournalError,
    digest,
)
from grounded_weather_forecast.journal_recovery import Stores, export_dataset
from grounded_weather_forecast.lab_catalog import (
    Artifact,
    ingest_evidence,
)
from grounded_weather_forecast.lab_catalog import (
    generation as register_generation,
)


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

        def fail(*_args, **_kwargs):
            raise OSError("interrupted")

        scoped.setattr(delivery, "atomic_write_text", fail)
        with pytest.raises(OSError, match="interrupted"):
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


def _load_option_b():
    script = Path(__file__).resolve().parents[1] / "scripts/option_b.py"
    spec = importlib.util.spec_from_file_location("option_b", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _register_dataset(stores: Stores, work_dir: Path):
    roles = [field.name for field in fields(DatasetPaths) if field.name != "manifest"]
    paths = DatasetPaths.in_dir(work_dir)
    work_dir.mkdir(parents=True)
    files: dict[str, FileInfo] = {}
    members: dict[str, Artifact] = {}
    for idx, role in enumerate(roles, start=1):
        target = getattr(paths, role)
        pl.DataFrame({"role": [role] * idx, "v": list(range(idx))}).write_parquet(
            target
        )
        artifact = Artifact.read(target)
        members[role] = artifact
        files[role] = FileInfo(rows=idx, sha256_16=artifact.sha256[:16])
    fingerprint = hashlib.sha256(
        json.dumps(
            {name: [info.rows, info.sha256_16] for name, info in files.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    manifest_doc = DatasetManifest(
        created_at="2026-08-01T12:00:00+00:00",
        sources=("nws",),
        snapshots=1,
        files=files,
        fingerprint=fingerprint,
        truth_snapshot_at="2026-08-01T12:00:00+00:00",
    )
    manifest_dict = json.loads(manifest_doc.to_json())
    register_generation(stores.lab, manifest_dict, members)
    return fingerprint, manifest_dict, paths


def test_export_dataset_happy_path_and_guards(tmp_path):
    stores = Stores.create(tmp_path / "stores", "fixture")
    fingerprint, manifest_dict, source_paths = _register_dataset(
        stores, tmp_path / "source_data"
    )
    roles = [field.name for field in fields(DatasetPaths) if field.name != "manifest"]
    assert len(roles) == 8

    exported = tmp_path / "exported"
    export_dataset(stores.lab, fingerprint, exported)
    dest_paths = DatasetPaths.in_dir(exported)
    assert dest_paths.manifest.is_file()
    assert json.loads(dest_paths.manifest.read_bytes()) == manifest_dict
    for role in roles:
        assert (
            getattr(dest_paths, role).read_bytes()
            == getattr(source_paths, role).read_bytes()
        )

    # Destination inside lab root is rejected before creating output.
    with pytest.raises(JournalError, match="separate, fresh root"):
        export_dataset(stores.lab, fingerprint, stores.lab.path.parent / "inside")

    # Tampered retained object file is rejected before publishing manifest.json.
    gen_event = stores.lab.get("generation/" + fingerprint)
    assert gen_event is not None
    refs = gen_event.data()["objects"]
    retained_obj = Path(Artifact(**refs["truth_minute"]).local(stores.lab).path)
    original_bytes = retained_obj.read_bytes()
    tampered_out = tmp_path / "tampered_out"
    try:
        pl.DataFrame({"role": ["tampered"], "v": [999]}).write_parquet(retained_obj)
        with pytest.raises(JournalError, match="artifact identity changed"):
            export_dataset(stores.lab, fingerprint, tampered_out)
        assert not (tampered_out / "manifest.json").exists()
    finally:
        retained_obj.write_bytes(original_bytes)

    # Corrupted row count in manifest is caught during export.
    bad_rows_fp = "aaaa1111bbbb2222"
    bad_rows_manifest = json.loads(json.dumps(manifest_dict))
    bad_rows_manifest["fingerprint"] = bad_rows_fp
    bad_rows_manifest["files"]["truth_minute"]["rows"] = 999
    stores.lab.commit(
        [
            Fact.json(
                "dataset/" + bad_rows_fp, "datasets", "dataset", bad_rows_manifest
            ),
            Fact.json(
                "generation/" + bad_rows_fp,
                "generations",
                "generation",
                {"objects": refs, "dataset": bad_rows_fp},
            ),
        ]
    )
    bad_rows_out = tmp_path / "bad_rows_out"
    with pytest.raises(JournalError, match="dataset changed during restore"):
        export_dataset(stores.lab, bad_rows_fp, bad_rows_out)
    assert not (bad_rows_out / "manifest.json").exists()

    # Fingerprint mismatch against verified files is rejected.
    wrong_fp = "0123456789abcdef"
    wrong_fp_manifest = json.loads(json.dumps(manifest_dict))
    wrong_fp_manifest["fingerprint"] = wrong_fp
    stores.lab.commit(
        [
            Fact.json("dataset/" + wrong_fp, "datasets", "dataset", wrong_fp_manifest),
            Fact.json(
                "generation/" + wrong_fp,
                "generations",
                "generation",
                {"objects": refs, "dataset": wrong_fp},
            ),
        ]
    )
    wrong_fp_out = tmp_path / "wrong_fp_out"
    with pytest.raises(JournalError, match="wrong generation"):
        export_dataset(stores.lab, wrong_fp, wrong_fp_out)
    assert not (wrong_fp_out / "manifest.json").exists()


def test_restore_from_read_only_media_and_omits_recovery_manifest(tmp_path):
    original = Stores.create(tmp_path / "original", "fixture")
    _calibration(original)
    fingerprint, manifest_dict, _ = _register_dataset(original, tmp_path / "ds")
    deliver(original.runtime, "before", document())
    ingest_evidence(original.lab, original.runtime)
    snapshot = tmp_path / "readonly_snapshot"
    original.backup(snapshot)
    assert (snapshot / "recovery.json").is_file()
    for lock_file in snapshot.glob("*.writer.lock"):
        lock_file.unlink()
    before_entries = sorted(
        p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*")
    )

    files = [p for p in snapshot.rglob("*") if p.is_file()]
    dirs = sorted(
        [snapshot, *(p for p in snapshot.rglob("*") if p.is_dir())],
        key=lambda p: len(p.parts),
        reverse=True,
    )
    try:
        for file_path in files:
            file_path.chmod(0o400)
        for dir_path in dirs:
            dir_path.chmod(0o500)

        dest = tmp_path / "restored"
        restored = Stores.restore(snapshot, dest)
        assert Stores.open(dest) == restored
        assert not (dest / "recovery.json").exists()
        assert (dest / "restored.json").is_file()
        assert (
            sorted(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*"))
            == before_entries
        )
        assert not (snapshot / "lab.sqlite.writer.lock").exists()
        assert not (snapshot / "runtime.sqlite.writer.lock").exists()
        assert restored.resume_local() == restored.runtime.head("local").seq
        assert (dest / "forecast.json").read_bytes() == document().to_json().encode()
        exported = tmp_path / "exported_after_ro"
        export_dataset(restored.lab, fingerprint, exported)
        assert json.loads((exported / "manifest.json").read_bytes()) == manifest_dict
    finally:
        for dir_path in reversed(dirs):
            dir_path.chmod(0o700)
        for file_path in files:
            file_path.chmod(0o600)


def test_post_restore_advance_still_allows_restore_operations(tmp_path, monkeypatch):
    stores = Stores.create(tmp_path / "original", "fixture")
    deliver(stores.runtime, "before", document())
    with monkeypatch.context() as scoped:

        def fail(*_args, **_kwargs):
            raise OSError("interrupted")

        scoped.setattr(delivery, "atomic_write_text", fail)
        with pytest.raises(OSError, match="interrupted"):
            deliver(stores.runtime, "lost", document(12.0))
    snapshot = tmp_path / "snapshot"
    stores.backup(snapshot)
    dest = tmp_path / "restored"
    recovered = Stores.restore(snapshot, dest)
    assert not (dest / "recovery.json").exists()
    unresolved_pos = recovered.runtime.position()
    restored_gen = recovered.runtime.generation

    advanced_runtime = recovered.runtime.advance()
    assert advanced_runtime.generation == restored_gen + 1
    advanced = Stores(recovered.lab, advanced_runtime)

    assert advanced._restore_point() == unresolved_pos
    retired = advanced.retire_local(unresolved_pos, "fenced again before recovery")
    assert advanced.runtime.at(retired).data()["outcome"] == "unknown"
    resumed = advanced.resume_local()
    assert resumed < unresolved_pos
    assert (dest / "forecast.json").read_bytes() == document().to_json().encode()

    # A restore point claiming a future generation (> runtime.generation) is rejected.
    restored_path = dest / "restored.json"
    point = json.loads(restored_path.read_bytes())
    point["generation"] = advanced_runtime.generation + 1
    restored_path.write_text(json.dumps(point))
    with pytest.raises(JournalError, match="invalid restore point"):
        advanced._restore_point()


def test_operator_rejects_symlinked_shadow_binding_and_empty_public_unless_allowed(
    tmp_path,
):
    from reports.test_publications import REMOTE, payload, receipt
    from grounded_weather_forecast.delivery_views import observe
    from grounded_weather_forecast.evaluation import serving_identity
    from grounded_weather_forecast.serve.history import append_history

    option_b = _load_option_b()
    root = tmp_path / "shadow"

    def run(*args):
        parsed = option_b.parser().parse_args(["--root", str(root), *args])
        return option_b.execute(parsed)

    run("shadow-init", "--station", "fixture")
    target = tmp_path / "output"
    target.write_text(document().to_json())
    observe(root / "shadow.json", document(), target, "predict")
    history = tmp_path / "history.parquet"
    append_history(document(), history, serving_build=serving_identity())
    public = tmp_path / "public"
    public.mkdir()
    compare = (
        "shadow-compare",
        "--history",
        str(history),
        "--public",
        str(public),
        "--remote",
        REMOTE,
        "--branch",
        "data",
    )
    with pytest.raises(JournalError, match="no public payloads found"):
        run(*compare)
    assert run(*compare, "--allow-empty-public") == {
        "through": 1,
        "local": 1,
        "station": 1,
        "public": 0,
        "issues": 1,
    }

    # Replace shadow.json with a symlink; both read and write shadow commands reject it.
    outside = tmp_path / "real-shadow.json"
    (root / "shadow.json").rename(outside)
    (root / "shadow.json").symlink_to(outside)
    before_pos = Journal.bound(outside, "runtime", "shadow").position()
    evidence = tmp_path / "receipt.json"
    evidence.write_text(json.dumps(receipt(payload())))
    with pytest.raises(JournalError, match="separate shadow installation"):
        run(
            "shadow-receipt",
            "--receipt",
            str(evidence),
            "--remote",
            REMOTE,
            "--branch",
            "data",
        )
    with pytest.raises(JournalError, match="separate shadow installation"):
        run(*compare, "--allow-empty-public")
    assert Journal.bound(outside, "runtime", "shadow").position() == before_pos

    # Symlinked --root is also rejected on shadow-init before creating anything.
    alias = tmp_path / "shadow-alias"
    alias.symlink_to(tmp_path / "never-created")
    parsed_init = option_b.parser().parse_args(
        ["--root", str(alias), "shadow-init", "--station", "fixture"]
    )
    with pytest.raises(JournalError, match="invalid station or shadow root"):
        option_b.execute(parsed_init)
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("directory", [".cache", "site", "docs"])
def test_operator_rejects_repo_build_and_docs_directories(tmp_path, directory):
    option_b = _load_option_b()
    forbidden = option_b.ROOT / directory / "option-b-private-regression-test"
    assert not forbidden.exists()

    def run(root: Path, *args: str):
        parsed = option_b.parser().parse_args(["--root", str(root), *args])
        return option_b.execute(parsed)

    with pytest.raises(JournalError, match="documentation or build directories"):
        run(forbidden, "init", "--station", "fixture")
    with pytest.raises(JournalError, match="documentation or build directories"):
        run(forbidden, "shadow-init", "--station", "fixture")

    store_root = tmp_path / "store"
    snap_root = tmp_path / "snap"
    stores = Stores.create(store_root, "fixture")
    stores.backup(snap_root)

    with pytest.raises(JournalError, match="documentation or build directories"):
        run(store_root, "backup", "--output", str(forbidden))
    with pytest.raises(JournalError, match="documentation or build directories"):
        run(snap_root, "restore", "--output", str(forbidden))
    with pytest.raises(JournalError, match="documentation or build directories"):
        run(
            store_root,
            "dataset",
            "--fingerprint",
            "0123456789abcdef",
            "--output",
            str(forbidden),
        )
    assert not forbidden.exists()


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (BusyError("journal busy"), 75),
        (Timeout("writer.lock"), 75),
        (JournalError("other failure"), 1),
    ],
)
def test_operator_returns_exit_75_on_busy_or_timeout(
    tmp_path, monkeypatch, capsys, error, expected_code
):
    option_b = _load_option_b()

    def fail(_args):
        raise error

    monkeypatch.setattr(option_b, "execute", fail)
    monkeypatch.setattr(
        sys, "argv", ["option_b.py", "--root", str(tmp_path / "root"), "audit"]
    )
    assert option_b.main() == expected_code
    assert type(error).__name__ in capsys.readouterr().err
