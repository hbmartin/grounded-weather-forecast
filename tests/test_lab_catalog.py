import json
from pathlib import Path
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from test_journal import document, journal

from grounded_weather_forecast import lab_catalog as catalog
from grounded_weather_forecast.delivery_views import delivery
from grounded_weather_forecast.journal import ConflictError, Fact, Journal, JournalError
from grounded_weather_forecast.serve.approvals import read_approval_snapshot

NOW = datetime(2025, 1, 1, tzinfo=UTC)


@pytest.fixture
def lab(tmp_path):
    return Journal.create(tmp_path / "lab.sqlite", "lab", "test")


def add_release(path, number):
    directory = path / "approvals"
    directory.mkdir(exist_ok=True)
    (path / "model.json").write_text(
        json.dumps(
            {
                "release_id": "model",
                "promoted_at": NOW.isoformat(),
                "approval_required": True,
                "selections": [{"product": "hourly"}],
            }
        )
    )
    name = f"{number:020d}-model"
    (directory / f"{name}.json").write_text(
        json.dumps(
            {
                "approval_id": name,
                "release_id": "model",
                "sequence": number,
                "approved_at": NOW.isoformat(),
                "visible_at": (NOW + timedelta(hours=number)).isoformat(),
            }
        )
    )


def test_nonfinite_legacy_release_preserves_exact_bytes(lab, tmp_path):
    original = (
        b'{"release_id":"old", "promoted_at":"2024-01-01T00:00:00Z","loss":NaN}\n'
    )
    (tmp_path / "old.json").write_bytes(original)
    catalog.import_approvals(lab, tmp_path)
    assert lab.get("release/old").fact.body == original
    assert (
        catalog.approvals(lab, NOW).records()
        == read_approval_snapshot(tmp_path, as_of=NOW).records()
    )
    with pytest.raises(JournalError):
        catalog.approved_plan(lab, NOW)


def test_approval_order_and_crash_between_stores(lab, journal, tmp_path, monkeypatch):
    add_release(tmp_path, 1)
    catalog.import_approvals(lab, tmp_path)
    plan = catalog.approved_plan(lab, NOW + timedelta(hours=1))
    commit = Journal.commit

    def lose_ack(self, facts, **kwargs):
        if self == lab:
            raise OSError("lost acknowledgment")
        return commit(self, facts, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "commit", lose_ack)
        with pytest.raises(OSError, match="acknowledgment"):
            catalog.transfer(lab, journal, plan, simulated_at=NOW + timedelta(hours=1))
    first = journal.position()
    assert catalog.transfer(lab, journal, plan) == first
    assert journal.position() == 1
    assert not catalog.active_snapshot(journal, NOW).records()
    assert (
        catalog.active_snapshot(journal, NOW + timedelta(hours=1))
        .records()[0]
        .approval_id
        == plan.approval
    )
    with pytest.raises(JournalError):
        catalog.transfer(lab, journal, replace(plan, visible_at=NOW.isoformat()))
    add_release(tmp_path, 2)
    catalog.import_approvals(lab, tmp_path)
    for hours in (0, 1, 2):
        cutoff = NOW + timedelta(hours=hours)
        assert (
            catalog.approvals(lab, cutoff).records()
            == read_approval_snapshot(tmp_path, as_of=cutoff).records()
        )
    second = catalog.approved_plan(lab, NOW + timedelta(hours=2))
    assert second.identity != plan.identity
    assert catalog.transfer(lab, journal, second) > first
    with pytest.raises(JournalError):
        catalog.transfer(lab, journal, replace(second, payload=b"{}"))
    assert catalog.transfer(lab, journal, plan) == first and journal.position() == 2


def test_historical_runtime_requires_actual_receipt_and_valid_origin(
    lab, journal, tmp_path
):
    add_release(tmp_path, 1)
    catalog.import_approvals(lab, tmp_path)
    approved = NOW + timedelta(hours=1)
    received = approved + timedelta(minutes=15)
    plan = catalog.approved_plan(lab, approved)
    for invalid in (replace(plan, payload=b"[]"), replace(plan, origin="other")):
        with pytest.raises(JournalError):
            catalog.transfer(lab, journal, invalid)
    assert journal.position() == 0
    catalog.transfer(lab, journal, plan, simulated_at=received)
    assert not catalog.active_snapshot(
        journal, approved + timedelta(minutes=5)
    ).records()
    assert not catalog.active_snapshot(journal, received, through=0).records()
    assert (
        catalog.active_snapshot(journal, received).records()[0].visible_at == received
    )


def test_future_visibility_requires_explicit_simulation(lab, journal, tmp_path):
    add_release(tmp_path, 1)
    future = datetime.now(UTC) + timedelta(days=30)
    path = next((tmp_path / "approvals").glob("*.json"))
    path.write_text(
        json.dumps(json.loads(path.read_bytes()) | {"visible_at": future.isoformat()})
    )
    catalog.import_approvals(lab, tmp_path)
    with pytest.raises(JournalError, match="no visible"):
        catalog.approved_plan(lab, future)
    plan = catalog.approved_plan(lab, future, simulated_at=future)
    with pytest.raises(JournalError, match="clocks"):
        catalog.transfer(lab, journal, plan)
    catalog.transfer(lab, journal, plan, simulated_at=future)
    assert not catalog.active_snapshot(journal, future).records()
    assert catalog.active_snapshot(journal, future, simulated_at=future).records()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_run_cancellation_is_terminal(lab, error):
    with pytest.raises(error), catalog.run(lab, "evaluate") as parent:
        raise error()
    assert lab.head(parent).fact.kind == "cancelled"
    with (
        pytest.raises(JournalError, match="no active parent"),
        catalog.run(lab, "child", parent=parent),
    ):
        pass


def test_run_error_survives_outcome_write_failure(lab, monkeypatch):
    with (
        pytest.raises(RuntimeError, match="original") as failure,
        catalog.run(lab, "evaluate"),
    ):

        def fail(*args, **kwargs):
            raise OSError("full")

        monkeypatch.setattr(Journal, "commit", fail)
        raise RuntimeError("original")
    assert "full" in failure.value.__notes__[0]


def test_restart_only_closes_runs_from_fenced_generation(lab):
    key = "run/interrupted"
    lab.commit([catalog.Fact.json(key + "/start", key, "started", {})])
    assert catalog.reconcile_interrupted_runs(lab) == 0
    next_lab = lab.advance()
    with (
        pytest.raises(JournalError, match="no active parent"),
        catalog.run(next_lab, "child", parent=key),
    ):
        pass
    assert catalog.reconcile_interrupted_runs(next_lab) == 1
    assert catalog.reconcile_interrupted_runs(next_lab) == 0
    assert next_lab.head(key).fact.kind == "interrupted"


def test_no_shadow_evidence_and_contiguous_retries(lab, journal):
    raw = document().to_json().encode()
    journal.commit(
        [delivery("shadow", raw, "build", shadow=True), delivery("real", raw, "build")]
    )
    assert catalog.ingest_evidence(lab, journal, limit=1) == 1
    assert not lab.head("verification")
    assert (
        catalog.ingest_evidence(lab, journal)
        == catalog.ingest_evidence(lab, journal)
        == 2
    )
    assert len(list(lab.scan(stream="verification"))) == 1
    with pytest.raises(JournalError):
        catalog.ingest_evidence(journal, lab)


def test_divergent_restored_producer_is_fenced(lab, journal, tmp_path):
    restored = journal.backup(tmp_path / "restored.sqlite")
    for producer, value in ((journal, 11.0), (restored, 12.0)):
        producer.commit(
            [
                delivery("first", document(value).to_json().encode(), "build"),
                delivery("last", document().to_json().encode(), "build"),
            ],
            at=NOW,
        )
    assert catalog.ingest_evidence(lab, journal) == 2
    before = lab.position()
    with pytest.raises(JournalError, match="divergent"):
        catalog.ingest_evidence(lab, restored)
    assert lab.position() == before


@pytest.mark.parametrize("product", ["hourly", "daily", "minutely"])
def test_artifacts_and_run_outcomes(lab, tmp_path, product):
    with (
        pytest.raises(RuntimeError),
        catalog.run(lab, "evaluate") as parent,
        catalog.run(lab, "fit", parent=parent) as child,
    ):
        raise RuntimeError("interrupted")
    assert lab.head(parent).fact.kind == lab.head(child).fact.kind == "failed"
    frame = pl.DataFrame(
        {
            "product": [product],
            "source_kind": ["live"],
            "dataset_fingerprint": ["d"],
            "evaluation_id": ["e"],
        }
    )
    scores = tmp_path / "scores.parquet"
    frame.write_parquet(scores, metadata={"grounded_score_publication_token": "t"})
    receipt = scores.with_suffix(".receipt.json")
    receipt.write_text(
        json.dumps(
            {
                "version": 1,
                "token": "t",
                "truth": {},
                "published_at": NOW.isoformat(),
                "evaluation_id": "e",
                "product": product,
            }
        )
    )
    evaluation = catalog.Evaluation(
        "e",
        "d",
        product,
        "live",
        {},
        catalog.Artifact.read(scores),
        catalog.Artifact.read(receipt),
    )
    with pytest.raises(JournalError):
        evaluation.register(lab)
    catalog.dataset(lab, {"fingerprint": "d", "files": {"truth": "t"}})
    valid = receipt.read_bytes()
    receipt.write_text(json.dumps(json.loads(valid) | {"token": "wrong"}))
    with pytest.raises(JournalError, match="unbound"):
        replace(evaluation, receipt=catalog.Artifact.read(receipt)).register(lab)
    receipt.write_bytes(valid)
    for bad in (
        frame.clear(),
        pl.concat([frame, frame.with_columns(pl.lit("other").alias("evaluation_id"))]),
        frame.with_columns(pl.lit(None, dtype=pl.String).alias("source_kind")),
    ):
        bad.write_parquet(scores, metadata={"grounded_score_publication_token": "t"})
        with pytest.raises(JournalError, match="inconsistent evaluation provenance"):
            replace(evaluation, scores=catalog.Artifact.read(scores)).register(lab)
    frame.write_parquet(scores, metadata={"grounded_score_publication_token": "t"})
    assert evaluation.register(lab) == evaluation.register(lab)
    with pytest.raises(JournalError, match="live evaluations"):
        replace(evaluation, source_kind="synthetic").register(lab)
    restored = tmp_path / "restore"
    restored.mkdir()
    replica = catalog.backup_lab(lab, restored / "lab.sqlite")
    catalog.verify_backup(replica)
    scores.write_bytes(b"changed")
    receipt.unlink()
    assert catalog.evaluation_scores(replica, "e").equals(frame)
    assert catalog.evaluation_scores(lab, "e").equals(frame)
    Path(next(iter(catalog.retained(replica).values())).path).write_bytes(b"bad")
    with pytest.raises(JournalError):
        catalog.verify_backup(replica)
    with pytest.raises(JournalError):
        evaluation.register(lab)


def test_generation_pins_and_stale_prune(lab, tmp_path):
    path = tmp_path / "matrix.parquet"
    pl.DataFrame({"x": [1, 2]}).write_parquet(path)
    member = catalog.Artifact.read(path)
    item = {"rows": 2, "sha256_16": member.sha256[:16]}
    member.retain(lab)
    old = catalog.plan_orphans(lab)
    assert old.candidates == (member.sha256,)
    catalog.generation(
        lab, {"fingerprint": "abc", "files": {"matrix": item}}, {"matrix": member}
    )
    with pytest.raises(JournalError, match="stale"):
        catalog.quarantine_orphans(lab, old, at=NOW)
    path.write_bytes(b"unreferenced")
    orphan = catalog.Artifact.read(path).retain(lab)
    plan = catalog.plan_orphans(lab)
    assert plan.candidates == (orphan.sha256,)
    catalog.quarantine_orphans(lab, plan, at=NOW)
    assert (tmp_path / "quarantine" / orphan.sha256).read_bytes() == b"unreferenced"
    assert set(catalog.retained(lab)) == {member.sha256}


def test_recapture_same_generation_and_portable_retry(lab, tmp_path):
    path = tmp_path / "matrix.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(path)
    member = catalog.Artifact.read(path)
    files = {"matrix": {"rows": 1, "sha256_16": member.sha256[:16]}}
    first = {"fingerprint": "fp", "files": files, "created_at": NOW.isoformat()}
    again = first | {
        "created_at": (NOW + timedelta(days=1)).isoformat(),
        "snapshots": 12,
    }
    original = catalog.dataset(lab, first)
    event = catalog.generation(lab, first, {"matrix": member})
    assert catalog.dataset(lab, again) == original
    assert catalog.generation(lab, again, {"matrix": member}) == event
    assert [e.data() for e in lab.scan(stream="dataset-captures")] == [first, again]
    with pytest.raises(JournalError, match="different files"):
        catalog.dataset(lab, again | {"files": {"other": "x"}})
    restored = tmp_path / "restore"
    restored.mkdir()
    copy = catalog.backup_lab(lab, restored / "lab.sqlite")
    assert catalog.generation(copy, again, {"matrix": member}) == event
    assert copy.position() == lab.position()


def test_slow_io_allows_writers_and_skips_staging_files(lab, tmp_path, monkeypatch):
    path = tmp_path / "data.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(path)
    member = catalog.Artifact.read(path)
    manifest = {
        "fingerprint": "fp",
        "files": {"a": {"rows": 1, "sha256_16": member.sha256[:16]}},
    }
    original = catalog.shutil.copyfileobj
    copies = []

    def interleave(source, destination):
        with lab.lock().acquire(timeout=0):
            copies.append(str(source.name))
        assert not catalog.plan_orphans(lab).candidates
        original(source, destination)

    monkeypatch.setattr(catalog.shutil, "copyfileobj", interleave)
    catalog.generation(lab, manifest, {"a": member})
    # A crashed staging writer may leave a non-regular entry. Never open it.
    (tmp_path / "objects" / ".stage-abandoned").mkdir()
    assert not catalog.plan_orphans(lab).candidates
    (tmp_path / "replica").mkdir()
    catalog.backup_lab(lab, tmp_path / "replica" / "lab.sqlite")
    assert len(copies) == 2


def test_quarantine_racing_registration_never_commits_a_missing_object(
    lab, tmp_path, monkeypatch
):
    path = tmp_path / "data.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(path)
    member = catalog.Artifact.read(path)
    member.retain(lab)
    plan = catalog.plan_orphans(lab)
    stage = catalog.Artifact._stage

    def interleave(source, store):
        result = stage(source, store)
        catalog.quarantine_orphans(lab, plan, at=NOW)
        return result

    monkeypatch.setattr(catalog.Artifact, "_stage", interleave)
    manifest = {
        "fingerprint": "fp",
        "files": {"a": {"rows": 1, "sha256_16": member.sha256[:16]}},
    }
    with pytest.raises(JournalError, match="object moved"):
        catalog.generation(lab, manifest, {"a": member})
    assert not lab.head("generations")


def test_restored_lab_split_brain_is_rejected(lab, journal, tmp_path):
    # Scenario A: restored Lab (same database_id) is missing A1's approval event.
    (tmp_path / "restored-missing").mkdir()
    restored_missing = lab.backup(tmp_path / "restored-missing" / "lab.sqlite")
    # Scenario B: restored Lab diverged earlier so A1 exists with a different lineage.
    (tmp_path / "restored-divergent").mkdir()
    restored_divergent = lab.backup(tmp_path / "restored-divergent" / "lab.sqlite")
    catalog.dataset(restored_divergent, {"fingerprint": "div", "files": {"x": "1"}})

    dir_a1 = tmp_path / "ledger-a1"
    dir_a1.mkdir()
    add_release(dir_a1, 1)
    catalog.import_approvals(lab, dir_a1)
    t1 = NOW + timedelta(hours=1)
    plan1 = catalog.approved_plan(lab, t1)
    assert catalog.transfer(lab, journal, plan1, simulated_at=t1) == 1

    dir_a2_only = tmp_path / "ledger-a2-only"
    dir_a2_only.mkdir()
    add_release(dir_a2_only, 2)
    catalog.import_approvals(restored_missing, dir_a2_only)
    t2 = NOW + timedelta(hours=2)
    plan2_missing = catalog.approved_plan(restored_missing, t2)
    with pytest.raises(ConflictError, match="divergent approval history"):
        catalog.transfer(restored_missing, journal, plan2_missing, simulated_at=t2)
    assert journal.position() == 1

    dir_a1_a2 = tmp_path / "ledger-a1-a2"
    dir_a1_a2.mkdir()
    add_release(dir_a1_a2, 1)
    add_release(dir_a1_a2, 2)
    catalog.import_approvals(restored_divergent, dir_a1_a2)
    plan2_divergent = catalog.approved_plan(restored_divergent, t2)
    assert (
        restored_divergent.get("approval/" + plan1.approval).lineage
        != lab.get("approval/" + plan1.approval).lineage
    )
    with pytest.raises(ConflictError, match="divergent approval history"):
        catalog.transfer(restored_divergent, journal, plan2_divergent, simulated_at=t2)
    assert journal.position() == 1


def test_non_monotonic_activation_clock_and_utc_instant_ordering(
    lab, journal, tmp_path
):
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    add_release(ledger, 1)
    catalog.import_approvals(lab, ledger)
    plan1 = catalog.approved_plan(lab, NOW + timedelta(hours=1))
    approval1 = lab.get("approval/" + plan1.approval)
    assert approval1 is not None

    # Direct _activate rejects commit_at earlier than visible_at.
    with pytest.raises(ConflictError, match="non-monotonic activation clock"):
        catalog._activate(
            lab,
            journal,
            plan1,
            approval1.lineage,
            simulated_at=NOW + timedelta(minutes=30),
        )
    # Non-UTC offset visible_at uses true UTC instant, not lexicographic string order:
    # 08:00-05:00 == 13:00Z > 12:00Z even though "08:00" < "12:00".
    offset_plan = replace(plan1, visible_at="2025-01-01T08:00:00-05:00")
    with pytest.raises(ConflictError, match="non-monotonic activation clock"):
        catalog._activate(
            lab,
            journal,
            offset_plan,
            approval1.lineage,
            simulated_at=datetime(2025, 1, 1, 12, 0, tzinfo=UTC),
        )
    assert journal.position() == 0

    # Activate plan1 at NOW + 3h, then reject plan2 (visible NOW + 2h) at NOW + 2h30m.
    catalog.transfer(lab, journal, plan1, simulated_at=NOW + timedelta(hours=3))
    add_release(ledger, 2)
    catalog.import_approvals(lab, ledger)
    plan2 = catalog.approved_plan(lab, NOW + timedelta(hours=2))
    with pytest.raises(ConflictError, match="non-monotonic activation clock"):
        catalog.transfer(
            lab, journal, plan2, simulated_at=NOW + timedelta(hours=2, minutes=30)
        )
    assert journal.position() == 1


def test_active_snapshot_utc_instant_visible_at_and_forces_approval_required(tmp_path):
    observed = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)

    # Case 1: visible_at is 08:00-05:00 (13:00Z > 12:00Z), and release has approval_required=False.
    runtime_west = Journal.create(tmp_path / "rt_west.sqlite", "runtime", "test")
    legacy_payload = json.dumps(
        {
            "release_id": "west",
            "promoted_at": NOW.isoformat(),
            "approval_required": False,
            "selections": {"hourly.temp_c.0-1h": {"method_id": "equal_weight"}},
        }
    )
    runtime_west.commit(
        [
            Fact.json(
                "activation/" + "1" * 64,
                "activations",
                "activated",
                {
                    "origin": "lab",
                    "sequence": 1,
                    "approval": f"{1:020d}-west",
                    "approved_at": NOW.isoformat(),
                    "visible_at": "2025-01-01T08:00:00-05:00",
                    "release": legacy_payload,
                },
            )
        ],
        at=observed,
    )
    # Before 13:00Z: must NOT appear as an unmanaged legacy release (approval_required is forced True)
    # and must NOT appear early due to naive string ordering ("08:00" < "12:00").
    assert not catalog.active_snapshot(
        runtime_west, datetime(2025, 1, 1, 12, 30, tzinfo=UTC)
    ).records()
    visible_west = catalog.active_snapshot(
        runtime_west, datetime(2025, 1, 1, 13, 0, tzinfo=UTC)
    ).records()
    assert len(visible_west) == 1
    assert visible_west[0].visible_at == datetime(2025, 1, 1, 13, 0, tzinfo=UTC)
    assert visible_west[0].release["approval_required"] is True

    # Case 2: visible_at is 14:00+05:00 (09:00Z < 12:00Z), and approval_required key is omitted.
    runtime_east = Journal.create(tmp_path / "rt_east.sqlite", "runtime", "test")
    unmarked_payload = json.dumps(
        {
            "release_id": "east",
            "promoted_at": NOW.isoformat(),
            "selections": {"hourly.temp_c.0-1h": {"method_id": "equal_weight"}},
        }
    )
    runtime_east.commit(
        [
            Fact.json(
                "activation/" + "2" * 64,
                "activations",
                "activated",
                {
                    "origin": "lab",
                    "sequence": 1,
                    "approval": f"{1:020d}-east",
                    "approved_at": NOW.isoformat(),
                    "visible_at": "2025-01-01T14:00:00+05:00",
                    "release": unmarked_payload,
                },
            )
        ],
        at=observed,
    )
    # True UTC max(12:00Z, 09:00Z) == 12:00Z, NOT 14:00 from string comparison.
    visible_east = catalog.active_snapshot(runtime_east, observed).records()
    assert len(visible_east) == 1
    assert visible_east[0].visible_at == observed
    assert visible_east[0].release["approval_required"] is True


def test_quarantine_orphans_resumes_cleanly_after_mid_loop_interruption(
    lab, tmp_path, monkeypatch
):
    first_src = tmp_path / "orphan_a.bin"
    second_src = tmp_path / "orphan_b.bin"
    first_src.write_bytes(b"orphan-payload-a")
    second_src.write_bytes(b"orphan-payload-b")
    obj_a = catalog.Artifact.read(first_src).retain(lab)
    obj_b = catalog.Artifact.read(second_src).retain(lab)
    plan = catalog.plan_orphans(lab)
    assert len(plan.candidates) == 2
    assert set(plan.candidates) == {obj_a.sha256, obj_b.sha256}

    real_replace = Path.replace
    moved: list[str] = []

    def fail_on_second(self, target):
        if len(moved) == 1:
            raise OSError("simulated interruption mid-quarantine")
        moved.append(self.name)
        return real_replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_on_second)
        with pytest.raises(OSError, match="simulated interruption"):
            catalog.quarantine_orphans(lab, plan, at=NOW)

    token = f"quarantine/{plan.position}"
    planned = lab.get(token)
    assert planned is not None and planned.fact.kind == "planned"
    assert lab.get(token + "/result") is None
    assert (tmp_path / "quarantine" / moved[0]).exists()
    assert not (tmp_path / "objects" / moved[0]).exists()
    remaining = next(name for name in plan.candidates if name != moved[0])
    assert (tmp_path / "objects" / remaining).exists()

    # Retrying with the same PrunePlan resumes and completes cleanly.
    result_seq = catalog.quarantine_orphans(lab, plan, at=NOW)
    assert lab.at(result_seq).fact.kind == "quarantined"
    assert (tmp_path / "quarantine" / obj_a.sha256).read_bytes() == b"orphan-payload-a"
    assert (tmp_path / "quarantine" / obj_b.sha256).read_bytes() == b"orphan-payload-b"
    assert not (tmp_path / "objects" / obj_a.sha256).exists()
    assert not (tmp_path / "objects" / obj_b.sha256).exists()
    with pytest.raises(ConflictError, match="stale prune plan"):
        catalog.quarantine_orphans(lab, plan, at=NOW)


def test_import_approvals_rejects_out_of_order_sequences_and_managed_nan(lab, tmp_path):
    # Managed release with NaN must be rejected (strict JSON required when managed).
    nan_dir = tmp_path / "nan-managed"
    (nan_dir / "approvals").mkdir(parents=True)
    (nan_dir / "bad_nan.json").write_bytes(
        b'{"release_id":"bad_nan","promoted_at":"2025-01-01T00:00:00+00:00",'
        b'"approval_required":true,"loss":NaN}\n'
    )
    name = f"{1:020d}-bad_nan"
    (nan_dir / "approvals" / f"{name}.json").write_text(
        json.dumps(
            {
                "approval_id": name,
                "release_id": "bad_nan",
                "sequence": 1,
                "approved_at": NOW.isoformat(),
                "visible_at": (NOW + timedelta(hours=1)).isoformat(),
            }
        )
    )
    with pytest.raises(JournalError, match="non-JSON values"):
        catalog.import_approvals(lab, nan_dir)
    assert lab.position() == 0

    # Importing sequence 2 first, then trying to backfill sequence 1 is rejected.
    order_dir = tmp_path / "out-of-order"
    order_dir.mkdir()
    add_release(order_dir, 2)
    catalog.import_approvals(lab, order_dir)
    before = lab.position()
    add_release(order_dir, 1)
    with pytest.raises(ConflictError, match="out-of-order approval migration"):
        catalog.import_approvals(lab, order_dir)
    assert lab.position() == before


def test_evaluation_register_rejects_missing_provenance_columns_and_receipt_mismatch(
    lab, tmp_path
):
    catalog.dataset(lab, {"fingerprint": "d", "files": {"truth": "t"}})
    base = pl.DataFrame(
        {
            "product": ["hourly"],
            "source_kind": ["live"],
            "dataset_fingerprint": ["d"],
            "evaluation_id": ["e"],
        }
    )
    scores = tmp_path / "scores.parquet"
    receipt = scores.with_suffix(".receipt.json")
    valid_receipt = {
        "version": 1,
        "token": "t",
        "truth": {},
        "published_at": NOW.isoformat(),
        "evaluation_id": "e",
        "product": "hourly",
    }

    base.write_parquet(scores, metadata={"grounded_score_publication_token": "t"})
    receipt.write_text(json.dumps(valid_receipt))

    # Receipt located at a different path than receipt_path(scores) is unbound.
    detached_receipt = tmp_path / "other.receipt.json"
    detached_receipt.write_text(json.dumps(valid_receipt))
    with pytest.raises(JournalError, match="unbound score receipt"):
        catalog.Evaluation(
            "e",
            "d",
            "hourly",
            "live",
            {},
            catalog.Artifact.read(scores),
            catalog.Artifact.read(detached_receipt),
        ).register(lab)

    # Receipt mismatch on evaluation_id or product.
    for field, wrong in (("evaluation_id", "other-run"), ("product", "daily")):
        receipt.write_text(json.dumps(valid_receipt | {field: wrong}))
        with pytest.raises(JournalError, match="wrong evaluation receipt"):
            catalog.Evaluation(
                "e",
                "d",
                "hourly",
                "live",
                {},
                catalog.Artifact.read(scores),
                catalog.Artifact.read(receipt),
            ).register(lab)

    # Missing required provenance columns (and incompatible column dtype).
    receipt.write_text(json.dumps(valid_receipt))
    for missing_col in (
        "product",
        "source_kind",
        "dataset_fingerprint",
        "evaluation_id",
    ):
        base.drop(missing_col).write_parquet(
            scores, metadata={"grounded_score_publication_token": "t"}
        )
        with pytest.raises(JournalError, match="inconsistent evaluation provenance"):
            catalog.Evaluation(
                "e",
                "d",
                "hourly",
                "live",
                {},
                catalog.Artifact.read(scores),
                catalog.Artifact.read(receipt),
            ).register(lab)

    base.with_columns(pl.lit(123).alias("evaluation_id")).write_parquet(
        scores, metadata={"grounded_score_publication_token": "t"}
    )
    with pytest.raises(JournalError, match="inconsistent evaluation provenance"):
        catalog.Evaluation(
            "e",
            "d",
            "hourly",
            "live",
            {},
            catalog.Artifact.read(scores),
            catalog.Artifact.read(receipt),
        ).register(lab)
    assert not lab.head("evaluations")
