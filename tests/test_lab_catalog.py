import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from test_journal import document, journal

from grounded_weather_forecast import lab_catalog as catalog
from grounded_weather_forecast.delivery_views import delivery
from grounded_weather_forecast.journal import Journal, JournalError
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


def test_approval_order_and_crash_between_stores(lab, journal, tmp_path):
    add_release(tmp_path, 1)
    catalog.import_approvals(lab, tmp_path)
    plan = catalog.approved_plan(lab, NOW + timedelta(hours=1))
    first = catalog.activate(journal, plan)
    assert catalog.transfer(lab, journal, plan) == first
    assert journal.position() == 1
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


def test_artifacts_and_run_outcomes(lab, tmp_path):
    with (
        pytest.raises(RuntimeError),
        catalog.run(lab, "evaluate") as parent,
        catalog.run(lab, "fit", parent=parent) as child,
    ):
        raise RuntimeError("interrupted")
    assert lab.head(parent).fact.kind == lab.head(child).fact.kind == "failed"
    frame = pl.DataFrame(
        {
            "product": ["hourly"],
            "source_kind": ["live"],
            "dataset_fingerprint": ["d"],
            "evaluation_id": ["e"],
        }
    )
    scores = tmp_path / "scores.parquet"
    frame.write_parquet(scores)
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"evaluation_id":"e","product":"hourly"}')
    evaluation = catalog.Evaluation(
        "e",
        "d",
        "hourly",
        "live",
        {},
        catalog.Artifact.read(scores),
        catalog.Artifact.read(receipt),
    )
    with pytest.raises(JournalError):
        evaluation.register(lab)
    catalog.dataset(lab, {"fingerprint": "d", "files": {"truth": "t"}})
    assert evaluation.register(lab) == evaluation.register(lab)
    with pytest.raises(JournalError):
        replace(evaluation, source_kind="synthetic").register(lab)
    scores.write_bytes(b"changed")
    with pytest.raises(JournalError):
        evaluation.register(lab)
