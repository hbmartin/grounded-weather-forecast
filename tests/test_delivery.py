import json
from pathlib import Path
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from unittest.mock import Mock

import pytest
from conftest import write_config
from test_journal import document, journal

from grounded_weather_forecast import delivery
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.delivery_views import views
from grounded_weather_forecast.journal import ConflictError


def test_managed_cli_retry_and_rejected_modes(tmp_path, journal, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_config(tmp_path)
    binding = tmp_path / "binding.json"
    binding.write_text(
        json.dumps(
            dict(
                path=str(journal.path),
                purpose="managed",
                station=journal.station,
                database_id=journal.database_id,
                generation=1,
            )
        )
    )
    candidate = Mock(return_value=document())
    prepare = Mock()
    prepare.return_value.evidence.return_value = {"activation": 0}
    monkeypatch.setattr(delivery, "prepare_current", prepare)
    monkeypatch.setattr(delivery, "issue_policy", candidate)
    args = [
        "--config",
        "config.toml",
        "predict",
        "--out",
        "forecast.json",
        "--managed-journal",
        str(binding),
        "--request-id",
        "one",
    ]
    assert main([*args, "--no-history"]) == 1
    assert not (tmp_path / "data/runs.parquet").exists()
    assert main(args) == 0
    assert main(args) == 0
    candidate.assert_called_once()
    prepare.assert_called_once()
    assert (tmp_path / "forecast.json").read_bytes() == document().to_json().encode()
    assert views(journal).local.height == 1


def test_hold_retry_floor_and_rebuild(journal, tmp_path, monkeypatch):
    doc = document()
    now = datetime.fromisoformat(doc.issued_at)
    assert delivery.deliver(journal, "a", doc, now=now) == "confirmed"
    position = journal.position()
    assert delivery.deliver(journal, "a", doc) == "confirmed"
    assert journal.position() == position
    with pytest.raises(ConflictError):
        delivery.deliver(journal, "a", document(12.0))
    assert (
        delivery.deliver(
            journal, "b", replace(doc, status="degraded"), mode="publish", now=now
        )
        == "held"
    )
    assert views(journal).local.height == 1
    with pytest.raises(ConflictError, match="floor"):
        delivery.deliver(journal, "c", replace(doc, issued_at="2026-07-31T12:00:00Z"))
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "project", Mock(side_effect=OSError("full")))
        assert delivery.deliver(journal, "d", document(11.0)) == "confirmed"
    history = tmp_path / "data/predict_history.parquet"
    history.unlink()
    assert delivery.rebuild(journal) == journal.position()
    assert history.exists() and views(journal).local.height == 2


def test_restart_after_replace_and_uncertain_same_bytes(journal, monkeypatch):
    doc = document()
    for request in ("first", "again"):
        with monkeypatch.context() as patch:
            patch.setattr(
                delivery, "_confirm", Mock(side_effect=OSError("lost confirmation"))
            )
            with pytest.raises(OSError):
                delivery.deliver(journal, request, doc)
        if request == "first":
            assert delivery.deliver(journal, request, doc) == "confirmed"
        else:
            with pytest.raises(ConflictError, match="uncertain"):
                delivery.deliver(journal, request, doc)
    assert views(journal).local.height == 1


def test_no_blind_push_or_stale_dispatch(journal):
    delivery.deliver(journal, "a", document())
    push = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        delivery.dispatch(journal, "a", "remote", "data", push)
    with pytest.raises(ConflictError, match="unknown public"):
        delivery.dispatch(journal, "a", "remote", "data", push)
    delivery.deliver(journal, "b", document(11.0))
    with pytest.raises(ConflictError, match="current confirmed"):
        delivery.dispatch(journal, "a", "remote", "next", push)
    push.assert_called_once()
    assert not views(journal).public


def test_projection_requires_visible_bytes_for_active_release(journal, tmp_path):
    delivery.deliver(journal, "a", document())
    root = tmp_path / "restore"
    root.mkdir()
    restored = journal.backup(root / "runtime.sqlite")
    delivery.rebuild(restored)
    assert not (root / "artifacts/active_release.json").exists()
    assert json.loads((root / "projection.json").read_bytes())["visible_sha256"] is None
    (root / "forecast.json").write_text(document(22.0).to_json())
    with pytest.raises(ConflictError, match="installed document"):
        delivery.rebuild(restored)
    assert not (root / "artifacts/active_release.json").exists()


def test_preparation_failure_preserves_prior_output(journal, tmp_path, monkeypatch):
    delivery.deliver(journal, "a", document())
    target = tmp_path / "forecast.json"
    before = target.read_bytes()
    monkeypatch.setattr(
        delivery.Journal, "commit", Mock(side_effect=OSError("disk full"))
    )
    with pytest.raises(OSError):
        delivery.deliver(journal, "b", document(12.0))
    assert target.read_bytes() == before


@pytest.mark.parametrize("boundary", ["prepared", "installed"])
def test_process_death_replays_exact_intent(journal, tmp_path, boundary):
    source = Path(__file__).parent
    code = """
import os,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from test_journal import document
from grounded_weather_forecast import delivery
from grounded_weather_forecast.journal import Journal
def die(*args,**kwargs):
    os._exit(17)
store=Journal.bound(Path(sys.argv[2]),"runtime","managed")
setattr(delivery,sys.argv[3],die)
delivery.deliver(store,"crash",document())
"""
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(journal.binding("managed")))
    target = "_install" if boundary == "prepared" else "_confirm"
    child = subprocess.run(
        [sys.executable, "-c", code, str(source), str(binding), target],
        timeout=120,
        check=False,
    )
    assert child.returncode == 17
    assert len(views(journal).pending) == 1
    assert delivery.deliver(journal, "crash", None) == "confirmed"
    assert not views(journal).pending
    assert journal.verify() == delivery.check_projection(journal)
    assert journal.heads(["local"])["local"] > 0


def test_stale_projection_and_blocked_destination(journal, tmp_path):
    delivery.deliver(journal, "first", document())
    delivery.check_projection(journal)
    push = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        delivery.dispatch(journal, "first", "remote", "data", push)
    delivery.deliver(journal, "second", document(11.0), project_now=False)
    with pytest.raises(ConflictError):
        delivery.dispatch(journal, "second", "remote", "data", push)
    push.assert_called_once()
    with pytest.raises(ConflictError):
        delivery.check_projection(journal)
    delivery.rebuild(journal)
    delivery.check_projection(journal)
    (tmp_path / "data/predict_history.surrogate-issues.json").write_text("broken")
    with pytest.raises(ConflictError):
        delivery.check_projection(journal)


def test_managed_commands_share_the_same_ready_hold(journal, tmp_path):
    ready = document()
    now = datetime.fromisoformat(ready.issued_at)
    assert (
        delivery.deliver(journal, "ready", ready, mode="publish", now=now)
        == "confirmed"
    )
    degraded = replace(document(13.0), status="degraded")
    for mode in ("predict", "publish"):
        assert delivery.deliver(journal, mode, degraded, mode=mode, now=now) == "held"
    assert (tmp_path / "forecast.json").read_text() == ready.to_json()
    assert views(journal).local.height == 1


@pytest.mark.parametrize(
    "name",
    [
        "data/predict_history.parquet",
        "data/predict_history.surrogate-issues.json",
        "data/served_forecasts/unmanaged.json",
        "artifacts/active_release.json",
    ],
)
def test_unclaimed_projections_require_an_empty_root(journal, tmp_path, name):
    existing = tmp_path / name
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"prior history")
    with pytest.raises(ConflictError, match="managed owner"):
        delivery.deliver(journal, "first", document())
    with pytest.raises(ConflictError, match="managed owner"):
        delivery.rebuild(journal)
    assert journal.position() == 0
    assert existing.read_bytes() == b"prior history"
    assert not (tmp_path / "forecast.json").exists()


def test_partial_first_projection_can_resume_with_only_its_owner(
    journal, tmp_path, monkeypatch
):
    with monkeypatch.context() as patch:
        patch.setattr(
            delivery, "atomic_write_parquet", Mock(side_effect=OSError("full"))
        )
        assert delivery.deliver(journal, "first", document()) == "confirmed"
    with pytest.raises(ConflictError):
        delivery.check_projection(journal)
    delivery.rebuild(journal)
    assert delivery.check_projection(journal) == journal.position()
    other = delivery.Journal.create(tmp_path / "other.sqlite", "runtime", "test")
    with pytest.raises(ConflictError, match="another installation"):
        delivery.deliver(other, "other", document())


@pytest.mark.parametrize("prior", [False, True])
def test_retry_prior_bytes_after_local_stage_failed(
    journal, tmp_path, monkeypatch, prior
):
    if prior:
        delivery.deliver(journal, "prior", document())
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "atomic_write_text", Mock(side_effect=OSError("full")))
        with pytest.raises(OSError):
            delivery.deliver(journal, "interrupted", document(12.0))
    assert views(journal).pending[0].fact.kind == "started"
    assert delivery.deliver(journal, "interrupted", None) == "confirmed"
    assert (tmp_path / "forecast.json").read_text() == document(12.0).to_json()
    assert not views(journal).pending


@pytest.mark.parametrize("failure", ["_install", "atomic_write_text", "_confirm"])
def test_fenced_install_needs_explicit_local_resolution(
    journal, tmp_path, monkeypatch, failure
):
    delivery.deliver(journal, "before", document())
    with monkeypatch.context() as patch:
        patch.setattr(delivery, failure, Mock(side_effect=OSError("crash")))
        with pytest.raises(OSError):
            delivery.deliver(journal, "interrupted", document(12.0))
    current = journal.advance()
    with pytest.raises(ConflictError, match="fenced"):
        delivery.deliver(current, "interrupted", None)
    (attempt,) = views(current).pending
    target = tmp_path / "forecast.json"
    actual = target.read_bytes()
    target.write_bytes(b"unknown")
    with pytest.raises(ConflictError, match="unexpected"):
        delivery.resolve_local(current, attempt.seq, "inspection")
    target.write_bytes(actual)
    resolved = delivery.resolve_local(current, attempt.seq, "inspection")
    assert resolved == delivery.resolve_local(current, attempt.seq, "inspection")
    assert target.read_bytes() == actual
    assert not views(current).pending
    if failure == "_confirm":
        assert current.at(resolved).fact.kind == "confirmed"
        assert views(current).local.height == 2
        with pytest.raises(ConflictError, match="current confirmed"):
            delivery.dispatch(current, "interrupted", "remote", "main", Mock())
    else:
        assert current.at(resolved).data()["outcome"] == "unknown"
        assert views(current).local.height == 1
    assert delivery.deliver(current, "after", document(14.0)) == "confirmed"


def _receipt(doc, branch):
    from reports.test_publications import payload, receipt

    return receipt(payload(issued=datetime.fromisoformat(doc.issued_at))) | {
        "branch": branch,
        "source_sha256": delivery.digest(doc.to_json().encode()),
    }


def test_multiple_destinations_never_block_local_rebuild(journal, tmp_path):
    from reports.test_publications import REMOTE

    doc = document()
    delivery.deliver(journal, "first", doc)
    for branch in ("data", "next"):
        delivery.dispatch(
            journal, "first", REMOTE, branch, Mock(return_value=_receipt(doc, branch))
        )
    delivery.deliver(journal, "new", document(12.0))
    assert delivery.check_projection(journal) == journal.position()
    (tmp_path / "data/predict_history.parquet").unlink()
    delivery.rebuild(journal)
    assert delivery.check_projection(journal) == journal.position()
    assert views(journal, local_only=True).local.height == 2


def test_proven_refusal_releases_destination_without_repeating_attempt(journal):
    from reports.test_publications import REMOTE
    from grounded_weather_forecast.journal import JournalError

    doc = document()
    delivery.deliver(journal, "first", doc)
    push = Mock(side_effect=ConnectionRefusedError)
    args = (journal, "first", REMOTE, "data")
    with pytest.raises(ConnectionRefusedError):
        delivery.dispatch(*args, push)
    (attempt,) = views(journal).pending
    evidence = {
        "outcome": "not_sent",
        "request": "first",
        "remote": REMOTE,
        "branch": "data",
        "authority": "offline test publisher",
        "evidence": "publisher log #3, refused before sending",
        "database_id": journal.database_id,
        "dispatch": attempt.seq,
        "source_sha256": delivery.digest(doc.to_json().encode()),
    }
    for bad in (
        {"outcome": "unknown"},
        {"authority": " "},
        {"dispatch": 2},
        {"branch": "other"},
    ):
        with pytest.raises(JournalError, match="non-delivery"):
            delivery.refuse_dispatch(journal, attempt.seq, evidence | bad)
    assert views(journal).pending == (attempt,)
    resolved = delivery.refuse_dispatch(journal, attempt.seq, evidence)
    assert resolved == delivery.refuse_dispatch(journal, attempt.seq, evidence)
    assert journal.at(resolved).data() == evidence
    assert not views(journal).pending
    with pytest.raises(ConflictError, match="closed"):
        delivery.dispatch(*args, push)
    with pytest.raises(ConflictError, match="conflicting"):
        delivery.reconcile(*args, _receipt(doc, "data"))
    push.assert_called_once()
    delivery.deliver(journal, "second", doc)
    delivery.dispatch(
        journal, "second", REMOTE, "data", Mock(return_value=_receipt(doc, "data"))
    )
    assert len(views(journal).public) == 1


def test_activation_guard_and_selected_event_are_distinct(journal, monkeypatch):
    from grounded_weather_forecast.journal import Fact

    head = journal.commit([Fact.json("a", "activations", "activated", {})])[0]
    policy = {"activation": 0, "activation_head": head.seq}
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_install", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError):
            delivery.deliver(journal, "frozen", document(), policy=policy)
    (attempt,) = views(journal).pending
    assert attempt.data()["policy"] == policy
    next_head = journal.commit([Fact.json("b", "activations", "activated", {})])[0]
    with pytest.raises(ConflictError, match="another policy"):
        delivery.deliver(journal, "frozen", None)
    assert delivery.deliver(journal, "frozen", None) == "superseded"
    assert not views(journal).pending
    assert journal.head(attempt.fact.stream).data() == {
        "prior_activation_head": head.seq,
        "activation_head": next_head.seq,
    }
    assert not journal.head("local")
    with pytest.raises(ConflictError, match="stale head"):
        delivery.deliver(journal, "new", document(), policy=policy)
