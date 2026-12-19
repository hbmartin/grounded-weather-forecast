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
    monkeypatch.setattr(delivery, "replay_policy", candidate)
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
