import json
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from conftest import make_forecast_db, make_station_db, minute_series, write_config
from filelock import FileLock, Timeout
from test_journal import document, journal

from grounded_weather_forecast import delivery, policy_inputs, storage
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.dataset.matrix import write_dataset
from grounded_weather_forecast.delivery_views import (
    confirm_public,
    views,
)
from grounded_weather_forecast.evaluation import (
    managed_serving_identity,
    serving_identity,
)
from grounded_weather_forecast.delivery_views import (
    delivery as delivery_fact,
)
from grounded_weather_forecast.journal import (
    BusyError,
    ConflictError,
    Fact,
    Journal,
    JournalError,
)
from grounded_weather_forecast.serve import dataset_snapshot
from grounded_weather_forecast.serve.schema import Forecast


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


def test_managed_publish_accepts_omitted_recovery_flags(tmp_path, journal, monkeypatch):
    """publish's recovery flags default to None, so managed publish runs.

    Their old parser defaults ("all", "expanding") tripped the managed guard
    on every invocation (2026-12-20 review of #263).
    """
    monkeypatch.chdir(tmp_path)
    write_config(tmp_path)
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(journal.binding("managed")))
    candidate = Mock(return_value=document())
    prepare = Mock()
    prepare.return_value.evidence.return_value = {"activation": 0}
    monkeypatch.setattr(delivery, "prepare_current", prepare)
    monkeypatch.setattr(delivery, "issue_policy", candidate)
    args = [
        "--config",
        "config.toml",
        "publish",
        "--out",
        "forecast.json",
        "--managed-journal",
        str(binding),
        "--request-id",
        "one",
    ]
    for explicit in (
        ["--recovery-methods", "all"],
        ["--recovery-window", "expanding"],
    ):
        assert main([*args, *explicit]) == 1
    candidate.assert_not_called()
    assert main(args) == 0
    candidate.assert_called_once()
    assert (tmp_path / "forecast.json").read_bytes() == document().to_json().encode()
    local = views(journal).local
    assert local.height == 1
    # Managed issuance records its own build, never the production one.
    assert set(local["serving_build"]) == {managed_serving_identity()}


def test_supplied_document_records_the_production_build(journal):
    """A document production serving made keeps its build through delivery."""
    assert delivery.deliver(journal, "a", document()) == "confirmed"
    assert set(views(journal).local["serving_build"]) == {serving_identity()}
    assert delivery.deliver(journal, "b", document(11.0), build="b2") == "confirmed"
    assert views(journal).local["serving_build"].to_list()[-1] == "b2"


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


def _build_live_root(root: Path) -> None:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    samples = minute_series(now - timedelta(hours=6), 6 * 12, 300)
    station_rows = [
        (
            ts.strftime("%Y-%m-%d %H:%M:%S"),
            {
                "outTemp": 68.0 + 0.1 * (index % 5),
                "outHumi": 40.0 + 0.1 * (index % 3),
            },
        )
        for index, ts in enumerate(samples)
    ]
    make_station_db(root / "station.db", station_rows)
    fetch = (now - timedelta(minutes=30)).isoformat()
    results = []
    for provider, offset in (("nws", 0.0), ("open_meteo", 2.0)):
        hourly = [
            (
                now + timedelta(hours=lead),
                {
                    "temperature": 15.0 + offset,
                    "humidity": 55.0,
                    "wind_speed": 3.0,
                    "precipitation": 0.0,
                    "precipitation_probability": 0.1,
                },
            )
            for lead in range(25)
        ]
        daily = [
            (
                (now + timedelta(days=day)).strftime("%Y-%m-%d"),
                {
                    "temperature_max": 22.0 + offset,
                    "temperature_min": 8.0 + offset,
                    "precipitation_sum": 0.0,
                    "precipitation_probability_max": 0.1,
                },
            )
            for day in range(4)
        ]
        results.append(
            {
                "provider": provider,
                "fetched_at": fetch,
                "hourly": hourly,
                "daily": daily,
                "minutely": [
                    (now + timedelta(minutes=minute), 0.2, 0.1)
                    for minute in range(1, 31)
                ],
            }
        )
    make_forecast_db(
        root / "fx.sqlite",
        [{"completed_at": fetch, "results": results}],
    )
    config = write_config(
        root,
        min_hour_coverage=0.05,
        min_day_coverage=0.02,
    )
    write_dataset(config)


def test_managed_unmocked_lock_order_and_single_pass(tmp_path, monkeypatch):
    _build_live_root(tmp_path)
    store = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(store.binding("managed")))

    events: list[tuple[str, str]] = []
    held: set[str] = set()
    orig_dataset_lock = dataset_snapshot.dataset_lock
    orig_journal_lock = Journal.lock
    orig_issue_current = delivery.issue_current
    orig_run_with_locks = policy_inputs._run_with_calibration_locks

    @contextmanager
    def tracked_dataset_lock(dataset_dir: Path, timeout: float | None = None):
        assert "runtime" not in held, "dataset_lock acquired while runtime.lock() held"
        events.append(("enter", "dataset"))
        held.add("dataset")
        try:
            with orig_dataset_lock(dataset_dir, timeout=timeout):
                yield
        finally:
            held.remove("dataset")
            events.append(("exit", "dataset"))

    def tracked_journal_lock(self: Journal):
        lock = orig_journal_lock(self)

        @contextmanager
        def guard():
            events.append(("enter", "runtime"))
            held.add("runtime")
            try:
                with lock:
                    yield
            finally:
                held.remove("runtime")
                events.append(("exit", "runtime"))

        return guard()

    issue_calls: list[bool] = []

    def spy_issue_current(*args, **kwargs):
        issue_calls.append(kwargs.get("dataset") is not None)
        return orig_issue_current(*args, **kwargs)

    run_detached: list[bool] = []

    def spy_run_with_locks(*args, **kwargs):
        run_detached.append(bool(kwargs.get("detached")))
        return orig_run_with_locks(*args, **kwargs)

    monkeypatch.setattr(dataset_snapshot, "dataset_lock", tracked_dataset_lock)
    monkeypatch.setattr(storage, "dataset_lock", tracked_dataset_lock)
    monkeypatch.setattr(Journal, "lock", tracked_journal_lock)
    monkeypatch.setattr(delivery, "issue_current", spy_issue_current)
    monkeypatch.setattr(
        policy_inputs, "_run_with_calibration_locks", spy_run_with_locks
    )
    monkeypatch.chdir(tmp_path)

    assert delivery.prepare_current is delivery._DEFAULT_PREPARE_CURRENT
    assert delivery.issue_policy is delivery._DEFAULT_ISSUE_POLICY

    args = [
        "--config",
        "config.toml",
        "predict",
        "--out",
        "forecast.json",
        "--managed-journal",
        str(binding),
        "--request-id",
        "single-pass-1",
    ]
    assert main(args) == 0
    assert issue_calls == [True]
    assert run_detached == [False]
    assert events[:3] == [
        ("enter", "dataset"),
        ("exit", "dataset"),
        ("enter", "runtime"),
    ]
    assert ("enter", "dataset") not in events[2:]
    served = Forecast.from_json((tmp_path / "forecast.json").read_text())
    assert served.hourly
    assert delivery.check_projection(store) == store.position()

    before_retry = len(events)
    assert main(args) == 0
    assert issue_calls == [True]
    assert ("enter", "dataset") not in events[before_retry:]


def test_activation_guard_head_only_and_validation(journal):
    assert delivery._activation_guard({"activation_head": 0}) == 0
    assert delivery._activation_guard({"activation_head": 7}) == 7
    assert delivery._activation_guard({"activation": 3}) == 3
    assert delivery._activation_guard({"activation": 1, "activation_head": 5}) == 5
    for bad in (
        {},
        {"activation_head": True},
        {"activation_head": False},
        {"activation_head": "1"},
        {"activation_head": None},
        {"activation_head": 1.0},
        {"activation_head": -1},
    ):
        with pytest.raises(JournalError, match="invalid activation guard"):
            delivery._activation_guard(bad)

    head = journal.commit([Fact.json("act-1", "activations", "activated", {})])[0]
    assert (
        delivery.deliver(
            journal,
            "head-only",
            document(),
            policy={"activation_head": head.seq},
        )
        == "confirmed"
    )


def test_started_local_blocks_prepare_before_side_effects(journal, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            delivery, "atomic_write_text", Mock(side_effect=OSError("interrupted"))
        )
        with pytest.raises(OSError, match="interrupted"):
            delivery.deliver(journal, "stuck", document())
    assert [event.fact.kind for event in views(journal).pending] == ["started"]

    prepare_spy = Mock(return_value=(document(12.0), {"activation_head": 0}))
    with pytest.raises(ConflictError, match="unresolved local delivery"):
        delivery.deliver(journal, "next", None, prepare=prepare_spy)
    prepare_spy.assert_not_called()

    with pytest.raises(ConflictError, match="unresolved local delivery"):
        delivery.deliver(journal, "direct", document(12.0))


def test_later_request_supersedes_an_unstarted_intent(journal, monkeypatch):
    """An intent without a start fact never wrote bytes, so it cannot wedge.

    The next hourly run uses a fresh request ID; it used to be refused until
    an operator ran resolve-local (2026-12-20 review of #263).
    """
    assert delivery.deliver(journal, "a", document()) == "confirmed"
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_install", Mock(side_effect=OSError("killed")))
        with pytest.raises(OSError, match="killed"):
            delivery.deliver(journal, "b", document(11.0))
    assert [event.fact.kind for event in views(journal).pending] == ["prepared"]

    prepare_spy = Mock(return_value=(document(12.0), {"activation_head": 0}))
    assert delivery.deliver(journal, "c", None, prepare=prepare_spy) == "confirmed"
    prepare_spy.assert_called_once()
    assert not views(journal).pending
    assert delivery.deliver(journal, "b", None) == "superseded"
    assert journal.get(delivery._key("b") + "/start") is None
    assert views(journal).local.height == 2


def test_preflight_does_not_mutate_unstarted_intent_when_blocking_attempt_exists(
    journal, monkeypatch
):
    """When a blocking unresolved attempt coexists with an unstarted intent,
    preflight rejects without mutating the journal."""
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_install", Mock(side_effect=OSError("killed")))
        with pytest.raises(OSError, match="killed"):
            delivery.deliver(journal, "old-gen", document(10.0))
    # Advance generation so "old-gen" is a blocking older-generation prepared intent.
    current = journal.advance()
    # Record a same-generation unstarted intent directly on its own stream.
    unstarted_key = delivery._key("curr-gen")
    current.commit(
        [
            Fact.json(
                unstarted_key + "/intent",
                unstarted_key,
                "prepared",
                {
                    "request": "curr-gen",
                    "policy": None,
                    "mode": "predict",
                    "build": serving_identity(),
                    "expected": 0,
                    "prior": None,
                    "document": document(11.0).to_json(),
                    "target": str(current.path.parent / "forecast.json"),
                },
            )
        ]
    )
    position_before = current.position()
    with pytest.raises(ConflictError, match="unresolved local delivery"):
        delivery.deliver(current, "next-req", document(12.0))
    assert current.position() == position_before
    assert current.get(unstarted_key + "/result") is None


def test_started_candidate_absent_is_superseded_by_activation(journal, monkeypatch):
    """A start fact with the prior bytes still visible proves nothing installed.

    A Lab activation after such a crash used to leave the request unresolved,
    which then blocked every later request (2026-12-20 review of #263).
    """
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "atomic_write_text", Mock(side_effect=OSError("crash")))
        with pytest.raises(OSError, match="crash"):
            delivery.deliver(journal, "a", document(), policy={"activation_head": 0})
    assert journal.get(delivery._key("a") + "/start") is not None
    head = journal.commit([Fact.json("act-1", "activations", "activated", {})])[0]
    with pytest.raises(ConflictError, match="another policy was activated"):
        delivery.deliver(journal, "a", None)
    assert delivery.deliver(journal, "a", None) == "superseded"
    assert not views(journal).pending
    assert (
        delivery.deliver(
            journal, "b", document(12.0), policy={"activation_head": head.seq}
        )
        == "confirmed"
    )


def test_install_rejects_uncertain_and_started_supersession(
    journal, tmp_path, monkeypatch
):
    doc = document()
    delivery.deliver(journal, "first", doc)
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_confirm", Mock(side_effect=OSError("lost")))
        with pytest.raises(OSError, match="lost"):
            delivery.deliver(journal, "again", doc)
    with pytest.raises(ConflictError, match="uncertain"):
        delivery.deliver(journal, "again", doc)
    pos = journal.position()
    with pytest.raises(ConflictError, match="uncertain local outcome"):
        delivery._install(journal, delivery._key("again"))
    with pytest.raises(ConflictError, match="uncertain local outcome"):
        delivery.deliver(journal, "again", doc)
    assert journal.position() == pos

    started_dir = tmp_path / "started_local"
    started_dir.mkdir()
    started_store = Journal.create(started_dir / "runtime.sqlite", "runtime", "test")
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "atomic_write_text", Mock(side_effect=OSError("disk")))
        with pytest.raises(OSError, match="disk"):
            delivery.deliver(started_store, "started-req", document(10.0))
    started_store.commit(
        [delivery_fact("external", document(11.0).to_json().encode(), "b2")]
    )
    started_key = delivery._key("started-req")
    with pytest.raises(ConflictError, match="later head supersedes"):
        delivery._install(started_store, started_key)
    assert started_store.get(started_key + "/result") is None

    unstarted_dir = tmp_path / "unstarted_local"
    unstarted_dir.mkdir()
    unstarted_store = Journal.create(
        unstarted_dir / "runtime.sqlite", "runtime", "test"
    )
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "_install", Mock(side_effect=OSError("paused")))
        with pytest.raises(OSError, match="paused"):
            delivery.deliver(unstarted_store, "prep-req", document(10.0))
    unstarted_store.commit(
        [delivery_fact("external", document(11.0).to_json().encode(), "b2")]
    )
    prep_key = delivery._key("prep-req")
    with pytest.raises(ConflictError, match="later head supersedes"):
        delivery._install(unstarted_store, prep_key)
    assert unstarted_store.get(prep_key + "/result").fact.kind == "superseded"
    assert delivery.deliver(unstarted_store, "prep-req", None) == "superseded"

    act_dir = tmp_path / "started_activation"
    act_dir.mkdir()
    act_store = Journal.create(act_dir / "runtime.sqlite", "runtime", "test")
    head1 = act_store.commit([Fact.json("a1", "activations", "activated", {})])[0]
    with monkeypatch.context() as patch:
        patch.setattr(delivery, "atomic_write_text", Mock(side_effect=OSError("disk")))
        with pytest.raises(OSError, match="disk"):
            delivery.deliver(
                act_store,
                "act-req",
                document(10.0),
                policy={"activation_head": head1.seq},
            )
    act_store.commit([Fact.json("a2", "activations", "activated", {})])
    act_key = delivery._key("act-req")
    with pytest.raises(ConflictError, match="another policy was activated"):
        delivery._install(act_store, act_key)
    # Prior bytes still visible, candidate absent: provably never installed.
    assert act_store.get(act_key + "/result").fact.kind == "superseded"
    assert not views(act_store).pending


def test_project_normalizes_utc_offset_archive_spellings(journal, tmp_path):
    doc_z = replace(document(10.0), issued_at="2026-08-01T12:00:00Z")
    doc_plus = replace(document(11.0), issued_at="2026-08-01T12:00:00+00:00")
    doc_offset = replace(document(12.0), issued_at="2026-08-01T14:00:00+02:00")
    archives_dir = tmp_path / "data/served_forecasts"

    assert delivery.deliver(journal, "z-req", doc_z) == "confirmed"
    archives = sorted(archives_dir.glob("*.json"))
    assert [p.name for p in archives] == ["2026-08-01T12-00-00_00-00.json"]

    # A stale non-canonical alias spelling must be pruned by project().
    stale_alias = archives_dir / "2026-08-01T12-00-00Z.json"
    stale_alias.write_text(doc_z.to_json())

    assert delivery.deliver(journal, "plus-req", doc_plus) == "confirmed"
    archives = sorted(archives_dir.glob("*.json"))
    assert [p.name for p in archives] == ["2026-08-01T12-00-00_00-00.json"]
    assert archives[0].read_text() == doc_plus.to_json()
    assert not stale_alias.exists()
    assert delivery.check_projection(journal) == journal.position()

    assert delivery.deliver(journal, "offset-req", doc_offset) == "confirmed"
    archives = sorted(archives_dir.glob("*.json"))
    assert [p.name for p in archives] == ["2026-08-01T12-00-00_00-00.json"]
    assert archives[0].read_text() == doc_offset.to_json()
    assert delivery.check_projection(journal) == journal.position()


def test_ack_and_reconcile_reject_pre_dispatch_stale_receipt(journal):
    from reports.test_publications import REMOTE

    doc = document()
    raw = doc.to_json().encode()
    delivery.deliver(journal, "first", doc)

    stale_data = _receipt(doc, "data")
    stale_seq = confirm_public(journal, REMOTE, "data", stale_data, source=raw)
    with pytest.raises(TimeoutError):
        delivery.dispatch(
            journal, "first", REMOTE, "data", Mock(side_effect=TimeoutError)
        )
    (attempt,) = views(journal).pending
    assert stale_seq < attempt.seq

    with pytest.raises(ConflictError, match="predates dispatch"):
        delivery.reconcile(journal, "first", REMOTE, "data", stale_data)
    assert views(journal).pending == (attempt,)

    stale_next = _receipt(doc, "next")
    confirm_public(journal, REMOTE, "next", stale_next, source=raw)
    with pytest.raises(ConflictError, match="predates dispatch"):
        delivery.dispatch(
            journal, "first", REMOTE, "next", Mock(return_value=stale_next)
        )


def test_check_projection_rejects_traversal_symlinks_missing_active_and_empty_members(
    tmp_path,
):
    root = tmp_path / "managed_root"
    root.mkdir()
    store = Journal.create(root / "runtime.sqlite", "runtime", "test")
    delivery.deliver(store, "first", document())
    assert delivery.check_projection(store) == store.position()

    cursor = root / "projection.json"
    valid_manifest = json.loads(cursor.read_bytes())

    for bad_path in (
        "",
        ".",
        "../escape.json",
        "/etc/passwd",
        "data\\file.json",
        "data/../data/predict_history.surrogate-issues.json",
    ):
        assert not delivery._canonical_relative(bad_path)
    assert delivery._canonical_relative("data/served_forecasts/a.json")

    # Empty members in projection.json.
    cursor.write_text(json.dumps(valid_manifest | {"members": {}}))
    with pytest.raises(ConflictError, match="stale or incomplete"):
        delivery.check_projection(store)

    # Path traversal member in projection.json (even when target exists).
    outside = tmp_path / "escape.json"
    outside.write_text("{}")
    cursor.write_text(
        json.dumps(
            valid_manifest
            | {
                "members": valid_manifest["members"]
                | {"../escape.json": delivery.digest(outside.read_bytes())}
            }
        )
    )
    with pytest.raises(ConflictError, match="stale or incomplete"):
        delivery.check_projection(store)

    # Missing active_release.json when forecast.json is present.
    cursor.write_text(json.dumps(valid_manifest))
    active = root / "artifacts/active_release.json"
    active.unlink()
    with pytest.raises(ConflictError, match="stale or incomplete"):
        delivery.check_projection(store)
    delivery.rebuild(store)
    assert delivery.check_projection(store) == store.position()

    # Symlinked member file under served_forecasts/.
    archive = next((root / "data/served_forecasts").glob("*.json"))
    archive_copy = tmp_path / "archive_copy.json"
    archive_copy.write_bytes(archive.read_bytes())
    archive.unlink()
    archive.symlink_to(archive_copy)
    with pytest.raises(ConflictError, match="stale or incomplete"):
        delivery.check_projection(store)
    archive.unlink()
    delivery.rebuild(store)
    assert delivery.check_projection(store) == store.position()

    # Symlinked active_release.json.
    active_copy = tmp_path / "active_copy.json"
    active_copy.write_bytes(active.read_bytes())
    active.unlink()
    active.symlink_to(active_copy)
    with pytest.raises(ConflictError, match="redirected projection path"):
        delivery.check_projection(store)


def test_dispatch_releases_store_lock_during_external_push(journal):
    from reports.test_publications import REMOTE

    doc = document()
    delivery.deliver(journal, "first", doc)
    lock_file = str(journal.path) + ".writer.lock"
    with journal.lock(), pytest.raises(Timeout):
        FileLock(lock_file, timeout=0).acquire()

    observed_unlocked = False

    def push(raw: bytes, request: str) -> dict[str, object]:
        nonlocal observed_unlocked
        assert raw == doc.to_json().encode()
        assert request == "first"
        with FileLock(lock_file, timeout=0):
            observed_unlocked = True
        return _receipt(doc, "data")

    seq = delivery.dispatch(journal, "first", REMOTE, "data", push)
    assert observed_unlocked
    assert seq > 0
    assert len(views(journal).public) == 1


@pytest.mark.parametrize("error", [BusyError("locked"), Timeout("writer.lock")])
def test_managed_returns_75_on_contention(
    journal, tmp_path, monkeypatch, capsys, error
):
    monkeypatch.chdir(tmp_path)
    write_config(tmp_path)
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(journal.binding("managed")))
    monkeypatch.setattr(delivery, "load_live_snapshot", Mock(return_value=None))
    monkeypatch.setattr(delivery, "deliver", Mock(side_effect=error))
    args = [
        "--config",
        "config.toml",
        "predict",
        "--out",
        "forecast.json",
        "--managed-journal",
        str(binding),
        "--request-id",
        "busy-1",
    ]
    assert main(args) == 75
    assert "Cannot complete managed delivery" in capsys.readouterr().err
