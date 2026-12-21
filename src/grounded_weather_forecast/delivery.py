"""Exclusive, opt-in local delivery and restart reconciliation for an isolated root."""

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from filelock import Timeout

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.delivery_views import (
    binding,
    confirm_public,
    delivery,
    unresolved,
    views,
)
from grounded_weather_forecast.evaluation import (
    activate_served_document,
    active_release_path,
    managed_serving_identity,
    serving_identity,
)
from grounded_weather_forecast.journal import (
    BusyError,
    ConflictError,
    Event,
    Fact,
    Journal,
    JournalError,
    _sync_directory,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.policy_inputs import issue_current, prepare_current
from grounded_weather_forecast.serve.dataset_snapshot import load_live_snapshot
from grounded_weather_forecast.serve.history import canonical_archive
from grounded_weather_forecast.serve.predict import issue_policy
from grounded_weather_forecast.serve.publish import _ready_document
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.shadow_artifacts import required_string
from grounded_weather_forecast.storage import atomic_write_parquet, atomic_write_text

_LOG = logging.getLogger(__name__)
_DEFAULT_PREPARE_CURRENT = prepare_current
_DEFAULT_ISSUE_POLICY = issue_policy


def _sync_file(path: Path) -> None:
    if os.name != "posix" or not path.exists():
        return
    with path.open("rb") as handle:
        os.fsync(handle.fileno())
    _sync_directory(path.parent)


def _canonical_relative(name: str) -> bool:
    if not name or "\\" in name or name.startswith("/"):
        return False
    posix = PurePosixPath(name)
    return (
        not posix.is_absolute()
        and posix.as_posix() == name
        and name != "."
        and ".." not in posix.parts
    )


def _canonical_issue_archive(history: Path, issued_at: str) -> Path:
    normalized = datetime.fromisoformat(issued_at).astimezone(UTC).isoformat()
    return canonical_archive(history, normalized)


def _visible(target: Path) -> str | None:
    if target.is_symlink():
        raise JournalError("redirected managed output")
    try:
        return digest(target.read_bytes())
    except (FileNotFoundError,):  # noqa: B013
        return None


def _key(request: str) -> str:
    if not request or not request.strip():
        raise JournalError("a stable request ID is required")
    return "delivery/" + digest(request.encode())


def _target(store: Journal) -> Path:
    store.require("runtime")
    return store.path.parent / "forecast.json"


def _projection_owner(store: Journal, *, claim: bool = False) -> None:
    """Check an exclusive root before delivery and before touching derived files."""
    root = _target(store).parent
    cursor = root / "projection.json"
    history = root / "data/predict_history.parquet"
    archives = history.parent / "served_forecasts"
    files = (
        history,
        history.with_suffix(".surrogate-issues.json"),
        active_release_path(root / "artifacts"),
    )
    if any(p.is_symlink() or p.resolve() != p for p in (*files, archives, cursor)):
        raise ConflictError("redirected projection path")
    if cursor.exists():
        try:
            manifest = json.loads(cursor.read_bytes())
        except (OSError, ValueError) as exc:
            raise ConflictError("unreadable projection cursor") from exc
        if not isinstance(manifest, dict):
            raise ConflictError("projection belongs to another installation")
        generation = manifest.get("generation")
        if (
            manifest.get("database") != store.database_id
            or manifest.get("schema") not in (0, 1)
            or type(generation) is not int
            or not 1 <= generation <= store.generation
        ):
            raise ConflictError("projection belongs to another installation")
        return
    if (
        any(p.exists() for p in files)
        or (archives.exists() and not archives.is_dir())
        or (archives.is_dir() and any(archives.iterdir()))
    ):
        raise ConflictError("existing projection without a managed owner")
    if claim:
        # A crash before the first complete cursor must still be repairable.
        owner = {
            "schema": 0,
            "database": store.database_id,
            "generation": store.generation,
        }
        atomic_write_text(encode(owner).decode(), cursor, durable=True)


def _activation_guard(policy: dict[str, object]) -> int:
    # Older intents used "activation" as their concurrency guard.
    raw = (
        policy["activation_head"]
        if "activation_head" in policy
        else policy.get("activation")
    )
    if type(raw) is not int or raw < 0:
        raise JournalError("invalid activation guard")
    return raw


def _is_supersedeable_local(store: Journal, event: Event) -> bool:
    return event.fact.kind == "prepared" and event.generation == store.generation


def _supersede_unstarted(
    store: Journal, pending_local: list[Event] | None = None
) -> None:
    """Close this generation's intents that never started: no bytes were written.

    The start fact is committed before every write, so a prepared intent
    without one never reached the destination. A later request supersedes it,
    as a moved head already does, instead of blocking every later request ID
    until an operator resolves it (2026-12-20 review of #263). Started,
    uncertain and older-generation attempts still require inspection.
    """
    candidates = (
        unresolved(store, store.position()) if pending_local is None else pending_local
    )
    for event in candidates:
        if not _is_supersedeable_local(store, event):
            continue
        key = event.fact.stream
        result = Fact.json(
            key + "/result",
            key,
            "superseded",
            {"prior": event.data()["expected"], "reason": "a later request"},
        )
        store.commit([result], expected={key: event.seq})


def _preflight_local(store: Journal) -> None:
    _projection_owner(store)
    head = store.head("local")
    prior = _visible(_target(store))
    if prior != (head.data()["sha256"] if head else None):
        raise ConflictError("output differs from the confirmed head")
    pending_local = [
        event
        for event in unresolved(store, store.position())
        if event.fact.kind != "dispatch"
    ]
    if any(not _is_supersedeable_local(store, event) for event in pending_local):
        raise ConflictError("unresolved local delivery requires inspection")
    _supersede_unstarted(store, pending_local)


def _prepare(
    store: Journal,
    key: str,
    request: str,
    doc: Forecast,
    mode: str,
    now: datetime,
    policy: dict[str, object] | None = None,
    *,
    build: str,
) -> None:
    _preflight_local(store)
    target = _target(store)
    head = store.head("local")
    prior = _visible(target)
    issue = utc(datetime.fromisoformat(doc.issued_at))
    if head and issue < head.data()["issue"]:
        raise ConflictError("older than local publishing floor")
    delivery(key + "/emission", doc.to_json().encode(), build)
    intent = {
        "request": request,
        "policy": policy,
        "mode": mode,
        "build": build,
        "expected": head.seq if head else 0,
        "prior": prior,
        "document": doc.to_json(),
        "target": str(target),
    }
    # Both managed commands share the same output and the same hold policy.
    hold = doc.status == "degraded" and _ready_document(target, doc, now) is not None
    facts = [Fact.json(key + "/intent", key, "prepared", intent)]
    if hold:
        facts.append(Fact.json(key + "/result", key, "held", {"prior": prior}))
    expected = {"local": intent["expected"], key: 0}
    if policy is not None:
        expected["activations"] = _activation_guard(policy)
    store.commit(facts, expected=expected, at=now)


def _install(store: Journal, key: str) -> str:
    """Resume preparation only when the destination and the prior head still agree."""
    intent = store.get(key + "/intent")
    if not intent or intent.generation != store.generation:
        raise ConflictError("missing or fenced intent")
    if store.get(key + "/uncertain"):
        raise ConflictError("uncertain local outcome, inspect before retry")
    data = intent.data()
    started = store.get(key + "/start")
    if store.heads(["local"])["local"] != data["expected"]:
        if started is None:
            store.commit(
                [
                    Fact.json(
                        key + "/result",
                        key,
                        "superseded",
                        {"prior": data["expected"]},
                    )
                ],
                expected={key: intent.seq},
            )
        raise ConflictError("later head supersedes this request")
    _projection_owner(store)
    observed = _visible(_target(store))
    if started and (observed != data["prior"] or observed == started.data()["sha256"]):
        return _confirm(store, key, recovering=True)
    if (policy := data.get("policy")) is not None:
        prior = _activation_guard(policy)
        current = store.heads(["activations"])["activations"]
        if current != prior:
            # Reaching here with a start fact means the prior bytes are still
            # visible and the candidate's are not, which is exactly when a
            # retry would reinstall it: the candidate provably never became
            # visible, so it is superseded too. Leaving it unresolved would
            # block every later request (2026-12-20 review of #263).
            store.commit(
                [
                    Fact.json(
                        key + "/result",
                        key,
                        "superseded",
                        {
                            "prior_activation_head": prior,
                            "activation_head": current,
                        },
                    )
                ],
                expected={
                    "local": data["expected"],
                    "activations": current,
                    key: (started or intent).seq,
                },
            )
            raise ConflictError("another policy was activated before installation")
    if observed != data["prior"]:
        raise ConflictError("destination changed after preparation")
    if not started:
        start = Fact.json(
            key + "/start",
            key,
            "started",
            {"sha256": digest(data["document"].encode())},
        )
        store.commit([start], expected={"local": data["expected"], key: intent.seq})
    # Same generation and prior head, distinct candidate bytes still absent.
    # Reinstall the exact frozen document, never repeat a public dispatch.
    atomic_write_text(data["document"], _target(store), durable=True)
    return _confirm(store, key, recovering=False)


def _confirm(store: Journal, key: str, *, recovering: bool) -> str:
    intent = store.get(key + "/intent")
    if not intent or intent.generation != store.generation:
        raise ConflictError("missing or fenced intent")
    data = intent.data()
    head = store.head("local")
    if data["expected"] != (head.seq if head else 0):
        raise ConflictError("later head supersedes this request")
    raw = data["document"].encode()
    observed = _visible(_target(store))
    if observed != digest(raw) or (recovering and observed == data["prior"]):
        store.commit(
            [
                Fact.json(
                    key + "/uncertain",
                    key,
                    "uncertain",
                    {"reason": "no unique installation evidence"},
                )
            ]
        )
        raise ConflictError("uncertain local outcome, inspect before retry")
    result = Fact.json(
        key + "/result", key, "confirmed", {"recovered": recovering, "sha256": observed}
    )
    store.commit(
        [delivery(key + "/emission", raw, data["build"]), result],
        expected={"local": data["expected"]},
    )
    return "confirmed"


def resolve_local(store: Journal, position: int, reason: str) -> int:
    """Resolve an interrupted install in its original root without rewriting output."""
    target = _target(store)
    with store.lock():
        attempt = store.at(position)
        key = attempt.fact.stream
        intent = store.get(key + "/intent")
        if (
            not reason.strip()
            or not intent
            or attempt.fact.kind not in {"prepared", "started", "uncertain"}
            or key != _key(intent.data()["request"])
            or intent.data()["target"] != str(target)
        ):
            raise JournalError("expected an original local attempt and a reason")
        if previous := store.get(key + "/result"):
            if (
                previous.data().get("position") != position
                or previous.data().get("reason") != reason
            ):
                raise ConflictError("conflicting local resolution")
            return previous.seq
        head = store.head("local")
        expected = head.seq if head else 0
        observed = _visible(target)
        data = intent.data()
        raw = data["document"].encode()
        evidence = {"position": position, "reason": reason, "visible": observed}
        facts: list[Fact] = []
        if observed == (head.data()["sha256"] if head else None):
            # Same bytes cannot establish whether an earlier rename succeeded.
            result = Fact.json(
                key + "/result", key, "abandoned", evidence | {"outcome": "unknown"}
            )
        elif (
            data["expected"] == expected
            and store.get(key + "/start")
            and observed == digest(raw)
            and observed != data["prior"]
        ):
            facts.append(delivery(key + "/emission", raw, data["build"]))
            result = Fact.json(
                key + "/result",
                key,
                "confirmed",
                evidence | {"recovered": True, "sha256": observed},
            )
        else:
            raise ConflictError("unexpected local bytes, keep the attempt unresolved")
        return store.commit(
            [*facts, result], expected={"local": expected, key: position}
        )[-1].seq


def project(store: Journal) -> int:
    """Install derived files under the delivery lock. Publish the cursor last."""
    root = _target(store).parent
    snapshot = views(store, local_only=True)
    head = store.head("local")
    visible = _visible(_target(store))
    if visible is not None and (not head or visible != head.data()["sha256"]):
        raise ConflictError("installed document differs from the confirmed head")
    _projection_owner(store, claim=True)
    history = root / "data/predict_history.parquet"
    history_frame = snapshot.history
    excluded = sorted(
        {
            row.isoformat()
            for row in history_frame.filter(
                history_frame["observation_source"].is_not_null()
            )["issued_at"]
        }
    )
    surrogate_path = history.with_suffix(".surrogate-issues.json")
    atomic_write_text(
        encode(excluded).decode(),
        surrogate_path,
        durable=True,
    )
    members = {
        "data/predict_history.surrogate-issues.json": digest(
            surrogate_path.read_bytes()
        )
    }
    expected_archives: set[Path] = set()
    for raw in snapshot.documents.values():
        doc = Forecast.from_json(raw.decode())
        archive = _canonical_issue_archive(history, doc.issued_at)
        expected_archives.add(archive)
        if _visible(archive) != digest(raw):
            atomic_write_text(raw.decode(), archive, durable=True)
        members[archive.relative_to(root).as_posix()] = digest(raw)
    archives_dir = history.parent / "served_forecasts"
    if archives_dir.is_dir():
        for existing in archives_dir.iterdir():
            if existing.suffix == ".json" and existing not in expected_archives:
                existing.unlink()
        _sync_directory(archives_dir)
    atomic_write_parquet(history_frame, history)
    _sync_file(history)
    # Restoring history into an empty root must not advertise a live release.
    active_pointer = active_release_path(root / "artifacts")
    if head and visible is not None:
        current = Forecast.from_json(head.data()["document"])
        activate_served_document(
            root / "artifacts", current.release_ids, _target(store)
        )
        _sync_file(active_pointer)
    elif active_pointer.exists():
        active_pointer.unlink()
        _sync_directory(active_pointer.parent)
    manifest = {
        "database": store.database_id,
        "members": members,
        "generation": store.generation,
        "through": snapshot.through,
        "visible_sha256": visible,
        "schema": 1,
        "history_sha256": digest(history.read_bytes()),
    }
    atomic_write_text(encode(manifest).decode(), root / "projection.json", durable=True)
    return snapshot.through


def rebuild(store: Journal) -> int:
    with store.lock():
        return project(store)


def deliver(
    store: Journal,
    request: str,
    doc: Forecast | None,
    *,
    mode: str = "predict",
    now: datetime | None = None,
    project_now: bool = True,
    policy: dict[str, object] | None = None,
    prepare: Callable[[], tuple[Forecast, dict[str, object]]] | None = None,
    build: str | None = None,
) -> str:
    """Install one request's frozen document, recording the build that made it.

    ``build`` defaults to the production ``serving_identity()``, for a document
    production serving produced. Managed issuance passes
    ``managed_serving_identity()``, which also covers the policy inputs.
    """
    if mode not in {"predict", "publish"}:
        raise JournalError("invalid delivery mode")
    target = _target(store)
    key = _key(request)
    with store.lock():
        intent = store.get(key + "/intent")
        if intent:
            data = intent.data()
            if (
                (doc is not None and data["document"] != doc.to_json())
                or data["mode"] != mode
                or data["target"] != str(target)
            ):
                raise ConflictError("request ID already used with a different intent")
            result = store.get(key + "/result")
            if result:
                return result.fact.kind
        else:
            if prepare is not None:
                # One writer owns online expert state and fitting telemetry. No
                # retry of a committed intent repeats these effects, and local
                # guards are checked before any side effects run.
                _preflight_local(store)
                doc, policy = prepare()
            if doc is None:
                raise ConflictError("no prepared request to resume")
            _prepare(
                store,
                key,
                request,
                doc,
                mode,
                now or datetime.now(UTC),
                policy,
                build=serving_identity() if build is None else build,
            )
            if store.get(key + "/result"):
                return "held"
        outcome = _install(store, key)
    if project_now:
        try:
            rebuild(store)
        except (Exception,) as exc:  # noqa: B013 -- visibility is already confirmed
            _LOG.warning("Confirmed output, projection deferred: %s", exc)
    return outcome


def dispatch(
    store: Journal,
    request: str,
    remote: str,
    branch: str,
    push: Callable[[bytes, str], dict[str, Any]],
) -> int:
    """One external attempt, no blind redispatch after lost acknowledgement."""
    remote = required_string(remote, "publication remote")
    branch = required_string(branch, "publication branch")
    key = _key(request)
    stream = key + "/push/" + digest(encode([remote, branch]))
    with store.lock():
        store.require("runtime")
        previous = store.get(stream + "/result")
        if previous:
            if previous.fact.kind != "acknowledged":
                raise ConflictError(
                    "dispatch closed without delivery, use a new request"
                )
            return int(previous.data()["receipt"])
        if any(
            e.fact.kind == "dispatch"
            and (e.data()["remote"], e.data()["branch"]) == (remote, branch)
            for e in unresolved(store, store.position())
        ):
            raise ConflictError("unknown public outcome, reconcile the receipt")
        if store.head(stream):
            raise ConflictError("unknown public outcome, reconcile the receipt")
        event = store.get(key + "/emission")
        intent = store.get(key + "/intent")
        if (
            not intent
            or intent.generation != store.generation
            or not event
            or event != store.head("local")
            or event.generation != store.generation
        ):
            raise ConflictError("only the current confirmed emission can be dispatched")
        raw = event.data()["document"].encode()
        if _visible(_target(store)) != digest(raw):
            raise ConflictError("installed bytes changed")
        store.commit(
            [
                Fact.json(
                    stream + "/start",
                    stream,
                    "dispatch",
                    {
                        "request": request,
                        "source": event.seq,
                        "remote": remote,
                        "branch": branch,
                    },
                )
            ],
            expected={"local": event.seq},
        )
    receipt = push(raw, request)
    with store.lock():
        return _ack(store, stream, raw, remote, branch, receipt)


def _receipt_claimed_elsewhere(store: Journal, stream: str, receipt_seq: int) -> bool:
    return any(
        event.fact.stream != stream
        and event.fact.stream.startswith("delivery/")
        and event.fact.kind == "acknowledged"
        and event.data().get("receipt") == receipt_seq
        for event in store.scan()
    )


def _ack(
    store: Journal,
    stream: str,
    raw: bytes,
    remote: str,
    branch: str,
    receipt: dict[str, Any],
) -> int:
    start = store.get(stream + "/start")
    if start is None:
        raise ConflictError("no dispatch to reconcile")
    if prior := store.get(stream + "/result"):
        if prior.fact.kind != "acknowledged":
            raise ConflictError("conflicting evidence for a refused dispatch")
        accepted = store.at(prior.data()["receipt"])
        if accepted.fact.body != encode(receipt):
            raise ConflictError("conflicting receipt for acknowledged dispatch")
        return accepted.seq
    seq = confirm_public(store, remote, branch, receipt, source=raw)
    if seq <= start.seq or _receipt_claimed_elsewhere(store, stream, seq):
        raise ConflictError("receipt predates dispatch or belongs to another attempt")
    store.commit(
        [Fact.json(stream + "/result", stream, "acknowledged", {"receipt": seq})],
        expected={stream: start.seq},
    )
    return seq


def reconcile(
    store: Journal, request: str, remote: str, branch: str, receipt: dict[str, Any]
) -> int:
    remote = required_string(remote, "publication remote")
    branch = required_string(branch, "publication branch")
    key = _key(request)
    stream = key + "/push/" + digest(encode([remote, branch]))
    with store.lock():
        event = store.get(key + "/emission")
        if not event or not store.get(stream + "/start"):
            raise ConflictError("no dispatch to reconcile")
        return _ack(
            store, stream, event.data()["document"].encode(), remote, branch, receipt
        )


def refuse_dispatch(store: Journal, position: int, evidence: dict[str, Any]) -> int:
    """Close only the specified attempt with independently verified non-delivery."""
    store.require("runtime")
    with store.lock():
        start = store.at(position)
        stream = start.fact.stream
        if start.fact.kind != "dispatch" or not stream.startswith("delivery/"):
            raise JournalError("expected a public dispatch")
        data = start.data()
        source = store.at(data["source"]).data()["sha256"]
        required = {
            "outcome": "not_sent",
            "request": data["request"],
            "remote": data["remote"],
            "branch": data["branch"],
            "source_sha256": source,
            "database_id": store.database_id,
            "dispatch": position,
        }
        if (
            any(evidence.get(k) != v for k, v in required.items())
            or type(evidence["dispatch"]) is not int
            or any(
                not isinstance(evidence.get(k), str) or not evidence[k].strip()
                for k in ("authority", "evidence")
            )
        ):
            raise JournalError(
                "authoritative non-delivery evidence required for this dispatch"
            )
        result = Fact.json(stream + "/result", stream, "refused", evidence)
        if previous := store.get(result.token):
            if previous.fact != result:
                raise ConflictError("conflicting dispatch resolution")
            return previous.seq
        # A crash between receipt validation and acknowledgement can leave a
        # matching public receipt that the operator must reconcile instead.
        for receipt in store.scan(stream="public"):
            item = receipt.data()
            if receipt.seq > position and (
                item.get("remote"),
                item.get("branch"),
                item.get("source_sha256"),
            ) == (data["remote"], data["branch"], source):
                raise ConflictError("matching public receipt, reconcile the dispatch")
        return store.commit([result], expected={stream: position})[0].seq


def _expected_projection_members(store: Journal, through: int) -> dict[str, str]:
    root = _target(store).parent
    history = root / "data/predict_history.parquet"
    snapshot = views(store, through=through, local_only=True)
    excluded = sorted(
        {
            row.isoformat()
            for row in snapshot.history.filter(
                snapshot.history["observation_source"].is_not_null()
            )["issued_at"]
        }
    )
    expected = {
        "data/predict_history.surrogate-issues.json": digest(encode(excluded)),
    }
    for raw in snapshot.documents.values():
        doc = Forecast.from_json(raw.decode())
        archive = _canonical_issue_archive(history, doc.issued_at)
        expected[archive.relative_to(root).as_posix()] = digest(raw)
    return expected


def _verify_active_pointer(root: Path, head_doc: str, visible: str | None) -> bool:
    pointer = active_release_path(root / "artifacts")
    if visible is None:
        return not pointer.exists() and not pointer.is_symlink()
    if pointer.is_symlink() or pointer.resolve() != pointer or not pointer.is_file():
        return False
    try:
        recorded = json.loads(pointer.read_bytes())
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, dict):
        return False
    current = Forecast.from_json(head_doc)
    expected_ids = sorted(set(current.release_ids))
    return recorded.get("release_ids") == expected_ids and recorded.get(
        "output_path"
    ) == str((root / "forecast.json").absolute())


def check_projection(store: Journal) -> int:
    """Refuse mixed or stale exports. The private projection cursor is published last."""
    with store.lock():
        _projection_owner(store)
        root = _target(store).parent
        cursor = root / "projection.json"
        try:
            manifest = json.loads(cursor.read_bytes())
        except (OSError, ValueError) as exc:
            raise ConflictError("projection is stale or incomplete") from exc
        if not isinstance(manifest, dict):
            raise ConflictError("projection is stale or incomplete")
        members = manifest.get("members")
        through = manifest.get("through")
        head = store.head("local")
        visible = _visible(_target(store))
        history_path = root / "data/predict_history.parquet"
        if (
            type(manifest.get("schema")) is not int
            or manifest.get("schema") != 1
            or manifest.get("database") != store.database_id
            or type(manifest.get("generation")) is not int
            or manifest.get("generation") != store.generation
            or type(through) is not int
            or not head
            or through < head.seq
            or through > store.position()
            or manifest.get("visible_sha256") != visible
            or not isinstance(members, dict)
            or history_path.is_symlink()
            or not history_path.is_file()
            or manifest.get("history_sha256") != digest(history_path.read_bytes())
            or not _verify_active_pointer(root, head.data()["document"], visible)
        ):
            raise ConflictError("projection is stale or incomplete")
        expected_members = _expected_projection_members(store, through)
        if set(members) != set(expected_members):
            raise ConflictError("projection is stale or incomplete")
        for relative, checksum in members.items():
            if not isinstance(relative, str) or not _canonical_relative(relative):
                raise ConflictError("projection is stale or incomplete")
            member_path = root / relative
            if (
                member_path.is_symlink()
                or member_path.resolve() != member_path
                or not member_path.is_file()
                or checksum != expected_members[relative]
                or digest(member_path.read_bytes()) != checksum
            ):
                raise ConflictError("projection is stale or incomplete")
        return through


def managed(config: Config, args: argparse.Namespace) -> int:
    """Composition boundary for a separate rehearsal installation."""
    try:
        if (
            not args.managed_journal
            or not args.request_id
            or args.shadow_journal
            or getattr(args, "now", None)
            or getattr(args, "method", "auto") != "auto"
            or getattr(args, "no_history", False)
            or getattr(args, "shadow_capture", None)
            # publish's parser defaults these to None: any value was passed.
            or getattr(args, "recovery_methods", None) is not None
            or getattr(args, "recovery_window", None) is not None
        ):
            raise JournalError(
                "managed delivery requires automatic file output and a request ID"
            )
        store = binding(args.managed_journal, "managed")
        target = _target(store)
        root = target.parent
        if any(
            p.absolute() != expected or p.resolve() != expected
            for p, expected in (
                (Path(args.out), target),
                (config.predict.history_path, root / "data/predict_history.parquet"),
                (config.dataset.dir, root / "data"),
                (config.artifacts_dir, root / "artifacts"),
            )
        ):
            raise JournalError(
                "managed output, history and artifacts require the dedicated root"
            )
        # Load the dataset snapshot outside runtime.lock() so dataset_lock is
        # never acquired while holding runtime.sqlite.writer.lock.
        use_single_pass = (
            prepare_current is _DEFAULT_PREPARE_CURRENT
            and issue_policy is _DEFAULT_ISSUE_POLICY
        )
        key = _key(args.request_id)
        preloaded_dataset = (
            load_live_snapshot(config)
            if use_single_pass and store.get(key + "/intent") is None
            else None
        )

        def prepare() -> tuple[Forecast, dict[str, object]]:
            issue = datetime.now(UTC).replace(second=0, microsecond=0)
            if use_single_pass:
                forecast, policy = issue_current(
                    config,
                    store,
                    issue,
                    args.semantics,
                    dataset=preloaded_dataset,
                )
                return forecast, policy.evidence()
            policy = prepare_current(config, store, issue, args.semantics)
            return issue_policy(config, policy.inputs), policy.evidence()

        result = deliver(
            store,
            args.request_id,
            None,
            mode=args.command,
            prepare=prepare,
            build=managed_serving_identity(),
        )
        print(result)
        if result not in {"confirmed", "held"}:
            return 1
    except (Exception,) as exc:  # noqa: B013 -- fail closed, never fall through to the legacy writer
        print(
            f"Cannot complete managed delivery: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 75 if isinstance(exc, (Timeout, BusyError)) else 1
    return 0
