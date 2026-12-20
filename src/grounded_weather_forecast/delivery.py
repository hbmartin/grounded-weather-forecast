"""Exclusive, opt-in local delivery and restart reconciliation for an isolated root."""

import argparse
import json
import logging
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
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
    serving_identity,
)
from grounded_weather_forecast.journal import (
    ConflictError,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.policy_inputs import prepare_current
from grounded_weather_forecast.serve.history import canonical_archive
from grounded_weather_forecast.serve.predict import issue_policy
from grounded_weather_forecast.serve.publish import _ready_document
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.storage import atomic_write_parquet, atomic_write_text

_LOG = logging.getLogger(__name__)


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
    if any(p.resolve() != p for p in (*files, archives, cursor)):
        raise ConflictError("redirected projection path")
    if cursor.exists():
        manifest = json.loads(cursor.read_bytes())
        if (
            manifest.get("database") != store.database_id
            or manifest.get("schema") not in (0, 1)
            or not 1 <= manifest["generation"] <= store.generation
        ):
            raise ConflictError("projection belongs to another installation")
        return
    if any(p.exists() for p in files) or (
        archives.exists() and any(archives.iterdir())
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
    return int(str(policy.get("activation_head", policy["activation"])))


def _prepare(
    store: Journal,
    key: str,
    request: str,
    doc: Forecast,
    mode: str,
    now: datetime,
    policy: dict[str, object] | None = None,
) -> None:
    _projection_owner(store)
    target = _target(store)
    head = store.head("local")
    prior = _visible(target)
    if prior != (head.data()["sha256"] if head else None):
        raise ConflictError("output differs from the confirmed head")
    issue = utc(datetime.fromisoformat(doc.issued_at))
    if head and issue < head.data()["issue"]:
        raise ConflictError("older than local publishing floor")
    delivery(key + "/emission", doc.to_json().encode(), serving_identity())
    intent = {
        "request": request,
        "policy": policy,
        "mode": mode,
        "build": serving_identity(),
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
    data = intent.data()
    if store.heads(["local"])["local"] != data["expected"]:
        store.commit(
            [Fact.json(key + "/result", key, "superseded", {"prior": data["expected"]})]
        )
        raise ConflictError("later head supersedes this request")
    _projection_owner(store)
    started = store.get(key + "/start")
    observed = _visible(_target(store))
    if started and (observed != data["prior"] or observed == started.data()["sha256"]):
        return _confirm(store, key, recovering=True)
    if (policy := data.get("policy")) is not None:
        prior = _activation_guard(policy)
        current = store.heads(["activations"])["activations"]
        if current != prior:
            store.commit(
                [
                    Fact.json(
                        key + "/result",
                        key,
                        "superseded",
                        {"prior_activation_head": prior, "activation_head": current},
                    )
                ],
                expected={"local": data["expected"], "activations": current},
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
    excluded = sorted(
        {
            row.isoformat()
            for row in snapshot.local.filter(
                snapshot.local["observation_source"].is_not_null()
            )["issued_at"]
        }
    )
    atomic_write_text(
        encode(excluded).decode(),
        history.with_suffix(".surrogate-issues.json"),
        durable=True,
    )
    members = {
        "data/predict_history.surrogate-issues.json": digest(
            history.with_suffix(".surrogate-issues.json").read_bytes()
        )
    }
    for raw in snapshot.documents.values():
        doc = Forecast.from_json(raw.decode())
        archive = canonical_archive(history, doc.issued_at)
        if _visible(archive) != digest(raw):
            atomic_write_text(raw.decode(), archive, durable=True)
        members[str(archive.relative_to(root))] = digest(raw)
    atomic_write_parquet(snapshot.local, history)
    # Restoring history into an empty root must not advertise a live release.
    if head and visible is not None:
        current = Forecast.from_json(head.data()["document"])
        activate_served_document(
            root / "artifacts", current.release_ids, _target(store)
        )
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
) -> str:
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
                # retry of a committed intent repeats these effects.
                _projection_owner(store)
                doc, policy = prepare()
            if doc is None:
                raise ConflictError("no prepared request to resume")
            _prepare(store, key, request, doc, mode, now or datetime.now(UTC), policy)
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
        return _ack(store, stream, raw, remote, branch, receipt)


def _ack(
    store: Journal,
    stream: str,
    raw: bytes,
    remote: str,
    branch: str,
    receipt: dict[str, Any],
) -> int:
    if prior := store.get(stream + "/result"):
        if prior.fact.kind != "acknowledged":
            raise ConflictError("conflicting evidence for a refused dispatch")
        accepted = store.at(prior.data()["receipt"])
        if accepted.fact.body != encode(receipt):
            raise ConflictError("conflicting receipt for acknowledged dispatch")
        return accepted.seq
    seq = confirm_public(store, remote, branch, receipt, source=raw)
    store.commit(
        [Fact.json(stream + "/result", stream, "acknowledged", {"receipt": seq})]
    )
    return seq


def reconcile(
    store: Journal, request: str, remote: str, branch: str, receipt: dict[str, Any]
) -> int:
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
                item["remote"],
                item["branch"],
                item["source_sha256"],
            ) == (data["remote"], data["branch"], source):
                raise ConflictError("matching public receipt, reconcile the dispatch")
        return store.commit([result], expected={stream: position})[0].seq


def check_projection(store: Journal) -> int:
    """Refuse mixed or stale exports. The private projection cursor is published last."""
    with store.lock():
        root = _target(store).parent
        manifest = json.loads((root / "projection.json").read_bytes())
        head = store.head("local")
        if (
            manifest["schema"] != 1
            or manifest["database"] != store.database_id
            or manifest["generation"] != store.generation
            or not head
            or manifest["through"] < head.seq
            or manifest["through"] > store.position()
            or manifest["visible_sha256"] != _visible(_target(store))
            or manifest["history_sha256"]
            != digest((root / "data/predict_history.parquet").read_bytes())
            or any(
                digest((root / relative).read_bytes()) != checksum
                for relative, checksum in manifest["members"].items()
            )
        ):
            raise ConflictError("projection is stale or incomplete")
        return int(manifest["through"])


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

        def prepare() -> tuple[Forecast, dict[str, object]]:
            issue = datetime.now(UTC).replace(second=0, microsecond=0)
            policy = prepare_current(config, store, issue, args.semantics)
            return issue_policy(config, policy.inputs), policy.evidence()

        result = deliver(
            store, args.request_id, None, mode=args.command, prepare=prepare
        )
        print(result)
        if result not in {"confirmed", "held"}:
            return 1
    except (Exception,) as exc:  # noqa: B013 -- fail closed, never fall through to the legacy writer
        print("Cannot complete managed delivery", exc, file=sys.stderr)
        return 75 if isinstance(exc, Timeout) else 1
    return 0
