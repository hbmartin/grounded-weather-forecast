"""Lab-owned records, with explicit acknowledgements at the Runtime boundary."""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import polars as pl

from grounded_weather_forecast.journal import (
    ConflictError,
    Event,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.serve.approvals import (
    ApprovalEvent,
    ApprovalSnapshot,
    read_approval_snapshot,
)
from grounded_weather_forecast.storage import (
    open_regular_file,
    regular_signature,
    require_unchanged_file,
)


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str
    size: int

    @classmethod
    def read(cls, path: Path) -> "Artifact":
        signature = regular_signature(path)
        if not signature:
            raise JournalError(f"missing regular artifact {path}")
        with open_regular_file(path, signature) as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            require_unchanged_file(path, stream, signature)
        return cls(str(path.absolute()), checksum, signature.size)

    def verify(self) -> None:
        if self != Artifact.read(Path(self.path)):
            raise JournalError("artifact identity changed")


@dataclass(frozen=True)
class Evaluation:
    run: str
    dataset: str
    product: str
    source_kind: str
    specification: dict[str, Any]
    scores: Artifact
    receipt: Artifact

    def register(self, lab: Journal) -> Event:
        lab.require("lab")
        if self.source_kind not in {"live", "synthetic"} or not lab.get(
            "dataset/" + self.dataset
        ):
            raise JournalError("unregistered dataset or source kind")
        self.scores.verify()
        self.receipt.verify()
        receipt = json.loads(Path(self.receipt.path).read_bytes())
        if (
            receipt.get("evaluation_id") != self.run
            or receipt.get("product") != self.product
        ):
            raise JournalError("wrong evaluation receipt")
        cases = (
            pl.scan_parquet(self.scores.path)
            .select("product", "source_kind", "dataset_fingerprint", "evaluation_id")
            .unique()
            .collect()
        )
        if cases.rows() != [(self.product, self.source_kind, self.dataset, self.run)]:
            raise JournalError("inconsistent evaluation provenance")
        self.scores.verify()
        self.receipt.verify()
        return lab.commit(
            [
                Fact.json(
                    "evaluation/" + self.run, "evaluations", "evaluation", asdict(self)
                )
            ]
        )[0]


def dataset(lab: Journal, manifest: dict[str, Any]) -> Event:
    lab.require("lab")
    if not manifest["files"] or not manifest["fingerprint"]:
        raise JournalError("empty dataset")
    return lab.commit(
        [
            Fact.json(
                "dataset/" + manifest["fingerprint"], "datasets", "dataset", manifest
            )
        ]
    )[0]


def import_approvals(lab: Journal, directory: Path) -> int:
    """One atomic migration of the reader's validated release and approval facts."""
    lab.require("lab")
    snapshot = read_approval_snapshot(directory)
    if snapshot.issues or not snapshot.releases:
        raise JournalError("empty or unreadable release ledger")
    releases = {str(raw["release_id"]): raw for raw in snapshot.releases}
    events = sorted(snapshot.events, key=lambda item: item.sequence)
    if len({e.sequence for e in events}) != len(events) or any(
        e.release_id not in releases for e in events
    ):
        raise JournalError("ambiguous sequence or dangling approval")
    facts = []
    for key, raw in sorted(releases.items()):
        # Historical, unmanaged releases can contain NaN. Preserve the exact
        # legacy document. New plan transfers still use strict JSON.
        original = (directory / f"{key}.json").read_bytes()
        if json.loads(original) != raw:
            raise JournalError("release changed during migration")
        facts.append(Fact("release/" + key, "releases", "release", original))
    for event in events:
        facts.extend(
            (
                Fact.json(
                    "approval/" + event.approval_id,
                    "approvals",
                    "approval",
                    asdict(event),
                ),
                Fact.json(
                    f"sequence/{event.sequence}",
                    "approval-index",
                    "sequence",
                    {"approval": event.approval_id},
                ),
            )
        )
    return lab.commit(facts)[-1].seq


def approvals(
    lab: Journal, cutoff: datetime, *, current: bool = False, through: int | None = None
) -> ApprovalSnapshot:
    lab.require("lab")
    utc(cutoff)
    end = lab.position() if through is None else through
    releases = tuple(e.data() for e in lab.scan(stream="releases", through=end))
    events = tuple(
        ApprovalEvent(**e.data()) for e in lab.scan(stream="approvals", through=end)
    )
    return ApprovalSnapshot(
        releases,
        events,
        cutoff,
        max((e.sequence for e in events), default=0),
        mode="current" if current else "historical",
    )


@contextmanager
def run(lab: Journal, command: str, *, parent: str | None = None) -> Iterator[str]:
    lab.require("lab")
    key = "run/" + uuid4().hex
    if parent and (not lab.get(parent + "/start") or lab.get(parent + "/end")):
        raise JournalError("no active parent run")
    lab.commit(
        [
            Fact.json(
                key + "/start", key, "started", {"command": command, "parent": parent}
            )
        ],
        expected={key: 0},
    )
    try:
        yield key
    except (Exception,) as exc:  # noqa: B013 -- retain the exception class and propagate
        lab.commit(
            [Fact.json(key + "/end", key, "failed", {"error": type(exc).__name__})]
        )
        raise
    else:
        lab.commit([Fact.json(key + "/end", key, "completed", {})])


@dataclass(frozen=True)
class Plan:
    station: str
    origin: str
    sequence: int
    approval: str
    payload: bytes

    @property
    def identity(self) -> str:
        return digest(
            encode(
                [
                    self.station,
                    self.origin,
                    self.sequence,
                    self.approval,
                    digest(self.payload),
                ]
            )
        )


def approved_plan(lab: Journal, cutoff: datetime) -> Plan:
    records = approvals(lab, cutoff).records()
    if not records or not records[0].approval_id:
        raise JournalError("no visible managed approval")
    chosen = records[0]
    return Plan(
        lab.station,
        lab.database_id,
        chosen.sequence,
        str(chosen.approval_id),
        encode(chosen.release),
    )


def activate(runtime: Journal, plan: Plan) -> int:
    runtime.require("runtime")
    if runtime.station != plan.station:
        raise ConflictError("wrong station")
    token = "activation/" + plan.identity
    if previous := runtime.get(token):
        return previous.seq
    active = runtime.head("activations")
    if active and (
        active.data()["origin"] != plan.origin
        or active.data()["sequence"] >= plan.sequence
    ):
        raise ConflictError("stale plan or changed Lab")
    fact = Fact.json(
        token,
        "activations",
        "activated",
        {
            "origin": plan.origin,
            "sequence": plan.sequence,
            "approval": plan.approval,
            "release": plan.payload.decode(),
            "prior": active.seq if active else None,
        },
    )
    return runtime.commit(
        [fact], expected={"activations": active.seq if active else 0}
    )[0].seq


def transfer(lab: Journal, runtime: Journal, plan: Plan) -> int:
    """A crash after activation can repeat this exchange without reactivation."""
    lab.require("lab")
    event = lab.get("approval/" + plan.approval)
    if (
        not event
        or lab.database_id != plan.origin
        or lab.station != plan.station
        or event.data()["sequence"] != plan.sequence
    ):
        raise JournalError("unknown plan")
    release = lab.get("release/" + event.data()["release_id"])
    if not release or encode(release.data()) != plan.payload:
        raise JournalError("release changed")
    activation = activate(runtime, plan)
    lab.commit(
        [
            Fact.json(
                "ack/" + runtime.database_id + "/" + plan.identity,
                "acks",
                "activated",
                {"target": runtime.database_id, "activation": activation},
            )
        ]
    )
    return activation


def ingest_evidence(lab: Journal, runtime: Journal, *, limit: int = 128) -> int:
    """Advance a contiguous cursor with the exact delivered evidence in one transaction."""
    lab.require("lab")
    runtime.require("runtime")
    if lab.station != runtime.station:
        raise ConflictError("different stations")
    key = "ingest/" + runtime.database_id
    cursor = lab.head(key)
    start = cursor.data()["through"] if cursor else 0
    if start > runtime.position():
        raise ConflictError("producer is behind the acknowledged cursor")
    if limit < 1:
        raise JournalError("invalid evidence batch size")
    # Read the cursor anchor and the new events in one SQLite snapshot. A
    # restore may share the original database ID and reach the same position
    # by committing different events.
    if cursor:
        batch = runtime.events(after=start - 1, limit=limit + 1)
        if (
            not batch
            or batch[0].seq != start
            or batch[0].lineage != cursor.data()["lineage"]
        ):
            raise ConflictError("divergent evidence history")
        batch = batch[1:]
    else:
        batch = runtime.events(limit=limit)
    if not batch:
        return start
    facts = []
    for seq, event in enumerate(batch, start + 1):
        if event.seq != seq:
            raise ConflictError("evidence gap")
        if event.fact.stream in {"local", "public"}:
            facts.append(
                Fact.json(
                    f"{key}/event/{seq}",
                    "verification",
                    "evidence",
                    {
                        "source": runtime.database_id,
                        "sequence": seq,
                        "view": event.fact.stream,
                        "observed": utc(event.observed),
                        "record": event.data(),
                    },
                )
            )
    end = batch[-1].seq
    facts.append(
        Fact.json(
            f"{key}/cursor/{end}",
            key,
            "cursor",
            {"through": end, "lineage": batch[-1].lineage},
        )
    )
    lab.commit(facts, expected={key: cursor.seq if cursor else 0})
    return end
