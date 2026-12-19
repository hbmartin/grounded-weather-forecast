"""Lab-owned records, with explicit acknowledgements at the Runtime boundary."""

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import polars as pl

from grounded_weather_forecast.backtest.score_receipt import read_receipt, receipt_path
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

    def local(self, lab: Journal) -> "Artifact":
        """Resolve a retained object only under the currently opened Lab root."""
        lab.require("lab")
        if len(self.sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.sha256
        ):
            raise JournalError("invalid object digest")
        path = lab.path.parent / "objects" / self.sha256
        if path.resolve() != path:
            raise JournalError("redirected object")
        return replace(self, path=str(path))

    def retain(self, lab: Journal) -> "Artifact":
        self.verify()
        obj = self.local(lab)
        dest = Path(obj.path)
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        if not dest.exists():
            with NamedTemporaryFile(dir=dest.parent) as stage:
                with Path(self.path).open("rb") as source:
                    shutil.copyfileobj(source, stage)
                stage.flush()
                os.fsync(stage.fileno())
                if Artifact.read(Path(stage.name)).sha256 != self.sha256:
                    raise JournalError("artifact changed during staging")
                with suppress(FileExistsError):
                    os.link(stage.name, dest)
                directory = os.open(dest.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        obj.verify()
        return obj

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
        parquet = Path(self.scores.path)
        if Path(self.receipt.path) != receipt_path(parquet) or not read_receipt(
            parquet, strict_io=True, allow_minutely=True
        ):
            raise JournalError("unbound score receipt")
        if (
            receipt.get("evaluation_id") != self.run
            or receipt.get("product") != self.product
        ):
            raise JournalError("wrong evaluation receipt")
        cases = (
            pl.scan_parquet(self.scores.path, glob=False)
            .select("product", "source_kind", "dataset_fingerprint", "evaluation_id")
            .unique()
            .collect()
        )
        if cases.rows() != [(self.product, self.source_kind, self.dataset, self.run)]:
            raise JournalError("inconsistent evaluation provenance")
        self.scores.verify()
        self.receipt.verify()
        with lab.lock():
            registered = replace(
                self, scores=self.scores.retain(lab), receipt=self.receipt.retain(lab)
            )
            return lab.commit(
                [
                    Fact.json(
                        "evaluation/" + self.run,
                        "evaluations",
                        "evaluation",
                        asdict(registered),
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
    approved_at: str
    visible_at: str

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
                    self.approved_at,
                    self.visible_at,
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
        utc(chosen.approved_at),
        utc(chosen.visible_at or chosen.approved_at),
    )


def activate(runtime: Journal, plan: Plan) -> int:
    runtime.require("runtime")
    with runtime.lock():
        return _activate(runtime, plan)


def _activate(runtime: Journal, plan: Plan) -> int:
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
            "approved_at": plan.approved_at,
            "visible_at": plan.visible_at,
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
    actual = approvals(lab, datetime.fromisoformat(plan.visible_at))
    if (
        utc(datetime.fromisoformat(event.data()["approved_at"])) != plan.approved_at
        or utc(actual.visibility()[plan.approval]) != plan.visible_at
    ):
        raise JournalError("approval clocks changed")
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


def active_snapshot(
    runtime: Journal, cutoff: datetime, *, through: int | None = None
) -> ApprovalSnapshot:
    """Only activated content can supply a managed serving choice."""
    runtime.require("runtime")
    utc(cutoff)
    releases = {}
    events = []
    for entry in runtime.scan(stream="activations", through=through):
        data = entry.data()
        release = json.loads(data["release"])
        key = release["release_id"]
        releases[key] = release
        events.append(
            ApprovalEvent(
                data["approval"],
                key,
                data["approved_at"],
                data["sequence"],
                data["visible_at"],
            )
        )
    return ApprovalSnapshot(
        tuple(releases.values()),
        tuple(events),
        cutoff,
        events[-1].sequence if events else 0,
        mode="historical",
    )


def retained(lab: Journal, *, through: int | None = None) -> dict[str, Artifact]:
    """Every catalogued evaluation, data generation and partial partition is a root."""
    lab.require("lab")
    found = {}
    for event in lab.scan(through=through):
        match event.fact.stream:
            case "evaluations":
                data = event.data()
                refs = [data["scores"], data["receipt"]]
            case "partitions":
                refs = [event.data()["artifact"]]
            case "generations":
                refs = list(event.data()["objects"].values())
            case _:
                continue
        for ref in refs:
            artifact = Artifact(**ref).local(lab)
            if artifact.sha256 not in found:
                artifact.verify()
                found[artifact.sha256] = artifact
    return found


def generation(
    lab: Journal, manifest: dict[str, Any], members: dict[str, Artifact]
) -> Event:
    """Install the exact files of a frozen generation before making it selectable."""
    lab.require("lab")
    if (
        not members
        or not manifest["fingerprint"]
        or set(members) != set(manifest["files"])
    ):
        raise JournalError("incomplete dataset generation")
    with lab.lock():
        artifacts = {}
        for name, artifact in members.items():
            info = manifest["files"][name]
            if (
                artifact.sha256[:16] != info["sha256_16"]
                or pl.scan_parquet(artifact.path, glob=False)
                .select(pl.len())
                .collect()
                .item()
                != info["rows"]
            ):
                raise JournalError("dataset member differs from manifest")
            artifacts[name] = asdict(artifact.retain(lab))
        key = manifest["fingerprint"]
        return lab.commit(
            [
                Fact.json("dataset/" + key, "datasets", "dataset", manifest),
                Fact.json(
                    "generation/" + key,
                    "generations",
                    "generation",
                    {"objects": artifacts, "dataset": key},
                ),
            ]
        )[1]


def backup_lab(lab: Journal, destination: Path) -> Journal:
    """Copy a bounded database snapshot and its objects, marking success last."""
    lab.require("lab")
    root = destination.parent
    if root.resolve() == lab.path.parent or (root / "objects").exists():
        raise JournalError("use a fresh recovery directory")
    copy = lab.backup(destination)
    with lab.lock():
        for artifact in retained(lab, through=copy.position()).values():
            artifact.retain(copy)
    roots = retained(copy)
    seal = {
        "database": copy.database_id,
        "through": copy.verify(),
        "objects": sorted(roots),
    }
    with (root / "recovery.json").open("xb") as f:
        f.write(encode(seal))
        f.flush()
        os.fsync(f.fileno())
    return copy


def verify_backup(lab: Journal) -> None:
    seal = json.loads((lab.path.parent / "recovery.json").read_bytes())
    if seal != {
        "database": lab.database_id,
        "through": lab.verify(),
        "objects": sorted(retained(lab)),
    }:
        raise JournalError("restored catalog does not match recovery manifest")


def evaluation_scores(lab: Journal, identifier: str) -> pl.DataFrame:
    lab.require("lab")
    event = lab.get("evaluation/" + identifier)
    if not event:
        raise JournalError("evaluation not registered")
    data = event.data()
    Artifact(**data["receipt"]).local(lab).verify()
    obj = Artifact(**data["scores"]).local(lab)
    obj.verify()
    frame = pl.read_parquet(obj.path, glob=False)
    obj.verify()
    return frame


@dataclass(frozen=True)
class PrunePlan:
    database: str
    generation: int
    position: int
    candidates: tuple[str, ...]


def plan_orphans(lab: Journal) -> PrunePlan:
    """Limit reclamation to never-referenced object installs. All evidence stays pinned."""
    lab.require("lab")
    with lab.lock():
        through = lab.verify()
        roots = retained(lab, through=through)
        objects = lab.path.parent / "objects"
        candidates = []
        if objects.exists():
            for path in objects.iterdir():
                if path.name not in roots and path.name == Artifact.read(path).sha256:
                    candidates.append(path.name)
        return PrunePlan(
            lab.database_id, lab.generation, through, tuple(sorted(candidates))
        )


def quarantine_orphans(lab: Journal, plan: PrunePlan, *, at: datetime) -> int:
    """Keep a recoverable copy. Never delete a retained object or a staging writer."""
    lab.require("lab")
    with lab.lock():
        if (lab.database_id, lab.generation, lab.verify()) != (
            plan.database,
            plan.generation,
            plan.position,
        ):
            raise ConflictError("stale prune plan")
        roots = retained(lab)
        if roots.keys() & set(plan.candidates):
            raise ConflictError("retained object in prune plan")
        folder = lab.path.parent / "quarantine"
        if folder.resolve() != folder:
            raise JournalError("redirected quarantine")
        folder.mkdir(mode=0o700, exist_ok=True)
        for name in plan.candidates:
            obj = Artifact("", name, 0).local(lab)
            path = Path(obj.path)
            if Artifact.read(path).sha256 != name:
                raise JournalError("orphan changed")
        token = f"quarantine/{plan.position}"
        lab.commit([Fact.json(token, "retention", "planned", asdict(plan))], at=at)
        for name in plan.candidates:
            src = lab.path.parent / "objects" / name
            dst = folder / name
            if dst.exists() and Artifact.read(dst).sha256 != name:
                raise JournalError("conflicting quarantine object")
            src.replace(dst)
        return lab.commit(
            [Fact.json(token + "/result", "retention", "quarantined", asdict(plan))],
            at=at,
        )[0].seq
