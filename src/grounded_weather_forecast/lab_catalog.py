"""Lab-owned records, with explicit acknowledgements at the Runtime boundary."""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import polars as pl

from grounded_weather_forecast.backtest.score_receipt import read_receipt, receipt_path
from grounded_weather_forecast.backtest.scores import scan_score_file
from grounded_weather_forecast.journal import (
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
from grounded_weather_forecast.serve.approvals import (
    ApprovalEvent,
    ApprovalSnapshot,
    read_approval_snapshot,
)
from grounded_weather_forecast.storage import (
    FileSignature,
    open_regular_file,
    regular_signature,
    require_unchanged_file,
)

_OBJECT_NAME = re.compile("[0-9a-f]{64}")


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
        if not _OBJECT_NAME.fullmatch(self.sha256):
            raise JournalError("invalid object digest")
        path = lab.path.parent / "objects" / self.sha256
        if path.resolve() != path:
            raise JournalError("redirected object")
        return replace(self, path=str(path))

    def reference(self) -> "Artifact":
        """Paths inside immutable records must also replay after a restore."""
        return replace(self, path="objects/" + self.sha256)

    def retain(self, lab: Journal) -> "Artifact":
        """Install a complete object. Use retain_for_commit to pin a new reference."""
        with retain_for_commit(lab, [self]) as objects:
            return objects[0]

    def _stage(self, lab: Journal) -> tuple["Artifact", FileSignature]:
        """Do all hashing and copying outside the lock shared with reclamation."""
        self.verify()
        obj = self.local(lab)
        dest = Path(obj.path)
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        if not dest.exists():
            with NamedTemporaryFile(dir=dest.parent, prefix=".stage-") as stage:
                path = Path(self.path)
                if not (signature := regular_signature(path)):
                    raise JournalError("missing regular artifact")
                with open_regular_file(path, signature) as source:
                    shutil.copyfileobj(source, stage)
                    require_unchanged_file(path, source, signature)
                stage.flush()
                os.fsync(stage.fileno())
                if Artifact.read(Path(stage.name)).sha256 != self.sha256:
                    raise JournalError("artifact changed during staging")
                with lab.lock():
                    lab.position()  # Check the writer generation before publishing.
                    with suppress(FileExistsError):
                        os.link(stage.name, dest)
                    _sync_directory(dest.parent)
        if not (installed := regular_signature(dest)):
            raise ConflictError("object moved during registration")
        obj.verify()
        return obj, installed

    def verify(self) -> None:
        if self != Artifact.read(Path(self.path)):
            raise JournalError("artifact identity changed")


@contextmanager
def retain_for_commit(
    lab: Journal, sources: Sequence[Artifact]
) -> Iterator[tuple[Artifact, ...]]:
    """Recheck each verified file under the short lock held through catalog commit."""
    lab.require("lab")
    staged = [source._stage(lab) for source in sources]  # noqa: SLF001 -- shared stage and commit boundary
    with lab.lock():
        lab.position()
        for obj, signature in staged:
            if regular_signature(Path(obj.local(lab).path)) != signature:
                raise ConflictError("object moved during registration")
        yield tuple(obj for obj, _ in staged)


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
        if self.source_kind != "live":
            raise JournalError("Lab publication receipts require live evaluations")
        if not lab.get("dataset/" + self.dataset):
            raise JournalError("unregistered dataset")
        self.scores.verify()
        self.receipt.verify()
        parquet = Path(self.scores.path)
        if Path(self.receipt.path) != receipt_path(parquet):
            raise JournalError("unbound score receipt")
        parsed = read_receipt(parquet, strict_io=True, allow_minutely=True)
        if parsed is None:
            raise JournalError("unbound score receipt")
        if parsed.evaluation_id != self.run or parsed.product != self.product:
            raise JournalError("wrong evaluation receipt")
        # Only retain two scalar reductions, even for long minutely products.
        try:
            scan = pl.scan_parquet(self.scores.path, glob=False)
            schema = scan.collect_schema()
            if not {
                "product",
                "source_kind",
                "dataset_fingerprint",
                "evaluation_id",
            } <= set(schema.names()):
                raise JournalError("inconsistent evaluation provenance")
            rows, consistent = (
                scan.select(
                    pl.len(),
                    pl.all_horizontal(
                        pl.col("product") == self.product,
                        pl.col("source_kind") == self.source_kind,
                        pl.col("dataset_fingerprint") == self.dataset,
                        pl.col("evaluation_id") == self.run,
                    )
                    .fill_null(value=False)
                    .all()
                    .alias("consistent"),
                )
                .collect(engine="streaming")
                .row(0)
            )
        except (pl.exceptions.PolarsError,) as exc:  # noqa: B013
            raise JournalError("inconsistent evaluation provenance") from exc
        if not rows or not consistent:
            raise JournalError("inconsistent evaluation provenance")
        with retain_for_commit(lab, [self.scores, self.receipt]) as (
            scores,
            receipt_object,
        ):
            registered = replace(
                self, scores=scores.reference(), receipt=receipt_object.reference()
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


def _dataset_facts(lab: Journal, manifest: dict[str, Any]) -> list[Fact]:
    """Keep the first restorable manifest and record subsequent captures separately."""
    lab.require("lab")
    if not manifest["files"] or not manifest["fingerprint"]:
        raise JournalError("empty dataset")
    token = "dataset/" + manifest["fingerprint"]
    if previous := lab.get(token):
        if previous.data()["files"] != manifest["files"]:
            raise ConflictError("dataset fingerprint reused for different files")
        original = previous.fact
    else:
        original = Fact.json(token, "datasets", "dataset", manifest)
    capture = "capture/" + digest(encode(manifest))
    return [original, Fact.json(capture, "dataset-captures", "capture", manifest)]


def dataset(lab: Journal, manifest: dict[str, Any]) -> Event:
    with lab.lock():
        return lab.commit(_dataset_facts(lab, manifest))[0]


def _read_legacy_release(path: Path) -> bytes:
    if path.is_symlink() or path.resolve(strict=True) != path:
        raise JournalError("redirected release file")
    signature = regular_signature(path)
    if signature is None:
        raise JournalError("missing regular release file")
    with open_regular_file(path, signature) as stream:
        raw = stream.read()
        require_unchanged_file(path, stream, signature)
    return raw


def import_approvals(lab: Journal, directory: Path) -> int:
    """One atomic migration of the reader's validated release and approval facts."""
    lab.require("lab")
    directory = directory.resolve(strict=True)
    snapshot = read_approval_snapshot(directory)
    if snapshot.issues or not snapshot.releases:
        raise JournalError("empty or unreadable release ledger")
    releases = {str(raw["release_id"]): raw for raw in snapshot.releases}
    events = sorted(snapshot.events, key=lambda item: item.sequence)
    if len({e.sequence for e in events}) != len(events) or any(
        e.release_id not in releases for e in events
    ):
        raise JournalError("ambiguous sequence or dangling approval")
    managed_ids = {event.release_id for event in events}
    facts: list[Fact] = []
    for key, raw in sorted(releases.items()):
        # Historical, unmanaged releases can contain NaN. Preserve the exact
        # legacy document, while requiring strict JSON for managed releases.
        original = _read_legacy_release(directory / f"{key}.json")
        if key in managed_ids:
            try:
                encode(raw)
            except (TypeError, ValueError) as exc:
                raise JournalError("managed release contains non-JSON values") from exc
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
    with lab.lock():
        through, guards = lab.snapshot_heads(
            ("releases", "approvals", "approval-index")
        )
        existing_max = max(
            (
                e.data()["sequence"]
                for e in lab.scan(stream="approvals", through=through)
            ),
            default=0,
        )
        new_facts: list[Fact] = []
        last_seq = through
        for fact in facts:
            if existing := lab.get(fact.token):
                if existing.fact != fact:
                    raise ConflictError(f"conflicting retry of {fact.token}")
                last_seq = existing.seq
            else:
                new_facts.append(fact)
        new_sequences = [
            event.sequence
            for event in events
            if lab.get("approval/" + event.approval_id) is None
        ]
        if new_sequences and min(new_sequences) <= existing_max:
            raise ConflictError("out-of-order approval migration")
        if not new_facts:
            return last_seq
        return lab.commit(new_facts, expected=guards)[-1].seq


def _cutoff(cutoff: datetime, simulated_at: datetime | None) -> datetime:
    """Only an explicit offline rehearsal can observe a future instant."""
    utc(cutoff)
    if simulated_at is None:
        return min(cutoff, datetime.now(UTC))
    utc(simulated_at)
    return min(cutoff, simulated_at)


def approvals(
    lab: Journal,
    cutoff: datetime,
    *,
    current: bool = False,
    through: int | None = None,
    simulated_at: datetime | None = None,
) -> ApprovalSnapshot:
    lab.require("lab")
    cutoff = _cutoff(cutoff, simulated_at)
    position = lab.position()
    end = position if through is None else through
    if end < 0 or end > position:
        raise JournalError("invalid snapshot bounds")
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
    guards = {key: 0}
    if parent:
        start = lab.get(parent + "/start")
        if (
            not start
            or start.generation != lab.generation
            or start.fact.stream != parent
            or lab.get(parent + "/end")
        ):
            raise JournalError("no active parent run")
        guards[parent] = start.seq
    lab.commit(
        [
            Fact.json(
                key + "/start", key, "started", {"command": command, "parent": parent}
            )
        ],
        expected=guards,
    )
    try:
        yield key
    except (BaseException,) as exc:  # noqa: B013 -- unwind cancellations too
        kind = "failed" if isinstance(exc, Exception) else "cancelled"
        try:
            lab.commit(
                [Fact.json(key + "/end", key, kind, {"error": type(exc).__name__})]
            )
        except (Exception,) as error:  # noqa: B013 -- preserve the original failure
            exc.add_note(f"Could not record {key} outcome: {error}")
        raise
    else:
        lab.commit([Fact.json(key + "/end", key, "completed", {})])


def reconcile_interrupted_runs(lab: Journal) -> int:
    """Close only starts fenced by an explicit writer-generation change."""
    lab.require("lab")
    closed = 0
    for start in lab.scan():
        key = start.fact.stream
        if (
            start.generation < lab.generation
            and key.startswith("run/")
            and start.fact.token == key + "/start"
            and not lab.get(key + "/end")
        ):
            lab.commit(
                [Fact.json(key + "/end", key, "interrupted", {"start": start.seq})],
                expected={key: start.seq},
            )
            closed += 1
    return closed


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


def approved_plan(
    lab: Journal, cutoff: datetime, *, simulated_at: datetime | None = None
) -> Plan:
    records = approvals(lab, cutoff, simulated_at=simulated_at).records()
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


def _activate(
    lab: Journal,
    runtime: Journal,
    plan: Plan,
    approval_lineage: str,
    simulated_at: datetime | None,
) -> int:
    """Only called after validation against the owning Lab, under the Runtime lock."""
    if runtime.station != plan.station:
        raise ConflictError("wrong station")
    token = "activation/" + plan.identity
    if previous := runtime.get(token):
        return previous.seq
    active = runtime.head("activations")
    if active:
        active_data = active.data()
        if (
            active_data["origin"] != plan.origin
            or active_data["sequence"] >= plan.sequence
        ):
            raise ConflictError("stale plan or changed Lab")
        prior_approval = lab.get("approval/" + str(active_data["approval"]))
        recorded_lineage = active_data.get("approval_lineage")
        if prior_approval is None or (
            recorded_lineage is not None and prior_approval.lineage != recorded_lineage
        ):
            raise ConflictError("divergent approval history")
    visible_dt = datetime.fromisoformat(plan.visible_at).astimezone(UTC)
    commit_at = (simulated_at or datetime.now(UTC)).astimezone(UTC)
    if commit_at < visible_dt or (
        active and commit_at < active.observed.astimezone(UTC)
    ):
        raise ConflictError("non-monotonic activation clock")
    fact = Fact.json(
        token,
        "activations",
        "activated",
        {
            "origin": plan.origin,
            "sequence": plan.sequence,
            "approval": plan.approval,
            "approval_lineage": approval_lineage,
            "approved_at": plan.approved_at,
            "visible_at": plan.visible_at,
            "simulated": simulated_at is not None,
            "release": plan.payload.decode(),
            "prior": active.seq if active else None,
        },
    )
    return runtime.commit(
        [fact], expected={"activations": active.seq if active else 0}, at=commit_at
    )[0].seq


def transfer(
    lab: Journal, runtime: Journal, plan: Plan, *, simulated_at: datetime | None = None
) -> int:
    """A crash after activation can repeat this exchange without reactivation."""
    lab.require("lab")
    runtime.require("runtime")
    event = lab.get("approval/" + plan.approval)
    if (
        not event
        or lab.database_id != plan.origin
        or lab.station != plan.station
        or event.data()["sequence"] != plan.sequence
    ):
        raise JournalError("unknown plan")
    release = lab.get("release/" + event.data()["release_id"])
    if (
        not release
        or encode(release.data()) != plan.payload
        or not release.data().get("release_id")
        or release.data()["release_id"] != event.data()["release_id"]
        or plan.approval != f"{plan.sequence:020d}-{event.data()['release_id']}"
    ):
        raise JournalError("release changed")
    visible = datetime.fromisoformat(plan.visible_at)
    actual = approvals(lab, visible, simulated_at=simulated_at)
    if (
        utc(datetime.fromisoformat(event.data()["approved_at"])) != plan.approved_at
        or plan.approval not in actual.visibility()
        or utc(actual.visibility()[plan.approval]) != plan.visible_at
        or visible > actual.cutoff
    ):
        raise JournalError("approval clocks changed")
    with runtime.lock():
        activation = _activate(lab, runtime, plan, event.lineage, simulated_at)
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
    runtime: Journal,
    cutoff: datetime,
    *,
    through: int | None = None,
    simulated_at: datetime | None = None,
) -> ApprovalSnapshot:
    """Only activated content can supply a managed serving choice."""
    runtime.require("runtime")
    cutoff = _cutoff(cutoff, simulated_at)
    position = runtime.position()
    end = position if through is None else through
    if end < 0 or end > position:
        raise JournalError("invalid snapshot bounds")
    releases = {}
    events = []
    for entry in runtime.scan(stream="activations", through=end):
        data = entry.data()
        if entry.observed > cutoff:
            continue
        release = json.loads(data["release"]) | {"approval_required": True}
        key = release["release_id"]
        releases[key] = release
        visible_dt = max(
            entry.observed.astimezone(UTC),
            datetime.fromisoformat(data["visible_at"]).astimezone(UTC),
        )
        events.append(
            ApprovalEvent(
                data["approval"],
                key,
                data["approved_at"],
                data["sequence"],
                utc(visible_dt),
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
    position = lab.position()
    end = position if through is None else through
    if end < 0 or end > position:
        raise JournalError("invalid snapshot bounds")
    found = {}
    for event in lab.scan(through=end):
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
    for name, artifact in members.items():
        artifact.verify()
        info = manifest["files"][name]
        try:
            row_count = (
                pl.scan_parquet(artifact.path, glob=False)
                .select(pl.len())
                .collect()
                .item()
            )
        except (pl.exceptions.PolarsError,) as exc:  # noqa: B013
            raise JournalError("dataset member differs from manifest") from exc
        if artifact.sha256[:16] != info["sha256_16"] or row_count != info["rows"]:
            raise JournalError("dataset member differs from manifest")
    with retain_for_commit(lab, list(members.values())) as objects:
        artifacts = {
            name: asdict(obj.reference())
            for name, obj in zip(members, objects, strict=True)
        }
        key = manifest["fingerprint"]
        return lab.commit(
            [
                *_dataset_facts(lab, manifest),
                Fact.json(
                    "generation/" + key,
                    "generations",
                    "generation",
                    {"objects": artifacts, "dataset": key},
                ),
            ]
        )[-1]


def backup_lab(lab: Journal, destination: Path) -> Journal:
    """Copy a bounded database snapshot and its objects, marking success last."""
    lab.require("lab")
    destination = destination.absolute()
    root = destination.parent
    recovery = root / "recovery.json"
    if (
        root.resolve() == lab.path.parent
        or (root / "objects").exists()
        or recovery.exists()
        or recovery.is_symlink()
    ):
        raise JournalError("use a fresh recovery directory")
    copy = lab.backup(destination)
    root = copy.path.parent
    # Every referenced object in this immutable prefix remains a retention
    # root even as the source journal advances.
    for artifact in retained(lab, through=copy.position()).values():
        artifact.retain(copy)
    roots = retained(copy)
    seal = {
        "database": copy.database_id,
        "through": copy.verify(),
        "objects": sorted(roots),
    }
    stage: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=root, prefix=".recovery.json.", suffix=".tmp", delete=False
        ) as f:
            f.write(encode(seal))
            f.flush()
            os.fsync(f.fileno())
            stage = Path(f.name)
        os.link(stage, root / "recovery.json")
        _sync_directory(root)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)
    return copy


def verify_backup(lab: Journal) -> None:
    recovery = lab.path.parent / "recovery.json"
    if recovery.is_symlink():
        raise JournalError("redirected recovery manifest")
    try:
        seal = json.loads(recovery.read_bytes())
    except (OSError, ValueError) as exc:
        raise JournalError("unreadable recovery manifest") from exc
    if seal != {
        "database": lab.database_id,
        "through": lab.verify(),
        "objects": sorted(retained(lab)),
    }:
        raise JournalError("restored catalog does not match recovery manifest")


def evaluation_scores(
    lab: Journal, identifier: str, *, compact: bool = False
) -> pl.DataFrame:
    lab.require("lab")
    event = lab.get("evaluation/" + identifier)
    if not event:
        raise JournalError("evaluation not registered")
    data = event.data()
    Artifact(**data["receipt"]).local(lab).verify()
    obj = Artifact(**data["scores"]).local(lab)
    obj.verify()
    if compact:
        frame = scan_score_file(Path(obj.path), compact=True).collect(
            engine="streaming"
        )
    else:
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
    through = lab.verify()
    roots = retained(lab, through=through)
    objects = lab.path.parent / "objects"
    candidates = []
    if objects.resolve() != objects:
        raise JournalError("redirected objects")
    if objects.exists():
        for path in objects.iterdir():
            if (
                _OBJECT_NAME.fullmatch(path.name)
                and path.name not in roots
                and regular_signature(path) is not None
                and path.name == Artifact.read(path).sha256
            ):
                candidates.append(path.name)
    return PrunePlan(
        lab.database_id, lab.generation, through, tuple(sorted(candidates))
    )


def quarantine_orphans(lab: Journal, plan: PrunePlan, *, at: datetime) -> int:
    """Keep a recoverable copy. Never delete a retained object or a staging writer."""
    lab.require("lab")
    token = f"quarantine/{plan.position}"
    planned = lab.get(token)
    resuming = (
        planned is not None
        and planned.fact.stream == "retention"
        and planned.fact.kind == "planned"
        and planned.data() == json.loads(encode(asdict(plan)))
        and lab.get(token + "/result") is None
    )
    expected_position = (
        planned.seq if resuming and planned is not None else plan.position
    )
    if (lab.database_id, lab.generation, lab.verify()) != (
        plan.database,
        plan.generation,
        expected_position,
    ):
        raise ConflictError("stale prune plan")
    roots = retained(lab, through=plan.position)
    if roots.keys() & set(plan.candidates):
        raise ConflictError("retained object in prune plan")
    folder = lab.path.parent / "quarantine"
    if folder.resolve() != folder:
        raise JournalError("redirected quarantine")
    folder.mkdir(mode=0o700, exist_ok=True)
    signatures = {}
    for name in plan.candidates:
        src = Path(Artifact("", name, 0).local(lab).path)
        dst = folder / name
        signatures[src] = regular_signature(src)
        signatures[dst] = regular_signature(dst)
        if src.exists():
            if Artifact.read(src).sha256 != name:
                raise JournalError("orphan changed")
        elif not (resuming and dst.exists()):
            raise JournalError("orphan changed")
        if dst.exists() and Artifact.read(dst).sha256 != name:
            raise JournalError("conflicting quarantine object")
    with lab.lock():
        if lab.position() != expected_position or any(
            path.resolve() != path or regular_signature(path) != signature
            for path, signature in signatures.items()
        ):
            raise ConflictError("stale prune plan")
        if not resuming:
            lab.commit([Fact.json(token, "retention", "planned", asdict(plan))], at=at)
        for name in plan.candidates:
            src = lab.path.parent / "objects" / name
            dst = folder / name
            if src.exists():
                src.replace(dst)
        _sync_directory(folder)
        _sync_directory(lab.path.parent / "objects")
        return lab.commit(
            [Fact.json(token + "/result", "retention", "quarantined", asdict(plan))],
            at=at,
        )[0].seq
