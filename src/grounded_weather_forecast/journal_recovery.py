"""Offline, portable recovery sets. Never install a public document or scheduler."""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Self

import pyarrow.parquet as pq

from grounded_weather_forecast.dataset.matrix import (
    DatasetManifest,
    DatasetPaths,
    FileInfo,
)
from grounded_weather_forecast.delivery import check_projection, project, rebuild
from grounded_weather_forecast.delivery_views import unresolved
from grounded_weather_forecast.journal import (
    Fact,
    Journal,
    JournalError,
    _sync_directory,
    digest,
    encode,
)
from grounded_weather_forecast.lab_catalog import (
    Artifact,
    backup_lab,
    retained,
    verify_backup,
)


def _write_bytes_exclusive(path: Path, raw: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    stage: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            stage = Path(stream.name)
        os.link(stage, path)
        _sync_directory(path.parent)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def _write(path: Path, data: object) -> None:
    _write_bytes_exclusive(path, encode(data))


def _copy_file_durable(source: Path, target: Path) -> None:
    shutil.copyfile(source, target)
    with target.open("rb") as handle:
        os.fsync(handle.fileno())


def _read_json_object(path: Path, message: str) -> dict[str, Any]:
    if path.is_symlink():
        raise JournalError(message)
    try:
        loaded = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise JournalError(message) from exc
    if not isinstance(loaded, dict):
        raise JournalError(message)
    return loaded


def _new(path: Path, source: Path | None = None) -> Path:
    root = path.resolve()
    if path.is_symlink() or (source and root.is_relative_to(source)):
        raise JournalError("use a separate, fresh root")
    root.mkdir(mode=0o700)
    return root


def _status(db: Journal) -> dict[str, Any]:
    through, lineage = db.verify_status()
    return {
        "station": db.station,
        "database_id": db.database_id,
        "generation": db.generation,
        "through": through,
        "lineage": lineage,
    }


def _calibration(
    runtime: Journal,
    destination: Path | None = None,
    *,
    through: int | None = None,
) -> None:
    cal_root = destination / "calibration" if destination is not None else None
    for event in runtime.scan(stream="calibration", through=through):
        if not event.fact.token.startswith("calibration/"):
            raise JournalError("invalid calibration key")
        key = event.fact.token.removeprefix("calibration/")
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise JournalError("invalid calibration key")
        folder = runtime.path.parent / "calibration" / key
        if folder.resolve() != folder or not folder.is_dir():
            raise JournalError("missing calibration")
        members = {p.name: Artifact.read(p).sha256 for p in folder.iterdir()}
        if members != event.data():
            raise JournalError("calibration evidence changed")
        if cal_root is not None:
            cal_root.mkdir(mode=0o700, exist_ok=True)
            target = cal_root / key
            target.mkdir(mode=0o700)
            for name in members:
                _copy_file_durable(folder / name, target / name)
            _sync_directory(target)
    if cal_root is not None and cal_root.exists():
        _sync_directory(cal_root)
        _sync_directory(cal_root.parent)


@dataclass(frozen=True)
class Stores:
    lab: Journal
    runtime: Journal

    @classmethod
    def create(cls, path: Path, station: str) -> Self:
        if not station.strip():
            raise JournalError("empty station")
        root = _new(path)
        stores = cls(
            Journal.create(root / "lab.sqlite", "lab", station),
            Journal.create(root / "runtime.sqlite", "runtime", station),
        )
        stores._bind()
        return stores

    @classmethod
    def open(cls, path: Path) -> Self:
        root = path.resolve(strict=True)
        for role in ("lab", "runtime"):
            binding = root / f"{role}.json"
            data = _read_json_object(binding, "binding points outside installation")
            if data.get("path") != str(root / f"{role}.sqlite"):
                raise JournalError("binding points outside installation")
        stores = cls(
            Journal.bound(root / "lab.json", "lab", "lab"),
            Journal.bound(root / "runtime.json", "runtime", "managed"),
        )
        stores._pair()
        return stores

    def _bind(self) -> None:
        root = self.runtime.path.parent
        _write(root / "lab.json", self.lab.binding("lab"))
        _write(root / "runtime.json", self.runtime.binding("managed"))

    def _pair(self) -> None:
        self.lab.require("lab")
        self.runtime.require("runtime")
        if (
            self.lab.station != self.runtime.station
            or self.lab.path.parent != self.runtime.path.parent
        ):
            raise JournalError("mismatched stores")

    def audit(self) -> dict[str, Any]:
        self._pair()
        lab, runtime = self.lab, self.runtime
        lab_status = _status(lab)
        runtime_status = _status(runtime)
        lab_through = int(lab_status["through"])
        runtime_through = int(runtime_status["through"])
        status = {
            "schema": 1,
            "lab": lab_status,
            "runtime": runtime_status,
            "objects": sorted(retained(lab, through=lab_through)),
        }
        _calibration(runtime, through=runtime_through)
        for event in runtime.scan(stream="activations", through=runtime_through):
            if not event.fact.token.startswith("activation/"):
                raise JournalError("incomplete activation")
            key = event.fact.token.removeprefix("activation/")
            calibration = runtime.get("calibration/" + key)
            if (
                event.data()["origin"] != lab.database_id
                or calibration is None
                or calibration.seq > runtime_through
            ):
                raise JournalError("incomplete activation")
        for ack in lab.scan(stream="acks", through=lab_through):
            data = ack.data()
            if (
                data["target"] != runtime.database_id
                or data["activation"] > runtime_through
                or runtime.at(data["activation"]).fact.token
                != "activation/" + ack.fact.token.split("/")[-1]
            ):
                raise JournalError("acknowledgement mismatch")
        if (cursor := lab.head("ingest/" + runtime.database_id)) and (
            cursor.seq <= lab_through
        ):
            anchor = cursor.data()
            if (
                anchor["through"] > runtime_through
                or runtime.at(anchor["through"]).lineage != anchor["lineage"]
            ):
                raise JournalError("divergent evidence cursor")
        return status

    def _restore_point(self) -> int:
        runtime = self.runtime
        restored = _read_json_object(
            runtime.path.parent / "restored.json", "invalid restore point"
        )
        through = restored.get("through")
        generation = restored.get("generation")
        if (
            type(through) is not int
            or through < 1
            or type(generation) is not int
            or generation < 1
            or generation > runtime.generation
            or restored.get("database_id") != runtime.database_id
            or runtime.verify() < through
            or runtime.at(through).lineage != restored.get("lineage")
        ):
            raise JournalError("invalid restore point")
        return through

    def retire_local(self, position: int, reason: str) -> int:
        """Preserve the unknown outcome while fencing an old attempt after restore."""
        runtime = self.runtime
        with runtime.lock():
            cutoff = self._restore_point()
            pending = runtime.at(position)
            stream = pending.fact.stream
            if (
                pending.generation >= runtime.generation
                or position > cutoff
                or not reason.strip()
                or pending.fact.kind not in {"prepared", "started", "uncertain"}
                or not stream.startswith("delivery/")
                or "/push/" in stream
            ):
                raise JournalError(
                    "expected an unresolved local action from the old installation"
                )
            fact = Fact.json(
                stream + "/result",
                stream,
                "abandoned",
                {"position": position, "reason": reason, "outcome": "unknown"},
            )
            if result := runtime.get(fact.token):
                if result.fact != fact:
                    raise JournalError("conflicting resolution")
                return result.seq
            return runtime.commit([fact], expected={stream: position})[0].seq

    def resume_local(self) -> int:
        """Reconstruct the proven local floor once, without issuing another delivery."""
        runtime = self.runtime
        root = runtime.path.parent
        target = root / "forecast.json"
        with runtime.lock():
            through = self._restore_point()
            head = runtime.head("local")
            if not head or head.seq > through or head.generation >= runtime.generation:
                raise JournalError("expected the unadvanced restored head")
            if any(
                event.fact.kind != "dispatch"
                for event in unresolved(runtime, runtime.position())
            ):
                raise JournalError("inspect unresolved local deliveries first")
            data = head.data()
            raw = data["document"].encode()
            if digest(raw) != data["sha256"] or target.is_symlink():
                raise JournalError("invalid local head or destination")
            if not target.exists():
                _write_bytes_exclusive(target, raw)
            if Artifact.read(target).sha256 != data["sha256"]:
                raise JournalError("installed document conflicts with restored head")
            project(runtime)
            return head.seq

    def _copy(self, root: Path, *, restoring: bool = False) -> Self:
        if restoring:
            # Offline snapshots may be on read-only media. Avoid creating even
            # a writer lock in the original directory, and do not copy a stale
            # recovery.json snapshot cursor into the live restored root.
            lab = self.lab.backup(root / "lab.sqlite")
            for artifact in retained(self.lab).values():
                artifact.retain(lab)
        else:
            lab = backup_lab(self.lab, root / "lab.sqlite")
        runtime = self.runtime.backup(root / "runtime.sqlite")
        _calibration(self.runtime, root)
        if not restoring:
            verify_backup(lab)
        return type(self)(lab, runtime)

    def backup(self, path: Path) -> None:
        status = self.audit()
        root = _new(path, self.runtime.path.parent)
        copy = self._copy(root)
        if copy.audit() != status or self.audit() != status:
            raise JournalError("stores changed during backup")
        _write(root / "snapshot.json", status)

    @classmethod
    def restore(cls, source: Path, destination: Path) -> Self:
        root = source.resolve(strict=True)
        manifest = _read_json_object(root / "snapshot.json", "invalid snapshot")
        lab = manifest.get("lab")
        runtime = manifest.get("runtime")
        if not isinstance(lab, dict) or not isinstance(runtime, dict):
            raise JournalError("invalid snapshot")
        try:
            saved = cls(
                Journal(
                    root / "lab.sqlite",
                    "lab",
                    str(lab["station"]),
                    str(lab["database_id"]),
                    int(lab["generation"]),
                ),
                Journal(
                    root / "runtime.sqlite",
                    "runtime",
                    str(runtime["station"]),
                    str(runtime["database_id"]),
                    int(runtime["generation"]),
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise JournalError("invalid snapshot") from exc
        verify_backup(saved.lab)
        if saved.audit() != manifest:
            raise JournalError("snapshot mismatch")
        target = _new(destination, root)
        copied = saved._copy(target, restoring=True)
        if copied.audit() != manifest:
            raise JournalError("copy mismatch")
        # A recovered installation must reject bindings and unfinished writer
        # intents from the old generation. Keep their evidence for inspection.
        stores = cls(copied.lab.advance(), copied.runtime.advance())
        if stores.runtime.head("local"):
            rebuild(stores.runtime)
            check_projection(stores.runtime)
        status = stores.audit()
        _write(target / "restored.json", status["runtime"])
        stores._bind()
        return stores


def export_dataset(lab: Journal, fingerprint: str, destination: Path) -> None:
    """Restore a named generation to a new directory, publishing its manifest last."""
    lab.require("lab")
    dataset = lab.get("dataset/" + fingerprint)
    generation = lab.get("generation/" + fingerprint)
    if not dataset or not generation:
        raise JournalError("unknown dataset generation")
    manifest = dataset.data()
    refs = generation.data().get("objects")
    roles = [field.name for field in fields(DatasetPaths) if field.name != "manifest"]
    if (
        not isinstance(refs, dict)
        or not isinstance(manifest.get("files"), dict)
        or set(roles) != set(refs)
        or set(roles) != set(manifest["files"])
    ):
        raise JournalError("incomplete dataset")
    dest_root = _new(destination, lab.path.parent)
    paths = DatasetPaths.in_dir(dest_root)
    files: dict[str, FileInfo] = {}
    for role in roles:
        artifact = Artifact(**refs[role]).local(lab)
        artifact.verify()
        target = getattr(paths, role)
        _copy_file_durable(Path(artifact.path), target)
        try:
            info = FileInfo(**manifest["files"][role])
        except (TypeError, ValueError) as exc:
            raise JournalError("invalid dataset manifest") from exc
        actual_rows = pq.ParquetFile(target).metadata.num_rows
        if (
            Artifact.read(target).sha256 != artifact.sha256
            or artifact.sha256[:16] != info.sha256_16
            or actual_rows != info.rows
        ):
            raise JournalError("dataset changed during restore")
        files[role] = info
    expected_fingerprint = hashlib.sha256(
        json.dumps(
            {name: [info.rows, info.sha256_16] for name, info in files.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    if expected_fingerprint != fingerprint:
        raise JournalError("wrong generation")
    try:
        doc = DatasetManifest(
            created_at=str(manifest["created_at"]),
            sources=tuple(str(s) for s in manifest["sources"]),
            snapshots=int(manifest["snapshots"]),
            files=files,
            fingerprint=str(manifest["fingerprint"]),
            truth_snapshot_at=manifest.get("truth_snapshot_at"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise JournalError("invalid dataset manifest") from exc
    if doc.fingerprint != fingerprint:
        raise JournalError("wrong generation")
    _sync_directory(dest_root)
    _write_bytes_exclusive(paths.manifest, doc.to_json().encode("utf-8"))
