"""Offline, portable recovery sets. Never install a public document or scheduler."""

import json
import os
import shutil
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Self

from grounded_weather_forecast.dataset.matrix import (
    DatasetManifest,
    DatasetPaths,
    FileInfo,
)
from grounded_weather_forecast.delivery import check_projection, rebuild
from grounded_weather_forecast.journal import Journal, JournalError, encode
from grounded_weather_forecast.lab_catalog import (
    Artifact,
    backup_lab,
    retained,
    verify_backup,
)


def _write(path: Path, fields: object) -> None:
    with path.open("xb") as stream:
        stream.write(encode(fields))
        stream.flush()
        os.fsync(stream.fileno())


def _new(path: Path, source: Path | None = None) -> Path:
    root = path.resolve()
    if path.is_symlink() or (source and root.is_relative_to(source)):
        raise JournalError("use a separate, fresh root")
    root.mkdir(mode=0o700)
    return root


def _status(db: Journal) -> dict[str, Any]:
    through = db.verify()
    return {
        "station": db.station,
        "database_id": db.database_id,
        "generation": db.generation,
        "through": through,
        "lineage": db.at(through).lineage if through else "",
    }


def _calibration(runtime: Journal, destination: Path | None = None) -> None:
    for event in runtime.scan(stream="calibration"):
        key = event.fact.token.removeprefix("calibration/")
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise JournalError("invalid calibration key")
        folder = runtime.path.parent / "calibration" / key
        if folder.resolve() != folder or not folder.is_dir():
            raise JournalError("missing calibration")
        members = {p.name: Artifact.read(p).sha256 for p in folder.iterdir()}
        if members != event.data():
            raise JournalError("calibration evidence changed")
        if destination:
            target = destination / "calibration" / key
            target.mkdir(mode=0o700, parents=True)
            for name in members:
                shutil.copyfile(folder / name, target / name)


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
            if binding.is_symlink() or json.loads(binding.read_bytes())["path"] != str(
                root / f"{role}.sqlite"
            ):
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
        status = {
            "schema": 1,
            "lab": _status(lab),
            "runtime": _status(runtime),
            "objects": sorted(retained(lab)),
        }
        _calibration(runtime)
        for event in runtime.scan(stream="activations"):
            key = event.fact.token.removeprefix("activation/")
            if event.data()["origin"] != lab.database_id or not runtime.get(
                "calibration/" + key
            ):
                raise JournalError("incomplete activation")
        for ack in lab.scan(stream="acks"):
            data = ack.data()
            if (
                data["target"] != runtime.database_id
                or runtime.at(data["activation"]).fact.token
                != "activation/" + ack.fact.token.split("/")[-1]
            ):
                raise JournalError("acknowledgement mismatch")
        if cursor := lab.head("ingest/" + runtime.database_id):
            anchor = cursor.data()
            if runtime.at(anchor["through"]).lineage != anchor["lineage"]:
                raise JournalError("divergent evidence cursor")
        return status

    def _copy(self, root: Path, *, restoring: bool = False) -> Self:
        if restoring:
            # Offline snapshots may be on read-only media. Avoid creating even
            # a writer lock in the original directory.
            lab = self.lab.backup(root / "lab.sqlite")
            for artifact in retained(self.lab).values():
                artifact.retain(lab)
            shutil.copyfile(
                self.lab.path.parent / "recovery.json", root / "recovery.json"
            )
        else:
            lab = backup_lab(self.lab, root / "lab.sqlite")
        runtime = self.runtime.backup(root / "runtime.sqlite")
        _calibration(self.runtime, root)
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
        manifest = json.loads((root / "snapshot.json").read_bytes())
        lab, runtime = manifest["lab"], manifest["runtime"]
        saved = cls(
            Journal(
                root / "lab.sqlite",
                "lab",
                lab["station"],
                lab["database_id"],
                lab["generation"],
            ),
            Journal(
                root / "runtime.sqlite",
                "runtime",
                runtime["station"],
                runtime["database_id"],
                runtime["generation"],
            ),
        )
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
        stores.audit()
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
    refs = generation.data()["objects"]
    roles = [field.name for field in fields(DatasetPaths) if field.name != "manifest"]
    if set(roles) != set(refs) or set(roles) != set(manifest["files"]):
        raise JournalError("incomplete dataset")
    paths = DatasetPaths.in_dir(_new(destination))
    files = {}
    for role in roles:
        artifact = Artifact(**refs[role]).local(lab)
        artifact.verify()
        target = getattr(paths, role)
        shutil.copyfile(artifact.path, target)
        info = FileInfo(**manifest["files"][role])
        if (
            Artifact.read(target).sha256 != artifact.sha256
            or artifact.sha256[:16] != info.sha256_16
        ):
            raise JournalError("dataset changed during restore")
        files[role] = info
    manifest["files"] = files
    doc = DatasetManifest(**manifest)
    if doc.fingerprint != fingerprint:
        raise JournalError("wrong generation")
    with paths.manifest.open("x", encoding="utf-8") as stream:
        stream.write(doc.to_json())
        stream.flush()
        os.fsync(stream.fileno())
