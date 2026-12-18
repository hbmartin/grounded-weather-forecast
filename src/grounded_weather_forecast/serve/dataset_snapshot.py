"""A consistent, in-memory view of the small live serving dataset."""

import hashlib
import io
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields

import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.dataset.matrix import DatasetPaths
from grounded_weather_forecast.storage import dataset_lock


class DatasetIntegrityError(ValueError):
    """The live files do not match their published manifest."""


@contextmanager
def held_live_dataset(
    config: Config, *, lock_timeout: float | None = None
) -> Iterator[str]:
    """Hold the publication lock and yield the live dataset's fingerprint,
    every file checked against its manifest (``"unknown"`` without one);
    raises ``DatasetIntegrityError`` when they disagree.

    Nothing can publish until the block ends, so what the caller commits in
    it stands for the dataset still live: a fingerprint read and released
    first passed a half-published dataset, or one published just after
    (2026-12-18 review).
    """
    with dataset_lock(config.dataset.dir, timeout=lock_timeout):
        verified = _verified_files(DatasetPaths.in_dir(config.dataset.dir))
        fingerprint = "unknown" if verified is None else verified[0]
        del verified
        yield fingerprint


def _verified_files(paths: DatasetPaths) -> tuple[str, dict[str, bytes]] | None:
    """The fingerprint and bytes of every live file, each checked against
    the manifest; ``None`` with neither. The caller holds the lock."""
    all_files = {
        field.name: getattr(paths, field.name)
        for field in fields(DatasetPaths)
        if field.name != "manifest"
    }
    if not paths.manifest.exists():
        if any(path.exists() for path in all_files.values()):
            raise DatasetIntegrityError("live dataset files exist without a manifest")
        return None
    manifest_bytes = paths.manifest.read_bytes()
    try:
        file_bytes = {name: path.read_bytes() for name, path in all_files.items()}
    except OSError as exc:
        raise DatasetIntegrityError(f"live dataset file missing: {exc}") from exc
    try:
        manifest = json.loads(manifest_bytes)
        fingerprint = str(manifest["fingerprint"])
        if set(manifest["files"]) != set(all_files):
            raise DatasetIntegrityError(
                "live dataset manifest has incomplete file list"
            )
        for name, blob in file_bytes.items():
            expected = str(manifest["files"][name]["sha256_16"])
            actual = hashlib.sha256(blob).hexdigest()[:16]
            if actual != expected:
                raise DatasetIntegrityError(
                    f"{name} differs from the published manifest"
                )
        identity = {
            name: [
                manifest["files"][name]["rows"],
                manifest["files"][name]["sha256_16"],
            ]
            for name in all_files
        }
        computed = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()[:16]
        if fingerprint != computed:
            raise DatasetIntegrityError(
                "live dataset fingerprint differs from manifest files"
            )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, DatasetIntegrityError):
            raise
        raise DatasetIntegrityError(f"invalid live dataset manifest: {exc}") from exc
    return fingerprint, file_bytes


@dataclass(frozen=True, slots=True)
class LiveDatasetSnapshot:
    fingerprint: str
    hourly: pl.DataFrame
    daily: pl.DataFrame
    truth_minute: pl.DataFrame
    truth_hourly: pl.DataFrame = field(default_factory=pl.DataFrame)
    truth_daily: pl.DataFrame = field(default_factory=pl.DataFrame)


def load_live_snapshot(
    config: Config, *, lock_timeout: float | None = None
) -> LiveDatasetSnapshot:
    """Copy and validate under the publication lock, then parse outside it."""
    with dataset_lock(config.dataset.dir, timeout=lock_timeout):
        verified = _verified_files(DatasetPaths.in_dir(config.dataset.dir))
    if verified is None:
        return LiveDatasetSnapshot(
            "unknown", pl.DataFrame(), pl.DataFrame(), pl.DataFrame()
        )
    fingerprint, file_bytes = verified
    try:
        return LiveDatasetSnapshot(
            fingerprint=fingerprint,
            hourly=pl.read_parquet(io.BytesIO(file_bytes["hourly_matrix"])),
            daily=pl.read_parquet(io.BytesIO(file_bytes["daily_matrix"])),
            truth_minute=pl.read_parquet(io.BytesIO(file_bytes["truth_minute"])),
            truth_hourly=pl.read_parquet(io.BytesIO(file_bytes["truth_hourly"])),
            truth_daily=pl.read_parquet(io.BytesIO(file_bytes["truth_daily"])),
        )
    except pl.exceptions.PolarsError as exc:
        raise DatasetIntegrityError(f"corrupt live dataset Parquet: {exc}") from exc
