"""Exact Open Sun publication evidence for operator verification."""

import base64
import json
import os
import re
import stat
import subprocess
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Self

from grounded_weather_forecast.config import PublicationArchiveConfig
from grounded_weather_forecast.shadow_artifacts import (
    BINDING,
    EvidenceError,
    existing_directory,
    hex_identity,
    json_object,
    object_value,
    private_directory,
    required_artifact,
    required_string,
    sha256,
    timestamp,
    write_bytes_new,
)

_LOG_PUSH = re.compile(
    rb"^published (?P<issue>\S+) \((?P<status>ready|degraded)\) as "
    rb"(?P<commit>[0-9a-f]{12,40}) to (?P<branch>[^:]+): "
)
_MAX_IMPORT = timedelta(days=30)
INDEX_NAME = "metadata-index.json"
_INDEX_VERSION = 1


@dataclass(frozen=True)
class Publication:
    commit: str
    issued_at: datetime
    published_at: datetime
    payload: bytes
    document: dict[str, Any]


@dataclass(frozen=True)
class PublicationEntry:
    """Verified metadata of one archived record; its payload stays on disk."""

    name: str
    commit: str
    issued_at: datetime
    published_at: datetime
    release_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Indexed:
    size: int
    mtime_ns: int
    entry: PublicationEntry


@dataclass(frozen=True)
class PublicationScan:
    """The earliest verified publication of each issue, with payloads unread."""

    config: PublicationArchiveConfig
    entries: tuple[PublicationEntry, ...] = ()
    rejected: tuple[str, ...] = ()
    index_error: str | None = None

    def publications(
        self, issued_from: datetime, issued_to: datetime, *, rejected: list[str]
    ) -> Iterator[Publication]:
        """Decode, one at a time, entries issued within the inclusive bounds."""
        for entry in self.entries:
            if not issued_from <= entry.issued_at <= issued_to:
                continue
            try:
                yield _verified_entry(self.config, entry)
            except (EvidenceError, OSError) as error:
                rejected.append(f"{entry.name}: {error}")


@dataclass(frozen=True)
class _LoggedPush:
    issue: datetime
    status: str
    commit: str
    branch: str

    @classmethod
    def parse(cls, match: re.Match[bytes]) -> Self:
        """Decode the captured fields strictly; other bytes on the line are ignored."""
        issue, status, commit, branch = (
            match[name].decode("utf-8")
            for name in ("issue", "status", "commit", "branch")
        )
        return cls(timestamp(issue), status, commit, branch)


def archive_root(config: PublicationArchiveConfig) -> Path:
    path = config.archive_dir
    if configured := os.environ.get("GWF_RUNTIME_ROOT"):
        root = Path(configured)
        if not root.is_absolute() or not path.resolve().is_relative_to(root.resolve()):
            raise EvidenceError("publication archive must be under GWF_RUNTIME_ROOT")
    return path


def _publication(commit: object, payload: bytes) -> Publication:
    identity = hex_identity(commit, "publication commit", 40)
    document = json_object(payload, "public forecast")
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != 2
    ):
        raise EvidenceError("unsupported public forecast schema")
    issued = timestamp(required_string(document.get("issued_at"), "public issue"))
    published = timestamp(
        required_string(document.get("published_at"), "public publication")
    )
    if issued > published or document.get("status") not in ("ready", "degraded"):
        raise EvidenceError("invalid public issue, publication time, or status")
    releases = document.get("release_ids")
    if not isinstance(releases, list) or any(
        not isinstance(release, str) for release in releases
    ):
        raise EvidenceError("public forecast requires string release identities")
    if not isinstance(document.get("hourly"), list):
        raise EvidenceError("public forecast requires an hourly array")
    return Publication(identity, issued, published, payload, document)


def _decode(value: object) -> tuple[dict[str, Any], Publication]:
    record = object_value(value, "publication record")
    encoded = required_string(record.get("forecast_base64"), "public forecast payload")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (ValueError,) as error:  # noqa: B013 -- exception tuple convention
        raise EvidenceError("invalid public forecast payload") from error
    evidence = _publication(record.get("commit"), payload)
    if (
        sha256(payload) != record.get("forecast_sha256")
        or record.get("issued_at") != evidence.document.get("issued_at")
        or record.get("published_at") != evidence.document.get("published_at")
    ):
        raise EvidenceError(
            "public forecast payload does not match the publication record"
        )
    return record, evidence


def _destination(record: dict[str, Any], config: PublicationArchiveConfig) -> None:
    if record.get("remote") != config.remote or record.get("branch") != config.branch:
        raise EvidenceError(
            "publication destination differs from configured remote and branch"
        )


def _save(
    config: PublicationArchiveConfig,
    publication: Publication,
    origin: str,
    *,
    dry_run: bool,
) -> bool:
    root = archive_root(config)
    path = root / f"{publication.commit}.json"
    record = {
        "schema_version": 1,
        "origin": origin,
        "commit": publication.commit,
        "remote": config.remote,
        "branch": config.branch,
        "issued_at": publication.document["issued_at"],
        "published_at": publication.document["published_at"],
        "forecast_sha256": sha256(publication.payload),
        "forecast_base64": base64.b64encode(publication.payload).decode("ascii"),
    }
    try:
        if not dry_run:
            private_directory(root)
            write_bytes_new(path, json.dumps(record, allow_nan=False).encode())
            return True
        if not path.exists() and not path.is_symlink():
            return True
    except (FileExistsError,):  # noqa: B013 -- an existing immutable record is a retry
        pass
    previous = _read_record(path, config)
    if previous.payload != publication.payload or previous.commit != publication.commit:
        raise EvidenceError("stored publication conflicts with this commit")
    return False


def archive_publisher_receipt(config: PublicationArchiveConfig, value: object) -> bool:
    record, publication = _decode(value)
    _destination(record, config)
    if (
        type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or type(record.get("public_schema_version")) is not int
        or record["public_schema_version"] != 2
        or record.get("commit_binding") != BINDING
        or not isinstance(record.get("publisher_version"), str)
        or not record["publisher_version"]
        or record["publisher_version"] != publication.document.get("publisher_version")
    ):
        raise EvidenceError("an exact-push publisher receipt is required")
    hex_identity(record.get("source_sha256"), "publisher source SHA-256", 64)
    return _save(config, publication, "publisher-receipt", dry_run=False)


def _read_record(path: Path, config: PublicationArchiveConfig) -> Publication:
    record, publication = _decode(
        json_object(required_artifact(path), "publication archive")
    )
    _destination(record, config)
    if (
        type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or record.get("origin") not in ("publisher-receipt", "verified-git-commit")
        or path.name != f"{publication.commit}.json"
    ):
        raise EvidenceError("invalid archived publication identity")
    return publication


def _entry(name: str, publication: Publication) -> PublicationEntry:
    return PublicationEntry(
        name,
        publication.commit,
        publication.issued_at,
        publication.published_at,
        tuple(publication.document["release_ids"]),
    )


def _verified_entry(
    config: PublicationArchiveConfig, entry: PublicationEntry
) -> Publication:
    publication = _read_record(config.archive_dir / entry.name, config)
    if _entry(entry.name, publication) != entry:
        raise EvidenceError("archived publication changed after it was indexed")
    return publication


def _indexed(name: str, value: object) -> _Indexed:
    item = object_value(value, "publication index entry")
    size, mtime_ns, releases = (
        item.get("size"),
        item.get("mtime_ns"),
        item.get("release_ids"),
    )
    if (
        type(size) is not int
        or type(mtime_ns) is not int
        or not isinstance(releases, list)
        or any(not isinstance(release, str) for release in releases)
    ):
        raise EvidenceError("invalid publication index entry")
    commit = hex_identity(item.get("commit"), "indexed commit", 40)
    if name != f"{commit}.json":
        raise EvidenceError("publication index entry names another commit")
    entry = PublicationEntry(
        name,
        commit,
        timestamp(required_string(item.get("issued_at"), "indexed issue")),
        timestamp(required_string(item.get("published_at"), "indexed publication")),
        tuple(releases),
    )
    return _Indexed(size, mtime_ns, entry)


def _read_index(config: PublicationArchiveConfig) -> dict[str, _Indexed]:
    """Return reusable index entries; anything unusable is decoded again."""
    try:
        index = json_object(
            required_artifact(config.archive_dir / INDEX_NAME), "publication index"
        )
    except (EvidenceError, OSError):
        return {}
    records = index.get("records")
    if (
        type(index.get("schema_version")) is not int
        or index["schema_version"] != _INDEX_VERSION
        or index.get("remote") != config.remote
        or index.get("branch") != config.branch
        or not isinstance(records, dict)
    ):
        return {}
    cached = {}
    for name, value in records.items():
        try:
            cached[name] = _indexed(name, value)
        except (EvidenceError,):  # noqa: B013 -- an unusable entry is decoded again
            continue
    return cached


def _write_index(
    config: PublicationArchiveConfig, records: dict[str, _Indexed]
) -> None:
    from grounded_weather_forecast.storage import (  # noqa: PLC0415 -- publisher stays light
        atomic_write_text,
    )

    document = {
        "schema_version": _INDEX_VERSION,
        "remote": config.remote,
        "branch": config.branch,
        "records": {
            name: {
                "size": item.size,
                "mtime_ns": item.mtime_ns,
                "commit": item.entry.commit,
                "issued_at": item.entry.issued_at.isoformat(),
                "published_at": item.entry.published_at.isoformat(),
                "release_ids": list(item.entry.release_ids),
            }
            for name, item in sorted(records.items())
        },
    }
    atomic_write_text(
        json.dumps(document, allow_nan=False), config.archive_dir / INDEX_NAME
    )


def _record(
    path: Path, config: PublicationArchiveConfig, prior: _Indexed | None
) -> _Indexed:
    metadata = path.lstat()
    if (
        prior is not None
        and stat.S_ISREG(metadata.st_mode)
        and (prior.size, prior.mtime_ns) == (metadata.st_size, metadata.st_mtime_ns)
    ):
        return prior
    entry = _entry(path.name, _read_record(path, config))
    return _Indexed(metadata.st_size, metadata.st_mtime_ns, entry)


def _records(
    config: PublicationArchiveConfig, cached: dict[str, _Indexed]
) -> tuple[dict[str, _Indexed], list[str]]:
    current: dict[str, _Indexed] = {}
    rejected = []
    for path in sorted(config.archive_dir.glob("*.json")):
        if path.name == INDEX_NAME:
            continue
        try:
            current[path.name] = _record(path, config, cached.get(path.name))
        except (EvidenceError, OSError) as error:
            rejected.append(f"{path.name}: {error}")
    return current, rejected


def _earliest_per_issue(
    entries: Iterable[PublicationEntry], now: datetime
) -> tuple[PublicationEntry, ...]:
    earliest: dict[datetime, PublicationEntry] = {}
    for entry in entries:
        if entry.published_at > now:
            continue
        prior = earliest.get(entry.issued_at)
        if prior is None or (entry.published_at, entry.commit) < (
            prior.published_at,
            prior.commit,
        ):
            earliest[entry.issued_at] = entry
    return tuple(sorted(earliest.values(), key=lambda entry: entry.issued_at))


def scan_publications(
    config: PublicationArchiveConfig,
    *,
    now: datetime,
) -> PublicationScan:
    """Index archived records, fully decoding only those not seen before.

    ``metadata-index.json`` is derived: a missing, unreadable or stale index
    costs one full decode and is never evidence by itself.
    """
    root = archive_root(config)
    if not root.exists() and not root.is_symlink():
        return PublicationScan(config)
    existing_directory(root)
    cached = _read_index(config)
    current, rejected = _records(config, cached)
    index_error = None
    if current != cached:
        try:
            _write_index(config, current)
        except (OSError, ValueError) as error:
            index_error = str(error)
    entries = _earliest_per_issue((item.entry for item in current.values()), now)
    return PublicationScan(config, entries, tuple(rejected), index_error)


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(  # noqa: S603 -- fixed git command and validated object names
        ["git", "--no-replace-objects", "-C", str(repo.resolve()), *args],  # noqa: S607
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise EvidenceError(f"git {args[0]} failed in the supplied public repository")
    return result.stdout


def _from_commit(repo: Path, push: _LoggedPush) -> Publication | None:
    matches = _git(repo, "rev-parse", f"--disambiguate={push.commit}").decode().split()
    if not matches:
        return None
    if len(matches) != 1:
        raise EvidenceError("ambiguous logged Git object")
    commit = hex_identity(matches[0], "logged commit", 40)
    if _git(repo, "cat-file", "-t", commit).strip() != b"commit":
        raise EvidenceError("logged object is not a commit")
    entry = _git(repo, "ls-tree", commit, "--", "forecast.json")
    if not entry.startswith((b"100644 blob ", b"100755 blob ")):
        raise EvidenceError("commit lacks a regular forecast.json blob")
    publication = _publication(
        commit, _git(repo, "cat-file", "blob", f"{commit}:forecast.json")
    )
    if (
        publication.issued_at != push.issue
        or publication.document["status"] != push.status
    ):
        raise EvidenceError("commit issue or status disagrees with the push log")
    return publication


def import_publications(
    config: PublicationArchiveConfig,
    repo: Path,
    log: Path,
    since: datetime,
    until: datetime,
    *,
    dry_run: bool,
) -> Counter[str]:
    if not timedelta(0) < until - since <= _MAX_IMPORT:
        raise EvidenceError("import window must be positive and at most 30 days")
    archive_root(config)
    if (
        _git(repo, "config", "--local", "--get", "remote.origin.url").decode().strip()
        != config.remote
    ):
        raise EvidenceError("public repository origin differs from configured remote")
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    with log.open("rb") as stream:
        for line in stream:
            if (match := _LOG_PUSH.match(line)) is None:
                continue
            try:
                push = _LoggedPush.parse(match)
                if not since <= push.issue < until:
                    continue
                if push.branch != config.branch:
                    raise EvidenceError(
                        "logged push branch differs from configured branch"
                    )
                publication = _from_commit(repo, push)
                if publication is None:
                    counts["missing"] += 1
                    continue
                if publication.commit in seen:
                    counts["duplicate"] += 1
                    continue
                added = _save(
                    config, publication, "verified-git-commit", dry_run=dry_run
                )
                counts["accepted" if added else "duplicate"] += 1
                seen.add(publication.commit)
            except (EvidenceError, UnicodeError):
                counts["rejected"] += 1
    return counts
