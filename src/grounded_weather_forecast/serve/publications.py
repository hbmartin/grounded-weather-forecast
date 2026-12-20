"""Exact Open Sun publication evidence for operator verification."""

import base64
import json
import os
import re
import stat
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
from typing import Any, NamedTuple, Self

from filelock import Timeout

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
from grounded_weather_forecast.storage import locked_path

_LOG_PUSH = re.compile(
    rb"^published (?P<issue>\S*) \((?P<status>[^)\r\n]*)\) as "
    rb"(?P<commit>\S*) to (?P<branch>[^:\r\n]*): "
)
_MAX_IMPORT = timedelta(days=30)
INDEX_NAME = "metadata-index.json"
_INDEX_VERSION = 2
_INDEX_LOCK_TIMEOUT = 2.0
# The local variables reported by git rev-parse --local-env-vars.
_GIT_LOCAL_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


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


class _FileIdentity(NamedTuple):
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _Indexed:
    file: _FileIdentity
    entry: PublicationEntry


class PublicationIndexMismatchError(EvidenceError):
    """A readable archive record disagrees with the scan's snapshot."""


@dataclass(frozen=True)
class PublicationScan:
    """Archive candidates ordered by issue, publication time, and commit."""

    config: PublicationArchiveConfig
    records: tuple[_Indexed, ...] = ()
    rejected: tuple[str, ...] = ()
    index_error: str | None = None
    indexed: dict[str, _Indexed] = field(
        default_factory=dict, repr=False, compare=False
    )

    def historical_entries(self, before: datetime) -> Iterator[PublicationEntry]:
        """Use the first validated metadata entry per issue outside the window."""
        for issue, records in groupby(
            self.records, key=lambda item: item.entry.issued_at
        ):
            if issue >= before:
                break
            yield next(records).entry

    def publications(
        self,
        issued_from: datetime,
        issued_to: datetime,
        *,
        selected: list[PublicationEntry],
        rejected: list[str],
        rebuild_on_mismatch: bool,
        unreadable: set[str] | None = None,
    ) -> Iterator[Publication]:
        """Yield the first readable, verified publication per in-window issue."""
        for issue, records in groupby(
            self.records, key=lambda item: item.entry.issued_at
        ):
            if issued_from <= issue <= issued_to:
                for record in records:
                    if publication := self._candidate(
                        record, rejected, rebuild_on_mismatch=rebuild_on_mismatch
                    ):
                        selected.append(record.entry)
                        yield publication
                        break
                    if unreadable is not None:
                        unreadable.add(record.entry.name)

    def _candidate(
        self, record: _Indexed, rejected: list[str], *, rebuild_on_mismatch: bool
    ) -> Publication | None:
        try:
            return _verified_entry(self.config, record)
        except (EvidenceError, OSError) as error:
            if rebuild_on_mismatch and isinstance(error, PublicationIndexMismatchError):
                raise
            rejected.append(f"{record.entry.name}: {error}")
            return None


@dataclass(frozen=True)
class _LoggedPush:
    issue: datetime
    status: str
    commit: str
    branch: str

    @classmethod
    def parse(cls, match: re.Match[bytes], issue: datetime) -> Self:
        status, commit, branch = (
            match[name].decode("utf-8") for name in ("status", "commit", "branch")
        )
        if status not in ("ready", "degraded") or not re.fullmatch(
            r"[0-9a-f]{12,40}", commit
        ):
            raise EvidenceError("invalid logged publication status or commit")
        return cls(issue, status, commit, branch)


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


def _destination(record: dict[str, Any], remote: str, branch: str) -> None:
    expected_remote = required_string(remote, "publication remote")
    expected_branch = required_string(branch, "publication branch")
    if (
        record.get("remote") != expected_remote
        or record.get("branch") != expected_branch
    ):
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


def validate_publisher_receipt(remote: str, branch: str, value: object) -> Publication:
    """Validate an exact-push receipt independently of its storage destination."""
    record, publication = _decode(value)
    _destination(record, remote, branch)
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
    return publication


def archive_publisher_receipt(config: PublicationArchiveConfig, value: object) -> bool:
    publication = validate_publisher_receipt(config.remote, config.branch, value)
    return _save(config, publication, "publisher-receipt", dry_run=False)


def _read_record(path: Path, config: PublicationArchiveConfig) -> Publication:
    record, publication = _decode(
        json_object(required_artifact(path), "publication archive")
    )
    _destination(record, config.remote, config.branch)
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


def _file_identity(path: Path) -> _FileIdentity:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise EvidenceError("publication archive entry must be a regular file")
    return _FileIdentity(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )


def _verified_entry(config: PublicationArchiveConfig, record: _Indexed) -> Publication:
    entry = record.entry
    path = config.archive_dir / entry.name
    publication = _read_record(path, config)
    if _file_identity(path) != record.file or _entry(entry.name, publication) != entry:
        raise PublicationIndexMismatchError(
            "archived publication changed after it was indexed"
        )
    return publication


def _indexed(name: str, value: object) -> _Indexed:
    item = object_value(value, "publication index entry")
    file, releases = item.get("file"), item.get("release_ids")
    if (
        not isinstance(file, list)
        or len(file) != len(_FileIdentity._fields)
        or any(type(field) is not int for field in file)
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
    if entry.issued_at > entry.published_at:
        raise EvidenceError("invalid indexed issue and publication times")
    return _Indexed(_FileIdentity(*file), entry)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _destination_digest(config: PublicationArchiveConfig) -> str:
    return sha256(_canonical_json((config.remote, config.branch)))


def _read_index(config: PublicationArchiveConfig) -> dict[str, _Indexed] | None:
    """Validate the complete metadata snapshot before it can filter evidence."""
    path = config.archive_dir / INDEX_NAME
    try:
        if os.name == "posix" and path.lstat().st_mode & 0o077:
            return None
        index = json_object(required_artifact(path), "publication index")
        checksum = index.pop("index_sha256", None)
        if (
            type(index.get("schema_version")) is not int
            or index["schema_version"] != _INDEX_VERSION
            or index.get("destination_sha256") != _destination_digest(config)
            or checksum != sha256(_canonical_json(index))
        ):
            return None
        records = object_value(index.get("records"), "publication index records")
        return {name: _indexed(name, value) for name, value in records.items()}
    except (OSError, ValueError):
        return None


def _write_index(
    config: PublicationArchiveConfig, records: dict[str, _Indexed]
) -> None:
    document: dict[str, object] = {
        "schema_version": _INDEX_VERSION,
        "destination_sha256": _destination_digest(config),
        "records": {
            name: {
                "file": list(item.file),
                "commit": item.entry.commit,
                "issued_at": item.entry.issued_at.isoformat(),
                "published_at": item.entry.published_at.isoformat(),
                "release_ids": list(item.entry.release_ids),
            }
            for name, item in records.items()
        },
    }
    document["index_sha256"] = sha256(_canonical_json(document))
    payload = _canonical_json(document)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=config.archive_dir, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        temporary.replace(config.archive_dir / INDEX_NAME)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _record(
    path: Path, config: PublicationArchiveConfig, prior: _Indexed | None
) -> _Indexed:
    file = _file_identity(path)
    if prior is not None and prior.file == file:
        return prior
    entry = _entry(path.name, _read_record(path, config))
    if _file_identity(path) != file:
        raise EvidenceError("archived publication changed while building the index")
    return _Indexed(file, entry)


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


def _ordered_candidates(
    records: Iterable[_Indexed], now: datetime
) -> tuple[_Indexed, ...]:
    return tuple(
        sorted(
            (item for item in records if item.entry.published_at <= now),
            key=lambda item: (
                item.entry.issued_at,
                item.entry.published_at,
                item.entry.commit,
            ),
        )
    )


@dataclass(frozen=True)
class PublicationIndex:
    """One locked read, verification, and update of the derived cache."""

    config: PublicationArchiveConfig
    cached: dict[str, _Indexed] | None = None
    writable: bool = False
    error: str | None = None

    def scan(self, now: datetime, *, rebuild: bool) -> PublicationScan:
        current, rejected = _records(self.config, {} if rebuild else self.cached or {})
        return PublicationScan(
            self.config,
            _ordered_candidates(current.values(), now),
            tuple(rejected),
            indexed=current,
        )

    def save(self, scan: PublicationScan, unreadable: Iterable[str] = ()) -> str | None:
        if not self.writable:
            return self.error
        current = scan.indexed.copy()
        for name in unreadable:
            current.pop(name, None)
        if current != self.cached:
            try:
                _write_index(self.config, current)
            except (OSError, ValueError) as error:
                # Do not leave a known-stale snapshot in use if replacement
                # failed but the old index can still be removed.
                if self.cached and self.cached.keys() - current.keys():
                    with suppress(OSError):
                        (self.config.archive_dir / INDEX_NAME).unlink(missing_ok=True)
                return str(error)
        return None


@contextmanager
def publication_index(config: PublicationArchiveConfig) -> Iterator[PublicationIndex]:
    root = archive_root(config)
    if not root.exists() and not root.is_symlink():
        yield PublicationIndex(config)
        return
    existing_directory(root)
    with ExitStack() as stack:
        try:
            stack.enter_context(
                locked_path(root / INDEX_NAME, timeout=_INDEX_LOCK_TIMEOUT)
            )
        except (OSError, Timeout) as error:
            yield PublicationIndex(config, error=str(error))
        else:
            yield PublicationIndex(config, _read_index(config), writable=True)


def scan_publications(
    config: PublicationArchiveConfig,
    *,
    now: datetime,
    rebuild: bool = False,
) -> PublicationScan:
    """Index archived records, decoding only new or changed files on a warm scan."""
    with publication_index(config) as index:
        scan = index.scan(now, rebuild=rebuild)
        return replace(scan, index_error=index.save(scan))


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(  # noqa: S603 -- fixed git command and validated object names
        ["git", "--no-replace-objects", "-C", str(repo.resolve()), *args],  # noqa: S607
        env={
            key: value
            for key, value in os.environ.items()
            if key not in _GIT_LOCAL_ENV
            and not key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
        }
        | {"GIT_NO_LAZY_FETCH": "1"},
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


def _log_lines(stream: Iterable[bytes]) -> Iterator[bytes]:
    """Yield push-log lines ended by \\n, \\r\\n or a bare \\r, as text mode did."""
    for chunk in stream:
        yield from chunk.splitlines()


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
        for line in _log_lines(stream):
            if (match := _LOG_PUSH.match(line)) is None:
                continue
            try:
                issue = timestamp(match["issue"].decode("utf-8"))
                if not since <= issue < until:
                    continue
                push = _LoggedPush.parse(match, issue)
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
