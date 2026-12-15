"""Exact Open Sun publication evidence for operator verification."""

import base64
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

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
    r"^published (?P<issue>\S+) \((?P<status>ready|degraded)\) as "
    r"(?P<commit>[0-9a-f]{12,40}) to (?P<branch>[^:]+): "
)
_MAX_IMPORT = timedelta(days=30)


@dataclass(frozen=True)
class Publication:
    commit: str
    issued_at: datetime
    published_at: datetime
    payload: bytes
    document: dict[str, Any]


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


def load_publications(
    config: PublicationArchiveConfig,
    *,
    now: datetime,
) -> tuple[list[Publication], list[str]]:
    root = archive_root(config)
    if not root.exists() and not root.is_symlink():
        return [], []
    existing_directory(root)
    earliest: dict[datetime, Publication] = {}
    rejected = []
    for path in sorted(root.glob("*.json")):
        try:
            publication = _read_record(path, config)
        except (EvidenceError, OSError) as error:
            rejected.append(f"{path.name}: {error}")
            continue
        if publication.published_at > now:
            continue
        prior = earliest.get(publication.issued_at)
        if prior is None or (publication.published_at, publication.commit) < (
            prior.published_at,
            prior.commit,
        ):
            earliest[publication.issued_at] = publication
    return list(earliest.values()), rejected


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


def _from_commit(
    repo: Path, push: re.Match[str], issue: datetime
) -> Publication | None:
    matches = (
        _git(repo, "rev-parse", f"--disambiguate={push['commit']}").decode().split()
    )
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
        publication.issued_at != issue
        or publication.document["status"] != push["status"]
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
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            push = _LOG_PUSH.match(line)
            if push is None:
                continue
            try:
                issue = timestamp(push["issue"])
                if not since <= issue < until:
                    continue
                if push["branch"] != config.branch:
                    raise EvidenceError(
                        "logged push branch differs from configured branch"
                    )
                publication = _from_commit(repo, push, issue)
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
