"""Read a frozen B0 source set. Never repair or promote legacy evidence."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, cast

import polars as pl

from grounded_weather_forecast.journal import (
    ConflictError,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.serve.history import (
    HISTORY_SCHEMA,
    ArchivedDocument,
    ForecastArchiveConflictError,
    _archived_forecast,
    _archived_issue,
    _issue_key,
    _parse_archived,
    collapse_repeated_rows,
    load_history,
    station_rows,
    validate_forecast_values,
)
from grounded_weather_forecast.serve.schema import SCHEMA_VERSION
from grounded_weather_forecast.storage import (
    open_regular_file,
    regular_signature,
    require_unchanged_file,
)

_HISTORY = "data/predict_history.parquet"
_SURROGATES = "data/predict_history.surrogate-issues.json"
_ARCHIVES = Path("data/served_forecasts")


@dataclass(frozen=True)
class Inventory:
    source: str
    members: int
    rows: int
    distinct: int
    station: int
    issues: dict[str, str]
    findings: dict[str, str]


@dataclass(frozen=True)
class LegacyViews:
    """Legacy evidence stays distinct from deliveries with a known event order."""

    source: str
    local: pl.DataFrame
    station: pl.DataFrame
    documents: dict[str, bytes]
    findings: dict[str, str]

    def replay(self, issue: datetime) -> bytes:
        return self.documents[utc(issue)]


def _canonical_relative(name: str) -> bool:
    if not name or "\\" in name or name.startswith("/"):
        return False
    posix = PurePosixPath(name)
    return (
        not posix.is_absolute()
        and posix.as_posix() == name
        and name != "."
        and ".." not in posix.parts
    )


def _read_regular_bytes(path: Path) -> bytes:
    if path.is_symlink() or path.resolve(strict=True) != path:
        raise JournalError("unsafe inventory file")
    signature = regular_signature(path)
    if signature is None:
        raise JournalError("unsafe inventory file")
    with open_regular_file(path, signature) as stream:
        raw = stream.read()
        require_unchanged_file(path, stream, signature)
    return raw


def _is_archive(name: str) -> bool:
    path = Path(name)
    return path.parent == _ARCHIVES and path.suffix == ".json"


def _membership(root: Path) -> set[str]:
    directory = root / _ARCHIVES
    if directory.is_symlink():
        raise JournalError("unsafe archive directory")
    if not directory.exists():
        return set()
    if not directory.is_dir() or directory.resolve(strict=True) != directory:
        raise JournalError("unsafe archive directory")
    members: set[str] = set()
    for file in directory.iterdir():
        if file.suffix != ".json":
            continue
        if regular_signature(file) is None or file.resolve(strict=True) != file:
            raise JournalError("unsafe archive member")
        members.add(file.relative_to(root).as_posix())
    return members


def _check(root: Path, name: str, info: Mapping[str, Any]) -> bytes | None:
    """Read evidence once. Stream unrelated, potentially multi-GB members."""
    if not _canonical_relative(name):
        raise JournalError("unsafe source member")
    file = root / name
    if (
        file.resolve(strict=True) != file
        or (signature := regular_signature(file)) is None
    ):
        raise JournalError("unsafe source member")
    with open_regular_file(file, signature) as stream:
        if name in {_HISTORY, _SURROGATES} or _is_archive(name):
            raw = stream.read()
            actual = digest(raw)
        else:
            raw = None
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require_unchanged_file(file, stream, signature)
    if signature.size != info["bytes"] or actual != info["sha256"]:
        raise ConflictError("changed source member")
    return raw


def _utc_key(issue: str) -> str:
    return utc(datetime.fromisoformat(issue))


@dataclass
class _Evidence:
    history: pl.DataFrame | None = None
    excluded: set[str] | None = None
    archives: dict[str, list[Path]] = field(default_factory=dict)
    texts: dict[Path, str] = field(default_factory=dict)
    invalid: set[str] = field(default_factory=set)
    findings: dict[str, str] = field(default_factory=dict)

    def classify(self, name: str, raw: bytes | None) -> str:
        if raw is None:
            return (
                "pending-repair"
                if name.startswith("data/history_repairs/")
                else "preserved-source"
            )
        if name == _HISTORY:
            self.history = load_history(raw)
            return "history"
        if name == _SURROGATES:
            values = json.loads(raw.decode())
            if not isinstance(values, list):
                raise JournalError("invalid surrogate index")
            self.excluded = {_issue_key(item) for item in values}
            return "surrogate-index"
        file = Path(name)
        issue = _archived_issue(file)
        if not issue:
            raise JournalError("invalid archive name")
        doc = _parse_archived(file, raw, issue)
        if not 1 <= doc.forecast.schema_version <= SCHEMA_VERSION:
            raise JournalError("unsupported archive")
        validate_forecast_values(doc.forecast)
        self.archives.setdefault(issue, []).append(file)
        self.texts[file] = doc.text
        return "archive"

    def quarantine(self, name: str) -> None:
        if _is_archive(name) and (issue := _archived_issue(Path(name))):
            self.invalid.add(issue)

    def lookup(self, issue: str) -> ArchivedDocument | None:
        if issue in self.invalid:
            return None
        return _archived_forecast(self.archives, issue, known=self.texts)

    def resolve(self) -> dict[str, bytes]:
        """Apply the live reader's canonical preference and alias equivalence."""
        documents = {}
        for issue in self.archives:
            try:
                if chosen := self.lookup(issue):
                    documents[_utc_key(issue)] = chosen.text.encode()
            except (ForecastArchiveConflictError,):  # noqa: B013
                self.invalid.add(issue)
        for issue in self.invalid:
            self.findings[_utc_key(issue)] = "conflicting-archives"
        return documents

    def views(self, source: str, *, trusted: bool) -> LegacyViews:
        documents = self.resolve()
        history = (
            self.history
            if self.history is not None
            else pl.DataFrame(schema=HISTORY_SCHEMA)
        )
        station = (
            station_rows(history, self.excluded, self.lookup)
            if trusted and self.excluded is not None
            else history.clear()
        )
        return LegacyViews(
            source, collapse_repeated_rows(history), station, documents, self.findings
        )

    def summarize(self, local: pl.DataFrame) -> dict[str, str]:
        by_issue = {
            utc(issue): frame
            for (issue,), frame in local.partition_by("issued_at", as_dict=True).items()
            if issue is not None
        }
        identities = {
            _utc_key(issue): sorted({digest(self.texts[p].encode()) for p in paths})
            for issue, paths in self.archives.items()
        }
        issues = {}
        for issue in sorted(by_issue.keys() | identities.keys()):
            if issue not in identities:
                self.findings.setdefault(issue, "row-only")
            elif issue not in by_issue:
                self.findings.setdefault(issue, "archive-only")
            frame = by_issue.get(issue)
            issues[issue] = digest(
                encode(
                    [
                        identities.get(issue, []),
                        frame.write_json() if frame is not None else None,
                    ]
                )
            )
        return issues

    def eligible(self, root: Path, files: dict[str, Any]) -> bool:
        if self.history is None or self.history.is_empty():
            self.findings[_HISTORY] = "missing-or-empty-history"
        elif self.history["issued_at"].null_count():
            self.findings[_HISTORY] = "missing-issue-time"
        if _SURROGATES not in files:
            self.findings["surrogate-index"] = "unknown"
        if _membership(root) != {name for name in files if _is_archive(name)}:
            self.findings["archives"] = "membership-mismatch"
        # An unreadable alias excludes its own issue only. Global gaps (e.g.
        # unknown surrogate set or pending repairs) or non-issue archive files
        # still block station credit.
        return all(
            _is_archive(name) and _archived_issue(Path(name)) is not None
            for name in self.findings
        )


def _member(
    root: Path, stream: str, name: str, info: Mapping[str, Any], evidence: _Evidence
) -> Fact:
    # Changes or access failures must abort before committing a classification.
    raw = _check(root, name, info)
    try:
        kind = evidence.classify(name, raw)
        if kind == "pending-repair":
            evidence.findings[name] = kind
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as exc:
        kind = "quarantined"
        evidence.quarantine(name)
        evidence.findings[name] = type(exc).__name__
    return Fact.json(
        stream + "/file/" + name,
        stream,
        kind,
        {"name": name, "member": info, "finding": evidence.findings.get(name)},
    )


def inventory(root: Path, store: Journal | None = None) -> Inventory:
    """Each batch can be retried. Only a complete source set receives a seal."""
    root = root.resolve(strict=True)
    raw = _read_regular_bytes(root / "inventory.json")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise JournalError("unsupported or empty inventory")
    files = manifest.get("files")
    if (
        type(manifest.get("schema")) is not int
        or manifest.get("schema") != 1
        or not isinstance(files, dict)
        or not files
    ):
        raise JournalError("unsupported or empty inventory")
    if manifest.get("members", len(files)) != len(files):
        raise JournalError("incomplete source set")
    if store:
        store.require("runtime")
        if store.path.resolve().is_relative_to(root):
            raise JournalError("import destination must be outside the source set")
    if _membership(root) != {name for name in files if _is_archive(name)}:
        raise JournalError("changed archive membership")
    source = digest(raw)
    stream = "legacy/" + source
    evidence = _Evidence()
    pending: list[Fact] = []
    for name, info in sorted(files.items()):
        if not isinstance(name, str) or not isinstance(info, dict):
            raise JournalError("unsupported or empty inventory")
        pending.append(
            _member(root, stream, name, cast(dict[str, Any], info), evidence)
        )
        if store and len(pending) >= 128:
            store.commit(pending)
            pending.clear()
    trusted = evidence.eligible(root, files)
    views = evidence.views(source, trusted=trusted)
    issues = evidence.summarize(views.local)
    rows = evidence.history.height if evidence.history is not None else 0
    if store:
        pending.append(
            Fact.json(
                stream + "/seal",
                stream,
                "inventory",
                {
                    "issues": issues,
                    "members": len(files),
                    "missing": manifest.get("missing", []),
                    "revision": manifest.get("revision"),
                    "findings": evidence.findings,
                    "trusted": trusted,
                    "rows": rows,
                    "distinct": views.local.height,
                    "station": views.station.height,
                },
            )
        )
        store.commit(pending)
    return Inventory(
        source,
        len(files),
        rows,
        views.local.height,
        views.station.height,
        issues,
        evidence.findings,
    )


def read_legacy(root: Path, store: Journal) -> LegacyViews:
    """Reopen only members proven by the seal, without using mutable live paths."""
    store.require("runtime")
    root = root.resolve(strict=True)
    source = digest(_read_regular_bytes(root / "inventory.json"))
    stream = "legacy/" + source
    seal = store.get(stream + "/seal")
    if not seal:
        raise JournalError("legacy import is not sealed")
    summary = seal.data()
    evidence = _Evidence(findings=summary["findings"].copy())
    members = 0
    listed = set()
    for event in store.scan(stream=stream, through=seal.seq - 1):
        members += 1
        item = event.data()
        name = item["name"]
        if _is_archive(name):
            listed.add(name)
        if event.fact.kind == "quarantined":
            evidence.quarantine(name)
        if event.fact.kind in {"archive", "history", "surrogate-index"}:
            kind = evidence.classify(name, _check(root, name, item["member"]))
            if kind != event.fact.kind:
                raise JournalError("inconsistent legacy member")
    missing_history_sealed = (
        evidence.history is None
        and summary["rows"] == 0
        and _HISTORY in summary["findings"]
    )
    if (evidence.history is None and not missing_history_sealed) or members != summary[
        "members"
    ]:
        raise JournalError("incomplete legacy history")
    if listed != _membership(root):
        raise JournalError("changed archive membership")
    views = evidence.views(
        source, trusted=summary.get("trusted", not summary["findings"])
    )
    if views.station.height != summary["station"]:
        raise JournalError("station evidence changed")
    actual_rows = evidence.history.height if evidence.history is not None else 0
    if (
        views.local.height != summary["distinct"]
        or actual_rows != summary["rows"]
        or evidence.summarize(views.local) != summary["issues"]
    ):
        raise JournalError("inconsistent legacy counts")
    return views
