"""Read a frozen B0 source set. Never repair or promote legacy evidence."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from grounded_weather_forecast.journal import (
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.serve.history import (
    _archived_issue,
    collapse_repeated_rows,
    load_history,
    station_history,
    validate_forecast_values,
)
from grounded_weather_forecast.serve.schema import SCHEMA_VERSION, Forecast


@dataclass(frozen=True)
class Inventory:
    source: str
    members: int
    rows: int
    distinct: int
    station: int
    issues: dict[str, str]
    findings: dict[str, str]


def _check(root: Path, name: str, expected: str, size: int) -> Path:
    file = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or file.resolve(strict=True) != file
        or not file.is_file()
    ):
        raise JournalError("unsafe source member")
    with file.open("rb") as stream:
        if (
            file.stat().st_size != size
            or hashlib.file_digest(stream, "sha256").hexdigest() != expected
        ):
            raise JournalError("changed source member")
    return file


def _archive(raw: bytes) -> str:
    forecast = Forecast.from_json(raw.decode())
    if not 1 <= forecast.schema_version <= SCHEMA_VERSION:
        raise JournalError("unsupported archive")
    validate_forecast_values(forecast)
    return utc(datetime.fromisoformat(forecast.issued_at))


def _classify(file: Path, name: str, archives: dict[str, set[str]]) -> str:
    if name == "data/predict_history.surrogate-issues.json":
        values = json.loads(file.read_bytes())
        if not isinstance(values, list):
            raise JournalError("invalid surrogate index")
        for item in values:
            utc(datetime.fromisoformat(item))
        return "surrogate-index"
    if name.startswith("data/history_repairs/"):
        return "pending-repair"
    if name.startswith("data/served_forecasts/"):
        raw = file.read_bytes()
        issue = _archive(raw)
        spelling = _archived_issue(file)
        if not spelling or utc(datetime.fromisoformat(spelling)) != issue:
            raise JournalError("archive issue does not match its name")
        archives.setdefault(issue, set()).add(digest(raw))
        return "archive"
    if name == "data/predict_history.parquet":
        return "history"
    return "preserved-source"


def _summarize(
    history: pl.DataFrame,
    path: Path,
    archives: dict[str, set[str]],
    findings: dict[str, str],
    *,
    trusted: bool,
) -> tuple[dict[str, str], int, int]:
    distinct = collapse_repeated_rows(history)
    station = station_history(history, path) if trusted else history.clear()
    by_issue = {
        utc(issue): frame
        for (issue,), frame in distinct.partition_by("issued_at", as_dict=True).items()
        if issue is not None
    }
    issues = {}
    for issue in sorted(by_issue.keys() | archives.keys()):
        identities = archives.get(issue, set())
        if len(identities) > 1:
            findings[issue] = "conflicting-archives"
            station = station.filter(
                pl.col("issued_at") != datetime.fromisoformat(issue)
            )
        elif not identities:
            findings[issue] = "row-only"
        elif issue not in by_issue:
            findings[issue] = "archive-only"
        frame = by_issue.get(issue)
        issues[issue] = digest(
            encode(
                [sorted(identities), frame.write_json() if frame is not None else None]
            )
        )
    return issues, distinct.height, station.height


def inventory(root: Path, store: Journal | None = None) -> Inventory:
    """Each batch can be retried. Only a complete source set receives a seal."""
    root = root.resolve(strict=True)
    raw = (root / "inventory.json").read_bytes()
    manifest = json.loads(raw)
    if manifest["schema"] != 1 or not manifest["files"]:
        raise JournalError("unsupported or empty inventory")
    if manifest.get("members", len(manifest["files"])) != len(manifest["files"]):
        raise JournalError("incomplete source set")
    if store:
        store.require("runtime")
    source = digest(raw)
    if store and store.path.resolve().is_relative_to(root):
        raise JournalError("import destination must be outside the source set")
    stream = "legacy/" + source
    archives: dict[str, set[str]] = {}
    findings: dict[str, str] = {}
    pending: list[Fact] = []
    history_path = root / "data/predict_history.parquet"
    history = pl.DataFrame()
    for name, info in sorted(manifest["files"].items()):
        try:
            file = _check(root, name, info["sha256"], info["bytes"])
            kind = _classify(file, name, archives)
            if kind == "history":
                history = load_history(file)
            if kind == "pending-repair":
                findings[name] = kind
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
            pl.exceptions.PolarsError,
        ) as exc:
            kind = "quarantined"
            findings[name] = type(exc).__name__
        pending.append(
            Fact.json(
                stream + "/file/" + name,
                stream,
                kind,
                {"name": name, "member": info, "finding": findings.get(name)},
            )
        )
        if store and len(pending) >= 128:
            store.commit(pending)
            pending.clear()
    if history.is_empty():
        findings["data/predict_history.parquet"] = "missing-or-empty-history"
    elif history["issued_at"].null_count():
        findings["data/predict_history.parquet"] = "missing-issue-time"
    if "data/predict_history.surrogate-issues.json" not in manifest["files"]:
        findings["surrogate-index"] = "unknown"
    # Never allow an unlisted archive to supply eligibility.
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / "data/served_forecasts").glob("*.json")
    }
    expected = {
        n
        for n in manifest["files"]
        if n.startswith("data/served_forecasts/") and n.endswith(".json")
    }
    if actual != expected:
        findings["archives"] = "membership-mismatch"
    issues, distinct, station = (
        (
            {
                issue: digest(encode(sorted(values)))
                for issue, values in archives.items()
            },
            0,
            0,
        )
        if history.is_empty()
        else _summarize(history, history_path, archives, findings, trusted=not findings)
    )
    if store:
        pending.append(
            Fact.json(
                stream + "/seal",
                stream,
                "inventory",
                {
                    "issues": issues,
                    "members": len(manifest["files"]),
                    "missing": manifest.get("missing", []),
                    "revision": manifest.get("revision"),
                    "findings": findings,
                    "rows": history.height,
                    "distinct": distinct,
                    "station": station,
                },
            )
        )
        store.commit(pending)
    return Inventory(
        source,
        len(manifest["files"]),
        history.height,
        distinct,
        station,
        issues,
        findings,
    )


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


def read_legacy(root: Path, store: Journal) -> LegacyViews:
    """Reopen only members proven by the seal, without using mutable live paths."""
    store.require("runtime")
    root = root.resolve(strict=True)
    source = digest((root / "inventory.json").read_bytes())
    stream = "legacy/" + source
    seal = store.get(stream + "/seal")
    if not seal:
        raise JournalError("legacy import is not sealed")
    summary = seal.data()
    path = root / "data/predict_history.parquet"
    documents: dict[str, bytes] = {}
    members = 0
    listed = set()
    history = None
    for event in store.scan(stream=stream, through=seal.seq - 1):
        members += 1
        item = event.data()
        name = item["name"]
        if event.fact.kind not in {"archive", "history", "surrogate-index"}:
            continue
        info = item["member"]
        file = _check(root, name, info["sha256"], info["bytes"])
        if event.fact.kind == "history":
            history = load_history(file)
        elif event.fact.kind == "archive":
            listed.add(file)
            raw = file.read_bytes()
            issue = _archive(raw)
            if summary["findings"].get(issue) != "conflicting-archives":
                documents[issue] = raw
    if history is None or members != summary.get("members", members):
        raise JournalError("incomplete legacy history")
    local = collapse_repeated_rows(history)
    if summary["findings"]:
        station = history.clear()
    else:
        if listed != set((path.parent / "served_forecasts").glob("*.json")):
            raise JournalError("changed archive membership")
        station = station_history(history, path)
        if station.height != summary["station"]:
            raise JournalError("station evidence changed")
    if local.height != summary["distinct"] or history.height != summary["rows"]:
        raise JournalError("inconsistent legacy counts")
    return LegacyViews(source, local, station, documents, summary["findings"])
