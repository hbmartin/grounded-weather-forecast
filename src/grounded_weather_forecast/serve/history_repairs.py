"""Served documents whose history could not be completed when they were served.

``append_history`` queues a document here when its rows or its archive
cannot be written, and completes every queued document, oldest first, the
next time any document is appended. The hourly wrapper ships the forecast
through Open Sun's publisher, which never appends history, so without the
queue nothing retried the issue it had just shipped (2026-12-17 review).

Each entry keeps the exact served text and the serving build that produced
it, so a repair records the document as it was served, not as the running
build would render it.
"""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from grounded_weather_forecast.storage import atomic_write_text

REPAIR_DIRECTORY = "history_repairs"


class HistoryRepair(NamedTuple):
    """One queued document; ``document`` is ``None`` when the entry is unreadable."""

    path: Path
    issue: str | None
    queued_at: str
    serving_build: str | None
    revision_floor: int | None
    error: str
    document: str | None


def repair_directory(history_path: Path) -> Path:
    return history_path.parent / REPAIR_DIRECTORY


def queue_repair(
    history_path: Path,
    *,
    issue: str,
    stem: str,
    document: str,
    serving_build: str | None,
    revision_floor: int | None,
    error: str,
) -> Path:
    """Keep ``document`` for a later append to complete; durable once returned.

    ``revision_floor`` is the issue's newest revision when the document was
    tried, ``None`` when that was not read. A document already queued keeps
    its entry, and with it its place in the queue.
    """
    digest = hashlib.sha256(document.encode("utf-8")).hexdigest()[:16]
    target = repair_directory(history_path) / f"{stem}--{digest}.json"
    try:
        target.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- not queued yet
        pass
    else:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "issued_at": issue,
        "queued_at": datetime.now(UTC).isoformat(timespec="microseconds"),
        "serving_build": serving_build,
        "revision_floor": revision_floor,
        "error": error,
        "document": document,
    }
    atomic_write_text(json.dumps(entry, sort_keys=True), target, durable=True)
    return target


def pending_repairs(history_path: Path) -> tuple[HistoryRepair, ...]:
    """Queued documents, oldest first; raises ``OSError`` when unlistable."""
    directory = repair_directory(history_path)
    try:
        with os.scandir(directory) as entries:
            names = [
                entry.name
                for entry in entries
                if entry.name.endswith(".json") and not entry.name.startswith(".")
            ]
    except (FileNotFoundError,):  # noqa: B013 -- nothing was ever queued
        return ()
    repairs = [_read_repair(directory / name) for name in names]
    return tuple(sorted(repairs, key=lambda repair: (repair.queued_at, repair.path)))


def remove_repair(repair: HistoryRepair) -> None:
    repair.path.unlink(missing_ok=True)


def _read_repair(path: Path) -> HistoryRepair:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("a repair entry must be a JSON object")
        return HistoryRepair(
            path,
            _text(raw["issued_at"]),
            _text(raw["queued_at"]),
            _optional_text(raw.get("serving_build")),
            _optional_count(raw.get("revision_floor")),
            str(raw.get("error") or ""),
            _text(raw["document"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return HistoryRepair(
            path,
            None,
            "",
            None,
            None,
            f"unreadable repair entry: {type(error).__name__}: {error}",
            None,
        )


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected a string")
    return value


def _optional_text(value: object) -> str | None:
    return None if value is None else _text(value)


def _optional_count(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("expected an integer revision")
    return value
