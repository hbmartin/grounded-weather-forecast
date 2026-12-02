"""Quarantine score pairs with enough state to resume interrupted moves."""

import json
import re
import stat
import sys
from contextlib import suppress
from dataclasses import asdict, dataclass
from os import stat_result
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal, cast

from grounded_weather_forecast.backtest.score_receipt import receipt_path
from grounded_weather_forecast.backtest.score_storage import score_write_lock
from grounded_weather_forecast.storage import atomic_write_text

_SCORE_NAME = re.compile(
    r"scores_(hourly|daily|minutely)_live_(?:expanding|rolling)_([0-9a-f]{16})\.parquet"
)
_ARCHIVE_NAME = re.compile(r"(?:corrupt|unreadable-legacy)-[a-zA-Z0-9_-]+")
_RECEIPT_SUFFIX = ".receipt.json"
_PENDING = ".pending"

type FileSignature = tuple[int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class _Attempt:
    filename: str
    archive: str
    score: FileSignature
    receipt: FileSignature | None
    detail: str


def score_identity(filename: str) -> tuple[str, str] | None:
    match = _SCORE_NAME.fullmatch(filename)
    return (match[1], match[2]) if match is not None else None


def _entry(path: Path) -> stat_result | None:
    try:
        return path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- a missing entry is a normal state
        return None


def _signature(info: stat_result) -> FileSignature:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def regular_signature(path: Path) -> FileSignature | None:
    info = _entry(path)
    return _signature(info) if info is not None and stat.S_ISREG(info.st_mode) else None


def _directory(path: Path) -> bool:
    info = _entry(path)
    if info is None:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(f"expected a real quarantine directory at {path}")
    return True


def _read_signature(value: object) -> FileSignature:
    if (
        isinstance(value, list)
        and len(value) == 5
        and all(type(item) is int for item in value)
    ):
        return cast("FileSignature", tuple(value))
    raise ValueError("invalid file identity")


def _read_attempt(marker: Path) -> _Attempt:
    if regular_signature(marker) is None:
        raise OSError(f"expected a regular quarantine record at {marker}")
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
        filename = marker.name.removesuffix(".json")
        archive = raw["archive"]
        if (
            raw["version"] != 1
            or raw["filename"] != filename
            or score_identity(filename) is None
            or not isinstance(archive, str)
            or not _ARCHIVE_NAME.fullmatch(archive)
            or not isinstance(raw["detail"], str)
        ):
            raise ValueError("invalid quarantine record")
        receipt = raw["receipt"]
        return _Attempt(
            filename,
            archive,
            _read_signature(raw["score"]),
            _read_signature(receipt) if receipt is not None else None,
            raw["detail"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise OSError(f"could not read quarantine record {marker}: {error}") from error


def _move_if_present(source: Path, destination: Path) -> bool:
    try:
        source.replace(destination)
    except (FileNotFoundError,):  # noqa: B013 -- distinguish source from destination
        if _entry(source) is None:
            return False
        raise
    return True


def _continue_move(
    source: Path,
    destination: Path,
    expected: FileSignature,
    *,
    ignore_source_ctime: bool = False,
) -> bool:
    live = _entry(source)
    archived = _entry(destination)
    if archived is not None:
        # A rename can change ctime. The other identity fields remain stable.
        if (
            live is not None
            or not stat.S_ISREG(archived.st_mode)
            or _signature(archived)[:4] != expected[:4]
        ):
            raise OSError(
                f"quarantine destination conflicts with {source}: {destination}"
            )
        return True
    if live is None:
        return False
    actual = _signature(live)
    if (
        not stat.S_ISREG(live.st_mode)
        or actual[:4] != expected[:4]
        or (not ignore_source_ctime and actual[4] != expected[4])
    ):
        raise OSError(f"quarantine source changed: {source}")
    return _move_if_present(source, destination)


def _remove_empty_directory(path: Path) -> None:
    with suppress(FileNotFoundError):
        path.rmdir()


def _finish_attempt(
    scores: Path, marker: Path, attempt: _Attempt, *, resuming: bool = False
) -> None:
    archive = marker.parent.parent / attempt.archive
    source = scores / attempt.filename
    if not _directory(archive):
        if not resuming or regular_signature(source) != attempt.score:
            raise FileNotFoundError(f"missing quarantine directory: {archive}")
        archive.mkdir(mode=0o700)
    destination = archive / attempt.filename
    if not _continue_move(source, destination, attempt.score):
        marker.unlink()
        _remove_empty_directory(archive)
        return
    if attempt.receipt is not None:
        # Operators may repair a tracked receipt's permissions before retrying.
        _continue_move(
            receipt_path(source),
            receipt_path(destination),
            attempt.receipt,
            ignore_source_ctime=resuming,
        )
    marker.unlink()
    action = (
        "quarantined corrupt score file"
        if attempt.archive.startswith("corrupt-")
        else "archived unreadable legacy score file"
    )
    print(f"{action}: {source.name} -> {destination} ({attempt.detail})")


def quarantine_score(
    path: Path,
    signature: FileSignature,
    *,
    kind: Literal["corrupt", "unreadable-legacy"],
    detail: str,
) -> None:
    with score_write_lock(path.parent):
        if regular_signature(path) != signature:
            return
        receipt = receipt_path(path)
        receipt_info = _entry(receipt)
        if receipt_info is not None and not stat.S_ISREG(receipt_info.st_mode):
            raise OSError(f"expected a regular score receipt at {receipt}")
        quarantine = path.parent / "quarantine"
        quarantine.mkdir(exist_ok=True)
        _directory(quarantine)
        pending = quarantine / _PENDING
        pending.mkdir(exist_ok=True)
        _directory(pending)
        marker = pending / f"{path.name}.json"
        if _entry(marker) is not None:
            raise OSError(f"quarantine already pending for {path}")
        archive = Path(mkdtemp(prefix=f"{kind}-", dir=quarantine))
        attempt = _Attempt(
            path.name,
            archive.name,
            signature,
            _signature(receipt_info) if receipt_info is not None else None,
            detail,
        )
        try:
            atomic_write_text(json.dumps({"version": 1, **asdict(attempt)}), marker)
        except (OSError,):  # noqa: B013 -- clean up an unpublished attempt
            if _entry(marker) is None:
                _remove_empty_directory(archive)
            raise
        _finish_attempt(path.parent, marker, attempt)


def _pending_markers(quarantine: Path) -> list[Path]:
    pending = quarantine / _PENDING
    if not _directory(pending):
        return []
    return sorted(path for path in pending.iterdir() if path.suffix == ".json")


def _old_orphans(scores: Path) -> list[str]:
    names = {path.name for path in scores.iterdir()}
    candidates = [
        f"{name.removesuffix(_RECEIPT_SUFFIX)}.parquet"
        for name in names
        if name.endswith(_RECEIPT_SUFFIX)
    ]
    return sorted(
        name for name in candidates if name not in names and score_identity(name)
    )


def _repair_old_receipt(
    scores: Path, archives: list[Path], filename: str, identity: tuple[str, str]
) -> None:
    source = scores / filename
    receipt = receipt_path(source)
    info = _entry(receipt)
    if _entry(source) is not None or info is None:
        return
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"expected a regular score receipt at {receipt}")
    matches = [
        folder / filename
        for folder in archives
        if regular_signature(folder / filename) is not None
    ]
    if len(matches) != 1:
        raise OSError(f"expected one archived score, found {len(matches)}")
    raw = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or (
        raw.get("version") != 1
        or (raw.get("product"), raw.get("evaluation_id")) != identity
    ):
        raise ValueError("receipt identity does not match the archived score")
    destination = receipt_path(matches[0])
    if _entry(destination) is not None:
        raise OSError(f"archive already contains a receipt at {destination}")
    if _continue_move(receipt, destination, _signature(info)):
        print(f"repaired historical score receipt: {receipt.name} -> {destination}")


def _repair_old_receipts(scores: Path, quarantine: Path, orphans: list[str]) -> None:
    try:
        archives = [
            path
            for path in quarantine.iterdir()
            if _ARCHIVE_NAME.fullmatch(path.name)
            and (info := _entry(path)) is not None
            and stat.S_ISDIR(info.st_mode)
        ]
    except (OSError,):  # noqa: B013 -- historical repair is best-effort
        print("warning: could not list historical score archives", file=sys.stderr)
        return
    for filename in orphans:
        if (identity := score_identity(filename)) is None:
            continue
        try:
            _repair_old_receipt(scores, archives, filename, identity)
        except (OSError, ValueError) as error:
            print(
                f"warning: could not repair historical receipt for {filename}: {error}",
                file=sys.stderr,
            )


def recover_score_quarantine(scores: Path) -> None:
    """Resume tracked attempts before repairing any pre-existing orphan receipts."""
    quarantine = scores / "quarantine"
    if not _directory(quarantine):
        return
    pending = _pending_markers(quarantine)
    try:
        orphans = _old_orphans(scores)
    except (OSError,) as error:  # noqa: B013 -- historical repair is best-effort
        print(
            f"warning: could not list historical score receipts: {error}",
            file=sys.stderr,
        )
        orphans = []
    if pending:
        with score_write_lock(scores):
            for marker in _pending_markers(quarantine):
                _finish_attempt(scores, marker, _read_attempt(marker), resuming=True)
    if orphans:
        try:
            with score_write_lock(scores):
                _repair_old_receipts(scores, quarantine, orphans)
        except (OSError,) as error:  # noqa: B013 -- historical repair is best-effort
            print(
                f"warning: could not repair historical score receipts: {error}",
                file=sys.stderr,
            )
