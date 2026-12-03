"""Quarantine score pairs with enough state to resume interrupted moves."""

import errno
import hashlib
import json
import os
import re
import stat
import sys
import warnings
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from os import stat_result
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from typing import Literal, cast

from grounded_weather_forecast.backtest.score_receipt import (
    PUBLICATION_KEY,
    receipt_path,
)
from grounded_weather_forecast.backtest.score_storage import (
    ScoreCoordinationReleaseError,
    ScoreCoordinationTimeout,
    ScoreTempCleanup,
    score_write_lock,
)
from grounded_weather_forecast.storage import (
    FileChangedError,
    FileSignature,
    open_file_signature,
    open_regular_file,
    read_regular_bytes,
    regular_signature,
    require_unchanged_file,
    stage_text,
)
from grounded_weather_forecast.storage import (
    file_signature as _signature,
)

_SCORE_NAME = re.compile(
    r"scores_(hourly|daily|minutely)_live_(?:expanding|rolling)_([0-9a-f]{16})\.parquet"
)
_ARCHIVE_NAME = re.compile(r"(?:corrupt|unreadable-legacy)-[a-zA-Z0-9_-]+")
_RECEIPT_SUFFIX = ".receipt.json"
_RECEIPT_STAGE_PREFIX = ".receipt-"
_RECEIPT_STAGE = re.compile(rf"{re.escape(_RECEIPT_STAGE_PREFIX)}[a-z0-9_]+\.tmp")
_PENDING = ".pending"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_UNSUPPORTED_DIR_SYNC = {errno.EINVAL, errno.EBADF, errno.ENOTSUP, errno.EOPNOTSUPP}
_UNSUPPORTED_EXCLUSIVE_RENAME = {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}
_LINK_FALLBACK_ERRORS = _UNSUPPORTED_EXCLUSIVE_RENAME | {errno.EACCES, errno.EPERM}
_AT_FDCWD = -100  # Linux fcntl.h
_RENAME_NOREPLACE = 1  # Linux fs.h
_RENAME_EXCL = 0x00000004  # Darwin sys/stdio.h


@dataclass(frozen=True, slots=True)
class _TrackedFile:
    signature: FileSignature
    sha256: str | None


@dataclass(frozen=True, slots=True)
class _Attempt:
    filename: str
    archive: str
    score: _TrackedFile
    receipt: _TrackedFile | None
    detail: str


class _QuarantineSyncError(OSError):
    """A failed durability barrier that must stop recovery."""


class _MarkerError(OSError):
    """An operation failed on a quarantine record."""

    def __str__(self) -> str:
        return f"quarantine record {self.filename}: {self.strerror}"


class _MarkerChangedError(_MarkerError):
    """The current directory entry can refer to a different attempt."""

    def __init__(
        self,
        path: Path,
        *,
        detail: str = "quarantine record changed",
        error_number: int | None = None,
    ) -> None:
        super().__init__(error_number, detail, path)


def _durability_error(path: Path, action: str, error: OSError) -> _QuarantineSyncError:
    detail = f"{action}: {error.strerror or error}"
    if error.errno is None:
        if str(path) not in detail:
            detail = f"{detail} ({path})"
        return _QuarantineSyncError(detail)
    return _QuarantineSyncError(error.errno, detail, path)


def score_identity(filename: str) -> tuple[str, str] | None:
    match = _SCORE_NAME.fullmatch(filename)
    return (match[1], match[2]) if match is not None else None


def _entry(path: Path) -> stat_result | None:
    try:
        return path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- a missing entry is a normal state
        return None


def _directory(path: Path) -> bool:
    info = _entry(path)
    if info is None:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(f"expected a real quarantine directory at {path}")
    return True


def _sync_fd(fd: int) -> None:
    if sys.platform == "darwin":
        import fcntl  # noqa: PLC0415 -- platform-specific durability barrier

        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        except (OSError,) as error:  # noqa: B013 -- preserve storage failures
            if error.errno not in (
                errno.EINVAL,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
                errno.ENOTTY,
            ):
                raise
        else:
            return
    os.fsync(fd)


def _sync_file(path: Path, signature: FileSignature) -> None:
    try:
        with open_regular_file(path, signature, writable=os.name != "posix") as stream:
            _sync_fd(stream.fileno())
            require_unchanged_file(path, stream, signature)
    except (FileChangedError, FileNotFoundError) as error:
        raise _MarkerChangedError(path) from error
    except (OSError,) as error:  # noqa: B013 -- mark a failed durability barrier
        raise _durability_error(
            path, "could not sync quarantine marker", error
        ) from error


def _sync_directory(path: Path, *, follow_symlinks: bool = True) -> None:
    if os.name != "posix":
        return
    flags = os.O_RDONLY | os.O_DIRECTORY
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
        try:
            _sync_fd(fd)
        except (OSError,) as error:  # noqa: B013 -- only an opened directory can downgrade
            if error.errno not in _UNSUPPORTED_DIR_SYNC:
                raise
            warnings.warn(
                "quarantine directory sync is unsupported; only process interruption "
                "recovery is available",
                RuntimeWarning,
                stacklevel=1,
            )
        finally:
            os.close(fd)
    except (OSError,) as error:  # noqa: B013 -- mark a failed durability barrier
        raise _durability_error(
            path, "could not sync quarantine directory", error
        ) from error


def _read_tracked_file(value: object, digest: object, *, version: int) -> _TrackedFile:
    if (
        not isinstance(value, list)
        or len(value) != 5
        or not all(type(item) is int for item in value)
    ):
        raise ValueError("invalid file identity")
    signature = FileSignature(*cast("list[int]", value))
    if version == 1:
        return _TrackedFile(signature, None)
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError("invalid file SHA-256")
    return _TrackedFile(signature, digest)


def _marker_signature(marker: Path) -> FileSignature:
    signature = regular_signature(marker)
    if signature is None:
        raise OSError("expected a regular quarantine record")
    return signature


def _read_attempt(marker: Path) -> tuple[_Attempt, FileSignature]:
    try:
        signature = regular_signature(marker)
    except (OSError,) as error:  # noqa: B013 -- report the failed inspection
        detail = _io_action_detail("could not inspect quarantine record", error)
        raise _MarkerError(error.errno, detail, marker) from error
    if signature is None:
        raise _MarkerError(None, "expected an existing regular file", marker)
    try:
        payload = read_regular_bytes(marker, signature)
    except (FileChangedError,) as error:  # noqa: B013 -- name the marker once
        changed = str(error).removesuffix(f": {marker}")
        detail = f"could not read quarantine record: {changed}"
        raise _MarkerError(error.errno, detail, marker) from error
    except (OSError,) as error:  # noqa: B013 -- report the failed read
        detail = _io_action_detail("could not read quarantine record", error)
        raise _MarkerError(error.errno, detail, marker) from error
    try:
        raw = json.loads(payload.decode("utf-8"))
        filename = marker.name.removesuffix(".json")
        archive = raw["archive"]
        version = raw["version"]
        if (
            type(version) is not int
            or version not in (1, 2)
            or raw["filename"] != filename
            or score_identity(filename) is None
            or not isinstance(archive, str)
            or not _ARCHIVE_NAME.fullmatch(archive)
            or not isinstance(raw["detail"], str)
        ):
            raise ValueError("invalid quarantine record")
        receipt = raw["receipt"]
        receipt_digest = raw.get("receipt_sha256")
        if version == 2 and receipt is None and receipt_digest is not None:
            raise ValueError("SHA-256 without a tracked receipt")
        attempt = _Attempt(
            filename,
            archive,
            _read_tracked_file(raw["score"], raw.get("score_sha256"), version=version),
            _read_tracked_file(receipt, receipt_digest, version=version)
            if receipt is not None
            else None,
            raw["detail"],
        )
        return attempt, signature
    except (KeyError, TypeError, ValueError) as error:
        raise OSError(f"could not read quarantine record: {error}") from error


def _move_if_present(source: Path, destination: Path) -> bool:
    try:
        source.replace(destination)
    except (FileNotFoundError,):  # noqa: B013 -- distinguish source from destination
        if _entry(source) is None:
            return False
        raise
    return True


def _file_digest(path: Path, signature: FileSignature) -> str:
    with open_regular_file(path, signature) as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            open_file_signature(stream) != signature
            or regular_signature(path) != signature
        ):
            raise FileChangedError(f"quarantine file changed while hashing: {path}")
    return digest


def _require_digest(path: Path, actual: FileSignature, expected: _TrackedFile) -> None:
    if expected.sha256 is not None and _file_digest(path, actual) != expected.sha256:
        raise OSError(f"quarantine file contents changed: {path}")


def _require_source(
    source: Path,
    live: stat_result,
    expected: _TrackedFile,
    *,
    resuming: bool,
    verified: tuple[Path, FileSignature] | None = None,
) -> FileSignature:
    actual = _signature(live)
    if (
        not stat.S_ISREG(live.st_mode)
        or actual.stable_identity != expected.signature.stable_identity
        or (not resuming and actual.ctime_ns != expected.signature.ctime_ns)
    ):
        raise OSError(f"quarantine source changed: {source}")
    if resuming:
        if expected.sha256 is None and actual.ctime_ns != expected.signature.ctime_ns:
            raise OSError(
                f"manual review required for {source}: version 1 quarantine record "
                "has no SHA-256 and the source ctime changed"
            )
        if verified != (source, actual):
            _require_digest(source, actual, expected)
    return actual


def _continue_move(
    source: Path,
    destination: Path,
    expected: _TrackedFile,
    *,
    resuming: bool = False,
    verified: tuple[Path, FileSignature] | None = None,
) -> bool:
    live = _entry(source)
    archived = _entry(destination)
    if archived is not None:
        # A rename can change ctime. The other identity fields remain stable.
        actual = _signature(archived)
        if (
            live is not None
            or not stat.S_ISREG(archived.st_mode)
            or actual.stable_identity != expected.signature.stable_identity
        ):
            raise OSError(
                f"quarantine destination conflicts with {source}: {destination}"
            )
        _require_digest(destination, actual, expected)
        return True
    if live is None:
        return False
    _require_source(source, live, expected, resuming=resuming, verified=verified)
    return _move_if_present(source, destination)


def _remove_empty_directory(path: Path) -> None:
    with suppress(FileNotFoundError):
        path.rmdir()


def _io_action_detail(action: str, error: OSError) -> str:
    if error.errno is not None:
        detail = error.strerror or os.strerror(error.errno)
        return f"{action} [Errno {error.errno}]: {detail}"
    return f"{action}: {error.strerror or error}"


def _check_marker(marker: Path, signature: FileSignature) -> None:
    try:
        current = regular_signature(marker)
    except (OSError,) as error:  # noqa: B013 -- a marker we cannot inspect has unknown identity
        detail = _io_action_detail("could not verify quarantine record identity", error)
        raise _MarkerChangedError(
            marker, detail=detail, error_number=error.errno
        ) from error
    if current != signature:
        raise _MarkerChangedError(marker)


def _retire_attempt(marker: Path, signature: FileSignature) -> None:
    _check_marker(marker, signature)
    try:
        marker.unlink()
    except (FileNotFoundError,) as error:  # noqa: B013 -- vanished after the final check
        changed = _MarkerChangedError(marker)
        changed.add_note(_io_action_detail("could not delete quarantine record", error))
        raise changed from error
    except (OSError,) as error:  # noqa: B013 -- a replacement may explain the failed unlink
        detail = _io_action_detail("could not delete quarantine record", error)
        try:
            _check_marker(marker, signature)
        except (_MarkerChangedError,) as changed:  # noqa: B013 -- keep both errors
            changed.add_note(detail)
            raise
        raise _MarkerError(error.errno, detail, marker) from error
    _sync_directory(marker.parent)


def _recreate_archive(
    source: Path, archive: Path, attempt: _Attempt, *, resuming: bool
) -> tuple[Path, FileSignature] | None:
    if not resuming:
        raise FileNotFoundError(f"missing quarantine directory: {archive}")
    if (live := _entry(source)) is not None:
        verified = source, _require_source(source, live, attempt.score, resuming=True)
    else:
        receipt = receipt_path(source)
        if attempt.receipt is None or (live := _entry(receipt)) is None:
            return None
        verified = (
            receipt,
            _require_source(receipt, live, attempt.receipt, resuming=True),
        )
    archive.mkdir(mode=0o700)
    return verified


def _warn_missing_files(marker: Path, source: Path, archive: Path) -> None:
    print(
        f"warning: retired quarantine record {marker} because "
        f"no tracked files remain for {source} or {archive}",
        file=sys.stderr,
    )


def _active_files_intact(source: Path, attempt: _Attempt) -> bool:
    try:
        score = regular_signature(source)
        if (
            score is None
            or score.stable_identity != attempt.score.signature.stable_identity
        ):
            return False
        if attempt.receipt is None:
            return True
        receipt = regular_signature(receipt_path(source))
        return (
            receipt is not None
            and receipt.stable_identity == attempt.receipt.signature.stable_identity
        )
    except (OSError,):  # noqa: B013 -- inability to inspect is not proof of intact sources
        return False


def _move_attempt_files(
    source: Path,
    destination: Path,
    attempt: _Attempt,
    *,
    resuming: bool,
    verified: tuple[Path, FileSignature] | None,
) -> tuple[bool, bool]:
    score_moved = False
    try:
        score_moved = _continue_move(
            source, destination, attempt.score, resuming=resuming, verified=verified
        )
        receipt_moved = attempt.receipt is not None and _continue_move(
            receipt_path(source),
            receipt_path(destination),
            attempt.receipt,
            resuming=resuming,
            verified=verified,
        )
    except (OSError,) as error:  # noqa: B013 -- persist any partial move before continuing
        if score_moved or not _active_files_intact(source, attempt):
            try:
                _sync_directory(destination.parent, follow_symlinks=False)
            except (_QuarantineSyncError,) as sync_error:  # noqa: B013
                sync_error.add_note(str(error))
                raise
        raise
    if score_moved or receipt_moved:
        _sync_directory(destination.parent, follow_symlinks=False)
    return score_moved, receipt_moved


def _finish_attempt(
    scores: Path,
    marker: Path,
    attempt: _Attempt,
    signature: FileSignature,
    *,
    resuming: bool = False,
) -> None:
    archive = marker.parent.parent / attempt.archive
    source = scores / attempt.filename
    if resuming:
        _sync_file(marker, signature)
    verified = None
    if (
        not _directory(archive)
        and (verified := _recreate_archive(source, archive, attempt, resuming=resuming))
        is None
    ):
        _retire_attempt(marker, signature)
        _warn_missing_files(marker, source, archive)
        return
    # Persist the marker and archive directory entries before moving either file.
    _sync_directory(marker.parent)
    _sync_directory(archive.parent)
    _check_marker(marker, signature)
    _sync_directory(scores)
    destination = archive / attempt.filename
    score_moved, receipt_moved = _move_attempt_files(
        source, destination, attempt, resuming=resuming, verified=verified
    )
    _check_marker(marker, signature)
    _sync_directory(scores)
    _retire_attempt(marker, signature)
    if not score_moved:
        if receipt_moved:
            print(
                f"warning: archived orphan score receipt at {receipt_path(destination)}",
                file=sys.stderr,
            )
        else:
            _warn_missing_files(marker, source, archive)
            try:
                if not any(archive.iterdir()):
                    _remove_empty_directory(archive)
                    _sync_directory(archive.parent)
            except (OSError,) as error:  # noqa: B013 -- the marker is already retired
                print(
                    f"warning: could not clean up empty quarantine archive {archive}: {error}",
                    file=sys.stderr,
                )
        return
    action = (
        "quarantined corrupt score file"
        if attempt.archive.startswith("corrupt-")
        else "archived unreadable legacy score file"
    )
    print(f"{action}: {source.name} -> {destination} ({attempt.detail})")


def _stage_attempt(attempt: _Attempt, marker: Path) -> Path:
    receipt = attempt.receipt
    return stage_text(
        json.dumps(
            {
                "version": 2,
                "filename": attempt.filename,
                "archive": attempt.archive,
                "score": attempt.score.signature,
                "score_sha256": attempt.score.sha256,
                "receipt": receipt.signature if receipt is not None else None,
                "receipt_sha256": receipt.sha256 if receipt is not None else None,
                "detail": attempt.detail,
            }
        ),
        marker,
    )


def quarantine_score(
    path: Path,
    signature: FileSignature,
    *,
    kind: Literal["corrupt", "unreadable-legacy"],
    detail: str,
    verified_digest: str | None = None,
) -> None:
    with score_write_lock(path.parent):
        if regular_signature(path) != signature:
            return
        tracked_receipt, receipt_warning = _track_receipt(receipt_path(path))
        try:
            digest = (
                verified_digest
                if verified_digest is not None
                else _file_digest(path, signature)
            )
        except (FileNotFoundError,):  # noqa: B013 -- vanished before staging
            return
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
            _TrackedFile(signature, digest),
            tracked_receipt,
            detail,
        )
        try:
            staged = _stage_attempt(attempt, marker)
            try:
                _sync_file(staged, _marker_signature(staged))
                staged.replace(marker)
                if receipt_warning is not None:
                    print(receipt_warning, file=sys.stderr)
            finally:
                staged.unlink(missing_ok=True)
        except (OSError,):  # noqa: B013 -- clean up an unpublished attempt
            if _entry(marker) is None:
                _remove_empty_directory(archive)
            raise
        published, marker_signature = _read_attempt(marker)
        if published != attempt:
            raise _MarkerChangedError(marker)
        _finish_attempt(path.parent, marker, attempt, marker_signature)


def _track_receipt(receipt: Path) -> tuple[_TrackedFile | None, str | None]:
    info = _entry(receipt)
    if info is None:
        return None, None
    if not stat.S_ISREG(info.st_mode):
        return None, f"warning: leaving nonregular score receipt at {receipt}"
    signature = _signature(info)
    try:
        return _TrackedFile(signature, _file_digest(receipt, signature)), None
    except (FileNotFoundError,):  # noqa: B013 -- receipt disappeared before hashing
        return None, None
    except (OSError,) as error:  # noqa: B013 -- tolerate only optional receipt access and identity faults
        if not isinstance(
            error, (PermissionError, IsADirectoryError, FileChangedError)
        ) and (error.errno != errno.ELOOP):
            raise
        return None, f"warning: leaving score receipt at {receipt}: {error}"


def _pending_markers(quarantine: Path) -> list[Path]:
    pending = quarantine / _PENDING
    if not _directory(pending):
        return []
    return sorted(path for path in pending.iterdir() if path.suffix == ".json")


def _has_recoverable_directory(quarantine: Path) -> bool:
    info = _entry(quarantine)
    if info is None:
        return False
    if stat.S_ISDIR(info.st_mode):
        return True
    if stat.S_ISLNK(info.st_mode):
        try:
            target = quarantine.stat()
        except (OSError,) as error:  # noqa: B013 -- a dangling link has no markers
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise
        else:
            if stat.S_ISDIR(target.st_mode) and _pending_markers(quarantine):
                raise OSError(
                    f"pending quarantine records require a real directory at {quarantine}"
                )
    return False


def _historical_orphans(scores: Path, notes: list[str]) -> list[str]:
    try:
        names = {path.name for path in scores.iterdir()}
    except (OSError,) as error:  # noqa: B013 -- historical repair is best effort
        notes.append(
            _io_action_detail(
                f"could not list historical score receipts in {scores}", error
            )
        )
        return []
    orphans: list[str] = []
    for name in sorted(names):
        if not name.endswith(_RECEIPT_SUFFIX):
            continue
        filename = f"{name.removesuffix(_RECEIPT_SUFFIX)}.parquet"
        if filename in names or score_identity(filename) is None:
            continue
        receipt = scores / name
        try:
            signature = regular_signature(receipt)
        except (OSError,) as error:  # noqa: B013 -- inspect the other candidates
            notes.append(
                _io_action_detail(
                    f"could not inspect historical receipt {receipt}", error
                )
            )
            continue
        if signature is not None:
            orphans.append(filename)
    return orphans


def _warn_historical_inspection(notes: list[str]) -> None:
    for note in notes:
        print(f"warning: {note}", file=sys.stderr)


def _archived_token(path: Path, signature: FileSignature) -> bytes | None:
    from pyarrow import (  # noqa: PLC0415
        ArrowCancelled,
        ArrowCapacityError,
        ArrowException,
    )
    from pyarrow.parquet import read_metadata  # noqa: PLC0415

    try:
        # Preserve the OS errno for filesystem errors on the Python-backed input.
        with open_regular_file(path, signature) as stream:
            token = (read_metadata(stream).metadata or {}).get(PUBLICATION_KEY.encode())
            if (
                open_file_signature(stream) == signature
                and regular_signature(path) == signature
            ):
                return token
        return None
    except (ArrowCancelled, ArrowCapacityError, MemoryError) as error:
        raise OSError(
            f"could not read publication token from {path}: {error}"
        ) from error
    except (
        ArrowException,
        FileNotFoundError,
        FileChangedError,
        IndexError,
        ValueError,
    ):
        return None
    except (OSError,) as error:  # noqa: B013 -- decoder I/O errors have no errno
        if type(error) is OSError and error.errno is None:
            return None
        raise OSError(
            f"could not read publication token from {path}: {error}"
        ) from error


def _rename_historical_receipt(source: Path, destination: Path) -> None:
    """Rename a staged receipt with the filesystem enforcing no replacement."""
    if os.name == "nt":
        source.rename(destination)
        return
    if sys.platform not in ("darwin", "linux"):
        raise OSError(
            errno.ENOTSUP, "exclusive receipt rename unavailable", destination
        )

    import ctypes  # noqa: PLC0415 -- native APIs only needed for the POSIX fallback

    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(destination)
    try:
        if sys.platform == "darwin":
            rename = libc.renamex_np
            rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
            rename.restype = ctypes.c_int
            result = rename(old, new, _RENAME_EXCL)
        else:
            rename = libc.renameat2
            rename.argtypes = (
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            rename.restype = ctypes.c_int
            result = rename(_AT_FDCWD, old, _AT_FDCWD, new, _RENAME_NOREPLACE)
    except (AttributeError,) as error:  # noqa: B013 -- unavailable libc entry point
        raise OSError(
            errno.ENOTSUP, "exclusive receipt rename unavailable", destination
        ) from error
    if result:
        code = ctypes.get_errno()
        # Linux also uses EINVAL when the filesystem cannot honor the flag.
        if code in _UNSUPPORTED_EXCLUSIVE_RENAME or (
            sys.platform == "linux" and code == errno.EINVAL
        ):
            raise OSError(
                code,
                "filesystem does not support exclusive receipt rename",
                destination,
            )
        raise OSError(code, os.strerror(code), destination)


def _unlink_receipt_stage(temporary: Path) -> None:
    try:
        temporary.unlink(missing_ok=True)
    except (OSError,) as error:  # noqa: B013 -- leave the stage for later cleanup
        print(
            f"warning: could not remove historical receipt stage {temporary}: {error}",
            file=sys.stderr,
        )


def _publish_historical_receipt(
    destination: Path, payload: bytes, mode: int
) -> FileSignature:
    """Publish a synced copy without replacing another archived receipt."""
    temporary = None
    renamed = os.name == "nt"
    try:
        with NamedTemporaryFile(
            dir=destination.parent,
            prefix=_RECEIPT_STAGE_PREFIX,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            temporary.chmod(mode)
            _sync_fd(stream.fileno())
            staged = _signature(os.fstat(stream.fileno()))
        if not renamed:
            try:
                os.link(temporary, destination)
            except (OSError,) as error:  # noqa: B013 -- keep I/O errors and collisions
                if error.errno not in _LINK_FALLBACK_ERRORS:
                    raise
                renamed = True
        if renamed:
            _rename_historical_receipt(temporary, destination)
            temporary = None
    finally:
        if temporary is not None:
            _unlink_receipt_stage(temporary)
    published = regular_signature(destination)
    # Linking and unlinking the temporary name can change the inode's ctime.
    # A rename can also change the file ID on FAT, so verify the bytes in that path.
    if published is None or (
        read_regular_bytes(destination, published) != payload
        if renamed
        else published.stable_identity != staged.stable_identity
    ):
        raise FileChangedError(
            f"archived receipt changed after publication: {destination}"
        )
    return published


def _durable_historical_receipt(
    destination: Path, payload: bytes, mode: int
) -> FileSignature:
    if not _directory(destination.parent):
        raise FileNotFoundError(
            errno.ENOENT, "missing quarantine archive", destination.parent
        )
    if _entry(destination) is None:
        try:
            return _publish_historical_receipt(destination, payload, mode)
        except (FileExistsError,):  # noqa: B013 -- another entry won publication
            pass
    existing = regular_signature(destination)
    if existing is None:
        raise OSError(f"archive already contains a nonregular receipt at {destination}")
    with open_regular_file(
        destination, existing, writable=os.name != "posix"
    ) as stream:
        if stream.read() != payload:
            raise OSError(
                f"archive already contains a different receipt at {destination}"
            )
        _sync_fd(stream.fileno())
        require_unchanged_file(destination, stream, existing)
    return existing


def _repair_old_receipt(
    scores: Path, archives: list[Path], filename: str, identity: tuple[str, str]
) -> bool:
    """Repair one historical orphan and report whether it had no archive match."""
    source = scores / filename
    receipt = receipt_path(source)
    info = _entry(receipt)
    if _entry(source) is not None or info is None or not stat.S_ISREG(info.st_mode):
        return False
    candidates = [
        (candidate, signature)
        for folder in archives
        if (signature := regular_signature(candidate := folder / filename)) is not None
    ]
    if not candidates:
        return True
    signature = _signature(info)
    payload = read_regular_bytes(receipt, signature)
    raw = json.loads(payload.decode("utf-8"))
    if not isinstance(raw, dict) or (
        raw.get("version") != 1
        or (raw.get("product"), raw.get("evaluation_id")) != identity
    ):
        raise ValueError("receipt identity does not match the archived score")
    token = raw.get("token")
    if not isinstance(token, str) or not token:
        raise ValueError("receipt has no publication token")
    encoded = token.encode()
    matches = [
        (candidate, expected)
        for candidate, expected in candidates
        if _archived_token(candidate, expected) == encoded
    ]
    if not matches:
        return True
    if len(matches) != 1:
        raise OSError(
            f"expected one archived score with the receipt token, found {len(matches)}"
        )
    archived, archived_signature = matches[0]
    destination = receipt_path(archived)
    skipped: list[str] = []
    _cleanup_receipt_stages(
        _receipt_stages([archived.parent], skipped), skipped, dry_run=False
    )
    for note in skipped:
        print(f"warning: {note}", file=sys.stderr)
    published = _durable_historical_receipt(
        destination, payload, stat.S_IMODE(info.st_mode)
    )
    _sync_directory(destination.parent, follow_symlinks=False)
    if (
        regular_signature(receipt) != signature
        or regular_signature(archived) != archived_signature
        or regular_signature(destination) != published
        or _entry(source) is not None
    ):
        raise FileChangedError(
            f"historical receipt pair changed before removing {receipt}"
        )
    receipt.unlink()
    _sync_directory(scores)
    print(f"repaired historical score receipt: {receipt.name} -> {destination}")
    return False


def _is_real_directory(info: stat_result | None) -> bool:
    return (
        info is not None
        and stat.S_ISDIR(info.st_mode)
        and not (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
    )


def _is_historical_archive(path: Path) -> bool:
    return bool(_ARCHIVE_NAME.fullmatch(path.name)) and _is_real_directory(_entry(path))


def _historical_archives(
    quarantine: Path, skipped: list[str]
) -> tuple[list[Path], bool]:
    """Return verified directories and whether discovery is complete."""
    try:
        entries = list(quarantine.iterdir())
    except (OSError,) as error:  # noqa: B013 -- archive discovery is optional
        skipped.append(
            f"could not list historical receipt archives in {quarantine}: {error}"
        )
        return [], False
    archives: list[Path] = []
    complete = True
    for path in entries:
        try:
            if _is_historical_archive(path):
                archives.append(path)
        except (OSError,) as error:  # noqa: B013 -- continue with other archives
            complete = False
            skipped.append(
                f"could not inspect historical receipt archive {path}: {error}"
            )
    return archives, complete


type _ReceiptStage = tuple[Path, FileSignature]


def _receipt_stages(archives: list[Path], skipped: list[str]) -> list[_ReceiptStage]:
    stages: list[_ReceiptStage] = []
    for archive in archives:
        try:
            if not _is_historical_archive(archive):
                continue
            for path in archive.iterdir():
                if (
                    _RECEIPT_STAGE.fullmatch(path.name)
                    and (signature := regular_signature(path)) is not None
                ):
                    stages.append((path, signature))
        except (OSError,) as error:  # noqa: B013 -- inspect other archives anyway
            skipped.append(
                f"could not list historical receipt stages in {archive}: {error}"
            )
    return stages


def _cleanup_receipt_stages(
    stages: list[_ReceiptStage], skipped: list[str], *, dry_run: bool
) -> tuple[list[Path], int]:
    reclaimed: list[Path] = []
    freed_bytes = 0
    for path, signature in stages:
        try:
            if (
                _is_historical_archive(path.parent)
                and (info := _entry(path)) is not None
                and stat.S_ISREG(info.st_mode)
                and _signature(info) == signature
            ):
                if not dry_run:
                    path.unlink()
                reclaimed.append(path)
                if info.st_nlink == 1:
                    freed_bytes += info.st_size
        except (FileNotFoundError,):  # noqa: B013 -- a vanished stage is already gone
            pass
        except (OSError,) as error:  # noqa: B013 -- keep checking independent stages
            skipped.append(
                f"could not clean up historical receipt stage {path}: {error}"
            )
    return reclaimed, freed_bytes


def cleanup_historical_receipt_stages(
    scores: Path, *, dry_run: bool
) -> ScoreTempCleanup:
    """Preview or remove abandoned archive stages without waiting for a writer."""
    quarantine = scores / "quarantine"
    skipped: list[str] = []
    reclaimed: list[Path] = []
    freed_bytes = 0
    release_failure: ScoreCoordinationReleaseError | None = None
    try:
        if _is_real_directory(_entry(quarantine)):
            archives, _ = _historical_archives(quarantine, skipped)
            stages = _receipt_stages(archives, skipped)
            if stages:
                with score_write_lock(scores, timeout=0):
                    if _is_real_directory(_entry(quarantine)):
                        reclaimed, freed_bytes = _cleanup_receipt_stages(
                            stages, skipped, dry_run=dry_run
                        )
    except (ScoreCoordinationReleaseError,) as error:  # noqa: B013 -- keep partial counts
        release_failure = error
    except (OSError,) as error:  # noqa: B013 -- stage cleanup is optional
        skipped.append(
            f"historical receipt stage cleanup deferred for {quarantine}: {error}"
        )
    result = ScoreTempCleanup(tuple(reclaimed), freed_bytes / 1e6, tuple(skipped))
    if release_failure is not None:
        release_failure.partial_result = result
        raise release_failure
    return result


def _repair_old_receipts(
    scores: Path, archives: list[Path], orphans: list[str]
) -> None:
    unmatched = 0
    for filename in orphans:
        if (identity := score_identity(filename)) is None:
            continue
        try:
            if _repair_old_receipt(scores, archives, filename, identity):
                unmatched += 1
        except (OSError, ValueError) as error:
            print(
                f"warning: could not repair historical receipt for {filename}: {error}",
                file=sys.stderr,
            )
    if unmatched:
        print(
            f"warning: kept {unmatched} historical score receipt(s) without "
            f"matching archives in {scores}",
            file=sys.stderr,
        )


def _sync_recovery_archive(archive: Path, *, missing_ok: bool = False) -> None:
    try:
        if not _directory(archive):
            if missing_ok:
                return
            raise FileNotFoundError(
                errno.ENOENT, "quarantine archive disappeared", archive
            )
    except (OSError,) as error:  # noqa: B013 -- cannot establish destination durability
        raise _durability_error(
            archive, "could not inspect quarantine archive", error
        ) from error
    _sync_directory(archive, follow_symlinks=False)


def _sync_pending_archives(
    scores: Path,
    quarantine: Path,
    attempts: dict[Path, tuple[_Attempt, FileSignature]],
    *,
    unreadable: bool,
) -> None:
    """Flush any earlier renames before recovery can sync their source directory."""
    if os.name != "posix":
        return
    if unreadable:
        # An unreadable marker could refer to any attempt archive.
        for archive in sorted(quarantine.iterdir()):
            if not _ARCHIVE_NAME.fullmatch(archive.name):
                continue
            try:
                mode = archive.lstat().st_mode
            except (OSError,) as error:  # noqa: B013 -- an uninspected archive may be needed
                raise _durability_error(
                    archive, "could not inspect quarantine archive", error
                ) from error
            if stat.S_ISDIR(mode):
                _sync_directory(archive, follow_symlinks=False)
        return
    synced: set[Path] = set()
    for marker, (attempt, _) in attempts.items():
        archive = quarantine / attempt.archive
        if archive in synced or _active_files_intact(
            scores / attempt.filename, attempt
        ):
            continue
        try:
            _sync_recovery_archive(archive, missing_ok=True)
        except (_QuarantineSyncError,) as error:  # noqa: B013 -- preserve the marker path
            error.add_note(f"quarantine record {marker}")
            raise
        synced.add(archive)


def _marker_failure(marker: Path, error: OSError) -> str:
    detail = error.strerror if error.filename in (marker, str(marker)) else str(error)
    return "; ".join(
        (f"quarantine record {marker}: {detail}", *getattr(error, "__notes__", ()))
    )


def _preflight_pending_archives(
    scores: Path,
    quarantine: Path,
    attempts: dict[Path, tuple[_Attempt, FileSignature]],
    failures: dict[Path, str],
) -> None:
    try:
        _sync_pending_archives(scores, quarantine, attempts, unreadable=bool(failures))
    except (OSError,) as error:  # noqa: B013 -- preserve unresolved marker diagnostics
        for detail in failures.values():
            error.add_note(detail)
        raise


def _resume_pending(
    scores: Path, quarantine: Path, pending: list[Path]
) -> tuple[list[str], set[str]]:
    attempts: dict[Path, tuple[_Attempt, FileSignature]] = {}
    failure_by_marker: dict[Path, str] = {}
    for marker in pending:
        try:
            attempts[marker] = _read_attempt(marker)
        except (OSError,) as error:  # noqa: B013 -- protect any unknown destination
            failure_by_marker[marker] = _marker_failure(marker, error)
    _preflight_pending_archives(scores, quarantine, attempts, failure_by_marker)
    for marker, (attempt, signature) in attempts.items():
        try:
            _finish_attempt(scores, marker, attempt, signature, resuming=True)
        except (_MarkerChangedError,) as error:  # noqa: B013 -- its destination is now unknown
            failure_by_marker[marker] = _marker_failure(marker, error)
            _preflight_pending_archives(scores, quarantine, attempts, failure_by_marker)
        except (_QuarantineSyncError, ScoreCoordinationTimeout) as error:
            if str(marker) not in str(error):
                error.add_note(f"quarantine record {marker}")
            for detail in failure_by_marker.values():
                error.add_note(detail)
            raise
        except (OSError,) as error:  # noqa: B013 -- continue with independent markers
            failure_by_marker[marker] = _marker_failure(marker, error)
    return (
        [
            failure_by_marker[marker]
            for marker in pending
            if marker in failure_by_marker
        ],
        {marker.name.removesuffix(".json") for marker in failure_by_marker},
    )


def recover_score_quarantine(scores: Path) -> None:
    """Resume tracked attempts, then clean up and repair historical receipts."""
    quarantine = scores / "quarantine"
    if not _has_recoverable_directory(quarantine):
        return
    pending = _pending_markers(quarantine)
    with ExitStack() as stack:
        inspection_notes: list[str] = []
        stack.callback(_warn_historical_inspection, inspection_notes)
        if not pending and not _historical_orphans(scores, inspection_notes):
            return
        try:
            stack.enter_context(score_write_lock(scores))
        except (OSError,) as error:  # noqa: B013 -- historical-only lock acquisition is optional
            if pending:
                raise
            try:
                remaining = _pending_markers(quarantine)
            except (OSError,) as recheck:  # noqa: B013 -- keep lock contention retryable
                error.add_note(
                    f"could not recheck pending quarantine records: {recheck}"
                )
            else:
                if not remaining:
                    print(
                        f"warning: could not lock scores for historical receipt maintenance: {error}",
                        file=sys.stderr,
                    )
                    return
            raise
        if not _directory(quarantine):
            return
        failures, blocked = _resume_pending(
            scores, quarantine, _pending_markers(quarantine)
        )
        # Only the latest scan can describe the repair candidates under the lock.
        inspection_notes.clear()
        orphans = [
            name
            for name in _historical_orphans(scores, inspection_notes)
            if name not in blocked
        ]
        if orphans:
            skipped: list[str] = []
            archives, complete = _historical_archives(quarantine, skipped)
            for note in skipped:
                print(f"warning: {note}", file=sys.stderr)
            if complete:
                _repair_old_receipts(scores, archives, orphans)
            else:
                print(
                    f"warning: deferred historical repair for {len(orphans)} score "
                    "receipt(s) because archive discovery was incomplete",
                    file=sys.stderr,
                )
        if failures:
            raise OSError(" | ".join(failures))
