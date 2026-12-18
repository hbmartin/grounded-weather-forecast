"""Checked filesystem reads and locked writes shared by persistent artifact stores."""

import os
import re
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from io import BufferedRandom, BufferedReader
from os import stat_result
from pathlib import Path
from typing import BinaryIO, NamedTuple

import polars as pl
from filelock import FileLock

# Not a config key on purpose: config_fingerprint hashes repr(config), so an
# operational knob there would invalidate promoted evidence every time the
# operator tuned it.
PIPELINE_LOCK_TIMEOUT_S = 60.0
DATASET_LOCK_TIMEOUT_S = 60.0


class FileSignature(NamedTuple):
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @property
    def stable_identity(self) -> tuple[int, int, int, int]:
        return self.device, self.inode, self.size, self.mtime_ns


class FileChangedError(OSError):
    """A path no longer identifies the regular file selected for reading."""


def file_signature(info: stat_result) -> FileSignature:
    return FileSignature(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )


def regular_signature(path: Path) -> FileSignature | None:
    try:
        info = path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- a missing entry has no signature
        return None
    return file_signature(info) if stat.S_ISREG(info.st_mode) else None


def open_file_signature(stream: BinaryIO) -> FileSignature | None:
    info = os.fstat(stream.fileno())
    return file_signature(info) if stat.S_ISREG(info.st_mode) else None


@contextmanager
def open_regular_file(
    path: Path, signature: FileSignature, *, writable: bool = False
) -> Iterator[BufferedReader | BufferedRandom]:
    """Verify the opened file before allowing blocking reads."""
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    extra_flags = getattr(os, "O_NOFOLLOW", 0) | nonblocking

    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | extra_flags)

    try:
        stream = (
            open(path, "r+b", opener=opener)  # noqa: SIM115 -- checked below
            if writable
            else open(path, "rb", opener=opener)  # noqa: SIM115 -- checked below
        )
    except (OSError,) as error:  # noqa: B013 -- distinguish replacement from I/O
        if isinstance(error, FileNotFoundError):
            raise
        try:
            current = regular_signature(path)
        except (OSError,) as inspection_error:  # noqa: B013 -- retain the original errno
            raise error from inspection_error
        if current != signature:
            raise FileChangedError(f"file changed before reading: {path}") from error
        raise
    with stream:
        if open_file_signature(stream) != signature:
            raise FileChangedError(f"file changed before reading: {path}")
        if nonblocking:
            os.set_blocking(stream.fileno(), True)
        yield stream


def require_unchanged_file(
    path: Path, stream: BinaryIO, signature: FileSignature
) -> None:
    if open_file_signature(stream) != signature or regular_signature(path) != signature:
        raise FileChangedError(f"file changed while reading: {path}")


def read_regular_bytes(path: Path, signature: FileSignature) -> bytes:
    with open_regular_file(path, signature) as stream:
        payload = stream.read()
        require_unchanged_file(path, stream, signature)
    return payload


@contextmanager
def pipeline_lock(dataset_dir: Path, timeout: float | None = None) -> Iterator[None]:
    """Serialize whole-pipeline mutators on one coarse lock.

    build-dataset, backtest, report, and prune-scores all read or rewrite the
    scores directory; running two of them at once (a manual cycle against the
    scheduled maintain chain) lets prune delete files a concurrent report has
    already globbed. ``predict`` and ``publish`` deliberately stay outside and
    use the short dataset publication lock instead, so serving never waits
    behind an hour-long report. Raises ``filelock.Timeout`` on contention.
    """
    lock_path = dataset_dir / "pipeline.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = PIPELINE_LOCK_TIMEOUT_S if timeout is None else timeout
    with FileLock(lock_path, timeout=resolved):
        yield


@contextmanager
def dataset_lock(dataset_dir: Path, timeout: float | None = None) -> Iterator[None]:
    """Serialize the short live-dataset publication/read window."""
    lock_path = dataset_dir / "dataset.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = DATASET_LOCK_TIMEOUT_S if timeout is None else timeout
    with FileLock(lock_path, timeout=resolved):
        yield


@contextmanager
def locked_path(path: Path, timeout: float = -1) -> Iterator[None]:
    """Hold the sidecar lock for ``path`` across a read-modify-write cycle.

    A negative ``timeout`` blocks forever; telemetry writers pass a finite
    timeout so they can drop a row instead of stalling the command.
    """
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_path, timeout=timeout):
        yield


def temporary_sibling(path: Path, *, namespace: str | None = None) -> Path:
    """Create an exclusive sibling using normal umask-derived permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        prefix = f".{namespace}." if namespace else "."
        candidate = path.with_name(f"{prefix}{path.name}.{secrets.token_hex(8)}.tmp")
        try:
            descriptor = os.open(
                candidate,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o666,
            )
        except FileExistsError:  # pragma: no cover - cryptographic-name collision
            continue
        os.close(descriptor)
        return candidate
    msg = f"could not allocate a temporary sibling for {path}"
    raise FileExistsError(msg)


def temporary_destination(path: Path, *, namespace: str) -> Path | None:
    """Recognize exactly the names allocated in one private staging namespace."""
    match = re.fullmatch(
        rf"\.{re.escape(namespace)}\.(.+)\.[0-9a-f]{{16}}\.tmp", path.name
    )
    return path.with_name(match[1]) if match else None


def _preserve_mode(temporary: Path, destination: Path) -> None:
    """Copy the destination mode only after the staged contents are written."""
    if destination.exists():
        temporary.chmod(stat.S_IMODE(destination.stat().st_mode))


def output_target(path: Path) -> Path:
    """Keep a caller's output symlink while replacing its target atomically."""
    return path.resolve(strict=False) if path.is_symlink() else path


def stage_parquet(frame: pl.DataFrame, path: Path) -> Path:
    """Write parquet to a uniquely named sibling without replacing ``path``."""
    temporary = temporary_sibling(path)
    try:
        frame.write_parquet(temporary)
        _preserve_mode(temporary, path)
    except (Exception, KeyboardInterrupt):
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def stage_text(
    text: str, path: Path, *, durable: bool = False, newline: str | None = None
) -> Path:
    """Write text to a uniquely named sibling without replacing ``path``.

    ``newline`` is ``open``'s: ``""`` writes the text's own line endings,
    where the default translates ``\n`` to the platform's separator.
    """
    temporary = temporary_sibling(path)
    try:
        with temporary.open("w", encoding="utf-8", newline=newline) as stream:
            stream.write(text)
            stream.flush()
            _preserve_mode(temporary, path)
            if durable:
                os.fsync(stream.fileno())
    except (Exception, KeyboardInterrupt):
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _replace_staged(temporary: Path, path: Path) -> None:
    """Replace ``path`` with ``temporary``; remove the stage only if that fails.

    After a successful replace the staged name is gone, so there is nothing
    to clean up, and a cleanup error must not report a published file as
    unwritten.
    """
    try:
        temporary.replace(path)
    except (Exception, KeyboardInterrupt) as error:
        try:
            temporary.unlink(missing_ok=True)
        except (OSError,) as cleanup:  # noqa: B013 -- keep the replace error first
            error.add_note(f"staged {temporary} not removed: {cleanup}")
        raise


def atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Write parquet beside its destination, then replace it atomically."""
    _replace_staged(stage_parquet(frame, path), path)


def publish_parquet(temporary: Path, path: Path) -> None:
    """Publish a closed staged file with the existing destination's permissions."""
    _preserve_mode(temporary, path)
    temporary.replace(path)


def atomic_write_text(
    text: str, path: Path, *, durable: bool = False, newline: str | None = None
) -> None:
    """Write text beside its destination, then replace it atomically."""
    _replace_staged(stage_text(text, path, durable=durable, newline=newline), path)
    if durable and os.name == "posix":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
