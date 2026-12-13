# ruff: noqa: INP001 -- standalone launchd helper
"""Bind job output and own the prediction lock before running the job."""

from __future__ import annotations

import fcntl
import os
import runpy
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_BOUND_MODE: str | None = None
_PREDICTION_LOCK_HELD = False


def report_startup_failure(mode: str, reason: str) -> None:
    from launchd_paths import report_startup_failure as report  # noqa: PLC0415

    report(mode, reason)


def open_runtime_file(directory: str, name: str, *, flags: int) -> int:
    root = Path(os.environ["GWF_RUNTIME_ROOT"])
    if not root.is_absolute():
        raise OSError("runtime root must be absolute")
    runtime = root.resolve(strict=True)
    parent = (runtime / directory).resolve(strict=True)
    if parent == runtime or not parent.is_relative_to(runtime):
        raise OSError(f"runtime {directory} directory must be below the runtime root")
    parent_fd = os.open(parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(
            name,
            flags | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=parent_fd,
        )
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError(f"runtime file is not a regular file: {name}")
        return fd
    finally:
        os.close(parent_fd)


def redirect_job_log(mode: str) -> None:
    global _BOUND_MODE  # noqa: PLW0603 -- one launch, including its in-process wrapper
    if "GWF_RUNTIME_ROOT" not in os.environ or mode == _BOUND_MODE:
        return
    descriptor = open_runtime_file(
        "logs", f"{mode}.log", flags=os.O_WRONLY | os.O_APPEND
    )
    try:
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
    finally:
        os.close(descriptor)
    _BOUND_MODE = mode


@contextmanager
def prediction_job_lock() -> Iterator[None]:
    global _PREDICTION_LOCK_HELD  # noqa: PLW0603 -- the supervised wrapper shares its lock
    if "GWF_RUNTIME_ROOT" not in os.environ or _PREDICTION_LOCK_HELD:
        yield
        return
    descriptor = open_runtime_file("publish", "predict-job.lock", flags=os.O_RDWR)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError,) as error:  # noqa: B013
            raise OSError(
                "another forecast prediction already holds the runtime job lock"
            ) from error
        _PREDICTION_LOCK_HELD = True
        yield
    finally:
        _PREDICTION_LOCK_HELD = False
        os.close(descriptor)


def invoke(action: str, command: list[str]) -> int:
    if action == "script":
        # Use the same module instance when the standalone wrapper opens its log
        # and acquires its lock. Its argv and import path match a direct launch.
        sys.modules[Path(__file__).stem] = sys.modules[__name__]
        sys.argv = command
        sys.path.insert(0, str(Path(command[0]).parent))
        runpy.run_path(command[0], run_name="__main__")
        return 0
    process = subprocess.run(command, check=False)  # noqa: S603 -- configured job argv
    return 128 - process.returncode if process.returncode < 0 else process.returncode


def supervised(mode: str, token: str, action: str, command: list[str]) -> int:
    startup_fd = os.dup(1)
    try:
        redirect_job_log(mode)
        os.write(startup_fd, f"\nGWF_LOG_READY {token}\n".encode())
    except (OSError,) as error:  # noqa: B013
        os.write(startup_fd, f"cannot open required runtime log: {error}\n".encode())
        return 75
    finally:
        os.close(startup_fd)

    print(
        f"Invoking {mode} under configured runtime {os.environ['GWF_RUNTIME_ROOT']}",
        flush=True,
    )
    try:
        if mode in {"predict", "publish"}:
            with prediction_job_lock():
                return invoke(action, command)
        return invoke(action, command)
    except (OSError,) as error:  # noqa: B013
        print(f"Cannot start {mode}: {error}", file=sys.stderr, flush=True)
        return 75


def main() -> int:
    mode, *command = sys.argv[1:]
    try:
        redirect_job_log(mode)
    except (OSError,) as error:  # noqa: B013 -- direct invocation with existing agents
        report_startup_failure(mode, f"cannot open required runtime log: {error}")
        return 75
    try:
        print(
            f"Invoking {mode} under configured runtime {os.environ['GWF_RUNTIME_ROOT']}",
            flush=True,
        )
        os.execv(command[0], command)  # noqa: S606 -- launcher supplies fixed argv
    except (OSError,) as error:  # noqa: B013
        print(f"Cannot start {mode}: {error}", file=sys.stderr)
        return 75


if __name__ == "__main__":
    if sys.argv[1] == "--supervised":
        mode, token, action, *command = sys.argv[2:]
        sys.exit(supervised(mode, token, action, command))
    sys.exit(main())
