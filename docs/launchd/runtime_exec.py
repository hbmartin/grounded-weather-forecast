# ruff: noqa: INP001 -- standalone launchd helper
"""Bind job stdout and stderr to the configured external volume under uv."""

import os
import sys
from pathlib import Path


def redirect_job_log(mode: str) -> None:
    root = os.environ.get("GWF_RUNTIME_ROOT")
    if root is None:
        return
    log_dir = Path(root) / "logs"
    log_path = log_dir / f"{mode}.log"
    descriptor = os.open(
        log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    try:
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
    finally:
        os.close(descriptor)


def main() -> int:
    mode, *command = sys.argv[1:]
    try:
        redirect_job_log(mode)
        print(
            f"Invoking {mode} under configured runtime {os.environ['GWF_RUNTIME_ROOT']}",
            flush=True,
        )
        os.execv(command[0], command)  # noqa: S606 -- launcher supplies fixed argv
    except (OSError,) as error:  # noqa: B013 -- project exception style
        print(f"Cannot start {mode}: {error}", file=sys.stderr)
        return 75


if __name__ == "__main__":
    sys.exit(main())
