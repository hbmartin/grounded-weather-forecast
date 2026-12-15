# ruff: noqa: INP001 -- standalone LaunchAgent supervisor
"""Watch one launch until its runtime log opens, on the internal disk."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

STARTUP_TIMEOUT = 60.0
STOP_GRACE = 1.0
OUTPUT_LIMIT = 8192
BUNDLE_FILES = (
    "launch-grounded",
    "runtime_supervisor.py",
    "runtime_exec.py",
    "launchd_paths.py",
    "shadow_supervisor.py",
    "hourly-predict-publish.py",
    "daily-maintenance.py",
)
WRAPPERS = {"predict": "hourly-predict-publish.py", "maintain": "daily-maintenance.py"}
UV_VALUE_OPTIONS = {"--directory", "--project", "--python"}
UV_SWITCHES = {"--locked", "--frozen", "--offline", "--no-sync", "--quiet", "-q"}


class InvalidLaunchError(ValueError):
    """The configured invocation is invalid."""


class RefusedLaunchError(OSError):
    """The runtime or its log could not be started."""


class InterruptedLaunch(BaseException):
    """The supervisor was asked to terminate."""


class _LaunchCancellation:
    """Defer the first cancellation until the child can be cleaned up."""

    def __init__(self) -> None:
        self.signum: int | None = None
        self.owns_child = False

    def receive(self, signum: int, _frame: object) -> None:
        if self.signum is not None:
            return
        self.signum = signum
        if self.owns_child:
            raise InterruptedLaunch(signum)

    def claim_child(self) -> None:
        self.owns_child = True
        if self.signum is not None:
            raise InterruptedLaunch(self.signum)


def uv_run_payload(command: list[str]) -> int | None:
    """Locate the executable in the supported uv run command form."""
    offset = 1
    if command[offset : offset + 1] == ["--directory"]:
        offset += 2
    elif offset < len(command) and command[offset].startswith("--directory="):
        offset += 1
    if command[offset : offset + 1] != ["run"]:
        return None
    offset += 1
    while offset < len(command):
        option = command[offset]
        if option == "--":
            return offset + 1
        if option in UV_SWITCHES:
            offset += 1
        elif option in UV_VALUE_OPTIONS:
            offset += 2
        elif "=" in option and option.partition("=")[0] in UV_VALUE_OPTIONS:
            offset += 1
        else:
            break
    return offset


def is_python(command: str) -> bool:
    return bool(re.fullmatch(r"python(?:3(?:\.[0-9]+)?)?", Path(command).name))


def standalone_script(mode: str, command: list[str]) -> int:
    """Return the script index only when Python is the actual uv run command."""
    offset = uv_run_payload(command)
    if offset is not None and offset + 1 < len(command):
        interpreter, script = command[offset : offset + 2]
        if (
            is_python(interpreter)
            and Path(script).is_absolute()
            and Path(script).name == WRAPPERS.get(mode)
        ):
            return offset + 1
    raise InvalidLaunchError(
        "GWF_JOB_LOG_VIA_UV=off requires uv run with the standalone prediction or "
        "maintenance wrapper by absolute path after the Python interpreter"
    )


def _python_option_operands(option: str) -> int | None:
    """Count separate option values, or return None for a native entry mode."""
    if option.startswith("--"):
        return int(option == "--check-hash-based-pycs")
    for index, flag in enumerate(option[1:], start=1):
        if flag in "cm":
            return None
        if flag in "WX":
            return int(index == len(option) - 1)
    return 0


def python_script_index(command: list[str], offset: int) -> int | None:
    """Locate a Python script operand, allowing clustered interpreter flags."""
    while offset < len(command):
        option = command[offset]
        if option == "--":
            offset += 1
            break
        if option == "-":
            return None
        if not option.startswith("-"):
            break
        operands = _python_option_operands(option)
        if operands is None:
            return None
        offset += 1 + operands
    return offset if offset < len(command) else None


def invokes_standalone_wrapper(command: list[str]) -> bool:
    using_uv = Path(command[0]).name == "uv"
    offset = uv_run_payload(command) if using_uv else 0
    if using_uv and (
        offset is None or (offset < len(command) and command[offset].startswith("-"))
    ):
        # Native jobs can use additional uv options. If the payload cannot be
        # identified, reserve wrapper paths so no wrapper can take the lock twice.
        return any(Path(argument).name in WRAPPERS.values() for argument in command[1:])
    if offset is None or offset >= len(command):
        return False
    executable = command[offset]
    if Path(executable).name in WRAPPERS.values():
        return True
    if not is_python(executable):
        return False

    script = python_script_index(command, offset + 1)
    return script is not None and Path(command[script]).name in WRAPPERS.values()


def validate_logging_command(mode: str, logging: str, command: list[str]) -> int | None:
    if logging not in {"0", "1", "off"}:
        raise InvalidLaunchError(f"unsupported GWF_JOB_LOG_VIA_UV: {logging}")
    if logging != "0" and Path(command[0]).name != "uv":
        raise InvalidLaunchError(
            f"GWF_JOB_LOG_VIA_UV={logging} requires the uv executable"
        )
    if logging == "off":
        return standalone_script(mode, command)
    if invokes_standalone_wrapper(command):
        raise InvalidLaunchError("standalone wrappers require GWF_JOB_LOG_VIA_UV=off")
    return None


def configure_runtime(volume: str) -> None:
    root = Path(os.environ["GWF_RUNTIME_ROOT"])
    mount = Path(volume).resolve(strict=True)
    resolved = root.resolve(strict=True)
    if resolved == mount or not resolved.is_relative_to(mount):
        raise InvalidLaunchError("runtime root resolved outside the required mount")
    for relative in ("scratch", "cache/uv", "logs", "publish"):
        directory = (resolved / relative).resolve(strict=True)
        if (
            not directory.is_dir()
            or directory == resolved
            or not directory.is_relative_to(resolved)
        ):
            raise RefusedLaunchError(
                f"runtime directory unavailable or outside the root: {relative}"
            )
    os.environ.update(
        GWF_RUNTIME_ROOT=str(resolved),
        TMPDIR=str(resolved / "scratch"),
        UV_CACHE_DIR=str(resolved / "cache/uv"),
        PYTHONDONTWRITEBYTECODE="1",
    )


def check_bundle(folder: Path, script: Path | None) -> None:
    manifest = folder / "bundle.json"
    if not manifest.exists() and "GWF_LAUNCH_BUNDLE" not in os.environ:
        return
    try:
        bundle = json.loads(manifest.read_text(encoding="utf-8"))
        revision = bundle["revision"]
        if revision != folder.name or revision != os.environ.get(
            "GWF_LAUNCH_BUNDLE", revision
        ):
            raise ValueError("revision does not match the configured bundle")
        for filename in BUNDLE_FILES:
            component = folder / filename
            if (
                component.is_symlink()
                or hashlib.sha256(component.read_bytes()).hexdigest()
                != bundle["files"][filename]
            ):
                raise ValueError(f"{filename} differs from the bundle manifest")
        if script is not None and script.parent != folder:
            raise ValueError("standalone wrapper is outside the configured bundle")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RefusedLaunchError(
            f"incomplete or mixed launch bundle: {error}"
        ) from error


def launch_command(
    mode: str, project: str, token: str, command: list[str]
) -> list[str]:
    folder = Path(__file__).parent
    bootstrap = str(folder / "runtime_exec.py")
    logging = os.environ.get("GWF_JOB_LOG_VIA_UV") or "0"
    script_index = validate_logging_command(mode, logging, command)
    if script_index is not None:
        script = Path(command[script_index]).resolve()
        check_bundle(folder, script)
        require_files(script.parent, "runtime_exec.py", "launchd_paths.py", script.name)
        return [
            *command[:script_index],
            "-B",
            bootstrap,
            "--supervised",
            mode,
            token,
            "script",
            str(script),
            *command[script_index + 1 :],
        ]
    check_bundle(folder, None)
    prefix = [sys.executable, "-B"]
    if logging == "1":
        prefix = [
            command[0],
            "--directory",
            project,
            "run",
            "--offline",
            "--no-sync",
            "--project",
            project,
            "python",
            "-B",
        ]
    return [*prefix, bootstrap, "--supervised", mode, token, "command", *command]


def require_files(folder: Path, *names: str) -> None:
    for name in names:
        path = folder / name
        if not path.is_file() or not os.access(path, os.R_OK):
            raise RefusedLaunchError(
                f"required runtime logging helper unavailable: {name} in {folder}"
            )


def prepare(
    mode: str, project: str, volume: str, token: str, command: list[str]
) -> int:
    try:
        # All external-volume path checks belong to the watched child.
        configure_runtime(volume)
        require_files(Path(__file__).parent, "runtime_exec.py", "launchd_paths.py")
        invocation = launch_command(mode, project, token, command)
        os.chdir(project)
        os.execv(invocation[0], invocation)  # noqa: S606 -- configured job argv
    except (InvalidLaunchError,) as error:  # noqa: B013
        print(f"\nGWF_INVALID {token}\n{error}", file=sys.stderr, flush=True)
        return 64
    except (OSError,) as error:  # noqa: B013
        print(error, file=sys.stderr, flush=True)
        return 75


def startup_result(process: subprocess.Popen[bytes], token: str) -> None:
    if process.stdout is None:
        raise RefusedLaunchError("could not monitor runtime log startup")
    output = b""
    marker = f"\nGWF_LOG_READY {token}\n".encode()
    invalid = f"\nGWF_INVALID {token}\n".encode()
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        ready, _, _ = select.select(
            [process.stdout], [], [], max(0, deadline - time.monotonic())
        )
        if not ready:
            break
        chunk = os.read(process.stdout.fileno(), 4096)
        if not chunk:
            if invalid in output:
                raise InvalidLaunchError(
                    output.partition(invalid)[2].decode(errors="replace").strip()
                )
            detail = " | ".join(output.decode(errors="replace").splitlines()).strip(
                " |"
            )
            raise RefusedLaunchError(
                detail[-1000:] or "job exited before opening its required log"
            )
        output = (output + chunk)[-OUTPUT_LIMIT:]
        if marker in output:
            return
    raise RefusedLaunchError(
        f"startup timed out after {STARTUP_TIMEOUT:g}s before the required job log opened"
    )


def stop_group(process: subprocess.Popen[bytes]) -> str:
    # Keep the group leader unreaped until both signals have been sent.
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, signal.SIG_IGN)
    cleanup = ""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        time.sleep(STOP_GRACE)
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError,):  # noqa: B013
        pass
    except (OSError,) as error:  # noqa: B013
        if process.poll() is not None:
            return ""
        cleanup = f"; process-group cleanup failed: {error}"
        with suppress(OSError):
            process.kill()
    try:
        process.wait(timeout=2)
    except (subprocess.TimeoutExpired,):  # noqa: B013
        return f"{cleanup}; process has not exited after SIGKILL"
    return cleanup


def report_failure(mode: str, reason: str) -> None:
    print(f"ERROR mode={mode}: {reason}", file=sys.stderr, flush=True)
    if sys.platform == "darwin":
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(  # noqa: S603 -- fixed system executable
                [
                    "/usr/bin/logger",
                    "-t",
                    "grounded-weather-forecast",
                    "-p",
                    "user.err",
                    f"ERROR mode={mode}: {reason}",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )


def supervise(mode: str, project: str, volume: str, command: list[str]) -> int:
    token = secrets.token_hex(16)
    child = [
        sys.executable,
        "-I",
        "-B",
        __file__,
        "--prepare",
        mode,
        project,
        volume,
        token,
        *command,
    ]
    cancellation = _LaunchCancellation()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, cancellation.receive)
    try:
        process = subprocess.Popen(  # noqa: S603 -- configured job argv
            child,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except (OSError,) as error:  # noqa: B013
        if cancellation.signum is not None:
            return 128 + cancellation.signum
        report_failure(mode, f"cannot start launch supervisor child: {error}")
        return 75

    try:
        cancellation.claim_child()
        startup_result(process, token)
        process.communicate()
        code = process.returncode
        return 128 - code if code < 0 else code
    except (InvalidLaunchError, OSError) as error:
        cleanup = stop_group(process)
        report_failure(mode, f"{error}{cleanup}")
        return 64 if isinstance(error, InvalidLaunchError) else 75
    except InterruptedLaunch as error:
        cleanup = stop_group(process)
        if cleanup:
            report_failure(mode, f"job cancellation{cleanup}")
        return 128 + error.args[0]
    finally:
        if process.stdout is not None:
            process.stdout.close()


if __name__ == "__main__":
    if sys.argv[1] == "--prepare":
        mode, project, volume, token, *command = sys.argv[2:]
        sys.exit(prepare(mode, project, volume, token, command))
    mode, project, volume, *command = sys.argv[1:]
    sys.exit(supervise(mode, project, volume, command))
