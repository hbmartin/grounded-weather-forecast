# ruff: noqa: INP001 -- shared by the standalone installed launchd scripts
"""Resolve scheduled-job paths from the active project, without machine defaults."""

import os
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def run_supervised(
    command: Sequence[str], *, timeout: float, capture_output: bool = False
) -> subprocess.CompletedProcess[str]:
    """Only optional shadow execution imports its independently installed helper."""
    try:
        from shadow_supervisor import run_supervised as supervise  # noqa: PLC0415
    except (ImportError, SyntaxError, OSError) as error:
        raise OSError(
            f"shadow supervisor helper unavailable beside installed wrappers: {error}"
        ) from error
    return supervise(command, timeout=timeout, capture_output=capture_output)


def report_startup_failure(mode: str, reason: str) -> None:
    """Report a refusal even when the runtime volume cannot accept a job log."""
    message = f"ERROR mode={mode}: {reason}"
    print(message, file=sys.stderr, flush=True)
    if sys.platform == "darwin":
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(  # noqa: S603 -- fixed system executable
                [
                    "/usr/bin/logger",
                    "-t",
                    "grounded-weather-forecast",
                    "-p",
                    "user.err",
                    message,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                check=False,
            )


def redirect_runtime_log(mode: str) -> str | None:
    """Redirect output before work starts; return the reason when that is refused.

    ``None`` means the job log is open, or no runtime root is configured. A
    refusal is reported once here and its reason returned, so the caller only
    has to exit 75. Keep this contract: installed wrappers and helpers are
    copied separately, and an older helper returns ``None`` after redirecting.
    """
    if "GWF_RUNTIME_ROOT" not in os.environ:
        return None
    try:
        from runtime_exec import redirect_job_log  # noqa: PLC0415

        redirect_job_log(mode)
    except (ImportError, SyntaxError, OSError) as error:
        reason = (
            "required runtime job log unavailable; install runtime_exec.py beside "
            f"the wrappers and check the runtime logs folder: {error!r}"
        )
        report_startup_failure(mode, reason)
        return reason
    return None


def subprocess_exit_code(returncode: int) -> int:
    """Keep installed wrappers usable with the prior outcome runtime."""
    from grounded_weather_forecast.status import CommandOutcome  # noqa: PLC0415

    convert = getattr(CommandOutcome, "from_subprocess", CommandOutcome.normalize)
    return convert(returncode).exit_code


def run_shadow_child(
    command: Sequence[str], *, timeout: float, capture_output: bool = False
) -> subprocess.CompletedProcess[str]:
    """Supervise POSIX workers beyond wrapper death; retain direct Windows behavior."""
    if os.name == "posix":
        return run_supervised(command, timeout=timeout, capture_output=capture_output)
    # Reviewed shadow argv; shell parsing is never enabled.
    process = subprocess.Popen(  # noqa: S603
        command,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.PIPE if capture_output else None,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except (BaseException,) as error:  # noqa: B013 -- cancellation also releases children
        try:
            with suppress(ProcessLookupError):
                process.kill()
            process.communicate(timeout=5)
        except (Exception,) as secondary:  # noqa: B013 -- preserve the triggering failure
            error.add_note(f"shadow child cleanup failed: {secondary}")
        raise
    finally:
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


class RuntimePathError(ValueError):
    """Scheduled-job configuration cannot safely identify an input."""


@dataclass(frozen=True)
class RuntimePaths:
    project: Path
    uv: str
    raw_config: dict[str, Any] = field(default_factory=dict, kw_only=True)

    @property
    def config(self) -> Path:
        return self.project / "config.toml"

    @property
    def forecast(self) -> Path:
        return self.project / "forecast.json"

    def command(self, *arguments: str) -> list[str]:
        return [
            self.uv,
            "--directory",
            str(self.project),
            "run",
            "--locked",
            "--project",
            str(self.project),
            *arguments,
        ]


@dataclass(frozen=True)
class PublishingPaths(RuntimePaths):
    station_project: Path


def read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise RuntimePathError(f"cannot read configuration {path}: {exc}") from exc


def validate_project(path: Path, name: str) -> None:
    project = read_toml(path / "pyproject.toml").get("project")
    if not isinstance(project, dict) or project.get("name") != name:
        raise RuntimePathError(f"{path} is not a {name} project")


def executable_uv() -> str:
    supplied = os.environ.get("UV")
    executable = supplied if supplied is not None else shutil.which("uv")
    if not executable:
        raise RuntimePathError(
            "cannot find uv; set UV or include its installation directory in PATH"
        )
    try:
        path = Path(executable).expanduser().absolute()
        if not stat.S_ISREG(path.stat().st_mode) or not os.access(path, os.X_OK):
            raise RuntimePathError(f"uv is not an executable file: {path}")
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimePathError(f"invalid UV executable: {exc}") from exc
    # Keep the launcher path, including symlinks: macOS grants may name it.
    return str(path)


def resolve_runtime() -> RuntimePaths:
    try:
        project = Path.cwd().resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimePathError(f"cannot resolve working directory: {exc}") from exc
    try:
        validate_project(project, "grounded-weather-forecast")
    except (RuntimePathError,) as exc:  # noqa: B013 -- project convention
        raise RuntimePathError(
            f"{exc}; launch with uv --directory <forecast-project> run ..."
        ) from exc
    raw = read_toml(project / "config.toml")
    return RuntimePaths(project, executable_uv(), raw_config=raw)


def resolve_publishing(
    station_project: Path | None = None, *, runtime: RuntimePaths | None = None
) -> PublishingPaths:
    """Resolve station-only prerequisites after prediction has completed."""
    runtime = runtime or resolve_runtime()
    try:
        project = (
            station_project.expanduser()
            if station_project is not None
            else runtime.project.parent / "ambientweather2sqlite"
        ).resolve()
        validate_project(project, "ambientweather2sqlite")
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimePathError(
            f"cannot resolve collector project: {exc}; use --station-project PATH"
        ) from exc
    return PublishingPaths(
        runtime.project, runtime.uv, project, raw_config=runtime.raw_config
    )


def working_directory() -> str:
    """Logging must survive an unavailable current directory."""
    try:
        return str(Path.cwd())
    except (OSError,) as exc:  # noqa: B013 -- project convention
        return f"unavailable ({exc})"
