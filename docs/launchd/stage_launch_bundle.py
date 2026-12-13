# ruff: noqa: INP001 -- standalone macOS deployment tool
"""Stage a Git revision and matching LaunchAgent plists without loading them."""

import argparse
import hashlib
import json
import os
import plistlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime_supervisor import BUNDLE_FILES, validate_logging_command


def git(*argv: str) -> bytes:
    repo = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git", "-C", str(repo), *argv])  # noqa: S603, S607


def check_launch_python(python: Path) -> None:
    if not python.is_absolute():
        raise ValueError("specify the absolute path to the internal launch Python")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("the launch Python must be executable")
    try:
        probe = subprocess.run(  # noqa: S603 -- configured interpreter with a fixed probe
            [
                str(python),
                "-I",
                "-B",
                "-c",
                'import sys; print("ready" if sys.version_info >= (3, 13) else "unsupported")',
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"cannot start launch Python: {python}") from error
    if probe.returncode != 0 or probe.stdout.strip() != "ready":
        raise ValueError(f"launch Python must run Python 3.13 or newer: {python}")


def require_staging_revision(revision: str) -> None:
    if git("rev-parse", "HEAD").decode().strip() != revision:
        raise ValueError(
            "run the staging tool from a checkout of the requested revision"
        )
    for path in (
        Path(__file__).resolve(),
        Path(__file__).with_name("runtime_supervisor.py").resolve(),
    ):
        expected = git("show", f"{revision}:docs/launchd/{path.name}")
        if path.read_bytes() != expected:
            raise ValueError(
                f"staging source differs from the requested revision: {path.name}"
            )


def stage_bundle(revision: str, bundle: Path) -> None:
    files = {
        name: git("show", f"{revision}:docs/launchd/{name}") for name in BUNDLE_FILES
    }
    manifest = {
        "revision": revision,
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        },
    }
    files["bundle.json"] = json.dumps(manifest, indent=2).encode()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    if bundle.exists():
        if bundle.is_symlink() or any(
            (bundle / name).is_symlink() or (bundle / name).read_bytes() != data
            for name, data in files.items()
        ):
            raise ValueError(f"existing bundle differs from Git revision {revision}")
        return
    with TemporaryDirectory(dir=bundle.parent, prefix=".stage-") as temporary:
        staged = Path(temporary) / revision
        staged.mkdir(mode=0o700)
        for name, data in files.items():
            component = staged / name
            component.write_bytes(data)
            component.chmod(0o500 if name == "launch-grounded" else 0o400)
        staged.rename(bundle)
        bundle.chmod(0o500)


def stage_plist(plist: Path, bundle: Path, python: Path, output: Path) -> bytes:
    with plist.open("rb") as stream:
        agent = plistlib.load(stream)
    env = agent["EnvironmentVariables"]
    mount_path = Path(env["GWF_REQUIRED_MOUNT"])
    runtime_path = Path(env["GWF_RUNTIME_ROOT"])
    if not mount_path.is_absolute() or not runtime_path.is_absolute():
        raise ValueError(f"{plist.name}: use absolute runtime and mount paths")
    mount = mount_path.resolve(strict=True)
    runtime = runtime_path.resolve(strict=True)
    if runtime == mount or not runtime.is_relative_to(mount):
        raise ValueError(f"{plist.name}: runtime root must be below its required mount")
    if output == runtime or not output.is_relative_to(runtime):
        raise ValueError(
            f"{plist.name}: plist snapshots must be staged below the runtime root"
        )
    if bundle.is_relative_to(mount) or python.resolve(strict=True).is_relative_to(
        mount
    ):
        raise ValueError(
            f"{plist.name}: the bundle and launch Python belong on the internal disk"
        )
    launcher, mode, project, *command = agent["ProgramArguments"]
    if (
        Path(launcher).name != "launch-grounded"
        or not Path(project).is_absolute()
        or not command
    ):
        raise ValueError(f"{plist.name}: expected a runtime-backed launcher invocation")
    if agent.get("WorkingDirectory") not in (None, "/", project):
        raise ValueError(
            f"{plist.name}: reconcile the working directory with the job project"
        )
    try:
        index = validate_logging_command(
            mode, env.get("GWF_JOB_LOG_VIA_UV") or "0", command
        )
    except (ValueError,) as error:  # noqa: B013
        raise ValueError(f"{plist.name}: {error}") from error
    if index is not None:
        command[index] = str(bundle / Path(command[index]).name)
    agent["ProgramArguments"] = [
        str(bundle / "launch-grounded"),
        mode,
        project,
        *command,
    ]
    agent["WorkingDirectory"] = "/"
    env["GWF_LAUNCH_PYTHON"] = str(python)
    env["GWF_LAUNCH_BUNDLE"] = bundle.name
    agent.pop("StandardOutPath", None)
    agent.pop("StandardErrorPath", None)
    return plistlib.dumps(agent, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="Git commit to install")
    parser.add_argument(
        "bundle_root", type=Path, help="internal disk directory for launch bundles"
    )
    parser.add_argument(
        "output", type=Path, help="new directory under the configured runtime"
    )
    parser.add_argument(
        "python", type=Path, help="absolute internal-disk Python executable"
    )
    parser.add_argument(
        "plists",
        type=Path,
        nargs="+",
        help="existing runtime-backed LaunchAgent plists",
    )
    args = parser.parse_args()
    try:
        python = args.python
        revision = (
            git(
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{args.revision}^{{commit}}",
            )
            .decode()
            .strip()
        )
        require_staging_revision(revision)
        check_launch_python(python)
        bundle = args.bundle_root.resolve() / revision
        output = args.output.resolve()
        if output.exists() or len({path.name for path in args.plists}) != len(
            args.plists
        ):
            raise ValueError("use a new output directory and distinct plist filenames")
        plists = {
            path.name: stage_plist(path, bundle, python, output) for path in args.plists
        }
        stage_bundle(revision, bundle)
        with TemporaryDirectory(
            dir=output.parent, prefix=".stage-plists-"
        ) as temporary:
            staged = Path(temporary) / "plists"
            staged.mkdir(mode=0o700)
            for name, content in plists.items():
                path = staged / name
                path.write_bytes(content)
                path.chmod(0o600)
            staged.rename(output)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"{error}\n")
    print(f"Staged bundle {bundle} and plists {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
