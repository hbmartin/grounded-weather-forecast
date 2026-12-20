"""Capture a private B0 inventory from an explicitly named station project."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
import tomllib
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Only durable inputs and results. Exclude logs, locks, caller configuration
# (which can name live systems) and legacy scratch/experiment directories.
ROOT = Path(__file__).resolve().parents[1]
DATA = ("scores", "served_forecasts", "history_repairs")
ARTIFACTS = ("releases", "history", "eprocess", "state", "observability")
PUBLISH = (
    "last-good-forecast.json",
    "last-published",
    "last-published-states",
    "staged",
)
type Stamp = tuple[int, int, int, int, int]


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(path: Path) -> Stamp:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected a regular file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


_GIT_LOCAL_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
)


def _sync_dir(directory: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def members(folder: Path) -> list[Path]:
    if folder.is_symlink():
        raise ValueError(f"linked snapshot source: {folder}")
    if folder.is_dir():
        return [
            file
            for child in sorted(folder.iterdir())
            if not child.name.endswith(".lock")
            for file in members(child)
        ]
    stamp(folder)
    return [folder]


def inventory(roots: dict[str, Path]) -> tuple[dict[str, Stamp], list[str]]:
    found = {}
    absent = []
    for group, names in (
        ("data", DATA),
        ("artifacts", ARTIFACTS),
        ("publish", PUBLISH),
        ("project", ("forecast.json", "uv.lock", "pyproject.toml")),
        ("public", (".",)),
    ):
        if group not in roots:
            continue
        root = roots[group]
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"invalid {group} directory: {root}")
        selected = set(names)
        if group in ("data", "artifacts"):
            selected.update(
                p.name for p in root.iterdir() if p.suffix in (".json", ".parquet")
            )
        for name in sorted(selected):
            path = root / name
            try:
                path.lstat()
            except (FileNotFoundError,):  # noqa: B013
                absent.append(f"{group}/{name}")
                continue
            for file in members(path):
                found[f"{group}/{file.relative_to(root).as_posix()}"] = stamp(file)
    return found, absent


def backup(source: Path, destination: Path) -> None:
    """Read a consistent SQLite generation, with bounded lock contention."""
    stamp(source)
    start = time.monotonic()

    def check_deadline(_status: int, _remaining: int, _total: int) -> None:
        if time.monotonic() - start > 120:
            raise TimeoutError(
                f"SQLite snapshot timed out with {_remaining}/{_total} pages left. Retry during a quieter window."
            )

    with (
        closing(
            sqlite3.connect(
                source.absolute().as_uri() + "?mode=ro", uri=True, timeout=1
            )
        ) as original,
        closing(sqlite3.connect(destination)) as snapshot,
    ):
        # Pin one WAL end mark across steps. In rollback mode, avoid holding
        # a shared lock across the entire copy and blocking the next writer.
        if original.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            original.execute("BEGIN")
            original.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        try:
            original.backup(snapshot, pages=512, progress=check_deadline, sleep=0.05)
        finally:
            original.rollback()
        if snapshot.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"SQLite check failed: {destination.name}")


def git_output(project: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCAL_ENV}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.check_output(  # noqa: S603
        ["git", "-C", str(project), *args],  # noqa: S607
        env=env,
        timeout=60,
        text=True,
    ).strip()


def checkout_revision(project: Path) -> str:
    if (
        Path(git_output(project, "rev-parse", "--show-toplevel")).resolve()
        != project.resolve()
    ):
        raise ValueError("capture requires the checkout root")
    required = ("src/grounded_weather_forecast/cli.py", "pyproject.toml", "uv.lock")
    tracked = git_output(project, "ls-files", "--", *required)
    if set(tracked.splitlines()) != set(required):
        raise ValueError("capture requires the tracked implementation and lock")
    if git_output(
        project,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "src",
        "scripts",
        "uv.lock",
        "pyproject.toml",
    ):
        raise ValueError("capture requires a clean implementation and dependency lock")
    return git_output(project, "rev-parse", "--verify", "HEAD")


def _resolve_roots(
    project: Path, runtime: Path, raw: dict[str, Any], output: Path
) -> tuple[dict[str, Path], dict[str, Path]]:
    roots = {
        "project": project,
        "data": project / raw.get("dataset", {}).get("dir", "data"),
        "artifacts": project / raw.get("artifacts", {}).get("dir", "artifacts"),
        "publish": runtime / "publish",
    }
    public = raw.get("reports", {}).get("publication")
    if public and "archive_dir" in public:
        roots["public"] = project / public["archive_dir"]
    history = project / raw.get("predict", {}).get(
        "history_path", roots["data"] / "predict_history.parquet"
    )
    if history.resolve() != (roots["data"] / "predict_history.parquet").resolve():
        raise ValueError("custom history location requires explicit inventory review")
    sources = {key: project / raw[key]["db_path"] for key in ("station", "forecasts")}
    if any(
        output.is_relative_to(p.resolve())
        for p in (runtime, *roots.values(), *(db.parent for db in sources.values()))
    ):
        raise ValueError("snapshot destination must be outside input roots")
    return roots, sources


def _check_required_and_space(
    output: Path, before: dict[str, Stamp], sources: dict[str, Path]
) -> tuple[int, int]:
    for required in (
        "data/manifest.json",
        "data/predict_history.parquet",
        "project/forecast.json",
        "project/uv.lock",
        "artifacts/active_release.json",
    ):
        if required not in before:
            raise ValueError(f"missing required baseline member: {required}")
    free = shutil.disk_usage(output.parent).free
    wal_bytes = sum(
        wal.stat().st_size
        for db in sources.values()
        if (wal := Path(f"{db}-wal")).is_file()
    )
    total = (
        sum(value[2] for value in before.values())
        + sum(stamp(db)[2] for db in sources.values())
        + wal_bytes
    )
    if free < 2 * total:
        raise ValueError("insufficient room for snapshot and restore")
    return free, total


def capture(project: Path, runtime: Path, output: Path) -> dict[str, Any]:
    if output.is_symlink():
        raise ValueError("linked output directory")
    project = project.resolve(strict=True)
    runtime = runtime.resolve(strict=True)
    output = output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in (".cache", "site", "docs")):
        raise ValueError(
            "private snapshots cannot go in documentation or build directories"
        )
    config = project / "config.toml"
    initial = stamp(config)
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    roots, sources = _resolve_roots(project, runtime, raw, output)
    revision = checkout_revision(project)
    before, absent = inventory(roots)
    free, total = _check_required_and_space(output, before, sources)
    output.mkdir(mode=0o700)
    metadata: dict[str, Any] = {
        "schema": 1,
        "revision": revision,
        "started": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config_sha256": fingerprint(config),
        "missing": absent,
        "free_before": free,
        "estimated_bytes": total,
        "files": {},
    }
    for group, source in sources.items():
        target = output / f"{group}.sqlite"
        backup(source, target)
        metadata["files"][target.name] = {
            "sha256": fingerprint(target),
            "bytes": target.stat().st_size,
        }
    for name, info in before.items():
        group, relative = name.split("/", 1)
        source = roots[group] / relative
        target = output / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if stamp(source) != info:
            raise ValueError(f"source changed before copy: {name}")
        shutil.copy2(source, target, follow_symlinks=False)
        if stamp(source) != info or stamp(target)[2] != info[2]:
            raise ValueError(f"source changed during copy: {name}")
    if (
        (before, absent) != inventory(roots)
        or initial != stamp(config)
        or revision != checkout_revision(project)
    ):
        raise ValueError("source set changed during capture, retry in a new directory")
    for name, info in before.items():
        metadata["files"][name] = {
            "sha256": fingerprint(output / name),
            "bytes": info[2],
            "mtime_ns": info[3],
        }
    metadata["finished"] = datetime.now(UTC).isoformat()
    metadata["members"] = len(metadata["files"])
    metadata["total_bytes"] = sum(
        entry["bytes"] for entry in metadata["files"].values()
    )
    staged = output / "inventory.partial"
    with staged.open("wb") as stream:
        stream.write(
            (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(output / "inventory.json")
    _sync_dir(output)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        metadata = capture(args.project, args.runtime, args.output)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        print("Snapshot incomplete", exc, file=sys.stderr)
        return 3
    print(metadata["revision"], len(metadata["files"]), "files captured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
