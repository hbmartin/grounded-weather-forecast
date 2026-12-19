"""Verify a trusted private B0 snapshot in a disposable directory beside it."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_members(snapshot: Path, restored: Path, files: dict[str, Any]) -> None:
    """Copy only manifest entries. Never pass an original writable path to the reader."""
    for name, info in files.items():
        source = snapshot / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or source.resolve(strict=True) != source
            or not source.is_file()
        ):
            raise ValueError(f"invalid snapshot member: {name}")
        target = restored / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(source, target)
        if target.stat().st_size != info["bytes"] or digest(target) != info["sha256"]:
            raise ValueError(f"snapshot verification failed: {name}")
    for role in ("station", "forecasts"):
        uri = (restored / f"{role}.sqlite").as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError(f"SQLite check failed: {role}")


def restore_sources(revision: str, restored: Path) -> None:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("expected a full Git commit ID")
    archive = subprocess.check_output(  # noqa: S603
        ["git", "archive", revision, "src", "uv.lock"],  # noqa: S607
        cwd=ROOT,
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if any(not (member.isfile() or member.isdir()) for member in tar):
            raise ValueError("unsupported source archive member")
        tar.extractall(restored, filter="data")
    locked = digest(restored / "project/uv.lock")
    if digest(restored / "uv.lock") != locked or digest(ROOT / "uv.lock") != locked:
        raise ValueError("restore requires the original dependency lock")


def exercise(restored: Path) -> dict[str, Any]:
    # Resolve imports only after installing the archived source root.
    import polars as pl  # noqa: PLC0415

    from grounded_weather_forecast.backtest.engine import (  # noqa: PLC0415
        BacktestRequest,
        run_backtest,
    )
    from grounded_weather_forecast.config import load_config  # noqa: PLC0415
    from grounded_weather_forecast.contracts import hourly_variable  # noqa: PLC0415
    from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
        scored_history,
    )
    from grounded_weather_forecast.serve.predict import predict  # noqa: PLC0415

    config = load_config(restored / "config.toml")
    config = replace(
        config,
        station=replace(
            config.station, db_path=restored / "station.sqlite", immutable=True
        ),
        forecasts=replace(config.forecasts, db_path=restored / "forecasts.sqlite"),
        dataset=replace(config.dataset, dir=restored / "data"),
        predict=replace(
            config.predict, history_path=restored / "data/predict_history.parquet"
        ),
        artifacts_dir=restored / "artifacts",
        reports_dir=restored / "reports",
        publication_archive=None,
    )
    local = Path("project/forecast.json").read_bytes()
    document = json.loads(local)
    issue = datetime.fromisoformat(document["issued_at"])
    active = json.loads(Path("artifacts/active_release.json").read_bytes())
    if not document["release_ids"] or active["release_ids"] != sorted(
        set(document["release_ids"])
    ):
        raise ValueError("inconsistent local release pointer")
    releases = {p.stem: p for p in Path("artifacts/releases").glob("*.json")}
    for release_id in document["release_ids"]:
        if json.loads(releases[release_id].read_bytes())["release_id"] != release_id:
            raise ValueError("unexpected release reference")
    if predict(config, {}, now=issue).to_json().encode() != local:
        raise ValueError("archived prediction does not reproduce the local output")
    start = issue - timedelta(days=7)
    matched = scored_history(
        config.predict.history_path,
        pl.read_parquet("data/truth_hourly.parquet"),
        timezone=config.station.timezone,
        issued_after=start,
        issued_before=issue,
    )
    request = BacktestRequest(
        variables=(hourly_variable("temp_c"),),
        methods=("equal_weight",),
        holdout_start=start,
    )
    scores = run_backtest(
        pl.read_parquet("data/hourly_matrix_live.parquet"), request, config
    )
    if not matched.height or not scores.height:
        raise ValueError("empty history verification or evaluation")
    return {
        "exact_replay": True,
        "matched": matched.height,
        "holdout_temp_equal_weight": scores.height,
        "issue": issue.isoformat(),
    }


def rehearse(snapshot: Path, settings: bytes) -> dict[str, Any]:
    """Run once in an isolated interpreter. The import path and audit hook are permanent."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from qualification_replay import offline, verify_origins  # noqa: PLC0415

    start = time.monotonic()
    inventory = (snapshot / "inventory.json").read_bytes()
    manifest = json.loads(inventory)
    if manifest["schema"] != 1:
        raise ValueError("unsupported inventory version")
    if (
        not settings
        or hashlib.sha256(settings).hexdigest() != manifest["config_sha256"]
    ):
        raise ValueError("configuration has changed since capture")
    files = manifest["files"]
    size = sum(info["bytes"] for info in files.values())
    if (
        not files
        or manifest.get("members", len(files)) != len(files)
        or manifest.get("total_bytes", size) != size
    ):
        raise ValueError("incomplete snapshot inventory")
    if shutil.disk_usage(snapshot.parent).free < size:
        raise ValueError("insufficient room for isolated restore")
    with tempfile.TemporaryDirectory(
        dir=snapshot.parent, prefix="rehearse-"
    ) as directory:
        restored = Path(directory)
        restore_members(snapshot, restored, manifest["files"])
        restore_sources(manifest["revision"], restored)
        (restored / "config.toml").write_bytes(settings)
        source = restored / "src"
        sys.path.insert(0, str(source))
        os.environ.update(HOME=str(restored), TMPDIR=str(restored))
        sys.addaudithook(offline)
        with contextlib.chdir(restored):
            result = exercise(restored)
            verify_origins(source)
    return {
        "revision": manifest["revision"],
        "files": len(manifest["files"]),
        "inventory_sha256": hashlib.sha256(inventory).hexdigest(),
        "bytes": sum(entry["bytes"] for entry in manifest["files"].values()),
        "quick_checks": 2,
        **result,
        "seconds": round(time.monotonic() - start, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--config-stdin",
        action="store_true",
        required=True,
        help="read the original private configuration bytes from standard input",
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error(
            "use uv run --frozen python -I -B scripts/qualification_restore.py"
        )
    try:
        snapshot = args.snapshot.resolve(strict=True)
        report = args.report
        if any(
            report.resolve().is_relative_to(ROOT / name)
            for name in (".cache", "site", "docs")
        ):
            raise ValueError(
                "private reports cannot go in documentation or build directories"
            )
        if (
            report.resolve().is_relative_to(snapshot)
            or report.exists()
            or report.is_symlink()
        ):
            raise ValueError("choose a new report outside the snapshot")
        if sys.stdin.isatty():
            raise ValueError("redirect the original configuration into standard input")
        result = rehearse(snapshot, sys.stdin.buffer.read())
        with report.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    except (
        OSError,
        LookupError,
        TypeError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as exc:
        print("Restore incomplete", exc, file=sys.stderr)
        return 3
    print("Restore verified", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
