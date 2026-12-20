"""Compare the scientific and delivery records of two trusted local Git revisions."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/qualification_replay.py"
INPUTS = ("station.db", "fx.sqlite", "config.toml")
THREADS = (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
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
_REQUIRED_CONTRACTS = (
    "src/grounded_weather_forecast/serve/attribution.py",
    "src/grounded_weather_forecast/serve/publications.py",
    "src/grounded_weather_forecast/shadow_artifacts.py",
    "src/grounded_weather_forecast/backtest/score_receipt.py",
)
MISMATCH = 1
INCOMPLETE = 3
UNSUPPORTED = 4


class UnsupportedInputsError(ValueError):
    """Revision needs a different qualification environment."""


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCAL_ENV}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.check_output(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=ROOT,
        env=env,
        timeout=60,
    )


def extract(revision: str, folder: Path) -> str:
    commit = (
        git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode()
        .strip()
    )
    try:
        git("cat-file", "-e", f"{commit}:uv.lock")
    except (subprocess.CalledProcessError,) as exc:  # noqa: B013
        raise UnsupportedInputsError(f"{commit} predates uv.lock") from exc
    folder.mkdir(mode=0o700)
    archive = folder / "source.tar"
    archive.write_bytes(git("archive", "--format=tar", commit, "src", "uv.lock"))
    with tarfile.open(archive) as tar:
        if any(not (m.isfile() or m.isdir()) for m in tar):
            raise ValueError("unsupported source archive member")
        tar.extractall(folder, filter="data")
    if digest(folder / "uv.lock") != digest(ROOT / "uv.lock"):
        raise UnsupportedInputsError(f"{commit} needs its own locked environment")
    for rel in _REQUIRED_CONTRACTS:
        if not (folder / rel).is_file():
            raise UnsupportedInputsError(f"{commit} predates {rel}")
    return commit


def worker(folder: Path, stage: str) -> dict[str, float]:
    """One private interpreter, no inherited deployment environment or project paths."""
    environment = {
        **dict.fromkeys(THREADS, "1"),
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "TZ": "UTC",
        "PATH": os.defpath,
        "LC_ALL": "C",
    }
    started = time.monotonic()
    with (folder / f"{stage}.log").open("xb") as log:
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-I", "-B", str(WORKER), stage],
            cwd=folder,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
    if result.returncode:
        raise ValueError(
            f"{stage} failed with {result.returncode}, see {folder}/{stage}.log"
        )
    metrics = {"seconds": round(time.monotonic() - started, 4)}
    if stage == "replay":
        metrics["peak_rss_bytes"] = int(
            (folder / "peak_rss_bytes").read_text(encoding="utf-8")
        )
    return metrics


def difference(left: Any, right: Any, path: str = "$") -> dict[str, Any] | None:
    """Compare value, type and multiplicity without erasing identities or order."""
    if type(left) is type(right):
        if isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                child = f"{path}.{key}"
                if key not in left or key not in right:
                    return {
                        "path": child,
                        "missing": "reference" if key not in left else "candidate",
                    }
                if diff := difference(left[key], right[key], child):
                    return diff
            return None
        if isinstance(left, list):
            for index, (a, b) in enumerate(zip(left, right, strict=False)):
                if diff := difference(a, b, f"{path}[{index}]"):
                    return diff
            return difference(len(left), len(right), path + ".length")
        if left == right:
            return None
    return {"path": path, "reference": left, "candidate": right}


def check_behavior(facts: dict[str, Any]) -> None:
    modes = facts["modes"]
    if (
        modes["archived"]["sha256"] != facts["local_sha256"]
        or modes["archived"]["calls"]
        or modes["forced"]["calls"] != ["equal_weight"]
        or modes["forced"]["methods"] != ["equal_weight"]
        or modes["no-history"]["calls"] != [None]
        or modes["forced"]["issued_at"] != modes["no-history"]["issued_at"]
        or modes["forced"]["issued_at"] == modes["archived"]["issued_at"]
    ):
        raise ValueError("prediction controls did not exercise the expected paths")
    if [step["rows"] for step in facts["corrections"]] != [1, 2, 2, 3]:
        raise ValueError("unexpected revision sequence")
    if facts["actions"][-1] != ["held_last_good", 0]:
        raise ValueError("unexpected delivery sequence")
    if len(facts["score_receipts"]) != 1 or (
        {row["evaluation_id"] for row in facts["scores"]}
        != {facts["score_receipts"][0]["evaluation_id"]}
    ):
        raise ValueError("wrong score receipt")


_REQUIRED_FACTS = (
    "commands",
    "actions",
    "receipt",
    "scores",
    "dataset",
    "dataset_sha256",
    "active",
    "approvals",
    "forecast",
    "local_sha256",
    "build",
    "attribution",
    "local",
    "station",
    "score_receipts",
    "corrections",
)


def _check_schemas(facts: dict[str, Any]) -> None:
    if any(
        not facts.get("schemas", {}).get(key) for key in ("scores", "station", "local")
    ):
        raise ValueError("incomplete frame schema")
    stored = facts.get("physical_schemas", {})
    if (
        not stored.get("local")
        or not stored.get("scores")
        or not all(stored["scores"].values())
    ):
        raise ValueError("incomplete physical schema")


def _check_sequences(facts: dict[str, Any]) -> None:
    modes = facts.get("modes", {})
    if set(modes) != {"archived", "no-history", "forced"} or any(
        not (
            mode.get("sha256")
            and mode.get("methods")
            and mode.get("issued_at")
            and isinstance(mode.get("calls"), list)
        )
        for mode in modes.values()
    ):
        raise ValueError("incomplete prediction mode replay")
    if len(facts["corrections"]) != 4 or any(
        type(step.get("rows")) is not int
        or not step.get("station")
        or not step.get("schemas")
        or not step.get("physical_schemas", {}).get("local")
        for step in facts["corrections"]
    ):
        raise ValueError("incomplete revision sequence")
    if len(facts["actions"]) != 3 or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or not isinstance(pair[0], str)
        or type(pair[1]) is not int
        for pair in facts["actions"]
    ):
        raise ValueError("incomplete delivery sequence")


def check_complete(facts: dict[str, Any], *, expected: bool = True) -> None:
    for name in _REQUIRED_FACTS:
        if not facts.get(name):
            raise ValueError(f"incomplete comparison, missing {name}")
    if not any("/approvals/" in p for p in facts["approvals"]):
        raise ValueError("missing approval event")
    if not facts["forecast"].get("release_ids") or not facts["forecast"].get("hourly"):
        raise ValueError("fixture did not serve approved values")
    if any(row["source_kind"] != "live" for row in facts["scores"]):
        raise ValueError("fixture used the wrong source kind")
    _check_schemas(facts)
    _check_sequences(facts)
    if any(not receipt.get("evaluation_id") for receipt in facts["score_receipts"]):
        raise ValueError("incomplete score receipt")
    if expected:
        check_behavior(facts)
    keys = (
        "product",
        "method_id",
        "variable",
        "issue_time",
        "valid_time",
        "fold_origin",
    )
    if len({tuple(row[k] for k in keys) for row in facts["scores"]}) != len(
        facts["scores"]
    ):
        raise ValueError("duplicate scored case")


def validate_fixture(folder: Path) -> None:
    """Reject redirected inputs and outputs before either replay can start."""
    if any(
        (folder / name).is_symlink() or not (folder / name).is_file() for name in INPUTS
    ):
        raise ValueError("expected regular qualification inputs")
    config = tomllib.loads((folder / "config.toml").read_text(encoding="utf-8"))
    for section, field, expected in (
        ("station", "db_path", "station.db"),
        ("forecasts", "db_path", "fx.sqlite"),
        ("dataset", "dir", "data"),
        ("reports", "dir", "reports"),
        ("artifacts", "dir", "artifacts"),
        ("predict", "history_path", "data/predict_history.parquet"),
    ):
        table = config.get(section, {})
        if not isinstance(table, dict) or table.get(field, expected) != expected:
            raise ValueError(f"unsafe fixture setting: {section}.{field}")
    reports = config.get("reports", {})
    if not isinstance(reports, dict) or "publication" in reports:
        raise ValueError("fixture cannot configure external publication")


def execute(
    output: Path, reference: str, candidate: str, summary: dict[str, Any]
) -> int:
    runs = summary["runs"] = {}
    for label, rev in (("reference", reference), ("candidate", candidate)):
        runs[label] = {"commit": extract(rev, output / label)}
    first = output / "reference"
    worker(first, "fixtures")
    validate_fixture(first)
    manifest = {name: digest(first / name) for name in INPUTS}
    summary["inputs"] = manifest
    for name in INPUTS:
        shutil.copyfile(first / name, output / "candidate" / name)
    frames = []
    for label, metadata in runs.items():
        folder = output / label
        validate_fixture(folder)
        if any(
            digest(folder / name) != expected for name, expected in manifest.items()
        ):
            raise ValueError(f"{label} inputs changed before replay")
        metadata.update(worker(folder, "replay"))
        if any(
            digest(folder / name) != expected for name, expected in manifest.items()
        ):
            raise ValueError(f"{label} modified a frozen input")
        facts = json.loads((folder / "facts.json").read_bytes())
        check_complete(facts, expected=False)
        metadata["facts_sha256"] = digest(folder / "facts.json")
        metadata["counts"] = {
            key: len(facts[key])
            for key in ("local", "station", "scores", "approvals", "corrections")
        }
        metadata["build"] = facts["build"]
        frames.append(facts)
    summary["differences"] = {
        key: diff
        for key in sorted(frames[0].keys() | frames[1].keys())
        if (
            diff := difference(
                {key: frames[0][key]} if key in frames[0] else {},
                {key: frames[1][key]} if key in frames[1] else {},
            )
        )
    }
    if summary["differences"]:
        return MISMATCH
    check_behavior(frames[0])
    return 0


def qualify(output: Path, reference: str, candidate: str) -> int:
    if output.is_symlink():
        raise ValueError("linked output directory")
    output = output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in (".cache", "site", "docs")):
        raise ValueError("comparison cannot go in documentation or build directories")
    output.mkdir(mode=0o700)
    summary: dict[str, Any] = {
        "schema": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in (
                "polars",
                "pyarrow",
                "numpy",
                "scipy",
                "lightgbm",
                "scoringrules",
            )
        },
        "threads": dict.fromkeys(THREADS, 1),
        "seed": 0,
        "worker_sha256": digest(WORKER),
        "lock_sha256": digest(ROOT / "uv.lock"),
    }
    try:
        code = execute(output, reference, candidate, summary)
    except (UnsupportedInputsError,) as exc:  # noqa: B013
        code = UNSUPPORTED
        summary["error"] = str(exc)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as exc:
        code = INCOMPLETE
        summary["error"] = str(exc)
    summary["result"] = {
        0: "match",
        MISMATCH: "mismatch",
        INCOMPLETE: "incomplete",
        UNSUPPORTED: "unsupported",
    }[code]
    report = output / "comparison.json"
    staged = output / "comparison.partial"
    staged.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staged.replace(report)
    print(summary["result"], report)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        return qualify(args.output, args.reference, args.candidate)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(main())
