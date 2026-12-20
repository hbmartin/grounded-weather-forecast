"""Measure fold reuse on isolated generated data against independent full fits."""

import argparse
import json
import multiprocessing
import os
import resource
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

_THREADS = (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _var in _THREADS:
    os.environ.setdefault(_var, "1")
os.environ.setdefault("TZ", "UTC")

import polars as pl  # noqa: E402
import pyarrow as pa  # noqa: E402
from qualify_baseline import validate_fixture  # noqa: E402

from grounded_weather_forecast.backtest import engine  # noqa: E402
from grounded_weather_forecast.blenders.registry import get_factory  # noqa: E402
from grounded_weather_forecast.config import Config, load_config  # noqa: E402
from grounded_weather_forecast.contracts import hourly_variable  # noqa: E402
from grounded_weather_forecast.fold_catalog import evaluate  # noqa: E402
from grounded_weather_forecast.journal import (  # noqa: E402
    Journal,
    JournalError,
    digest,
)
from grounded_weather_forecast.lab_catalog import Artifact  # noqa: E402
from grounded_weather_forecast.recovery_drill import _inputs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Counters:
    fits: Counter[str]
    hashed: int = 0

    def factory(self, method: str) -> Any:
        counts = self.fits
        create = get_factory(method)

        class Instrumented:
            def __init__(self) -> None:
                self.inner = create()

            def fit(self, training: Any) -> Any:
                counts[method] += 1
                return self.inner.fit(training)

        return Instrumented


def _interrupt(index: int) -> None:
    if index == 1:
        raise InterruptedError("stop after one durable fold")


def _equivalent(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    allocated = ["evaluation_id", "evaluation_created_at"]
    if not actual.drop(allocated).equals(expected.drop(allocated)):
        raise JournalError("score values, case membership or order changed")


def _measure(
    lab: Journal,
    frame: pl.DataFrame,
    request: engine.BacktestRequest,
    config: Config,
    scenario: str,
) -> dict[str, Any]:
    counts = Counters(Counter())
    read = Artifact.read

    def measure(path: Path) -> Artifact:
        result = read(path)
        counts.hashed += result.size
        return result

    started = time.perf_counter()
    with (
        patch.object(engine, "get_factory", counts.factory),
        patch.object(Artifact, "read", side_effect=measure),
    ):
        if scenario == "interrupted":
            try:
                evaluate(lab, frame, request, config, after_fold=_interrupt)
            except (InterruptedError,):  # noqa: B013 -- only our injected stop
                if (
                    lab.head("manifests") is not None
                    or len(list(lab.scan(stream="partitions"))) != 1
                ):
                    raise JournalError("partial work published") from None
            else:
                raise JournalError("interruption failed")
        result = evaluate(lab, frame, request, config)
        # Time the same complete ordered table as the independent fit.
        materialized = result.scores
    elapsed = time.perf_counter() - started
    reference = Counters(Counter())
    started = time.perf_counter()
    with patch.object(engine, "get_factory", reference.factory):
        expected = engine.run_backtest(frame, request, config)
    reference_seconds = time.perf_counter() - started
    _equivalent(materialized, expected)
    if not reference.fits:
        raise JournalError("no reference fits")
    if scenario == "unchanged" and (counts.fits or not result.reused):
        raise JournalError("unchanged work was fitted again")
    if scenario == "append" and (not result.reused or not counts.fits):
        raise JournalError("expected reuse and an updated tail")
    if scenario == "correction" and (
        result.reused != 0 or counts.fits != reference.fits
    ):
        raise JournalError("missed changed truth")
    if scenario == "interrupted" and (
        result.reused != 1 or counts.fits != reference.fits
    ):
        raise JournalError("completed work was repeated after interruption")
    return {
        "scenario": scenario,
        "fits": dict(counts.fits),
        "reference_fits": dict(reference.fits),
        "reused_folds": result.reused,
        "seconds": elapsed,
        "reference_seconds": reference_seconds,
        "hashed_bytes": counts.hashed,
        "matrix_bytes": frame.estimated_size(),
        "rows": materialized.height,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }


def _trial_worker(
    output: Path,
    trial_name: str,
    matrix_path: Path,
    config_path: Path,
    methods: tuple[str, ...],
) -> tuple[list[dict[str, Any]], int]:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    config = load_config(config_path)
    matrix = pl.read_parquet(matrix_path, glob=False)
    request = engine.BacktestRequest((hourly_variable("temp_c"),), methods)
    with chdir(output):
        folder = Path(trial_name)
        folder.mkdir(mode=0o700)
        store = Journal.create(folder / "lab.sqlite", "lab", "fixture")
        partial = matrix.filter(pl.col("issue_time") < pl.col("issue_time").max())
        truth = "t__temp_c__inst"
        first = matrix.filter(pl.col(truth).is_finite())["valid_time"].min()
        corrected = matrix.with_columns(
            pl.when(pl.col("valid_time") == first)
            .then(pl.col(truth) + 1.0)
            .otherwise(pl.col(truth))
            .alias(truth)
        )
        cases = [
            ("cold", partial),
            ("unchanged", partial),
            ("append", matrix),
            ("correction", corrected),
        ]
        results = [
            _measure(store, frame, request, config, case) for case, frame in cases
        ]
        recovery = folder / "restart"
        recovery.mkdir()
        interrupted = Journal.create(recovery / "lab.sqlite", "lab", "fixture")
        results.append(_measure(interrupted, matrix, request, config, "interrupted"))
        return results, pl.thread_pool_size()


def qualify(pair: Path, output: Path) -> dict[str, Any]:
    pair = pair.resolve(strict=True)
    source = pair / "candidate"
    facts = _inputs(pair)
    validate_fixture(source)
    config_path = source / "config.toml"
    inputs = json.loads((pair / "comparison.json").read_bytes())["inputs"]
    if digest(config_path.read_bytes()) != inputs["config.toml"]:
        raise JournalError("fixture config differs")
    path = "data/hourly_matrix_live.parquet"
    artifact = Artifact.read(source / path)
    if artifact.sha256 != facts["dataset_sha256"][path]:
        raise JournalError("changed fixture matrix")
    methods = tuple(dict.fromkeys(row["method_id"] for row in facts["scores"]))
    if (
        output.is_symlink()
        or output.resolve().is_relative_to(pair)
        or any(
            output.resolve().is_relative_to(ROOT / name)
            for name in (".cache", "site", "docs")
        )
    ):
        raise JournalError("use a new directory outside the pair and repo build trees")
    output = output.resolve()
    output.mkdir(mode=0o700)
    # Mount the verified fixture data directory so dataset_fingerprint resolves
    # to the real fixture generation rather than silently falling back to "unknown".
    data_dir = output / "data"
    data_dir.mkdir(mode=0o700)
    for rel, expected_sha in facts["dataset_sha256"].items():
        rel_path = Path("data/manifest.json") if rel == "manifest.json" else Path(rel)
        src_file = source / rel_path
        dst_file = output / rel_path
        shutil.copyfile(src_file, dst_file)
        if digest(dst_file.read_bytes()) != expected_sha:
            raise JournalError("changed fixture dataset member")
    env_threads = {**dict.fromkeys(_THREADS, "1"), "TZ": "UTC"}
    trials: list[list[dict[str, Any]]] = []
    threads = 1
    with patch.dict(os.environ, env_threads):
        for i in range(3):
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as executor:
                trial, threads = executor.submit(
                    _trial_worker,
                    output,
                    str(i),
                    Path(artifact.path),
                    config_path,
                    methods,
                ).result()
            trials.append(trial)
    result = {
        "build": facts["build"],
        "matrix": artifact.sha256,
        "dataset_fingerprint": facts["dataset"]["fingerprint"],
        "trials": trials,
        "threads": threads,
    }
    staged = output / "reuse.partial"
    staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staged.replace(output / "reuse.json")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(qualify(args.pair, args.output), indent=2))
    except (Exception,) as exc:  # noqa: B013 -- preserve failed trial
        print("Incomplete reuse experiment", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
