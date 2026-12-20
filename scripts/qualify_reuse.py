"""Measure fold reuse on isolated generated data against independent full fits."""

import argparse
import json
import resource
import sys
import time
from collections import Counter
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
from qualify_baseline import validate_fixture

from grounded_weather_forecast.backtest import engine
from grounded_weather_forecast.blenders.registry import get_factory
from grounded_weather_forecast.config import Config, load_config
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.fold_catalog import evaluate
from grounded_weather_forecast.journal import Journal, JournalError, digest
from grounded_weather_forecast.lab_catalog import Artifact
from grounded_weather_forecast.recovery_drill import _inputs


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
    if scenario == "correction" and not counts.fits:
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


def _run(
    matrix: pl.DataFrame, config: Config, request: engine.BacktestRequest, folder: Path
) -> list[dict[str, Any]]:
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
    results = [_measure(store, frame, request, config, case) for case, frame in cases]
    recovery = folder / "restart"
    recovery.mkdir()
    interrupted = Journal.create(recovery / "lab.sqlite", "lab", "fixture")
    results.append(_measure(interrupted, matrix, request, config, "interrupted"))
    return results


def qualify(pair: Path, output: Path) -> dict[str, Any]:
    pair = pair.resolve(strict=True)
    source = pair / "candidate"
    facts = _inputs(pair)
    validate_fixture(source)
    config_path = source / "config.toml"
    inputs = json.loads((pair / "comparison.json").read_bytes())["inputs"]
    if digest(config_path.read_bytes()) != inputs["config.toml"]:
        raise JournalError("fixture config differs")
    config = load_config(config_path)
    path = "data/hourly_matrix_live.parquet"
    artifact = Artifact.read(source / path)
    if artifact.sha256 != facts["dataset_sha256"][path]:
        raise JournalError("changed fixture matrix")
    matrix = pl.read_parquet(artifact.path, glob=False)
    artifact.verify()
    methods = tuple(dict.fromkeys(row["method_id"] for row in facts["scores"]))
    request = engine.BacktestRequest((hourly_variable("temp_c"),), methods)
    if output.is_symlink() or output.resolve().is_relative_to(pair):
        raise JournalError("use a new directory outside the pair")
    output = output.resolve()
    output.mkdir(mode=0o700)
    with chdir(output):
        trials = [_run(matrix, config, request, Path(str(i))) for i in range(3)]
    result = {
        "build": facts["build"],
        "matrix": artifact.sha256,
        "trials": trials,
        "threads": pl.thread_pool_size(),
    }
    (output / "reuse.json").write_text(json.dumps(result, indent=2) + "\n")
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
