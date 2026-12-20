"""Offline release rehearsal on a trusted, generated B1 self-comparison."""

import argparse
import json
import os
import random
import sys
from contextlib import chdir
from datetime import datetime
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

for _var in (
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("TZ", "UTC")
os.environ.setdefault("LC_ALL", "C")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow as pa  # noqa: E402
from qualification_replay import offline  # noqa: E402
from qualify_baseline import validate_fixture  # noqa: E402

from grounded_weather_forecast.backtest.engine import BacktestRequest  # noqa: E402
from grounded_weather_forecast.config import load_config  # noqa: E402
from grounded_weather_forecast.contracts import hourly_variable  # noqa: E402
from grounded_weather_forecast.fold_catalog import evaluate  # noqa: E402
from grounded_weather_forecast.journal import (  # noqa: E402
    Journal,
    JournalError,
    digest,
)
from grounded_weather_forecast.journal_recovery import (  # noqa: E402
    Stores,
    export_dataset,
)
from grounded_weather_forecast.lab_catalog import evaluation_scores  # noqa: E402
from grounded_weather_forecast.lab_decisions import advance  # noqa: E402
from grounded_weather_forecast.policy_inputs import prepare_current  # noqa: E402
from grounded_weather_forecast.recovery_drill import rehearse  # noqa: E402
from grounded_weather_forecast.serve.predict import replay_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAILED_NAME = "qualification.failed.json"
_AUDIT_INSTALLED = False


def _copy_fixture(pair: Path, output: Path, stores: Stores) -> None:
    source = pair / "candidate"
    validate_fixture(source)
    manifest = json.loads((pair / "comparison.json").read_bytes())
    facts = json.loads((source / "facts.json").read_bytes())
    output.mkdir(mode=0o700)
    export_dataset(stores.lab, facts["dataset"]["fingerprint"], output / "data")
    for name in ("station.db", "fx.sqlite", "config.toml"):
        raw = (source / name).read_bytes()
        if digest(raw) != manifest["inputs"][name]:
            raise JournalError(f"changed fixture {name}")
        (output / name).write_bytes(raw)
    for key, checksum in facts["dataset_sha256"].items():
        relative = Path("data/manifest.json") if key == "manifest.json" else Path(key)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parent != Path("data")
        ):
            raise JournalError("invalid dataset location")
        raw = (output / relative).read_bytes()
        if digest(raw) != checksum:
            raise JournalError("dataset bytes changed")
    validate_fixture(output)


def _recalculate(facts: dict[str, Any], issue: datetime, stores: Stores) -> None:
    config = load_config(Path("config.toml"))
    prepared = prepare_current(config, stores.runtime, issue, "auto")
    if (
        not prepared.activation
        or not prepared.inputs.selections
        or not prepared.inputs.pools
    ):
        raise JournalError("missing restored policy or calibration")
    result = replay_policy(config, prepared.inputs)
    if digest(result.to_json().encode()) != facts["local_sha256"]:
        raise JournalError("policy calculation differs from the local document")


def _evaluation(
    facts: dict[str, Any], issue: datetime, stores: Stores
) -> dict[str, int]:
    config = load_config(Path("config.toml"))
    lab = Journal.create(Path("work.sqlite"), "lab", "fixture")
    scores = evaluation_scores(stores.lab, facts["scores"][0]["evaluation_id"])
    schema = [[name, repr(dtype)] for name, dtype in scores.schema.items()]
    if schema != facts["schemas"]["scores"]:
        raise JournalError("score schema differs from the comparison")
    if json.loads(json.dumps(scores.to_dicts(), default=str)) != facts["scores"]:
        raise JournalError("score rows differ from the comparison")
    event = advance(lab, config, scores, batch="baseline", expected=0, at=issue)
    if advance(lab, config, scores, batch="baseline", expected=0, at=issue) != event:
        raise JournalError("duplicate statistical advance")
    matrix = pl.read_parquet("data/hourly_matrix_live.parquet")
    methods = tuple(scores["method_id"].unique(maintain_order=True))
    request = BacktestRequest((hourly_variable("temp_c"),), methods)
    first = evaluate(lab, matrix, request, config)
    second = evaluate(lab, matrix, request, config)
    for run in (first, second):
        columns = ["evaluation_id", "evaluation_created_at"]
        if not run.scores.drop(columns).equals(scores.drop(columns)):
            raise JournalError("resumed score values differ")
    manifest = lab.get("manifest/" + second.evaluation.evaluation_id)
    if not manifest or first.reused or second.reused != len(manifest.data()["work"]):
        raise JournalError("unexpected work reuse")
    return {"scores": scores.height, "folds_reused": second.reused}


def _install_offline_guard() -> None:
    global _AUDIT_INSTALLED  # noqa: PLW0603
    if not _AUDIT_INSTALLED:
        sys.addaudithook(offline)
        _AUDIT_INSTALLED = True


def qualify(pair: Path, output: Path) -> dict[str, Any]:
    pair = pair.resolve(strict=True)
    if output.is_symlink() or any(
        output.resolve().is_relative_to(ROOT / name)
        for name in ("docs", "site", ".cache")
    ):
        raise JournalError("unsafe output directory")
    output = output.resolve()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    random.seed(0)
    np.random.seed(0)  # noqa: NPY002 -- match B1 deterministic replay seed
    _install_offline_guard()
    result = rehearse(pair, output)
    facts = json.loads((pair / "candidate/facts.json").read_bytes())
    issue = datetime.fromisoformat(facts["forecast"]["issued_at"])
    stores = Stores.open(output / "restored")
    sandbox = output / "scientific-replay"
    try:
        _copy_fixture(pair, sandbox, stores)
        # This standalone command preserves the fixture's relative config identity.
        with chdir(sandbox):
            _recalculate(facts, issue, stores)
            counts = _evaluation(facts, issue, stores)
    except (Exception,) as exc:  # noqa: B013 -- mark incomplete rehearsal on disk
        # Only a completed exercise writes qualification.json, so a check for
        # that file can never pass a failed replay (2026-12-20 review of #263).
        failed = output / "qualification.partial"
        failed.write_text(
            json.dumps(
                result | {"policy_replay": "failed", "error": str(exc)}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        failed.replace(output / FAILED_NAME)
        raise
    complete = result | counts | {"policy_replay": "identical"}
    staged = output / "qualification.partial"
    staged.write_text(json.dumps(complete, indent=2) + "\n", encoding="utf-8")
    staged.replace(output / "qualification.json")
    return complete


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = qualify(args.pair, args.output)
    except (Exception,) as exc:  # noqa: B013 -- report failure without enabling a switch
        print("Incomplete rehearsal", exc, file=sys.stderr)
        return 3
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
