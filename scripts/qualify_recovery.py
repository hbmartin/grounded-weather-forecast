"""Offline release rehearsal on a trusted, generated B1 self-comparison."""

import argparse
import json
import sys
from contextlib import chdir
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
from qualify_baseline import validate_fixture

from grounded_weather_forecast.backtest.engine import BacktestRequest
from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.fold_catalog import evaluate
from grounded_weather_forecast.journal import Journal, JournalError, digest
from grounded_weather_forecast.journal_recovery import Stores, export_dataset
from grounded_weather_forecast.lab_catalog import evaluation_scores
from grounded_weather_forecast.lab_decisions import advance
from grounded_weather_forecast.policy_inputs import prepare_current
from grounded_weather_forecast.recovery_drill import rehearse
from grounded_weather_forecast.serve.predict import replay_policy

ROOT = Path(__file__).resolve().parents[1]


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
        if relative.parent != Path("data"):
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


def qualify(pair: Path, output: Path) -> dict[str, Any]:
    pair = pair.resolve(strict=True)
    if output.is_symlink() or any(
        output.resolve().is_relative_to(ROOT / name)
        for name in ("docs", "site", ".cache")
    ):
        raise JournalError("unsafe output directory")
    output = output.resolve()
    result = rehearse(pair, output)
    facts = json.loads((pair / "candidate/facts.json").read_bytes())
    issue = datetime.fromisoformat(facts["forecast"]["issued_at"])
    stores = Stores.open(output / "restored")
    sandbox = output / "scientific-replay"
    _copy_fixture(pair, sandbox, stores)
    # This standalone command preserves the fixture's relative config identity.
    with chdir(sandbox):
        _recalculate(facts, issue, stores)
        counts = _evaluation(facts, issue, stores)
    complete = result | counts | {"policy_replay": "identical"}
    (output / "qualification.json").write_text(json.dumps(complete, indent=2) + "\n")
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
