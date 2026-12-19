"""Offline release rehearsal on a trusted, generated B1 self-comparison."""

import argparse
import json
import shutil
import sys
from contextlib import chdir
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
from qualify_baseline import validate_fixture

from grounded_weather_forecast.backtest.engine import BacktestRequest
from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.contracts import TruthSemantics, hourly_variable
from grounded_weather_forecast.fold_catalog import evaluate
from grounded_weather_forecast.journal import Journal, JournalError, digest
from grounded_weather_forecast.lab_decisions import advance
from grounded_weather_forecast.recovery_drill import rehearse
from grounded_weather_forecast.serve.dataset_snapshot import load_live_snapshot
from grounded_weather_forecast.serve.dressing import ResidualDresser
from grounded_weather_forecast.serve.predict import (
    ReplayInputs,
    _calibration_context,
    build_snapshot,
    replay_policy,
)
from grounded_weather_forecast.serve.score_pool import FrozenPool
from grounded_weather_forecast.serve.selection import _selections_from_release

ROOT = Path(__file__).resolve().parents[1]


def _copy_fixture(pair: Path, output: Path) -> None:
    source = pair / "candidate"
    validate_fixture(source)
    manifest = json.loads((pair / "comparison.json").read_bytes())
    facts = json.loads((source / "facts.json").read_bytes())
    output.mkdir(mode=0o700)
    (output / "data/scores").mkdir(parents=True)
    for name in ("station.db", "fx.sqlite", "config.toml"):
        raw = (source / name).read_bytes()
        if digest(raw) != manifest["inputs"][name]:
            raise JournalError(f"changed fixture {name}")
        (output / name).write_bytes(raw)
    for key, checksum in facts["dataset_sha256"].items():
        relative = Path("data/manifest.json") if key == "manifest.json" else Path(key)
        if relative.parent != Path("data"):
            raise JournalError("invalid dataset location")
        raw = (source / relative).read_bytes()
        if digest(raw) != checksum:
            raise JournalError("dataset bytes changed")
        (output / relative).write_bytes(raw)
    for path in (source / "data/scores").glob("scores_*"):
        shutil.copyfile(path, output / "data/scores" / path.name)
    validate_fixture(output)


def _recalculate(
    facts: dict[str, Any], issue: datetime, receipt_time: datetime
) -> None:
    config = load_config(Path("config.toml"))
    training = load_live_snapshot(config)
    snapshot = build_snapshot(config, issue)
    (release,) = [v for v in facts["approvals"].values() if "selections" in v]
    (event,) = [v for v in facts["approvals"].values() if "approval_id" in v]
    choices = _selections_from_release(release)
    if not choices:
        raise JournalError("fixture has no choices")
    eligible = datetime.fromisoformat(event.get("visible_at") or event["approved_at"])
    inputs = ReplayInputs(
        snapshot,
        training,
        choices,
        TruthSemantics.INSTANTANEOUS,
        eligible,
        issue,
        {},
        "no approval",
    )
    preview = replay_policy(config, inputs)
    methods = frozenset(
        p.methods["temp_c"]
        for p in preview.hourly
        if p.values.get("temp_c") is not None and not p.quantiles.get("temp_c")
    )
    context = _calibration_context(
        training.fingerprint,
        training.hourly,
        training.truth_hourly,
        issue,
        historical=True,
    )
    dresser = ResidualDresser(Path("data/scores"), "hourly", config, context)
    pool = dresser._collect(
        hourly_variable("temp_c"), TruthSemantics.INSTANTANEOUS, methods
    )
    if pool is None:
        raise JournalError("missing fixture calibration")
    key = ("hourly", "temp_c", "inst", methods, tuple(pool.columns))
    frozen = FrozenPool(training.fingerprint, receipt_time, pool)
    result = replay_policy(config, replace(inputs, pools={key: frozen}))
    if digest(result.to_json().encode()) != facts["local_sha256"]:
        raise JournalError("policy calculation differs from the local document")


def _evaluation(facts: dict[str, Any], issue: datetime) -> dict[str, int]:
    config = load_config(Path("config.toml"))
    lab = Journal.create(Path("work.sqlite"), "lab", "fixture")
    (scores_file,) = Path("data/scores").glob("scores_*.parquet")
    scores = pl.read_parquet(scores_file)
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
    receipt = datetime.fromisoformat(facts["score_receipts"][0]["published_at"])
    sandbox = output / "scientific-replay"
    _copy_fixture(pair, sandbox)
    # This standalone command preserves the fixture's relative config identity.
    with chdir(sandbox):
        _recalculate(facts, issue, receipt)
        counts = _evaluation(facts, issue)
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
