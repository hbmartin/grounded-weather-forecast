"""Rehearse the two candidate writers against a B1 self-comparison, entirely offline."""

import json
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from grounded_weather_forecast.dataset.matrix import DatasetPaths
from grounded_weather_forecast.delivery import deliver, dispatch
from grounded_weather_forecast.delivery_views import views
from grounded_weather_forecast.evaluation import serving_identity
from grounded_weather_forecast.journal import (
    ConflictError,
    Journal,
    JournalError,
    digest,
    encode,
)
from grounded_weather_forecast.journal_pipeline import install_calibration
from grounded_weather_forecast.journal_recovery import Stores, _write_bytes_exclusive
from grounded_weather_forecast.lab_catalog import (
    Artifact,
    Evaluation,
    approved_plan,
    generation,
    import_approvals,
    ingest_evidence,
    run,
    transfer,
)
from grounded_weather_forecast.serve.history import load_history, read_station_history
from grounded_weather_forecast.serve.schema import Forecast


def _inputs(pair: Path) -> dict[str, Any]:
    comparison = json.loads((pair / "comparison.json").read_bytes())
    if comparison["result"] != "match" or comparison["differences"]:
        raise JournalError("a successful B1 self-comparison is required")
    runs = comparison["runs"]
    for field in ("commit", "build", "facts_sha256"):
        if runs["reference"][field] != runs["candidate"][field]:
            raise JournalError("different baselines")
    candidate_raw = b""
    for side in ("reference", "candidate"):
        raw = (pair / side / "facts.json").read_bytes()
        if digest(raw) != runs[side]["facts_sha256"]:
            raise JournalError("changed comparison evidence")
        if side == "candidate":
            candidate_raw = raw
    facts = json.loads(candidate_raw)
    if facts["build"] != serving_identity():
        raise JournalError("replay this build before recovery")
    return facts


def _catalog(
    lab: Journal, source: Path, facts: dict[str, Any], issue: datetime
) -> None:
    paths = DatasetPaths.in_dir(source / "data")
    generation(
        lab,
        facts["dataset"],
        {
            field.name: Artifact.read(getattr(paths, field.name))
            for field in fields(paths)
            if field.name != "manifest"
        },
    )
    release_dir = source / "artifacts/releases"
    actual = {
        p.relative_to(source).as_posix(): json.loads(p.read_bytes())
        for p in release_dir.rglob("*.json")
    }
    if actual != facts["approvals"]:
        raise JournalError("release records changed")
    import_approvals(lab, release_dir)
    plan = approved_plan(lab, issue, simulated_at=issue)
    if json.loads(plan.payload)["release_id"] not in facts["forecast"]["release_ids"]:
        raise JournalError("unexpected release")
    score_files = sorted((source / "data/scores").glob("scores_*.parquet"))
    receipts = [
        json.loads(scores.with_suffix(".receipt.json").read_bytes())
        for scores in score_files
    ]
    if not score_files or receipts != facts["score_receipts"]:
        raise JournalError("wrong score receipt")
    by_evaluation = {row["evaluation_id"]: row for row in facts["scores"]}
    for scores, receipt_data in zip(score_files, receipts, strict=True):
        receipt = scores.with_suffix(".receipt.json")
        row = by_evaluation.get(receipt_data["evaluation_id"])
        if row is None:
            raise JournalError("missing scored evaluation")
        evaluation = Evaluation(
            row["evaluation_id"],
            row["dataset_fingerprint"],
            row["product"],
            row["source_kind"],
            {"window": row["window"], "code": row["code_version"]},
            Artifact.read(scores),
            Artifact.read(receipt),
        )
        evaluation.register(lab)


def _deliver(
    runtime: Journal, doc: Forecast, issue: datetime, facts: dict[str, Any]
) -> None:
    outcome = deliver(runtime, "original", doc, mode="publish", now=issue)
    position = runtime.position()
    deliver(runtime, "original", doc, mode="publish", now=issue)
    if outcome != "confirmed" or runtime.position() != position:
        raise JournalError("delivery retry changed the journal")
    held = deliver(
        runtime,
        "held",
        replace(doc, status="degraded", status_reason="offline test"),
        mode="publish",
        now=issue,
    )
    if held != "held":
        raise JournalError("last good forecast was not held")
    receipt = facts["receipt"]
    count = 0

    def offline(raw: bytes, request: str) -> dict[str, Any]:
        nonlocal count
        count += 1
        if digest(raw) != facts["local_sha256"] or request != "original":
            raise JournalError("unexpected dispatch")
        return receipt

    for _ in range(2):
        dispatch(runtime, "original", receipt["remote"], receipt["branch"], offline)
    if count != 1:
        raise JournalError("duplicate dispatch")


def _verify(
    runtime: Journal, lab: Journal, issue: datetime, facts: dict[str, Any]
) -> None:
    activation = runtime.head("activations")
    calibration = runtime.head("calibration")
    if (
        not activation
        or not calibration
        or activation.observed != issue
        or calibration.observed != issue
        or not activation.data()["simulated"]
    ):
        raise JournalError("unexpected rehearsal clock")
    evidence = views(runtime)
    history = runtime.path.parent / "data/predict_history.parquet"
    if (
        digest(evidence.replay(issue)) != facts["local_sha256"]
        or len(evidence.public) != 1
        or digest(next(iter(evidence.public.values())))
        != facts["receipt"]["forecast_sha256"]
    ):
        raise JournalError("restored documents differ")
    for key, frame, read in (
        ("local", evidence.local, load_history),
        ("station", evidence.station, read_station_history),
    ):
        restored = read(history)
        if (
            [[name, repr(dtype)] for name, dtype in frame.schema.items()]
            != facts["schemas"][key]
            or json.loads(json.dumps(frame.to_dicts(), default=str)) != facts[key]
            or frame.schema != restored.schema
            or not frame.equals(restored)
        ):
            raise JournalError(f"restored {key} view differs")
    returned = list(lab.scan(stream="verification"))
    if {e.data()["view"] for e in returned} != {"local", "public"} or len(
        returned
    ) != 2:
        raise JournalError("incomplete returned evidence")
    for event in lab.scan(stream="evaluations"):
        for name in ("scores", "receipt"):
            Artifact(**event.data()[name]).local(lab).verify()


def rehearse(pair: Path, output: Path) -> dict[str, Any]:
    """Require a new private root. Never execute a publisher or install a launcher."""
    pair = pair.resolve(strict=True)
    if output.is_symlink() or output.resolve().is_relative_to(pair):
        raise JournalError("use a new sibling of the comparison")
    facts = _inputs(pair)
    source = pair / "candidate"
    original = (source / "forecast.json").read_bytes()
    doc = Forecast.from_json(original.decode())
    if digest(original) != facts["local_sha256"] or doc.to_json().encode() != original:
        raise JournalError("invalid local fixture bytes")
    issue = datetime.fromisoformat(doc.issued_at)
    output.mkdir(mode=0o700)
    live = output / "candidate"
    restored = output / "restored"
    stores = Stores.create(live, "fixture")
    runtime, lab = stores.runtime, stores.lab
    with run(lab, "qualify"):
        _catalog(lab, source, facts, issue)
        plan = approved_plan(lab, issue, simulated_at=issue)
        install_calibration(lab, runtime, plan, simulated_at=issue)
        transfer(lab, runtime, plan, simulated_at=issue)
        _deliver(runtime, doc, issue, facts)
        while ingest_evidence(lab, runtime) < runtime.position():
            pass
    _verify(runtime, lab, issue, facts)
    stores.backup(output / "snapshot")
    Stores.restore(output / "snapshot", restored)
    reopened = Stores.open(restored)
    recovered, catalog = reopened.runtime, reopened.lab
    try:
        replace(runtime, path=recovered.path).position()
    except (ConflictError,):  # noqa: B013
        pass
    else:
        raise JournalError("restored runtime did not fence old generation")
    if approved_plan(catalog, issue, simulated_at=issue) != plan:
        raise JournalError("restored approval differs")
    before = catalog.position()
    transfer(catalog, recovered, plan, simulated_at=issue)
    ingest_evidence(catalog, recovered)
    if before != catalog.position() or recovered.position() != runtime.position():
        raise JournalError("recovery changed committed evidence")
    _verify(recovered, catalog, issue, facts)
    result = {
        "drill": "passed",
        "release": "hold",
        "simulated_at": issue.isoformat(),
        "runtime": recovered.verify(),
        "lab": catalog.verify(),
        "local_sha256": facts["local_sha256"],
        "public_sha256": facts["receipt"]["forecast_sha256"],
        "station_rows": len(facts["station"]),
        "build": facts["build"],
        "requires": [
            "legacy reconciliation",
            "shadow window",
            "maintenance and rollback",
            "historical parity",
            "release owner decision",
        ],
    }
    _write_bytes_exclusive(output / "result.json", encode(result) + b"\n")
    return result
