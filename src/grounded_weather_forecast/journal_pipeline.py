"""Run an opt-in Lab cycle over a frozen live generation."""

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import polars as pl
from filelock import FileLock, Timeout

from grounded_weather_forecast import lab_catalog as catalog
from grounded_weather_forecast.backtest.access import BacktestStorageError
from grounded_weather_forecast.backtest.inputs import (
    UnusableInputs,
    matrix_inputs,
    minutely_inputs,
)
from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome
from grounded_weather_forecast.backtest.splits import WindowMode
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.matrix import DatasetPaths
from grounded_weather_forecast.delivery_views import views
from grounded_weather_forecast.evaluation import managed_serving_identity
from grounded_weather_forecast.fold_catalog import (
    EmptyProductError,
    Request,
    evaluate_product,
    require_dataset,
)
from grounded_weather_forecast.journal import (
    Event,
    Fact,
    Journal,
    JournalError,
    _sync_directory,
    digest,
    encode,
)
from grounded_weather_forecast.lab_decisions import advance, promote
from grounded_weather_forecast.reports.verification import cohort_quality
from grounded_weather_forecast.serve.dataset_snapshot import (
    LiveDatasetSnapshot,
    load_live_snapshot,
)
from grounded_weather_forecast.serve.selection import (
    _LIVE_EVIDENCE_WINDOW,
    LiveEvidence,
)
from grounded_weather_forecast.storage import dataset_lock


@dataclass(frozen=True)
class Cycle:
    outcomes: dict[str, str]
    evaluations: tuple[str, ...]
    decision: int | None
    activation: int | None


def pin(lab: Journal, config: Config) -> LiveDatasetSnapshot:
    data = load_live_snapshot(config)
    paths = DatasetPaths.in_dir(config.dataset.dir)
    if data.fingerprint == "unknown" or not paths.manifest.is_file():
        raise JournalError("no live dataset generation available")
    with dataset_lock(config.dataset.dir, timeout=3):
        require_dataset(config, data.fingerprint)
        try:
            manifest = json.loads(paths.manifest.read_bytes())
        except (OSError, ValueError) as exc:
            raise JournalError("unreadable dataset manifest") from exc
        members = {
            field.name: catalog.Artifact.read(getattr(paths, field.name))
            for field in fields(paths)
            if field.name != "manifest"
        }
    catalog.generation(lab, manifest, members)
    return data


def _members(lab: Journal, release: Mapping[str, Any]) -> dict[str, catalog.Artifact]:
    members = {}
    for identifier in release["evaluation_ids"]:
        event = lab.get("evaluation/" + identifier)
        if not event or event.data()["source_kind"] != "live":
            raise JournalError("missing calibration evaluation")
        data = event.data()
        if data["product"] == "minutely":
            continue
        if data["product"] not in ("hourly", "daily"):
            raise JournalError("unsupported calibration product")
        stem = f"scores_{data['product']}_live_{digest(identifier.encode())}"
        for role, extension in (("scores", ".parquet"), ("receipt", ".receipt.json")):
            obj = catalog.Artifact(**data[role]).local(lab)
            obj.verify()
            members[stem + extension] = obj
    return members


def _sync(path: Path) -> None:
    if path.is_dir():
        _sync_directory(path)
        return
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _matches(dest: Path, checks: dict[str, str]) -> bool:
    if dest.resolve() != dest or dest.is_symlink():
        raise JournalError("redirected calibration directory")
    if not dest.is_dir():
        return False
    paths = list(dest.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise JournalError("unexpected calibration member")
    return {p.name: catalog.Artifact.read(p).sha256 for p in paths} == checks


def _stage_calibration(
    dest: Path, members: dict[str, catalog.Artifact], checks: dict[str, str]
) -> None:
    with TemporaryDirectory(dir=dest.parent) as temporary:
        staging = Path(temporary) / "payload"
        staging.mkdir(mode=0o700)
        for name, obj in members.items():
            target = staging / name
            shutil.copyfile(obj.path, target)
            _sync(target)
        if not _matches(staging, checks):
            raise JournalError("calibration changed during staging")
        _sync(staging)
        if dest.exists():
            # A failed repair must leave damaged bytes available for inspection.
            dest.rename(dest.with_name(f"{dest.name}.damaged-{uuid4().hex}"))
            _sync(dest.parent)
        staging.rename(dest)
        _sync(dest.parent)


def install_calibration(
    lab: Journal,
    runtime: Journal,
    plan: catalog.Plan,
    *,
    simulated_at: datetime | None = None,
) -> Path:
    """Only receipt a durable, verified set. An identical retry repairs missing bytes."""
    if runtime.station != lab.station or plan.origin != lab.database_id:
        raise JournalError("wrong calibration target")
    runtime.require("runtime")
    lab.require("lab")
    root = runtime.path.parent / "calibration"
    if root.resolve() != root:
        raise JournalError("redirected calibration root")
    root.mkdir(mode=0o700, exist_ok=True)
    _sync(root.parent)
    dest = root / plan.identity
    members = _members(lab, json.loads(plan.payload))
    checks = {name: obj.sha256 for name, obj in members.items()}
    token = "calibration/" + plan.identity
    with FileLock(str(dest) + ".lock", timeout=3):
        previous = runtime.get(token)
        if previous and previous.data() != checks:
            raise JournalError("calibration receipt differs from approved objects")
        if not _matches(dest, checks):
            if dest.exists() and (dest.is_symlink() or not dest.is_dir()):
                raise JournalError("unrecognized calibration destination")
            _stage_calibration(dest, members, checks)
        if not _matches(dest, checks):
            raise JournalError("incomplete calibration")
        # Re-sync an unreceipted directory recovered after a failed publish.
        if not previous:
            for name in checks:
                _sync(dest / name)
        _sync(dest)
        _sync(root)
        if not previous:
            runtime.commit(
                [Fact.json(token, "calibration", "installed", checks)], at=simulated_at
            )
    return dest


def evidence(
    lab: Journal,
    runtime: Journal,
    data: LiveDatasetSnapshot,
    config: Config,
    at: datetime,
) -> LiveEvidence:
    through = runtime.position()
    while catalog.ingest_evidence(lab, runtime) < through:
        pass
    view = views(runtime, through=through, local_only=True)
    station = view.verify(
        "station",
        data.truth_hourly,
        data.truth_minute,
        data.truth_daily,
        timezone=config.station.timezone,
    )
    station = station.filter(
        pl.col("issued_at").is_between(at - _LIVE_EVIDENCE_WINDOW, at)
    )
    pooled = cohort_quality(station, min_rows=1)
    current = cohort_quality(
        station.filter(pl.col("serving_build") == managed_serving_identity()),
        min_rows=1,
    )
    sample = {
        "dataset": data.fingerprint,
        "producer": runtime.database_id,
        "through": through,
        "build": managed_serving_identity(),
        "station": pooled.write_json(),
        "current": current.write_json(),
    }
    lab.commit(
        [Fact.json("quality/" + digest(encode(sample)), "quality", "station", sample)],
        at=at,
    )
    return LiveEvidence(pooled, current)


@dataclass(frozen=True)
class Scope:
    variables: tuple[VariableSpec, ...]
    methods: tuple[str, ...]
    window: WindowMode


class ProductInputError(JournalError):
    """This product's inputs alone are unusable."""


def _inputs(
    data: LiveDatasetSnapshot,
    name: str,
    scope: Scope,
    semantics: Mapping[str, TruthSemantics],
) -> tuple[pl.DataFrame, Request, pl.DataFrame]:
    """Use the same validated matrices, truth clocks and requests as a full run."""
    if name == "minutely":
        minute = minutely_inputs(data.hourly, data.truth_minute, window=scope.window)
        if isinstance(minute, UnusableInputs):
            raise ProductInputError(minute.reason)
        return minute.matrix, minute.request, minute.grid
    daily = name == "daily"
    matrix = data.daily if daily else data.hourly
    request = matrix_inputs(
        matrix,
        scope.variables,
        scope.methods,
        semantics,
        source="live",
        window=scope.window,
        daily=daily,
    )
    if isinstance(request, UnusableInputs):
        raise ProductInputError(request.reason)
    return matrix, request, data.truth_daily if daily else data.truth_hourly


def _one_product(
    lab: Journal,
    parent: str,
    config: Config,
    data: LiveDatasetSnapshot,
    name: str,
    scope: Scope,
    semantics: Mapping[str, TruthSemantics],
) -> tuple[str, str | None, str | None]:
    if name != "minutely" and not scope.variables:
        return "inapplicable", None, None
    try:
        matrix, request, truth = _inputs(data, name, scope, semantics)
        product = evaluate_product(
            lab,
            matrix,
            request,
            config,
            truth=truth,
            parent=parent,
            pinned_dataset=data.fingerprint,
        )
    except (EmptyProductError,) as exc:  # noqa: B013
        outcome: ProductBacktestOutcome = exc.outcome
        return outcome.status, None, str(exc)
    except (ProductInputError,) as exc:  # noqa: B013
        return "failed", None, str(exc)
    except (Timeout, JournalError, BacktestStorageError, OSError, MemoryError):
        # Never downgrade shared storage, integrity or retryable errors.
        raise
    except (
        ValueError,
        RuntimeError,
        ArithmeticError,
        TypeError,
        LookupError,
        pl.exceptions.PolarsError,
    ) as exc:
        return "failed", None, f"{type(exc).__name__}: {exc}"
    return "completed", product.evaluation.evaluation_id, None


def _evaluate(
    lab: Journal,
    parent: str,
    config: Config,
    data: LiveDatasetSnapshot,
    scopes: Mapping[str, Scope],
    semantics: Mapping[str, TruthSemantics],
) -> tuple[dict[str, str], tuple[str, ...]]:
    outcomes = dict.fromkeys(("hourly", "daily", "minutely"), "unrequested")
    completed = []
    for name, scope in scopes.items():
        require_dataset(config, data.fingerprint)
        status, identifier, reason = _one_product(
            lab, parent, config, data, name, scope, semantics
        )
        outcomes[name] = status
        if identifier is not None:
            completed.append(identifier)
        facts = [
            Fact.json(
                parent + "/" + name,
                "products",
                status,
                {
                    "product": name,
                    "parent": parent,
                    "generation": data.fingerprint,
                    "evaluation": identifier,
                    "reason": reason,
                },
            )
        ]
        if reason:
            facts.append(
                Fact.json(
                    parent + "/" + name + "/error",
                    "product-errors",
                    "error",
                    {"product": name, "reason": reason},
                )
            )
        lab.commit(facts)
    return outcomes, tuple(completed)


def _finish_handoff(lab: Journal, runtime: Journal, plan: catalog.Plan) -> int:
    install_calibration(lab, runtime, plan)
    return catalog.transfer(lab, runtime, plan)


def resume_handoff(lab: Journal, runtime: Journal, _config: Config) -> int:
    """Retry only a prepared handoff, or repair the exact same calibration.

    Reads only immutable Lab objects so active calibration repair works even
    after a subsequent dataset rebuild and never nests ``dataset_lock`` with
    ``runtime.lock()``.
    """
    lab.require("lab")
    runtime.require("runtime")
    if lab.station != runtime.station:
        raise JournalError("wrong calibration target")
    with FileLock(str(lab.path) + ".jobs.lock", timeout=3):
        head = lab.head("handoff/" + runtime.database_id)
        decision = lab.head("decisions")
        plan = catalog.approved_plan(lab, datetime.now(UTC))
        prepared_match = (
            head is not None
            and decision is not None
            and head.data()["decision"] == decision.seq
            and head.data()["plan"] == plan.identity
        )
        # Also allow recovering a crash between promote() and handoff commit.
        decision_match = decision is not None and _unprepared_cycle_decision(
            lab, runtime, decision, plan.approval
        )
        if not prepared_match and not decision_match:
            raise JournalError("no matching prepared handoff")
        return _finish_handoff(lab, runtime, plan)


def _unprepared_cycle_decision(
    lab: Journal, runtime: Journal, decision: Event, approval: str
) -> bool:
    """Whether ``decision`` is this Runtime's cycle, stopped before its handoff.

    ``promote()`` and the handoff fact are separate commits, so a crash
    between them leaves a decision with no handoff. Only that decision may be
    resumed without one: its cycle prepared no handoff for any Runtime, and
    the evidence it read was this Runtime's. Matching the approval alone let a
    decision handed off to one Runtime be transferred to another (2026-12-20
    review of #263). When the cycle's evidence cannot be told apart (an
    identical earlier sample), this refuses, and the next cycle recovers.
    """
    parent = decision.fact.token.removeprefix("decision/")
    start = lab.get(parent + "/start")
    if (
        decision.data().get("approval") != approval
        or parent == decision.fact.token
        or start is None
        or lab.get(parent + "/handoff") is not None
    ):
        return False
    producers = [
        event.data()["producer"]
        for event in lab.scan(stream="quality", through=decision.seq)
        if event.seq > start.seq
    ]
    return producers[-1:] == [runtime.database_id]


def _decide(
    lab: Journal,
    runtime: Journal,
    config: Config,
    parent: str,
    data: LiveDatasetSnapshot,
    runs: tuple[str, ...],
    semantics: Mapping[str, TruthSemantics],
    live: LiveEvidence,
    at: datetime,
) -> tuple[int, int | None]:
    def preflight(release: Mapping[str, Any]) -> None:
        _members(lab, release)

    with dataset_lock(config.dataset.dir, timeout=3):
        require_dataset(config, data.fingerprint)
    chosen = promote(
        lab,
        config,
        runs,
        batch=parent,
        cutoff=at,
        matrices={"hourly": data.hourly, "daily": data.daily},
        live=live,
        semantics=semantics,
        scoped=True,
        validate_release=preflight,
    )
    approval_id = chosen.data().get("approval")
    visible = chosen.observed
    if approval_id is not None:
        approval_event = lab.get("approval/" + str(approval_id))
        if approval_event is None:
            raise JournalError("missing committed approval")
        visible = max(
            visible,
            datetime.fromisoformat(approval_event.data()["visible_at"]).astimezone(UTC),
        )
    managed_records = [
        r
        for r in catalog.approvals(lab, visible, simulated_at=visible).records()
        if r.approval_id is not None
    ]
    plan: catalog.Plan | None = None
    if managed_records:
        plan = catalog.approved_plan(lab, visible, simulated_at=visible)
        if approval_id is not None and plan.approval != approval_id:
            raise JournalError("committed approval is not visible for handoff")
        # Commit handoff preparation immediately after promote() so any failure
        # during checkpoint advance or calibration install stays resumable.
        lab.commit(
            [
                Fact.json(
                    parent + "/handoff",
                    "handoff/" + runtime.database_id,
                    "prepared",
                    {
                        "decision": chosen.seq,
                        "plan": plan.identity,
                        "dataset": data.fingerprint,
                    },
                )
            ],
            expected={"decisions": chosen.seq},
        )
    for identifier in runs:
        scores = catalog.evaluation_scores(lab, identifier, compact=True)
        stream = "wealth/" + str(scores["product"][0])
        advance(
            lab,
            config,
            scores,
            batch=identifier,
            expected=lab.heads([stream])[stream],
            at=at,
        )
        del scores
    if plan is None:
        return chosen.seq, None
    return chosen.seq, _finish_handoff(lab, runtime, plan)


def cycle(
    lab: Journal,
    runtime: Journal,
    config: Config,
    scopes: Mapping[str, Scope],
    semantics: Mapping[str, TruthSemantics],
) -> Cycle:
    """Only completed products enter the election. Reports are independent."""
    lab.require("lab")
    runtime.require("runtime")
    if not scopes or lab.station != runtime.station:
        raise JournalError("invalid station or empty scope")
    if not set(scopes) <= {"hourly", "daily", "minutely"}:
        raise JournalError("wrong product request")
    with (
        FileLock(str(lab.path) + ".jobs.lock", timeout=3),
        catalog.run(lab, "backtest") as parent,
    ):
        data = pin(lab, config)
        outcomes, runs = _evaluate(lab, parent, config, data, scopes, semantics)
        if not runs:
            return Cycle(outcomes, (), None, None)
        at = datetime.now(UTC)
        live = evidence(lab, runtime, data, config, at)
        decision, activated = _decide(
            lab, runtime, config, parent, data, runs, semantics, live, at
        )
        return Cycle(outcomes, runs, decision, activated)
