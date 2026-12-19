"""Run an opt-in Lab cycle over a frozen live generation."""

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from filelock import FileLock

from grounded_weather_forecast import lab_catalog as catalog
from grounded_weather_forecast.backtest.inputs import (
    UnusableInputs,
    matrix_inputs,
    minutely_inputs,
)
from grounded_weather_forecast.backtest.splits import WindowMode
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.matrix import DatasetPaths
from grounded_weather_forecast.delivery_views import views
from grounded_weather_forecast.evaluation import serving_identity
from grounded_weather_forecast.fold_catalog import Request, evaluate_product
from grounded_weather_forecast.journal import (
    Fact,
    Journal,
    JournalError,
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


@dataclass(frozen=True)
class Cycle:
    outcomes: dict[str, str]
    evaluations: tuple[str, ...]
    decision: int | None
    activation: int | None


def pin(lab: Journal, config: Config) -> LiveDatasetSnapshot:
    data = load_live_snapshot(config)
    paths = DatasetPaths.in_dir(config.dataset.dir)
    manifest = json.loads(paths.manifest.read_bytes())
    if data.fingerprint != manifest["fingerprint"]:
        raise JournalError("dataset changed while acquiring input")
    members = {
        field.name: catalog.Artifact.read(getattr(paths, field.name))
        for field in fields(paths)
        if field.name != "manifest"
    }
    catalog.generation(lab, manifest, members)
    return data


def _members(lab: Journal, plan: catalog.Plan) -> dict[str, catalog.Artifact]:
    members = {}
    for identifier in json.loads(plan.payload)["evaluation_ids"]:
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
            members[stem + extension] = catalog.Artifact(**data[role]).local(lab)
    return members


def install_calibration(lab: Journal, runtime: Journal, plan: catalog.Plan) -> Path:
    """Materialize the approved immutable score and receipt pairs before activation."""
    if runtime.station != lab.station or plan.origin != lab.database_id:
        raise JournalError("wrong calibration target")
    runtime.require("runtime")
    lab.require("lab")
    root = runtime.path.parent / "calibration"
    if root.resolve() != root:
        raise JournalError("redirected calibration root")
    root.mkdir(mode=0o700, exist_ok=True)
    dest = root / plan.identity
    members = _members(lab, plan)
    with FileLock(str(dest) + ".lock", timeout=3):
        if not dest.exists():
            with TemporaryDirectory(dir=root) as temporary:
                staging = Path(temporary) / "payload"
                staging.mkdir(mode=0o700)
                for name, obj in members.items():
                    obj.verify()
                    shutil.copyfile(obj.path, staging / name)
                    if catalog.Artifact.read(staging / name).sha256 != obj.sha256:
                        raise JournalError("calibration changed")
                staging.rename(dest)
        checks = {name: obj.sha256 for name, obj in members.items()}
        if (
            dest.resolve() != dest
            or {p.name: catalog.Artifact.read(p).sha256 for p in dest.iterdir()}
            != checks
        ):
            raise JournalError("incomplete calibration")
        runtime.commit(
            [
                Fact.json(
                    "calibration/" + plan.identity, "calibration", "installed", checks
                )
            ]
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
    view = views(runtime, through=through)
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
        station.filter(pl.col("serving_build") == serving_identity()), min_rows=1
    )
    sample = {
        "dataset": data.fingerprint,
        "producer": runtime.database_id,
        "through": through,
        "build": serving_identity(),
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
            raise JournalError(minute.reason)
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
        raise JournalError(request.reason)
    return matrix, request, data.truth_daily if daily else data.truth_hourly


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
        if name != "minutely" and not scope.variables:
            outcomes[name] = "inapplicable"
        else:
            try:
                matrix, request, truth = _inputs(data, name, scope, semantics)
                product = evaluate_product(
                    lab, matrix, request, config, truth=truth, parent=parent
                )
                completed.append(product.evaluation.evaluation_id)
                outcomes[name] = "completed"
            except (ValueError, OSError, pl.exceptions.PolarsError) as exc:
                outcomes[name] = (
                    "pending"
                    if str(exc)
                    in {
                        "no eligible folds",
                        "empty evaluation input",
                        "empty evaluation cannot be published",
                    }
                    else "failed"
                )
                lab.commit(
                    [
                        Fact.json(
                            parent + "/" + name + "/error",
                            "product-errors",
                            "error",
                            {"product": name, "reason": str(exc)},
                        )
                    ]
                )
        lab.commit(
            [
                Fact.json(
                    parent + "/" + name,
                    "products",
                    outcomes[name],
                    {
                        "product": name,
                        "parent": parent,
                        "generation": data.fingerprint,
                        "evaluation": completed[-1]
                        if outcomes[name] == "completed"
                        else None,
                    },
                )
            ]
        )
    return outcomes, tuple(completed)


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
        chosen = promote(
            lab,
            config,
            runs,
            batch=parent,
            cutoff=at,
            matrices={"hourly": data.hourly, "daily": data.daily},
            live=live,
            semantics=semantics,
        )
        for identifier in runs:
            scores = catalog.evaluation_scores(lab, identifier)
            stream = "wealth/" + str(scores["product"][0])
            advance(
                lab,
                config,
                scores,
                batch=identifier,
                expected=lab.heads([stream])[stream],
                at=at,
            )
        activated = None
        if catalog.approvals(lab, at).records():
            plan = catalog.approved_plan(lab, at)
            install_calibration(lab, runtime, plan)
            activated = catalog.transfer(lab, runtime, plan)
        return Cycle(outcomes, runs, chosen.seq, activated)
