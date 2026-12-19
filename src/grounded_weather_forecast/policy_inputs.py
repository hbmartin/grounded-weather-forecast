"""Prepare causal forecast inputs outside the numerical calculation."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    TruthSemantics,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.journal import Journal, JournalError, utc
from grounded_weather_forecast.lab_catalog import Artifact, active_snapshot
from grounded_weather_forecast.serve.assemble import serving_semantics
from grounded_weather_forecast.serve.dataset_snapshot import load_live_snapshot
from grounded_weather_forecast.serve.dressing import ResidualDresser
from grounded_weather_forecast.serve.predict import (
    ReplayInputs,
    _calibration_context,
    build_snapshot,
    replay_policy,
)
from grounded_weather_forecast.serve.recalibration import QuantileRecalibrator
from grounded_weather_forecast.serve.score_pool import FrozenPool, PoolKey
from grounded_weather_forecast.serve.selection import load_approved_selections


class _Queries(Mapping[PoolKey, FrozenPool]):
    """Record the actual fallback and native band queries on a detached first pass."""

    def __init__(self) -> None:
        self.requested: dict[PoolKey, None] = {}

    def __getitem__(self, key: PoolKey) -> FrozenPool:
        self.requested[key] = None
        raise KeyError(key)

    def __len__(self) -> int:
        return 0

    def __iter__(self) -> Iterator[PoolKey]:
        return iter(())


@dataclass(frozen=True)
class PreparedPolicy:
    inputs: ReplayInputs
    missing: tuple[PoolKey, ...]
    activation: int

    def evidence(self) -> dict[str, object]:
        def label(key: PoolKey) -> list[object]:
            product, variable, semantics, methods, columns = key
            return [product, variable, semantics, sorted(methods), columns]

        return {
            "activation": self.activation,
            "policy_available": utc(self.inputs.policy_available),
            "inputs_available": utc(self.inputs.inputs_available),
            "dataset": self.inputs.training.fingerprint,
            "missing": [label(k) for k in self.missing],
            "calibration": [
                {
                    "query": label(k),
                    "digest": p.checksum,
                    "at": utc(p.available_at),
                    "evaluations": p.evaluations,
                }
                for k, p in self.inputs.pools.items()
            ],
        }


def _freeze(
    config: Config, inputs: ReplayInputs, key: PoolKey, scores: Path
) -> FrozenPool | None:
    product, name, semantics, methods, columns = key
    dataset = inputs.training
    daily = product == "daily"
    matrix = dataset.daily if daily else dataset.hourly
    truth = dataset.truth_daily if daily else dataset.truth_hourly
    variable = daily_variable(name) if daily else hourly_variable(name)
    receipts: dict[str, datetime] = {}
    ctx = replace(
        _calibration_context(
            dataset.fingerprint,
            matrix,
            truth,
            inputs.snapshot.issue_time,
            historical=True,
        ),
        sources=receipts,
    )
    collector: ResidualDresser | QuantileRecalibrator
    if "y_pred" in columns:
        collector = ResidualDresser(scores, product, config, ctx)
    else:
        collector = QuantileRecalibrator(
            scores,
            product,
            config,
            config.predict.quantile_recalibration.get(product, "none"),
            ctx,
        )
    frame = collector._collect(variable, TruthSemantics(semantics), methods)  # noqa: SLF001 -- shared eligibility adapter
    if frame is None:
        return None
    if not receipts or tuple(frame.columns) != columns:
        raise JournalError("unqualified calibration result")
    return FrozenPool(
        dataset.fingerprint,
        max(receipts.values()),
        frame,
        tuple(sorted(receipts)),
        ctx.signature,
    )


def freeze_calibration(
    config: Config, inputs: ReplayInputs, *, scores: Path | None, activation: int = 0
) -> PreparedPolicy:
    queries = _Queries()
    replay_policy(config, replace(inputs, pools=queries))
    pools = {}
    missing = []
    for key in queries.requested:
        pool = _freeze(config, inputs, key, scores) if scores else None
        if pool is None:
            missing.append(key)
        else:
            pools[key] = pool
    return PreparedPolicy(replace(inputs, pools=pools), tuple(missing), activation)


def prepare_current(
    config: Config, store: Journal, issue: datetime, semantics_flag: str
) -> PreparedPolicy:
    """Use only transferred approvals and local inputs. Never scan Lab releases."""
    store.require("runtime")
    through = store.position()
    ledger = active_snapshot(store, issue, through=through)
    head = 0
    activation = None
    for event in store.scan(stream="activations", through=through):
        head = event.seq
        visible = ledger.visibility().get(event.data()["approval"])
        if visible is not None and visible <= issue:
            activation = event
    scores = None
    if activation:
        identity = activation.fact.token.removeprefix("activation/")
        receipt = store.get("calibration/" + identity)
        scores = store.path.parent / "calibration" / identity
        if (
            not receipt
            or scores.resolve() != scores
            or {p.name: Artifact.read(p).sha256 for p in scores.iterdir()}
            != receipt.data()
        ):
            raise JournalError("activation calibration changed")
    semantics = serving_semantics(config, semantics_flag)
    dataset = load_live_snapshot(config)
    choices = load_approved_selections(
        config,
        semantics=semantics,
        dataset_id=dataset.fingerprint,
        matrices={"hourly": dataset.hourly, "daily": dataset.daily},
        snapshot=ledger,
    )
    records = ledger.records()
    available = max((r.visible_at or r.approved_at for r in records), default=issue)
    inputs = ReplayInputs(
        build_snapshot(config, issue),
        dataset,
        choices,
        semantics,
        available,
        issue,
        {},
        "no compatible activated approval",
    )
    return freeze_calibration(
        config,
        inputs,
        scores=scores,
        activation=head,
    )
