"""Prepare causal forecast inputs outside the numerical calculation."""

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from filelock import FileLock

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    TruthSemantics,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.journal import Event, Journal, JournalError, utc
from grounded_weather_forecast.lab_catalog import Artifact, active_snapshot
from grounded_weather_forecast.serve.assemble import serving_semantics
from grounded_weather_forecast.serve.dataset_snapshot import (
    LiveDatasetSnapshot,
    load_live_snapshot,
)
from grounded_weather_forecast.serve.dressing import ResidualDresser
from grounded_weather_forecast.serve.predict import (
    ReplayInputs,
    _calibration_context,
    build_snapshot,
    issue_policy,
    replay_policy,
)
from grounded_weather_forecast.serve.recalibration import QuantileRecalibrator
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.serve.score_pool import FrozenPool, PoolKey
from grounded_weather_forecast.serve.selection import load_approved_selections

_IDENTITY = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class _CalibrationSource:
    directory: Path
    observed: datetime
    expected_digests: Mapping[str, str]


class _LiveFreezer(Mapping[PoolKey, FrozenPool]):
    """Resolve and freeze calibration pools on demand during a single forecast pass."""

    def __init__(
        self,
        config: Config,
        inputs: ReplayInputs,
        sources: Sequence[_CalibrationSource],
    ) -> None:
        self._config = config
        self._inputs = inputs
        self._sources = tuple(sources)
        self.pools: dict[PoolKey, FrozenPool] = {}
        self.missing: dict[PoolKey, None] = {}

    def __getitem__(self, key: PoolKey) -> FrozenPool:
        if key in self.pools:
            return self.pools[key]
        if key in self.missing:
            raise KeyError(key)
        for source in self._sources:
            pool = _freeze(
                self._config,
                self._inputs,
                key,
                source.directory,
                installed_at=source.observed,
            )
            if pool is not None:
                self.pools[key] = pool
                return pool
        self.missing[key] = None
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
    activation_head: int
    release_activations: tuple[tuple[str, int], ...] = ()

    def evidence(self) -> dict[str, object]:
        def label(key: PoolKey) -> list[object]:
            product, variable, semantics, methods, columns = key
            return [product, variable, semantics, sorted(methods), columns]

        raw_semantics = self.inputs.semantics
        semantics_payload: str | dict[str, str] = (
            raw_semantics.value
            if isinstance(raw_semantics, TruthSemantics)
            else {k: v.value for k, v in sorted(raw_semantics.items())}
        )
        return {
            "activation": self.activation,
            "activation_head": self.activation_head,
            "release_activations": dict(self.release_activations),
            "policy_available": utc(self.inputs.policy_available),
            "inputs_available": utc(self.inputs.inputs_available),
            "dataset": self.inputs.training.fingerprint,
            "semantics": semantics_payload,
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
    config: Config,
    inputs: ReplayInputs,
    key: PoolKey,
    scores: Path,
    *,
    installed_at: datetime | None = None,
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
    available = max(receipts.values())
    if installed_at is not None:
        available = max(available, installed_at)
    return FrozenPool(
        dataset.fingerprint,
        available,
        frame,
        tuple(sorted(receipts)),
        ctx.signature,
    )


def freeze_calibration(
    config: Config,
    inputs: ReplayInputs,
    *,
    scores: Path | None,
    activation: int = 0,
    activation_head: int | None = None,
    release_activations: tuple[tuple[str, int], ...] = (),
    installed_at: datetime | None = None,
) -> PreparedPolicy:
    sources = (
        (_CalibrationSource(scores, installed_at or inputs.policy_available, {}),)
        if scores is not None
        else ()
    )
    freezer = _LiveFreezer(config, inputs, sources)
    replay_policy(config, replace(inputs, pools=freezer))
    return PreparedPolicy(
        replace(inputs, pools=dict(freezer.pools)),
        tuple(freezer.missing),
        activation,
        activation if activation_head is None else activation_head,
        release_activations,
    )


def _verify_calibration_dir(source: _CalibrationSource) -> None:
    scores = source.directory
    if (
        scores.is_symlink()
        or scores.resolve() != scores
        or not scores.is_dir()
        or {p.name: Artifact.read(p).sha256 for p in scores.iterdir()}
        != source.expected_digests
    ):
        raise JournalError("activation calibration changed or unavailable at issue")


def _verified_calibration(
    store: Journal, activation: Event, issue: datetime
) -> _CalibrationSource:
    if not activation.fact.token.startswith("activation/"):
        raise JournalError("activation calibration changed or unavailable at issue")
    identity = activation.fact.token.removeprefix("activation/")
    if not _IDENTITY.fullmatch(identity):
        raise JournalError("activation calibration changed or unavailable at issue")
    receipt = store.get("calibration/" + identity)
    cal_root = store.path.parent / "calibration"
    scores = cal_root / identity
    if (
        not receipt
        or receipt.seq >= activation.seq
        or receipt.observed > issue
        or scores.parent != cal_root
        or not isinstance(receipt.data(), dict)
    ):
        raise JournalError("activation calibration changed or unavailable at issue")
    source = _CalibrationSource(scores, receipt.observed, receipt.data())
    _verify_calibration_dir(source)
    return source


def _resolve_inputs(
    config: Config,
    store: Journal,
    issue: datetime,
    semantics_flag: str,
    *,
    dataset: LiveDatasetSnapshot | None = None,
    simulated_at: datetime | None = None,
) -> tuple[
    ReplayInputs,
    tuple[_CalibrationSource, ...],
    int,
    int,
    tuple[tuple[str, int], ...],
]:
    store.require("runtime")
    through = store.position()
    ledger = active_snapshot(store, issue, through=through, simulated_at=simulated_at)
    semantics = serving_semantics(config, semantics_flag)
    snapshot_data = dataset if dataset is not None else load_live_snapshot(config)
    choices = load_approved_selections(
        config,
        semantics=semantics,
        dataset_id=snapshot_data.fingerprint,
        matrices={"hourly": snapshot_data.hourly, "daily": snapshot_data.daily},
        snapshot=ledger,
    )
    selected = {s.release_id for s in choices.values() if s.release_id is not None}
    # Only compatible selected activations contribute policy availability and
    # calibration directories. Incompatible activations never supply pools.
    records = [r for r in ledger.records() if r.release["release_id"] in selected]
    visible = {r.approval_id: str(r.release["release_id"]) for r in records}
    by_release: dict[str, Event] = {}
    head = 0
    latest_activation = 0
    for event in store.scan(stream="activations", through=through):
        head = event.seq
        if release := visible.get(event.data()["approval"]):
            by_release[release] = event
            latest_activation = event.seq
    available = max((r.visible_at or r.approved_at for r in records), default=issue)
    ordered_activations = sorted(
        by_release.values(), key=lambda event: event.seq, reverse=True
    )
    sources: list[_CalibrationSource] = []
    for activation in ordered_activations:
        source = _verified_calibration(store, activation, issue)
        available = max(available, source.observed)
        sources.append(source)
    inputs = ReplayInputs(
        build_snapshot(config, issue),
        snapshot_data,
        choices,
        semantics,
        available,
        issue,
        {},
        "no compatible activated approval",
    )
    release_activations = tuple(
        (release, by_release[release].seq) for release in sorted(selected)
    )
    return inputs, tuple(sources), latest_activation, head, release_activations


def _run_with_calibration_locks(
    config: Config,
    inputs: ReplayInputs,
    sources: tuple[_CalibrationSource, ...],
    *,
    detached: bool,
) -> tuple[Forecast, dict[PoolKey, FrozenPool], tuple[PoolKey, ...]]:
    with ExitStack() as stack:
        for source in sorted(sources, key=lambda item: str(item.directory)):
            stack.enter_context(FileLock(str(source.directory) + ".lock", timeout=3))
            _verify_calibration_dir(source)
        freezer = _LiveFreezer(config, inputs, sources)
        runner = replay_policy if detached else issue_policy
        forecast = runner(config, replace(inputs, pools=freezer))
        for source in sources:
            _verify_calibration_dir(source)
        return forecast, dict(freezer.pools), tuple(freezer.missing)


def prepare_current(
    config: Config,
    store: Journal,
    issue: datetime,
    semantics_flag: str,
    *,
    dataset: LiveDatasetSnapshot | None = None,
    simulated_at: datetime | None = None,
) -> PreparedPolicy:
    """Use only transferred approvals and local inputs. Never scan Lab releases."""
    inputs, sources, activation, head, release_activations = _resolve_inputs(
        config,
        store,
        issue,
        semantics_flag,
        dataset=dataset,
        simulated_at=simulated_at,
    )
    _, pools, missing = _run_with_calibration_locks(
        config, inputs, sources, detached=True
    )
    return PreparedPolicy(
        replace(inputs, pools=pools),
        missing,
        activation,
        head,
        release_activations,
    )


def issue_current(
    config: Config,
    store: Journal,
    issue: datetime,
    semantics_flag: str,
    *,
    dataset: LiveDatasetSnapshot | None = None,
    simulated_at: datetime | None = None,
) -> tuple[Forecast, PreparedPolicy]:
    """Prepare causal inputs and issue the forecast in a single numerical fit pass."""
    inputs, sources, activation, head, release_activations = _resolve_inputs(
        config,
        store,
        issue,
        semantics_flag,
        dataset=dataset,
        simulated_at=simulated_at,
    )
    forecast, pools, missing = _run_with_calibration_locks(
        config, inputs, sources, detached=False
    )
    policy = PreparedPolicy(
        replace(inputs, pools=pools),
        missing,
        activation,
        head,
        release_activations,
    )
    return forecast, policy
