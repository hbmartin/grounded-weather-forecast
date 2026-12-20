"""Run selection and evidence updates independently of presentation."""

import base64
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import polars as pl

from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.evaluation import (
    ModelRelease,
    code_identity,
    election_identity,
)
from grounded_weather_forecast.journal import (
    Event,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.lab_catalog import Artifact, approvals
from grounded_weather_forecast.reports.eprocess import (
    EProcessEntry,
    EProcessStore,
    evidence_matches,
    promotion_comparison,
)
from grounded_weather_forecast.reports.evidence import quality_rows
from grounded_weather_forecast.reports.leaderboard import (
    bh_adjusted,
    leaderboard,
    union_references,
)
from grounded_weather_forecast.serve import selection
from grounded_weather_forecast.serve.approvals import ApprovalEvent, ApprovalSnapshot
from grounded_weather_forecast.serve.evidence import GateVerdict
from grounded_weather_forecast.serve.selection import (
    Selection,
    SliceKey,
    _carried_forward,
    _elect_slices,
    _load_evidence,
    _make_release,
    _pins,
    _require_servable_config,
    _selection_payload,
    apply_live_gate,
)
from grounded_weather_forecast.storage import FileSignature, regular_signature

_SCORE_CHUNK = 4096
_SCORE_FORMAT = "csv-v1"
_COHORT_FORMAT = "arrow-ipc-v1"

type ReleaseValidator = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True)
class Election:
    dataset: str
    slices: Mapping[SliceKey, pl.DataFrame]
    cutoffs: Mapping[SliceKey, datetime | None]
    approvals: ApprovalSnapshot
    incumbents: Mapping[SliceKey, Selection]
    checkpoints: Mapping[str, EProcessStore]
    station: pl.DataFrame
    current: pl.DataFrame
    eligible: frozenset[str]
    scoped: bool = False


@dataclass(frozen=True)
class Decision:
    choices: dict[SliceKey, Selection]
    undecided: tuple[SliceKey, ...]
    verdicts: tuple[GateVerdict, ...]


def decide(config: Config, inputs: Election) -> Decision:
    """Evaluate the existing policy on detached checkpoints, including scoped scratch bets."""
    for scores in inputs.slices.values():
        if scores.is_empty() or set(scores["source_kind"]) != {"live"}:
            raise JournalError("only live election scores are eligible")
    selected, candidates, undecided = _elect_slices(
        config,
        inputs.slices,
        inputs.dataset,
        inputs.cutoffs,
        inputs.approvals,
        inputs.incumbents,
        scoped=inputs.scoped,
        checkpoints=inputs.checkpoints,
    )
    verdicts: list[GateVerdict] = []
    choices = {**inputs.incumbents, **selected}
    completed = {key[0] for key in inputs.slices}
    pins = _pins(config)
    gated = apply_live_gate(
        {k: v for k, v in choices.items() if k[0] in completed and k[:2] not in pins},
        inputs.station,
        factor=config.promotion.live_gap_factor,
        min_n=config.promotion.min_live_n,
        candidates=candidates,
        eligible_releases=inputs.eligible,
        diagnostics=verdicts,
        current_build=inputs.current,
    )
    choices.update(gated)
    return Decision(choices, tuple(undecided), tuple(verdicts))


def checkpoint(config: Config, previous: Event | None) -> EProcessStore:
    """Construct a detached, explicitly identified state, without opening report files."""
    state = EProcessStore(
        Path("detached"),
        config_fingerprint(config),
        code_identity("grounded_weather_forecast.reports.eprocess"),
        writable=False,
    )
    if previous is not None:
        data = previous.data()
        state.resets = data.get("resets", 0)
        if (
            data["code"] != state.code_version
            or data["config"] != state.config_fingerprint
        ):
            state.resets += 1
            return state
        state.entries = {
            key: EProcessEntry(**entry) for key, entry in data["entries"].items()
        }
    return state


def _score_digest(scores: pl.DataFrame) -> str:
    """Hash the ordered typed board with bounded scratch space, retaining nonfinite values."""
    schema = [(name, str(dtype)) for name, dtype in scores.schema.items()]
    checksum = hashlib.sha256(encode(schema))
    for chunk in scores.iter_slices(n_rows=_SCORE_CHUNK):
        checksum.update(chunk.write_csv(include_header=False).encode())
    return checksum.hexdigest()


def _require_format(data: Mapping[str, Any], expected: str) -> None:
    if data.get("format") != expected or data.get("polars") != pl.__version__:
        raise JournalError(
            f"replay requires the original format {data.get('format')} "
            f"and Polars {data.get('polars')}"
        )


def advance(
    lab: Journal,
    config: Config,
    scores: pl.DataFrame,
    *,
    batch: str,
    expected: int,
    at: datetime,
) -> Event:
    """One ordered board, one cursor and state commit. No rendering dependency."""
    lab.require("lab")
    if (
        not evidence_matches(config, scores)
        or set(scores["source_kind"]) != {"live"}
        or scores["product"].n_unique() != 1
        or scores["evaluation_id"].n_unique() != 1
    ):
        raise JournalError("expected one current live evaluation")
    product = str(scores["product"][0])
    stream = "wealth/" + product
    token = stream + "/" + batch
    source = _score_digest(scores)
    if not batch.strip():
        raise JournalError("missing checkpoint batch")
    if previous := lab.get(token):
        _require_format(previous.data(), _SCORE_FORMAT)
        if (
            previous.data()["input"] != source
            or previous.data()["prior"] != expected
            or previous.data()["as_of"] != utc(at)
            or previous.data()["config"] != config_fingerprint(config)
            or previous.data()["code"]
            != code_identity("grounded_weather_forecast.reports.eprocess")
        ):
            raise JournalError("batch key already committed with different inputs")
        return previous
    prior = lab.head(stream)
    store = checkpoint(config, prior)
    board = bh_adjusted(
        leaderboard(scores, references=union_references(config.promotion))
    )
    comparison = promotion_comparison(
        board,
        scores,
        alpha=config.promotion.alpha,
        promotion=config.promotion,
        store=store,
    )
    sample = quality_rows(scores, board, now=at)
    fact = Fact.json(
        token,
        stream,
        "checkpoint",
        {
            "product": product,
            "evaluation": scores["evaluation_id"][0],
            "input": source,
            "format": _SCORE_FORMAT,
            "polars": pl.__version__,
            "resets": store.resets,
            "config": store.config_fingerprint,
            "code": store.code_version,
            "prior": expected,
            "as_of": utc(at),
            "entries": {key: asdict(value) for key, value in store.entries.items()},
            "comparison": comparison.write_json(),
            "quality": sample.write_json(),
        },
    )
    return lab.commit([fact], expected={stream: expected}, at=at)[0]


def record(
    lab: Journal, decision: Decision, *, evidence: int, policy: str, cutoff: datetime
) -> Event:
    lab.require("lab")
    if evidence > lab.position() or evidence < 0:
        raise JournalError("invalid evidence position")
    payload = {
        "through": evidence,
        "policy": policy,
        "cutoff": utc(cutoff),
        "choices": [
            [
                list(key),
                asdict(value)
                | {
                    "training_cutoff": utc(value.training_cutoff)
                    if value.training_cutoff
                    else None
                },
            ]
            for key, value in sorted(decision.choices.items())
        ],
        "undecided": decision.undecided,
        "verdicts": [asdict(v) for v in decision.verdicts],
    }
    return lab.commit(
        [
            Fact.json(
                "decision/" + digest(encode(payload)), "decisions", "decision", payload
            )
        ]
    )[0]


def render(decision: Event) -> str:
    if decision.fact.kind != "decision":
        raise JournalError("expected a decision record")
    data = decision.data()
    return "\n".join(
        f"{'/'.join(key)} — {choice['method_id']} ({choice['reason']})"
        for key, choice in data["choices"]
    )


def _verified_inputs(
    lab: Journal, runs: tuple[str, ...], cutoff: datetime
) -> tuple[dict[Path, FileSignature], str, frozenset[str]]:
    if not runs or len(set(runs)) != len(runs):
        raise JournalError("missing or duplicate evaluation")
    files = {}
    products = set()
    datasets = set()
    for run_id in runs:
        event = lab.get("evaluation/" + run_id)
        if not event or event.data()["source_kind"] != "live":
            raise JournalError("expected a registered live evaluation")
        data = event.data()
        receipt = Artifact(**data["receipt"]).local(lab)
        receipt.verify()
        recorded = json.loads(Path(receipt.path).read_bytes())
        if utc(datetime.fromisoformat(recorded["published_at"])) > utc(cutoff):
            raise JournalError("future evaluation receipt")
        obj = Artifact(**data["scores"]).local(lab)
        obj.verify()
        path = Path(obj.path)
        signature = regular_signature(path)
        if signature is None:
            raise JournalError("missing score object")
        files[path] = signature
        products.add(data["product"])
        datasets.add(data["dataset"])
    if len(datasets) != 1:
        raise JournalError("mixed evaluation generations")
    return files, datasets.pop(), frozenset(products)


def _candidate(
    config: Config,
    proposed: selection.Proposal,
    snapshot: ApprovalSnapshot,
    dataset: str,
    validate_release: ReleaseValidator | None,
) -> ModelRelease | None:
    records = snapshot.records()
    current = records[0].release if records else None
    candidate = None
    if proposed.selections and _selection_payload(
        proposed.selections
    ) != _selection_payload(proposed.carried):
        candidate = _make_release(
            config,
            proposed.selections,
            proposed.evidence,
            dataset,
            carried_forward=_carried_forward(proposed.carried, proposed.selections),
            promoted_at=snapshot.cutoff,
        )
        if current and current["release_id"] == candidate.release_id:
            candidate = None
    # Preflight a handoff before committing either the election or its approval.
    # An unchanged election still needs the current release's calibration.
    if validate_release is not None:
        if candidate:
            validate_release(asdict(candidate))
        elif current:
            validate_release(current)
    return candidate


def _proposal_facts(
    lab: Journal,
    candidate: ModelRelease | None,
    snapshot: ApprovalSnapshot,
    through: int,
    committed_at: datetime,
) -> list[Fact]:
    if candidate is None:
        return []
    key = candidate.release_id
    sequence = snapshot.reserved_sequence + 1
    token = f"{sequence:020d}-{key}"
    moment = utc(committed_at)
    result = []
    prior = lab.get("release/" + key)
    if prior is not None and prior.seq <= through:
        published = utc(datetime.fromisoformat(prior.data()["promoted_at"]))
    else:
        published = moment
        result.append(
            Fact.json(
                "release/" + key,
                "releases",
                "release",
                asdict(candidate) | {"promoted_at": published},
            )
        )
    visible = max(moment, published, *(utc(v) for v in snapshot.visibility().values()))
    approval = ApprovalEvent(token, key, moment, sequence, visible)
    result.extend(
        [
            Fact.json("approval/" + token, "approvals", "approval", asdict(approval)),
            Fact.json(
                f"sequence/{sequence}",
                "approval-index",
                "sequence",
                {"approval": token},
            ),
        ]
    )
    return result


def _matrices(
    lab: Journal,
    dataset: str,
    through: int,
    supplied: Mapping[str, pl.DataFrame] | None,
) -> tuple[dict[str, pl.DataFrame], dict[str, str]]:
    """Elect from the very objects replay will load, including their schema."""
    generation = lab.get("generation/" + dataset)
    if generation is None or generation.seq > through:
        raise JournalError("decision lacks a retained dataset")
    if supplied is not None and set(supplied) != {"hourly", "daily"}:
        raise JournalError("expected only hourly and daily matrices")
    frames = {}
    identities = {}
    objects = generation.data()["objects"]
    for role in ("hourly", "daily"):
        if (ref := objects.get(role + "_matrix")) is None:
            raise JournalError("missing retained matrix")
        item = Artifact(**ref).local(lab)
        item.verify()
        frame = pl.read_parquet(item.path, glob=False)
        item.verify()
        if supplied is not None and (
            supplied[role].schema != frame.schema or not supplied[role].equals(frame)
        ):
            raise JournalError(
                "matrix differs from retained generation (different evidence)"
            )
        frames[role] = frame
        identities[role] = item.sha256
    return frames, identities


def _sample(frame: pl.DataFrame) -> str:
    output = BytesIO()
    frame.rechunk().write_ipc(output)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _read_cohorts(spec: Mapping[str, Any]) -> selection.LiveEvidence:
    _require_format(spec, _COHORT_FORMAT)
    pooled, current = (
        pl.read_ipc(BytesIO(base64.b64decode(raw, validate=True)))
        for raw in spec["cohorts"]
    )
    return selection.LiveEvidence(pooled, current)


def _cohorts(previous: Event | None, live: selection.LiveEvidence) -> list[str]:
    if previous is None:
        return [_sample(frame) for frame in live]
    spec = previous.data()["inputs"]
    # Replaying deserialized IPC need not produce byte-identical IPC. Compare
    # typed values and keep the original archival bytes in the fact.
    for supplied, original in zip(live, _read_cohorts(spec), strict=True):
        if original.schema != supplied.schema or not original.equals(supplied):
            raise JournalError("reused decision ID with different evidence")
    return spec["cohorts"]


def _decision_payload(
    proposed: selection.Proposal,
    through: int,
    parameters: Mapping[str, object],
    guards: Mapping[str, int],
    dataset: str,
    facts: list[Fact],
) -> dict[str, object]:
    return {
        "through": through,
        "inputs": parameters,
        "heads": guards,
        "dataset": dataset,
        "approval": (json.loads(facts[-1].body)["approval"] if facts else None),
        "choices": [
            [list(key), choice]
            for key, choice in sorted(
                (tuple(k.split(".")), v)
                for k, v in _selection_payload(proposed.selections).items()
            )
        ],
        "verdicts": [asdict(v) for v in proposed.verdicts],
        "undecided": [row._asdict() for row in proposed.undecided],
    }


def promote(
    lab: Journal,
    config: Config,
    runs: tuple[str, ...],
    *,
    batch: str,
    cutoff: datetime,
    matrices: Mapping[str, pl.DataFrame] | None = None,
    live: selection.LiveEvidence,
    semantics: Mapping[str, TruthSemantics] | None = None,
    scoped: bool = True,
    verify_at: int | None = None,
    simulated_at: datetime | None = None,
    validate_release: ReleaseValidator | None = None,
) -> Event:
    """Elect from explicit runs. Only isolated rehearsals can supply a commit clock."""
    lab.require("lab")
    _require_servable_config(config)
    if not batch.strip():
        raise JournalError("missing decision batch")
    if not scoped:
        raise JournalError("explicit evaluations require a scoped election")
    if utc(cutoff) > utc(simulated_at or datetime.now(UTC)):
        raise JournalError("future election cutoff")
    token = "decision/" + batch
    previous = lab.get(token)
    if verify_at is not None and (previous is None or previous.seq != verify_at):
        raise JournalError("wrong decision position")
    files, dataset, products = _verified_inputs(lab, runs, cutoff)
    streams = [
        "releases",
        "approvals",
        "evaluations",
        "verification",
        "decisions",
        "datasets",
        "generations",
    ]
    guards = previous.data()["heads"] if previous else lab.heads(streams)
    through = previous.data()["through"] if previous else lab.position()
    retained, identities = _matrices(lab, dataset, through, matrices)
    parameters = {
        "runs": list(runs),
        "cutoff": utc(cutoff),
        "simulated_at": utc(simulated_at) if simulated_at else None,
        "scoped": scoped,
        "config": config_fingerprint(config),
        "code": code_identity(),
        "semantics": {k: v.value for k, v in (semantics or {}).items()},
        "policy": election_identity(config),
        "matrices": identities,
        "cohorts": _cohorts(previous, live),
        "format": _COHORT_FORMAT,
        "polars": pl.__version__,
    }
    if previous and previous.data()["inputs"] != parameters:
        raise JournalError("reused decision ID with different evidence")
    if previous and verify_at is None:
        return previous
    snapshot = approvals(
        lab, cutoff, current=True, through=through, simulated_at=simulated_at
    )
    scanned = _load_evidence(
        config, Path("detached"), None, semantics, dataset, frozenset(runs), files
    )
    if {key[0] for key in scanned.slices} != products:
        raise JournalError("no compatible completed scope")
    proposed = selection.propose(
        config,
        scanned,
        dataset,
        snapshot,
        semantics,
        products,
        scoped=True,
        matrices=retained,
        live=live,
    )
    candidate = _candidate(config, proposed, snapshot, dataset, validate_release)
    if _verified_inputs(lab, runs, cutoff)[0] != files:
        raise JournalError("changed score object")
    committed_at = previous.observed if previous else simulated_at or datetime.now(UTC)
    facts = _proposal_facts(lab, candidate, snapshot, through, committed_at)
    payload = _decision_payload(proposed, through, parameters, guards, dataset, facts)
    decision = Fact.json(token, "decisions", "decision", payload)
    if previous:
        return _verify_decision(lab, previous, decision, facts)
    return lab.commit(
        [decision, *facts],
        expected=guards,
        at=committed_at,
    )[0]


def _verify_decision(
    lab: Journal, previous: Event, decision: Fact, facts: list[Fact]
) -> Event:
    if decision != previous.fact or any(
        (event := lab.get(fact.token)) is None or event.fact != fact for fact in facts
    ):
        raise JournalError("election replay differs")
    return previous


def replay_decision(lab: Journal, config: Config, position: int) -> Event:
    """Recompute against the original approval prefix, retained inputs and scope."""
    lab.require("lab")
    event = lab.at(position)
    data = event.data()
    if event.fact.stream != "decisions" or "inputs" not in data:
        raise JournalError("expected a catalog election")
    spec = data["inputs"]
    return promote(
        lab,
        config,
        tuple(spec["runs"]),
        batch=event.fact.token.removeprefix("decision/"),
        cutoff=datetime.fromisoformat(spec["cutoff"]),
        live=_read_cohorts(spec),
        semantics={k: TruthSemantics(v) for k, v in spec["semantics"].items()} or None,
        scoped=spec["scoped"],
        verify_at=position,
        simulated_at=datetime.fromisoformat(spec["simulated_at"])
        if spec["simulated_at"]
        else None,
    )


def report(binding: Path) -> str:
    """Read the last committed election without opening the legacy report pipeline."""
    lab = Journal.bound(binding, "lab", "lab")
    event = lab.head("decisions")
    if event is None:
        raise JournalError("no committed decision")
    return f"Lab decision {event.seq} through {event.data()['through']}\n" + render(
        event
    )
