"""Run selection and evidence updates independently of presentation."""

import base64
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path

import polars as pl

from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.evaluation import code_identity, election_identity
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
        if (
            data["code"] != state.code_version
            or data["config"] != state.config_fingerprint
        ):
            raise JournalError("incompatible statistical checkpoint")
        state.entries = {
            key: EProcessEntry(**entry) for key, entry in data["entries"].items()
        }
    return state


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
    source = digest(scores.write_json().encode())
    if not batch.strip():
        raise JournalError("missing checkpoint batch")
    if previous := lab.get(token):
        if (
            previous.data()["input"] != source
            or previous.data()["prior"] != expected
            or previous.data()["as_of"] != utc(at)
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


def _proposal_facts(
    lab: Journal,
    config: Config,
    proposed: selection.Proposal,
    snapshot: ApprovalSnapshot,
    dataset: str,
    cutoff: datetime,
) -> list[Fact]:
    if not proposed.selections or _selection_payload(
        proposed.selections
    ) == _selection_payload(proposed.carried):
        return []
    release = _make_release(
        config,
        proposed.selections,
        proposed.evidence,
        dataset,
        carried_forward=_carried_forward(proposed.carried, proposed.selections),
        promoted_at=cutoff,
    )
    key = release.release_id
    sequence = snapshot.reserved_sequence + 1
    token = f"{sequence:020d}-{key}"
    visible = max([utc(cutoff), *(utc(v) for v in snapshot.visibility().values())])
    approval = ApprovalEvent(token, key, utc(cutoff), sequence, visible)
    result = []
    if not lab.get("release/" + key):
        result.append(
            Fact.json("release/" + key, "releases", "release", asdict(release))
        )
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


def _sample(frame: pl.DataFrame) -> str:
    output = BytesIO()
    frame.rechunk().write_ipc(output)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _identity(frame: pl.DataFrame) -> str:
    # Bound the memory cost to one 64-bit hash per row plus schema.
    return digest(str(frame.schema).encode() + frame.hash_rows().to_numpy().tobytes())


def _prior_decision(
    lab: Journal, token: str, parameters: Mapping[str, object], verify_at: int | None
) -> Event | None:
    previous = lab.get(token)
    if previous and previous.data()["inputs"] != parameters:
        raise JournalError("reused decision ID with different evidence")
    if verify_at is not None and (previous is None or previous.seq != verify_at):
        raise JournalError("wrong decision position")
    return previous


def promote(
    lab: Journal,
    config: Config,
    runs: tuple[str, ...],
    *,
    batch: str,
    cutoff: datetime,
    matrices: Mapping[str, pl.DataFrame],
    live: selection.LiveEvidence,
    semantics: Mapping[str, TruthSemantics] | None = None,
    scoped: bool = False,
    verify_at: int | None = None,
) -> Event:
    """Publish the decision and optional approval atomically against pinned evidence."""
    lab.require("lab")
    _require_servable_config(config)
    if not batch.strip() or not {"hourly", "daily"} <= matrices.keys():
        raise JournalError("incomplete election inputs")
    parameters = {
        "runs": list(runs),
        "cutoff": utc(cutoff),
        "scoped": scoped,
        "config": config_fingerprint(config),
        "code": code_identity(),
        "semantics": {k: v.value for k, v in (semantics or {}).items()},
        "policy": election_identity(config),
        "matrices": {name: _identity(frame) for name, frame in matrices.items()},
        "cohorts": [_sample(df) for df in live],
    }
    token = "decision/" + batch
    previous = _prior_decision(lab, token, parameters, verify_at)
    if previous and verify_at is None:
        return previous
    files, dataset, products = _verified_inputs(lab, runs, cutoff)
    streams = [
        "approvals",
        "evaluations",
        "verification",
        "decisions",
        "datasets",
        *("wealth/" + p for p in sorted(products)),
    ]
    guards = previous.data()["heads"] if previous else lab.heads(streams)
    through = previous.data()["through"] if previous else lab.position()
    snapshot = approvals(lab, cutoff, current=True, through=through)
    scanned = _load_evidence(
        config, Path("detached"), None, semantics, dataset, frozenset(runs), files
    )
    if {key[0] for key in scanned.slices} != products:
        raise JournalError("no compatible completed scope")
    states = {
        p: checkpoint(config, lab.at(seq) if (seq := guards["wealth/" + p]) else None)
        for p in products
    }
    proposed = selection.propose(
        config,
        scanned,
        dataset,
        snapshot,
        semantics,
        products,
        scoped=scoped,
        checkpoints=states,
        matrices=matrices,
        live=live,
    )
    facts = _proposal_facts(lab, config, proposed, snapshot, dataset, cutoff)
    payload = {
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
    if _verified_inputs(lab, runs, cutoff)[0] != files:
        raise JournalError("changed score object")
    decision = Fact.json(token, "decisions", "decision", payload)
    if previous:
        return _verify_decision(lab, previous, decision, facts)
    return lab.commit(
        [decision, *facts],
        expected=guards,
        at=cutoff,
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
    """Recompute against the original approval prefix and pre-election wealth."""
    lab.require("lab")
    event = lab.at(position)
    data = event.data()
    if event.fact.stream != "decisions" or "inputs" not in data:
        raise JournalError("expected a catalog election")
    spec = data["inputs"]
    generation = lab.get("generation/" + data["dataset"])
    if generation is None or generation.seq > data["through"]:
        raise JournalError("decision lacks a retained dataset")
    matrices = {}
    for role in ("hourly", "daily"):
        item = Artifact(**generation.data()["objects"][role + "_matrix"]).local(lab)
        item.verify()
        matrices[role] = pl.read_parquet(item.path, glob=False)
        item.verify()
    pooled, current = (
        pl.read_ipc(BytesIO(base64.b64decode(raw, validate=True)))
        for raw in spec["cohorts"]
    )
    return promote(
        lab,
        config,
        tuple(spec["runs"]),
        batch=event.fact.token.removeprefix("decision/"),
        cutoff=datetime.fromisoformat(spec["cutoff"]),
        matrices=matrices,
        live=selection.LiveEvidence(pooled, current),
        semantics={k: TruthSemantics(v) for k, v in spec["semantics"].items()} or None,
        scoped=spec["scoped"],
        verify_at=position,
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
