"""Run selection and evidence updates independently of presentation."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.evaluation import code_identity
from grounded_weather_forecast.journal import (
    Event,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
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
from grounded_weather_forecast.serve.approvals import ApprovalSnapshot
from grounded_weather_forecast.serve.evidence import GateVerdict
from grounded_weather_forecast.serve.selection import (
    Selection,
    SliceKey,
    _elect_slices,
    apply_live_gate,
)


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
    choices = apply_live_gate(
        {**inputs.incumbents, **selected},
        inputs.station,
        factor=config.promotion.live_gap_factor,
        min_n=config.promotion.min_live_n,
        candidates=candidates,
        eligible_releases=inputs.eligible,
        diagnostics=verdicts,
        current_build=inputs.current,
    )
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
    if previous := lab.get(token):
        if previous.data()["input"] != source or previous.data()["prior"] != expected:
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
