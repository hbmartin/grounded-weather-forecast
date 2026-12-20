"""Method selection: which blender serves which (product, variable, lead bucket).

The backtest leaderboard is the only thing allowed to declare winners, so
selection reads the persisted scores rather than re-deciding anything. Config
pins override, and any slice with no evidence falls back to a named default —
never to silence.
"""

import logging
import math
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple, cast

import polars as pl

from grounded_weather_forecast.blenders.orographic import OROGRAPHIC_METHOD_ID
from grounded_weather_forecast.blenders.registry import (
    available_methods,
    supports_product,
)
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    DAILY_VARIABLES,
    HOURLY_VARIABLES,
    MINUTELY_REFERENCES,
    RAIN_VARIABLES,
    Product,
    TruthSemantics,
    daily_variable,
    hourly_variable,
    is_probability,
)
from grounded_weather_forecast.dataset.signatures import (
    product_signatures as _product_signatures,
)
from grounded_weather_forecast.evaluation import (
    ModelRelease,
    code_identity,
    config_fingerprint,
    dataset_fingerprint,
    serving_identity,
)
from grounded_weather_forecast.leads import (
    DAILY_BUCKET_LABELS,
    HOURLY_BUCKET_LABELS,
    MINUTELY_BUCKET_LABELS,
)
from grounded_weather_forecast.metrics.selection_loss import (
    metric_label,
    selection_metric,
)
from grounded_weather_forecast.reports.eprocess import (
    EProcessStore,
    product_eprocess_store,
)
from grounded_weather_forecast.reports.leaderboard import (
    _DAILY_GATE_POOL,
    InvalidScoreBoardError,
    eligible_board_rows,
    gate_references,
    leaderboard,
    pooled_daily_scores,
    slice_winners,
    union_references,
)
from grounded_weather_forecast.reports.winner_curse import should_retain_incumbent
from grounded_weather_forecast.selection_decisions import (
    ELIGIBILITY,
    EXCLUSION_REASON,
    POOLED_SCOPE,
    REFERENCE_OVERFLOW,
    argmin_selected,
    decision_gate,
)
from grounded_weather_forecast.serve.approvals import (
    ApprovalDisposition,
    ApprovalSnapshot,
    ApprovedRelease,
    aware_timestamp,
    publish_approval,
    read_approval_snapshot,
)
from grounded_weather_forecast.serve.diagnostics import (
    FitFailure,
    describe_fit_failures,
)
from grounded_weather_forecast.serve.evidence import (
    EvaluationContext,
    EvidenceSummary,
    GateVerdict,
    PromotionEvidenceError,
    UnservableConfigError,
    ValidatedContexts,
)
from grounded_weather_forecast.serve.provenance import (
    PromotionProvenance as PromotionProvenance,  # noqa: PLC0414 -- preserve compatibility export
)
from grounded_weather_forecast.serve.provenance import (
    contexts_by_evaluation_id as _contexts_by_evaluation_id,
)
from grounded_weather_forecast.serve.provenance import (
    evaluation_compatibility as _evaluation_compatibility,
)
from grounded_weather_forecast.serve.provenance import (
    evaluation_id,
)
from grounded_weather_forecast.serve.provenance import (
    selection_code_version as _release_selection_code_version,
)
from grounded_weather_forecast.serve.provenance import (
    selection_dataset_fingerprint as _release_selection_dataset_fingerprint,
)
from grounded_weather_forecast.serve.provenance import (
    selection_truth_semantics as _release_selection_truth_semantics,
)
from grounded_weather_forecast.storage import FileSignature, locked_path

from grounded_weather_forecast.serve.score_scan import (  # isort: skip
    ScoreIdentity,
    ScoreScanResult,
    compatible_slices,
    live_identity_sets as _live_identity_sets,
)

FALLBACK_METHOD = "equal_weight"
# What a slice without release evidence serves (ADR 0005, degraded mode). The
# fit-free provider mean is not in the station frame — the console offsets
# (about +26 hPa pressure, +3 m/s wind) went straight to readers — so degraded
# rows refit bias-only grounding on the as-of training slice instead.
# Precipitation keeps provider means: its wet-evidence guard owns that policy.
DEGRADED_METHOD = "grounded_equal_weight"
# Rain amounts scale the provider mean by an orographic factor shrunk toward a
# measured prior (blenders/orographic.py); PoP keeps the fit-free mean.
RAIN_AMOUNT_METHOD = "orographic_equal_weight"
RAIN_AMOUNT_VARIABLES: frozenset[str] = frozenset({"precip_mm", "precip_sum_mm"})
DEGRADED_METHODS: frozenset[str] = frozenset({DEGRADED_METHOD, RAIN_AMOUNT_METHOD})
_LIVE_KEY = ("product", "variable", "lead_bucket", "method_id")
_LOGGER = logging.getLogger(__name__)
# (product, variable, reason) this process has already logged.
_WARNED_PINS: set[tuple[str, str, str]] = set()
# How long a served row may still testify. A module constant rather than a
# config field on purpose: a new field changes `repr(config)`, hence
# `config_fingerprint`, which would invalidate every score and release once.
# The window also gives the gate hysteresis — a demoted method eventually ages
# out of its own bad evidence and gets another hearing.
_LIVE_EVIDENCE_WINDOW = timedelta(days=14)


@dataclass(frozen=True, slots=True)
class Selection:
    """The chosen method for one slice, and why.

    ``reason`` is display text. Anything that changes behaviour reads the
    flags instead: a reworded message must never silently turn a pinned
    method into a degradable one.
    """

    method_id: str
    reason: str
    n: int = 0
    mae: float | None = None
    evaluation_id: str | None = None
    dataset_fingerprint: str | None = None
    release_id: str | None = None
    code_version: str | None = None
    # Appended to preserve the positional meaning of all fields that existed
    # before behaviour flags were introduced.
    pinned: bool = False
    degraded: bool = False
    truth_semantics: str | None = None
    # True when the winner-curse guard kept the previous release's method
    # over a statistically indistinguishable new argmin. Appended last —
    # field order is a compatibility contract.
    retained: bool = False
    training_cutoff: datetime | None = None
    legacy_context_missing: bool = False
    # Backtest selection loss: Brier for a probability target, else MAE.
    loss: float | None = None


@dataclass(slots=True)
class _PromotionTelemetry:
    provenance: PromotionProvenance | None = None
    verdicts: tuple[GateVerdict, ...] = ()


type SelectionMap = Mapping[tuple[str, str, str], Selection]
type SliceKey = tuple[str, str, str]
type LiveKey = tuple[str, str, str, str]
type EligibleReleases = Mapping[LiveKey, frozenset[str]]


@dataclass(frozen=True, slots=True)
class PromotionResult:
    selections: SelectionMap
    release_id: str | None = None
    created: bool = False
    approval_id: str | None = None
    approval_changed: bool = False
    disposition: ApprovalDisposition = "none"
    gate_verdicts: tuple[GateVerdict, ...] = ()
    provenance: PromotionProvenance | None = None
    # Slices in scope the current policy decided nothing for, and why.
    # ``undecided_labels`` renders them, with what serves each, against the
    # approvals current when they are printed.
    undecided: tuple["UndecidedSlice", ...] = ()


@dataclass(frozen=True, slots=True)
class _ApprovedChoice:
    selection: Selection
    context: Mapping[str, object] | None


def load_approved_selections(
    config: Config,
    *,
    as_of: datetime | None = None,
    semantics: Mapping[str, TruthSemantics] | None = None,
    matrices: Mapping[str, pl.DataFrame] | None = None,
    dataset_id: str | None = None,
    snapshot: ApprovalSnapshot | None = None,
) -> SelectionMap:
    """Read approved choices; current serving never elects or writes a release."""
    if as_of is not None:
        return _release_as_of(config, as_of, semantics) or {}
    return {
        key: choice.selection
        for key, choice in _approved_choices(
            config, semantics, dataset_id, matrices, snapshot=snapshot
        ).items()
    }


def _approved_choice_compatible(
    key: SliceKey,
    selected: Selection,
    context: Mapping[str, object] | None,
    signatures: Mapping[str, tuple[frozenset[str], tuple[str, ...]]],
    dataset: str,
    code: str,
    semantics: Mapping[str, TruthSemantics] | None,
) -> bool:
    expected = (
        (semantics or {}).get(key[1], TruthSemantics.INSTANTANEOUS)
        if key[0] == "hourly"
        else TruthSemantics.INSTANTANEOUS
    )
    if selected.code_version != code or selected.truth_semantics != expected.value:
        return False
    signature = signatures.get(key[0])
    compatibility = _evaluation_compatibility(context, key[1])
    if context is None:
        return selected.dataset_fingerprint == dataset
    if signature is not None:
        return (
            compatibility is not None
            and (compatibility[1], compatibility[3]) == signature
        )
    # Legacy ledgers can still justify the identical dataset. Without a current
    # matrix signature they cannot authorize a different dataset.
    return selected.dataset_fingerprint == dataset


def _approved_context_matches(
    context: Mapping[str, object] | None,
    selected: Selection,
    key: SliceKey,
    configuration: object,
    code: str,
) -> bool:
    if context is None:
        return True
    semantic_map = context.get("semantics")
    return (
        context.get("config_fingerprint") == configuration
        and context.get("code_version") == code
        and context.get("dataset_fingerprint", selected.dataset_fingerprint)
        == selected.dataset_fingerprint
        and isinstance(semantic_map, Mapping)
        and semantic_map.get(key[1]) == selected.truth_semantics
    )


def _approved_records(
    config: Config,
    as_of: datetime | None = None,
    *,
    match_dataset: bool = False,
    snapshot: ApprovalSnapshot | None = None,
) -> list[ApprovedRelease]:
    snapshot = snapshot or read_approval_snapshot(
        config.artifacts_dir / "releases", as_of=as_of
    )
    return snapshot.records(
        _compatible_releases(config, match_dataset=match_dataset, snapshot=snapshot)
    )


def _approved_choices(
    config: Config,
    semantics: Mapping[str, TruthSemantics] | None,
    dataset_id: str | None = None,
    matrices: Mapping[str, pl.DataFrame] | None = None,
    *,
    snapshot: ApprovalSnapshot | None = None,
) -> dict[SliceKey, _ApprovedChoice]:
    dataset = dataset_id or dataset_fingerprint(config)
    signatures = _product_signatures(config, matrices)
    code = code_identity()
    pins = _pins(config)
    selections: dict[SliceKey, _ApprovedChoice] = {}
    for record in _approved_records(config, snapshot=snapshot):
        raw = record.release
        approved = _selections_from_release(raw) or {}
        recorded = _contexts_by_evaluation_id(raw.get("evaluation_contexts"))
        for key, selected in approved.items():
            context = (
                None
                if selected.legacy_context_missing
                else recorded.get(selected.evaluation_id or "")
            )
            if not _approved_context_matches(
                context, selected, key, raw["config_fingerprint"], code
            ):
                continue
            if key in selections or not _approved_choice_compatible(
                key, selected, context, signatures, dataset, code, semantics
            ):
                continue
            selections[key] = _ApprovedChoice(
                replace(
                    selected,
                    pinned=pins.get(key[:2]) == selected.method_id,
                    legacy_context_missing=context is None
                    and selected.evaluation_id is not None,
                ),
                context,
            )
    return selections


def _configured_pins(config: Config) -> dict[tuple[str, str], str]:
    """``[predict.methods]`` keys are ``"<product>.<variable>"``."""
    pinned: dict[tuple[str, str], str] = {}
    for key, method_id in config.predict.methods.items():
        product, _, variable = key.partition(".")
        if product and variable:
            pinned[(product, variable)] = method_id
    return pinned


def _minutely_problem(variable: str, method_id: str) -> str | None:
    """Why a minutely pin cannot serve, or ``None``.

    Minutely serving builds a path from a minutely construction
    (``backtest.minutely.minutely_methods``) or reference; a blender id
    would be ignored by ``serve.predict._minutely_plans``.
    """
    from grounded_weather_forecast.backtest.minutely import (  # noqa: PLC0415
        MINUTELY_SCORE_VARIABLES,
        minutely_methods,
    )

    if variable not in MINUTELY_SCORE_VARIABLES:
        return f"{method_id!r} is set for minutely.{variable}, which is not served"
    paths = {method.method_id for method in minutely_methods()}
    if method_id not in paths | set(MINUTELY_REFERENCES):
        return f"{method_id!r} is not a minutely path method"
    return None


def _method_problem(
    config: Config, product: str, variable: str, method_id: str
) -> str | None:
    """Why ``method_id`` cannot run for this product variable, or ``None``."""
    if product == Product.MINUTELY.value:
        return _minutely_problem(variable, method_id)
    try:
        kind = Product(product)
        spec = (daily_variable if kind is Product.DAILY else hourly_variable)(variable)
    except (KeyError, ValueError):
        return f"{method_id!r} is set for {product}.{variable}, which is not served"
    if method_id not in available_methods():
        return f"{method_id!r} is not a registered method"
    if not supports_product(method_id, kind, spec):
        return f"{method_id!r} does not support {product}.{variable}"
    if method_id == OROGRAPHIC_METHOD_ID and config.orographic_prior is None:
        return (
            f"{method_id!r} needs [precipitation.orographic_prior], which is not "
            "configured (it would serve NaN)"
        )
    return None


def incompatible_pins(config: Config) -> dict[tuple[str, str], str]:
    """Pins serving would refuse, with the reason (naming the method)."""
    return {
        key: problem
        for key, method_id in _configured_pins(config).items()
        if (problem := _method_problem(config, *key, method_id)) is not None
    }


def _reference_products(variable: str) -> tuple[str, ...]:
    """The gated products a ``[promotion.references]`` override applies to."""
    return tuple(
        product.value
        for product, specs in (
            (Product.HOURLY, HOURLY_VARIABLES),
            (Product.DAILY, DAILY_VARIABLES),
        )
        if any(spec.name == variable for spec in specs)
    )


def unscorable_references(config: Config) -> dict[str, str]:
    """``[promotion.references]`` entries the engine can never score.

    A reference that is unregistered, or that ``supports_product`` withholds
    for the variable (as R3 withheld the median twin for rain amounts), never
    appears in fresh scores, so every new evaluation of the slice is skipped.
    """
    problems: dict[str, str] = {}
    for variable, methods in config.promotion.references.items():
        products = _reference_products(variable)
        if not products:
            problems[variable] = f"{variable} is not an hourly or daily variable"
            continue
        reasons = [
            problem
            for method_id in methods
            for product in products
            if (problem := _method_problem(config, product, variable, method_id))
            is not None
        ]
        if reasons:
            problems[variable] = "; ".join(reasons)
    return problems


def servable_config_problems(config: Config) -> dict[str, str]:
    """Every pin or gate reference serving or evidence cannot honour."""
    return {
        **{
            f"[predict.methods] {product}.{variable}": problem
            for (product, variable), problem in incompatible_pins(config).items()
        },
        **{
            f"[promotion.references] {variable}": problem
            for variable, problem in unscorable_references(config).items()
        },
    }


def _require_servable_config(config: Config) -> None:
    """Refuse to promote under configuration that cannot be honoured."""
    if problems := servable_config_problems(config):
        raise UnservableConfigError(problems)


def _pins(config: Config) -> dict[tuple[str, str], str]:
    """The pins serving can honour.

    An incompatible pin is logged and ignored, so an approval made before the
    pin was edited keeps serving instead of every ``predict`` failing on it.
    Promotion refuses such a pin outright (``_require_servable_config``), and
    ``report`` raises a red ``config unservable`` alert.
    """
    pinned = _configured_pins(config)
    for key, problem in incompatible_pins(config).items():
        if (*key, problem) not in _WARNED_PINS:
            _WARNED_PINS.add((*key, problem))
            _LOGGER.warning("ignoring [predict.methods] %s: %s", ".".join(key), problem)
        del pinned[key]
    return pinned


def _load_evidence(
    config: Config,
    scores_dir: Path,
    as_of: datetime | None,
    semantics: Mapping[str, TruthSemantics] | None,
    dataset_id: str | None = None,
    evaluations: frozenset[str] | None = None,
    files: Mapping[Path, FileSignature] | None = None,
) -> ScoreScanResult:
    identity = ScoreIdentity(
        dataset_id or dataset_fingerprint(config),
        config_fingerprint(config),
        code_identity(),
        as_of,
        semantics,
        evaluations,
    )
    return compatible_slices(scores_dir, identity, config.promotion, files=files)


def _pool_sibling_scores(
    key: SliceKey,
    frame: pl.DataFrame,
    slices: Mapping[SliceKey, pl.DataFrame],
) -> pl.DataFrame:
    """Widen a far daily slice's scores to its D3-10 pool siblings.

    The score scanner chooses evidence per fine bucket, but the
    pooled far-bucket gate can only pool what it can see — without the
    siblings of the same evaluation, serving would never reach the pooled
    promotions the report shows.
    """
    product, variable, bucket = key
    pool = _DAILY_GATE_POOL.get(bucket) if product == "daily" else None
    if not pool:
        return frame
    evaluation_id = str(frame["evaluation_id"][0])
    siblings = [
        sibling
        for sibling_bucket in pool
        if (sibling := slices.get((product, variable, sibling_bucket))) is not None
        and str(sibling["evaluation_id"][0]) == evaluation_id
    ]
    return pl.concat(siblings, how="diagonal_relaxed") if siblings else frame


def _eprocess_store_for(
    config: Config,
    product: str,
    cache: dict[str, EProcessStore],
    *,
    scoped: bool = False,
) -> EProcessStore | None:
    """Read-only e-process wealth for the ``seq_mcs`` rule.

    Only ``report`` persists the store; selection's in-memory updates are
    cursor-deduped and deterministic, so a reader that runs before the
    nightly writer reaches the same wealth the writer will record. A
    ``scoped`` election bets on an empty scratch store instead: the
    persisted one banks every live board, including evaluations the scope
    leaves out, and its cursor would skip the scoped rows.
    """
    if config.promotion.rule != "seq_mcs":
        return None
    if scoped:
        return cache.setdefault(product, _scratch_store(config, product))
    return product_eprocess_store(config, product, cache)


def _scratch_store(config: Config, product: str) -> EProcessStore:
    """Empty wealth for a scoped election, never saved or loaded.

    Built here rather than in ``reports/eprocess.py``: the persisted store is
    keyed by that module's source, so adding a constructor there would reset
    every product's wealth. Only ``save`` reads the identity fields, and a
    read-only store refuses to save.
    """
    return EProcessStore(
        path=config.artifacts_dir / "eprocess" / f"{product}_live.json",
        config_fingerprint=config_fingerprint(config),
        code_version="scratch",
        writable=False,
    )


def _selection_payload(
    selections: Mapping[SliceKey, Selection],
) -> dict[str, dict[str, object]]:
    return {
        ".".join(key): {
            "method_id": selected.method_id,
            "reason": selected.reason,
            "evaluation_id": selected.evaluation_id,
            "dataset_fingerprint": selected.dataset_fingerprint,
            "code_version": selected.code_version,
            "n": selected.n,
            "mae": selected.mae,
            "loss": selected.loss,
            "truth_semantics": selected.truth_semantics,
            "retained": selected.retained,
            **(
                {"legacy_context_missing": True}
                if selected.legacy_context_missing
                else {}
            ),
            "training_cutoff": selected.training_cutoff.isoformat()
            if selected.training_cutoff is not None
            else None,
        }
        for key, selected in sorted(selections.items())
    }


def _make_release(
    config: Config,
    selections: Mapping[SliceKey, Selection],
    evidence: EvidenceSummary,
    dataset_id: str | None = None,
    *,
    promoted_at: datetime | None = None,
    carried_forward: frozenset[SliceKey] = frozenset(),
) -> ModelRelease:
    payload = _selection_payload(selections)
    for key, choice in selections.items():
        if choice.evaluation_id is not None:
            payload[".".join(key)]["carried_forward"] = key in carried_forward
    return ModelRelease.create(
        dataset=dataset_id or dataset_fingerprint(config),
        configuration=config_fingerprint(config),
        evaluation_ids=evidence.evaluation_ids,
        evaluation_contexts=evidence.contexts,
        training_cutoff=evidence.training_cutoff,
        selections=payload,
        promoted_at=promoted_at,
    )


def _carried_forward(
    carried: Mapping[SliceKey, Selection], selections: Mapping[SliceKey, Selection]
) -> frozenset[SliceKey]:
    """Slices whose final choice keeps the prior approval's method and evaluation.

    This holds whether the promotion left the slice out of scope or re-elected
    it from unchanged scores: either way the release reuses approved evidence.
    """
    return frozenset(
        key
        for key, prior in carried.items()
        if (selections[key].method_id, selections[key].evaluation_id)
        == (prior.method_id, prior.evaluation_id)
    )


def _compatible_releases(
    config: Config, *, match_dataset: bool, snapshot: ApprovalSnapshot | None = None
) -> list[dict[str, object]]:
    """Ledger entries written under a config this system can still act on.

    ``match_dataset`` additionally pins the dataset fingerprint, which is what
    a historical replay needs. The live gate deliberately leaves it off — see
    ``_eligible_release_ids``.
    """
    configuration = config_fingerprint(config)
    dataset = dataset_fingerprint(config) if match_dataset else None
    snapshot = snapshot or read_approval_snapshot(config.artifacts_dir / "releases")
    required = (
        "release_id",
        "promoted_at",
        "dataset_fingerprint",
        "config_fingerprint",
        "selections",
    )
    return [
        raw
        for raw in snapshot.releases
        if all(field in raw for field in required)
        and isinstance(raw["selections"], dict)
        and raw.get("config_fingerprint") == configuration
        and (dataset is None or raw.get("dataset_fingerprint") == dataset)
    ]


def _selections_from_release(release: Mapping[str, object]) -> SelectionMap | None:
    """Rehydrate a ledger entry's per-slice selections."""
    raw_selections = release.get("selections", {})
    if not isinstance(raw_selections, dict):
        return None
    release_id = release.get("release_id")
    dataset = release.get("dataset_fingerprint")
    if not isinstance(release_id, str) or not isinstance(dataset, str):
        return None
    selections: dict[tuple[str, str, str], Selection] = {}
    for raw_key, raw_selection in raw_selections.items():
        if not isinstance(raw_selection, dict):
            continue
        selection_mapping = cast(Mapping[str, object], raw_selection)
        parts = str(raw_key).split(".", maxsplit=2)
        if len(parts) != 3:
            continue
        method_id = selection_mapping.get("method_id")
        reason = selection_mapping.get("reason")
        raw_n = selection_mapping.get("n", 0)
        raw_mae = selection_mapping.get("mae")
        raw_loss = selection_mapping.get("loss")
        if not isinstance(method_id, str) or not isinstance(reason, str):
            continue
        n = int(raw_n) if isinstance(raw_n, (int, float)) else 0
        mae = float(raw_mae) if isinstance(raw_mae, (int, float)) else None
        loss = float(raw_loss) if isinstance(raw_loss, (int, float)) else None
        selected_dataset = _release_selection_dataset_fingerprint(
            release, selection_mapping, use_evaluation_context=False
        )
        if selected_dataset is None:
            continue
        product, variable, bucket = parts
        selections[(product, variable, bucket)] = Selection(
            method_id=method_id,
            reason=reason,
            n=n,
            mae=mae,
            evaluation_id=str(selection_mapping["evaluation_id"])
            if selection_mapping.get("evaluation_id")
            and selection_mapping["evaluation_id"] != "unknown"
            else None,
            dataset_fingerprint=selected_dataset,
            release_id=release_id,
            code_version=_release_selection_code_version(release, selection_mapping),
            truth_semantics=_release_selection_truth_semantics(
                release, selection_mapping, variable
            ),
            retained=bool(selection_mapping.get("retained", False)),
            training_cutoff=aware_timestamp(selection_mapping.get("training_cutoff")),
            loss=loss,
            legacy_context_missing=selection_mapping.get("legacy_context_missing")
            is True,
        )
    return selections


def _eligible_release_ids(
    config: Config,
    selections: Mapping[SliceKey, Selection],
    evaluation_contexts: tuple[dict[str, object], ...] = (),
    *,
    candidates: Mapping[SliceKey, tuple[Selection, ...]] | None = None,
    snapshot: ApprovalSnapshot | None = None,
    choice_contexts: Mapping[LiveKey, Mapping[str, object] | None] | None = None,
) -> EligibleReleases:
    """Release cohorts matching each selected method and evaluation context.

    Deliberately ignores the dataset fingerprint. That fingerprint hashes row
    counts over every parquet artifact, so it rotates on *every ingested
    observation* — keying live evidence to it means any slice whose truth
    arrives after one rebuild cycle can never be scored, which is every lead
    bucket at or beyond 24h. ``config_fingerprint`` pins settings while
    ``code_version`` includes a source digest. Source set and per-variable
    truth semantics are matched from the release contexts because
    auto-discovered providers can change without either identity changing.
    Recency is applied to served rows rather than to immutable release creation
    times.
    """
    choices = {
        (*key, selected.method_id): selected for key, selected in selections.items()
    }
    for key, references in (candidates or {}).items():
        choices.update(
            {(*key, reference.method_id): reference for reference in references}
        )
    eligible: dict[LiveKey, set[str]] = {key: set() for key in choices}
    current_contexts = _contexts_by_evaluation_id(evaluation_contexts)
    for approved in _approved_records(config, snapshot=snapshot):
        raw = approved.release
        release_id = raw.get("release_id")
        raw_selections = raw.get("selections")
        if not isinstance(release_id, str) or not isinstance(raw_selections, dict):
            continue
        release_contexts = _contexts_by_evaluation_id(raw.get("evaluation_contexts"))
        for live_key, selected in choices.items():
            key = live_key[:3]
            raw_selected = raw_selections.get(".".join(key))
            if not isinstance(raw_selected, dict):
                continue
            selection_mapping = cast(Mapping[str, object], raw_selected)
            current_context = (
                choice_contexts.get(live_key)
                if choice_contexts is not None
                else current_contexts.get(selected.evaluation_id or "")
            )
            release_context = release_contexts.get(
                evaluation_id(selection_mapping.get("evaluation_id")) or ""
            )
            if selection_mapping.get("legacy_context_missing") is True:
                release_context = None
            if (
                selection_mapping.get("method_id") == selected.method_id
                and selected.code_version is not None
                and _release_selection_code_version(raw, selection_mapping)
                == selected.code_version
                and (
                    current_compatibility := _evaluation_compatibility(
                        current_context, key[1]
                    )
                )
                is not None
                and _evaluation_compatibility(release_context, key[1])
                == current_compatibility
            ):
                eligible[live_key].add(release_id)
    return {key: frozenset(releases) for key, releases in eligible.items()}


def _release_as_of(
    config: Config,
    as_of: datetime,
    semantics: Mapping[str, TruthSemantics] | None,
) -> SelectionMap | None:
    """Newest release that genuinely existed by a historical issue time."""
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=UTC)
    current_code = code_identity()
    for approved in _approved_records(config, as_of, match_dataset=True):
        raw = approved.release
        selections = _selections_from_release(raw)
        raw_selections = raw.get("selections")
        if (
            not selections
            or not isinstance(raw_selections, dict)
            or len(selections) != len(raw_selections)
            or any(
                selected.code_version != current_code
                for selected in selections.values()
            )
            or any(
                key[0] == "hourly"
                and key[1] in (semantics or {})
                and selected.truth_semantics != (semantics or {})[key[1]].value
                for key, selected in selections.items()
            )
        ):
            continue
        return selections
    return None


_RETAINED_REASON = "retained incumbent within one SE of best (winner-curse guard)"
# Retention only ever overrides an argmin pick; a gate-forced reference or a
# pooled winner was not selected on the minimum, so there is no curse to guard.


def _incumbent_methods(
    config: Config, *, snapshot: ApprovalSnapshot | None = None
) -> dict[SliceKey, tuple[str, str | None]]:
    """The previous release's (method_id, truth_semantics) per slice.

    Canonical approval sequence among config-compatible releases, with the dataset
    and code filters deliberately off: the dataset fingerprint rotates on
    every ingest and the code digest on every deploy, so an exact-match
    lookup would make retention dead code on precisely the re-runs it exists
    for. Only the method identity is read — every statistical input comes
    from the current board.
    """

    releases = _approved_records(config, snapshot=snapshot)
    if not releases:
        return {}
    newest = releases[0].release
    selections = _selections_from_release(newest) or {}
    return {
        key: (selected.method_id, selected.truth_semantics)
        for key, selected in selections.items()
    }


def _retained_incumbent(
    config: Config,
    winner_row: Mapping[str, object],
    board: pl.DataFrame,
    frame: pl.DataFrame,
    incumbent: tuple[str, str | None] | None,
    evaluation_id: str,
    dataset_id: str | None = None,
) -> Selection | None:
    """The winner-curse guard: keep a statistically indistinguishable incumbent.

    Near-ties churn the served method while flattering the report's argmin
    number. When the previous release served a *different* method for this
    slice and that method is still eligible on the current board, with the
    same truth semantics, and within one bootstrap SE of today's winner,
    keep serving it. The live demotion gate still runs afterwards and keeps
    the last word; the config-pin pass overwrites retention entirely.
    """
    if incumbent is None:
        return None
    incumbent_method, incumbent_semantics = incumbent
    if (
        incumbent_method == str(winner_row["method_id"])
        or not argmin_selected(winner_row)
        or incumbent_method == FALLBACK_METHOD
        # A demoted slice's persisted method is already the fallback;
        # retaining it by name would outlast the demotion's own re-hearing.
        or incumbent_method
        in gate_references(
            str(winner_row["variable"]),
            config.promotion,
            product=str(winner_row["product"]),
        )
    ):
        return None
    slice_semantics = str(frame["semantics"][0])
    if incumbent_semantics is not None and incumbent_semantics != slice_semantics:
        return None
    candidates = eligible_board_rows(
        board.filter(pl.col("method_id") == incumbent_method)
    ).sort("loss")
    if candidates.is_empty():
        return None
    incumbent_row = candidates.row(0, named=True)
    if incumbent_row.get("mae") is None:
        return None
    if not should_retain_incumbent(
        frame,
        winner_row,
        incumbent_method,
        promotion=config.promotion,
    ):
        return None
    return Selection(
        method_id=incumbent_method,
        reason=_RETAINED_REASON,
        n=int(incumbent_row["n"]),
        mae=float(incumbent_row["mae"]),
        evaluation_id=evaluation_id,
        dataset_fingerprint=dataset_id or dataset_fingerprint(config),
        code_version=str(frame["code_version"][0]),
        truth_semantics=slice_semantics,
        retained=True,
        loss=_board_loss(incumbent_row),
    )


def _selection_from_row(
    row: Mapping[str, object],
    frame: pl.DataFrame,
    dataset: str,
    reason: str,
) -> Selection:
    return Selection(
        method_id=str(row["method_id"]),
        reason=reason,
        n=int(cast(int, row["n"])),
        mae=float(cast(float, row["mae"])),
        evaluation_id=str(frame["evaluation_id"][0]),
        dataset_fingerprint=dataset,
        code_version=str(frame["code_version"][0]),
        truth_semantics=str(
            row.get("truth_semantics") or frame["semantics"][0] or "inst"
        ),
        loss=_board_loss(row),
    )


def _board_loss(row: Mapping[str, object]) -> float | None:
    value = row.get("loss")
    return float(value) if isinstance(value, (int, float)) else None


def _pinned_selection(
    method: str, board: pl.DataFrame, frame: pl.DataFrame, dataset: str
) -> Selection:
    rows = (
        board.filter((pl.col("method_id") == method) & (pl.col("n_overflow") == 0))
        if not board.is_empty()
        else board
    )
    selected = (
        _selection_from_row(rows.row(0, named=True), frame, dataset, "pinned in config")
        if not rows.is_empty()
        else Selection(
            method,
            "pinned in config",
            dataset_fingerprint=dataset,
            code_version=str(frame["code_version"][0]),
            truth_semantics=str(frame["semantics"][0] or "inst"),
        )
    )
    return replace(selected, pinned=True, retained=False)


def _reference_candidates(
    key: SliceKey,
    board: pl.DataFrame,
    frame: pl.DataFrame,
    config: Config,
    dataset: str,
) -> tuple[Selection, ...]:
    references = gate_references(key[1], config.promotion, product=key[0])
    eligible = eligible_board_rows(board)
    return (
        tuple(
            _selection_from_row(row, frame, dataset, "reference fallback")
            for method in references
            for row in eligible.filter(pl.col("method_id") == method).iter_rows(
                named=True
            )
        )
        if not eligible.is_empty()
        else ()
    )


def select_methods(
    config: Config,
    scores_dir: Path,
    as_of: datetime | None = None,
    *,
    semantics: Mapping[str, TruthSemantics] | None = None,
    dataset_id: str | None = None,
    products: frozenset[str] | None = None,
) -> SelectionMap:
    """Compatibility API: explicit promotion, or strict historical release lookup."""
    if as_of is not None:
        return load_approved_selections(config, as_of=as_of, semantics=semantics)
    return promote_methods(
        config,
        scores_dir,
        semantics=semantics,
        dataset_id=dataset_id,
        products=products,
    ).selections


def promote_methods(
    config: Config,
    scores_dir: Path,
    *,
    semantics: Mapping[str, TruthSemantics] | None = None,
    dataset_id: str | None = None,
    products: frozenset[str] | None = None,
    evaluations: frozenset[str] | None = None,
    files: Mapping[Path, FileSignature] | None = None,
) -> PromotionResult:
    """Serialize elections and approval commits against the same incumbent state.

    ``evaluations`` limits the evidence to those evaluation ids, and
    ``files`` to those score files at those signatures: a skip's re-election
    passes the ones it verified. Either scope bets ``seq_mcs`` wealth on an
    empty scratch store. A file scope that changed, cannot be read because it
    changed, or leaves any variable it holds with nothing electable raises
    ``VerifiedScoresChangedError``.
    """
    from grounded_weather_forecast.reports.evidence import (  # noqa: PLC0415
        record_live_gate,
    )

    telemetry = _PromotionTelemetry()
    try:
        with locked_path(config.artifacts_dir / "releases" / ".approval-ledger"):
            return _promote_methods(
                config,
                scores_dir,
                semantics,
                dataset_id,
                products,
                telemetry,
                evaluations,
                files,
            )
    finally:
        if telemetry.provenance is not None:
            record_live_gate(
                config,
                telemetry.verdicts,
                now=telemetry.provenance.recorded_at,
                provenance=telemetry.provenance,
            )


def _promotion_boards(
    slices: Mapping[SliceKey, pl.DataFrame], references: tuple[str, ...]
) -> dict[SliceKey, pl.DataFrame]:
    """Validate each slice before its rows can enter another slice's pooled gate."""
    boards: dict[SliceKey, pl.DataFrame] = {}
    for key, frame in slices.items():
        try:
            boards[key] = leaderboard(frame, references=references)
        except (InvalidScoreBoardError,) as error:  # noqa: B013 -- invalid point evidence
            raise PromotionEvidenceError(
                str(frame["evaluation_id"][0]),
                f"{'.'.join(key)} score board",
                detail=str(error),
            ) from error
    return boards


def _elect_slices(
    config: Config,
    slices: Mapping[SliceKey, pl.DataFrame],
    dataset: str,
    cutoffs: Mapping[SliceKey, datetime | None],
    snapshot: ApprovalSnapshot,
    carried: Mapping[SliceKey, Selection],
    *,
    scoped: bool = False,
    checkpoints: Mapping[str, EProcessStore] | None = None,
) -> tuple[
    dict[SliceKey, Selection], dict[SliceKey, tuple[Selection, ...]], list[SliceKey]
]:
    """Each slice's winner, its reference candidates, and the undecided slices.

    A slice is undecided when no method wins it and it is not pinned. One
    whose compatible approval the reference-overflow rule keeps is decided:
    the current policy chose to retain it.
    """
    pinned = _pins(config)
    undecided: list[SliceKey] = []
    incumbents = _incumbent_methods(config, snapshot=snapshot)
    selected: dict[SliceKey, Selection] = {}
    candidates: dict[SliceKey, tuple[Selection, ...]] = {}
    boards = _promotion_boards(slices, union_references(config.promotion))
    stores: dict[str, EProcessStore] = {}
    if checkpoints is not None and not scoped and config.promotion.rule == "seq_mcs":
        expected_cfg = config_fingerprint(config)
        expected_code = code_identity("grounded_weather_forecast.reports.eprocess")
        for product in {product for product, _, _ in slices}:
            if product not in checkpoints:
                msg = f"missing e-process checkpoint for {product}"
                raise ValueError(msg)
            store = checkpoints[product]
            if (
                store.config_fingerprint != expected_cfg
                or store.code_version != expected_code
            ):
                msg = f"incompatible e-process checkpoint for {product}"
                raise ValueError(msg)
            stores[product] = store.detached()
    for key, frame in slices.items():
        board = boards[key]
        # A carried choice must still have scored replacements available when
        # no new winner qualifies. Missing candidates never synthesize a fallback.
        candidates[key] = tuple(
            replace(candidate, training_cutoff=cutoffs.get(key))
            for candidate in _reference_candidates(key, board, frame, config, dataset)
        )
        if (method := pinned.get(key[:2])) is not None:
            pinned_choice = _pinned_selection(method, board, frame, dataset)
            selected[key] = replace(
                pinned_choice,
                training_cutoff=cutoffs.get(key)
                if pinned_choice.evaluation_id is not None
                else None,
            )
            continue
        scores = _pool_sibling_scores(key, frame, slices)
        winners = slice_winners(
            board,
            scores=scores,
            rule=config.promotion.rule,
            alpha=config.promotion.alpha,
            promotion=config.promotion,
            eprocess_store=_eprocess_store_for(config, key[0], stores, scoped=scoped),
        )
        if winners.is_empty():
            undecided.append(key)
            continue
        row = winners.row(0, named=True)
        pool = None
        if key[0] == "daily" and row.get("evidence_scope") == POOLED_SCOPE:
            pool = pooled_daily_scores(row, scores)
            overflowed = set(
                pool.filter(
                    pl.col("prediction_overflow") & pl.col("y_true").is_finite()
                )["method_id"]
            )
            candidates[key] = tuple(
                candidate
                for candidate in candidates[key]
                if candidate.method_id not in overflowed
            )
        if (
            decision_gate(row) == REFERENCE_OVERFLOW
            and (prior := carried.get(key)) is not None
        ):
            decision_board = (
                leaderboard(pool, references=()) if pool is not None else board
            )
            if not eligible_board_rows(
                decision_board.filter(pl.col("method_id") == prior.method_id)
            ).is_empty():
                # Preserve the compatible approval and its original evidence.
                continue
        reason = _winner_reason(row)
        choice = _retained_incumbent(
            config,
            row,
            board,
            frame,
            incumbents.get(key),
            str(frame["evaluation_id"][0]),
            dataset,
        ) or _selection_from_row(row, frame, dataset, reason)
        selected[key] = replace(choice, training_cutoff=cutoffs.get(key))
    return selected, candidates, undecided


_PREVIOUS_APPROVAL = "previous approval serves"
_DEGRADED_FALLBACK = "degraded fallback serves"
_NO_WINNER = "no eligible winner"


class UndecidedSlice(NamedTuple):
    """A slice in scope the policy decided nothing for, and why."""

    dataset: str
    product: str
    variable: str
    bucket: str
    cause: str


def _undecided_slices(
    dataset: str,
    undecided: list[SliceKey],
    unelectable: Mapping[SliceKey, tuple[str, ...]],
    products: frozenset[str] | None,
) -> tuple[UndecidedSlice, ...]:
    causes = [
        (key, f"gate references not scored: {', '.join(unelectable[key])}")
        for key in unelectable
    ] + [(key, _NO_WINNER) for key in undecided]
    return tuple(
        UndecidedSlice(dataset, *key, cause)
        for key, cause in causes
        if products is None or key[0] in products
    )


def undecided_labels(
    config: Config,
    undecided: Iterable[UndecidedSlice],
    semantics: Mapping[str, TruthSemantics] | None,
) -> tuple[str, ...]:
    """Labels naming what serves each undecided slice now.

    Rendered when printed, against the approvals current then: a skip
    printed the labels its election rendered, so after another backtest
    approved those slices it still named the degraded fallback
    (2026-12-17 review). Serving is resolved as ``predict`` resolves it,
    from one ledger read against the current dataset: matching each slice
    against the dataset it was elected on kept a legacy approval that
    serving had rejected, and an unreadable release read as no approval,
    so the label said the degraded fallback serves (2026-12-17 review).
    Each slice's dataset stays its election provenance.
    """
    entries = list(undecided)
    if not entries:
        return ()
    pins = _pins(config)
    try:
        snapshot = read_approval_snapshot(config.artifacts_dir / "releases")
        if snapshot.diagnostics:
            serving = _unknown_serving(pins, snapshot.diagnostics[0].category)
        else:
            serving = _undecided_serving(
                _approved_choices(config, semantics, snapshot=snapshot), pins
            )
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        # A warning must not fail the run it warns about, and a skip
        # reads no approvals otherwise; the slices still print.
        serving = _unknown_serving(pins, type(error).__name__)
    return _undecided_labels(entries, serving=serving)


def _unknown_serving(
    pins: Mapping[tuple[str, str], str], cause: str
) -> Callable[[SliceKey], str | None]:
    unknown = f"what serves it could not be read: {cause}"

    def serving(key: SliceKey) -> str | None:
        return None if key[:2] in pins else unknown

    return serving


def _undecided_serving(
    carried: Container[SliceKey], pins: Mapping[tuple[str, str], str]
) -> Callable[[SliceKey], str | None]:
    """What serves a slice the current policy decided nothing for.

    ``None`` for a pinned variable: its pin serves, so there is nothing to
    report. Otherwise a compatible approval keeps serving, and without one
    the slice serves the degraded fallback (``method_for``). Saying the old
    approval serves was wrong on a first promotion and under a pin
    (2026-12-17 review).
    """

    def serving(key: SliceKey) -> str | None:
        if key[:2] in pins:
            return None
        return _PREVIOUS_APPROVAL if key in carried else _DEGRADED_FALLBACK

    return serving


def _undecided_labels(
    undecided: list[UndecidedSlice], *, serving: Callable[[SliceKey], str | None]
) -> tuple[str, ...]:
    """What the current policy decided nothing for, and what serves it instead.

    Slices are grouped by variable, cause and what serves them, so one label
    names every lead bucket in the same state. Pinned slices are left out.
    """
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for entry in sorted(
        undecided,
        key=lambda item: _lead_order((item.product, item.variable, item.bucket)),
    ):
        key = (entry.product, entry.variable, entry.bucket)
        if (served := serving(key)) is None:
            continue
        grouped.setdefault(
            (f"{entry.product}.{entry.variable}", entry.cause, served), []
        ).append(entry.bucket)
    # Missing references first: they name what to backtest again.
    ordered = sorted(grouped.items(), key=lambda item: item[0][1] == _NO_WINNER)
    return tuple(
        f"{name} {', '.join(buckets)} ({cause}; {served})"
        for (name, cause, served), buckets in ordered
    )


_LEAD_RANK = {
    label: rank
    for rank, label in enumerate(
        (*HOURLY_BUCKET_LABELS, *DAILY_BUCKET_LABELS, *MINUTELY_BUCKET_LABELS)
    )
}


def _lead_order(key: SliceKey) -> tuple[str, str, int, str]:
    """Slices by product and variable, then by lead, not by label text."""
    product, variable, bucket = key
    return product, variable, _LEAD_RANK.get(bucket, len(_LEAD_RANK)), bucket


def _winner_reason(row: Mapping[str, object]) -> str:
    """Preserve the decision gate when a reference replaces the board leader."""
    label = metric_label(str(row.get("variable", "")))
    reason = f"lowest backtest {label} among promotable common-case methods"
    gate = decision_gate(row)
    if gate not in (None, ELIGIBILITY, POOLED_SCOPE):
        reason = f"reference fallback: {gate}"
    if row.get("evidence_scope") == POOLED_SCOPE or gate == POOLED_SCOPE:
        reason += " (gated on pooled D3-10 evidence)"
    if (
        row.get("board_minimum_ineligible")
        or gate == ELIGIBILITY
        or row.get("gate") == ELIGIBILITY
    ):
        reason += f"; {EXCLUSION_REASON}"
    return reason


def _evaluated_context(
    contexts: Mapping[str, EvaluationContext], choice: Selection, key: SliceKey
) -> Mapping[str, object] | None:
    if choice.evaluation_id is None:
        return None  # Unscored explicit pins make no evaluation claim.
    context = contexts.get(choice.evaluation_id)
    if context is None:
        raise PromotionEvidenceError(choice.evaluation_id, "context")
    return _project_context(context.payload(choice.evaluation_id), key)


def _gate_completed(
    config: Config,
    selections: dict[SliceKey, Selection],
    contexts: dict[SliceKey, Mapping[str, object] | None],
    candidates: Mapping[SliceKey, tuple[Selection, ...]],
    products: frozenset[str] | None,
    scanned: ScoreScanResult,
    snapshot: ApprovalSnapshot,
    *,
    live: "LiveEvidence | None" = None,
) -> tuple[GateVerdict, ...]:
    pinned = _pins(config)
    # A pinned slice serves its pin, so no approval under it is gated, nor
    # its evidence read: with only pinned slices in scope, promotion must not
    # depend on the station database or the history. A pin over the
    # approval's own method marks it pinned; one over another leaves it as is.
    scoped = {
        key: choice
        for key, choice in selections.items()
        if products is None or key[0] in products
    }
    selections.update(
        {
            key: replace(choice, pinned=True)
            for key, choice in scoped.items()
            if pinned.get(key[:2]) == choice.method_id
        }
    )
    in_scope = {key: choice for key, choice in scoped.items() if key[:2] not in pinned}
    diagnostics: list[GateVerdict] = []
    if in_scope:
        gate_contexts = {
            (*key, choice.method_id): contexts.get(key)
            for key, choice in in_scope.items()
        }
        gate_contexts.update(
            {
                (*key, c.method_id): _evaluated_context(scanned.contexts, c, key)
                for key, refs in candidates.items()
                for c in refs
            }
        )
        if live is None:
            live = live_evidence(config, snapshot.cutoff)
        gated = apply_live_gate(
            in_scope,
            live.pooled,
            current_build=live.current_build,
            factor=config.promotion.live_gap_factor,
            min_n=config.promotion.min_live_n,
            candidates=candidates,
            eligible_releases=_eligible_release_ids(
                config,
                in_scope,
                candidates=candidates,
                snapshot=snapshot,
                choice_contexts=gate_contexts,
            ),
            diagnostics=diagnostics,
        )
        for key, choice in gated.items():
            if (
                choice.evaluation_id != in_scope[key].evaluation_id
                or choice.method_id != in_scope[key].method_id
            ):
                contexts[key] = _evaluated_context(scanned.contexts, choice, key)
        selections.update(gated)
    return tuple(diagnostics)


class Proposal(NamedTuple):
    selections: SelectionMap
    carried: SelectionMap
    verdicts: tuple[GateVerdict, ...]
    undecided: tuple[UndecidedSlice, ...]
    evidence: EvidenceSummary


def propose(
    config: Config,
    scanned: ScoreScanResult,
    dataset: str,
    snapshot: ApprovalSnapshot,
    semantics: Mapping[str, TruthSemantics] | None,
    products: frozenset[str] | None,
    *,
    scoped: bool,
    checkpoints: Mapping[str, EProcessStore] | None = None,
    matrices: Mapping[str, pl.DataFrame] | None = None,
    live: "LiveEvidence | None" = None,
    telemetry: _PromotionTelemetry | None = None,
) -> Proposal:
    """Apply the same scope, carry, pins and gate for both approval repositories."""
    slices = {
        key: frame
        for key, frame in scanned.slices.items()
        if products is None or key[0] in products
    }
    approved = _approved_choices(
        config, semantics, dataset, matrices, snapshot=snapshot
    )
    carried = {key: value.selection for key, value in approved.items()}
    elected, candidates, undecided = _elect_slices(
        config,
        slices,
        dataset,
        scanned.cutoffs,
        snapshot,
        carried,
        scoped=scoped,
        checkpoints=checkpoints,
    )
    selections = carried | elected
    labels = _undecided_slices(dataset, undecided, scanned.unelectable, products)
    contexts: dict[SliceKey, Mapping[str, object] | None] = {
        key: choice.context for key, choice in approved.items()
    }

    contexts.update(
        {
            key: _evaluated_context(scanned.contexts, choice, key)
            for key, choice in elected.items()
        }
    )
    diagnostics = _gate_completed(
        config, selections, contexts, candidates, products, scanned, snapshot, live=live
    )
    if telemetry is not None:
        # The file writer records these in its finally block even if building
        # or validating the release evidence fails after the gate.
        telemetry.verdicts = diagnostics
    final_contexts = ValidatedContexts(
        tuple(
            _project_context(contexts[key], key)
            for key in selections
            if contexts.get(key) is not None
        )
    )
    evidence = EvidenceSummary.from_validated_contexts(
        final_contexts,
        {key: choice.training_cutoff for key, choice in selections.items()},
        {key: choice.evaluation_id for key, choice in selections.items()},
        legacy_missing=frozenset(
            key for key, choice in selections.items() if choice.legacy_context_missing
        ),
    )
    return Proposal(selections, carried, diagnostics, labels, evidence)


def _promote_methods(
    config: Config,
    scores_dir: Path,
    semantics: Mapping[str, TruthSemantics] | None,
    dataset_id: str | None,
    products: frozenset[str] | None,
    telemetry: _PromotionTelemetry,
    evaluations: frozenset[str] | None = None,
    files: Mapping[Path, FileSignature] | None = None,
) -> PromotionResult:
    _require_servable_config(config)
    snapshot = read_approval_snapshot(config.artifacts_dir / "releases")
    dataset = dataset_id or dataset_fingerprint(config)
    provenance = PromotionProvenance(
        snapshot.cutoff, dataset, config_fingerprint(config), code_identity()
    )
    telemetry.provenance = provenance
    scanned = _load_evidence(
        config, scores_dir, None, semantics, dataset, evaluations, files
    )
    selections, carried, diagnostics, labels, evidence = propose(
        config,
        scanned,
        dataset,
        snapshot,
        semantics,
        products,
        scoped=evaluations is not None or files is not None,
        telemetry=telemetry,
    )
    records = _approved_records(config, snapshot=snapshot)
    current = records[0] if records else None
    if not selections or _selection_payload(selections) == _selection_payload(carried):
        return PromotionResult(
            carried,
            str(current.release["release_id"]) if current else None,
            approval_id=current.approval_id if current else None,
            disposition="unchanged" if current else "none",
            gate_verdicts=tuple(diagnostics),
            provenance=provenance,
            undecided=labels,
        )
    release = _make_release(
        config,
        selections,
        evidence,
        dataset,
        carried_forward=_carried_forward(carried, selections),
    )
    commit = publish_approval(
        release, config.artifacts_dir / "releases", current, snapshot=snapshot
    )
    return PromotionResult(
        {
            key: replace(choice, release_id=release.release_id)
            for key, choice in selections.items()
        },
        release.release_id,
        commit.created,
        commit.approval_id,
        commit.changed,
        commit.disposition,
        tuple(diagnostics),
        provenance,
        labels,
    )


def _project_context(
    context: Mapping[str, object] | None, key: SliceKey
) -> dict[str, object]:
    if context is None:
        raise PromotionEvidenceError("unknown", "context")
    semantics = context.get("semantics")
    if not isinstance(semantics, Mapping) or key[1] not in semantics:
        raise PromotionEvidenceError(
            str(context.get("evaluation_id")), f"semantics.{key[1]}"
        )
    return dict(context) | {
        "semantics": {key[1]: cast(Mapping[str, object], semantics)[key[1]]}
    }


class LiveEvidence(NamedTuple):
    """Release cohorts of served skill: all builds, and the running one alone."""

    pooled: pl.DataFrame
    current_build: pl.DataFrame


type Truth = tuple[pl.DataFrame | None, pl.DataFrame, pl.DataFrame | None]


def live_evidence(
    config: Config, now: datetime, *, truth: Truth | None = None
) -> LiveEvidence:
    """Realized served-forecast skill the live gate reads.

    Empty until history and truth exist. ``truth`` is (minute, hourly,
    daily); without it the truth is rebuilt from the station database, as
    promotion does. The dashboard passes the dataset's truth tables.
    """
    if not config.predict.history_path.exists():
        return LiveEvidence(pl.DataFrame(), pl.DataFrame())
    from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
        cohort_quality,
        scored_history,
    )

    if truth is None:
        from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415
            build_truth,
        )

        truth = build_truth(config)
    minute, hourly, daily = truth
    scored = scored_history(
        config.predict.history_path,
        hourly,
        minute,
        daily,
        timezone=config.station.timezone,
        issued_after=now - _LIVE_EVIDENCE_WINDOW,
        issued_before=now,
        station_anchored_only=True,
    )
    # Every cohort counts: the gate pools them and applies ``min_live_n`` to
    # the pooled count, so the report's per-cohort floor does not apply.
    return LiveEvidence(
        cohort_quality(scored, min_rows=1),
        cohort_quality(
            scored.filter(pl.col("serving_build") == serving_identity()), min_rows=1
        ),
    )


class _LiveSkill(NamedTuple):
    """Pooled realized error: case count, MAE, and the selection loss."""

    n: int
    mae: float
    loss: float


def _live_row_loss(row: Mapping[str, object]) -> float | None:
    """A cohort's selection loss: MSE (``live_rmse`` squared) for a probability."""
    if is_probability(str(row["variable"])):
        live_rmse = row.get("live_rmse")
        return float(live_rmse) ** 2 if isinstance(live_rmse, (int, float)) else None
    live_mae = row.get("live_mae")
    return float(live_mae) if isinstance(live_mae, (int, float)) else None


def pooled_live_skill(
    live: pl.DataFrame,
    eligible_releases: frozenset[str] | EligibleReleases | None,
) -> dict[LiveKey, _LiveSkill]:
    """Realized skill per (product, variable, bucket, method), pooled by identity.

    ``verify_history`` scores each release cohort separately, which is right
    for a report but fatal for a gate: a release lives about a day, so a
    24-48h forecast's truth always arrives after its own cohort has been
    retired. Pooling the eligible cohorts is what lets long leads accumulate
    evidence at all. The n-weighted mean is exact for MAE and for the mean
    squared error that is a probability target's Brier score.
    """
    required = {"product", "variable", "lead_bucket", "method_id", "release_id", "n"}
    if live.is_empty() or not required <= set(live.columns):
        return {}
    totals: dict[LiveKey, tuple[int, float, float]] = {}
    for row in live.iter_rows(named=True):
        release_id = row.get("release_id")
        key: LiveKey = (
            str(row["product"]),
            str(row["variable"]),
            str(row["lead_bucket"]),
            str(row["method_id"]),
        )
        if eligible_releases is None:
            release_is_eligible = True
        elif isinstance(eligible_releases, frozenset):
            release_is_eligible = release_id in eligible_releases
        else:
            release_is_eligible = release_id in eligible_releases.get(key, frozenset())
        n = row.get("n")
        live_mae = row.get("live_mae")
        live_loss = _live_row_loss(row)
        if (
            not isinstance(release_id, str)
            or not release_is_eligible
            or not isinstance(n, int)
            or n <= 0
            or not isinstance(live_mae, (int, float))
            or not math.isfinite(float(live_mae))
            or live_loss is None
            or not math.isfinite(live_loss)
        ):
            continue
        old_n, old_mae, old_loss = totals.get(key, (0, 0.0, 0.0))
        totals[key] = (
            old_n + n,
            old_mae + float(live_mae) * n,
            old_loss + live_loss * n,
        )
    return {
        key: _LiveSkill(n, weighted_mae / n, weighted_loss / n)
        for key, (n, weighted_mae, weighted_loss) in totals.items()
        if n > 0 and math.isfinite(weighted_mae) and math.isfinite(weighted_loss)
    }


def _backtest_loss(selected: Selection, variable: str) -> float | None:
    """The promise the live gate holds a method to, in its selection loss.

    A probability target needs the recorded Brier score; a legacy release
    without one cannot be compared and is left standing.
    """
    value = selected.loss if is_probability(variable) else selected.mae
    return value if value is not None and math.isfinite(value) else None


def _live_verdict(
    pooled: Mapping[LiveKey, _LiveSkill],
    key: SliceKey,
    selected: Selection,
    *,
    factor: float,
    min_n: int,
) -> str | None:
    """The demotion reason for this slice, or ``None`` to leave it standing."""
    promised = _backtest_loss(selected, key[1])
    if selected.pinned or promised is None:
        return None
    product, variable, bucket = key
    measured = pooled.get((product, variable, bucket, selected.method_id))
    if measured is None:
        return None
    if measured.n < min_n or measured.loss <= factor * promised:
        return None
    label = metric_label(variable)
    return (
        f"demoted {selected.method_id}: live {label} {measured.loss:.3f} vs "
        f"backtest {promised:.3f} (factor {factor}, n={measured.n})"
    )


# Live evidence cohorts, in the order the gate reads them.
_POOLED, _CURRENT_BUILD = 0, 1
_COHORT_SUFFIXES = ("", " in the current serving build")


class _GateFailure(NamedTuple):
    """Why a winner fails the gate, cohort by cohort.

    ``verdict`` and ``measured`` come from the first failing cohort, pooled
    first. ``failing`` marks each cohort of ``(pooled, current build)`` that
    fails on its own.
    """

    verdict: str
    measured: _LiveSkill
    failing: tuple[bool, ...]


def _gate_failure(
    evidence: tuple[Mapping[LiveKey, _LiveSkill], ...],
    key: SliceKey,
    selected: Selection,
    *,
    factor: float,
    min_n: int,
) -> _GateFailure | None:
    """Every cohort the winner fails, or ``None`` when it passes them all."""
    verdicts = tuple(
        _live_verdict(cohort, key, selected, factor=factor, min_n=min_n)
        for cohort in evidence
    )
    first = next((index for index, found in enumerate(verdicts) if found), None)
    if first is None:
        return None
    return _GateFailure(
        f"{verdicts[first]}{_COHORT_SUFFIXES[first]}",
        evidence[first][(*key, selected.method_id)],
        tuple(found is not None for found in verdicts),
    )


def _replacement_rank(
    key: SliceKey,
    candidate: Selection,
    winner: Selection,
    evidence: tuple[Mapping[LiveKey, _LiveSkill], ...],
    failure: _GateFailure,
    *,
    factor: float,
    min_n: int,
    order: int,
) -> tuple[float, int, int] | None:
    """Rank a candidate on its promise and each cohort against the winner there.

    The candidate's promise must beat the winner's live loss in every cohort
    the winner fails. In each cohort where the candidate is mature it must
    keep its own promise, as either cohort would demote it once it served,
    and beat the winner's loss in that same cohort when the winner fails
    there, or, in the current build, whenever the winner is mature there:
    a pooled failure must not swap in a method the running build already
    serves worse. Each cohort is compared with itself, never with another
    cohort's loss. The rank is the worst of the promise and the mature
    losses.
    """
    promised = _backtest_loss(candidate, key[1])
    winner_key = (*key, winner.method_id)
    failed = [
        cohort[winner_key].loss
        for cohort, fails in zip(evidence, failure.failing, strict=True)
        if fails
    ]
    if promised is None or promised < 0 or promised >= min(failed):
        return None
    score = promised
    for index, (cohort, fails) in enumerate(
        zip(evidence, failure.failing, strict=True)
    ):
        measured = cohort.get((*key, candidate.method_id))
        if measured is None or measured.n < min_n:
            continue
        if measured.loss > factor * promised:
            return None
        rival = cohort.get(winner_key)
        rival_mature = rival is not None and rival.n >= min_n
        if (fails or (index == _CURRENT_BUILD and rival_mature)) and (
            rival is not None and measured.loss >= rival.loss
        ):
            return None
        score = max(score, measured.loss)
    return score, 0 if candidate.method_id == FALLBACK_METHOD else 1, order


def _gate_fallback(
    key: SliceKey,
    selected: Selection,
    choices: tuple[Selection, ...],
    evidence: tuple[Mapping[LiveKey, _LiveSkill], ...],
    failure: _GateFailure,
    *,
    factor: float,
    min_n: int,
) -> Selection | None:
    """The best eligible replacement for a failed winner.

    Candidates are judged cohort by cohort (``evidence``: pooled, then the
    current build) against the winner in the same cohort, so a replacement
    the current build already fails, or serves worse, is never chosen.
    """
    ranked = [
        (rank, candidate)
        for order, candidate in enumerate(choices)
        if candidate.method_id != selected.method_id
        and (
            rank := _replacement_rank(
                key,
                candidate,
                selected,
                evidence,
                failure,
                factor=factor,
                min_n=min_n,
                order=order,
            )
        )
        is not None
    ]
    return min(ranked, key=lambda pair: pair[0])[1] if ranked else None


def apply_live_gate(
    selections: dict[tuple[str, str, str], Selection],
    live: pl.DataFrame,
    *,
    factor: float,
    min_n: int,
    fallbacks: Mapping[SliceKey, Selection] | None = None,
    candidates: Mapping[SliceKey, tuple[Selection, ...]] | None = None,
    eligible_releases: frozenset[str] | EligibleReleases | None = None,
    diagnostics: list[GateVerdict] | None = None,
    current_build: pl.DataFrame | None = None,
) -> dict[tuple[str, str, str], Selection]:
    """Close the self-verification loop: demote methods that underdeliver live.

    A selected method whose realized served MAE exceeds its backtest promise
    can move to an eligible reference only when the quality guard passes.
    Current backtest error is a proxy; mature live reference error can veto
    it. Failed gates with no qualified replacement keep serving and record
    the blocked verdict separately through diagnostics and the live-gate ledger.

    Evidence is pooled across ``eligible_releases`` rather than matched to one
    release, mirroring ``ArtifactStore.load_latest_state``: identity that
    rotates with data volume cannot be a precondition for scoring, or the
    slices that most need watching are the ones that never get watched.
    ``None`` means no ledger filter — every release-tagged row is eligible.
    ``fallbacks`` is a compatibility adapter: its scored candidates obey the
    same quality guard as ``candidates``; unscored fallbacks are rejected.

    ``current_build`` is the same evidence from the running serving build
    alone. Pooling dilutes a serving change with the healthy observations
    served before it, so once the current build has ``min_n`` cases it can
    demote on its own. It never keeps a method the pooled evidence demotes.
    """
    pooled = pooled_live_skill(live, eligible_releases)
    if not pooled:
        return selections
    current = (
        pooled_live_skill(current_build, eligible_releases)
        if current_build is not None
        else {}
    )
    gated = dict(selections)
    evidence = (pooled, current)
    for key, selected in selections.items():
        failure = _gate_failure(evidence, key, selected, factor=factor, min_n=min_n)
        if failure is None:
            continue
        verdict, measured = failure.verdict, failure.measured
        choices = (candidates or {}).get(key, ())
        if fallbacks is not None and key in fallbacks:
            choices = (*choices, fallbacks[key])
        fallback = _gate_fallback(
            key,
            selected,
            choices,
            evidence,
            failure,
            factor=factor,
            min_n=min_n,
        )
        if diagnostics is not None:
            diagnostics.append(
                GateVerdict(
                    *key,
                    selected.method_id,
                    selected.evaluation_id,
                    selected.release_id,
                    "blocked" if fallback is None else "replaced",
                    verdict
                    if fallback is not None
                    else verdict.replace("demoted", "live gate failed for", 1)
                    + _BLOCKED_DETAIL,
                    measured.mae,
                    float(selected.mae or 0.0),
                    measured.n,
                    metric=selection_metric(key[1]),
                    live_loss=measured.loss,
                    backtest_loss=_backtest_loss(selected, key[1]),
                )
            )
        if fallback is None:
            continue
        gated[key] = replace(
            fallback,
            reason=verdict,
        )
    return gated


_BLOCKED_DETAIL = "; replacement blocked: no reference passes quality guard"


def gate_reason(verdict: GateVerdict) -> str:
    """The gate's finding, without what promotion then did about it."""
    return verdict.detail.removesuffix(_BLOCKED_DETAIL)


class LiveGateReview(NamedTuple):
    """The live gate's reading of the current approvals, without promoting.

    ``failures`` are the approved slices the gate fails now, in its own
    words (``gate_reason``). ``unpromised`` are approved slices with live
    evidence but no finite backtest promise in their selection loss (MAE, or
    Brier for a probability), which the gate cannot judge. ``pins`` are the
    ``[predict.methods]`` entries, which it never judges. ``approved``
    counts the gated approvals (pinned slices excluded); ``judged`` those
    the gate can judge: ``min_live_n`` pooled eligible cases and a finite
    promise. ``pending`` are those below the floor, each with its pooled
    eligible case count.
    """

    failures: tuple[GateVerdict, ...]
    unpromised: tuple[LiveKey, ...]
    pins: tuple[tuple[str, str], ...]
    approved: int
    judged: int
    pending: tuple[tuple[LiveKey, int], ...]


def live_gate_review(
    config: Config,
    now: datetime,
    *,
    semantics: Mapping[str, TruthSemantics] | None = None,
    dataset_id: str | None = None,
    snapshot: ApprovalSnapshot | None = None,
    evidence: LiveEvidence | None = None,
    truth: Truth | None = None,
) -> LiveGateReview:
    """The live gate's verdict on the approvals serving resolves now.

    The same functions promotion's gate uses (``live_evidence``,
    ``_eligible_release_ids``, ``apply_live_gate``), on the current
    approvals, with pinned slices left out as promotion leaves them out. A
    promotion first elects from the newest scores, so it may replace a slice
    before gating it; this review does not predict that election. No
    replacement candidates are offered: a failing slice is reported, and
    whether a reference replaces it is promotion's decision.

    The evidence (``evidence``, else ``live_evidence`` over ``truth``) is
    read only when an unpinned approval remains, as in promotion: reading it
    first reported an evidence fault for a review with nothing to judge
    instead of listing its pins (2026-12-17 review).
    """
    snapshot = snapshot or read_approval_snapshot(
        config.artifacts_dir / "releases", as_of=now
    )
    pins = _pins(config)
    approved = {
        key: choice
        for key, choice in _approved_choices(
            config, semantics, dataset_id, snapshot=snapshot
        ).items()
        if key[:2] not in pins
    }
    if not approved:
        return LiveGateReview((), (), tuple(sorted(pins)), 0, 0, ())
    if evidence is None:
        evidence = live_evidence(config, now, truth=truth)
    selections = {key: choice.selection for key, choice in approved.items()}
    eligible = _eligible_release_ids(
        config,
        selections,
        snapshot=snapshot,
        choice_contexts={
            (*key, choice.selection.method_id): choice.context
            for key, choice in approved.items()
        },
    )
    failures: list[GateVerdict] = []
    apply_live_gate(
        selections,
        evidence.pooled,
        current_build=evidence.current_build,
        factor=config.promotion.live_gap_factor,
        min_n=config.promotion.min_live_n,
        eligible_releases=eligible,
        diagnostics=failures,
    )
    pooled = pooled_live_skill(evidence.pooled, eligible)
    promised = {
        (*key, selected.method_id)
        for key, selected in selections.items()
        if _backtest_loss(selected, key[1]) is not None
    }
    unpromised = tuple(
        sorted(
            live_key
            for key, selected in selections.items()
            if (live_key := (*key, selected.method_id)) not in promised
            and live_key in pooled
        )
    )
    counts = {
        (*key, selected.method_id): skill.n
        if (skill := pooled.get((*key, selected.method_id))) is not None
        else 0
        for key, selected in selections.items()
    }
    floor = config.promotion.min_live_n
    pending = tuple(sorted((key, n) for key, n in counts.items() if n < floor))
    judged = sum(1 for key, n in counts.items() if n >= floor and key in promised)
    return LiveGateReview(
        tuple(failures),
        unpromised,
        tuple(sorted(pins)),
        len(selections),
        judged,
        pending,
    )


def no_evidence_reason(
    config: Config,
    scores_dir: Path,
    *,
    dataset_id: str | None = None,
    promoted_fit_unavailable: bool = False,
    fit_failures: Sequence[FitFailure] = (),
    approved_selections: bool = False,
    missing_product_approvals: bool = False,
) -> str:
    """Why serving is degraded: cold start vs invalidated evidence.

    Approved compatible releases survive data-only rebuilds. Without an approval,
    distinguish absent evidence from changed scientific identity so recovery has
    an actionable cause. Caller-supplied selections alone cannot establish approval.

    Only compatible live identities may use the prediction-local fitting
    outcome; missing or invalidated evidence keeps its more actionable reason.
    """
    if missing_product_approvals:
        return "no approved hourly or daily selections; run `backtest --source live` then `report`"
    if approved_selections:
        return (
            describe_fit_failures(fit_failures)
            if fit_failures
            else "approved selections produced no finite hourly or daily forecast from training available at issuance; keep polling"
        )
    # Retry the identity diagnosis once against a fresh directory listing
    # before tolerating missing files, so the diagnosis never reflects a
    # half-pruned directory.
    try:
        found_any, live_datasets, live_configs, live_code_versions = (
            _live_identity_sets(scores_dir, skip_missing=False)
        )
    except FileNotFoundError:
        found_any, live_datasets, live_configs, live_code_versions = (
            _live_identity_sets(scores_dir, skip_missing=True)
        )
    if not found_any:
        return (
            "cold start: no backtest scores exist yet; run "
            "`backtest --source live` then `report` once the archive has folds"
        )
    if not live_datasets:
        return (
            "no live backtest evidence yet (synthetic evidence is never "
            "promoted); keep polling and run `backtest --source live`"
        )
    if code_identity() not in live_code_versions:
        return (
            "implementation changed since the last backtest; re-run "
            "`backtest --source live` then `report`"
        )
    if config_fingerprint(config) not in live_configs:
        return (
            "config changed since the last backtest; re-run "
            "`backtest --source live` then `report`"
        )
    if (dataset_id or dataset_fingerprint(config)) not in live_datasets:
        return (
            "dataset fingerprint changed since the last backtest and no compatible "
            "approval exists; re-run `backtest --source live` "
            "then `report`"
        )
    if fit_failures:
        return describe_fit_failures(fit_failures)
    if promoted_fit_unavailable:
        return (
            "at least one compatible promoted selection could not be fitted "
            "from training available at issuance; keep polling as live issuance "
            "advances, and rebuild "
            "only when newly available truth has not yet been incorporated"
        )
    return (
        "live evidence exists but no promoted release produced a finite hourly "
        "or daily forecast; keep polling"
    )


def degraded_method_for(variable: str, *, rain_prior_available: bool = False) -> str:
    """The method a slice serves when no release evidence covers it."""
    if rain_prior_available and variable in RAIN_AMOUNT_VARIABLES:
        return RAIN_AMOUNT_METHOD
    return FALLBACK_METHOD if variable in RAIN_VARIABLES else DEGRADED_METHOD


def fallback_chain(
    variable: str, *, rain_prior_available: bool = False
) -> tuple[str, ...]:
    """Methods tried, in order, for a row whose selected method abstained."""
    degraded = degraded_method_for(variable, rain_prior_available=rain_prior_available)
    return tuple(dict.fromkeys((degraded, FALLBACK_METHOD)))


def method_for(
    selections: SelectionMap,
    product: str,
    variable: str,
    lead_bucket: str | None,
    config: Config | None = None,
    *,
    issue_time: datetime | None = None,
) -> Selection:
    """The selected method, falling back explicitly when a slice has no scores."""
    if config is not None:
        pinned = _pins(config).get((product, variable))
        if pinned is not None:
            found = (
                selections.get((product, variable, lead_bucket))
                if lead_bucket is not None
                else None
            )
            if found is not None and found.method_id == pinned:
                return replace(
                    found, reason="pinned in config", pinned=True, retained=False
                )
            return Selection(pinned, reason="pinned in config", pinned=True)
    if lead_bucket is not None:
        found = selections.get((product, variable, lead_bucket))
        if found is not None:
            return found
    return Selection(
        degraded_method_for(
            variable,
            rain_prior_available=config is not None
            and config.orographic_prior_at(issue_time) is not None,
        ),
        reason="no backtest evidence for this slice",
    )


def selection_report(selections: SelectionMap) -> pl.DataFrame:
    rows = [
        {
            "product": product,
            "variable": variable,
            "lead_bucket": bucket,
            "method_id": chosen.method_id,
            "n": chosen.n,
            "mae": chosen.mae,
            "reason": chosen.reason,
            "evaluation_id": chosen.evaluation_id,
            "release_id": chosen.release_id,
            "truth_semantics": chosen.truth_semantics,
            "retained": chosen.retained,
        }
        for (product, variable, bucket), chosen in sorted(selections.items())
    ]
    return pl.DataFrame(rows)
