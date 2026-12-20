"""Identity and persistence for evaluation evidence and promoted releases."""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Final

from grounded_weather_forecast import __version__
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.config import (
    config_fingerprint as config_fingerprint,  # noqa: PLC0414 - compatibility export
)
from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.source_closure import (
    import_closure,
    module_files,
    source_digest,
)
from grounded_weather_forecast.storage import atomic_write_text, locked_path

ACTIVE_RELEASE_FILE = "active_release.json"


def dataset_fingerprint(config: Config) -> str:
    """Fingerprint of the materialized dataset currently in use."""
    manifest = config.dataset.dir / "manifest.json"
    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
    except (FileNotFoundError,):  # noqa: B013 -- project style requires tuple clauses
        return "unknown"
    if not isinstance(raw, dict):
        msg = "dataset manifest must contain a JSON object"
        raise ValueError(msg)
    return str(raw.get("fingerprint", "unknown"))


# The modules that turn a dataset and a config into score rows: the backtest
# engines and the input preparation that feeds them (which matrix, truth grid
# and request), the score frame, every blender, and the dataset build that computes
# truth (approvals carry across datasets with matching source and feature
# signatures, so a changed truth formula needs this identity to rotate even
# though the content-hashed dataset fingerprint changes too). Serving,
# selection, reports and the dashboard read
# that evidence without changing it, so their commits keep it valid; the live
# gate is what catches serving that drifts from its backtest promise.
EVIDENCE_ROOTS: Final = (
    "grounded_weather_forecast.backtest.engine",
    "grounded_weather_forecast.backtest.inputs",
    "grounded_weather_forecast.backtest.minutely",
    "grounded_weather_forecast.backtest.scores",
    "grounded_weather_forecast.blenders.orographic",
    "grounded_weather_forecast.blenders.registry",
    "grounded_weather_forecast.dataset.alignment",
    "grounded_weather_forecast.dataset.evaluation_snapshot",
    "grounded_weather_forecast.dataset.matrix",
    "grounded_weather_forecast.dataset.truth",
)
# Plumbing reachable from the roots that never sets a number: storage probes,
# score publication leases, receipts, progress, outcome codes and run records.
EVIDENCE_BOUNDARY: Final = frozenset(
    {
        "grounded_weather_forecast.backtest.access",
        "grounded_weather_forecast.backtest.outcomes",
        "grounded_weather_forecast.backtest.progress",
        "grounded_weather_forecast.backtest.score_receipt",
        "grounded_weather_forecast.backtest.score_storage",
        "grounded_weather_forecast.runs",
        "grounded_weather_forecast.status",
    }
)


# The code that turns compatible scores into approvals, rooted on the
# evidence roots too so an election identity always covers its evidence.
SELECTION_ROOTS: Final = (
    *EVIDENCE_ROOTS,
    "grounded_weather_forecast.serve.selection",
)
# The code that turns approvals and live inputs into a published document;
# a superset of the selection roots.
SERVING_ROOTS: Final = (
    *SELECTION_ROOTS,
    "grounded_weather_forecast.serve.assemble",
    "grounded_weather_forecast.serve.predict",
    "grounded_weather_forecast.serve.publish",
)
# Managed (rehearsal) issuance adds the policy-input owner, which reads
# journal activations and Lab calibration. Production predict and publish
# never import it, so it has its own identity: rooting it in SERVING_ROOTS
# pulled the journal and Lab catalog into the production ``serving_build``
# that the live gate's current-build cohort filters on (2026-12-20 review).
MANAGED_SERVING_ROOTS: Final = (
    *SERVING_ROOTS,
    "grounded_weather_forecast.policy_inputs",
)


@cache
def closure_identity(roots: tuple[str, ...]) -> str:
    """Version plus a digest of the first-party source reachable from ``roots``.

    Package versions are release labels, not implementation identities: a
    checkout can change blender code several times before the next release.
    The digest covers every first-party module the roots import, stopping at
    the plumbing in ``EVIDENCE_BOUNDARY``.
    """
    modules = module_files(Path(__file__).parent)
    closure = import_closure(modules, roots, EVIDENCE_BOUNDARY)
    return f"{__version__}+{source_digest(modules, closure)[:12]}"


@cache
def code_identity(*extra_roots: str) -> str:
    """The identity of the source that produces evaluation evidence.

    Evidence records the closure of ``EVIDENCE_ROOTS``. ``extra_roots``
    extends it for state that also depends on its own consumer, such as
    e-process wealth on its betting rule.
    """
    return closure_identity((*EVIDENCE_ROOTS, *extra_roots))


def election_identity(config: Config) -> str:
    """What decides an election from compatible scores.

    The selection code (with the evidence code it reads), ``[promotion]`` and
    the ``[predict.methods]`` pins: none changes a score row, so none is in
    the evidence identity, but each can change the approval the same scores
    elect.
    """
    pins = sorted(config.predict.methods.items())
    payload = f"{closure_identity(SELECTION_ROOTS)}|{config.promotion!r}|{pins!r}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def serving_identity() -> str:
    """The build that produced a served document, apart from its approvals.

    Covers the evidence and selection code as well as serving itself.
    """
    return closure_identity(SERVING_ROOTS)


def managed_serving_identity() -> str:
    """The build of a managed (rehearsal) document: serving plus policy inputs."""
    return closure_identity(MANAGED_SERVING_ROOTS)


def active_release_path(artifacts_dir: Path) -> Path:
    """The mutable record of releases in the local serving output."""
    return artifacts_dir / ACTIVE_RELEASE_FILE


def activate_release(artifacts_dir: Path, release_id: str) -> Path:
    """Atomically point current-time serving at an immutable release."""
    path = active_release_path(artifacts_dir)
    atomic_write_text(json.dumps({"release_id": release_id}, indent=2), path)
    return path


def activate_served_document(
    artifacts_dir: Path, release_ids: list[str], output_path: Path
) -> Path:
    """Record the releases in the document visible at the local output path."""
    path = active_release_path(artifacts_dir)
    ids = sorted(set(release_ids))
    payload: dict[str, object] = {
        "release_ids": ids,
        "output_path": str(output_path.absolute()),
    }
    if len(ids) == 1:
        payload["release_id"] = ids[0]
    atomic_write_text(json.dumps(payload, indent=2), path)
    return path


def _identity(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """The complete context under which a scores frame was produced."""

    evaluation_id: str
    created_at: str
    dataset_fingerprint: str
    source_kind: str
    source_set: tuple[str, ...]
    feature_set: tuple[str, ...]
    product: str
    window: str
    semantics: dict[str, str]
    methods: tuple[str, ...]
    code_version: str
    config_fingerprint: str

    @classmethod
    def create(
        cls,
        config: Config,
        *,
        source_kind: str,
        source_set: tuple[str, ...],
        feature_set: tuple[str, ...],
        product: str,
        window: str,
        semantics: dict[str, TruthSemantics],
        methods: tuple[str, ...],
        pinned_dataset: str | None = None,
    ) -> "EvaluationRun":
        stable = {
            "dataset_fingerprint": dataset_fingerprint(config)
            if pinned_dataset is None
            else pinned_dataset,
            "source_kind": source_kind,
            "source_set": list(source_set),
            "feature_set": list(feature_set),
            "product": product,
            "window": window,
            "semantics": {key: value.value for key, value in sorted(semantics.items())},
            "methods": list(methods),
            "code_version": code_identity(),
            "config_fingerprint": config_fingerprint(config),
        }
        created_at = datetime.now(tz=UTC).isoformat()
        return cls(
            evaluation_id=_identity(stable | {"created_at": created_at}),
            created_at=created_at,
            dataset_fingerprint=str(stable["dataset_fingerprint"]),
            source_kind=source_kind,
            source_set=source_set,
            feature_set=feature_set,
            product=product,
            window=window,
            semantics={key: value.value for key, value in semantics.items()},
            methods=methods,
            code_version=str(stable["code_version"]),
            config_fingerprint=config_fingerprint(config),
        )


@dataclass(frozen=True, slots=True)
class ModelRelease:
    """Promoted serving choices tied to compatible evaluation evidence."""

    release_id: str
    promoted_at: str
    dataset_fingerprint: str
    config_fingerprint: str
    evaluation_ids: tuple[str, ...]
    evaluation_contexts: tuple[dict[str, object], ...]
    training_cutoff: str | None
    selections: dict[str, dict[str, object]]
    # Publication becomes an approval only after its separate event commits.
    # This transport marker deliberately does not participate in content identity.
    approval_required: bool = True

    @classmethod
    def create(
        cls,
        *,
        dataset: str,
        configuration: str,
        evaluation_ids: tuple[str, ...],
        evaluation_contexts: tuple[dict[str, object], ...],
        training_cutoff: datetime | None,
        selections: dict[str, dict[str, object]],
        promoted_at: datetime | None = None,
    ) -> "ModelRelease":
        promoted = promoted_at or datetime.now(tz=UTC)
        stable = {
            "dataset_fingerprint": dataset,
            "config_fingerprint": configuration,
            "evaluation_ids": list(evaluation_ids),
            "evaluation_contexts": evaluation_contexts,
            "training_cutoff": training_cutoff.isoformat() if training_cutoff else None,
            "selections": selections,
        }
        return cls(
            release_id=_identity(stable),
            promoted_at=promoted.isoformat(),
            dataset_fingerprint=dataset,
            config_fingerprint=configuration,
            evaluation_ids=evaluation_ids,
            evaluation_contexts=evaluation_contexts,
            training_cutoff=stable["training_cutoff"],
            selections=selections,
        )

    def write(self, directory: Path) -> Path:
        return self.write_once(directory)[0]

    def write_once(self, directory: Path) -> tuple[Path, bool]:
        """Return whether this process created the immutable release, under lock."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.release_id}.json"
        with locked_path(path):
            created = not path.exists()
            if created:
                atomic_write_text(json.dumps(asdict(self), indent=2), path)
        return path, created
