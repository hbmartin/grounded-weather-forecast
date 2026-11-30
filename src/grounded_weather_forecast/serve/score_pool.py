"""Provenance-guarded live score pooling shared by dressing and recalibration.

Only live rows whose config fingerprint and code identity match the running
process may contribute, and hourly pools are additionally scoped to a single
truth semantics — the provenance rules both consumers document.

The dataset need not be byte-identical. Every daily rebuild appends forecasts
and rotates the dataset fingerprint, so requiring an exact match left serving
without residual or recalibration pools from each rebuild until the next
backtest finished. An evaluation scored on a matrix with the same source set
and feature columns is accepted instead — the rule approvals already follow
for data-only rebuilds. Each method's rows come from the newest compatible
evaluation that scored it; evaluations are never mixed for one method.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.signatures import (
    ProductSignature,
    product_signatures,
)
from grounded_weather_forecast.evaluation import (
    code_identity,
    config_fingerprint,
    dataset_fingerprint,
)

_IDENTITY_COLUMNS = (
    "source_kind",
    "evaluation_id",
    "evaluation_created_at",
    "dataset_fingerprint",
    "config_fingerprint",
    "code_version",
)
_SIGNATURE_COLUMNS = ("source_set_json", "feature_set_json")


@dataclass(frozen=True, slots=True)
class _PoolIdentity:
    dataset: str
    configuration: str
    code: str
    signature: ProductSignature | None


@dataclass(frozen=True, slots=True)
class _Evaluation:
    evaluation_id: str
    created_at: datetime | None
    paths: tuple[Path, ...]


def collect_live_pool(
    scores_dir: Path,
    product: str,
    config: Config,
    variable: VariableSpec,
    semantics: TruthSemantics,
    method_ids: frozenset[str],
    *,
    required_columns: frozenset[str],
    pool_columns: tuple[str, ...],
    value_predicate: pl.Expr,
) -> pl.DataFrame | None:
    """Provenance-compatible live rows for one variable, or ``None`` if empty.

    ``value_predicate`` is the consumer's row guard — e.g. non-null point
    predictions for residual dressing, non-null quantile grids for
    recalibration.
    """
    identity = _PoolIdentity(
        dataset=dataset_fingerprint(config),
        configuration=config_fingerprint(config),
        code=code_identity(),
        signature=product_signatures(config).get(product),
    )
    remaining = set(method_ids)
    frames: list[pl.DataFrame] = []
    for evaluation in _compatible_evaluations(
        scores_dir, product, identity, required_columns
    ):
        if not remaining:
            break
        found = [
            frame
            for path in evaluation.paths
            if not (
                frame := _scan_pool(
                    path,
                    identity,
                    evaluation.evaluation_id,
                    variable,
                    semantics if product == "hourly" else None,
                    frozenset(remaining),
                    value_predicate,
                    pool_columns,
                )
            ).is_empty()
        ]
        for frame in found:
            frames.append(frame.select(pool_columns))
        remaining -= {
            m for frame in found for m in frame["method_id"].unique().to_list()
        }
    if not frames:
        return None
    return pl.concat(frames)


def _scan_pool(
    path: Path,
    identity: _PoolIdentity,
    evaluation_id: str,
    variable: VariableSpec,
    semantics: TruthSemantics | None,
    method_ids: frozenset[str],
    value_predicate: pl.Expr,
    pool_columns: tuple[str, ...],
) -> pl.DataFrame:
    lazy = pl.scan_parquet(path).filter(
        (pl.col("source_kind") == "live")
        & (pl.col("config_fingerprint") == identity.configuration)
        & (pl.col("code_version") == identity.code)
        # Legacy files may mix evaluations; only the probed (compatible) one or
        # rows scored on the identical dataset may pass.
        & (
            (pl.col("evaluation_id") == evaluation_id)
            | (pl.col("dataset_fingerprint") == identity.dataset)
        )
        & (pl.col("variable") == variable.name)
        & pl.col("method_id").is_in(sorted(method_ids))
        & value_predicate
    )
    if semantics is not None:
        lazy = lazy.filter(pl.col("semantics") == semantics.value)
    return lazy.select(list(dict.fromkeys((*pool_columns, "method_id")))).collect()


def _compatible_evaluations(
    scores_dir: Path,
    product: str,
    identity: _PoolIdentity,
    required_columns: frozenset[str],
) -> list[_Evaluation]:
    """Compatible evaluations with their score files, newest first.

    A score file holds exactly one evaluation (the writer refuses mixed
    batches), so its first row carries the whole file's identity.
    """
    paths: dict[str, list[Path]] = {}
    created: dict[str, datetime | None] = {}
    for path in sorted(scores_dir.glob(f"scores_{product}_live*.parquet")):
        names = set(pl.read_parquet_schema(path))
        if not names >= required_columns | set(_IDENTITY_COLUMNS):
            continue
        columns = [*_IDENTITY_COLUMNS, *(c for c in _SIGNATURE_COLUMNS if c in names)]
        head = pl.scan_parquet(path).select(columns).head(1).collect()
        if head.is_empty() or not _row_compatible(
            row := head.row(0, named=True), identity
        ):
            continue
        evaluation = str(row["evaluation_id"])
        paths.setdefault(evaluation, []).append(path)
        created[evaluation] = row["evaluation_created_at"]
    evaluations = [
        _Evaluation(evaluation, created[evaluation], tuple(found))
        for evaluation, found in paths.items()
    ]
    return sorted(evaluations, key=_newest_first)


def _newest_first(evaluation: _Evaluation) -> tuple[bool, float]:
    created = evaluation.created_at
    return (created is None, -created.timestamp() if created is not None else 0.0)


def _row_compatible(row: dict[str, object], identity: _PoolIdentity) -> bool:
    if (
        row["source_kind"] != "live"
        or row["config_fingerprint"] != identity.configuration
        or row["code_version"] != identity.code
    ):
        return False
    if row["dataset_fingerprint"] == identity.dataset:
        return True
    recorded = _recorded_signature(row)
    return identity.signature is not None and recorded == identity.signature


def _recorded_signature(row: dict[str, object]) -> ProductSignature | None:
    try:
        sources = json.loads(str(row.get("source_set_json")))
        features = json.loads(str(row.get("feature_set_json")))
    except (ValueError, TypeError):
        return None
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(s, str) and s for s in sources)
        or not isinstance(features, list)
        or not all(isinstance(f, str) and f for f in features)
    ):
        return None
    return (
        frozenset(cast(str, s) for s in sources),
        tuple(cast(str, f) for f in features),
    )
