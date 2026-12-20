"""Select one provenance-compatible live evaluation per calibration method."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import polars as pl

from grounded_weather_forecast.backtest.score_receipt import (
    ScoreReceipt,
    TruthPrefix,
    read_receipt,
    truth_prefix,
)
from grounded_weather_forecast.backtest.splits import score_truth_known_at
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    TruthSemantics,
    VariableSpec,
)
from grounded_weather_forecast.dataset.matrix import truth_column_for
from grounded_weather_forecast.dataset.signatures import ProductSignature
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


class CalibrationIntegrityError(ValueError):
    """Frozen or receipted calibration failed integrity or compatibility checks."""


def fails_closed(context: "PoolContext | None", exc: BaseException) -> bool:
    """Whether a calibration fault must propagate instead of disabling calibration.

    Managed and replayed calibration (frozen pools, or a context collecting
    receipts) fail closed on integrity and provenance faults. Ordinary
    serving has neither, and keeps falling back to bare points rather than
    failing the hourly predict or publish (2026-12-20 review of #263).
    """
    return (
        context is not None
        and (context.frozen is not None or context.sources is not None)
        and isinstance(exc, (MixedProvenanceError, CalibrationIntegrityError))
    )


type PoolKey = tuple[str, str, str, frozenset[str], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class FrozenPool:
    """A previously qualified query result with its actual receipt time."""

    dataset: str
    available_at: datetime
    frame: pl.DataFrame
    evaluations: tuple[str, ...] = ()
    signature: ProductSignature | None = None
    checksum: str = field(init=False)

    def __post_init__(self) -> None:
        if self.available_at.utcoffset() is None:
            raise ValueError("calibration time must be aware")
        object.__setattr__(self, "checksum", self.fingerprint())

    def fingerprint(self) -> str:
        return hashlib.sha256(self.frame.rechunk().serialize()).hexdigest()


@dataclass(frozen=True, slots=True)
class PoolContext:
    dataset: str
    signature: ProductSignature | None
    truth: pl.DataFrame
    issuance: datetime
    historical: bool
    frozen: Mapping[PoolKey, FrozenPool] | None = None
    sources: dict[str, datetime] | None = field(default=None, compare=False, repr=False)
    _prefixes: dict[tuple[str, str, bool], TruthPrefix | None] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def cached_truth_prefix(
        self, *, daily: bool, column: str, through: str
    ) -> TruthPrefix | None:
        key = (column, through, daily)
        if key not in self._prefixes:
            self._prefixes[key] = truth_prefix(
                self.truth, daily=daily, column=column, through=through
            )
        return self._prefixes[key]


@dataclass(frozen=True, slots=True)
class _EvaluationFile:
    path: Path
    evaluation_id: str
    dataset: str
    created_at: datetime
    stat: tuple[int, ...]


def _file_stat(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _frozen_pool(context: PoolContext, key: PoolKey) -> pl.DataFrame | None:
    if context.frozen is None:
        return None
    method_ids, pool_columns = key[3:]
    frozen = context.frozen.get(key)
    if frozen is None:
        return None
    if (
        frozen.dataset != context.dataset
        or frozen.available_at > context.issuance
        or frozen.fingerprint() != frozen.checksum
        or (frozen.signature is not None and frozen.signature != context.signature)
        or "method_id" not in frozen.frame.columns
        or not set(frozen.frame["method_id"]) <= method_ids
        or tuple(frozen.frame.columns) != pool_columns
    ):
        raise CalibrationIntegrityError("changed or incompatible frozen calibration")
    return frozen.frame.select(pool_columns)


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
    context: PoolContext | None = None,
) -> pl.DataFrame | None:
    """Collect the newest usable evaluation for each method, across all buckets."""
    if context is not None and context.frozen is not None:
        return _frozen_pool(
            context, (product, variable.name, semantics.value, method_ids, pool_columns)
        )
    dataset = context.dataset if context is not None else dataset_fingerprint(config)
    predicates = (
        (pl.col("source_kind") == "live")
        & (pl.col("config_fingerprint") == config_fingerprint(config))
        & (pl.col("code_version") == code_identity())
    )
    if context is not None:
        predicates &= pl.col("evaluation_created_at") <= context.issuance
    effective = semantics if product == "hourly" else TruthSemantics.INSTANTANEOUS
    column = truth_column_for(variable, effective)
    evaluations = _compatible_evaluations(
        scores_dir, product, dataset, predicates, required_columns, context, column
    )
    cases = predicates & (pl.col("variable") == variable.name) & value_predicate
    if product == "hourly":
        cases &= pl.col("semantics") == effective.value
    if context is not None and context.historical:
        cases &= (pl.col("issue_time") <= context.issuance) & (
            score_truth_known_at(product, config.station.timezone) <= context.issuance
        )
    remaining = set(method_ids)
    frames: list[pl.DataFrame] = []
    strict_sources = context is not None and context.sources is not None
    for fragments in evaluations:
        if not remaining:
            break
        wanted = cases & pl.col("method_id").is_in(sorted(remaining))
        found = [
            _collect_fragment(fragment, wanted, pool_columns, strict=strict_sources)
            for fragment in fragments
        ]
        for fragment, frame in zip(fragments, found, strict=True):
            if frame is not None and not frame.is_empty():
                if context is not None and context.sources is not None:
                    receipt = read_receipt(fragment.path, strict_io=True)
                    try:
                        current_stat = _file_stat(fragment.path)
                    except (FileNotFoundError,) as exc:  # noqa: B013
                        raise CalibrationIntegrityError(
                            "changed calibration receipt"
                        ) from exc
                    if (
                        not receipt
                        or receipt.evaluation_id != fragment.evaluation_id
                        or receipt.published_at > context.issuance
                        or current_stat != fragment.stat
                    ):
                        raise CalibrationIntegrityError("changed calibration receipt")
                    context.sources[receipt.evaluation_id] = receipt.published_at
                remaining.difference_update(frame["method_id"].to_list())
                frames.append(frame.select(pool_columns))
    return pl.concat(frames) if frames else None


def _collect_fragment(
    fragment: _EvaluationFile,
    predicate: pl.Expr,
    columns: tuple[str, ...],
    *,
    strict: bool = False,
) -> pl.DataFrame | None:
    try:
        if _file_stat(fragment.path) != fragment.stat:
            if strict:
                raise CalibrationIntegrityError("changed calibration receipt")
            return None
        frame = (
            pl.scan_parquet(fragment.path, glob=False)
            .filter(
                predicate
                & (pl.col("evaluation_id") == fragment.evaluation_id)
                & (pl.col("dataset_fingerprint") == fragment.dataset)
                & (pl.col("evaluation_created_at") == fragment.created_at)
            )
            .select(list(dict.fromkeys((*columns, "method_id"))))
            .collect()
        )
        if _file_stat(fragment.path) != fragment.stat:
            if strict:
                raise CalibrationIntegrityError("changed calibration receipt")
            return None
        return frame
    except (FileNotFoundError,) as exc:  # noqa: B013 -- project exception style
        if strict:
            raise CalibrationIntegrityError("changed calibration receipt") from exc
        return None


def _compatible_evaluations(
    scores_dir: Path,
    product: str,
    dataset: str,
    predicate: pl.Expr,
    required_columns: frozenset[str],
    context: PoolContext | None,
    truth_column: str,
) -> list[list[_EvaluationFile]]:
    groups: dict[tuple[str, str, datetime], list[_EvaluationFile]] = {}
    for path in sorted(scores_dir.glob(f"scores_{product}_live*.parquet")):
        for item in _compatible_file(
            path, product, dataset, predicate, required_columns, context, truth_column
        ):
            groups.setdefault(
                (item.evaluation_id, item.dataset, item.created_at), []
            ).append(item)
    return [
        groups[key]
        for key in sorted(
            groups, key=lambda key: (key[2], key[0], key[1]), reverse=True
        )
    ]


def _assert_single_file_provenance(lazy: pl.LazyFrame, path: Path) -> None:
    kinds = (
        lazy.select(pl.col("source_kind").drop_nulls().unique())
        .collect(engine="streaming")["source_kind"]
        .to_list()
    )
    if len(kinds) > 1:
        msg = f"score file {path.name} mixes source kinds {sorted(map(str, kinds))}"
        raise MixedProvenanceError(msg)


def _collect_compatible_rows(
    rows: pl.LazyFrame,
    path: Path,
    stat: tuple[int, ...],
    dataset: str,
    context: PoolContext | None,
    receipt: ScoreReceipt | None,
    truth_column: str,
) -> list[_EvaluationFile]:
    return [
        _EvaluationFile(path, evaluation_id, fingerprint, created, stat)
        for row in rows.collect(engine="streaming").iter_rows(named=True)
        if isinstance(evaluation_id := row["evaluation_id"], str)
        and isinstance(created := row["evaluation_created_at"], datetime)
        and isinstance(fingerprint := row["dataset_fingerprint"], str)
        and (receipt is None or created <= receipt.published_at)
        and (
            fingerprint == dataset
            or _compatible_truth(row, context, receipt, truth_column)
        )
    ]


def _compatible_file(
    path: Path,
    product: str,
    dataset: str,
    predicate: pl.Expr,
    required_columns: frozenset[str],
    context: PoolContext | None,
    truth_column: str,
) -> list[_EvaluationFile]:
    strict_io = context is not None and context.sources is not None
    try:
        stat = _file_stat(path)
        lazy = pl.scan_parquet(path, glob=False)
        names = set(lazy.collect_schema().names())
        required = required_columns | set(_IDENTITY_COLUMNS)
        if context is not None and context.historical:
            required |= {"issue_time", "valid_time"}
        if not names >= required:
            return []
        if strict_io:
            # Managed calibration fails closed on a file that mixes source
            # kinds. Ordinary serving keeps the filename provenance and skips
            # this full source_kind scan of every live score file.
            _assert_single_file_provenance(lazy, path)
        receipt = (
            read_receipt(path, strict_io=strict_io) if context is not None else None
        )
        if context is not None and context.historical and receipt is None:
            return []
        if receipt is not None and (
            receipt.product != product
            or (context is not None and receipt.published_at > context.issuance)
        ):
            return []
        columns = [
            *_IDENTITY_COLUMNS,
            *(name for name in _SIGNATURE_COLUMNS if name in names),
        ]
        rows = lazy.filter(predicate).select(columns)
        if receipt is not None:
            # The token belongs to the atomic, single-evaluation writer.
            rows = rows.filter(pl.col("evaluation_id") == receipt.evaluation_id).head(1)
        else:
            rows = rows.filter(pl.col("dataset_fingerprint") == dataset).unique()
        found = _collect_compatible_rows(
            rows, path, stat, dataset, context, receipt, truth_column
        )
        if _file_stat(path) != stat:
            if strict_io:
                raise CalibrationIntegrityError("changed calibration receipt")
            return []
        return found
    except (FileNotFoundError,) as exc:  # noqa: B013 -- project exception style
        if strict_io:
            raise CalibrationIntegrityError("changed calibration receipt") from exc
        return []


def _compatible_truth(
    row: dict[str, object],
    context: PoolContext | None,
    receipt: ScoreReceipt | None,
    column: str,
) -> bool:
    if context is None or receipt is None or context.signature is None:
        return False
    prefix = receipt.prefixes.get(column)
    if prefix is None:
        return False
    if context.historical and receipt.product != "daily":
        try:
            through_dt = datetime.fromisoformat(prefix.through)
        except (ValueError,):  # noqa: B013
            return False
        if through_dt.utcoffset() is None or through_dt.astimezone(
            UTC
        ) > context.issuance.astimezone(UTC):
            return False
    return (
        _recorded_signature(row) == context.signature
        and context.cached_truth_prefix(
            daily=receipt.product == "daily",
            column=column,
            through=prefix.through,
        )
        == prefix
    )


def _recorded_signature(row: dict[str, object]) -> ProductSignature | None:
    try:
        sources = json.loads(str(row.get("source_set_json")))
        features = json.loads(str(row.get("feature_set_json")))
    except (ValueError, TypeError):
        return None
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(source, str) and source for source in sources)
        or not isinstance(features, list)
        or not all(isinstance(feature, str) and feature for feature in features)
    ):
        return None
    return frozenset(cast(str, source) for source in sources), tuple(
        cast(str, feature) for feature in features
    )
