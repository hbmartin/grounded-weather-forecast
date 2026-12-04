"""Choose attributable backtest comparisons for daily served-quality samples."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import TYPE_CHECKING, cast

import polars as pl

from grounded_weather_forecast.config import config_fingerprint
from grounded_weather_forecast.evaluation import code_identity
from grounded_weather_forecast.serve.approvals import (
    aware_timestamp,
    read_approval_snapshot,
)
from grounded_weather_forecast.serve.evidence import (
    CONTEXT_COLUMNS,
    ContextAccumulator,
)
from grounded_weather_forecast.serve.provenance import (
    selection_code_version,
    selection_dataset_fingerprint,
    selection_truth_semantics,
)

if TYPE_CHECKING:
    from grounded_weather_forecast.config import Config

BACKTEST_PROVENANCE = pl.Schema(
    {
        "backtest_evaluation_id": pl.String(),
        "backtest_evaluation_created_at": pl.Datetime("us", "UTC"),
        "backtest_dataset_fingerprint": pl.String(),
        "backtest_config_fingerprint": pl.String(),
        "backtest_code_version": pl.String(),
    }
)
_COMPARISON_SCHEMA = pl.Schema({"backtest_mae": pl.Float64(), **BACKTEST_PROVENANCE})
_SLICE = ("variable", "semantics", "lead_bucket", "method_id")
_SCORE_COLUMNS = {
    "product",
    "evaluation_id",
    "evaluation_created_at",
    "dataset_fingerprint",
    "y_true",
    "y_pred",
    *_SLICE,
    *CONTEXT_COLUMNS,
}
type Slice = tuple[str, str, str, str]
type EvaluationKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class _Evaluation:
    context: Mapping[str, object]
    created_at: datetime
    dataset: str
    configuration: str
    code: str

    @classmethod
    def read(cls, context: Mapping[str, object]) -> "_Evaluation | None":
        created_at = aware_timestamp(context.get("evaluation_created_at"))
        fields = tuple(
            context.get(name)
            for name in ("dataset_fingerprint", "config_fingerprint", "code_version")
        )
        if (
            created_at is None
            or context.get("source_kind") != "live"
            or any(
                not isinstance(value, str) or value in {"", "None", "unknown"}
                for value in fields
            )
        ):
            return None
        dataset, configuration, code = cast(tuple[str, str, str], fields)
        return cls(context, created_at, dataset, configuration, code)

    def values(self, evaluation_id: str, mae: float) -> dict[str, object]:
        return {
            "backtest_mae": mae,
            "backtest_evaluation_id": evaluation_id,
            "backtest_evaluation_created_at": self.created_at,
            "backtest_dataset_fingerprint": self.dataset,
            "backtest_config_fingerprint": self.configuration,
            "backtest_code_version": self.code,
        }


def _recorded_context_matches(
    recorded: object, evaluation: _Evaluation, variable: str, semantics: str
) -> bool:
    if not isinstance(recorded, dict):
        return False
    context = evaluation.context
    return (
        all(
            recorded.get(name) == context.get(name)
            for name in ("evaluation_id", "dataset_fingerprint", *CONTEXT_COLUMNS)
        )
        and aware_timestamp(recorded.get("evaluation_created_at"))
        == evaluation.created_at
        and isinstance(semantic_map := recorded.get("semantics"), dict)
        and semantic_map.get(variable) == semantics
    )


def _release_evaluation(
    release: Mapping[str, object],
    product: str,
    slice_key: Slice,
    evaluations: Mapping[EvaluationKey, _Evaluation],
) -> str | None:
    variable, semantics, bucket, method = slice_key
    selections = release.get("selections")
    contexts = release.get("evaluation_contexts")
    ids = release.get("evaluation_ids")
    if (
        not isinstance(selections, dict)
        or not isinstance(contexts, list)
        or not isinstance(ids, list)
    ):
        return None
    raw_selection = selections.get(f"{product}.{variable}.{bucket}")
    if not isinstance(raw_selection, dict):
        return None
    selected = cast(Mapping[str, object], raw_selection)
    if (
        selected.get("method_id") != method
        or selected.get("legacy_context_missing") is True
        or not isinstance(evaluation_id := selected.get("evaluation_id"), str)
        or evaluation_id not in ids
        or (evaluation := evaluations.get((product, evaluation_id))) is None
        or selection_truth_semantics(release, selected, variable) != semantics
        or selection_dataset_fingerprint(release, selected) != evaluation.dataset
        or selection_code_version(release, selected) != evaluation.code
        or release.get("config_fingerprint") != evaluation.configuration
    ):
        return None
    recorded = [
        ctx
        for ctx in contexts
        if isinstance(ctx, dict) and ctx.get("evaluation_id") == evaluation_id
    ]
    if recorded and all(
        _recorded_context_matches(ctx, evaluation, variable, semantics)
        for ctx in recorded
    ):
        return evaluation_id
    return None


@dataclass(frozen=True, slots=True)
class ComparisonFault:
    product: str
    filename: str
    reason: str


class InvalidScoreComparisonError(ValueError):
    """A live score board cannot safely identify or supply comparisons."""


def _has_evaluation_identity(scores: pl.DataFrame) -> bool:
    if "evaluation_id" not in scores.columns:
        return False
    ids = scores["evaluation_id"].drop_nulls()
    if ids.is_empty():
        return False
    if ids.dtype.base_type() not in {pl.String, pl.Categorical, pl.Enum}:
        raise InvalidScoreComparisonError("evaluation_id must contain strings")
    return not ids.is_in(["", "unknown"]).all()


@dataclass(slots=True)
class ServedComparisonCatalog:
    """Keep only evaluation metadata and per-slice loss sums during reporting."""

    products: set[str] = field(default_factory=set)
    failures: list[ComparisonFault] = field(default_factory=list)
    _contexts: ContextAccumulator = field(default_factory=ContextAccumulator)
    _metrics: dict[EvaluationKey, dict[Slice, tuple[float, int]]] = field(
        default_factory=dict
    )

    def mark_incomplete(self, product: str, filename: str, reason: str) -> None:
        """Record realized metrics even when the available backtests are uncertain."""
        self.products.add(product)
        self.failures.append(ComparisonFault(product, filename, reason))

    def add_live_scores(
        self,
        product: str,
        scores: pl.DataFrame,
        *,
        allow_unidentified_legacy: bool = False,
    ) -> None:
        self.products.add(product)
        if scores.is_empty():
            return
        if not _has_evaluation_identity(scores):
            if allow_unidentified_legacy:
                return
            raise InvalidScoreComparisonError("missing evaluation_id")
        if missing := _SCORE_COLUMNS.difference(scores.columns):
            raise InvalidScoreComparisonError(
                f"missing comparison columns: {', '.join(sorted(missing))}"
            )
        scores = (
            scores.select(sorted(_SCORE_COLUMNS))
            .filter(
                (pl.col("product") == product)
                & (pl.col("source_kind") == "live")
                & pl.col("evaluation_id").is_not_null()
                & ~pl.col("evaluation_id").is_in(["", "unknown"])
            )
            .with_columns(pl.col("semantics").fill_null("inst"))
        )
        # Register newer boards even if a requested method or bucket is absent.
        staged: dict[EvaluationKey, dict[Slice, tuple[float, int]]] = {
            (product, evaluation_id): {}
            for evaluation_id in scores["evaluation_id"].unique()
        }
        sums = (
            scores.filter(pl.col("y_true").is_finite() & pl.col("y_pred").is_not_null())
            .drop_nulls(_SLICE)
            .group_by("evaluation_id", *_SLICE)
            .agg(
                (pl.col("y_pred") - pl.col("y_true")).abs().sum().alias("loss"),
                pl.len(),
            )
        )
        for (
            evaluation_id,
            variable,
            semantics,
            bucket,
            method,
            loss,
            count,
        ) in sums.iter_rows():
            key = (product, evaluation_id)
            slice_key = (variable, semantics, bucket, method)
            prior_loss, prior_count = self._metrics.get(key, {}).get(
                slice_key, (0.0, 0)
            )
            staged[key][slice_key] = (prior_loss + loss, prior_count + count)
        # Complete the file's Polars operations before committing its metrics.
        self._contexts.add(scores)
        for key, metrics in staged.items():
            self._metrics.setdefault(key, {}).update(metrics)

    def _evaluations(self, now: datetime) -> dict[EvaluationKey, _Evaluation]:
        contexts = {
            str(payload["evaluation_id"]): evaluation
            for payload in self._contexts.payloads()
            if (evaluation := _Evaluation.read(payload)) is not None
            and evaluation.created_at <= now
        }
        return {key: contexts[key[1]] for key in self._metrics if key[1] in contexts}

    def compare(
        self, config: "Config", served: pl.DataFrame, now: datetime
    ) -> pl.DataFrame:
        if served.is_empty():
            return served
        served = served.filter(pl.col("product").is_in(sorted(self.products)))
        if served.is_empty():
            return served
        evaluations = self._evaluations(now)
        releases = (
            _recorded_releases(config, now)
            if evaluations and served["release_id"].is_not_null().any()
            else {}
        )
        current_code = code_identity()
        configuration = config_fingerprint(config)
        newest: dict[tuple[str, str], str] = {}
        for (product, evaluation_id), evaluation in sorted(
            evaluations.items(), key=lambda entry: (entry[1].created_at, entry[0][1])
        ):
            if (
                evaluation.configuration == configuration
                and evaluation.code == current_code
            ):
                # A daily report may cover several historical served datasets.
                newest[(product, evaluation.dataset)] = evaluation_id

        incomplete_products = {fault.product for fault in self.failures}
        comparisons: list[dict[str, object]] = []
        for (
            product,
            variable,
            semantics,
            bucket,
            method,
            dataset,
            release_id,
        ) in served.select(
            "product",
            "variable",
            "truth_semantics",
            "lead_bucket",
            "method_id",
            "dataset_fingerprint",
            "release_id",
        ).iter_rows():
            if product in incomplete_products:
                comparisons.append({})
                continue
            slice_key = (variable, semantics, bucket, method)
            evaluation_id = (
                newest.get((product, dataset))
                if release_id is None
                else _release_evaluation(
                    releases.get(release_id, {}), product, slice_key, evaluations
                )
            )
            if evaluation_id is None:
                comparisons.append({})
                continue
            key = (product, evaluation_id)
            loss, count = self._metrics[key].get(slice_key, (0.0, 0))
            comparisons.append(
                evaluations[key].values(evaluation_id, loss / count)
                if count and isfinite(loss)
                else {}
            )
        return served.hstack(pl.DataFrame(comparisons, schema=_COMPARISON_SCHEMA))


def _recorded_releases(config: "Config", now: datetime) -> dict[str, dict[str, object]]:
    # The served history supplies the release id. Read the immutable snapshot
    # as attribution even if that release is no longer approved for new issues.
    snapshot = read_approval_snapshot(config.artifacts_dir / "releases", as_of=now)
    return {
        release_id: release
        for release in snapshot.releases
        if isinstance(release_id := release.get("release_id"), str)
        and (published := aware_timestamp(release.get("promoted_at"))) is not None
        and published <= now
    }
