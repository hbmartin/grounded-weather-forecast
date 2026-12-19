"""Optional single-worker checkpointing around the existing product score engines."""

import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
from filelock import FileLock

from grounded_weather_forecast.backtest.engine import (
    BacktestRequest,
    iter_backtest_scores,
)
from grounded_weather_forecast.backtest.minutely import (
    _PATH_MAX_LEAD_HOURS,
    MinutelyRequest,
    _snapshot_clock,
    iter_minutely_scores,
    minutely_methods,
)
from grounded_weather_forecast.backtest.score_receipt import (
    evaluation_truth_prefixes,
    receipt_path,
)
from grounded_weather_forecast.backtest.scores import (
    COMPACT_SCORES_SCHEMA,
    SCORES_SCHEMA,
    empty_scores,
    write_score_batches,
)
from grounded_weather_forecast.backtest.splits import (
    Fold,
    daily_truth_known_at,
    fold_plans,
    holdout_fold,
    hourly_truth_known_at,
    minutely_truth_known_at,
)
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.dataset.matrix import (
    assert_single_kind,
    matrix_feature_columns,
    matrix_sources,
)
from grounded_weather_forecast.evaluation import EvaluationRun, dataset_fingerprint
from grounded_weather_forecast.journal import (
    Event,
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.lab_catalog import Artifact, Evaluation, run
from grounded_weather_forecast.storage import stage_parquet

type Request = BacktestRequest | MinutelyRequest


@dataclass(frozen=True)
class ProductRun:
    evaluation: EvaluationRun
    scores: pl.DataFrame
    reused: int
    manifest: int


def _timeline(
    matrix: pl.DataFrame, request: Request, config: Config, truth: pl.DataFrame | None
) -> list[Fold]:
    if isinstance(request, MinutelyRequest):
        if truth is None or truth.is_empty():
            raise JournalError("minute truth grid required")
        clock = _snapshot_clock(
            matrix.filter(pl.col("lead_hours") <= _PATH_MAX_LEAD_HOURS).sort(
                "issue_time", "lead_hours"
            )
        )
        return fold_plans(
            clock["issue_time"],
            minutely_truth_known_at(clock),
            config.backtest,
            request.window,
        )
    known = (
        daily_truth_known_at(matrix, config.station.timezone)
        if request.daily
        else hourly_truth_known_at(matrix)
    )
    if request.holdout_start is not None:
        fold = holdout_fold(matrix["issue_time"], known, request.holdout_start)
        return [fold] if fold else []
    return fold_plans(matrix["issue_time"], known, config.backtest, request.window)


def _evaluation(
    matrix: pl.DataFrame, request: Request, config: Config
) -> EvaluationRun:
    if isinstance(request, MinutelyRequest):
        product = "minutely"
        methods = tuple(method.method_id for method in minutely_methods())
        semantics = dict.fromkeys(request.variables, TruthSemantics.INSTANTANEOUS)
    else:
        product = "daily" if request.daily else "hourly"
        methods = request.methods
        semantics = {v.name: request.semantics_for(v) for v in request.variables}
    if (
        not methods
        or len(set(methods)) != len(methods)
        or len(semantics) != len(request.variables)
    ):
        raise JournalError("empty or duplicate evaluation scope")
    return EvaluationRun.create(
        config,
        source_kind=assert_single_kind(matrix),
        source_set=matrix_sources(matrix),
        feature_set=matrix_feature_columns(matrix),
        product=product,
        window=request.window,
        semantics=semantics,
        methods=methods,
    )


def _fingerprint(frame: pl.DataFrame) -> str:
    return hashlib.sha256(frame.rechunk().serialize()).hexdigest()


def _work(
    evaluation: EvaluationRun,
    request: Request,
    matrix: pl.DataFrame,
    config: Config,
    fold: Fold,
    minute_key: str | None,
) -> str:
    # Absolute indexes and full ordered rows include masks, withheld truth and sibling features.
    content = minute_key or [
        _fingerprint(matrix[fold.train_rows]),
        _fingerprint(matrix[fold.test_rows]),
    ]
    identity = asdict(evaluation)
    for key in ("evaluation_id", "created_at", "dataset_fingerprint"):
        del identity[key]
    return digest(
        encode(
            [
                1,
                pl.__version__,
                identity,
                repr(request),
                repr(config.backtest),
                config.station.timezone,
                repr(config.orographic_prior_at(fold.origin)),
                utc(fold.origin),
                digest(fold.train_rows.tobytes()),
                digest(fold.test_rows.tobytes()),
                content,
            ]
        )
    )


def _check(frame: pl.DataFrame, evaluation: EvaluationRun, origin: datetime) -> None:
    if frame.schema != SCORES_SCHEMA:
        raise JournalError("unexpected score schema")
    if frame.is_empty():
        return
    if frame.select(
        "product", "source_kind", "fold_origin", "code_version", "config_fingerprint"
    ).unique().rows() != [
        (
            evaluation.product,
            evaluation.source_kind,
            origin,
            evaluation.code_version,
            evaluation.config_fingerprint,
        )
    ]:
        raise JournalError("changed fold provenance")
    if (
        not set(frame["method_id"]) <= set(evaluation.methods)
        or not set(frame["variable"]) <= evaluation.semantics.keys()
    ):
        raise JournalError("unexpected method or variable")
    if (
        frame.select("method_id", "variable", "issue_time", "valid_time")
        .is_duplicated()
        .any()
    ):
        raise JournalError("duplicate scored cases")


def _register_partition(
    lab: Journal, root: Path, key: str, frame: pl.DataFrame, origin: datetime
) -> None:
    temp = stage_parquet(frame, root / "partition.parquet")
    try:
        with lab.lock():
            artifact = Artifact.read(temp).retain(lab)
            data = {
                "artifact": asdict(artifact),
                "rows": frame.height,
                "origin": utc(origin),
                "computation": frame["evaluation_id"][0] if frame.height else None,
                "cases": _cases(frame),
            }
            lab.commit([Fact.json(key, "partitions", "partition", data)])
    finally:
        temp.unlink(missing_ok=True)


def _cases(frame: pl.DataFrame) -> str:
    return digest(
        frame.select("variable", "method_id", "issue_time", "valid_time")
        .write_json()
        .encode()
    )


def _partition(
    lab: Journal,
    work: str,
    evaluation: EvaluationRun,
    origin: datetime,
    score: Callable[[], pl.DataFrame],
) -> tuple[pl.DataFrame, bool]:
    root = lab.path.parent / "partitions"
    root.mkdir(mode=0o700, exist_ok=True)
    key = "partition/" + work
    with FileLock(root / (work + ".lock"), timeout=3):
        event = lab.get(key)
        if event:
            data = event.data()
            artifact = Artifact(**data["artifact"]).local(lab)
            artifact.verify()
            frame = pl.read_parquet(artifact.path, glob=False)
            artifact.verify()
            if (
                data["origin"] != utc(origin)
                or data["cases"] != _cases(frame)
                or data["rows"] != frame.height
                or (
                    frame.height
                    and set(frame["evaluation_id"]) != {data["computation"]}
                )
            ):
                raise JournalError("changed partition count")
            _check(frame, evaluation, origin)
        else:
            frame = score()
            _check(frame, evaluation, origin)
            _register_partition(lab, root, key, frame, origin)
        materialized = frame.with_columns(
            pl.lit(evaluation.evaluation_id).alias("evaluation_id"),
            pl.lit(datetime.fromisoformat(evaluation.created_at)).alias(
                "evaluation_created_at"
            ),
            pl.lit(evaluation.dataset_fingerprint).alias("dataset_fingerprint"),
        )
        return materialized.cast(SCORES_SCHEMA), event is not None


def _compute(
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    origin: datetime,
    truth: pl.DataFrame | None,
) -> pl.DataFrame:
    planned: list[pl.DataFrame] = []

    def expect(variable: str, method: str, keys: pl.DataFrame) -> None:
        planned.append(
            keys.select(
                pl.lit(variable).alias("variable"),
                pl.lit(method).alias("method_id"),
                "issue_time",
                "valid_time",
            )
        )

    if isinstance(request, MinutelyRequest):
        if truth is None:
            raise JournalError("missing minute truth")
        batches = list(
            iter_minutely_scores(
                matrix, truth, request, config, only_origin=origin, planned=expect
            )
        )
    else:
        batches = list(
            iter_backtest_scores(
                matrix, request, config, only_origin=origin, planned=expect
            )
        )
    scores = pl.concat(batches).cast(SCORES_SCHEMA) if batches else empty_scores()
    if (not planned and scores.height) or (
        planned and _cases(pl.concat(planned)) != _cases(scores)
    ):
        raise JournalError("incomplete or reordered fold coverage")
    return scores


def retained_partitions(lab: Journal) -> tuple[Artifact, ...]:
    """Verify every retained manifest and protect incomplete work for resumption."""
    lab.require("lab")
    end = lab.position()
    work: dict[str, tuple[Artifact, int]] = {}
    for event in lab.scan(stream="partitions", through=end):
        data = event.data()
        artifact = Artifact(**data["artifact"]).local(lab)
        artifact.verify()
        work[event.fact.token.removeprefix("partition/")] = artifact, data["rows"]
    for event in lab.scan(stream="manifests", through=end):
        manifest = event.data()
        keys = manifest["work"]
        if not keys or len(set(keys)) != len(keys) or not work.keys() >= set(keys):
            raise JournalError("incomplete retained fold manifest")
        if [work[key][1] for key in keys] != manifest["rows"]:
            raise JournalError("inconsistent retained fold counts")
    return tuple(dict.fromkeys(artifact for artifact, _ in work.values()))


def evaluate(
    lab: Journal,
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    *,
    truth: pl.DataFrame | None = None,
    after_fold: Callable[[int], None] | None = None,
) -> ProductRun:
    """Score the frozen timeline. Publish a complete manifest only after the final fold."""
    lab.require("lab")
    if matrix.is_empty():
        raise JournalError("empty evaluation input")
    evaluation = _evaluation(matrix, request, config)
    folds = _timeline(matrix, request, config, truth)
    if not folds:
        raise JournalError("no eligible folds")
    minute_key = (
        digest(encode([_fingerprint(matrix), _fingerprint(truth)]))
        if isinstance(request, MinutelyRequest) and truth is not None
        else None
    )
    plan = [_work(evaluation, request, matrix, config, f, minute_key) for f in folds]
    if len(set(plan)) != len(folds):
        raise JournalError("overlapping work plan")
    lab.commit(
        [
            Fact.json(
                "plan/" + evaluation.evaluation_id,
                "plans",
                "planned",
                {
                    "evaluation": asdict(evaluation),
                    "work": plan,
                    "origins": [utc(f.origin) for f in folds],
                },
            )
        ]
    )
    frames = []
    reused = 0
    for fold, key in zip(folds, plan, strict=True):

        def compute(origin: datetime = fold.origin) -> pl.DataFrame:
            return _compute(matrix, request, config, origin, truth)

        frame, cached = _partition(lab, key, evaluation, fold.origin, compute)
        frames.append(frame)
        reused += int(cached)
        if after_fold:
            after_fold(len(frames))
    if dataset_fingerprint(config) != evaluation.dataset_fingerprint:
        raise JournalError("dataset changed during evaluation")
    scores = pl.concat(frames)
    if scores.is_empty():
        raise JournalError("empty evaluation cannot be published")
    for key in plan:
        completed = lab.get("partition/" + key)
        if not completed:
            raise JournalError("lost partition receipt")
        Artifact(**completed.data()["artifact"]).local(lab).verify()
    summary = (
        scores.group_by("product", "variable", "method_id", maintain_order=True)
        .len()
        .to_dicts()
    )
    body: dict[str, Any] = {
        "evaluation": asdict(evaluation),
        "work": plan,
        "rows": [f.height for f in frames],
        "summary": summary,
        "excluded": _exclusions(evaluation, frames),
        "scores_sha256": _fingerprint(scores),
    }
    manifest = lab.commit(
        [
            Fact.json(
                "manifest/" + evaluation.evaluation_id, "manifests", "complete", body
            )
        ]
    )[0]
    return ProductRun(evaluation, scores, reused, manifest.seq)


def _exclusions(
    evaluation: EvaluationRun, frames: list[pl.DataFrame]
) -> list[dict[str, Any]]:
    scope = {(v, m) for v in evaluation.semantics for m in evaluation.methods}
    result = []
    for index, frame in enumerate(frames):
        present = set(frame.select("variable", "method_id").unique().rows())
        for variable, method in sorted(scope - present):
            result.append(
                {
                    "fold": index,
                    "variable": variable,
                    "method": method,
                    "outcome": "no eligible batch",
                }
            )
    return result


def publish_product(
    lab: Journal,
    product: ProductRun,
    matrix: pl.DataFrame,
    request: Request,
    *,
    truth: pl.DataFrame,
) -> Event:
    """Publish a normal, token-bound long score export only for a sealed product."""
    lab.require("lab")
    evaluation = product.evaluation
    key = evaluation.evaluation_id
    manifest = lab.get("manifest/" + key)
    if (
        not manifest
        or manifest.seq != product.manifest
        or manifest.data()["scores_sha256"] != _fingerprint(product.scores)
        or evaluation.source_kind != "live"
    ):
        raise JournalError("expected a complete live product")
    if existing := lab.get("evaluation/" + key):
        for name in ("scores", "receipt"):
            Artifact(**existing.data()[name]).local(lab).verify()
        return existing
    prefixes = {}
    if isinstance(request, BacktestRequest):
        prefixes = evaluation_truth_prefixes(
            matrix,
            truth,
            request.variables,
            {v.name: request.semantics_for(v) for v in request.variables},
            daily=request.daily,
        )
    with TemporaryDirectory(dir=lab.path.parent) as folder:
        result = write_score_batches(
            (product.scores.cast(COMPACT_SCORES_SCHEMA),),
            Path(folder),
            evaluation.product,
            evaluation.source_kind,
            evaluation.window,
            truth_prefixes=prefixes,
        )
        if result.evaluation_id != key or result.row_count != product.scores.height:
            raise JournalError("incomplete long score export")
        item = Evaluation(
            key,
            evaluation.dataset_fingerprint,
            evaluation.product,
            evaluation.source_kind,
            {"manifest": product.manifest},
            Artifact.read(result.path),
            Artifact.read(receipt_path(result.path)),
        )
        return item.register(lab)


def evaluate_product(
    lab: Journal,
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    *,
    truth: pl.DataFrame,
    parent: str | None = None,
) -> ProductRun:
    """A product failure leaves other products and completed partitions intact."""
    with run(lab, "evaluate", parent=parent):
        product = evaluate(lab, matrix, request, config, truth=truth)
        publish_product(lab, product, matrix, request, truth=truth)
        return product
