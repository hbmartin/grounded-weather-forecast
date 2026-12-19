"""Optional single-worker checkpointing around the existing product score engines."""

import hashlib
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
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
from grounded_weather_forecast.backtest.scores import SCORES_SCHEMA, empty_scores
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
    Fact,
    Journal,
    JournalError,
    digest,
    encode,
    utc,
)
from grounded_weather_forecast.lab_catalog import Artifact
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


def _install(frame: pl.DataFrame, root: Path) -> Artifact:
    temp = stage_parquet(frame, root / "partition.parquet")
    try:
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        original = Artifact.read(temp)
        target = root / (original.sha256 + ".parquet")
        if not target.exists():
            os.link(temp, target)
        directory = os.open(root, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        artifact = Artifact.read(target)
        if artifact.sha256 != original.sha256:
            raise JournalError("partition collision")
        return artifact
    finally:
        temp.unlink(missing_ok=True)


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
            artifact = Artifact(**data["artifact"])
            artifact.verify()
            frame = pl.read_parquet(artifact.path, glob=False)
            artifact.verify()
            if data["rows"] != frame.height:
                raise JournalError("changed partition count")
            _check(frame, evaluation, origin)
        else:
            frame = score()
            _check(frame, evaluation, origin)
            artifact = _install(frame, root)
            data = {
                "artifact": asdict(artifact),
                "rows": frame.height,
                "origin": utc(origin),
                "computation": frame["evaluation_id"][0] if frame.height else None,
            }
            lab.commit([Fact.json(key, "partitions", "partition", data)])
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
    if isinstance(request, MinutelyRequest):
        if truth is None:
            raise JournalError("missing minute truth")
        batches = list(
            iter_minutely_scores(matrix, truth, request, config, only_origin=origin)
        )
    else:
        batches = list(
            iter_backtest_scores(matrix, request, config, only_origin=origin)
        )
    return pl.concat(batches).cast(SCORES_SCHEMA) if batches else empty_scores()


def retained_partitions(lab: Journal) -> tuple[Artifact, ...]:
    """Verify every retained manifest and protect incomplete work for resumption."""
    lab.require("lab")
    end = lab.position()
    work: dict[str, tuple[Artifact, int]] = {}
    for event in lab.scan(stream="partitions", through=end):
        data = event.data()
        artifact = Artifact(**data["artifact"])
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
