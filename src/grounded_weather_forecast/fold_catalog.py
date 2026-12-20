"""Optional single-worker checkpointing around the existing product score engines."""

import hashlib
from collections import Counter
from collections.abc import Callable, Iterator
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
from grounded_weather_forecast.backtest.outcomes import (
    BacktestDiagnostics,
    ProductBacktestOutcome,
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
from grounded_weather_forecast.dataset.evaluation_snapshot import evaluation_snapshot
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
from grounded_weather_forecast.lab_catalog import (
    Artifact,
    Evaluation,
    retain_for_commit,
    run,
)
from grounded_weather_forecast.storage import dataset_lock, stage_parquet

type Request = BacktestRequest | MinutelyRequest


@dataclass(frozen=True)
class ProductRun:
    evaluation: EvaluationRun
    lab: Journal
    reused: int
    manifest: int

    @property
    def scores(self) -> pl.DataFrame:
        """Explicit materialization for offline comparisons only."""
        return pl.concat(list(_read_product(self.lab, self)))


class EmptyProductError(JournalError):
    def __init__(self, product: str, diagnostics: BacktestDiagnostics) -> None:
        self.outcome = ProductBacktestOutcome.from_scores(product, 0, diagnostics)
        super().__init__(self.outcome.pending_reason or "no usable scored cases")


class DatasetChangedError(JournalError):
    """The input generation changed since the cycle started."""


def require_dataset(config: Config, expected: str) -> None:
    if dataset_fingerprint(config) != expected:
        raise DatasetChangedError("dataset changed during evaluation")


def _timeline(
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    truth: pl.DataFrame | None,
    diagnostics: BacktestDiagnostics,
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
            diagnostics=diagnostics,
        )
    known = (
        daily_truth_known_at(matrix, config.station.timezone)
        if request.daily
        else hourly_truth_known_at(matrix)
    )
    if request.holdout_start is not None:
        fold = holdout_fold(matrix["issue_time"], known, request.holdout_start)
        return [fold] if fold else []
    return fold_plans(
        matrix["issue_time"],
        known,
        config.backtest,
        request.window,
        diagnostics=diagnostics,
    )


def _evaluation(
    matrix: pl.DataFrame, request: Request, config: Config, pinned_dataset: str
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
        pinned_dataset=pinned_dataset,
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
    cases = _cases(frame)
    temp = stage_parquet(frame, root / "partition.parquet")
    try:
        with retain_for_commit(lab, [Artifact.read(temp)]) as retained:
            artifact = retained[0].reference()
            data = {
                "artifact": asdict(artifact),
                "rows": frame.height,
                "origin": utc(origin),
                "computation": frame["evaluation_id"][0] if frame.height else None,
                "cases": cases,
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
            frame = _reopen(lab, event, evaluation, origin)
            # Empty partitions carry no maturity clock. Re-observe actual tests
            # for this snapshot before calling an empty product pending.
            if frame.is_empty() and not score().is_empty():
                raise JournalError("empty cached fold changed")
        else:
            frame = score()
            _check(frame, evaluation, origin)
            _register_partition(lab, root, key, frame, origin)
        return _stamp(frame, evaluation), event is not None


def _reopen(
    lab: Journal, event: Event, evaluation: EvaluationRun, origin: datetime
) -> pl.DataFrame:
    data = event.data()
    artifact = Artifact(**data["artifact"]).local(lab)
    artifact.verify()
    frame = pl.read_parquet(artifact.path, glob=False)
    artifact.verify()
    if (
        data["origin"] != utc(origin)
        or data["cases"] != _cases(frame)
        or data["rows"] != frame.height
        or (frame.height and set(frame["evaluation_id"]) != {data["computation"]})
    ):
        raise JournalError("changed partition count")
    _check(frame, evaluation, origin)
    return frame


def _stamp(frame: pl.DataFrame, evaluation: EvaluationRun) -> pl.DataFrame:
    materialized = frame.with_columns(
        pl.lit(evaluation.evaluation_id).alias("evaluation_id"),
        pl.lit(datetime.fromisoformat(evaluation.created_at)).alias(
            "evaluation_created_at"
        ),
        pl.lit(evaluation.dataset_fingerprint).alias("dataset_fingerprint"),
    )
    return materialized.cast(SCORES_SCHEMA)


def _compute(
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    origin: datetime,
    truth: pl.DataFrame | None,
    diagnostics: BacktestDiagnostics,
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
                matrix,
                truth,
                request,
                config,
                only_origin=origin,
                planned=expect,
                diagnostics=diagnostics,
            )
        )
    else:
        batches = list(
            iter_backtest_scores(
                matrix,
                request,
                config,
                only_origin=origin,
                planned=expect,
                diagnostics=diagnostics,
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
    pinned_dataset: str | None = None,
) -> ProductRun:
    """Score the frozen timeline. Publish a complete manifest only after the final fold."""
    lab.require("lab")
    if matrix.is_empty():
        raise JournalError("empty evaluation input")
    pinned = dataset_fingerprint(config) if pinned_dataset is None else pinned_dataset
    with dataset_lock(config.dataset.dir, timeout=3):
        require_dataset(config, pinned)
        evaluation = _evaluation(matrix, request, config, pinned)
        minute = isinstance(request, MinutelyRequest)
        diagnostics = BacktestDiagnostics(
            snapshot_at=evaluation_snapshot(
                config.dataset.dir,
                "hourly" if minute else evaluation.product,
                evaluation.source_kind,
                truth_minute=minute,
            )
        )
    folds = _timeline(matrix, request, config, truth, diagnostics)
    if not folds:
        raise EmptyProductError(evaluation.product, diagnostics)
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
    rows = []
    excluded: list[dict[str, Any]] = []
    counts: Counter[tuple[str, str, str]] = Counter()
    reused = 0
    scope = {(v, m) for v in evaluation.semantics for m in evaluation.methods}
    for index, (fold, key) in enumerate(zip(folds, plan, strict=True)):

        def compute(origin: datetime = fold.origin) -> pl.DataFrame:
            return _compute(matrix, request, config, origin, truth, diagnostics)

        frame, cached = _partition(lab, key, evaluation, fold.origin, compute)
        rows.append(frame.height)
        reused += int(cached)
        groups = frame.group_by(
            "product", "variable", "method_id", maintain_order=True
        ).len()
        present = set()
        for product, variable, method, count in groups.iter_rows():
            counts[product, variable, method] += count
            present.add((variable, method))
        excluded.extend(
            {"fold": index, "variable": v, "method": m, "outcome": "no eligible batch"}
            for v, m in sorted(scope - present)
        )
        del frame
        if after_fold:
            after_fold(index + 1)
    if not sum(rows):
        raise EmptyProductError(evaluation.product, diagnostics)
    body: dict[str, Any] = {
        "evaluation": asdict(evaluation),
        "work": plan,
        "origins": [utc(f.origin) for f in folds],
        "rows": rows,
        "summary": [
            {"product": p, "variable": v, "method_id": m, "len": n}
            for (p, v, m), n in counts.items()
        ],
        "excluded": excluded,
        "partitions": [_verified_hash(lab, key) for key in plan],
    }
    with dataset_lock(config.dataset.dir, timeout=3):
        require_dataset(config, pinned)
        manifest = lab.commit(
            [
                Fact.json(
                    "manifest/" + evaluation.evaluation_id,
                    "manifests",
                    "complete",
                    body,
                )
            ]
        )[0]
    return ProductRun(evaluation, lab, reused, manifest.seq)


def _verified_hash(lab: Journal, key: str) -> str:
    completed = lab.get("partition/" + key)
    if not completed:
        raise JournalError("lost partition receipt")
    obj = Artifact(**completed.data()["artifact"]).local(lab)
    obj.verify()
    return obj.sha256


def _sealed(lab: Journal, product: ProductRun) -> dict[str, Any]:
    event = lab.get("manifest/" + product.evaluation.evaluation_id)
    if (
        not event
        or event.seq != product.manifest
        or lab.database_id != product.lab.database_id
        or encode(event.data()["evaluation"]) != encode(asdict(product.evaluation))
    ):
        raise JournalError("expected a complete live product")
    return event.data()


def _read_product(lab: Journal, product: ProductRun) -> Iterator[pl.DataFrame]:
    """Read and rebind one verified partition at a time, in plan order."""
    body = _sealed(lab, product)
    for key, origin, rows, checksum in zip(
        body["work"], body["origins"], body["rows"], body["partitions"], strict=True
    ):
        receipt = lab.get("partition/" + key)
        if not receipt or receipt.data()["artifact"]["sha256"] != checksum:
            raise JournalError("changed partition receipt")
        frame = _reopen(
            lab, receipt, product.evaluation, datetime.fromisoformat(origin)
        )
        if frame.height != rows:
            raise JournalError("inconsistent fold height")
        yield _stamp(frame, product.evaluation)
        del frame


def publish_product(
    lab: Journal,
    product: ProductRun,
    matrix: pl.DataFrame,
    request: Request,
    *,
    truth: pl.DataFrame,
    config: Config,
) -> Event:
    """Publish a normal, token-bound long score export only for a sealed product."""
    lab.require("lab")
    evaluation = product.evaluation
    key = evaluation.evaluation_id
    manifest = _sealed(lab, product)
    if evaluation.source_kind != "live":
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
            (
                frame.cast(COMPACT_SCORES_SCHEMA)
                for frame in _read_product(lab, product)
            ),
            Path(folder),
            evaluation.product,
            evaluation.source_kind,
            evaluation.window,
            truth_prefixes=prefixes,
        )
        if result.evaluation_id != key or result.row_count != sum(manifest["rows"]):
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
        with dataset_lock(config.dataset.dir, timeout=3):
            require_dataset(config, evaluation.dataset_fingerprint)
            return item.register(lab)


def evaluate_product(
    lab: Journal,
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    *,
    truth: pl.DataFrame,
    parent: str | None = None,
    pinned_dataset: str | None = None,
) -> ProductRun:
    """A product failure leaves other products and completed partitions intact."""
    with run(lab, "evaluate", parent=parent):
        product = evaluate(
            lab, matrix, request, config, truth=truth, pinned_dataset=pinned_dataset
        )
        publish_product(lab, product, matrix, request, truth=truth, config=config)
        return product
