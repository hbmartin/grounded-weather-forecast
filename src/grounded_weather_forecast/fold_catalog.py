"""Optional single-worker checkpointing around the existing product score engines."""

import hashlib
import importlib.metadata
import json
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from functools import cache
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
    scan_score_file,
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

_PINNED_DATASET: ContextVar[str | None] = ContextVar("_PINNED_DATASET", default=None)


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
    try:
        actual = dataset_fingerprint(config)
    except (OSError, ValueError) as exc:
        raise DatasetChangedError("dataset manifest unreadable") from exc
    if actual != expected:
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


@cache
def _numerical_versions() -> dict[str, str]:
    versions = {"polars": pl.__version__}
    for package in ("numpy", "scipy", "lightgbm", "scoringrules"):
        try:
            versions[package] = importlib.metadata.version(package)
        except (importlib.metadata.PackageNotFoundError,):  # noqa: B013
            versions[package] = "missing"
    return versions


def _canonical_request(request: Request) -> dict[str, object]:
    if isinstance(request, MinutelyRequest):
        return {
            "kind": "minutely",
            "variables": list(request.variables),
            "minute_step": request.minute_step,
            "window": request.window,
        }
    return {
        "kind": "daily" if request.daily else "hourly",
        "variables": [v.name for v in request.variables],
        "methods": list(request.methods),
        "semantics": {
            v.name: request.semantics_for(v).value for v in request.variables
        },
        "window": request.window,
        "holdout_start": utc(request.holdout_start) if request.holdout_start else None,
    }


def _minutely_fold_content(
    matrix: pl.DataFrame,
    truth: pl.DataFrame,
    fold: Fold,
    *,
    path_rows: pl.DataFrame,
    snapshots: pl.DataFrame,
    hourly_known: pl.Series,
) -> list[str]:
    train_matrix = matrix.filter(hourly_known <= fold.origin)
    train_issues = snapshots["issue_time"][fold.train_rows]
    test_issues = snapshots["issue_time"][fold.test_rows]
    used_issues = pl.concat([train_issues, test_issues]).unique()
    fold_paths = path_rows.filter(pl.col("issue_time").is_in(used_issues.implode()))
    if used_issues.is_empty():
        truth_slice = truth.head(0)
    else:
        lo = used_issues.min()
        hi = used_issues.max()
        if isinstance(lo, datetime) and isinstance(hi, datetime):
            truth_slice = truth.filter(
                pl.col("valid_time").is_between(
                    lo - timedelta(hours=1),
                    hi + timedelta(hours=_PATH_MAX_LEAD_HOURS + 1),
                )
            )
        else:
            truth_slice = truth
    return [
        _fingerprint(train_matrix),
        _fingerprint(fold_paths),
        _fingerprint(truth_slice),
    ]


def _work(
    evaluation: EvaluationRun,
    request: Request,
    matrix: pl.DataFrame,
    config: Config,
    fold: Fold,
    minute_content: list[str] | None,
) -> str:
    # Absolute indexes and full ordered rows include masks, withheld truth and sibling features.
    content = (
        minute_content
        if minute_content is not None
        else [
            _fingerprint(matrix[fold.train_rows]),
            _fingerprint(matrix[fold.test_rows]),
        ]
    )
    identity = asdict(evaluation)
    for key in ("evaluation_id", "created_at", "dataset_fingerprint"):
        del identity[key]
    return digest(
        encode(
            [
                2,
                _numerical_versions(),
                identity,
                _canonical_request(request),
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
    if frame.schema not in (SCORES_SCHEMA, COMPACT_SCORES_SCHEMA):
        raise JournalError("unexpected score schema")
    if frame.is_empty():
        return
    if frame["evaluation_id"].n_unique() != 1:
        raise JournalError("changed fold provenance")
    expected_sources = json.dumps(evaluation.source_set)
    expected_features = json.dumps(evaluation.feature_set)
    if frame.select(
        "product",
        "source_kind",
        "window",
        "fold_origin",
        "code_version",
        "config_fingerprint",
        "source_set_json",
        "feature_set_json",
    ).unique().rows() != [
        (
            evaluation.product,
            evaluation.source_kind,
            evaluation.window,
            origin,
            evaluation.code_version,
            evaluation.config_fingerprint,
            expected_sources,
            expected_features,
        )
    ]:
        raise JournalError("changed fold provenance")
    if (
        not set(frame["method_id"]) <= set(evaluation.methods)
        or not set(frame["variable"]) <= evaluation.semantics.keys()
    ):
        raise JournalError("unexpected method or variable")
    if "semantics" in frame.columns:
        for variable, sem in frame.select("variable", "semantics").unique().iter_rows():
            if evaluation.semantics.get(str(variable)) != str(sem):
                raise JournalError("changed fold semantics")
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
    temp = stage_parquet(frame.cast(COMPACT_SCORES_SCHEMA), root / "partition.parquet")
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
    subset = frame.select("variable", "method_id", "issue_time", "valid_time")
    checksum = hashlib.sha256()
    for chunk in subset.iter_slices(n_rows=4096):
        checksum.update(chunk.write_csv(include_header=False).encode())
    return checksum.hexdigest()


def _partition(
    lab: Journal,
    work: str,
    evaluation: EvaluationRun,
    origin: datetime,
    score: Callable[[], pl.DataFrame],
) -> tuple[pl.DataFrame, bool]:
    root = lab.path.parent / "partitions"
    if root.is_symlink() or root.resolve() != root:
        raise JournalError("redirected partitions directory")
    root.mkdir(mode=0o700, exist_ok=True)
    key = "partition/" + work
    with FileLock(root / (work + ".lock"), timeout=3):
        event = lab.get(key)
        if event:
            frame = _reopen(lab, event, evaluation, origin)
        else:
            frame = score()
            _check(frame, evaluation, origin)
            _register_partition(lab, root, key, frame, origin)
        return _stamp(frame, evaluation, compact=True), event is not None


def _reopen(
    lab: Journal, event: Event, evaluation: EvaluationRun, origin: datetime
) -> pl.DataFrame:
    data = event.data()
    artifact = Artifact(**data["artifact"]).local(lab)
    artifact.verify()
    try:
        frame = scan_score_file(
            Path(artifact.path), compact=True, fill_missing_overflow=False
        ).collect(engine="streaming")
    except (pl.exceptions.PolarsError,) as exc:  # noqa: B013
        raise JournalError("corrupt partition artifact") from exc
    artifact.verify()
    _check(frame, evaluation, origin)
    if (
        data["origin"] != utc(origin)
        or data["rows"] != frame.height
        or data["cases"] != _cases(frame)
        or (frame.height and set(frame["evaluation_id"]) != {data["computation"]})
    ):
        raise JournalError("changed partition count")
    return frame


def _stamp(
    frame: pl.DataFrame, evaluation: EvaluationRun, *, compact: bool = False
) -> pl.DataFrame:
    target_schema = COMPACT_SCORES_SCHEMA if compact else SCORES_SCHEMA
    materialized = frame.with_columns(
        pl.lit(evaluation.evaluation_id).alias("evaluation_id"),
        pl.lit(datetime.fromisoformat(evaluation.created_at)).alias(
            "evaluation_created_at"
        ),
        pl.lit(evaluation.dataset_fingerprint).alias("dataset_fingerprint"),
    )
    return materialized.cast(target_schema)


def _compute(
    matrix: pl.DataFrame,
    request: Request,
    config: Config,
    origin: datetime,
    truth: pl.DataFrame | None,
    diagnostics: BacktestDiagnostics,
) -> pl.DataFrame:
    pinned_dataset = _PINNED_DATASET.get()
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
                pinned_dataset=pinned_dataset,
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
                pinned_dataset=pinned_dataset,
            )
        )
    scores = (
        pl.concat(batches).cast(COMPACT_SCORES_SCHEMA)
        if batches
        else empty_scores().cast(COMPACT_SCORES_SCHEMA)
    )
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
        if (
            not keys
            or len(set(keys)) != len(keys)
            or len(manifest.get("origins", ())) != len(keys)
            or not work.keys() >= set(keys)
        ):
            raise JournalError("incomplete retained fold manifest")
        if [work[key][1] for key in keys] != manifest["rows"] or [
            work[key][0].sha256 for key in keys
        ] != manifest.get("partitions"):
            raise JournalError("inconsistent retained fold counts")
    return tuple(dict.fromkeys(artifact for artifact, _ in work.values()))


def _plan_work(
    evaluation: EvaluationRun,
    request: Request,
    matrix: pl.DataFrame,
    config: Config,
    folds: list[Fold],
    truth: pl.DataFrame | None,
) -> list[str]:
    if isinstance(request, MinutelyRequest) and truth is not None:
        path_rows = matrix.filter(pl.col("lead_hours") <= _PATH_MAX_LEAD_HOURS).sort(
            "issue_time", "lead_hours"
        )
        snapshots = _snapshot_clock(path_rows)
        hourly_known = pl.Series(hourly_truth_known_at(matrix))
        return [
            _work(
                evaluation,
                request,
                matrix,
                config,
                fold,
                _minutely_fold_content(
                    matrix,
                    truth,
                    fold,
                    path_rows=path_rows,
                    snapshots=snapshots,
                    hourly_known=hourly_known,
                ),
            )
            for fold in folds
        ]
    return [_work(evaluation, request, matrix, config, fold, None) for fold in folds]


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
    try:
        pinned = (
            dataset_fingerprint(config) if pinned_dataset is None else pinned_dataset
        )
    except (OSError, ValueError) as exc:
        raise DatasetChangedError("dataset manifest unreadable") from exc
    with dataset_lock(config.dataset.dir, timeout=3):
        require_dataset(config, pinned)
        evaluation = _evaluation(matrix, request, config, pinned)
        minute = isinstance(request, MinutelyRequest)
        try:
            snapshot_at = evaluation_snapshot(
                config.dataset.dir,
                "hourly" if minute else evaluation.product,
                evaluation.source_kind,
                truth_minute=minute,
            )
        except (OSError, ValueError) as exc:
            raise JournalError("dataset integrity check failed") from exc
        diagnostics = BacktestDiagnostics(snapshot_at=snapshot_at)
    folds = _timeline(matrix, request, config, truth, diagnostics)
    if not folds:
        raise EmptyProductError(evaluation.product, diagnostics)
    plan = _plan_work(evaluation, request, matrix, config, folds, truth)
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
    cached_empty_origins: list[datetime] = []
    excluded: list[dict[str, Any]] = []
    counts: Counter[tuple[str, str, str]] = Counter()
    reused = 0
    scope = {(v, m) for v in evaluation.semantics for m in evaluation.methods}
    token = _PINNED_DATASET.set(pinned)
    try:
        for index, (fold, key) in enumerate(zip(folds, plan, strict=True)):

            def compute(origin: datetime = fold.origin) -> pl.DataFrame:
                return _compute(matrix, request, config, origin, truth, diagnostics)

            frame, cached = _partition(lab, key, evaluation, fold.origin, compute)
            rows.append(frame.height)
            if cached and frame.is_empty():
                cached_empty_origins.append(fold.origin)
            else:
                reused += int(cached)
            groups = frame.group_by(
                "product", "variable", "method_id", maintain_order=True
            ).len()
            present = set()
            for product, variable, method, count in groups.iter_rows():
                counts[product, variable, method] += count
                present.add((variable, method))
            excluded.extend(
                {
                    "fold": index,
                    "variable": v,
                    "method": m,
                    "outcome": "no eligible batch",
                }
                for v, m in sorted(scope - present)
            )
            del frame
            if after_fold:
                after_fold(index + 1)
        if not sum(rows):
            # Re-observe maturity on cached empty folds only when the entire product
            # produced zero rows, so non-empty products never waste recomputation.
            for origin in cached_empty_origins:
                if not _compute(
                    matrix, request, config, origin, truth, diagnostics
                ).is_empty():
                    raise JournalError("empty cached fold changed")
            raise EmptyProductError(evaluation.product, diagnostics)
    finally:
        _PINNED_DATASET.reset(token)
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


def _read_product(
    lab: Journal, product: ProductRun, *, compact: bool = False
) -> Iterator[pl.DataFrame]:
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
        yield _stamp(frame, product.evaluation, compact=compact)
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
    expected_product = (
        "minutely"
        if isinstance(request, MinutelyRequest)
        else ("daily" if request.daily else "hourly")
    )
    if expected_product != evaluation.product or request.window != evaluation.window:
        raise JournalError("request does not match sealed product")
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
            _read_product(lab, product, compact=True),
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
