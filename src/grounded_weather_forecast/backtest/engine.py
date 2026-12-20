"""The rolling-origin backtest loop.

Per fold and variable, a FRESH blender instance is constructed from its
registry factory (stateful instances can never leak across folds), fitted on
rows whose truth was knowable at the fold origin, and evaluated on the
snapshots issued in the following step. Output is the scores frame.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl

from grounded_weather_forecast.backtest.outcomes import BacktestDiagnostics
from grounded_weather_forecast.backtest.scores import (
    SCORES_SCHEMA,
    empty_scores,
    stamped_score_batches,
)
from grounded_weather_forecast.backtest.splits import (
    Fold,
    WindowMode,
    daily_truth_known_at,
    fold_plans,
    holdout_fold,
    hourly_truth_known_at,
    select_origin,
)
from grounded_weather_forecast.blenders.orographic import (
    OROGRAPHIC_METHOD_ID,
    OrographicEqualWeight,
)
from grounded_weather_forecast.blenders.registry import (
    BlenderFactory,
    get_factory,
    supports_product,
)
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import Product, TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.matrix import (
    assert_single_kind,
    matrix_feature_columns,
    matrix_sources,
    to_supervised_slice,
    truth_column_for,
)
from grounded_weather_forecast.evaluation import EvaluationRun
from grounded_weather_forecast.timeutil import local_day_start_utc


@dataclass(frozen=True, slots=True)
class BacktestRequest:
    variables: tuple[VariableSpec, ...]
    methods: tuple[str, ...]
    window: WindowMode = "expanding"
    daily: bool = False
    semantics: TruthSemantics | dict[str, TruthSemantics] = TruthSemantics.INSTANTANEOUS
    holdout_start: datetime | None = None

    def semantics_for(self, variable: VariableSpec) -> TruthSemantics:
        if not variable.has_dual_semantics:
            return TruthSemantics.INSTANTANEOUS
        if isinstance(self.semantics, dict):
            return self.semantics.get(variable.name, TruthSemantics.INSTANTANEOUS)
        return self.semantics


def _scored_lead_mask(
    matrix: pl.DataFrame, request: BacktestRequest, config: Config
) -> npt.NDArray[np.bool_] | None:
    """Hourly rows short enough to be served, or ``None`` to score every row.

    Only test rows are capped: training rows, fold origins and the daily
    aggregates built from hourly paths are unchanged, so a capped run's
    scores equal an uncapped run's on the leads both score.
    """
    if request.daily:
        return None
    return matrix["lead_hours"].to_numpy() < config.backtest.max_scored_lead_hours


def _lead_and_valid(
    frame: pl.DataFrame, *, daily: bool, timezone_name: str
) -> pl.DataFrame:
    if daily:
        valid_times = [
            local_day_start_utc(day, timezone_name)
            for day in frame["forecast_date"].to_list()
        ]
        return pl.DataFrame(
            {
                "issue_time": frame["issue_time"],
                "valid_time": valid_times,
                "lead_hours": frame["lead_days"].cast(pl.Float64) * 24.0,
                "lead_bucket": frame["lead_bucket"],
            },
            schema_overrides={"valid_time": pl.Datetime("us", "UTC")},
        )
    return frame.select("issue_time", "valid_time", "lead_hours", "lead_bucket")


def _ignore_plan(_variable: str, _method: str, _keys: pl.DataFrame) -> None:
    """The standard streaming path requires no retained coverage index."""


def _plan_backtest_folds(
    matrix: pl.DataFrame,
    request: BacktestRequest,
    config: Config,
    diagnostics: BacktestDiagnostics | None,
    only_origin: datetime | None,
) -> tuple[list[Fold], pl.Series]:
    truth_known = (
        daily_truth_known_at(matrix, config.station.timezone)
        if request.daily
        else hourly_truth_known_at(matrix)
    )
    if request.holdout_start is None:
        folds = fold_plans(
            matrix["issue_time"],
            truth_known,
            config.backtest,
            request.window,
            diagnostics=diagnostics,
        )
    else:
        fold = holdout_fold(matrix["issue_time"], truth_known, request.holdout_start)
        folds = [fold] if fold is not None else []
    return select_origin(folds, only_origin), truth_known


def iter_backtest_scores(
    matrix: pl.DataFrame,
    request: BacktestRequest,
    config: Config,
    *,
    factories: dict[str, BlenderFactory] | None = None,
    diagnostics: BacktestDiagnostics | None = None,
    only_origin: datetime | None = None,
    planned: Callable[[str, str, pl.DataFrame], None] = _ignore_plan,
    pinned_dataset: str | None = None,
) -> Generator[pl.DataFrame, None, None]:
    """Yield bounded categorical scores in fold/variable/method order.

    ``factories`` overrides registry lookup (used by leakage tests to observe
    instance lifecycles).
    """
    if matrix.is_empty():
        if only_origin is not None:
            select_origin([], only_origin)
        return
    kind = assert_single_kind(matrix)
    product = "daily" if request.daily else "hourly"
    product_kind = Product.DAILY if request.daily else Product.HOURLY
    semantics_by_variable = {
        variable.name: request.semantics_for(variable) for variable in request.variables
    }
    evaluation = EvaluationRun.create(
        config,
        source_kind=kind,
        source_set=matrix_sources(matrix),
        feature_set=matrix_feature_columns(matrix),
        product=product,
        window=request.window,
        semantics=semantics_by_variable,
        methods=request.methods,
        pinned_dataset=pinned_dataset,
    )
    folds, truth_known = _plan_backtest_folds(
        matrix, request, config, diagnostics, only_origin
    )
    progress = diagnostics.progress if diagnostics is not None else None
    if progress is not None:
        progress.planned(len(folds))
    scored_lead = _scored_lead_mask(matrix, request, config)
    for fold_index, fold in enumerate(folds, 1):
        if progress is not None:
            progress.start_fold(fold_index)
        test_rows = (
            fold.test_rows
            if scored_lead is None
            else fold.test_rows[scored_lead[fold.test_rows]]
        )
        train_frame = matrix[fold.train_rows]
        test_frame = matrix[test_rows]
        for variable in request.variables:
            semantics = semantics_by_variable[variable.name]
            truth_column = truth_column_for(variable, semantics)
            if truth_column not in matrix.columns:
                continue
            train_scored = train_frame.filter(pl.col(truth_column).is_finite())
            test_scored = test_frame.filter(pl.col(truth_column).is_finite())
            if diagnostics is not None and any(
                supports_product(method, product_kind, variable)
                for method in request.methods
            ):
                diagnostics.observe_tests(
                    truth_known[test_rows],
                    usable_training=not train_scored.is_empty(),
                )
            if train_scored.is_empty() or test_scored.is_empty():
                continue
            train_slice = to_supervised_slice(
                train_scored, variable, daily=request.daily, semantics=semantics
            )
            test_slice = to_supervised_slice(
                test_scored, variable, daily=request.daily, semantics=semantics
            )
            keys = _lead_and_valid(
                test_scored,
                daily=request.daily,
                timezone_name=config.station.timezone,
            )
            for method_id in request.methods:
                if not supports_product(method_id, product_kind, variable):
                    continue
                if progress is not None:
                    progress.start_method(variable.name, method_id)
                if factories is not None:
                    blender = factories[method_id]()
                elif method_id == OROGRAPHIC_METHOD_ID:
                    prior = config.orographic_prior_at(fold.origin)
                    blender = OrographicEqualWeight(
                        prior_scale=prior.scale if prior is not None else None
                    )
                else:
                    blender = get_factory(method_id)()
                blender = blender.fit(train_slice)
                prediction = blender.predict(test_slice.x)
                planned(variable.name, method_id, keys)
                yield from stamped_score_batches(
                    keys,
                    evaluation,
                    method_id=method_id,
                    variable=variable.name,
                    product=product,
                    source_kind=kind,
                    semantics=semantics.value,
                    window=request.window,
                    fold_origin=fold.origin,
                    y_pred=prediction.point,
                    y_true=test_slice.y,
                    quantile_levels=prediction.quantile_levels,
                    quantiles=prediction.quantiles,
                )
        if progress is not None:
            progress.finish_fold()


def run_backtest(
    matrix: pl.DataFrame,
    request: BacktestRequest,
    config: Config,
    *,
    factories: dict[str, BlenderFactory] | None = None,
) -> pl.DataFrame:
    """Materialize all scores with the historical String schema.

    Use ``iter_backtest_scores`` and ``write_score_batches`` for bounded output.
    """
    with closing(
        iter_backtest_scores(matrix, request, config, factories=factories)
    ) as batches:
        results = list(batches)
    return pl.concat(results).cast(SCORES_SCHEMA) if results else empty_scores()


def variables_from_names(
    names: Sequence[str], lookup: Sequence[VariableSpec]
) -> tuple[VariableSpec, ...]:
    by_name = {spec.name: spec for spec in lookup}
    missing = [name for name in names if name not in by_name]
    if missing:
        msg = f"unknown variables: {missing}; known: {sorted(by_name)}"
        raise ValueError(msg)
    return tuple(by_name[name] for name in names)
