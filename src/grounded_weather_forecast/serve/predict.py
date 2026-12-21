"""Emit the three products for right now.

The as-of snapshot machinery is the same code the dataset build uses, with a
single snapshot at ``now``: each source contributes its latest forecast fetched
at or before now and not older than the staleness cap. Blenders are fitted on
the live matrix's scoreable history and applied to the future rows of that
snapshot, so serving and backtesting run through one code path.

The minutely product is the anchored nowcast: the hourly path interpolated to
minutes, plus the current observation's residual against the blend, decayed
with lead. Providers' native minutely precipitation is blended separately,
because it is the only genuinely minute-resolution signal they publish.
"""

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from grounded_weather_forecast.backtest.minutely import MinutelyPathMethod

from grounded_weather_forecast.backtest.splits import (
    daily_truth_known_at,
    hourly_truth_known_at,
)
from grounded_weather_forecast.blenders.registry import (
    UnknownMethodError,
    get_factory,
    supports_product,
)
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    DAILY_VARIABLES,
    HOURLY_VARIABLES,
    Blender,
    BlendResult,
    FloatArray,
    ForecastMatrix,
    MixedProvenanceError,
    Product,
    SupervisedSlice,
    TruthSemantics,
    VariableSpec,
    hourly_variable,
)
from grounded_weather_forecast.dataset.matrix import (
    active_ensembles,
    active_ensembles_daily,
    build_daily_matrix,
    build_hourly_matrix,
    build_observation_features,
    build_truth,
    matrix_feature_columns,
    matrix_path,
    matrix_sources,
    to_forecast_matrix,
    to_supervised_slice,
    truth_column_for,
)
from grounded_weather_forecast.dataset.neighbor_obs import active_neighbor_obs
from grounded_weather_forecast.dataset.providers import read_forecast_archive
from grounded_weather_forecast.dataset.station import read_observations
from grounded_weather_forecast.dataset.truth import observed_rainfall
from grounded_weather_forecast.evaluation import dataset_fingerprint
from grounded_weather_forecast.health_policy import STATION_ANCHOR_MAX_AGE
from grounded_weather_forecast.leads import (
    HOURLY_HORIZON_HOURS,
    MINUTELY_BUCKETS,
    daily_bucket,
    hourly_bucket,
    minutely_bucket,
)
from grounded_weather_forecast.serve.dataset_snapshot import LiveDatasetSnapshot
from grounded_weather_forecast.serve.diagnostics import (
    FitDiagnostics,
    FitUnavailableBranch,
)
from grounded_weather_forecast.serve.dressing import ResidualDresser, dress_variable
from grounded_weather_forecast.serve.history import load_archived_forecast
from grounded_weather_forecast.serve.observability import snapshot_observability
from grounded_weather_forecast.serve.rainfall import (
    RAIN_VARIABLES,
    RainfallEffects,
    RainfallTimeline,
    fill_minutely_rain,
    native_rainfall,
    rainfall_selections,
    rainfall_status_reason,
    reconcile_daily_rain,
    reconcile_hourly_rain,
)
from grounded_weather_forecast.serve.recalibration import (
    QuantileRecalibrator,
    recalibrate_variable,
)
from grounded_weather_forecast.serve.schema import (
    SCHEMA_VERSION,
    DailyPoint,
    Forecast,
    HourlyPoint,
    MinutelyPoint,
)
from grounded_weather_forecast.serve.score_pool import (
    CalibrationIntegrityError,
    FrozenPool,
    PoolContext,
    PoolKey,
    fails_closed,
)
from grounded_weather_forecast.serve.selection import (
    DEGRADED_METHODS,
    FALLBACK_METHOD,
    RAIN_AMOUNT_METHOD,
    Selection,
    SelectionMap,
    degraded_method_for,
    fallback_chain,
    method_for,
    no_evidence_reason,
)
from grounded_weather_forecast.serve.shadow_capture import capture_issue
from grounded_weather_forecast.serve.surrogate import (
    SURROGATE_VARIABLES,
    fill_from_neighbors,
)

MINUTELY_HORIZON_MINUTES = 60
DAILY_HORIZON_DAYS = 10
OBS_STALENESS = STATION_ANCHOR_MAX_AGE
_MINUTELY_VARIABLES = (
    "temp_c",
    "humidity_pct",
    "dew_point_c",
    "wind_speed_ms",
)


class NoForecastDataError(RuntimeError):
    """No provider forecast is fresh enough to serve from."""


class UnsupportedMethodError(ValueError):
    """An explicit serving method violates the product/variable contract."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything needed to serve one issue time."""

    issue_time: datetime
    hourly: pl.DataFrame
    daily: pl.DataFrame
    minutely: pl.DataFrame
    observation: dict[str, float]
    observation_at: datetime | None
    truth_hourly: pl.DataFrame = field(default_factory=pl.DataFrame)
    completions: pl.DataFrame = field(default_factory=pl.DataFrame)


@dataclass(frozen=True, slots=True)
class VariableBlend:
    point: np.ndarray
    methods: list[str]
    reasons: list[str]
    release_ids: list[str | None]
    quantiles: list[dict[str, float]]
    truth_semantics: str = TruthSemantics.INSTANTANEOUS.value
    # Per-row residual-dressing provenance; None means native (or no) quantiles.
    quantile_sources: tuple[str | None, ...] | None = None
    guarded_release_ids: tuple[str | None, ...] = ()
    # Per row, the release a rainfall safeguard or row fallback replaced.
    replaced_release_ids: tuple[str | None, ...] = ()


def _latest_observation(
    minute: pl.DataFrame, issue_time: datetime
) -> tuple[dict[str, float], datetime | None]:
    if minute.is_empty():
        return {}, None
    recent = minute.filter(
        (pl.col("ts") <= issue_time) & (pl.col("ts") > issue_time - OBS_STALENESS)
    ).sort("ts")
    if recent.is_empty():
        return {}, None
    row = recent.row(recent.height - 1, named=True)
    values = {
        key: float(value)
        for key, value in row.items()
        if isinstance(value, float) and math.isfinite(value)
    }
    observation_at = (
        row["ts"] if any(name in values for name in SURROGATE_VARIABLES) else None
    )
    return values, observation_at


def build_snapshot(
    config: Config, issue_time: datetime, *, capture: bool = False
) -> Snapshot:
    """The as-of view of every source at ``issue_time``, plus current truth."""
    observations = read_observations(config.station)
    _, hourly_truth, daily_truth = build_truth(config, observations=observations)
    causal_minute = build_observation_features(config, observations=observations)
    archive = read_forecast_archive(config.forecasts)
    snapshots = pl.DataFrame(
        {"issue_time": [issue_time]},
        schema={"issue_time": pl.Datetime("us", "UTC")},
    )
    full_hourly = build_hourly_matrix(
        archive.hourly,
        snapshots,
        hourly_truth,
        causal_minute,
        config,
        # Must match the dataset build exactly: training filters ensemble rows
        # to the configured models/variables, so serving must too or EMOS fits
        # its spread coefficient against one predictor and applies it to another.
        ensembles=active_ensembles(config),
        neighbors=active_neighbor_obs(config),
    )
    # The daily aggregates (`ewagg__`, `path__`) see every hourly lead, as in the
    # dataset build; capping first would leave D4+ days partial at serve time
    # while training saw them complete.
    daily = build_daily_matrix(
        archive.daily,
        snapshots,
        full_hourly,
        daily_truth,
        config,
        ensembles_daily=active_ensembles_daily(config),
    ).filter(pl.col("lead_days") < DAILY_HORIZON_DAYS)
    # Strictly below: lead 96 h opens the 96-168h bucket, which is not scored.
    hourly = full_hourly.filter(pl.col("lead_hours") < HOURLY_HORIZON_HOURS)
    minutely = archive.minutely.filter(
        (pl.col("fetched_at") <= issue_time)
        & (
            pl.col("fetched_at")
            > issue_time - timedelta(hours=config.forecasts.max_forecast_age_hours)
        )
    )
    # A source's older vintage cannot fill holes after its latest native path ends.
    minutely = minutely.filter(
        pl.col("fetched_at") == pl.col("fetched_at").max().over("source")
    ).filter(
        (pl.col("valid_time") > issue_time - timedelta(minutes=15))
        & (
            pl.col("valid_time")
            <= issue_time + timedelta(minutes=MINUTELY_HORIZON_MINUTES + 15)
        )
    )
    observation, observation_at = _latest_observation(causal_minute, issue_time)
    observation.update(observed_rainfall(causal_minute, issue_time, config))
    if hourly.is_empty() and daily.is_empty():
        msg = (
            f"no provider forecast within {config.forecasts.max_forecast_age_hours}h "
            f"of {issue_time.isoformat()}"
        )
        raise NoForecastDataError(msg)
    return Snapshot(
        issue_time=issue_time,
        hourly=hourly,
        daily=daily,
        minutely=minutely,
        observation=observation,
        observation_at=observation_at,
        truth_hourly=hourly_truth if capture else pl.DataFrame(),
        completions=archive.completions if capture else pl.DataFrame(),
    )


def _served_snapshot(
    snapshot: Snapshot, train: pl.DataFrame, config: Config
) -> tuple[Snapshot, str | None]:
    """The snapshot the products see, with a labelled neighbour stand-in.

    Only when ``[neighbors].serve_surrogate`` is on and the station has no
    usable reading at all (ADR 0006). The caller keeps the original snapshot
    for the shadow capture, so captured inputs stay the station's own.
    """
    if not config.neighbors.serve_surrogate or snapshot.observation_at is not None:
        return snapshot, None
    fill = fill_from_neighbors(snapshot.hourly, train, config, snapshot.issue_time)
    if fill is None:
        return snapshot, None
    served = replace(
        snapshot,
        hourly=fill.hourly,
        observation={**snapshot.observation, **fill.observation},
    )
    return served, fill.source


_STATEFUL_METHODS = frozenset({"ewa", "boa"})


def _stateful_blender(
    method_id: str,
    slice_: SupervisedSlice,
    config: Config,
    product: str,
    variable_name: str,
    *,
    dataset_id: str | None = None,
) -> Blender:
    """Warm-started online experts: validate state, advance its cursors, save.

    The latest state may come from an older dataset fingerprint: its schema,
    source set, and processed-prefix digests decide compatibility. Any
    mismatch falls back to a full replay.
    """
    from grounded_weather_forecast.artifacts import (  # noqa: PLC0415
        ArtifactError,
        ArtifactStore,
    )
    from grounded_weather_forecast.blenders.experts import (  # noqa: PLC0415
        OnlineExperts,
    )

    store = ArtifactStore(config.artifacts_dir / "state")
    fingerprint = dataset_id if dataset_id is not None else dataset_fingerprint(config)
    blender = None
    try:
        _, state = store.load_latest_state(
            method_id=method_id,
            product=product,
            variable=variable_name,
        )
        if state.get("sources") == list(slice_.x.sources):
            blender = OnlineExperts.from_state(state, method_id).advance(slice_)
    except (ArtifactError, ValueError, OSError):
        blender = None
    if blender is None:
        fitted = get_factory(method_id)().fit(slice_)
        if not isinstance(fitted, OnlineExperts):  # pragma: no cover - registry gap
            return fitted
        blender = fitted
    with suppress(ArtifactError, OSError):
        store.save(
            fingerprint=fingerprint,
            method_id=method_id,
            product=product,
            variable=variable_name,
            state=blender.to_state(),
        )
    return blender


def _fit_methods(
    train: pl.DataFrame,
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    method_ids: set[str],
    *,
    daily: bool,
    semantics: TruthSemantics,
    config: Config | None = None,
    issue_time: datetime | None = None,
    fit_diagnostics: FitDiagnostics | None = None,
    detached: bool = False,
    dataset_id: str | None = None,
) -> tuple[dict[str, BlendResult], ForecastMatrix] | None:
    """Fit each needed method on history and predict the snapshot's rows."""
    product = "daily" if daily else "hourly"
    if fit_diagnostics is not None:
        fit_diagnostics.start_fit(product, variable.name, semantics.value)
    truth_sources = matrix_sources(train)
    if not truth_sources:
        if fit_diagnostics is not None:
            fit_diagnostics.note_branch(
                product,
                variable.name,
                semantics.value,
                FitUnavailableBranch.NO_FORECAST_COLUMNS,
            )
        return None
    slice_ = to_supervised_slice(train, variable, daily=daily, semantics=semantics)
    if slice_.x.n_rows == 0:
        if fit_diagnostics is not None:
            fit_diagnostics.note_branch(
                product,
                variable.name,
                semantics.value,
                FitUnavailableBranch.EMPTY_SLICE,
            )
        return None
    x = to_forecast_matrix(predict_frame, variable, daily=daily, sources=truth_sources)
    results: dict[str, BlendResult] = {}
    for method_id in sorted(method_ids):
        if not detached and config is not None and method_id in _STATEFUL_METHODS:
            blender = _stateful_blender(
                method_id,
                slice_,
                config,
                product,
                variable.name,
                dataset_id=dataset_id,
            )
        elif method_id == RAIN_AMOUNT_METHOD:
            from grounded_weather_forecast.blenders.orographic import (  # noqa: PLC0415
                OrographicEqualWeight,
            )

            prior = (
                config.orographic_prior_at(issue_time) if config is not None else None
            )
            blender = OrographicEqualWeight(
                prior_scale=prior.scale if prior is not None else None
            ).fit(slice_)
        else:
            blender = get_factory(method_id)().fit(slice_)
        if not detached and config is not None and issue_time is not None:
            snapshot_observability(
                blender,
                method_id=method_id,
                product=product,
                variable=variable.name,
                config=config,
                issue_time=issue_time,
                dataset_id=dataset_id,
            )
        results[method_id] = blender.predict(x)
    return results, x


def _cold_start_equal_weight(
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    *,
    daily: bool,
) -> np.ndarray:
    sources = matrix_sources(predict_frame)
    if not sources:
        return np.full(predict_frame.height, np.nan)
    matrix = to_forecast_matrix(predict_frame, variable, daily=daily, sources=sources)
    with np.errstate(invalid="ignore"):
        counts = matrix.availability.sum(axis=1)
        totals = np.where(matrix.availability, matrix.values, 0.0).sum(axis=1)
        return np.where(counts > 0, totals / counts, np.nan)


def _validated_selection(
    selection: Selection,
    product: Product,
    variable: VariableSpec,
    *,
    explicit: bool,
    rain_prior_available: bool,
) -> Selection:
    """Validate registration and compatibility before fitting a method."""
    try:
        get_factory(selection.method_id)
    except UnknownMethodError as exc:
        if explicit:
            raise UnsupportedMethodError(str(exc.args[0])) from exc
        return Selection(
            degraded_method_for(
                variable.name, rain_prior_available=rain_prior_available
            ),
            reason=f"degraded stale selection: unknown method {selection.method_id}",
            degraded=True,
        )
    if selection.method_id == RAIN_AMOUNT_METHOD and not rain_prior_available:
        if explicit:
            msg = "orographic_equal_weight requires a [precipitation.orographic_prior] effective by the issue time"
            raise UnsupportedMethodError(msg)
        return Selection(
            degraded_method_for(variable.name),
            reason="degraded stale selection: orographic prior is unavailable at issue time",
            degraded=True,
        )
    if supports_product(selection.method_id, product, variable):
        return selection
    if explicit:
        msg = (
            f"method {selection.method_id!r} does not support "
            f"{product.value}.{variable.name}; choose a compatible method or use auto"
        )
        raise UnsupportedMethodError(msg)
    return Selection(
        degraded_method_for(variable.name, rain_prior_available=rain_prior_available),
        reason=(
            f"degraded stale selection: {selection.method_id} does not "
            f"support {product.value}.{variable.name}"
        ),
        degraded=True,
    )


def _row_selections(
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    selections: SelectionMap,
    config: Config,
    *,
    daily: bool,
    force_method: str | None,
    issue_time: datetime | None,
) -> list[Selection]:
    """The validated method choice for every row, by its lead bucket."""
    product = "daily" if daily else "hourly"
    product_kind = Product.DAILY if daily else Product.HOURLY
    buckets = _lead_buckets(predict_frame, daily=daily)
    rain_prior_available = config.orographic_prior_at(issue_time) is not None
    return [
        _validated_selection(
            selection,
            product_kind,
            variable,
            explicit=force_method is not None or selection.pinned,
            rain_prior_available=rain_prior_available,
        )
        for selection in (
            Selection(force_method, reason="forced by --method")
            if force_method
            else method_for(
                selections,
                product,
                variable.name,
                bucket,
                config,
                issue_time=issue_time,
            )
            for bucket in buckets
        )
    ]


def _lead_buckets(predict_frame: pl.DataFrame, *, daily: bool) -> list[str | None]:
    leads = (
        predict_frame["lead_days"] if daily else predict_frame["lead_hours"]
    ).to_list()
    return [daily_bucket(lead) if daily else hourly_bucket(lead) for lead in leads]


def _recalibrator(
    config: Config, product: str, context: PoolContext | None
) -> QuantileRecalibrator | None:
    mode = config.predict.quantile_recalibration.get(product, "none")
    if mode == "none":
        return None
    return QuantileRecalibrator(
        config.dataset.dir / "scores", product, config, mode, context
    )


def _blended_rows(
    results: dict[str, BlendResult],
    chosen: list[Selection],
    height: int,
) -> tuple[FloatArray, list[dict[str, float]]]:
    """Gather each row's point and quantiles from the method that owns it."""
    point = np.full(height, np.nan)
    quantiles: list[dict[str, float]] = []
    for row, selection in enumerate(chosen):
        result = results[selection.method_id]
        point[row] = result.point[row]
        quantiles.append(
            {
                str(level): float(result.quantiles[row, index])
                for index, level in enumerate(result.quantile_levels)
            }
            if result.quantiles is not None
            else {}
        )
    return point, quantiles


def _rainfall_choices(
    train: pl.DataFrame,
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    chosen: list[Selection],
    config: Config,
    *,
    daily: bool,
    force_method: str | None,
    rain_prior_available: bool,
) -> tuple[list[Selection], tuple[str | None, ...]]:
    if variable.name not in RAIN_VARIABLES or force_method is not None:
        return chosen, ()
    guarded = rainfall_selections(
        train,
        chosen,
        _lead_buckets(predict_frame, daily=daily),
        daily=daily,
        timezone=config.station.timezone,
        variable=variable.name,
        rain_prior_available=rain_prior_available,
    )
    removed = tuple(
        before.release_id if after.release_id is None else None
        for before, after in zip(chosen, guarded, strict=True)
    )
    return guarded, removed


def _record_unavailable_fit(
    diagnostics: FitDiagnostics,
    selections: Sequence[Selection],
    variable: VariableSpec,
    semantics: TruthSemantics,
    *,
    daily: bool,
) -> None:
    diagnostics.record_unavailable(
        (selection.release_id for selection in selections),
        product="daily" if daily else "hourly",
        variable=variable.name,
        truth_semantics=semantics.value,
        truth_column=truth_column_for(variable, semantics),
    )


def _cold_start_allowed(chosen: Sequence[Selection], *, automatic: bool) -> bool:
    """Without training truth, may this variable serve the fit-free mean?

    ``equal_weight`` needs no fit. With no release and no explicit ``--method``,
    an automatic degraded selection or a config pin to one of the degraded
    methods (station-frame grounding, orographic rain scaling) may also serve
    the fit-free mean: they cannot be fitted, so they must not be claimed
    (ADR 0005). A promoted fitted method or an explicitly forced degraded
    method stays unavailable.
    """
    return all(
        selection.method_id == FALLBACK_METHOD
        or (
            automatic
            and selection.method_id in DEGRADED_METHODS
            and selection.release_id is None
        )
        for selection in chosen
    )


def _cold_start_reason(selection: Selection) -> str:
    if selection.pinned and selection.method_id in DEGRADED_METHODS:
        return (
            f"degraded cold start: {selection.method_id} (pinned) "
            "has no scoreable training truth"
        )
    if selection.degraded:
        return selection.reason
    return "degraded cold start: no scoreable training truth"


def _fit_fallback(
    train: pl.DataFrame,
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    method_id: str,
    *,
    daily: bool,
    semantics: TruthSemantics,
    config: Config,
    issue_time: datetime | None,
    detached: bool = False,
) -> dict[str, BlendResult]:
    """Fit one fallback method; an unavailable or failing fit offers nothing.

    No diagnostics are passed: the selected methods' fit already recorded the
    variable's availability, and a second ``start_fit`` would reset it.
    """
    try:
        fitted = _fit_methods(
            train,
            predict_frame,
            variable,
            {method_id},
            daily=daily,
            detached=detached,
            semantics=semantics,
            config=config,
            issue_time=issue_time,
        )
    except (ValueError, ArithmeticError):
        return {}
    return {} if fitted is None else dict(fitted[0])


def _finite_point(results: dict[str, BlendResult], method_id: str, row: int) -> bool:
    result = results.get(method_id)
    return result is not None and math.isfinite(float(result.point[row]))


def _with_fallbacks(
    results: dict[str, BlendResult],
    chosen: list[Selection],
    chain: tuple[str, ...],
    fit: Callable[[str], dict[str, BlendResult]],
) -> list[Selection]:
    """Replace each abstaining row's method with the first finite fallback.

    A promoted ``persistence`` slice returns NaN while the station is down;
    serving that as null is never better than a labelled station-frame
    fallback. Fallbacks are fitted lazily, only when some row needs them, and
    added to ``results`` so the caller gathers their points.
    """
    resolved = list(chosen)
    attempted = set(results)
    for row, selection in enumerate(chosen):
        if _finite_point(results, selection.method_id, row):
            continue
        for fallback in chain:
            if fallback not in attempted:
                attempted.add(fallback)
                if (fitted := fit(fallback).get(fallback)) is not None:
                    results[fallback] = fitted
            if fallback != selection.method_id and _finite_point(
                results, fallback, row
            ):
                resolved[row] = _fallback_selection(selection, fallback)
                break
    return resolved


def _fallback_selection(selection: Selection, fallback: str) -> Selection:
    pinned = " (pinned)" if selection.pinned else ""
    return Selection(
        fallback,
        reason=(
            f"degraded fallback: {selection.method_id}{pinned} gave no value "
            f"for this row; served {fallback}"
        ),
        degraded=True,
        truth_semantics=selection.truth_semantics,
    )


def _blend_variable(
    train: pl.DataFrame,
    predict_frame: pl.DataFrame,
    variable: VariableSpec,
    selections: SelectionMap,
    config: Config,
    *,
    daily: bool,
    semantics: TruthSemantics,
    force_method: str | None = None,
    issue_time: datetime | None = None,
    dresser: ResidualDresser | None = None,
    recalibrator: QuantileRecalibrator | None = None,
    fit_diagnostics: FitDiagnostics | None = None,
    detached: bool = False,
) -> VariableBlend | None:
    """Per row: the prediction of the method selected for that row's bucket."""
    rain_prior_available = config.orographic_prior_at(issue_time) is not None
    chosen = _row_selections(
        predict_frame,
        variable,
        selections,
        config,
        daily=daily,
        force_method=force_method,
        issue_time=issue_time,
    )
    chosen = [
        _selection_for_semantics(
            selection,
            semantics,
            variable,
            explicit=force_method is not None or selection.pinned,
            rain_prior_available=rain_prior_available,
        )
        for selection in chosen
    ]
    validated_selections = chosen
    chosen, guarded_releases = _rainfall_choices(
        train,
        predict_frame,
        variable,
        chosen,
        config,
        daily=daily,
        force_method=force_method,
        rain_prior_available=rain_prior_available,
    )
    dresser_context = getattr(dresser, "context", None)
    dataset_id = dresser_context.dataset if dresser_context is not None else None
    fitted = _fit_methods(
        train,
        predict_frame,
        variable,
        {c.method_id for c in chosen},
        daily=daily,
        detached=detached,
        semantics=semantics,
        config=config,
        issue_time=issue_time,
        fit_diagnostics=fit_diagnostics,
        dataset_id=dataset_id,
    )
    if fitted is None:
        if fit_diagnostics is not None:
            _record_unavailable_fit(
                fit_diagnostics, validated_selections, variable, semantics, daily=daily
            )
        if not _cold_start_allowed(chosen, automatic=force_method is None):
            return None
        point = _cold_start_equal_weight(predict_frame, variable, daily=daily)
        return VariableBlend(
            point=point,
            methods=["equal_weight"] * predict_frame.height,
            reasons=[_cold_start_reason(selection) for selection in chosen],
            release_ids=[None] * predict_frame.height,
            quantiles=[{} for _ in range(predict_frame.height)],
            truth_semantics=semantics.value,
        )
    results, _ = fitted
    guarded = chosen
    if force_method is None:
        chosen = _with_fallbacks(
            results,
            chosen,
            fallback_chain(variable.name, rain_prior_available=rain_prior_available),
            lambda method_id: _fit_fallback(
                train,
                predict_frame,
                variable,
                method_id,
                daily=daily,
                detached=detached,
                semantics=semantics,
                config=config,
                issue_time=issue_time,
            ),
        )
    point, quantiles = _blended_rows(results, chosen, predict_frame.height)
    lead_buckets = _lead_buckets(predict_frame, daily=daily)
    eligible_rows = tuple(
        not (variable.name in RAIN_VARIABLES and selection.degraded)
        for selection in chosen
    )
    quantile_sources = _apply_calibration(
        dresser,
        recalibrator,
        variable,
        semantics,
        chosen,
        lead_buckets,
        point,
        quantiles,
        eligible_rows,
    )
    for index, selection in enumerate(chosen):
        if variable.name in RAIN_VARIABLES and selection.degraded:
            quantiles[index] = {}
    if quantile_sources is not None:
        quantile_sources = tuple(
            None if variable.name in RAIN_VARIABLES and selection.degraded else source
            for selection, source in zip(chosen, quantile_sources, strict=True)
        )
    return VariableBlend(
        point=point,
        methods=[selection.method_id for selection in chosen],
        reasons=[selection.reason for selection in chosen],
        release_ids=[selection.release_id for selection in chosen],
        quantiles=quantiles,
        truth_semantics=semantics.value,
        quantile_sources=quantile_sources,
        guarded_release_ids=guarded_releases,
        replaced_release_ids=_replaced_releases(guarded, chosen, guarded_releases),
    )


def _replaced_releases(
    before: Sequence[Selection],
    after: Sequence[Selection],
    removed: Sequence[str | None],
) -> tuple[str | None, ...]:
    """Per row, the approved release the served selection stands in for.

    The rainfall safeguard reports the release it removed; a row fallback
    replaces a selection, and with it that selection's release. Without
    this the document could not tell either from a slice that never had its
    approval (2026-12-17 review).
    """
    removed = removed or (None,) * len(before)
    return tuple(
        guard or (prior.release_id if served.release_id is None else None)
        for prior, served, guard in zip(before, after, removed, strict=True)
    )


def _selection_for_semantics(
    selection: Selection,
    semantics: TruthSemantics,
    variable: VariableSpec,
    *,
    explicit: bool,
    rain_prior_available: bool,
) -> Selection:
    """Prevent release provenance from crossing truth-target identities."""
    if selection.release_id is None or selection.truth_semantics == semantics.value:
        return selection
    if selection.truth_semantics is None or explicit:
        return replace(
            selection,
            reason=(
                f"{selection.reason}; release evidence is not for "
                f"{semantics.value} truth semantics"
            ),
            release_id=None,
            truth_semantics=semantics.value,
        )
    return Selection(
        degraded_method_for(variable.name, rain_prior_available=rain_prior_available),
        reason=(
            "degraded stale selection: release was evaluated with "
            f"{selection.truth_semantics} truth, requested {semantics.value}"
        ),
        degraded=True,
        truth_semantics=semantics.value,
    )


def _finite(value: float, variable: VariableSpec | None = None) -> float | None:
    if not math.isfinite(value):
        return None
    bounded = float(value)
    if variable is not None:
        if variable.minimum is not None:
            bounded = max(bounded, variable.minimum)
        if variable.maximum is not None:
            bounded = min(bounded, variable.maximum)
    return round(bounded, 3)


def _quantile_grid(raw: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    pairs = sorted((float(level), value) for level, value in raw.items())
    if not pairs:
        return np.empty(0), np.empty(0)
    return (
        np.asarray([level for level, _ in pairs], dtype=np.float64),
        np.asarray([value for _, value in pairs], dtype=np.float64),
    )


def _curve_on(
    raw: dict[str, float], point: float | None, levels: np.ndarray
) -> np.ndarray:
    source_levels, values = _quantile_grid(raw)
    if source_levels.size:
        return np.interp(levels, source_levels, values)
    fallback = np.nan if point is None else point
    return np.full(levels.shape[0], fallback, dtype=np.float64)


def _write_curve(
    raw: dict[str, float], union_levels: np.ndarray, curve: np.ndarray
) -> None:
    source_levels, _ = _quantile_grid(raw)
    if not source_levels.size:
        return
    coherent = np.maximum.accumulate(curve)
    mapped = np.interp(source_levels, union_levels, coherent)
    # `source_levels` IS this dict's sorted key array, so mapping each key back
    # through it would interpolate at exact nodes — an identity.
    for key, value in zip(sorted(raw, key=float), mapped, strict=True):
        raw[key] = float(value)


def _enforce_mapped_pair(
    lower_q: dict[str, float],
    upper_q: dict[str, float],
    lower_point: float | None,
    upper_point: float | None,
    union: np.ndarray,
    *,
    adjust: str,
) -> None:
    """Conservatively preserve coherence after mapping to unequal knot grids."""
    if adjust in {"lower", "both"} and lower_q:
        lower_levels, lower_values = _quantile_grid(lower_q)
        previous = float(union[0])
        for index, level in enumerate(lower_levels):
            bound = float(_curve_on(upper_q, upper_point, np.array([previous]))[0])
            lower_values[index] = min(lower_values[index], bound)
            previous = float(level)
        lower_values = np.maximum.accumulate(lower_values)
        for key, value in zip(sorted(lower_q, key=float), lower_values, strict=True):
            lower_q[key] = float(value)
    if adjust in {"upper", "both"} and upper_q:
        upper_levels, upper_values = _quantile_grid(upper_q)
        for index, _level in enumerate(upper_levels):
            next_level = (
                float(upper_levels[index + 1])
                if index + 1 < upper_levels.shape[0]
                else float(union[-1])
            )
            bound = float(_curve_on(lower_q, lower_point, np.array([next_level]))[0])
            upper_values[index] = max(upper_values[index], bound)
        upper_values = np.maximum.accumulate(upper_values)
        for key, value in zip(sorted(upper_q, key=float), upper_values, strict=True):
            upper_q[key] = float(value)


def _cohere_pair(
    values: dict[str, float | None],
    quantiles: dict[str, dict[str, float]],
    lower_name: str,
    upper_name: str,
    *,
    adjust: str,
) -> None:
    """Enforce ``lower <= upper`` on points and every advertised quantile."""
    lower_q = quantiles.get(lower_name, {})
    upper_q = quantiles.get(upper_name, {})
    lower_levels, _ = _quantile_grid(lower_q)
    upper_levels, _ = _quantile_grid(upper_q)
    union = np.unique(np.concatenate((lower_levels, upper_levels)))
    if union.size:
        lower_curve = _curve_on(lower_q, values.get(lower_name), union)
        upper_curve = _curve_on(upper_q, values.get(upper_name), union)
        paired = np.isfinite(lower_curve) & np.isfinite(upper_curve)
        already_coherent = (
            not paired.any() or (lower_curve[paired] <= upper_curve[paired]).all()
        )
        if not already_coherent:
            match adjust:
                case "lower":
                    lower_curve[paired] = np.minimum(
                        lower_curve[paired], upper_curve[paired]
                    )
                case "upper":
                    upper_curve[paired] = np.maximum(
                        upper_curve[paired], lower_curve[paired]
                    )
                case "both":
                    original_lower = lower_curve.copy()
                    lower_curve[paired] = np.minimum(
                        original_lower[paired], upper_curve[paired]
                    )
                    upper_curve[paired] = np.maximum(
                        original_lower[paired], upper_curve[paired]
                    )
                case _:  # pragma: no cover - private invariant
                    msg = f"unknown coherence adjustment: {adjust}"
                    raise ValueError(msg)
            _write_curve(lower_q, union, lower_curve)
            _write_curve(upper_q, union, upper_curve)
            # Mapping the repaired union curve back to unequal source grids
            # discards knots owned only by the other curve. The neighbour
            # projection restores between-knot coherence, but is intentionally
            # skipped for already-valid inputs because it is not a no-op.
            if not np.array_equal(lower_levels, upper_levels):
                _enforce_mapped_pair(
                    lower_q,
                    upper_q,
                    values.get(lower_name),
                    values.get(upper_name),
                    union,
                    adjust=adjust,
                )
    lower = values.get(lower_name)
    upper = values.get(upper_name)
    if lower is not None and upper is not None:
        match adjust:
            case "lower":
                values[lower_name] = min(lower, upper)
            case "upper":
                values[upper_name] = max(upper, lower)
            case "both":
                values[lower_name], values[upper_name] = (
                    min(lower, upper),
                    max(lower, upper),
                )


def _keep_points_inside_quantiles(
    values: dict[str, float | None], quantiles: dict[str, dict[str, float]]
) -> None:
    for name, raw in quantiles.items():
        point = values.get(name)
        finite = [value for value in raw.values() if math.isfinite(value)]
        if point is not None and finite:
            values[name] = min(max(point, min(finite)), max(finite))


def _cohere_hourly(points: list[HourlyPoint]) -> None:
    """Enforce cross-variable relationships on points and distributions."""
    for point in points:
        _cohere_pair(
            point.values,
            point.quantiles,
            "dew_point_c",
            "temp_c",
            adjust="lower",
        )
        _cohere_pair(
            point.values,
            point.quantiles,
            "wind_speed_ms",
            "wind_gust_ms",
            adjust="upper",
        )
        _keep_points_inside_quantiles(point.values, point.quantiles)
        temperature = point.values.get("temp_c")
        dew_point = point.values.get("dew_point_c")
        if temperature is not None and dew_point is not None:
            point.values["dew_point_c"] = min(dew_point, temperature)
        speed = point.values.get("wind_speed_ms")
        gust = point.values.get("wind_gust_ms")
        if speed is not None and gust is not None:
            point.values["wind_gust_ms"] = max(gust, speed)


def _cohere_daily(points: list[DailyPoint]) -> None:
    for point in points:
        _cohere_pair(
            point.values,
            point.quantiles,
            "temp_min_c",
            "temp_max_c",
            adjust="both",
        )
        _keep_points_inside_quantiles(point.values, point.quantiles)
        low = point.values.get("temp_min_c")
        high = point.values.get("temp_max_c")
        if low is not None and high is not None and low > high:
            point.values["temp_min_c"], point.values["temp_max_c"] = high, low


def _record_rainfall_guards(
    blended: dict[str, VariableBlend],
    points: Sequence[HourlyPoint | DailyPoint],
    effects: RainfallEffects | None,
) -> None:
    if effects is None:
        return
    guarded = [
        (name, result.guarded_release_ids)
        for name, result in blended.items()
        if result.guarded_release_ids
    ]
    if any(
        point.values.get(name) is not None
        for index, point in enumerate(points)
        for name, removed_releases in guarded
        if removed_releases[index] is not None
    ):
        effects.guarded_release_removed = True


def _point_fields(
    blended: dict[str, VariableBlend],
    variables: dict[str, VariableSpec],
    index: int,
) -> dict[str, dict]:
    """The per-variable maps every emitted point carries, for one row.

    Shared by the hourly and daily products, which differ only in their point
    class and time fields — lizard already flagged the two bodies as
    duplicates, so new maps belong here rather than in both.
    """
    values = {
        name: _finite(result.point[index], variables[name])
        for name, result in blended.items()
    }
    quantiles: dict[str, dict[str, float]] = {}
    for name, result in blended.items():
        if values[name] is None:
            continue
        usable = {
            level: value
            for level, raw in result.quantiles[index].items()
            if (value := _finite(raw, variables[name])) is not None
        }
        if usable:
            quantiles[name] = usable
    return {
        "values": values,
        "methods": {name: result.methods[index] for name, result in blended.items()},
        "quantiles": quantiles,
        "quantiles_source": {
            name: source
            for name, result in blended.items()
            if name in quantiles
            and result.quantile_sources is not None
            and (source := result.quantile_sources[index]) is not None
        },
        "selection_reasons": {
            name: result.reasons[index] for name, result in blended.items()
        },
        "release_ids": {
            name: release
            for name, result in blended.items()
            if values[name] is not None
            and (release := result.release_ids[index]) is not None
        },
        "truth_semantics": {
            name: result.truth_semantics for name, result in blended.items()
        },
        "replaced_release_ids": {
            name: release
            for name, result in blended.items()
            if values[name] is not None
            and result.replaced_release_ids
            and (release := result.replaced_release_ids[index]) is not None
        },
    }


def hourly_product(
    snapshot: Snapshot,
    train: pl.DataFrame,
    selections: SelectionMap,
    config: Config,
    semantics: TruthSemantics | Mapping[str, TruthSemantics],
    force_method: str | None = None,
    *,
    effects: RainfallEffects | None = None,
    fit_diagnostics: FitDiagnostics | None = None,
    calibration: PoolContext | None = None,
    detached: bool = False,
) -> tuple[list[HourlyPoint], dict[str, VariableBlend]]:
    """Blended hourly path, plus the per-variable blends for the minutely product."""
    frame = snapshot.hourly.sort("valid_time")
    blended: dict[str, VariableBlend] = {}
    dresser = ResidualDresser(
        config.dataset.dir / "scores", "hourly", config, calibration
    )
    recalibrator = _recalibrator(config, "hourly", calibration)
    for variable in HOURLY_VARIABLES:
        variable_semantics = (
            semantics.get(variable.name, TruthSemantics.INSTANTANEOUS)
            if isinstance(semantics, Mapping)
            else semantics
        )
        result = _blend_variable(
            train,
            frame,
            variable,
            selections,
            config,
            daily=False,
            semantics=variable_semantics,
            force_method=force_method,
            issue_time=snapshot.issue_time,
            dresser=dresser,
            recalibrator=recalibrator,
            detached=detached,
            fit_diagnostics=fit_diagnostics,
        )
        if result is None:
            continue
        blended[variable.name] = result
    variables = {variable.name: variable for variable in HOURLY_VARIABLES}
    points = [
        HourlyPoint(
            valid_time=row["valid_time"].isoformat(),
            lead_hours=round(float(row["lead_hours"]), 2),
            lead_bucket=row["lead_bucket"],
            **_point_fields(blended, variables, index),
        )
        for index, row in enumerate(frame.iter_rows(named=True))
    ]
    _cohere_hourly(points)
    _record_rainfall_guards(blended, points, effects)
    return points, blended


def daily_product(
    snapshot: Snapshot,
    train: pl.DataFrame,
    selections: SelectionMap,
    config: Config,
    force_method: str | None = None,
    *,
    effects: RainfallEffects | None = None,
    fit_diagnostics: FitDiagnostics | None = None,
    calibration: PoolContext | None = None,
    detached: bool = False,
) -> list[DailyPoint]:
    """Daily hi/lo and PoP as their own supervised targets (decision 8).

    The hourly-blend aggregates ride along as ``ewagg__*`` features inside the
    matrix, so a method that can use them (the GBM) does, and one that cannot
    still sees every provider's native daily value.
    """
    frame = snapshot.daily.sort("forecast_date")
    if frame.is_empty():
        return []
    blended: dict[str, VariableBlend] = {}
    dresser = ResidualDresser(
        config.dataset.dir / "scores", "daily", config, calibration
    )
    recalibrator = _recalibrator(config, "daily", calibration)
    for variable in DAILY_VARIABLES:
        result = _blend_variable(
            train,
            frame,
            variable,
            selections,
            config,
            daily=True,
            semantics=TruthSemantics.INSTANTANEOUS,
            force_method=force_method,
            issue_time=snapshot.issue_time,
            dresser=dresser,
            recalibrator=recalibrator,
            detached=detached,
            fit_diagnostics=fit_diagnostics,
        )
        if result is None:
            continue
        blended[variable.name] = result
    variables = {variable.name: variable for variable in DAILY_VARIABLES}
    points = [
        DailyPoint(
            date_local=row["forecast_date"].isoformat(),
            lead_days=int(row["lead_days"]),
            **_point_fields(blended, variables, index),
        )
        for index, row in enumerate(frame.iter_rows(named=True))
    ]
    _cohere_daily(points)
    _record_rainfall_guards(blended, points, effects)
    return points


def _anchor_weight(minutes_ahead: int, tau_hours: float) -> float:
    weight = math.exp(-(minutes_ahead / 60.0) / tau_hours)
    return 0.0 if weight < 0.05 else weight


def _now_forecast(leads: np.ndarray, path: np.ndarray) -> float:
    """The path extrapolated to lead 0 (``np.interp`` would clamp to the
    first hourly value, ~0.5-1 h out, and misstate the anchor residual)."""
    if leads.shape[0] >= 2:
        slope = (path[1] - path[0]) / (leads[1] - leads[0])
        return float(path[0] - slope * leads[0])
    return float(path[0])


def _lead_zero_path(
    leads: np.ndarray, path: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Prepend the same lead-zero extrapolation used by the anchor residual."""
    order = np.argsort(leads, kind="stable")
    ordered_leads, ordered_path = leads[order], path[order]
    if ordered_leads[0] <= 0.0:
        return ordered_leads, ordered_path
    return (
        np.insert(ordered_leads, 0, 0.0),
        np.insert(ordered_path, 0, _now_forecast(ordered_leads, ordered_path)),
    )


def _regime_run(anchored: list[bool], index: int) -> tuple[int, int]:
    """Inclusive bounds of the contiguous same-regime run containing ``index``."""
    start = index
    while start > 0 and anchored[start - 1] == anchored[index]:
        start -= 1
    stop = index
    while stop + 1 < len(anchored) and anchored[stop + 1] == anchored[index]:
        stop += 1
    return start, stop


def _minute_path(
    leads: np.ndarray,
    path: np.ndarray,
    methods: list[str],
    lead: float,
) -> tuple[float, float, bool]:
    """Interpolate within one anchoring regime and return its lead-zero value."""
    order = np.argsort(leads, kind="stable")
    ordered_leads = leads[order]
    ordered_path = path[order]
    ordered_methods = [methods[index] for index in order]
    if ordered_leads.shape[0] == 1:
        value = float(ordered_path[0])
        return value, value, ordered_methods[0].startswith("anchored")
    right = int(np.searchsorted(ordered_leads, lead, side="left"))
    left = max(min(right - 1, ordered_leads.shape[0] - 2), 0)
    # The regime of the row that owns lead zero governs the whole minutely
    # range, and the path may only be drawn from rows sharing it. An
    # ``anchored_*`` row's point already carries its fitted correction, so
    # interpolating across the boundary would fold that correction into a
    # segment reported as un-anchored — anchoring it a second time below, and
    # letting the nowcast leave the bracketing hourly values entirely.
    regimes = [method.startswith("anchored") for method in ordered_methods]
    start, stop = _regime_run(regimes, left)
    # A single-row run holds flat: relaxing the live observation toward that
    # row is the honest nowcast, and the handoff to the next regime happens
    # beyond the minutely horizon rather than as a step inside it.
    segment_leads, segment_path = _lead_zero_path(
        ordered_leads[start : stop + 1],
        ordered_path[start : stop + 1],
    )
    return (
        float(np.interp(lead, segment_leads, segment_path)),
        float(segment_path[0]),
        regimes[left],
    )


@dataclass(frozen=True)
class MinutelyPlan:
    """One promoted minutely path construction for a (variable, bucket)."""

    method_id: str
    tau_hours: float | None = None
    full_shift: bool = False
    persistence: bool = False
    interp_only: bool = False
    predictor: "MinutelyPathMethod | None" = None  # fitted, refit as-of
    selection: Selection | None = None


def _plan_from_selection(
    method_id: str, predictor: "MinutelyPathMethod | None"
) -> MinutelyPlan | None:
    """Map a promoted minutely method id back to its path parameters."""
    match method_id:
        case "minutely_interp":
            return MinutelyPlan(method_id, interp_only=True)
        case "minutely_persistence":
            return MinutelyPlan(method_id, persistence=True)
        case "minutely_anchor_full":
            return MinutelyPlan(method_id, full_shift=True)
        case _ if method_id.startswith("minutely_anchor_tau_"):
            raw = method_id.removeprefix("minutely_anchor_tau_").removesuffix("h")
            try:
                return MinutelyPlan(method_id, tau_hours=float(raw))
            except ValueError:
                return None
        case "minutely_ramp" | "minutely_fitted_slope":
            if predictor is None:
                return None
            return MinutelyPlan(method_id, predictor=predictor)
        case _:
            return None


def _fitted_minutely_predictor(
    config: Config,
    method_id: str,
    variable_name: str,
    hourly_train: pl.DataFrame,
    minute_truth: pl.DataFrame | None = None,
) -> "MinutelyPathMethod | None":
    """Refit a promoted ramp/slope response on the as-of training data.

    ``hourly_train`` is already filtered to rows whose HOURLY truth was
    knowable at issue time — every derived minute is at least an hour old,
    so the minute truth clock is satisfied a fortiori.
    """
    from grounded_weather_forecast.backtest.minutely import (  # noqa: PLC0415
        _PATH_MAX_LEAD_HOURS,
        _RAMP_CLIP,
        _SLOPE_CLIP,
        _FittedResponse,
        minute_frame,
    )
    from grounded_weather_forecast.blenders.combine import (  # noqa: PLC0415
        GroundedEqualWeight,
    )
    from grounded_weather_forecast.dataset.matrix import (  # noqa: PLC0415
        matrix_sources,
        to_forecast_matrix,
        to_supervised_slice,
    )
    from grounded_weather_forecast.dataset.truth import (  # noqa: PLC0415
        truth_minute_grid,
    )

    truth_file = config.dataset.dir / "truth_minute.parquet"
    truth_column = f"t__{variable_name}__inst"
    if (
        (minute_truth is None and not truth_file.exists())
        or hourly_train.is_empty()
        or truth_column not in hourly_train.columns
    ):
        return None
    try:
        truth = (
            minute_truth
            if minute_truth is not None
            else pl.read_parquet(truth_file, glob=False)
        )
        grid = truth_minute_grid(truth, [variable_name])
        scored = hourly_train.filter(pl.col(truth_column).is_not_null())
        if scored.is_empty() or grid.is_empty():
            return None
        variable = hourly_variable(variable_name)
        proxy = GroundedEqualWeight().fit(
            to_supervised_slice(
                scored,
                variable,
                daily=False,
                semantics=TruthSemantics.INSTANTANEOUS,
            )
        )
        path_rows = hourly_train.filter(
            pl.col("lead_hours") <= _PATH_MAX_LEAD_HOURS
        ).sort("issue_time", "lead_hours")
        if path_rows.is_empty():
            return None
        base = proxy.predict(
            to_forecast_matrix(path_rows, variable, sources=matrix_sources(scored))
        ).point
        train = minute_frame(path_rows, grid, variable_name, base, 1)
        if train.height == 0:
            return None
        clip = _RAMP_CLIP if method_id == "minutely_ramp" else _SLOPE_CLIP
        return _FittedResponse(
            method_id=method_id,
            clip=clip,
            monotone_non_increasing=method_id == "minutely_ramp",
        ).fit(train)
    except (ValueError, pl.exceptions.PolarsError):
        return None


def _minutely_plans(
    config: Config,
    selections: SelectionMap,
    hourly_train: pl.DataFrame,
    minute_truth: pl.DataFrame | None = None,
) -> dict[str, dict[str, MinutelyPlan]] | None:
    """Promoted or pinned minutely constructions per (variable, minutely bucket).

    Each slice goes through ``method_for``, as hourly and daily do, so a
    ``[predict.methods]`` pin applies at serve time over any approval.
    None (or a missing bucket entry) leaves the config-tau fallback path
    untouched — the closure is inert until minutely evidence exists.
    """
    plans: dict[str, dict[str, MinutelyPlan]] = {}
    fitted_cache: dict[tuple[str, str], "MinutelyPathMethod | None"] = {}
    for name in _MINUTELY_VARIABLES:
        per_bucket: dict[str, MinutelyPlan] = {}
        for bucket in MINUTELY_BUCKETS:
            found = method_for(selections, "minutely", name, bucket.label, config)
            if not found.method_id.startswith("minutely_"):
                continue
            predictor: MinutelyPathMethod | None = None
            if found.method_id in ("minutely_ramp", "minutely_fitted_slope"):
                cache_key = (found.method_id, name)
                if cache_key not in fitted_cache:
                    fitted_cache[cache_key] = _fitted_minutely_predictor(
                        config, found.method_id, name, hourly_train, minute_truth
                    )
                predictor = fitted_cache[cache_key]
            plan = _plan_from_selection(found.method_id, predictor)
            if plan is not None:
                per_bucket[bucket.label] = replace(plan, selection=found)
        if per_bucket:
            plans[name] = per_bucket
    return plans or None


def _apply_minutely_plan(
    plan: MinutelyPlan,
    interpolated: float,
    observed: float | None,
    now_forecast: float,
    minute: int,
) -> tuple[float, str]:
    """One minute's value under a promoted construction, honestly labeled.

    A plan that needs the observation degrades to pure interpolation — and
    says so — when none is fresh enough, mirroring the backtest where those
    rows scored as the base path or dropped.
    """
    if plan.interp_only:
        return interpolated, plan.method_id
    if observed is None:
        return interpolated, "minutely_interp"
    if plan.persistence:
        return observed, plan.method_id
    residual = observed - now_forecast
    if plan.full_shift:
        return interpolated + residual, plan.method_id
    if plan.tau_hours is not None:
        weight = _anchor_weight(minute, plan.tau_hours)
        return interpolated + weight * residual, plan.method_id
    predictor = plan.predictor
    if predictor is not None:
        from grounded_weather_forecast.backtest.minutely import (  # noqa: PLC0415
            MinuteFrame,
        )

        lead = minute / 60.0
        single = MinuteFrame(
            issue_time=pl.Series("issue_time", [], dtype=pl.Datetime("us", "UTC")),
            valid_time=pl.Series("valid_time", [], dtype=pl.Datetime("us", "UTC")),
            lead_hours=np.asarray([lead]),
            base=np.asarray([interpolated]),
            observation=np.asarray([observed]),
            residual=np.asarray([residual]),
            y_true=np.asarray([np.nan]),
        )
        prediction = predictor.predict(single)
        return float(prediction[0]), plan.method_id
    return interpolated, "minutely_interp"


@dataclass(frozen=True, slots=True)
class _MinuteInputs:
    """One minute's interpolated path value and its anchoring context."""

    interpolated: float
    now_forecast: float
    observed: float | None
    already_anchored: bool
    minute: int


def _minutely_construction(
    inputs: _MinuteInputs, plan: MinutelyPlan | None, fallback_tau_hours: float
) -> tuple[float, str]:
    """The served minute value and its label: promoted plan or fallback decay.

    Persistence never reads the hourly path, so it cannot anchor a second time:
    a promoted persistence plan serves on any path. Path-dependent plans are
    skipped on an already anchored path, which is interpolated unchanged.
    """
    overrides_anchor = (
        plan is not None and plan.persistence and inputs.observed is not None
    )
    if plan is not None and (overrides_anchor or not inputs.already_anchored):
        return _apply_minutely_plan(
            plan,
            inputs.interpolated,
            inputs.observed,
            inputs.now_forecast,
            inputs.minute,
        )
    value = inputs.interpolated
    if inputs.observed is not None and not inputs.already_anchored:
        residual = inputs.observed - inputs.now_forecast
        value += _anchor_weight(inputs.minute, fallback_tau_hours) * residual
    return value, "anchored_hourly_blend"


def _minutely_provenance(
    plan: MinutelyPlan | None, method: str, value: float | None
) -> Selection | None:
    if plan is None or plan.selection is None or value is None:
        return None
    return plan.selection if method == plan.selection.method_id else None


def _skipped_plan(
    plan: MinutelyPlan | None, method: str, value: float | None
) -> tuple[str | None, str] | None:
    """A plan serving deliberately left unapplied: its release, and why.

    ``anchored_hourly_blend`` with a plan means the hourly path was already
    anchored; ``minutely_interp`` from another plan means no observation was
    fresh enough. Both used to read like a slice with no plan at all, so a
    plan that failed to load passed as a deliberate skip (2026-12-17
    review).
    """
    if plan is None or plan.selection is None or value is None:
        return None
    if method == plan.method_id:
        return None
    match method:
        case "anchored_hourly_blend":
            why = "the hourly path is already anchored, so the minutes only interpolate it"
        case "minutely_interp":
            why = "no observation is fresh enough, so the minutes only interpolate"
        case _:
            return None
    kind = "pinned" if plan.selection.pinned else "approved"
    return (
        plan.selection.release_id,
        f"{kind} minutely plan {plan.method_id} not applied: {why}",
    )


def minutely_product(
    snapshot: Snapshot,
    hourly_blend: dict[str, VariableBlend],
    config: Config,
    plans: dict[str, dict[str, MinutelyPlan]] | None = None,
) -> list[MinutelyPoint]:
    """The anchored nowcast: hourly path interpolated to minutes, anchored ONCE.

    When the selected hourly method is already an ``anchored_*`` blender, its
    fitted correction is baked into the path and the minutely product only
    interpolates — anchoring is applied exactly once, by whichever stage the
    leaderboard promoted; a promoted path-dependent minutely plan never
    overrides that (the minutely evidence was built on un-anchored proxies).
    Promoted persistence is the exception: it serves the fresh observation
    without reading the path, so it applies on anchored paths too. On un-anchored
    paths, ``plans`` applies the promoted construction per minutely bucket;
    absent a plan the config decay stays the named no-evidence fallback.
    """
    frame = snapshot.hourly.sort("valid_time")
    if frame.is_empty():
        return []
    leads = frame["lead_hours"].to_numpy().astype(float)
    precip = native_rainfall(snapshot.minutely)
    points: list[MinutelyPoint] = []
    for minute in range(1, MINUTELY_HORIZON_MINUTES + 1):
        valid = snapshot.issue_time + timedelta(minutes=minute)
        lead = minute / 60.0
        bucket_label = minutely_bucket(lead)
        values: dict[str, float | None] = {}
        applied: dict[str, str] = {}
        provenance: dict[str, Selection] = {}
        skips: dict[str, tuple[str | None, str]] = {}
        for name in _MINUTELY_VARIABLES:
            blend = hourly_blend.get(name)
            if blend is None or not np.isfinite(blend.point).any():
                continue
            usable = np.isfinite(blend.point)
            usable_leads, path = leads[usable], blend.point[usable]
            usable_methods = [
                method
                for method, available in zip(blend.methods, usable, strict=True)
                if available
            ]
            interpolated, now_forecast, already_anchored = _minute_path(
                usable_leads,
                path,
                usable_methods,
                lead,
            )
            observed = snapshot.observation.get(name)
            plan = (
                (plans or {}).get(name, {}).get(bucket_label)
                if bucket_label is not None
                else None
            )
            interpolated, method_label = _minutely_construction(
                _MinuteInputs(
                    interpolated=interpolated,
                    now_forecast=now_forecast,
                    observed=observed,
                    already_anchored=already_anchored,
                    minute=minute,
                ),
                plan,
                config.predict.minutely_tau_hours,
            )
            values[name] = _finite(interpolated, hourly_variable(name))
            applied[name] = method_label
            if (
                selected := _minutely_provenance(plan, method_label, values[name])
            ) is not None:
                provenance[name] = selected
            elif (
                skipped := _skipped_plan(plan, method_label, values[name])
            ) is not None:
                skips[name] = skipped
        temperature = values.get("temp_c")
        dew_point = values.get("dew_point_c")
        if temperature is not None and dew_point is not None:
            values["dew_point_c"] = min(dew_point, temperature)
        intensity, pop = precip.get(valid, (None, None))
        finite_intensity = (
            _finite(
                float(intensity),
                VariableSpec(
                    "precip_intensity_mmh",
                    HOURLY_VARIABLES[0].kind,
                    "mm/h",
                    minimum=0.0,
                ),
            )
            if intensity is not None
            else None
        )
        finite_pop = (
            _finite(float(pop), hourly_variable("pop")) if pop is not None else None
        )
        points.append(
            MinutelyPoint(
                valid_time=valid.isoformat(),
                minutes_ahead=minute,
                temp_c=values.get("temp_c"),
                humidity_pct=values.get("humidity_pct"),
                dew_point_c=values.get("dew_point_c"),
                wind_speed_ms=values.get("wind_speed_ms"),
                precip_intensity_mmh=finite_intensity,
                pop=finite_pop,
                release_ids={
                    name: selected.release_id
                    for name, selected in provenance.items()
                    if selected.release_id is not None
                },
                selection_reasons={
                    **{name: why for name, (_, why) in skips.items()},
                    **{name: selected.reason for name, selected in provenance.items()},
                },
                replaced_release_ids={
                    name: release
                    for name, (release, _) in skips.items()
                    if release is not None
                },
                truth_semantics={
                    name: selected.truth_semantics or "inst"
                    for name, selected in provenance.items()
                },
                methods={
                    **{
                        name: applied.get(name, "anchored_hourly_blend")
                        for name in values
                    },
                    **(
                        {
                            "precip_intensity_mmh": "native_equal_weight",
                            "pop": "native_equal_weight",
                        }
                        if intensity is not None or pop is not None
                        else {}
                    ),
                },
            )
        )
    return points


def _raw_training_matrix(
    config: Config, product: str, frame: pl.DataFrame | None = None
) -> pl.DataFrame:
    if frame is not None:
        return frame
    path = matrix_path(config.dataset.dir, product, "live")
    return pl.read_parquet(path, glob=False) if path.exists() else pl.DataFrame()


def _training_matrix(
    config: Config,
    product: str,
    issue_time: datetime,
    *,
    frame: pl.DataFrame | None = None,
    fit_diagnostics: FitDiagnostics | None = None,
) -> pl.DataFrame:
    frame = _raw_training_matrix(config, product, frame)
    if frame.is_empty():
        eligible = frame
    else:
        known_at = (
            daily_truth_known_at(frame, config.station.timezone)
            if product == "daily"
            else hourly_truth_known_at(frame)
        )
        eligible = frame.with_columns(known_at).filter(
            (pl.col("issue_time") <= issue_time)
            & (pl.col("truth_known_at") <= issue_time)
        )
    if fit_diagnostics is not None:
        fit_diagnostics.capture_training(product, frame)
    return eligible


def _served_release_ids(
    hourly: list[HourlyPoint],
    daily: list[DailyPoint],
    minutely: list[MinutelyPoint] | None = None,
) -> list[str]:
    """Release ids present on predictions that were actually emitted."""
    return sorted(
        {
            release_id
            for point in (*hourly, *daily, *(minutely or []))
            for release_id in point.release_ids.values()
        }
    )


def _calibration_context(
    fingerprint: str,
    matrix: pl.DataFrame,
    truth: pl.DataFrame,
    issue_time: datetime,
    *,
    historical: bool,
    pools: Mapping[PoolKey, FrozenPool] | None = None,
) -> PoolContext:
    signature = (frozenset(matrix_sources(matrix)), matrix_feature_columns(matrix))
    return PoolContext(fingerprint, signature, truth, issue_time, historical, pools)


def predict(
    config: Config,
    selections: SelectionMap,
    now: datetime | None = None,
    semantics: TruthSemantics | Mapping[str, TruthSemantics] = (
        TruthSemantics.INSTANTANEOUS
    ),
    force_method: str | None = None,
    dataset_snapshot: LiveDatasetSnapshot | None = None,
    *,
    approved_release_loaded: bool = False,
    shadow_capture: Path | None = None,
) -> Forecast:
    """Assemble the whole forecast document for one issue time."""
    issue_time = (now or datetime.now(tz=UTC)).replace(second=0, microsecond=0)
    if now is not None:
        archived = load_archived_forecast(
            config.predict.history_path, issue_time.isoformat()
        )
        if archived is not None:
            if shadow_capture is not None:
                logging.getLogger(__name__).warning(
                    "Shadow capture unavailable: cannot export original inputs for an archived forecast"
                )
            return archived
    snapshot = build_snapshot(config, issue_time, capture=shadow_capture is not None)
    return _calculate(
        config,
        selections,
        snapshot,
        dataset_snapshot,
        semantics,
        force_method,
        approved_release_loaded=approved_release_loaded,
        historical=now is not None,
        shadow_capture=shadow_capture,
    )


@dataclass(frozen=True, slots=True)
class ReplayInputs:
    """As-of policy inputs. The caller supplies the actual availability bounds."""

    snapshot: Snapshot
    training: LiveDatasetSnapshot
    selections: SelectionMap
    semantics: TruthSemantics | Mapping[str, TruthSemantics]
    policy_available: datetime
    inputs_available: datetime
    pools: Mapping[PoolKey, FrozenPool]
    unavailable_reason: str


def replay_policy(
    config: Config, inputs: ReplayInputs, *, force_method: str | None = None
) -> Forecast:
    """Recalculate a policy without archive replay, online state, score scans or observability writes."""
    return _run_policy(config, inputs, force_method=force_method, detached=True)


def issue_policy(config: Config, inputs: ReplayInputs) -> Forecast:
    """Use the frozen policy for a new issuance, maintaining online state and telemetry."""
    return _run_policy(config, inputs, force_method=None, detached=False)


def _apply_calibration(
    dresser: ResidualDresser | None,
    recalibrator: QuantileRecalibrator | None,
    variable: VariableSpec,
    semantics: TruthSemantics,
    chosen: list[Selection],
    lead_buckets: list[str | None],
    point: FloatArray,
    quantiles: list[dict[str, float]],
    eligible_rows: tuple[bool, ...],
) -> tuple[str | None, ...] | None:
    quantile_sources: tuple[str | None, ...] | None = None
    if dresser is not None:
        try:
            quantile_sources = dress_variable(
                dresser,
                variable,
                semantics,
                chosen,
                lead_buckets,
                point,
                quantiles,
                eligible_rows=eligible_rows,
            )
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            if fails_closed(getattr(dresser, "context", None), exc):
                raise
            quantile_sources = None
    if recalibrator is not None:
        try:
            quantile_sources = recalibrate_variable(
                recalibrator,
                variable,
                semantics,
                chosen,
                lead_buckets,
                quantiles,
                quantile_sources,
                eligible_rows=eligible_rows,
            )
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            if fails_closed(getattr(recalibrator, "context", None), exc):
                raise
    return quantile_sources


def _validate_live_frame(frame: pl.DataFrame, *, require_column: bool) -> None:
    if frame.is_empty():
        return
    if "source_kind" not in frame.columns:
        if require_column:
            raise ValueError("policy replay requires live training inputs")
        return
    kinds = set(frame["source_kind"].drop_nulls().unique().to_list())
    if len(kinds) > 1:
        msg = f"policy replay mixes source kinds {sorted(map(str, kinds))}"
        raise MixedProvenanceError(msg)
    if frame["source_kind"].null_count() or kinds != {"live"}:
        raise ValueError("policy replay requires live inputs")


def _validate_policy_pools(inputs: ReplayInputs, issue: datetime) -> None:
    signatures = {
        "hourly": (
            frozenset(matrix_sources(inputs.training.hourly)),
            matrix_feature_columns(inputs.training.hourly),
        ),
        "daily": (
            frozenset(matrix_sources(inputs.training.daily)),
            matrix_feature_columns(inputs.training.daily),
        ),
    }
    for key, pool in inputs.pools.items():
        expected_signature = signatures.get(key[0])
        if (
            pool.available_at > issue
            or pool.dataset != inputs.training.fingerprint
            or pool.fingerprint() != pool.checksum
            or "method_id" not in pool.frame.columns
            or tuple(pool.frame.columns) != key[4]
            or not set(pool.frame["method_id"]) <= key[3]
            or (
                pool.signature is not None
                and expected_signature is not None
                and pool.signature != expected_signature
            )
        ):
            raise CalibrationIntegrityError("future or inconsistent calibration inputs")


def _validate_snapshot_clocks(snapshot: Snapshot, issue: datetime) -> None:
    for frame in (snapshot.hourly, snapshot.daily, snapshot.minutely):
        for clock in ("issue_time", "fetched_at", "completed_at"):
            if (
                clock in frame.columns
                and frame.filter(
                    pl.col(clock).is_null() | (pl.col(clock) > issue)
                ).height
            ):
                raise ValueError("unavailable provider data at issue")
    for frame in (snapshot.hourly, snapshot.daily):
        if (
            "issue_time" in frame.columns
            and frame.filter(pl.col("issue_time") != issue).height
        ):
            raise ValueError("unavailable provider data at issue")
    for name in snapshot.hourly.columns:
        if (name.startswith("age__") or name.endswith("__age_min")) and (
            snapshot.hourly.filter(pl.col(name).is_finite() & (pl.col(name) < 0)).height
        ):
            raise ValueError("unavailable provider data at issue")


def _run_policy(
    config: Config, inputs: ReplayInputs, *, force_method: str | None, detached: bool
) -> Forecast:
    snapshot = inputs.snapshot
    issue = snapshot.issue_time
    if issue.utcoffset() is None or any(
        instant is not None and (instant.utcoffset() is None or instant > issue)
        for instant in (
            inputs.policy_available,
            inputs.inputs_available,
            snapshot.observation_at,
        )
    ):
        raise ValueError("future or naive policy inputs")
    _validate_policy_pools(inputs, issue)
    for frame in (inputs.training.hourly, inputs.training.daily):
        _validate_live_frame(frame, require_column=True)
    for frame in (snapshot.hourly, snapshot.daily):
        _validate_live_frame(frame, require_column=True)
    _validate_live_frame(snapshot.minutely, require_column=False)
    _validate_snapshot_clocks(snapshot, issue)
    for selection in inputs.selections.values():
        if selection.training_cutoff is not None:
            if selection.training_cutoff.utcoffset() is None:
                raise ValueError("future or naive policy inputs")
            if selection.training_cutoff > issue:
                raise ValueError("training cutoff follows issuance")
    return _calculate(
        config,
        inputs.selections,
        snapshot,
        inputs.training,
        inputs.semantics,
        force_method,
        approved_release_loaded=bool(inputs.selections),
        historical=True,
        shadow_capture=None,
        replay=inputs,
        detached=detached,
    )


def _calculate(
    config: Config,
    selections: SelectionMap,
    snapshot: Snapshot,
    dataset_snapshot: LiveDatasetSnapshot | None,
    semantics: TruthSemantics | Mapping[str, TruthSemantics],
    force_method: str | None,
    *,
    approved_release_loaded: bool,
    historical: bool,
    shadow_capture: Path | None,
    replay: ReplayInputs | None = None,
    detached: bool = False,
) -> Forecast:
    issue_time = snapshot.issue_time
    fit_diagnostics = FitDiagnostics()
    rainfall_effects = RainfallEffects()
    fingerprint = (
        dataset_snapshot.fingerprint
        if dataset_snapshot is not None
        else dataset_fingerprint(config)
    )
    raw_hourly = _raw_training_matrix(
        config,
        "hourly",
        dataset_snapshot.hourly if dataset_snapshot is not None else None,
    )
    hourly_train = _training_matrix(
        config, "hourly", issue_time, frame=raw_hourly, fit_diagnostics=fit_diagnostics
    )
    served, observation_source = _served_snapshot(snapshot, hourly_train, config)
    hourly, hourly_blend = hourly_product(
        served,
        hourly_train,
        selections,
        config,
        semantics,
        force_method,
        effects=rainfall_effects,
        fit_diagnostics=fit_diagnostics,
        detached=detached,
        calibration=_calibration_context(
            fingerprint,
            raw_hourly,
            dataset_snapshot.truth_hourly
            if dataset_snapshot is not None
            else pl.DataFrame(),
            issue_time,
            historical=historical,
            pools=replay.pools if replay else None,
        ),
    )
    fit_diagnostics.resolve_training("hourly", raw_hourly, issue_time)
    del raw_hourly
    raw_daily = _raw_training_matrix(
        config,
        "daily",
        dataset_snapshot.daily if dataset_snapshot is not None else None,
    )
    daily_train = _training_matrix(
        config, "daily", issue_time, frame=raw_daily, fit_diagnostics=fit_diagnostics
    )
    daily = (
        daily_product(
            snapshot,
            daily_train,
            selections,
            config,
            force_method,
            effects=rainfall_effects,
            fit_diagnostics=fit_diagnostics,
            detached=detached,
            calibration=_calibration_context(
                fingerprint,
                raw_daily,
                dataset_snapshot.truth_daily
                if dataset_snapshot is not None
                else pl.DataFrame(),
                issue_time,
                historical=historical,
                pools=replay.pools if replay else None,
            ),
        )
        if not snapshot.daily.is_empty()
        else []
    )
    fit_diagnostics.resolve_training("daily", raw_daily, issue_time)
    del raw_daily
    minutely = minutely_product(
        served,
        hourly_blend,
        config,
        plans=_minutely_plans(
            config,
            selections,
            hourly_train,
            dataset_snapshot.truth_minute if dataset_snapshot is not None else None,
        ),
    )
    rainfall_timeline = RainfallTimeline.build(hourly, minutely)
    fill_minutely_rain(minutely, hourly, timeline=rainfall_timeline)
    if force_method is None:
        reconcile_hourly_rain(
            hourly, minutely, effects=rainfall_effects, timeline=rainfall_timeline
        )
        reconcile_daily_rain(
            daily,
            hourly,
            minutely,
            issue_time=issue_time,
            timezone=config.station.timezone,
            observed_today_mm=snapshot.observation.get("rain_observed_today_mm"),
            threshold_mm=config.dataset.pop_threshold_mm,
            effects=rainfall_effects,
            timeline=rainfall_timeline,
        )
    degraded = not _served_release_ids(hourly, daily) and force_method is None
    has_product_approvals = any(key[0] in ("hourly", "daily") for key in selections)
    status_reason = (
        rainfall_status_reason(rainfall_effects)
        or (
            replay.unavailable_reason
            if replay and not approved_release_loaded
            # With approvals the diagnostic depends only on local fit outcomes.
            else no_evidence_reason(
                config,
                config.dataset.dir / "scores",
                dataset_id=fingerprint,
                fit_failures=fit_diagnostics.failures,
                approved_selections=approved_release_loaded and has_product_approvals,
                missing_product_approvals=approved_release_loaded
                and not has_product_approvals,
            )
        )
        if degraded
        else None
    )
    release_ids = _served_release_ids(hourly, daily, minutely)
    document = Forecast(
        schema_version=SCHEMA_VERSION,
        issued_at=issue_time.isoformat(),
        latitude=config.station.latitude,
        longitude=config.station.longitude,
        dataset_fingerprint=fingerprint,
        sources=list(matrix_sources(snapshot.hourly)),
        observation_at=snapshot.observation_at.isoformat()
        if snapshot.observation_at
        else None,
        minutely=minutely,
        hourly=hourly,
        daily=daily,
        timezone=config.station.timezone,
        status="degraded" if degraded else "ready",
        status_reason=status_reason,
        release_ids=release_ids,
        observation_source=observation_source,
    )
    if shadow_capture is not None:
        try:
            capture_issue(
                shadow_capture,
                config,
                document,
                issue=snapshot.hourly,
                training=hourly_train,
                truth=snapshot.truth_hourly,
                completions=snapshot.completions,
                historical=historical,
            )
        except (OSError, ValueError, pl.exceptions.PolarsError) as error:
            logging.getLogger(__name__).warning(
                "Shadow input capture failed: %s", error
            )
    return document
