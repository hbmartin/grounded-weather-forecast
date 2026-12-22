"""Materialize the wide training matrices and convert slices to contracts.

The hourly matrix has one row per (issue snapshot, valid hour) with per-source
forecast columns (``fx__{source}__{var}``), per-source ages, issue-time station
observations (leakage-safe past data), calendar features, and BOTH truth
semantics. The daily matrix is keyed by (issue snapshot, target local date)
with native daily forecasts plus deterministic raw-equal-weight hourly
aggregates (``ewagg__*``).
"""

import hashlib
import io
import json
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from grounded_weather_forecast.backtest.splits import (
    daily_truth_known_at,
    hourly_truth_known_at,
)
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import (
    CONTEXT_FEATURE_COLUMNS,
    ForecastMatrix,
    MixedProvenanceError,
    Product,
    SourceKind,
    SupervisedSlice,
    TruthSemantics,
    VariableSpec,
    age_col,
    fx_col,
    fxd_col,
    obs_col,
    parse_fx_col,
    truth_col,
)
from grounded_weather_forecast.dataset.ensembles import (
    AGGREGATION_TIMEZONE,
    EXCEEDANCE_STAT,
    EXCEEDANCE_THRESHOLD,
    ensemble_daily_features,
    ensemble_features,
    ensembles_daily_path,
    ensembles_path,
    load_ensembles,
    load_ensembles_daily,
)
from grounded_weather_forecast.dataset.file_swap import FileSwap, SwapResult
from grounded_weather_forecast.dataset.neighbor_obs import (
    active_neighbor_obs,
    neighbor_features,
)
from grounded_weather_forecast.dataset.provider_qc import apply_provider_qc
from grounded_weather_forecast.dataset.providers import (
    DAILY_COLUMN_MAP,
    HOURLY_COLUMN_MAP,
    align_hourly_rain,
    read_forecast_archive,
)
from grounded_weather_forecast.dataset.qc import apply_causal_qc, apply_qc
from grounded_weather_forecast.dataset.snapshots import snapshot_long, snapshot_times
from grounded_weather_forecast.dataset.station import read_observations
from grounded_weather_forecast.dataset.truth import (
    STATE_VARIABLES,
    truth_daily,
    truth_hourly,
    truth_minute,
)
from grounded_weather_forecast.dataset.truth_qc import apply_truth_quarantine
from grounded_weather_forecast.leads import daily_bucket_expr, hourly_bucket_expr
from grounded_weather_forecast.solar import solar_elevation_deg, toa_irradiance_wm2
from grounded_weather_forecast.storage import (
    dataset_lock,
    file_signature,
    read_regular_bytes,
    stage_parquet,
    stage_text,
)
from grounded_weather_forecast.timeutil import local_date_expr, local_day_minutes

_SECONDS_PER_HOUR = 3600.0
_HOURS_PER_DAY = 24.0
_OBS_TOLERANCE = timedelta(minutes=30)
HOURLY_MATRIX_VARIABLES: tuple[str, ...] = tuple(HOURLY_COLUMN_MAP.values())
DAILY_MATRIX_VARIABLES: tuple[str, ...] = tuple(
    dict.fromkeys(DAILY_COLUMN_MAP.values())
)
OBS_VARIABLES: tuple[str, ...] = (*STATE_VARIABLES, "wind_gust_ms")


def assert_single_kind(frame: pl.DataFrame, *, allow_mixed: bool = False) -> str:
    """Enforce the live/synthetic provenance wall; returns the single kind."""
    kinds = frame["source_kind"].unique().to_list() if frame.height else []
    match kinds:
        case []:
            return SourceKind.LIVE.value
        case [kind]:
            return str(kind)
        case _ if allow_mixed:
            return "mixed"
        case _:
            msg = f"frame mixes source kinds {sorted(map(str, kinds))}; pass allow_mixed=True only if deliberate"
            raise MixedProvenanceError(msg)


def _apply_variable_exclusions(
    snap: pl.DataFrame,
    exclude: tuple[tuple[str, str], ...],
    value_columns: tuple[str, ...],
) -> pl.DataFrame:
    """Null configured (source, variable) values on the still-long frame.

    Nulling rather than dropping keeps the column present, so downstream the
    pair becomes an unavailable entry every blender's availability mask
    already skips — the provider-QC contract, applied by configuration.
    """
    for source, variable in exclude:
        if variable in value_columns and variable in snap.columns:
            snap = snap.with_columns(
                pl.when(pl.col("source") == source)
                .then(pl.lit(None, dtype=pl.Float64))
                .otherwise(pl.col(variable))
                .alias(variable)
            )
    return snap


def _drop_capped_leads(
    snap: pl.DataFrame,
    caps: Mapping[str, float],
    lead_hours_expr: pl.Expr,
) -> pl.DataFrame:
    """Drop rows beyond a source's configured lead cap (horizon-edge trim)."""
    if not caps:
        return snap
    keep = pl.lit(value=True)
    for source, cap in caps.items():
        keep = keep & ~((pl.col("source") == source) & (lead_hours_expr > cap))
    return snap.filter(keep)


def _pivot(
    snap_long: pl.DataFrame,
    index: list[str],
    variable: str,
    column_builder: Callable[[str, str], str],
) -> pl.DataFrame:
    wide = snap_long.pivot(
        on="source", index=index, values=variable, aggregate_function="last"
    )
    return wide.rename(
        {
            source: column_builder(source, variable)
            for source in wide.columns
            if source not in index
        }
    )


_TREND_MEDIAN_MINUTES = 5
_TREND_SPAN_MINUTES = 10
_TREND_MATCH_TOLERANCE = timedelta(minutes=5)
_TREND_SUPPORT_MINUTES = _TREND_SPAN_MINUTES + 5
_TREND_MIN_SUPPORT_SAMPLES = 3


def _observation_trends(truth_minute_frame: pl.DataFrame) -> pl.DataFrame:
    """Spike-guarded issue-time observation tendency, in units per hour.

    Slope between two 5-minute rolling medians ten minutes apart: robust to a
    single spike, and exactly the derivative a trend-aware anchor needs.
    Both windows are clock-time based. The older median must be within five
    minutes of ten minutes ago, the slope uses the actual elapsed time, and at
    least three observations must support the span. A regular five-minute
    station cadence therefore remains usable while gaps and two-point slopes
    remain explicit nulls.
    """
    ordered = truth_minute_frame.sort("ts")
    median_names = {variable: f"__median__{variable}" for variable in OBS_VARIABLES}
    count_names = {variable: f"__count__{variable}" for variable in OBS_VARIABLES}
    support_names = {variable: f"__support__{variable}" for variable in OBS_VARIABLES}
    smoothed = (
        ordered.rolling(index_column="ts", period=f"{_TREND_MEDIAN_MINUTES}m")
        .agg(
            *(
                expression
                for variable in OBS_VARIABLES
                for expression in (
                    pl.col(variable).median().alias(median_names[variable]),
                    pl.col(variable).count().alias(count_names[variable]),
                )
            )
        )
        .join(
            ordered.rolling(index_column="ts", period=f"{_TREND_SUPPORT_MINUTES}m").agg(
                *(
                    pl.col(variable).count().alias(support_names[variable])
                    for variable in OBS_VARIABLES
                )
            ),
            on="ts",
            how="left",
        )
    )
    previous = smoothed.rename(
        {
            "ts": "__previous_ts",
            **{
                name: f"{name}__previous"
                for name in (*median_names.values(), *count_names.values())
            },
        }
    )
    matched = (
        smoothed.with_columns(
            (pl.col("ts") - timedelta(minutes=_TREND_SPAN_MINUTES)).alias(
                "__trend_target"
            )
        )
        .join_asof(
            previous,
            left_on="__trend_target",
            right_on="__previous_ts",
            strategy="backward",
            tolerance=_TREND_MATCH_TOLERANCE,
        )
        .with_columns(
            (
                (pl.col("ts") - pl.col("__previous_ts")).dt.total_seconds()
                / _SECONDS_PER_HOUR
            ).alias("__elapsed_hours")
        )
    )
    return matched.select(
        "ts",
        *(
            pl.when(
                (pl.col(count_names[variable]) > 0)
                & (pl.col(f"{count_names[variable]}__previous") > 0)
                & (pl.col(support_names[variable]) >= _TREND_MIN_SUPPORT_SAMPLES)
                & (pl.col("__elapsed_hours") > 0.0)
            )
            .then(
                (
                    pl.col(median_names[variable])
                    - pl.col(f"{median_names[variable]}__previous")
                )
                / pl.col("__elapsed_hours")
            )
            .alias(f"{obs_col(variable)}__trend15m")
            for variable in OBS_VARIABLES
        ),
    )


def _with_cyclical_and_solar(frame: pl.DataFrame, config: Config) -> pl.DataFrame:
    """Deterministic phase features: solar geometry + wrapped calendar."""
    if frame.is_empty():
        return frame
    epoch = frame["valid_time"].dt.epoch(time_unit="s").to_numpy().astype(np.float64)
    latitude, longitude = config.station.latitude, config.station.longitude
    doy = (
        pl.col("valid_time")
        .dt.convert_time_zone(config.station.timezone)
        .dt.ordinal_day()
    )
    hour_angle = 2.0 * np.pi * pl.col("valid_hour_local") / 24.0
    doy_angle = 2.0 * np.pi * doy / 365.25
    return frame.with_columns(
        pl.Series(
            "solar_elevation_deg", solar_elevation_deg(epoch, latitude, longitude)
        ),
        pl.Series("toa_wm2", toa_irradiance_wm2(epoch, latitude, longitude)),
        hour_angle.sin().alias("hour_sin"),
        hour_angle.cos().alias("hour_cos"),
        doy_angle.sin().alias("doy_sin"),
        doy_angle.cos().alias("doy_cos"),
    )


def build_hourly_matrix(
    hourly_long: pl.DataFrame,
    snapshots: pl.DataFrame,
    truth_hourly_frame: pl.DataFrame,
    truth_minute_frame: pl.DataFrame,
    config: Config,
    ensembles: pl.DataFrame | None = None,
    neighbors: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per (issue snapshot, valid hour), sources wide, truth joined.

    ``ensembles`` is the long statistics store from
    :mod:`grounded_weather_forecast.dataset.ensembles`; its as-of view joins in
    as ``ens__*`` feature columns (spread information, never a source).
    ``neighbors`` is the neighbour-report store from
    :mod:`grounded_weather_forecast.dataset.neighbor_obs`; with stations
    configured, every one gets ``nbr__`` columns as of the issue instant.
    """
    kind = assert_single_kind(hourly_long)
    # Synthetic archives keep provider-native interval-end labels on disk.
    # Normalize at consumption so old stores and new backfills agree, while
    # live archive readers have already normalized their rain exactly once.
    if kind == SourceKind.SYNTHETIC.value:
        hourly_long = align_hourly_rain(hourly_long)
    # Provider QC runs AFTER the as-of snapshot join, grouped per snapshot, so the
    # cross-source outlier test never compares different historical vintages of the
    # same valid time (which would flag a genuine, freshly-forecast weather shift).
    snap = apply_provider_qc(
        snapshot_long(hourly_long, snapshots, config.forecasts.max_forecast_age_hours),
        config,
        value_columns=HOURLY_MATRIX_VARIABLES,
        group_key=["issue_time", "valid_time"],
    ).with_columns(
        (
            (pl.col("valid_time") - pl.col("issue_time")).dt.total_seconds()
            / _SECONDS_PER_HOUR
        ).alias("lead_hours")
    )
    snap = _apply_variable_exclusions(
        snap, config.forecasts.exclude, HOURLY_MATRIX_VARIABLES
    )
    snap = _drop_capped_leads(
        snap, config.forecasts.max_lead_hours, pl.col("lead_hours")
    )
    # A stable sort fixes pivot column order, keeping parquet bytes and the
    # dataset fingerprint deterministic across rebuilds.
    snap = snap.filter(pl.col("lead_hours") >= 0.0).sort(
        "source", "issue_time", "valid_time"
    )
    if snap.is_empty():
        return _empty_hourly_matrix()

    index = ["issue_time", "valid_time"]
    wide = snap.select(index).unique(maintain_order=True).sort(index)
    for variable in HOURLY_MATRIX_VARIABLES:
        wide = wide.join(_pivot(snap, index, variable, fx_col), on=index, how="left")
    ages = (
        snap.select(
            "issue_time",
            "source",
            (
                (pl.col("issue_time") - pl.col("fetched_at")).dt.total_seconds()
                / _SECONDS_PER_HOUR
            ).alias("age_hours"),
        )
        .unique(maintain_order=True)
        .pivot(on="source", index=["issue_time"], values="age_hours")
    )
    ages = ages.rename({c: age_col(c) for c in ages.columns if c != "issue_time"})
    observations = truth_minute_frame.sort("ts").select(
        "ts", *(pl.col(v).alias(obs_col(v)) for v in OBS_VARIABLES)
    )
    timezone_name = config.station.timezone
    joined = (
        wide.join(ages, on="issue_time", how="left")
        .sort("issue_time")
        .join_asof(
            observations,
            left_on="issue_time",
            right_on="ts",
            strategy="backward",
            tolerance=_OBS_TOLERANCE,
        )
        .drop("ts")
        .join_asof(
            _observation_trends(truth_minute_frame),
            left_on="issue_time",
            right_on="ts",
            strategy="backward",
            tolerance=_OBS_TOLERANCE,
        )
        .drop("ts")
    )
    if ensembles is not None and not ensembles.is_empty():
        spread = ensemble_features(
            ensembles, snapshots, config.forecasts.max_forecast_age_hours
        )
        if not spread.is_empty():
            joined = joined.join(spread, on=["issue_time", "valid_time"], how="left")
    if neighbors is not None and config.neighbors.stations:
        joined = joined.join(
            neighbor_features(
                neighbors,
                joined["issue_time"],
                config.neighbors.stations,
                config.neighbors.max_age_minutes,
            ),
            on="issue_time",
            how="left",
        )
    matrix = (
        joined.join(
            truth_hourly_frame.rename({"valid_hour": "valid_time"}),
            on="valid_time",
            how="left",
        )
        .with_columns(
            (
                (pl.col("valid_time") - pl.col("issue_time")).dt.total_seconds()
                / _SECONDS_PER_HOUR
            ).alias("lead_hours"),
            pl.lit(kind).alias("source_kind"),
            pl.col("valid_time")
            .dt.convert_time_zone(timezone_name)
            .dt.hour()
            .cast(pl.Int8)
            .alias("valid_hour_local"),
            pl.col("valid_time")
            .dt.convert_time_zone(timezone_name)
            .dt.month()
            .cast(pl.Int8)
            .alias("valid_month"),
        )
        .with_columns(hourly_bucket_expr(pl.col("lead_hours")).alias("lead_bucket"))
        .pipe(_with_cyclical_and_solar, config)
        .sort("issue_time", "valid_time")
    )
    return matrix.with_columns(hourly_truth_known_at(matrix))


def _empty_hourly_matrix() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "issue_time": pl.Datetime("us", "UTC"),
            "valid_time": pl.Datetime("us", "UTC"),
            "truth_known_at": pl.Datetime("us", "UTC"),
            "lead_hours": pl.Float64(),
            "lead_bucket": pl.String(),
            "source_kind": pl.String(),
        }
    )


# A partial-day path silently underestimates the true extreme, so a daily path
# extreme is kept only when this fraction of the local day's hours is present.
_MIN_PATH_COVERAGE = 0.8


def _ensemble_temp_models(columns: Sequence[str]) -> list[str]:
    """Ensemble models whose hourly mean temperature is in the matrix."""
    return sorted(
        column.split("__")[1]
        for column in columns
        if column.startswith("ens__") and column.endswith("__temp_c__mean")
    )


def _ensemble_daily_extremes(
    ew: pl.DataFrame, models: Sequence[str], day_lengths: pl.DataFrame
) -> pl.DataFrame:
    """Local-day max/min of each ensemble model's hourly mean temperature.

    Emitted as ``ens__{model}__temp_{max,min}_c__mean`` so the daily product
    sees the ensemble means at the long leads where single deterministic runs
    lose skill. The max of the mean path is not the mean of member maxima (it
    runs cold on highs, warm on lows); grounding removes that offset.
    """
    keys = ["issue_time", "forecast_date"]
    return (
        ew.group_by(keys)
        .agg(
            *(
                pl.col(f"ens_temp__{model}")
                .max()
                .alias(f"ens__{model}__temp_max_c__mean")
                for model in models
            ),
            *(
                pl.col(f"ens_temp__{model}")
                .min()
                .alias(f"ens__{model}__temp_min_c__mean")
                for model in models
            ),
            *(
                pl.col(f"ens_temp__{model}")
                .is_not_null()
                .sum()
                .alias(f"ens_covered__{model}")
                for model in models
            ),
        )
        .join(day_lengths, on="forecast_date", how="left")
        .with_columns(
            pl.when(
                pl.col(f"ens_covered__{model}")
                >= _MIN_PATH_COVERAGE * pl.col("expected_hours")
            )
            .then(pl.col(f"ens__{model}__temp_{bound}_c__mean"))
            .otherwise(None)
            .alias(f"ens__{model}__temp_{bound}_c__mean")
            for model in models
            for bound in ("max", "min")
        )
        .drop("expected_hours", *(f"ens_covered__{model}" for model in models))
    )


def _equal_weight_daily_aggregates(
    hourly_matrix: pl.DataFrame, config: Config
) -> pl.DataFrame:
    """Deterministic raw-equal-weight aggregates of the hourly path per local day.

    No fitting is involved, so materializing these is leakage-free; fitted-blend
    aggregates are recomputed inside backtest folds instead.
    """
    if hourly_matrix.is_empty():
        return pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "forecast_date": pl.Date(),
            }
        )
    timezone_name = config.station.timezone

    def fx_cols(suffix: str) -> list[str]:
        return [
            c
            for c in hourly_matrix.columns
            if c.startswith("fx__") and c.endswith(f"__{suffix}")
        ]

    temp_cols = fx_cols("temp_c")
    pop_cols = fx_cols("pop")
    precip_cols = fx_cols("precip_mm")
    temp_sources = sorted({c.split("__")[1] for c in temp_cols})
    ens_models = _ensemble_temp_models(hourly_matrix.columns)
    ew = hourly_matrix.select(
        "issue_time",
        local_date_expr(pl.col("valid_time"), timezone_name).alias("forecast_date"),
        pl.mean_horizontal([pl.col(c) for c in temp_cols]).alias("ew_temp"),
        pl.mean_horizontal([pl.col(c) for c in pop_cols]).alias("ew_pop"),
        pl.mean_horizontal([pl.col(c) for c in precip_cols]).alias("ew_precip"),
        *(
            pl.col(fx_col(source, "temp_c")).alias(f"src_temp__{source}")
            for source in temp_sources
        ),
        *(
            pl.col(f"ens__{model}__temp_c__mean").alias(f"ens_temp__{model}")
            for model in ens_models
        ),
    )
    dates = ew["forecast_date"].unique().sort()
    day_lengths = pl.DataFrame(
        {
            "forecast_date": dates,
            "expected_hours": [
                local_day_minutes(day, timezone_name) / 60.0 for day in dates
            ],
        }
    )
    aggregates = (
        ew.group_by("issue_time", "forecast_date")
        .agg(
            pl.col("ew_temp").max().alias("ewagg__temp_max_c"),
            pl.col("ew_temp").min().alias("ewagg__temp_min_c"),
            pl.col("ew_pop").max().alias("ewagg__pop"),
            pl.col("ew_precip").sum().alias("ewagg__precip_sum_mm"),
            pl.col("ew_temp").is_not_null().sum().alias("covered_hours"),
            # Per-source hourly-path extremes: the raw material for the
            # extreme-of-path daily heads (future-work #6) and one more
            # signal for the GBM. A partial-day path silently underestimates
            # the true extreme, so per-source coverage gates each value.
            *(
                pl.col(f"src_temp__{source}").max().alias(f"path__{source}__max")
                for source in temp_sources
            ),
            *(
                pl.col(f"src_temp__{source}").min().alias(f"path__{source}__min")
                for source in temp_sources
            ),
            *(
                pl.col(f"src_temp__{source}")
                .is_not_null()
                .sum()
                .alias(f"path_covered__{source}")
                for source in temp_sources
            ),
        )
        .join(day_lengths, on="forecast_date", how="left")
        .with_columns(
            (pl.col("covered_hours") / pl.col("expected_hours")).alias(
                "ewagg__coverage_frac"
            ),
            *(
                pl.when(
                    pl.col(f"path_covered__{source}")
                    >= _MIN_PATH_COVERAGE * pl.col("expected_hours")
                )
                .then(pl.col(f"path__{source}__{bound}"))
                .otherwise(None)
                .alias(f"path__{source}__{bound}")
                for source in temp_sources
                for bound in ("max", "min")
            ),
        )
        .drop(
            "covered_hours",
            "expected_hours",
            *(f"path_covered__{source}" for source in temp_sources),
        )
    )
    if ens_models:
        aggregates = aggregates.join(
            _ensemble_daily_extremes(ew, ens_models, day_lengths),
            on=["issue_time", "forecast_date"],
            how="left",
        )
    return aggregates.sort("issue_time", "forecast_date")


def _finalize_daily_matrix(
    daily: pl.DataFrame,
    kind: str,
    hourly_matrix: pl.DataFrame,
    truth_daily_frame: pl.DataFrame,
    config: Config,
) -> pl.DataFrame:
    """Leads, buckets, hourly aggregates, and daily truth joined onto ``daily``."""
    timezone_name = config.station.timezone
    keys = ["issue_time", "forecast_date"]
    return (
        daily.with_columns(
            (
                pl.col("forecast_date")
                - local_date_expr(pl.col("issue_time"), timezone_name)
            )
            .dt.total_days()
            .cast(pl.Int16)
            .alias("lead_days"),
            pl.lit(kind).alias("source_kind"),
        )
        .filter(pl.col("lead_days") >= 0)
        .with_columns(
            daily_bucket_expr(pl.col("lead_days").cast(pl.Float64)).alias("lead_bucket")
        )
        # Providers publish 14-16-day dailies; lead_days beyond D8-10's edge
        # get a null bucket, can never serve (DAILY_HORIZON_DAYS = 10), and
        # polluted the leaderboard with an unpromotable None-bucket slice.
        .filter(pl.col("lead_bucket").is_not_null())
        .join(
            _equal_weight_daily_aggregates(hourly_matrix, config),
            on=keys,
            how="left",
        )
        .join(
            truth_daily_frame.rename({"date_local": "forecast_date"}),
            on="forecast_date",
            how="left",
        )
        .sort(keys)
    )


def _join_daily_ensembles(
    wide: pl.DataFrame,
    ensembles_daily: pl.DataFrame | None,
    snapshots: pl.DataFrame,
    config: Config,
) -> pl.DataFrame:
    if ensembles_daily is None or ensembles_daily.is_empty():
        return wide
    features = ensemble_daily_features(
        ensembles_daily, snapshots, config.forecasts.max_forecast_age_hours
    )
    if features.width <= len(("issue_time", "forecast_date")):
        return wide
    return wide.join(features, on=["issue_time", "forecast_date"], how="left")


def build_daily_matrix(
    daily_long: pl.DataFrame,
    snapshots: pl.DataFrame,
    hourly_matrix: pl.DataFrame,
    truth_daily_frame: pl.DataFrame,
    config: Config,
    *,
    ensembles_daily: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per (issue snapshot, target local date)."""
    kind = assert_single_kind(daily_long)
    timezone_name = config.station.timezone
    snap = apply_provider_qc(
        snapshot_long(daily_long, snapshots, config.forecasts.max_forecast_age_hours),
        config,
        value_columns=DAILY_MATRIX_VARIABLES,
        group_key=["issue_time", "forecast_date"],
    )
    snap = _apply_variable_exclusions(
        snap, config.forecasts.exclude, DAILY_MATRIX_VARIABLES
    )
    snap = _drop_capped_leads(
        snap,
        config.forecasts.max_lead_hours,
        (
            pl.col("forecast_date")
            - local_date_expr(pl.col("issue_time"), timezone_name)
        ).dt.total_days()
        * _HOURS_PER_DAY,
    )
    if snap.is_empty():
        return pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "forecast_date": pl.Date(),
                "lead_days": pl.Int16(),
                "lead_bucket": pl.String(),
                "source_kind": pl.String(),
            }
        )
    snap = snap.sort("source", "issue_time", "forecast_date")
    index = ["issue_time", "forecast_date"]
    wide = snap.select(index).unique(maintain_order=True).sort(index)
    for variable in DAILY_MATRIX_VARIABLES:
        wide = wide.join(_pivot(snap, index, variable, fxd_col), on=index, how="left")
    wide = _join_daily_ensembles(wide, ensembles_daily, snapshots, config)
    matrix = _finalize_daily_matrix(
        wide, kind, hourly_matrix, truth_daily_frame, config
    )
    return matrix.with_columns(daily_truth_known_at(matrix, timezone_name))


def matrix_path(directory: Path, product: str, source_kind: str) -> Path:
    """Matrices are keyed by provenance on disk, so the two can never collide."""
    return directory / f"{product}_matrix_{source_kind}.parquet"


@dataclass(frozen=True, slots=True)
class DatasetPaths:
    truth_minute: Path
    truth_hourly: Path
    truth_daily: Path
    forecasts_long: Path
    daily_long: Path
    minutely_long: Path
    hourly_matrix: Path
    daily_matrix: Path
    manifest: Path

    @classmethod
    def in_dir(cls, directory: Path) -> "DatasetPaths":
        live = SourceKind.LIVE.value
        return cls(
            truth_minute=directory / "truth_minute.parquet",
            truth_hourly=directory / "truth_hourly.parquet",
            truth_daily=directory / "truth_daily.parquet",
            forecasts_long=directory / "forecasts_long.parquet",
            daily_long=directory / "daily_long.parquet",
            minutely_long=directory / "minutely_long.parquet",
            hourly_matrix=matrix_path(directory, "hourly", live),
            daily_matrix=matrix_path(directory, "daily", live),
            manifest=directory / "manifest.json",
        )


SYNTHETIC_ARCHIVE: Final = "forecasts_long_synthetic.parquet"
SYNTHETIC_MANIFEST: Final = "manifest_synthetic.json"
# The key of the placeholder manifest a synthetic publication puts in place
# before its first replacement. It vouches for no file, so evaluation refuses
# the synthetic matrices until the publication commits or is rolled back.
INCOMPLETE_PUBLICATION: Final = "incomplete_publication"


def is_placeholder(manifest: Path) -> bool:
    """Whether ``manifest`` is the placeholder of a publication that never committed.

    It is read without blocking on it, so anything but a regular file is an
    error, as is a read error. Bytes that do not decode as JSON, too deeply
    nested ones included, are no placeholder.
    """
    info = manifest.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"expected a regular file at {manifest}")
    data = read_regular_bytes(manifest, file_signature(info))
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError):  # undecodable bytes are no placeholder
        return False
    return isinstance(raw, dict) and INCOMPLETE_PUBLICATION in raw


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _file_digest(path: Path) -> str:
    return _digest(path.read_bytes())


@dataclass(frozen=True, slots=True)
class FileInfo:
    rows: int
    sha256_16: str


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    created_at: str
    sources: tuple[str, ...]
    snapshots: int
    files: dict[str, FileInfo]
    fingerprint: str
    truth_snapshot_at: str | None = None

    def to_json(self) -> str:
        return json.dumps(
            {
                "created_at": self.created_at,
                "truth_snapshot_at": self.truth_snapshot_at,
                "sources": list(self.sources),
                "snapshots": self.snapshots,
                "files": {
                    name: {"rows": info.rows, "sha256_16": info.sha256_16}
                    for name, info in self.files.items()
                },
                "fingerprint": self.fingerprint,
            },
            indent=2,
        )


def _dataset_manifest(
    files: dict[str, FileInfo],
    *,
    sources: tuple[str, ...],
    snapshots: int,
    truth_snapshot_at: datetime | None,
) -> DatasetManifest:
    """The manifest of ``files``; its fingerprint covers their rows and digests."""
    fingerprint = hashlib.sha256(
        json.dumps(
            {name: [info.rows, info.sha256_16] for name, info in files.items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    return DatasetManifest(
        created_at=datetime.now(tz=timezone.utc).isoformat(),
        sources=sources,
        snapshots=snapshots,
        files=files,
        fingerprint=fingerprint,
        truth_snapshot_at=truth_snapshot_at.isoformat() if truth_snapshot_at else None,
    )


def _publish_dataset(
    frames: Mapping[str, tuple[Path, pl.DataFrame]],
    manifest_path: Path,
    *,
    sources: tuple[str, ...],
    snapshots: int,
    truth_snapshot_at: datetime | None = None,
) -> DatasetManifest:
    """Stage a complete live dataset, then expose it under one short lock."""
    staged: dict[str, tuple[Path, Path]] = {}
    staged_manifest: Path | None = None
    try:
        files: dict[str, FileInfo] = {}
        for name, (path, frame) in frames.items():
            temporary = stage_parquet(frame, path)
            staged[name] = (path, temporary)
            files[name] = FileInfo(
                rows=frame.height,
                sha256_16=_file_digest(temporary),
            )
        manifest = _dataset_manifest(
            files,
            sources=sources,
            snapshots=snapshots,
            truth_snapshot_at=truth_snapshot_at,
        )
        staged_manifest = stage_text(manifest.to_json(), manifest_path)
        with dataset_lock(manifest_path.parent, timeout=-1):
            for path, temporary in staged.values():
                temporary.replace(path)
            staged_manifest.replace(manifest_path)
        return manifest
    finally:
        for _, temporary in staged.values():
            temporary.unlink(missing_ok=True)
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)


def active_ensembles(config: Config) -> pl.DataFrame | None:
    """Persisted ensemble rows still enabled by the active configuration."""
    if not config.ensembles.enabled:
        return None
    stored = load_ensembles(ensembles_path(config))
    if stored.is_empty():
        return stored
    return stored.filter(
        pl.col("model").is_in(config.ensembles.models),
        pl.col("variable").is_in(config.ensembles.variables),
    ).with_columns(_compatible_exceedance(config))


def _compatible_exceedance(config: Config) -> pl.Expr:
    return (
        pl.when(pl.col(EXCEEDANCE_THRESHOLD) == config.dataset.pop_threshold_mm)
        .then(pl.col(EXCEEDANCE_STAT))
        .otherwise(None)
        .alias(EXCEEDANCE_STAT)
    )


def active_ensembles_daily(config: Config) -> pl.DataFrame | None:
    """Persisted member day-sum rows, only while precipitation is ingested."""
    if not config.ensembles.enabled or "precip_mm" not in config.ensembles.variables:
        return None
    stored = load_ensembles_daily(ensembles_daily_path(config))
    if stored.is_empty():
        return stored
    return stored.filter(
        pl.col("model").is_in(config.ensembles.models),
        pl.col(AGGREGATION_TIMEZONE) == config.station.timezone,
    ).with_columns(_compatible_exceedance(config))


@dataclass(frozen=True, slots=True)
class StationTruth:
    """One read of the station database, labelled as every matrix of a build uses it.

    ``hourly`` and ``daily`` carry the truth quarantine. ``causal_minute`` is
    the past-only QC'd series that issue-time observation features come from,
    and ``snapshot_at`` is when the read began.
    """

    minute: pl.DataFrame
    hourly: pl.DataFrame
    daily: pl.DataFrame
    causal_minute: pl.DataFrame
    snapshot_at: datetime


def read_station_truth(config: Config) -> StationTruth:
    """Read the station once: QC, aggregate, then quarantine temperature labels."""
    channels = sorted(set(config.station.columns.values()))
    snapshot_at = datetime.now(tz=timezone.utc)
    observations = read_observations(config.station)
    flagged = apply_qc(observations, config.qc, channels)
    causal_flagged = apply_causal_qc(observations, config.qc, channels)
    minute = truth_minute(flagged, config)
    causal_minute = truth_minute(causal_flagged, config)
    hourly_truth, daily_truth, quarantined_days = apply_truth_quarantine(
        truth_hourly(minute, config), truth_daily(minute, config), config
    )
    if quarantined_days:
        print(
            f"truth quarantine: temperature labels nulled on {quarantined_days} "
            "day(s) under a latched station-drift verdict (truth_qc.json)"
        )
    return StationTruth(
        minute=minute,
        hourly=hourly_truth,
        daily=daily_truth,
        causal_minute=causal_minute,
        snapshot_at=snapshot_at,
    )


@dataclass(frozen=True, slots=True)
class LiveDataset:
    manifest: DatasetManifest
    truth: StationTruth


def write_dataset(config: Config) -> DatasetManifest:
    """Run the full dataset build and persist parquet artifacts + manifest."""
    return write_live_dataset(config).manifest


def write_live_dataset(config: Config) -> LiveDataset:
    """Build and publish the live dataset; keep the station truth it labelled."""
    paths = DatasetPaths.in_dir(config.dataset.dir)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)

    truth = read_station_truth(config)
    archive = read_forecast_archive(config.forecasts)
    hourly_long = archive.hourly
    daily_long_frame = archive.daily
    minutely_long = archive.minutely
    snapshots = snapshot_times(archive.completions)

    ensembles = active_ensembles(config)
    hourly_matrix = build_hourly_matrix(
        hourly_long,
        snapshots,
        truth.hourly,
        truth.causal_minute,
        config,
        ensembles=ensembles,
        neighbors=active_neighbor_obs(config),
    )
    daily_matrix = build_daily_matrix(
        daily_long_frame,
        snapshots,
        hourly_matrix,
        truth.daily,
        config,
        ensembles_daily=active_ensembles_daily(config),
    )

    frames: dict[str, tuple[Path, pl.DataFrame]] = {
        "truth_minute": (paths.truth_minute, truth.minute),
        "truth_hourly": (paths.truth_hourly, truth.hourly),
        "truth_daily": (paths.truth_daily, truth.daily),
        "forecasts_long": (paths.forecasts_long, hourly_long),
        "daily_long": (paths.daily_long, daily_long_frame),
        "minutely_long": (paths.minutely_long, minutely_long),
        "hourly_matrix": (paths.hourly_matrix, hourly_matrix),
        "daily_matrix": (paths.daily_matrix, daily_matrix),
    }
    manifest = _publish_dataset(
        frames,
        paths.manifest,
        sources=(
            tuple(sorted(hourly_long["source"].unique().to_list()))
            if hourly_long.height
            else ()
        ),
        snapshots=snapshots.height,
        truth_snapshot_at=truth.snapshot_at,
    )
    return LiveDataset(manifest=manifest, truth=truth)


def build_truth(
    config: Config, *, observations: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """QC'd minute truth plus its hourly and daily aggregations."""
    channels = sorted(set(config.station.columns.values()))
    if observations is None:
        observations = read_observations(config.station)
    flagged = apply_qc(observations, config.qc, channels)
    minute = truth_minute(flagged, config)
    return minute, truth_hourly(minute, config), truth_daily(minute, config)


def build_observation_features(
    config: Config, *, observations: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Canonical issue-time observations using only past-dependent QC rules."""
    channels = sorted(set(config.station.columns.values()))
    if observations is None:
        observations = read_observations(config.station)
    return truth_minute(apply_causal_qc(observations, config.qc, channels), config)


def _synthetic_daily_matrix(
    hourly_matrix: pl.DataFrame,
    truth_daily_frame: pl.DataFrame,
    config: Config,
) -> pl.DataFrame:
    """Derive daily provider targets from each synthetic hourly snapshot."""
    if hourly_matrix.is_empty():
        return pl.DataFrame()
    timezone_name = config.station.timezone
    keys = ["issue_time", "forecast_date"]
    with_date = hourly_matrix.with_columns(
        local_date_expr(pl.col("valid_time"), timezone_name).alias("forecast_date")
    )
    daily = with_date.select(keys).unique().sort(keys)
    for source in matrix_sources(hourly_matrix):
        expressions: list[pl.Expr] = []
        for source_variable, daily_variable, method in (
            ("temp_c", "temp_max_c", "max"),
            ("temp_c", "temp_min_c", "min"),
            ("pop", "pop", "max"),
            ("precip_mm", "precip_sum_mm", "sum"),
        ):
            column = fx_col(source, source_variable)
            if column not in with_date.columns:
                continue
            expr = getattr(pl.col(column), method)().alias(
                fxd_col(source, daily_variable)
            )
            expressions.append(expr)
        if expressions:
            aggregated = with_date.group_by(keys).agg(*expressions)
            daily = daily.join(aggregated, on=keys, how="left")
    return _finalize_daily_matrix(
        daily, SourceKind.SYNTHETIC.value, hourly_matrix, truth_daily_frame, config
    )


# One synthetic forecast per key: provider QC counts rows, so a repeated row
# would count as another source and move the median.
_FORECAST_KEY: Final = ("source", "fetched_at", "valid_time")


def _unique_forecasts(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per forecast key, the last stored winning, in key order.

    The key leaves out ``source_kind``, so a live row could replace a
    synthetic one and hide the mix from the provenance check that follows:
    every row must be synthetic before any is dropped.
    """
    _require_synthetic(frame)
    return frame.unique(subset=list(_FORECAST_KEY), keep="last").sort(*_FORECAST_KEY)


def _require_synthetic(frame: pl.DataFrame) -> None:
    if (
        frame.height
        and (kind := assert_single_kind(frame)) != SourceKind.SYNTHETIC.value
    ):
        msg = f"synthetic forecasts include {kind} rows"
        raise MixedProvenanceError(msg)


def merged_synthetic_long(config: Config, synthetic_long: pl.DataFrame) -> pl.DataFrame:
    """New backfill rows merged with the stored synthetic long frame.

    Previous Runs and dynamical.org backfills coexist in one synthetic
    archive; dedupe on (source, fetched_at, valid_time) keeps re-runs
    idempotent. The provenance wall is untouched — everything here is
    ``synthetic``.
    """
    existing_path = config.dataset.dir / SYNTHETIC_ARCHIVE
    if not existing_path.exists():
        return synthetic_long
    existing = pl.read_parquet(existing_path, glob=False)
    return _unique_forecasts(
        pl.concat([existing, synthetic_long], how="diagonal_relaxed")
    )


@dataclass(frozen=True, slots=True)
class SyntheticMatrices:
    """A published synthetic generation: the hourly matrix and its row count.

    ``leftovers`` lists staged files or recovery copies cleanup could not
    remove, and ``after_commit`` an error raised once the publication had
    committed; the publication itself succeeded either way.
    """

    path: Path
    rows: int
    leftovers: tuple[Path, ...] = ()
    after_commit: str | None = None


def write_synthetic_matrix(
    config: Config, synthetic_long: pl.DataFrame
) -> SyntheticMatrices:
    """Build and persist the synthetic hourly matrix from a backfill long frame.

    Snapshot times come from the backfill's own synthetic fetch times, since a
    backfilled archive has no ``forecast_runs`` rows to anchor to. New rows
    merge with any previously stored synthetic archive, and the labels carry
    the same truth quarantine as the live build's.
    """
    synthetic_long = merged_synthetic_long(config, synthetic_long)
    return _write_synthetic(
        config, synthetic_long, read_station_truth(config), archive=None
    )


def refresh_synthetic_matrices(
    config: Config, truth: StationTruth
) -> SyntheticMatrices | None:
    """Rebuild the synthetic matrices from the stored archive against ``truth``.

    ``build-dataset`` passes the live build's own station truth, so both
    provenances share its quarantined labels, observation features and read
    clock. The archive is only read: the new manifest records its existing
    rows and digest. ``None`` when there is no archive.
    """
    archive = config.dataset.dir / SYNTHETIC_ARCHIVE
    try:
        data = archive.read_bytes()
    except (FileNotFoundError,):  # noqa: B013 -- no backfill, nothing to refresh
        return None
    synthetic_long = pl.read_parquet(io.BytesIO(data))
    recorded = FileInfo(rows=synthetic_long.height, sha256_16=_digest(data))
    return _write_synthetic(config, synthetic_long, truth, archive=(archive, recorded))


def _write_synthetic(
    config: Config,
    synthetic_long: pl.DataFrame,
    truth: StationTruth,
    *,
    archive: tuple[Path, FileInfo] | None,
) -> SyntheticMatrices:
    """Publish matrices built from ``synthetic_long``, one row per forecast key.

    ``archive`` names an archive left as it is; without one the forecasts are
    published as the archive, one row per key as every later merge keeps it.
    """
    forecasts = _unique_forecasts(synthetic_long)
    snapshots = (
        forecasts.select(pl.col("fetched_at").alias("issue_time"))
        .unique()
        .sort("issue_time")
    )
    matrix = build_hourly_matrix(
        forecasts, snapshots, truth.hourly, truth.causal_minute, config
    )
    directory = config.dataset.dir
    directory.mkdir(parents=True, exist_ok=True)
    path = matrix_path(directory, "hourly", SourceKind.SYNTHETIC.value)
    frames: dict[str, tuple[Path, pl.DataFrame]] = {
        "hourly_matrix": (path, matrix),
        "daily_matrix": (
            matrix_path(directory, "daily", SourceKind.SYNTHETIC.value),
            _synthetic_daily_matrix(matrix, truth.daily, config),
        ),
    }
    unchanged: dict[str, tuple[Path, FileInfo]] = {}
    if archive is None:
        frames["forecasts_long"] = (directory / SYNTHETIC_ARCHIVE, forecasts)
    else:
        unchanged["forecasts_long"] = archive
    published = _publish_synthetic(
        frames,
        unchanged,
        directory / SYNTHETIC_MANIFEST,
        sources=matrix_sources(matrix),
        snapshots=snapshots.height,
        truth_snapshot_at=truth.snapshot_at,
    )
    return SyntheticMatrices(
        path=path,
        rows=matrix.height,
        leftovers=published.leftovers,
        after_commit=published.after_commit,
    )


def _publish_synthetic(
    frames: Mapping[str, tuple[Path, pl.DataFrame]],
    unchanged: Mapping[str, tuple[Path, FileInfo]],
    manifest_path: Path,
    *,
    sources: tuple[str, ...],
    snapshots: int,
    truth_snapshot_at: datetime,
) -> SwapResult:
    """Publish the synthetic files all together or not at all.

    ``unchanged`` files are recorded in the manifest as they are and checked,
    under the lock, to still have the recorded bytes. A placeholder manifest
    keeps evaluation away from a publication that fails partway (see
    ``file_swap``).
    """
    swap = FileSwap(manifest_path, is_placeholder=is_placeholder)
    try:
        files: dict[str, FileInfo] = {}
        for name, (path, frame) in frames.items():
            temporary = swap.add(path, stage_parquet(frame, path))
            files[name] = FileInfo(rows=frame.height, sha256_16=_file_digest(temporary))
        files |= {name: info for name, (_, info) in unchanged.items()}
        manifest = _dataset_manifest(
            files,
            sources=sources,
            snapshots=snapshots,
            truth_snapshot_at=truth_snapshot_at,
        )
    except BaseException as exc:
        if leftovers := swap.discard():
            exc.add_note(f"could not remove {', '.join(map(str, leftovers))}")
        raise
    placeholder = json.dumps({INCOMPLETE_PUBLICATION: manifest.created_at})
    return swap.commit(
        manifest.to_json(), placeholder, check=partial(_require_unchanged, unchanged)
    )


def _require_unchanged(unchanged: Mapping[str, tuple[Path, FileInfo]]) -> None:
    for name, (path, info) in unchanged.items():
        if _file_digest(path) != info.sha256_16:
            msg = f"{name} changed while the synthetic matrices were rebuilt"
            raise ValueError(msg)


def matrix_sources(frame: pl.DataFrame) -> tuple[str, ...]:
    """Sources present in a wide matrix, from its fx column names."""
    sources = {
        parse_fx_col(column)[0]
        for column in frame.columns
        if column.startswith(("fx__", "fxd__"))
    }
    return tuple(sorted(sources))


def matrix_feature_columns(frame: pl.DataFrame) -> tuple[str, ...]:
    """Exact ordered schema of contextual features exposed to blenders."""
    named_features = {
        "issue_time",
        "valid_time",
        "forecast_date",
        "truth_known_at",
        "lead_bucket",
        "valid_hour_local",
        "valid_month",
        *CONTEXT_FEATURE_COLUMNS,
    }
    return tuple(
        column
        for column in frame.columns
        if column in named_features
        # `path__` is daily-only: the per-source hourly-path extremes the daily
        # heads read. Without it they fell back to source values in production.
        # `nbr__` carries neighbour-station reports as of the issue (ADR 0006).
        or column.startswith(("age__", "obs__", "ewagg__", "ens__", "path__", "nbr__"))
    )


def truth_column_for(variable: VariableSpec, semantics: TruthSemantics) -> str:
    if variable.has_dual_semantics:
        return truth_col(variable.name, semantics)
    return truth_col(variable.name)


def to_forecast_matrix(
    frame: pl.DataFrame,
    variable: VariableSpec,
    *,
    daily: bool = False,
    sources: tuple[str, ...] | None = None,
) -> ForecastMatrix:
    """Wide matrix rows -> a ForecastMatrix, with no truth requirement.

    ``sources`` pins the column order and set. Serving must pass the *training*
    source list so a provider that is merely missing right now becomes an
    unavailable column rather than shifting every other blender's indices.
    """
    chosen = sources if sources is not None else matrix_sources(frame)
    if not chosen:
        msg = "matrix has no forecast columns"
        raise ValueError(msg)
    column_builder = fxd_col if daily else fx_col
    lead_expr = (
        (pl.col("lead_days") * 24.0).cast(pl.Float64)
        if daily
        else pl.col("lead_hours").cast(pl.Float64)
    )
    usable = frame.with_columns(lead_expr.alias("__lead"))
    values = np.column_stack(
        [
            usable[column_builder(source, variable.name)].to_numpy()
            if column_builder(source, variable.name) in usable.columns
            else np.full(usable.height, np.nan)
            for source in chosen
        ]
    ).astype(np.float64)
    feature_columns = matrix_feature_columns(usable)
    return ForecastMatrix.build(
        sources=chosen,
        values=values if usable.height else np.empty((0, len(chosen))),
        lead_hours=usable["__lead"].to_numpy().astype(np.float64),
        features=usable.select(feature_columns),
        product=Product.DAILY if daily else Product.HOURLY,
    )


def to_supervised_slice(
    frame: pl.DataFrame,
    variable: VariableSpec,
    *,
    daily: bool = False,
    semantics: TruthSemantics = TruthSemantics.INSTANTANEOUS,
) -> SupervisedSlice:
    """Wide matrix rows -> contract types, dropping null-truth rows."""
    kind = assert_single_kind(frame)
    truth_column = truth_column_for(variable, semantics)
    sources = matrix_sources(frame)
    if not sources:
        msg = "matrix has no forecast columns"
        raise ValueError(msg)
    column_builder = fxd_col if daily else fx_col
    lead_expr = (
        (pl.col("lead_days") * 24.0).cast(pl.Float64)
        if daily
        else pl.col("lead_hours").cast(pl.Float64)
    )
    usable = frame.filter(pl.col(truth_column).is_finite()).with_columns(
        lead_expr.alias("__lead")
    )
    values = np.column_stack(
        [
            usable[column_builder(source, variable.name)].to_numpy()
            if column_builder(source, variable.name) in usable.columns
            else np.full(usable.height, np.nan)
            for source in sources
        ]
    ).astype(np.float64)
    feature_columns = matrix_feature_columns(usable)
    x = ForecastMatrix.build(
        sources=sources,
        values=values if usable.height else np.empty((0, len(sources))),
        lead_hours=usable["__lead"].to_numpy().astype(np.float64),
        features=usable.select(feature_columns),
        product=Product.DAILY if daily else Product.HOURLY,
    )
    y = usable[truth_column].to_numpy().astype(np.float64)
    return SupervisedSlice(x=x, y=y, variable=variable, source_kind=SourceKind(kind))
