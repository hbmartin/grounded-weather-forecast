"""Open-Meteo Ensemble API ingestion: honest spread as feature columns.

Provider columns are structurally under-dispersed — most repackage the same
global parents — so their cross-source spread is not an uncertainty signal.
Real NWP and ML ensembles are. This module polls the Ensemble API for the
configured models (e.g. WeatherNext 2, AIFS-ENS, AIGEFS, GEFS), reduces the
members to per-(model, valid_time, variable) statistics, and appends them to
a dedicated parquet store. The matrix build as-of joins the statistics into
``ens__{model}__{variable}__{stat}`` feature columns.

Ensembles are **features, not sources**: they inform dispersion (EMOS spread
links, GBM features, interval width) without entering the grounding/weighting
source set, so the effective-ensemble-size accounting of the blend stays
honest.

Open-Meteo retains only the latest run's individual members, so the ingest
cron must run every model cycle; only reduced statistics are stored, never
raw members. The stored ``fetched_at`` is the retrieval instant — the same
as-of eligibility semantics as the provider archive.

Precipitation also keeps ``pexc``, the fraction of members at or above
``[dataset].pop_threshold_mm``, and a second store (``ensembles_daily``) keeps
each member's local-day precipitation total reduced to its mean and ``pexc``.
Daily exceedance cannot be rebuilt from hourly statistics, and the members are
gone after the next cycle, so both are forward-only.
"""

import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.dataset.backfill import (
    BACKFILL_VARIABLES,
    MAX_PREVIOUS_DAYS,
    PREVIOUS_RUNS_URL,
    Fetcher,
    _chunks,
    http_fetcher,
)
from grounded_weather_forecast.dataset.snapshots import snapshot_long
from grounded_weather_forecast.storage import atomic_write_parquet, locked_path
from grounded_weather_forecast.timeutil import local_day_start_utc

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
# Open-Meteo archives per-run ensemble mean and spread (std dev of members)
# as pseudo-models on the Previous Runs API, e.g. `ncep_gefs025_ensemble_mean`
# with `temperature_2m_previous_day2` / `temperature_2m_spread_previous_day2`
# fields — verified live 2026-08-04. Members themselves are retained only a
# few days; the statistics reach back to ~March 2026.
ENSEMBLE_MEAN_SUFFIX = "_ensemble_mean"
FEATURE_PREFIX = "ens__"
STAT_COLUMNS: tuple[str, ...] = ("mean", "sd", "p10", "p25", "p50", "p75", "p90")
EXCEEDANCE_STAT = "pexc"
EXCEEDANCE_THRESHOLD = "pexc_threshold_mm"
AGGREGATION_TIMEZONE = "aggregation_timezone"
# Member exceedance is kept only where the matrix scores it as a probability.
EXCEEDANCE_VARIABLES: frozenset[str] = frozenset({"precip_mm"})
DAILY_PRECIP_VARIABLE = "precip_sum_mm"
DAILY_STAT_COLUMNS: tuple[str, ...] = ("mean", EXCEEDANCE_STAT)
_QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
_OPEN_METEO_NAME = {canonical: name for name, canonical in BACKFILL_VARIABLES.items()}
_FORECAST_DAYS = 16
_KEY = ("model", "fetched_at", "valid_time", "variable")
_DAILY_KEY = ("model", "fetched_at", "forecast_date", "variable")
_HOUR = timedelta(hours=1)

_SCHEMA: dict[str, pl.DataType] = {
    "model": pl.String(),
    "fetched_at": pl.Datetime("us", "UTC"),
    "valid_time": pl.Datetime("us", "UTC"),
    "variable": pl.String(),
    **{stat: pl.Float64() for stat in STAT_COLUMNS},
    "n_members": pl.Int32(),
    EXCEEDANCE_STAT: pl.Float64(),
    EXCEEDANCE_THRESHOLD: pl.Float64(),
}
_DAILY_SCHEMA: dict[str, pl.DataType] = {
    "model": pl.String(),
    "fetched_at": pl.Datetime("us", "UTC"),
    "forecast_date": pl.Date(),
    "variable": pl.String(),
    **{stat: pl.Float64() for stat in DAILY_STAT_COLUMNS},
    "n_members": pl.Int32(),
    EXCEEDANCE_THRESHOLD: pl.Float64(),
    AGGREGATION_TIMEZONE: pl.String(),
}


class EnsembleError(RuntimeError):
    """The Ensemble API response was missing or malformed."""


@dataclass(frozen=True, slots=True)
class EnsembleIngest:
    """One poll: hourly statistics and member local-day precipitation."""

    hourly: pl.DataFrame
    daily: pl.DataFrame


def ensembles_path(config: Config) -> Path:
    return config.dataset.dir / "ensembles.parquet"


def ensembles_daily_path(config: Config) -> Path:
    return config.dataset.dir / "ensembles_daily.parquet"


def build_ensemble_url(config: Config, model: str) -> str:
    """Ensemble API request for one model and the configured variables."""
    fields = [_OPEN_METEO_NAME[v] for v in config.ensembles.variables]
    query = urllib.parse.urlencode(
        {
            "latitude": config.station.latitude,
            "longitude": config.station.longitude,
            "hourly": ",".join(fields),
            "models": model,
            "forecast_days": _FORECAST_DAYS,
            "timezone": "UTC",
            "wind_speed_unit": "ms",
        }
    )
    return f"{ENSEMBLE_URL}?{query}"


def _member_matrix(
    hourly: dict[str, object], field: str, n_times: int
) -> np.ndarray | None:
    """(n_times, n_members) float matrix for one variable; None if absent."""
    columns = [
        values
        for key, values in hourly.items()
        if (key == field or key.startswith(f"{field}_member"))
        and isinstance(values, list)
        and len(values) == n_times
    ]
    if not columns:
        return None
    return np.asarray(
        [
            [float(v) if isinstance(v, (int, float)) else np.nan for v in column]
            for column in columns
        ],
        dtype=np.float64,
    ).T


def _exceedance(values: np.ndarray, threshold: float | None) -> float | None:
    """Fraction of finite member values at or above ``threshold``."""
    if threshold is None or values.size == 0:
        return None
    return float(np.mean(values >= threshold))


def _stat_row(
    members: np.ndarray, threshold: float | None = None
) -> dict[str, float | int | None]:
    finite = members[np.isfinite(members)]
    if finite.size == 0:
        return {
            **dict.fromkeys(STAT_COLUMNS),
            "n_members": 0,
            EXCEEDANCE_STAT: None,
        }
    quantiles = np.quantile(finite, _QUANTILES)
    return {
        "mean": float(finite.mean()),
        "sd": float(finite.std(ddof=1)) if finite.size > 1 else None,
        **{
            f"p{int(level * 100)}": float(q)
            for level, q in zip(_QUANTILES, quantiles, strict=True)
        },
        "n_members": int(finite.size),
        EXCEEDANCE_STAT: _exceedance(finite, threshold),
    }


def _hourly_block(
    payload: dict[str, object], model: str
) -> tuple[list[datetime], dict[str, object]]:
    raw_hourly = payload.get("hourly")
    raw_times = raw_hourly.get("time") if isinstance(raw_hourly, dict) else None
    if not isinstance(raw_hourly, dict) or not isinstance(raw_times, list):
        msg = f"ensemble payload for {model!r} has no hourly.time block"
        raise EnsembleError(msg)
    times = [
        datetime.fromisoformat(t).replace(tzinfo=UTC)
        for t in raw_times
        if isinstance(t, str)
    ]
    return times, {str(key): value for key, value in raw_hourly.items()}


def parse_ensemble(
    payload: dict[str, object],
    model: str,
    fetched_at: datetime,
    variables: tuple[str, ...],
    *,
    pop_threshold_mm: float | None = None,
) -> pl.DataFrame:
    """Payload -> long statistics frame, one row per (valid_time, variable).

    ``pop_threshold_mm`` adds ``pexc`` for the exceedance variables; without
    it, or for any other variable, ``pexc`` stays null.
    """
    times, hourly = _hourly_block(payload, model)
    rows: list[dict[str, object]] = []
    for canonical in variables:
        matrix = _member_matrix(hourly, _OPEN_METEO_NAME[canonical], len(times))
        if matrix is None:
            continue
        threshold = pop_threshold_mm if canonical in EXCEEDANCE_VARIABLES else None
        rows.extend(
            {
                "model": model,
                "fetched_at": fetched_at,
                "valid_time": valid,
                "variable": canonical,
                EXCEEDANCE_THRESHOLD: threshold,
                **_stat_row(matrix[i], threshold),
            }
            for i, valid in enumerate(times)
        )
    if not rows:
        msg = f"ensemble payload for {model!r} contained no requested variables"
        raise EnsembleError(msg)
    return pl.DataFrame(rows, schema=_SCHEMA).sort(list(_KEY))


def _local_day_hours(
    times: Sequence[datetime], timezone_name: str
) -> dict[date, list[int]]:
    """Row indices of each local day's hourly accumulations.

    Open-Meteo's ``precipitation`` at ``t`` accumulates over the hour ending at
    ``t``, so a row belongs to the local day its interval starts in.
    """
    zone = ZoneInfo(timezone_name)
    days: dict[date, list[int]] = {}
    for index, valid in enumerate(times):
        day = (valid - _HOUR).astimezone(zone).date()
        days.setdefault(day, []).append(index)
    return days


def _complete_day(
    times: Sequence[datetime], indices: list[int], day: date, timezone_name: str
) -> bool:
    start = local_day_start_utc(day, timezone_name)
    end = local_day_start_utc(day + timedelta(days=1), timezone_name)
    count, remainder = divmod(end - start, _HOUR)
    if remainder or len(indices) != count:
        return False
    actual = sorted(times[index] for index in indices)
    return all(
        instant == start + _HOUR * offset
        for offset, instant in enumerate(actual, start=1)
    )


def _member_day_sums(block: np.ndarray) -> np.ndarray:
    """Each member's total over the rows; members missing any hour drop out."""
    complete = np.isfinite(block).all(axis=0)
    return block[:, complete].sum(axis=0)


def parse_ensemble_daily(
    payload: dict[str, object],
    model: str,
    fetched_at: datetime,
    *,
    timezone_name: str,
    pop_threshold_mm: float,
) -> pl.DataFrame:
    """Member local-day precipitation totals -> mean and ``pexc`` per day.

    A day is kept only when the payload holds every one of its hours (23, 24
    or 25 across DST), so the first and last partial days never appear as
    understated totals.
    """
    times, hourly = _hourly_block(payload, model)
    matrix = _member_matrix(hourly, _OPEN_METEO_NAME["precip_mm"], len(times))
    rows: list[dict[str, object]] = []
    if matrix is not None:
        for day, indices in sorted(_local_day_hours(times, timezone_name).items()):
            if not _complete_day(times, indices, day, timezone_name):
                continue
            if (sums := _member_day_sums(matrix[indices])).size == 0:
                continue
            rows.append(
                {
                    "model": model,
                    "fetched_at": fetched_at,
                    "forecast_date": day,
                    "variable": DAILY_PRECIP_VARIABLE,
                    "mean": float(sums.mean()),
                    EXCEEDANCE_STAT: _exceedance(sums, pop_threshold_mm),
                    EXCEEDANCE_THRESHOLD: pop_threshold_mm,
                    AGGREGATION_TIMEZONE: timezone_name,
                    "n_members": int(sums.size),
                }
            )
    return pl.DataFrame(rows, schema=_DAILY_SCHEMA).sort(list(_DAILY_KEY))


def ingest_ensembles(
    config: Config,
    fetcher: Fetcher = http_fetcher,
    now: datetime | None = None,
) -> EnsembleIngest:
    """Fetch every configured model once; hourly and daily statistics."""
    if not config.ensembles.models:
        msg = "set [ensembles].models to ingest ensemble statistics"
        raise EnsembleError(msg)
    threshold = config.dataset.pop_threshold_mm
    with_daily = "precip_mm" in config.ensembles.variables
    hourly: list[pl.DataFrame] = []
    daily: list[pl.DataFrame] = [pl.DataFrame(schema=_DAILY_SCHEMA)]
    for model in config.ensembles.models:
        payload = dict(fetcher(build_ensemble_url(config, model)))
        fetched_at = now or datetime.now(tz=UTC)
        hourly.append(
            parse_ensemble(
                payload,
                model,
                fetched_at,
                config.ensembles.variables,
                pop_threshold_mm=threshold,
            )
        )
        if with_daily:
            daily.append(
                parse_ensemble_daily(
                    payload,
                    model,
                    fetched_at,
                    timezone_name=config.station.timezone,
                    pop_threshold_mm=threshold,
                )
            )
    return EnsembleIngest(
        hourly=pl.concat(hourly).sort(list(_KEY)),
        daily=pl.concat(daily).sort(list(_DAILY_KEY)),
    )


def ensemble_mean_model(model: str) -> str:
    """The archived-statistics pseudo-model for an ensemble model slug.

    Slugs that already end in ``_ensemble`` (e.g. ``ecmwf_aifs025_ensemble``)
    replace that suffix rather than doubling it: the API knows
    ``ecmwf_aifs025_ensemble_mean``, not ``…_ensemble_ensemble_mean``.
    """
    return model.removesuffix("_ensemble") + ENSEMBLE_MEAN_SUFFIX


def build_ensemble_backfill_url(
    config: Config,
    model: str,
    start: date,
    end: date,
    previous_days: int = MAX_PREVIOUS_DAYS,
) -> str:
    """Previous Runs request for one ensemble-mean pseudo-model."""
    fields: list[str] = []
    for canonical in config.ensembles.variables:
        name = _OPEN_METEO_NAME[canonical]
        for day in range(1, previous_days + 1):
            fields.append(f"{name}_previous_day{day}")
            fields.append(f"{name}_spread_previous_day{day}")
    query = urllib.parse.urlencode(
        {
            "latitude": config.station.latitude,
            "longitude": config.station.longitude,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(fields),
            "models": ensemble_mean_model(model),
            "timezone": "UTC",
            "wind_speed_unit": "ms",
        }
    )
    return f"{PREVIOUS_RUNS_URL}?{query}"


def parse_ensemble_mean_runs(
    payload: dict[str, object],
    model: str,
    variables: tuple[str, ...],
    previous_days: int = MAX_PREVIOUS_DAYS,
) -> pl.DataFrame:
    """Previous Runs payload -> the same long statistics frame the poller
    writes: each day-offset is a run vintage with ``fetched_at`` set
    ``day`` days before the valid hour, so the as-of join treats a
    backfilled statistic exactly like a poll made at that instant. Only
    ``mean`` and ``sd`` are archived; the percentile columns stay null
    rather than being faked from a normal assumption.
    """
    raw_hourly = payload.get("hourly")
    raw_times = raw_hourly.get("time") if isinstance(raw_hourly, dict) else None
    if not isinstance(raw_hourly, dict) or not isinstance(raw_times, list):
        msg = f"ensemble-mean payload for {model!r} has no hourly.time block"
        raise EnsembleError(msg)
    times = [
        datetime.fromisoformat(t).replace(tzinfo=UTC)
        for t in raw_times
        if isinstance(t, str)
    ]
    rows: list[dict[str, object]] = []
    for canonical in variables:
        name = _OPEN_METEO_NAME[canonical]
        for day in range(1, previous_days + 1):
            means = raw_hourly.get(f"{name}_previous_day{day}")
            spreads = raw_hourly.get(f"{name}_spread_previous_day{day}")
            if not (isinstance(means, list) and len(means) == len(times)):
                continue
            if not (isinstance(spreads, list) and len(spreads) == len(times)):
                spreads = [None] * len(times)
            offset = timedelta(days=day)
            rows.extend(
                {
                    "model": model,
                    "fetched_at": valid - offset,
                    "valid_time": valid,
                    "variable": canonical,
                    **dict.fromkeys(STAT_COLUMNS),
                    "mean": float(mean) if isinstance(mean, (int, float)) else None,
                    "sd": float(spread) if isinstance(spread, (int, float)) else None,
                    "n_members": None,
                    EXCEEDANCE_STAT: None,
                    EXCEEDANCE_THRESHOLD: None,
                }
                for valid, mean, spread in zip(times, means, spreads, strict=True)
                if isinstance(mean, (int, float))
            )
    if not rows:
        msg = f"ensemble-mean payload for {model!r} contained no usable offsets"
        raise EnsembleError(msg)
    return pl.DataFrame(rows, schema=_SCHEMA).sort(list(_KEY))


def backfill_ensembles(
    config: Config,
    start: date,
    end: date,
    fetcher: Fetcher = http_fetcher,
    chunk_days: int = 90,
    models: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Archived ensemble mean/spread over a valid-date range, all models."""
    # A model named twice would be fetched, and stored, twice.
    selected = tuple(dict.fromkeys(models or config.ensembles.models))
    if not selected:
        msg = "set [ensembles].models to backfill ensemble statistics"
        raise EnsembleError(msg)
    if end < start:
        msg = f"ensemble backfill end {end} precedes start {start}"
        raise EnsembleError(msg)
    frames: list[pl.DataFrame] = []
    for model in selected:
        for span_start, span_end in _chunks(start, end, chunk_days):
            url = build_ensemble_backfill_url(config, model, span_start, span_end)
            frames.append(
                parse_ensemble_mean_runs(
                    dict(fetcher(url)), model, config.ensembles.variables
                )
            )
    return pl.concat(frames).sort(list(_KEY))


def trim_backfill_to_live(frame: pl.DataFrame, existing: pl.DataFrame) -> pl.DataFrame:
    """Drop backfilled vintages that would shadow live-polled statistics.

    The as-of join keeps ONE fetched_at per (issue, model): a later-but-sparse
    archived vintage (one valid hour per day offset) would shadow an earlier
    live poll carrying the full horizon. Backfilled rows (``n_members`` null)
    therefore never cross into a model's live-polled era.
    """
    if existing.is_empty():
        return frame
    live_starts = (
        existing.filter(pl.col("n_members").is_not_null())
        .group_by("model")
        .agg(pl.col("fetched_at").min().alias("live_start"))
    )
    if live_starts.is_empty():
        return frame
    return (
        frame.join(live_starts, on="model", how="left")
        .filter(
            pl.col("live_start").is_null()
            | (pl.col("fetched_at") < pl.col("live_start"))
        )
        .drop("live_start")
    )


def _read_store(path: Path, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """The store exactly as written, or an empty frame in ``schema``."""
    if not path.exists():
        return pl.DataFrame(schema=schema)
    return pl.read_parquet(path, glob=False)


def _load_store(path: Path, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """The store in the current schema; columns added since are null."""
    stored = _read_store(path, schema)
    return stored.with_columns(
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in schema.items()
        if name not in stored.columns
    ).select(list(schema))


def load_ensembles(path: Path) -> pl.DataFrame:
    return _load_store(path, _SCHEMA)


def load_ensembles_daily(path: Path) -> pl.DataFrame:
    return _load_store(path, _DAILY_SCHEMA)


def validate_ensemble_store_schema(
    existing: Mapping[str, pl.DataType], incoming: Mapping[str, pl.DataType], path: Path
) -> None:
    """Reject conflicting shared types before joins or writes use the store."""
    conflicts = [
        f"{name}: stored {dtype}, incoming {incoming[name]}"
        for name, dtype in existing.items()
        if name in incoming and dtype != incoming[name]
    ]
    if conflicts:
        detail = ", ".join(conflicts)
        raise EnsembleError(f"incompatible ensemble store schema at {path}: {detail}")


def preflight_ensemble_backfill_store(path: Path) -> None:
    """Reject an incompatible hourly store before fetching backfill pages."""
    try:
        with path.open("rb") as handle:
            schema = pl.read_parquet_schema(handle)
    except (FileNotFoundError,):  # noqa: B013 -- backfill can create the store
        return
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise EnsembleError(
            f"could not read ensemble store schema at {path}: {exc}"
        ) from exc
    validate_ensemble_store_schema(schema, _SCHEMA, path)


def _append_store(
    path: Path,
    fresh: pl.DataFrame,
    key: tuple[str, ...],
    schema: dict[str, pl.DataType],
) -> tuple[int, int]:
    """Append-dedupe, preserving additive columns from other runtime versions.

    A writer that cannot produce an archived statistic (for example member
    exceedance probability) leaves it null. Never infer it from mean/spread,
    drop it from older rows, or coerce conflicting shared-column types.
    """
    with locked_path(path):
        existing = _read_store(path, schema)
        try:
            combined = pl.concat([existing, fresh], how="diagonal")
        except (pl.exceptions.SchemaError,) as exc:  # noqa: B013 -- reject type conflicts
            raise EnsembleError(
                f"incompatible ensemble store schema at {path}: {exc}"
            ) from exc
        combined = combined.unique(subset=list(key), keep="first").sort(list(key))
        atomic_write_parquet(combined, path)
        return combined.height - existing.height, combined.height


def append_ensembles(path: Path, fresh: pl.DataFrame) -> tuple[int, int]:
    """Append-dedupe onto the parquet store; returns (new_rows, total_rows)."""
    return _append_store(path, fresh, _KEY, _SCHEMA)


def append_ensembles_daily(path: Path, fresh: pl.DataFrame) -> tuple[int, int]:
    """Append-dedupe onto the daily store; returns (new_rows, total_rows)."""
    return _append_store(path, fresh, _DAILY_KEY, _DAILY_SCHEMA)


def ensemble_features(
    ensembles: pl.DataFrame,
    snapshots: pl.DataFrame,
    max_age_hours: float,
) -> pl.DataFrame:
    """As-of ensemble statistics, wide: one ``ens__…`` column per stat.

    Reuses the source as-of machinery with the model slug standing in for the
    source, so a stale ensemble run ages out exactly like a stale provider.
    """
    if ensembles.is_empty() or snapshots.is_empty():
        return pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "valid_time": pl.Datetime("us", "UTC"),
            }
        )
    snap = snapshot_long(
        ensembles.rename({"model": "source"}), snapshots, max_age_hours
    ).with_columns(
        pl.when(pl.col("variable") == "precip_mm")
        .then(pl.col("valid_time") - pl.duration(hours=1))
        .otherwise(pl.col("valid_time"))
        .alias("valid_time")
    )
    if snap.is_empty():
        return pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "valid_time": pl.Datetime("us", "UTC"),
            }
        )
    long = snap.unpivot(
        index=["issue_time", "valid_time", "source", "variable"],
        on=[*STAT_COLUMNS, EXCEEDANCE_STAT],
        variable_name="stat",
    ).filter(
        (pl.col("stat") != EXCEEDANCE_STAT)
        | pl.col("variable").is_in(EXCEEDANCE_VARIABLES)
    )
    return _wide_features(long, ["issue_time", "valid_time"])


def _wide_features(long: pl.DataFrame, index: list[str]) -> pl.DataFrame:
    """``ens__{source}__{variable}__{stat}`` columns, one row per ``index``."""
    wide = long.with_columns(
        pl.format(
            f"{FEATURE_PREFIX}{{}}__{{}}__{{}}",
            pl.col("source"),
            pl.col("variable"),
            pl.col("stat"),
        ).alias("feature")
    ).pivot(
        on="feature",
        index=index,
        values="value",
        aggregate_function="last",
    )
    # Sorted columns keep parquet bytes and the dataset fingerprint
    # deterministic across rebuilds, mirroring the fx pivot's stable sort.
    ordered = sorted(c for c in wide.columns if c.startswith(FEATURE_PREFIX))
    return wide.sort(index).select(*index, *ordered)


def ensemble_daily_features(
    daily: pl.DataFrame,
    snapshots: pl.DataFrame,
    max_age_hours: float,
) -> pl.DataFrame:
    """As-of daily ensemble statistics: ``ens__{model}__precip_sum_mm__{stat}``."""
    empty = pl.DataFrame(
        schema={
            "issue_time": pl.Datetime("us", "UTC"),
            "forecast_date": pl.Date(),
        }
    )
    if daily.is_empty() or snapshots.is_empty():
        return empty
    snap = snapshot_long(daily.rename({"model": "source"}), snapshots, max_age_hours)
    if snap.is_empty():
        return empty
    long = snap.unpivot(
        index=["issue_time", "forecast_date", "source", "variable"],
        on=list(DAILY_STAT_COLUMNS),
        variable_name="stat",
    )
    return _wide_features(long, ["issue_time", "forecast_date"])
