"""Nearby stations' observations as forward-only matrix features.

When the station's receiver hangs (all of November 2026), every ``obs__``
feature is null, anchoring goes inert and short-lead skill collapses to the
providers'. A few configured neighbours (CWOP and RAWS reports through
api.weather.gov) are still reporting. This module keeps an append-only store of
their reports and exposes them, as-of each issue time, as ``nbr__{station}__*``
features — never as truth, and never as ``obs__`` (ADR 0006).

The NWS API keeps only about seven days, so history is forward-only. Each
distinct report revision carries its receipt time, including revisions that add
fields after quality control. The as-of view only shows revisions received by
the issue time and whose observation timestamp has arrived.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any

import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.dataset.backfill import Fetcher
from grounded_weather_forecast.dataset.neighbors import (
    NeighborError,
    build_station_observations_url,
    nws_http_fetcher,
)
from grounded_weather_forecast.storage import atomic_write_parquet, locked_path

NEIGHBOR_STORE = "neighbor_obs_v2.parquet"
NWS_API_PREFIX = "https://api.weather.gov/"
HISTORY_HOURS = 7 * 24
MAX_PAGES = 12

# Canonical variable -> NWS observation properties, first present wins. CWOP
# reporters leave ``seaLevelPressure`` null and put their altimeter-reduced
# reading in ``barometricPressure``; the per-station offset to the console is
# calibrated downstream, so one consistent field per station is what matters.
NEIGHBOR_VARIABLES: Mapping[str, tuple[str, ...]] = {
    "temp_c": ("temperature",),
    "dew_point_c": ("dewpoint",),
    "humidity_pct": ("relativeHumidity",),
    "wind_speed_ms": ("windSpeed",),
    "wind_gust_ms": ("windGust",),
    "pressure_sea_hpa": ("seaLevelPressure", "barometricPressure"),
}
_UNIT_SCALE: Mapping[str, float] = {
    "wmoUnit:degC": 1.0,
    "wmoUnit:percent": 1.0,
    "wmoUnit:m_s-1": 1.0,
    "wmoUnit:km_h-1": 1.0 / 3.6,
    "wmoUnit:Pa": 0.01,
}
_KEY = ("stid", "observed_at")
_SCHEMA: Mapping[str, pl.DataType] = {
    "stid": pl.String(),
    "observed_at": pl.Datetime("us", "UTC"),
    "fetched_at": pl.Datetime("us", "UTC"),
    **{variable: pl.Float64() for variable in NEIGHBOR_VARIABLES},
}


def nbr_col(station: str, variable: str) -> str:
    return f"nbr__{station}__{variable}"


def nbr_age_col(station: str) -> str:
    return f"nbr__{station}__age_min"


def neighbor_store_path(config: Config) -> Path:
    return config.dataset.dir / NEIGHBOR_STORE


def empty_neighbor_obs() -> pl.DataFrame:
    return pl.DataFrame(schema=dict(_SCHEMA))


def _quantity(properties: Mapping[str, Any], names: Sequence[str]) -> float | None:
    """The first present quantity among ``names``, converted to canonical units."""
    for name in names:
        match properties.get(name):
            case {"value": int() | float() as value, "unitCode": str() as unit} if (
                not isinstance(value, bool)
                and math.isfinite(value)
                and (scale := _UNIT_SCALE.get(unit))
            ):
                return float(value) * scale
            case _:
                continue
    return None


def _observed_at(properties: Mapping[str, Any]) -> datetime | None:
    if not isinstance(timestamp := properties.get("timestamp"), str):
        return None
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone(UTC)


def parse_observations(
    payload: Mapping[str, Any], station: str, fetched_at: datetime
) -> pl.DataFrame:
    """One page of a station's observations -> canonical rows."""
    rows: list[dict[str, Any]] = []
    features = payload.get("features")
    for feature in features if isinstance(features, list) else []:
        properties = feature.get("properties") if isinstance(feature, dict) else None
        if not isinstance(properties, dict):
            continue
        if (observed_at := _observed_at(properties)) is None:
            continue
        values = {
            variable: _quantity(properties, names)
            for variable, names in NEIGHBOR_VARIABLES.items()
        }
        if all(value is None for value in values.values()):
            continue
        rows.append(
            {
                "stid": station,
                "observed_at": observed_at,
                "fetched_at": fetched_at,
                **values,
            }
        )
    return pl.DataFrame(rows, schema=dict(_SCHEMA)) if rows else empty_neighbor_obs()


def _next_page(payload: Mapping[str, Any]) -> str | None:
    pagination = payload.get("pagination")
    url = pagination.get("next") if isinstance(pagination, dict) else None
    return url if isinstance(url, str) and url.startswith(NWS_API_PREFIX) else None


class _StationPageError(NeighborError):
    def __init__(
        self, page: int, error: Exception, received: list[pl.DataFrame]
    ) -> None:
        super().__init__(f"page {page}: {type(error).__name__}: {error}")
        self.received = received


def fetch_station(
    station: str,
    fetcher: Fetcher,
    now: datetime,
    hours: int = HISTORY_HOURS,
    *,
    receipt_clock: Callable[[], datetime] | None = None,
) -> pl.DataFrame:
    """Every report the API still holds for ``station``, following the cursor."""
    url: str | None = build_station_observations_url(station, hours, now)
    pages: list[pl.DataFrame] = []
    for page in range(1, MAX_PAGES + 1):
        if url is None:
            break
        try:
            payload = fetcher(url)
            received = receipt_clock() if receipt_clock is not None else now
            pages.append(parse_observations(payload, station, received))
        except (OSError, ValueError, NeighborError, HTTPException) as exc:
            raise _StationPageError(page, exc, pages) from exc
        url = _next_page(payload)
    return pl.concat(pages) if pages else empty_neighbor_obs()


@dataclass(frozen=True, slots=True)
class NeighborIngest:
    frame: pl.DataFrame
    failures: dict[str, str]


def ingest_neighbors(
    config: Config,
    fetcher: Fetcher | None = None,
    now: datetime | None = None,
) -> NeighborIngest:
    """Fetch every configured station; one failing station never blocks others."""

    def receipt_clock() -> datetime:
        return now or datetime.now(tz=UTC)

    request_cutoff = receipt_clock()
    fetch = fetcher or nws_http_fetcher
    frames: list[pl.DataFrame] = []
    failures: dict[str, str] = {}
    for station in config.neighbors.stations:
        try:
            frames.append(
                fetch_station(
                    station, fetch, request_cutoff, receipt_clock=receipt_clock
                )
            )
        except (_StationPageError,) as exc:  # noqa: B013 -- salvage received pages
            frames.extend(exc.received)
            failures[station] = str(exc)
        except (OSError, ValueError, NeighborError) as exc:
            failures[station] = f"{type(exc).__name__}: {exc}"
    frame = pl.concat(frames) if frames else empty_neighbor_obs()
    return NeighborIngest(frame=frame, failures=failures)


def load_neighbor_obs(path: Path) -> pl.DataFrame:
    if not path.exists():
        return empty_neighbor_obs()
    return pl.read_parquet(path, glob=False)


def append_neighbor_obs(path: Path, fresh: pl.DataFrame) -> tuple[int, int]:
    """Retain the first receipt of each consecutive report revision."""
    with locked_path(path):
        existing = load_neighbor_obs(path)
        ordered = (
            pl.concat([existing, fresh.select(existing.columns)], how="vertical")
            .sort(*_KEY, "fetched_at", *NEIGHBOR_VARIABLES)
            .unique(subset=[*_KEY, "fetched_at"], keep="last", maintain_order=True)
        )
        combined = ordered.filter(
            pl.col("fetched_at").shift().over(*_KEY).is_null()
            | pl.any_horizontal(
                pl.col(variable).ne_missing(pl.col(variable).shift().over(*_KEY))
                for variable in NEIGHBOR_VARIABLES
            )
        )
        atomic_write_parquet(combined, path)
        return combined.height - existing.height, combined.height


def active_neighbor_obs(config: Config) -> pl.DataFrame | None:
    """Stored reports for the configured stations; ``None`` when none are."""
    if not config.neighbors.stations:
        return None
    stored = load_neighbor_obs(neighbor_store_path(config))
    return stored.filter(pl.col("stid").is_in(config.neighbors.stations))


def _frontier(reports: pl.DataFrame) -> pl.DataFrame:
    """The newest report known at each visibility instant, as a time series.

    A report that arrives after a newer one was already known never advances
    what the system could see, so it is dropped from the as-of view.
    """
    ordered = (
        reports.drop_nulls(["fetched_at", "observed_at"])
        .with_columns(
            pl.max_horizontal("fetched_at", "observed_at").alias("_visible_at")
        )
        .sort("_visible_at", "observed_at", "fetched_at")
    )
    return (
        ordered.filter(pl.col("observed_at") == pl.col("observed_at").cum_max())
        .unique(subset="_visible_at", keep="last", maintain_order=True)
        .sort("_visible_at")
    )


def neighbor_features(
    reports: pl.DataFrame,
    issue_times: pl.Series,
    stations: Sequence[str],
    max_age_minutes: float,
) -> pl.DataFrame:
    """Wide ``nbr__`` features per issue time, one block per configured station.

    Every station gets its columns even without data, so the matrix's feature
    signature does not change when a neighbour goes quiet. A report older than
    ``max_age_minutes`` at the issue instant is nulled, age included.
    """
    frame = pl.DataFrame({"issue_time": issue_times.unique().sort()})
    for station in stations:
        timeline = _frontier(reports.filter(pl.col("stid") == station)).select(
            "_visible_at",
            pl.col("observed_at").alias("_observed_at"),
            *(
                pl.col(variable).alias(nbr_col(station, variable))
                for variable in NEIGHBOR_VARIABLES
            ),
        )
        age = (pl.col("issue_time") - pl.col("_observed_at")).dt.total_seconds() / 60.0
        fresh = age <= max_age_minutes
        frame = (
            frame.join_asof(
                timeline,
                left_on="issue_time",
                right_on="_visible_at",
                strategy="backward",
            )
            .with_columns(
                *(
                    pl.when(fresh)
                    .then(pl.col(nbr_col(station, variable)))
                    .alias(nbr_col(station, variable))
                    for variable in NEIGHBOR_VARIABLES
                ),
                pl.when(fresh).then(age).alias(nbr_age_col(station)),
            )
            .drop("_visible_at", "_observed_at")
        )
    return frame
