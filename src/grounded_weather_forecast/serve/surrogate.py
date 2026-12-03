"""A calibrated neighbour report standing in for a silent station (ADR 0006).

``obs__`` columns are *features* — the issue-time reading that anchoring,
persistence and the observation-aware methods start from — never truth. When
the station has no usable reading at all, and ``[neighbors].serve_surrogate``
is on, serving fills the predict rows' ``obs__`` from a neighbour, corrected by
the station-minus-neighbour offset learned where both reported:

    obs__{v} = nbr__{s}__{v} + median(obs__{v} - nbr__{s}__{v} | s, v, bin)

per (station ``s``, variable ``v``, 3-hour local bin). The offset comes from the
most recent ``CALIBRATION_DAYS`` of *overlap* (not the last calendar days, which
a long outage would leave empty) and needs ``MIN_CALIBRATION_ISSUES`` distinct
issue times; the neighbour with the smallest MAD of that offset wins, the
freshest breaking ties. The fill exists only in a copy handed to the hourly
and minutely products: the persisted matrix, the shadow capture and the
training rows keep the station's own nulls, the document names the neighbour in
``observation_source``, and those history rows never count as live evidence.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.dataset.matrix import OBS_VARIABLES, obs_col
from grounded_weather_forecast.dataset.neighbor_obs import (
    NEIGHBOR_VARIABLES,
    nbr_age_col,
    nbr_col,
)

CALIBRATION_DAYS = 30
MIN_CALIBRATION_ISSUES = 48
HOURS_PER_BIN = 3
SURROGATE_VARIABLES: tuple[str, ...] = tuple(
    variable for variable in OBS_VARIABLES if variable in NEIGHBOR_VARIABLES
)

type CalibrationKey = tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class Offset:
    median: float
    mad: float
    issues: int


@dataclass(frozen=True, slots=True)
class SurrogateFill:
    hourly: pl.DataFrame
    observation: dict[str, float]
    stations: tuple[str, ...]

    @property
    def source(self) -> str:
        return "neighbor:" + ",".join(self.stations)


def _local_bin(timezone_name: str) -> pl.Expr:
    return (
        pl.col("issue_time").dt.convert_time_zone(timezone_name).dt.hour()
        // HOURS_PER_BIN
    ).alias("bin")


def _station_offsets(
    issues: pl.DataFrame, station: str, variable: str
) -> dict[CalibrationKey, Offset]:
    observed, neighbor = obs_col(variable), nbr_col(station, variable)
    if neighbor not in issues.columns or observed not in issues.columns:
        return {}
    overlap = issues.filter(pl.col(observed).is_finite() & pl.col(neighbor).is_finite())
    if overlap.is_empty():
        return {}
    latest = overlap["issue_time"].max()
    if not isinstance(latest, datetime):
        return {}
    summary = (
        overlap.filter(pl.col("issue_time") > latest - timedelta(days=CALIBRATION_DAYS))
        .with_columns((pl.col(observed) - pl.col(neighbor)).alias("offset"))
        .group_by("bin")
        .agg(
            pl.col("offset").median().alias("median"),
            (pl.col("offset") - pl.col("offset").median()).abs().median().alias("mad"),
            pl.len().alias("issues"),
        )
        .filter(pl.col("issues") >= MIN_CALIBRATION_ISSUES)
    )
    return {
        (station, variable, int(row["bin"])): Offset(
            float(row["median"]), float(row["mad"]), int(row["issues"])
        )
        for row in summary.iter_rows(named=True)
    }


def calibrate(
    train: pl.DataFrame, stations: Sequence[str], timezone_name: str
) -> dict[CalibrationKey, Offset]:
    """Station-minus-neighbour offsets from the training matrix's issue rows."""
    if train.is_empty() or "issue_time" not in train.columns:
        return {}
    wanted = [
        column
        for column in (
            *(obs_col(variable) for variable in SURROGATE_VARIABLES),
            *(
                nbr_col(station, variable)
                for station in stations
                for variable in SURROGATE_VARIABLES
            ),
        )
        if column in train.columns
    ]
    issues = (
        train.select("issue_time", *wanted)
        .unique(subset="issue_time", keep="first")
        .with_columns(_local_bin(timezone_name))
    )
    offsets: dict[CalibrationKey, Offset] = {}
    for station in stations:
        for variable in SURROGATE_VARIABLES:
            offsets.update(_station_offsets(issues, station, variable))
    return offsets


def _first_value(frame: pl.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.is_empty():
        return None
    value = frame[column].filter(frame[column].is_finite()).first()
    return (
        float(value)
        if isinstance(value, (int, float)) and math.isfinite(value)
        else None
    )


def _best_fill(
    predict: pl.DataFrame,
    variable: str,
    bin_index: int,
    stations: Sequence[str],
    offsets: Mapping[CalibrationKey, Offset],
) -> tuple[float, str] | None:
    """The calibrated value from the most consistent, then freshest, neighbour."""
    candidates: list[tuple[float, float, float, str]] = []
    for station in stations:
        offset = offsets.get((station, variable, bin_index))
        reading = _first_value(predict, nbr_col(station, variable))
        if offset is None or reading is None:
            continue
        age = _first_value(predict, nbr_age_col(station))
        candidates.append(
            (
                offset.mad,
                age if age is not None else 0.0,
                reading + offset.median,
                station,
            )
        )
    if not candidates:
        return None
    _mad, _age, value, station = min(candidates)
    return value, station


def fill_with_offsets(
    predict: pl.DataFrame,
    offsets: Mapping[CalibrationKey, Offset],
    stations: Sequence[str],
    timezone_name: str,
    issue_time: datetime,
) -> SurrogateFill | None:
    """Fill each missing ``obs__`` of one issue's rows from calibrated offsets."""
    if not offsets or predict.is_empty():
        return None
    bin_index = int(
        pl.select(
            pl.lit(issue_time).dt.convert_time_zone(timezone_name).dt.hour()
            // HOURS_PER_BIN
        ).item()
    )
    filled: dict[str, float] = {}
    used: set[str] = set()
    for variable in SURROGATE_VARIABLES:
        if _first_value(predict, obs_col(variable)) is not None:
            continue
        if (
            best := _best_fill(predict, variable, bin_index, stations, offsets)
        ) is None:
            continue
        filled[variable], station = best
        used.add(station)
    if not filled:
        return None
    hourly = predict.with_columns(
        pl.lit(value, dtype=pl.Float64).alias(obs_col(variable))
        for variable, value in filled.items()
    )
    return SurrogateFill(
        hourly=hourly, observation=filled, stations=tuple(sorted(used))
    )


def fill_from_neighbors(
    predict: pl.DataFrame,
    train: pl.DataFrame,
    config: Config,
    issue_time: datetime,
) -> SurrogateFill | None:
    """Neighbour-filled predict rows, or ``None`` when no calibrated fill exists."""
    stations = config.neighbors.stations
    timezone_name = config.station.timezone
    return fill_with_offsets(
        predict,
        calibrate(train, stations, timezone_name),
        stations,
        timezone_name,
        issue_time,
    )
