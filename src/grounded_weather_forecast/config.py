"""TOML configuration loaded into frozen dataclasses with explicit validation.

The config carries everything location-specific (DB paths, coordinates,
station column/unit mappings) so the codebase itself stays station-agnostic.
"""

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from grounded_weather_forecast.contracts import OROGRAPHIC_SCALE_BOUNDS, Product
from grounded_weather_forecast.leads import HOURLY_HORIZON_HOURS


class ConfigError(ValueError):
    """The TOML file is missing required keys or has ill-typed values."""


def config_fingerprint(config: "Config") -> str:
    """Stable evaluation identity, available without importing persistence.

    Hashes ``repr(config)``, so a field declared ``repr=False`` stays out:
    output locations, promotion rules and report presentation decide where
    evidence goes and how it is judged, never what a score row contains.
    """
    return hashlib.sha256(repr(config).encode()).hexdigest()[:16]


DEFAULT_STATION_COLUMNS: Mapping[str, str] = MappingProxyType(
    {
        "outTemp": "temp",
        "outHumi": "humidity",
        "avgwind": "wind_speed",
        "gustspeed": "wind_gust",
        "eventrain": "rain_counter",
        "AbsPress": "pressure_station",
    }
)

DEFAULT_STATION_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "temp": "degF",
        "humidity": "pct",
        "wind_speed": "mph",
        "wind_gust": "mph",
        "rain_counter": "inch",
        "pressure_station": "inHg",
    }
)

DEFAULT_QC_BOUNDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "temp": (-40.0, 55.0),
        "humidity": (0.0, 100.0),
        "wind_speed": (0.0, 60.0),
        "wind_gust": (0.0, 90.0),
        "rain_counter": (0.0, 1000.0),
        "pressure_station": (600.0, 1100.0),
    }
)

DEFAULT_QC_MAX_STEP: Mapping[str, float] = MappingProxyType(
    {"temp": 5.0, "humidity": 25.0, "pressure_station": 3.0}
)

DEFAULT_QC_FLATLINE_MINUTES: Mapping[str, int] = MappingProxyType(
    {"temp": 180, "pressure_station": 360}
)

# Absolute physical plausibility bounds for provider (forecast) values, keyed by
# canonical variable. These catch gross unit/garbage errors (e.g. a snow depth
# written into a liquid field, a pressure in the wrong unit) before grounding.
DEFAULT_PROVIDER_QC_BOUNDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "temp_c": (-90.0, 60.0),
        "temp_max_c": (-90.0, 60.0),
        "temp_min_c": (-90.0, 60.0),
        "dew_point_c": (-90.0, 45.0),
        "humidity_pct": (0.0, 100.0),
        "wind_speed_ms": (0.0, 120.0),
        "wind_gust_ms": (0.0, 150.0),
        "pressure_sea_hpa": (850.0, 1090.0),
        "precip_mm": (0.0, 500.0),
        "precip_sum_mm": (0.0, 2000.0),
        "pop": (0.0, 1.0),
    }
)

# Variables where a single provider disagreeing wildly with the others is far more
# likely an error than genuine diversity (roughly Gaussian, not zero-inflated).
# Skewed/zero-inflated fields (precip, pop, gusts) are deliberately excluded.
DEFAULT_PROVIDER_QC_CROSS_SOURCE: tuple[str, ...] = (
    "temp_c",
    "temp_max_c",
    "temp_min_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_sea_hpa",
    "precip_mm",
    "precip_sum_mm",
)

# Minimum absolute deviation from the cross-source median before a value can be
# flagged, so tightly-agreeing providers cannot make a merely-different value an
# outlier. A value is nulled only when it exceeds BOTH k*scaled-MAD and this floor,
# which keeps the pass conservative and preserves genuine provider diversity.
#
# Precipitation's floor carries the whole test on dry days: the cross-source
# median and MAD are both zero, so ``k * MAD`` is zero and the floor alone
# separates a lone hallucinated cloudburst (tomorrow_io stored 138 mm for a
# bone-dry 2026-08-06) from ordinary drizzle disagreement. In a genuine storm
# multiple providers forecast heavy rain, the median rises, and a large value
# is no longer an outlier — which is what makes a generous floor safe.
DEFAULT_PROVIDER_QC_MIN_DEVIATION: Mapping[str, float] = MappingProxyType(
    {
        "temp_c": 8.0,
        "temp_max_c": 8.0,
        "temp_min_c": 8.0,
        "dew_point_c": 8.0,
        "humidity_pct": 40.0,
        "pressure_sea_hpa": 20.0,
        "precip_mm": 10.0,
        "precip_sum_mm": 25.0,
    }
)


@dataclass(frozen=True, slots=True)
class StationConfig:
    db_path: Path
    timezone: str
    latitude: float
    longitude: float
    elevation_m: float
    immutable: bool
    columns: Mapping[str, str]
    units: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ForecastsConfig:
    db_path: Path
    sources: tuple[str, ...]
    max_forecast_age_hours: float
    immutable: bool
    latitude: float
    longitude: float
    # Per-source lead cap in hours: rows beyond a source's cap are dropped at
    # matrix build, trimming horizon-edge garbage without excluding the source.
    max_lead_hours: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    # (source, variable) pairs whose values are nulled at matrix build — for
    # providers whose signal is genuinely bad for one variable only.
    exclude: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    dir: Path
    min_hour_coverage: float
    min_day_coverage: float
    pop_threshold_mm: float
    precip_reset_fraction: float


@dataclass(frozen=True, slots=True)
class ProviderQcConfig:
    """Plausibility QC applied to provider (forecast) values before grounding."""

    enabled: bool
    bounds: Mapping[str, tuple[float, float]]
    cross_source_variables: tuple[str, ...]
    mad_k: float
    min_sources: int
    min_deviation: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class QcConfig:
    bounds: Mapping[str, tuple[float, float]]
    max_step: Mapping[str, float]
    flatline_minutes: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class BackfillConfig:
    models: tuple[str, ...]
    start_date: date | None
    dynamical_models: tuple[str, ...] = ()
    dynamical_start_date: date | None = None
    dynamical_publication_lag_hours: float = 6.0
    dynamical_max_lead_hours: float = 48.0


# Canonical variables the Ensemble API ingest reduces by default.
DEFAULT_ENSEMBLE_VARIABLES: tuple[str, ...] = (
    "temp_c",
    "dew_point_c",
    "wind_speed_ms",
    "wind_gust_ms",
    "pressure_sea_hpa",
    "precip_mm",
)


@dataclass(frozen=True, slots=True)
class EnsemblesConfig:
    """Open-Meteo Ensemble API ingestion (spread features, not sources)."""

    models: tuple[str, ...]
    variables: tuple[str, ...]

    @property
    def enabled(self) -> bool:
        return bool(self.models)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_train_days: int
    step_days: int
    rolling_window_days: int
    # Hourly test rows at or beyond this lead are not scored. Serving stops
    # at HOURLY_HORIZON_HOURS, so longer leads cost fits that select nothing.
    max_scored_lead_hours: int = HOURLY_HORIZON_HOURS


@dataclass(frozen=True, slots=True)
class TruthQcConfig:
    """Neighbor-station cross-checks (keyless NWS METAR; Synoptic opt-in)."""

    synoptic_token: str = ""
    radius_km: float = 25.0
    elevation_band_m: float = 300.0
    lapse_k_per_km: float = 6.5
    # Which change-point statistic GATES the drift verdict; both are always
    # computed and recorded so the alternatives stay comparable.
    drift_statistic: str = "snht"
    # A latched station-drift verdict quarantines the affected truth days
    # from new fits when true. Ships disabled: alarm precision must earn
    # trust before an alarm is allowed to act (future-work #23's caution).
    gate_fitting: bool = False


@dataclass(frozen=True, slots=True)
class NeighborsConfig:
    """Nearby stations whose reports become ``nbr__`` features (ADR 0006).

    ``max_age_minutes`` bounds how old a report may be at the issue instant:
    reports land in the NWS API 10-25 minutes after observation and are polled
    every 30 minutes, so a typical age is 15-70 minutes. ``serve_surrogate``
    lets serving stand a calibrated neighbour in for a missing station
    observation; it ships off until an evaluation shows short-lead gains.
    """

    stations: tuple[str, ...] = ()
    max_age_minutes: float = 90.0
    serve_surrogate: bool = False


@dataclass(frozen=True, slots=True)
class OrographicPrior:
    scale: float
    effective_at: datetime


@dataclass(frozen=True, slots=True)
class PromotionConfig:
    """How slice winners are promoted to serving releases."""

    rule: str = "mcs"
    alpha: float = 0.1
    live_gap_factor: float = 1.5
    min_live_n: int = 24
    # Relative served-vs-board-minimum MAE gap above which the leaderboard
    # report flags a slice as a blocked promotion.
    report_gap_threshold: float = 0.15
    # Bootstrap replicates and moving-block length for the MCS gate;
    # block length 0 selects the n^(1/3) default.
    mcs_bootstrap: int = 500
    mcs_block_length: int = 0
    # Per-variable gate-reference overrides ([promotion.references]): where
    # the default provider-space references are bias-dominated against
    # station truth, grounded variants keep the gate and fallback meaningful.
    references: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class PredictConfig:
    selection: str
    history_path: Path
    # Pins decide what an election and serving choose from the same scores,
    # never what a score row holds, so a pin edit must not void approved
    # evidence: pins rotate the election identity instead.
    methods: Mapping[str, str] = field(repr=False)
    minutely_tau_hours: float
    # Post-hoc transform applied to natively-emitted quantiles at serve time,
    # routed per product: the offline report A/B found the winner differs by
    # aggregation level (daily favors cqr while hourly favors raw), which the
    # postprocessing literature documents as the norm, not an anomaly. A bare
    # string routes every product identically; a table sets each product.
    quantile_recalibration: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class PublicationArchiveConfig:
    archive_dir: Path
    remote: str
    branch: str


@dataclass(frozen=True, slots=True)
class Config:
    station: StationConfig
    forecasts: ForecastsConfig
    dataset: DatasetConfig
    qc: QcConfig
    provider_qc: ProviderQcConfig
    backfill: BackfillConfig
    ensembles: EnsemblesConfig
    backtest: BacktestConfig
    predict: PredictConfig
    # Selection reads scores without changing them, so a rule change does not
    # invalidate evaluations: it rotates the election identity, and the next
    # live backtest elects again (from retained scores when it skips).
    promotion: PromotionConfig = field(repr=False)
    truth_qc: TruthQcConfig
    reports_dir: Path = field(repr=False)
    artifacts_dir: Path = field(repr=False)
    neighbors: NeighborsConfig = NeighborsConfig()
    orographic_prior: OrographicPrior | None = None
    # Report presentation settings do not change the evidence fingerprint.
    interval_expectations: Mapping[str, bool] = field(
        default_factory=lambda: MappingProxyType({}), repr=False
    )

    publication_archive: PublicationArchiveConfig | None = field(
        default=None, repr=False
    )

    def orographic_prior_at(self, instant: datetime | None) -> OrographicPrior | None:
        prior = self.orographic_prior
        if prior is not None and instant is not None and instant >= prior.effective_at:
            return prior
        return None


def _section(
    raw: Mapping[str, Any], name: str, *, context: str | None = None
) -> Mapping[str, Any]:
    match raw.get(name, {}):
        case dict() as section:
            return section
        case _:
            msg = f"[{context or name}] must be a table"
            raise ConfigError(msg)


def _require(section: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in section:
        msg = f"missing required key {key!r} in [{context}]"
        raise ConfigError(msg)
    return section[key]


def _number(value: Any, key: str, context: str) -> float:
    match value:
        case bool():
            pass
        case int() | float():
            return float(value)
    msg = f"{key!r} in [{context}] must be a number, got {type(value).__name__}"
    raise ConfigError(msg)


def _finite_number(value: Any, key: str, context: str) -> float:
    number = _number(value, key, context)
    if not math.isfinite(number):
        msg = f"{key!r} in [{context}] must be finite"
        raise ConfigError(msg)
    return number


def _positive_number(value: Any, key: str, context: str) -> float:
    number = _finite_number(value, key, context)
    if number <= 0.0:
        msg = f"{key!r} in [{context}] must be > 0"
        raise ConfigError(msg)
    return number


def _choice(value: Any, allowed: tuple[str, ...], key: str, context: str) -> str:
    text = str(value)
    if text not in allowed:
        options = ", ".join(repr(option) for option in allowed)
        msg = f"{key!r} in [{context}] must be one of {options}, got {text!r}"
        raise ConfigError(msg)
    return text


_RECALIBRATION_PRODUCTS = ("hourly", "daily", "minutely")
_RECALIBRATION_MODES = ("none", "pit", "cqr")


def _quantile_recalibration(value: Any) -> Mapping[str, str]:
    """Normalize the legacy string or a per-product table to a full mapping.

    A fixed product order keeps ``repr`` — and with it the config
    fingerprint — deterministic; an unlisted product defaults to "none".
    """
    key, context = "quantile_recalibration", "predict"
    if isinstance(value, Mapping):
        for product in value:
            if str(product) not in _RECALIBRATION_PRODUCTS:
                products = ", ".join(repr(p) for p in _RECALIBRATION_PRODUCTS)
                msg = (
                    f"{key!r} in [{context}] routes unknown product "
                    f"{str(product)!r}; products are {products}"
                )
                raise ConfigError(msg)
        return MappingProxyType(
            {
                product: _choice(
                    value.get(product, "none"), _RECALIBRATION_MODES, key, context
                )
                for product in _RECALIBRATION_PRODUCTS
            }
        )
    mode = _choice(value, _RECALIBRATION_MODES, key, context)
    return MappingProxyType(dict.fromkeys(_RECALIBRATION_PRODUCTS, mode))


def _positive_int(value: Any, key: str, context: str) -> int:
    number = _finite_number(value, key, context)
    if not number.is_integer() or number <= 0.0:
        msg = f"{key!r} in [{context}] must be a positive integer"
        raise ConfigError(msg)
    return int(number)


def _nonnegative_int(value: Any, key: str, context: str) -> int:
    number = _finite_number(value, key, context)
    if not number.is_integer() or number < 0.0:
        msg = f"{key!r} in [{context}] must be a non-negative integer"
        raise ConfigError(msg)
    return int(number)


def _fraction(value: Any, key: str, context: str) -> float:
    number = _finite_number(value, key, context)
    if not 0.0 <= number <= 1.0:
        msg = f"{key!r} in [{context}] must be between 0 and 1"
        raise ConfigError(msg)
    return number


def _open_fraction(value: Any, key: str, context: str) -> float:
    number = _finite_number(value, key, context)
    if not 0.0 < number < 1.0:
        msg = f"{key!r} in [{context}] must be strictly between 0 and 1"
        raise ConfigError(msg)
    return number


def _str_map(value: Any, key: str, context: str) -> dict[str, str]:
    match value:
        case dict() as mapping if all(
            isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
        ):
            return dict(mapping)
        case _:
            msg = f"{key!r} in [{context}] must be a table of strings"
            raise ConfigError(msg)


def _station(raw: Mapping[str, Any]) -> StationConfig:
    section = _section(raw, "station")
    columns = dict(DEFAULT_STATION_COLUMNS)
    columns |= _str_map(section.get("columns", {}), "columns", "station")
    duplicate_targets = sorted(
        channel
        for channel in set(columns.values())
        if list(columns.values()).count(channel) > 1
    )
    if duplicate_targets:
        msg = f"[station.columns] maps multiple database columns to {duplicate_targets}"
        raise ConfigError(msg)
    units = dict(DEFAULT_STATION_UNITS)
    units |= _str_map(section.get("units", {}), "units", "station")
    timezone = str(section.get("timezone", "UTC"))
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError,) as exc:  # noqa: B013 - project exception style
        msg = f"unknown [station].timezone {timezone!r}"
        raise ConfigError(msg) from exc
    latitude = _finite_number(
        _require(section, "latitude", "station"), "latitude", "station"
    )
    longitude = _finite_number(
        _require(section, "longitude", "station"), "longitude", "station"
    )
    if not -90.0 <= latitude <= 90.0:
        raise ConfigError("'latitude' in [station] must be between -90 and 90")
    if not -180.0 <= longitude <= 180.0:
        raise ConfigError("'longitude' in [station] must be between -180 and 180")
    return StationConfig(
        db_path=Path(str(_require(section, "db_path", "station"))),
        timezone=timezone,
        latitude=latitude,
        longitude=longitude,
        elevation_m=_finite_number(
            _require(section, "elevation_m", "station"), "elevation_m", "station"
        ),
        immutable=bool(section.get("immutable", False)),
        columns=MappingProxyType(columns),
        units=MappingProxyType(units),
    )


def _forecast_exclusions(section: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    raw = section.get("exclude", [])
    if not isinstance(raw, list) or not all(isinstance(e, str) for e in raw):
        msg = "'exclude' in [forecasts] must be a list of 'source:variable' strings"
        raise ConfigError(msg)
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        source, _, variable = entry.partition(":")
        if not source or not variable:
            msg = (
                f"[forecasts].exclude entries must be 'source:variable', got {entry!r}"
            )
            raise ConfigError(msg)
        pairs.append((source, variable))
    return tuple(pairs)


def _forecast_lead_caps(section: Mapping[str, Any]) -> Mapping[str, float]:
    raw = section.get("max_lead_hours", {})
    if not isinstance(raw, Mapping):
        msg = "[forecasts].max_lead_hours must be a table of source = hours"
        raise ConfigError(msg)
    caps = {
        str(source): _positive_number(hours, f"max_lead_hours.{source}", "forecasts")
        for source, hours in sorted(raw.items())
    }
    return MappingProxyType(caps)


def _forecasts(raw: Mapping[str, Any], station: StationConfig) -> ForecastsConfig:
    section = _section(raw, "forecasts")
    sources = section.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        msg = "'sources' in [forecasts] must be a list of strings"
        raise ConfigError(msg)
    return ForecastsConfig(
        db_path=Path(str(_require(section, "db_path", "forecasts"))),
        sources=tuple(sources),
        max_forecast_age_hours=_positive_number(
            section.get("max_forecast_age_hours", 12.0),
            "max_forecast_age_hours",
            "forecasts",
        ),
        immutable=bool(section.get("immutable", False)),
        latitude=station.latitude,
        longitude=station.longitude,
        max_lead_hours=_forecast_lead_caps(section),
        exclude=_forecast_exclusions(section),
    )


def dataset_config(raw: Mapping[str, Any]) -> DatasetConfig:
    """Parse dataset settings shared by the CLI and standalone scheduler."""
    section = _section(raw, "dataset")
    directory = section.get("dir", "data")
    if not isinstance(directory, str) or not directory.strip():
        raise ConfigError("dataset.dir must be a nonempty path")
    return DatasetConfig(
        dir=Path(directory),
        min_hour_coverage=_fraction(
            section.get("min_hour_coverage", 0.8), "min_hour_coverage", "dataset"
        ),
        min_day_coverage=_fraction(
            section.get("min_day_coverage", 0.8), "min_day_coverage", "dataset"
        ),
        pop_threshold_mm=_positive_number(
            section.get("pop_threshold_mm", 0.254), "pop_threshold_mm", "dataset"
        ),
        precip_reset_fraction=_fraction(
            section.get("precip_reset_fraction", 0.5),
            "precip_reset_fraction",
            "dataset",
        ),
    )


def _bounds_map(value: Any, section: str = "qc") -> dict[str, tuple[float, float]]:
    match value:
        case dict() as mapping:
            result: dict[str, tuple[float, float]] = {}
            for key, pair in mapping.items():
                match pair:
                    case [lo, hi] if isinstance(lo, (int, float)) and isinstance(
                        hi, (int, float)
                    ):
                        low = float(lo)
                        high = float(hi)
                        if (
                            not math.isfinite(low)
                            or not math.isfinite(high)
                            or low > high
                        ):
                            msg = f"bounds for {key!r} must be finite and ordered"
                            raise ConfigError(msg)
                        result[str(key)] = (low, high)
                    case _:
                        msg = f"bounds for {key!r} must be [low, high]"
                        raise ConfigError(msg)
            return result
        case _:
            msg = f"'bounds' in [{section}] must be a table"
            raise ConfigError(msg)


def _qc(raw: Mapping[str, Any]) -> QcConfig:
    section = _section(raw, "qc")
    bounds = dict(DEFAULT_QC_BOUNDS) | _bounds_map(section.get("bounds", {}))
    max_step = dict(DEFAULT_QC_MAX_STEP)
    max_step_section = _section(section, "max_step", context="qc.max_step")
    for key, value in max_step_section.items():
        max_step[str(key)] = _positive_number(value, str(key), "qc.max_step")
    flatline = dict(DEFAULT_QC_FLATLINE_MINUTES)
    flatline_section = _section(
        section, "flatline_minutes", context="qc.flatline_minutes"
    )
    for key, value in flatline_section.items():
        flatline[str(key)] = _positive_int(value, str(key), "qc.flatline_minutes")
    return QcConfig(
        bounds=MappingProxyType(bounds),
        max_step=MappingProxyType(max_step),
        flatline_minutes=MappingProxyType(flatline),
    )


def _deviation_map(value: Any) -> dict[str, float]:
    match value:
        case dict() as mapping:
            return {
                str(key): _positive_number(v, str(key), "provider_qc.min_deviation")
                for key, v in mapping.items()
            }
        case _:
            msg = "'min_deviation' in [provider_qc] must be a table"
            raise ConfigError(msg)


def _provider_qc(raw: Mapping[str, Any]) -> ProviderQcConfig:
    section = _section(raw, "provider_qc") if "provider_qc" in raw else {}
    bounds = dict(DEFAULT_PROVIDER_QC_BOUNDS) | _bounds_map(
        section.get("bounds", {}), "provider_qc"
    )
    min_deviation = dict(DEFAULT_PROVIDER_QC_MIN_DEVIATION) | _deviation_map(
        section.get("min_deviation", {})
    )
    cross_source = section.get(
        "cross_source_variables", list(DEFAULT_PROVIDER_QC_CROSS_SOURCE)
    )
    if not isinstance(cross_source, list) or not all(
        isinstance(v, str) for v in cross_source
    ):
        msg = "'cross_source_variables' in [provider_qc] must be a list of strings"
        raise ConfigError(msg)
    return ProviderQcConfig(
        enabled=bool(section.get("enabled", True)),
        bounds=MappingProxyType(bounds),
        cross_source_variables=tuple(cross_source),
        mad_k=_positive_number(section.get("mad_k", 5.0), "mad_k", "provider_qc"),
        min_sources=_positive_int(
            section.get("min_sources", 4), "min_sources", "provider_qc"
        ),
        min_deviation=MappingProxyType(min_deviation),
    )


def _optional_date(value: Any, context: str) -> date | None:
    match value:
        case None:
            return None
        case datetime():
            msg = f"'start_date' in [{context}] must be a date, not datetime"
            raise ConfigError(msg)
        case date():
            return value
        case str():
            try:
                return date.fromisoformat(value)
            except (ValueError,) as exc:  # noqa: B013 - project exception style
                msg = f"'start_date' in [{context}] must be YYYY-MM-DD"
                raise ConfigError(msg) from exc
        case _:
            msg = f"'start_date' in [{context}] must be a date"
            raise ConfigError(msg)


def _backfill(raw: Mapping[str, Any]) -> BackfillConfig:
    section = _section(raw, "backfill")
    open_meteo = _section(section, "open_meteo", context="backfill.open_meteo")
    models = open_meteo.get("models", [])
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        msg = "'models' in [backfill.open_meteo] must be a list of strings"
        raise ConfigError(msg)
    dynamical = _section(section, "dynamical", context="backfill.dynamical")
    return BackfillConfig(
        models=tuple(models),
        start_date=_optional_date(open_meteo.get("start_date"), "backfill.open_meteo"),
        dynamical_models=_string_tuple(
            dynamical.get("models", []), "models", "backfill.dynamical"
        ),
        dynamical_start_date=_optional_date(
            dynamical.get("start_date"), "backfill.dynamical"
        ),
        dynamical_publication_lag_hours=_positive_number(
            dynamical.get("publication_lag_hours", 6.0),
            "publication_lag_hours",
            "backfill.dynamical",
        ),
        dynamical_max_lead_hours=_positive_number(
            dynamical.get("max_lead_hours", 48.0),
            "max_lead_hours",
            "backfill.dynamical",
        ),
    )


_ENSEMBLE_ALLOWED_VARIABLES: tuple[str, ...] = (
    *DEFAULT_ENSEMBLE_VARIABLES,
    "humidity_pct",
)


def _string_tuple(value: Any, key: str, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        msg = f"{key!r} in [{context}] must be a list of strings"
        raise ConfigError(msg)
    return tuple(value)


def _ensembles(raw: Mapping[str, Any]) -> EnsemblesConfig:
    section = _section(raw, "ensembles") if "ensembles" in raw else {}
    models = _string_tuple(section.get("models", []), "models", "ensembles")
    variables = _string_tuple(
        section.get("variables", list(DEFAULT_ENSEMBLE_VARIABLES)),
        "variables",
        "ensembles",
    )
    if unknown := sorted(set(variables) - set(_ENSEMBLE_ALLOWED_VARIABLES)):
        msg = (
            f"unknown [ensembles].variables {unknown}; "
            f"allowed: {sorted(_ENSEMBLE_ALLOWED_VARIABLES)}"
        )
        raise ConfigError(msg)
    return EnsemblesConfig(models=models, variables=variables)


def _backtest(raw: Mapping[str, Any]) -> BacktestConfig:
    section = _section(raw, "backtest")
    return BacktestConfig(
        initial_train_days=_positive_int(
            section.get("initial_train_days", 90), "initial_train_days", "backtest"
        ),
        step_days=_positive_int(section.get("step_days", 7), "step_days", "backtest"),
        rolling_window_days=_positive_int(
            section.get("rolling_window_days", 180),
            "rolling_window_days",
            "backtest",
        ),
        max_scored_lead_hours=_scored_lead_cap(section),
    )


def _scored_lead_cap(section: Mapping[str, Any]) -> int:
    """Serving selects per lead bucket up to the served horizon, so a lower cap
    would approve a method for leads it was never scored on."""
    cap = _positive_int(
        section.get("max_scored_lead_hours", HOURLY_HORIZON_HOURS),
        "max_scored_lead_hours",
        "backtest",
    )
    if cap < HOURLY_HORIZON_HOURS:
        msg = (
            f"'max_scored_lead_hours' in [backtest] must be at least the served "
            f"hourly horizon ({HOURLY_HORIZON_HOURS}); got {cap}"
        )
        raise ConfigError(msg)
    return cap


def _truth_qc(raw: Mapping[str, Any]) -> TruthQcConfig:
    section = _section(raw, "truth_qc") if "truth_qc" in raw else {}
    return TruthQcConfig(
        synoptic_token=str(section.get("synoptic_token", "")),
        radius_km=_positive_number(
            section.get("radius_km", 25.0), "radius_km", "truth_qc"
        ),
        elevation_band_m=_positive_number(
            section.get("elevation_band_m", 300.0), "elevation_band_m", "truth_qc"
        ),
        lapse_k_per_km=_positive_number(
            section.get("lapse_k_per_km", 6.5), "lapse_k_per_km", "truth_qc"
        ),
        drift_statistic=_choice(
            section.get("drift_statistic", "snht"),
            ("snht", "pettitt"),
            "drift_statistic",
            "truth_qc",
        ),
        gate_fitting=bool(section.get("gate_fitting", False)),
    )


def _strict_bool(value: Any, key: str, context: str) -> bool:
    match value:
        case bool():
            return value
        case _:
            msg = f"[{context}].{key} must be true or false"
            raise ConfigError(msg)


def _neighbors(raw: Mapping[str, Any]) -> NeighborsConfig:
    section = _section(raw, "neighbors") if "neighbors" in raw else {}
    stations = _string_tuple(section.get("stations", []), "stations", "neighbors")
    if len(set(stations)) != len(stations):
        msg = "[neighbors].stations must not repeat a station"
        raise ConfigError(msg)
    return NeighborsConfig(
        stations=stations,
        max_age_minutes=_positive_number(
            section.get("max_age_minutes", 90.0), "max_age_minutes", "neighbors"
        ),
        serve_surrogate=_strict_bool(
            section.get("serve_surrogate", False), "serve_surrogate", "neighbors"
        ),
    )


def _orographic_prior(raw: Mapping[str, Any]) -> OrographicPrior | None:
    precipitation = _section(raw, "precipitation")
    if "orographic_prior" not in precipitation:
        return None
    context = "precipitation.orographic_prior"
    section = _section(precipitation, "orographic_prior", context=context)
    scale = _finite_number(_require(section, "scale", context), "scale", context)
    minimum, maximum = OROGRAPHIC_SCALE_BOUNDS
    if not minimum <= scale <= maximum:
        raise ConfigError(f"[{context}].scale must be between {minimum} and {maximum}")
    effective = _require(section, "effective_at", context)
    try:
        instant = (
            datetime.fromisoformat(effective)
            if isinstance(effective, str)
            else effective
        )
    except (ValueError,) as exc:  # noqa: B013 -- project exception style
        raise ConfigError(
            f"[{context}].effective_at must be a timezone-aware ISO timestamp"
        ) from exc
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ConfigError(
            f"[{context}].effective_at must be a timezone-aware ISO timestamp"
        )
    return OrographicPrior(scale, instant.astimezone(UTC))


def _promotion_references(
    value: Any,
) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        msg = "[promotion.references] must be a table of string lists"
        raise ConfigError(msg)
    references: dict[str, tuple[str, ...]] = {}
    for variable, methods in value.items():
        parsed = _string_tuple(methods, str(variable), "promotion.references")
        if not parsed:
            msg = f"[promotion.references].{variable} must list at least one method id"
            raise ConfigError(msg)
        references[str(variable)] = parsed
    return MappingProxyType(references)


def _promotion(raw: Mapping[str, Any]) -> PromotionConfig:
    section = _section(raw, "promotion") if "promotion" in raw else {}
    rule = _choice(
        section.get("rule", "mcs"), ("mcs", "legacy", "seq_mcs"), "rule", "promotion"
    )
    return PromotionConfig(
        rule=rule,
        alpha=_open_fraction(section.get("alpha", 0.1), "alpha", "promotion"),
        live_gap_factor=_positive_number(
            section.get("live_gap_factor", 1.5), "live_gap_factor", "promotion"
        ),
        min_live_n=_positive_int(
            section.get("min_live_n", 24), "min_live_n", "promotion"
        ),
        report_gap_threshold=_positive_number(
            section.get("report_gap_threshold", 0.15),
            "report_gap_threshold",
            "promotion",
        ),
        mcs_bootstrap=_positive_int(
            section.get("mcs_bootstrap", 500), "mcs_bootstrap", "promotion"
        ),
        mcs_block_length=_nonnegative_int(
            section.get("mcs_block_length", 0), "mcs_block_length", "promotion"
        ),
        references=_promotion_references(section.get("references", {})),
    )


def _predict(raw: Mapping[str, Any], dataset_dir: Path) -> PredictConfig:
    section = _section(raw, "predict")
    return PredictConfig(
        selection=str(section.get("selection", "skill_per_slice")),
        history_path=Path(
            str(section.get("history_path", dataset_dir / "predict_history.parquet"))
        ),
        methods=MappingProxyType(
            _str_map(section.get("methods", {}), "methods", "predict")
        ),
        minutely_tau_hours=_positive_number(
            section.get("minutely_tau_hours", 3.0),
            "minutely_tau_hours",
            "predict",
        ),
        quantile_recalibration=_quantile_recalibration(
            section.get("quantile_recalibration", "none")
        ),
    )


def _valid_interval_expectation_key(key: str) -> bool:
    parts = key.split(".")
    return (
        len(parts) >= 3
        and parts[0] in Product
        and all(part and not any(char.isspace() for char in part) for part in parts)
    )


@dataclass(frozen=True, slots=True)
class _IntervalExpectationPath:
    parts: tuple[str, ...]
    key: str
    is_complete: bool
    is_table: bool
    is_empty_table: bool
    enabled: bool | None
    branched: bool
    series_prefix: str | None


@dataclass(frozen=True, slots=True)
class _IntervalExpectationRepairs:
    candidate: _IntervalExpectationPath | None
    empty_path: _IntervalExpectationPath | None
    paths_by_key: dict[str, list[_IntervalExpectationPath]]
    conflicts: dict[str, list[_IntervalExpectationPath]]
    replacement_blockers: dict[str, list[_IntervalExpectationPath]]
    invalid: list[_IntervalExpectationPath]


_IntervalPathStep = tuple[tuple[str, ...], Any, bool, str | None]


def _interval_expectation_children(
    parts: tuple[str, ...],
    children: dict[str, Any],
    *,
    branched: bool,
    series_prefix: str | None,
) -> Iterator[_IntervalPathStep]:
    branched = branched or len(children) > 1
    for child, value in reversed(children.items()):
        if not _valid_interval_expectation_key(child):
            yield (*parts, child), value, branched, series_prefix


def _interval_expectation_paths(
    section: Mapping[str, Any],
) -> Iterator[_IntervalExpectationPath]:
    pending: list[_IntervalPathStep] = [
        ((key,), value, False, None) for key, value in reversed(tuple(section.items()))
    ]
    while pending:
        parts, value, branched, series_prefix = pending.pop()
        key = ".".join(parts)
        is_complete = _valid_interval_expectation_key(key)
        is_table = isinstance(value, dict)
        is_empty_table = is_table and not value
        if is_complete or is_empty_table:
            yield _IntervalExpectationPath(
                parts,
                key,
                is_complete=is_complete,
                is_table=is_table,
                is_empty_table=is_empty_table,
                enabled=value if isinstance(value, bool) else None,
                branched=branched,
                series_prefix=series_prefix,
            )
        if isinstance(value, dict):
            pending.extend(
                _interval_expectation_children(
                    parts,
                    value,
                    branched=branched,
                    series_prefix=key
                    if series_prefix is None and is_complete
                    else series_prefix,
                )
            )


def _quote_interval_expectation_key(key: str) -> str:
    # TOML requires DEL to be escaped and uses scalar Unicode escapes.
    return json.dumps(key, ensure_ascii=False).replace("\x7f", r"\u007f")


def _toml_boolean(*, enabled: bool) -> str:
    return "true" if enabled else "false"


def _describe_interval_expectation_path(path: _IntervalExpectationPath) -> str:
    source = ".".join(_quote_interval_expectation_key(part) for part in path.parts)
    if path.is_table:
        kind = (
            "table occupying the quoted key"
            if len(path.parts) == 1 and not path.is_empty_table
            else "table"
        )
        return f"{source} ({kind})"
    if path.enabled is None:
        return f"{source} (non-Boolean value)"
    return f"{source} ({_toml_boolean(enabled=path.enabled)})"


def _interval_expectation_path_locations(paths: list[_IntervalExpectationPath]) -> str:
    sources = {path.parts[0] for path in paths}
    message = ""
    if len(sources) < len(paths):
        message += " Multiple paths within one table form this series key."
    if len(sources) > 1:
        message += " Paths in different entries form this key."
    return message


def _interval_expectation_literal_table(
    paths: list[_IntervalExpectationPath],
) -> _IntervalExpectationPath | None:
    return next(
        (
            path
            for path in paths
            if len(path.parts) == 1 and path.is_table and not path.is_empty_table
        ),
        None,
    )


def _interval_expectation_child_repair(quoted: str) -> str:
    return (
        f" Before assigning a Boolean to {quoted}, move any intended child overrides "
        "to their own quoted assignments and remove these table paths."
    )


def _interval_expectation_nonempty_tables(
    paths: list[_IntervalExpectationPath],
) -> list[_IntervalExpectationPath]:
    return [path for path in paths if path.is_table and not path.is_empty_table]


def _interval_expectation_table_path_advice(
    quoted: str,
    paths: list[_IntervalExpectationPath],
    *,
    label: str = "Other table paths",
) -> str:
    if tables := _interval_expectation_nonempty_tables(paths):
        entries = ", ".join(
            _describe_interval_expectation_path(path) for path in tables
        )
        return f" {label} at {quoted} are {entries}.{_interval_expectation_child_repair(quoted)}"
    return ""


def _interval_expectation_empty_conflict(
    key: str,
    empty_paths: list[_IntervalExpectationPath],
    paths: list[_IntervalExpectationPath],
) -> str:
    quoted = _quote_interval_expectation_key(key)
    message = (
        f"Multiple empty tables form the same series key {quoted}."
        if len(empty_paths) > 1
        else f"An empty table forms the series key {quoted}."
    )
    message += _interval_expectation_path_locations(empty_paths)
    entries = ", ".join(
        _describe_interval_expectation_path(path) for path in empty_paths
    )
    table_advice = _interval_expectation_table_path_advice(
        quoted, paths, label="Non-empty table paths"
    )
    return (
        f"{message} Empty paths are {entries}. Remove the listed empty paths.{table_advice} "
        f"If you intended to set {quoted}, add one quoted Boolean assignment after "
        "resolving the listed paths."
    )


def _interval_expectation_key_conflict(
    key: str, paths: list[_IntervalExpectationPath]
) -> str:
    quoted = _quote_interval_expectation_key(key)
    message = (
        f"A table path can form the same series key {quoted}."
        if any(path.is_table for path in paths)
        else f"Possible conflict for {quoted}."
    )
    locations = _interval_expectation_path_locations(paths)
    entries = ", ".join(_describe_interval_expectation_path(path) for path in paths)
    table_advice = (
        _interval_expectation_child_repair(quoted)
        if _interval_expectation_nonempty_tables(paths)
        else ""
    )
    return (
        f"{message}{locations} The entries are {entries}.{table_advice} If the entries "
        "target the same series, choose one Boolean value. If they target distinct "
        "series, keep a quoted Boolean assignment for each series."
    )


def _interval_expectation_conflicts(
    local_paths: list[_IntervalExpectationPath],
    by_key: Mapping[str, list[_IntervalExpectationPath]],
) -> dict[str, list[_IntervalExpectationPath]]:
    conflicts: dict[str, list[_IntervalExpectationPath]] = {}
    for full_key in dict.fromkeys(path.key for path in local_paths):
        matches = by_key[full_key]
        if len(matches) < 2:
            continue
        if all(path.is_table for path in matches):
            empty_paths = [path for path in matches if path.is_empty_table]
            occupied = _interval_expectation_literal_table(matches)
            if not empty_paths or (len(empty_paths) == 1 and occupied is None):
                continue
            matches = empty_paths
        conflicts[full_key] = matches
    return conflicts


def _interval_expectation_replacement_blockers(
    key: str,
    leaf: _IntervalExpectationPath | None,
    by_key: Mapping[str, list[_IntervalExpectationPath]],
    conflicts: Mapping[str, list[_IntervalExpectationPath]],
) -> dict[str, list[_IntervalExpectationPath]]:
    if leaf is None:
        return {}
    replacement_keys = [leaf.series_prefix]
    if leaf.is_empty_table and leaf.is_complete:
        replacement_keys.append(leaf.key)
    return {
        target: [
            path for path in by_key[target] if path.is_table and path.parts[0] != key
        ]
        for target in replacement_keys
        if target is not None and target not in conflicts
    }


def _interval_expectation_invalid_paths(
    key: str,
    paths: list[_IntervalExpectationPath],
    by_key: Mapping[str, list[_IntervalExpectationPath]],
    conflicts: Mapping[str, list[_IntervalExpectationPath]],
    blockers: Mapping[str, list[_IntervalExpectationPath]],
) -> list[_IntervalExpectationPath]:
    reviewed_tables = {
        path.parts
        for full_key in conflicts
        for path in _interval_expectation_nonempty_tables(by_key[full_key])
    }
    reviewed_tables.update(
        path.parts
        for matches in blockers.values()
        for path in _interval_expectation_nonempty_tables(matches)
    )
    affected_sources = {key}
    affected_sources.update(
        path.parts[0] for matches in conflicts.values() for path in matches
    )
    return [
        path
        for path in paths
        if not path.is_table
        and path.enabled is None
        and (
            path.parts[0] in affected_sources
            or any(
                path.parts[:depth] in reviewed_tables
                for depth in range(1, len(path.parts))
            )
        )
    ]


def _interval_expectation_repairs(
    key: str, section: Mapping[str, Any]
) -> _IntervalExpectationRepairs:
    paths = list(_interval_expectation_paths(section))
    local_paths: list[_IntervalExpectationPath] = []
    by_key: dict[str, list[_IntervalExpectationPath]] = {}
    for path in paths:
        if path.is_complete:
            by_key.setdefault(path.key, []).append(path)
        if path.parts[0] == key:
            local_paths.append(path)
    conflicts = _interval_expectation_conflicts(
        [path for path in local_paths if path.is_complete], by_key
    )

    leaves = [path for path in local_paths if not path.is_table or path.is_empty_table]
    leaf = leaves[0] if len(leaves) == 1 and not leaves[0].branched else None
    empty_path = leaf if leaf is not None and leaf.is_empty_table else None
    candidate = leaf if empty_path is None else None
    blockers = _interval_expectation_replacement_blockers(key, leaf, by_key, conflicts)
    invalid = _interval_expectation_invalid_paths(
        key, paths, by_key, conflicts, blockers
    )
    return _IntervalExpectationRepairs(
        candidate=candidate,
        empty_path=empty_path,
        paths_by_key=by_key,
        conflicts=conflicts,
        replacement_blockers=blockers,
        invalid=invalid,
    )


def _interval_expectation_conflict_advice(repairs: _IntervalExpectationRepairs) -> str:
    return " ".join(
        _interval_expectation_empty_conflict(key, paths, repairs.paths_by_key[key])
        if all(path.is_empty_table for path in paths)
        else _interval_expectation_key_conflict(key, paths)
        for key, paths in repairs.conflicts.items()
    )


def _interval_expectation_blocked_replacement(
    key: str, blockers: list[_IntervalExpectationPath]
) -> str:
    empty_entries = ", ".join(
        _describe_interval_expectation_path(path)
        for path in blockers
        if path.is_empty_table
    )
    empty_advice = f" Remove the empty paths {empty_entries}." if empty_entries else ""
    quoted = _quote_interval_expectation_key(key)
    table_advice = _interval_expectation_table_path_advice(quoted, blockers)
    return (
        f"{empty_advice}{table_advice} If you intended to set {quoted}, "
        "add one quoted Boolean assignment after resolving the listed paths."
    )


def _interval_expectation_prefix_advice(
    prefix: str, repairs: _IntervalExpectationRepairs
) -> str:
    if prefix in repairs.conflicts:
        return ""
    if blockers := repairs.replacement_blockers.get(prefix):
        return _interval_expectation_blocked_replacement(prefix, blockers)
    quoted = _quote_interval_expectation_key(prefix)
    return f" If you wrote a table for {quoted}, replace it with true or false."


def _interval_expectation_value_advice(
    invalid: list[_IntervalExpectationPath],
    conflicts: Mapping[str, list[_IntervalExpectationPath]],
) -> str:
    if not invalid:
        return ""
    unlisted = [
        _describe_interval_expectation_path(path)
        for path in invalid
        if path.key not in conflicts
    ]
    review = f" Review {', '.join(unlisted)}." if unlisted else ""
    return f"{review} Choose true or false for each non-Boolean override you intend to keep."


def _interval_expectation_cleanup_advice(repairs: _IntervalExpectationRepairs) -> str:
    empty_path = repairs.empty_path
    nested_empty = (
        empty_path is not None
        and len(empty_path.parts) > 1
        and empty_path.key not in repairs.conflicts
    )
    empty_conflict = any(
        all(path.is_empty_table for path in paths)
        for paths in repairs.conflicts.values()
    )
    empty_blocker = any(
        path.is_empty_table
        for paths in repairs.replacement_blockers.values()
        for path in paths
    )
    cleanup = (
        " Remove any enclosing tables that become empty."
        if nested_empty or empty_conflict or empty_blocker
        else ""
    )
    if repairs.conflicts:
        return f"{cleanup} Preserve the values of nonconflicting Boolean overrides."
    if cleanup:
        return f"{cleanup} Preserve sibling overrides."
    return ""


def _interval_expectation_empty_table_advice(
    path: _IntervalExpectationPath, blockers: list[_IntervalExpectationPath]
) -> str:
    remove = " Remove the empty table if you intended no override."
    nested = len(path.parts) > 1
    if nested:
        source = _describe_interval_expectation_path(path)
        remove = f" Remove the empty path {source}."
    if not path.is_complete:
        return (
            f"{remove} To set an override, use a complete quoted "
            "product.variable.method key and a true or false value."
        )
    quoted = _quote_interval_expectation_key(path.key)
    if nested:
        if blockers:
            return f"{remove}{_interval_expectation_blocked_replacement(path.key, blockers)}"
        return f"{remove} If you intended to set {quoted}, add one quoted Boolean assignment."
    if blockers:
        table_advice = _interval_expectation_table_path_advice(quoted, blockers)
        return (
            f"{remove}{table_advice} If you intended to set {quoted}, replace the empty "
            "table with true or false after resolving the listed paths."
        )
    return f"{remove} If you intended to set {quoted}, replace the table with true or false."


def _interval_expectation_empty_correction(
    repairs: _IntervalExpectationRepairs,
) -> str | None:
    path = repairs.empty_path
    if path is None or path.key in repairs.conflicts:
        return None
    diagnostics = _interval_expectation_conflict_advice(repairs)
    correction = _interval_expectation_empty_table_advice(
        path, repairs.replacement_blockers.get(path.key, [])
    )
    return f" {diagnostics}{correction}" if diagnostics else correction


def _interval_expectation_table_error(
    key: str,
    table: Mapping[str, Any],
    section: Mapping[str, Any],
    context: str,
    key_error: str | None,
) -> ConfigError:
    if key_error is None:
        msg = f"[{context}].{key} has a table value"
    else:
        msg = f"{key_error}. Found a table"
    if table:
        keys = ", ".join(repr(child) for child in table)
        msg += f" with nested keys {keys}"
    msg += "."

    placement = (
        f"Put the corrected entries under [{context}]. "
        "If adding that header, move any other interval overrides into it too."
    )
    repairs = _interval_expectation_repairs(key, section)
    closing_advice = _interval_expectation_cleanup_advice(repairs)
    closing_advice += _interval_expectation_value_advice(
        repairs.invalid, repairs.conflicts
    )
    empty_path = repairs.empty_path
    candidate = repairs.candidate
    leaf = empty_path or candidate
    prefix_advice = ""
    if leaf is not None and (prefix := leaf.series_prefix) is not None:
        prefix_advice = _interval_expectation_prefix_advice(prefix, repairs)
    if (correction := _interval_expectation_empty_correction(repairs)) is not None:
        return ConfigError(
            f"{msg}{correction}{prefix_advice}{closing_advice} {placement}"
        )

    remove = "Remove the malformed entry or nested subtable after preserving the intended overrides."
    quote_each = (
        "For each override you intend to keep, quote the full series key in the form "
        '"product.variable.method" and use a Boolean value.'
    )
    if repairs.conflicts:
        diagnostics = _interval_expectation_conflict_advice(repairs)
        leaf_advice = (
            _interval_expectation_leaf_advice(candidate)
            if candidate is not None and candidate.key not in repairs.conflicts
            else quote_each
        )
        return ConfigError(
            f"{msg} {diagnostics} {leaf_advice}{prefix_advice}{closing_advice} {remove} {placement}"
        )
    if candidate is None:
        return ConfigError(f"{msg} {quote_each}{closing_advice} {remove} {placement}")

    if candidate.enabled is None or candidate.series_prefix is not None:
        leaf_advice = _interval_expectation_leaf_advice(candidate)
        return ConfigError(
            f"{msg} {leaf_advice}{prefix_advice}{closing_advice} {remove} {placement}"
        )
    quoted = _quote_interval_expectation_key(candidate.key)
    boolean = _toml_boolean(enabled=candidate.enabled)
    return ConfigError(
        f"{msg} If TOML split the key, use the quoted assignment below. "
        "If you wrote a table explicitly, use a quoted product.variable.method key "
        f"with a true or false value. {remove} {placement}\n{quoted} = {boolean}"
    )


def _interval_expectation_leaf_advice(path: _IntervalExpectationPath) -> str:
    quoted = _quote_interval_expectation_key(path.key)
    if path.enabled is None and path.series_prefix is None:
        return f"To keep this override, write {quoted} with a Boolean value."
    value = (
        "choose a Boolean value"
        if path.enabled is None
        else f"keep the value {_toml_boolean(enabled=path.enabled)}"
    )
    return f"If TOML split the key, quote {quoted} and {value}."


def _interval_expectations(raw: Mapping[str, Any]) -> Mapping[str, bool]:
    context = "dashboard.interval_expectations"
    section = _section(
        _section(raw, "dashboard"), "interval_expectations", context=context
    )
    expectations: dict[str, bool] = {}
    for key, value in section.items():
        key_error = None
        if not _valid_interval_expectation_key(key):
            key_error = f"[{context}] key {key!r} must be product.variable.method"
        match value:
            case dict() as table:
                raise _interval_expectation_table_error(
                    key, table, section, context, key_error
                )
            case _ if key_error is not None:
                raise ConfigError(key_error)
        expectations[key] = _strict_bool(value, key, context)
    return MappingProxyType(expectations)


def _valid_git_branch(branch: str) -> bool:
    """Check a literal branch name without expanding Git checkout history."""
    return (
        branch != "HEAD"
        and not branch.startswith("-")
        and not branch.endswith(".")
        and ".." not in branch
        and "@{" not in branch
        and not re.search(r"[\x00-\x20\x7f~^:?*\[\\]", branch)
        and all(
            part and not part.startswith(".") and not part.endswith(".lock")
            for part in branch.split("/")
        )
    )


def publication_archive_config(
    raw: Mapping[str, Any],
) -> PublicationArchiveConfig | None:
    reports = _section(raw, "reports")
    if "publication" not in reports:
        return None
    section = _section(reports, "publication", context="reports.publication")
    archive_dir, remote, branch = (
        section.get(key) for key in ("archive_dir", "remote", "branch")
    )
    if not isinstance(archive_dir, str) or not Path(archive_dir).is_absolute():
        raise ConfigError("[reports.publication] archive_dir must be an absolute path")
    if not isinstance(remote, str) or not remote.strip() or remote != remote.strip():
        raise ConfigError("[reports.publication] remote must be a nonempty Git URL")
    if not isinstance(branch, str) or not _valid_git_branch(branch):
        raise ConfigError("[reports.publication] branch must be a Git branch name")
    return PublicationArchiveConfig(Path(archive_dir), remote, branch)


def load_config(path: Path) -> Config:
    """Load and validate a config file; raises :class:`ConfigError` on problems."""
    try:
        raw: Mapping[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"cannot load config {path}: {exc}"
        raise ConfigError(msg) from exc
    dataset = dataset_config(raw)
    station = _station(raw)
    return Config(
        station=station,
        forecasts=_forecasts(raw, station),
        dataset=dataset,
        qc=_qc(raw),
        provider_qc=_provider_qc(raw),
        backfill=_backfill(raw),
        ensembles=_ensembles(raw),
        backtest=_backtest(raw),
        predict=_predict(raw, dataset.dir),
        promotion=_promotion(raw),
        truth_qc=_truth_qc(raw),
        reports_dir=Path(str(_section(raw, "reports").get("dir", "reports"))),
        artifacts_dir=Path(str(_section(raw, "artifacts").get("dir", "artifacts"))),
        neighbors=_neighbors(raw),
        orographic_prior=_orographic_prior(raw),
        interval_expectations=_interval_expectations(raw),
        publication_archive=publication_archive_config(raw),
    )
