"""The emitted forecast document: typed, versioned, JSON-serializable."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

SCHEMA_VERSION = 6


@dataclass(frozen=True, slots=True)
class MinutelyPoint:
    valid_time: str
    minutes_ahead: int
    temp_c: float | None = None
    humidity_pct: float | None = None
    dew_point_c: float | None = None
    wind_speed_ms: float | None = None
    precip_intensity_mmh: float | None = None
    pop: float | None = None
    methods: dict[str, str] = field(default_factory=dict)
    quantiles: dict[str, dict[str, float]] = field(default_factory=dict)
    release_ids: dict[str, str] = field(default_factory=dict)
    selection_reasons: dict[str, str] = field(default_factory=dict)
    truth_semantics: dict[str, str] = field(default_factory=dict)
    replaced_release_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HourlyPoint:
    valid_time: str
    lead_hours: float
    lead_bucket: str | None = None
    values: dict[str, float | None] = field(default_factory=dict)
    methods: dict[str, str] = field(default_factory=dict)
    quantiles: dict[str, dict[str, float]] = field(default_factory=dict)
    # Residual-dressing provenance per variable; absent keys mean the
    # quantiles (if any) came from the method itself.
    quantiles_source: dict[str, str] = field(default_factory=dict)
    selection_reasons: dict[str, str] = field(default_factory=dict)
    # Which release chose each variable's method, so a scored row can be
    # attributed to the promotion that actually served it.
    release_ids: dict[str, str] = field(default_factory=dict)
    truth_semantics: dict[str, str] = field(default_factory=dict)
    # The approved release a named override stood in for, per variable: a
    # row fallback, the rainfall safeguard or reconciliation, a skipped
    # minutely plan. Omitted from the JSON when empty.
    replaced_release_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DailyPoint:
    date_local: str
    lead_days: int
    values: dict[str, float | None] = field(default_factory=dict)
    methods: dict[str, str] = field(default_factory=dict)
    quantiles: dict[str, dict[str, float]] = field(default_factory=dict)
    quantiles_source: dict[str, str] = field(default_factory=dict)
    selection_reasons: dict[str, str] = field(default_factory=dict)
    release_ids: dict[str, str] = field(default_factory=dict)
    truth_semantics: dict[str, str] = field(default_factory=dict)
    replaced_release_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Forecast:
    schema_version: int
    issued_at: str
    latitude: float
    longitude: float
    dataset_fingerprint: str
    sources: list[str]
    observation_at: str | None
    minutely: list[MinutelyPoint]
    hourly: list[HourlyPoint]
    daily: list[DailyPoint]
    timezone: str = "UTC"
    status: str = "ready"
    status_reason: str | None = None
    release_ids: list[str] = field(default_factory=list)
    # "neighbor:<station,...>" when a calibrated neighbour stood in for a
    # silent station (ADR 0006). Omitted from the JSON when None, so a
    # station-anchored document is byte-identical to schema 6 before it.
    observation_source: str | None = None

    def to_json(self, indent: int | None = 2) -> str:
        payload = asdict(self)
        if payload["observation_source"] is None:
            del payload["observation_source"]
        # Optional, like observation_source: a document with no override
        # provenance stays byte-identical to one written before it existed.
        for product in ("minutely", "hourly", "daily"):
            for point in payload[product]:
                if not point["replaced_release_ids"]:
                    del point["replaced_release_ids"]
        return json.dumps(payload, indent=indent, default=_encode, allow_nan=False)

    @classmethod
    def from_json(cls, payload: str) -> "Forecast":
        """Load the versioned document, accepting schema-1 optional omissions."""
        raw = json.loads(payload)
        return cls(
            schema_version=int(raw["schema_version"]),
            issued_at=str(raw["issued_at"]),
            latitude=float(raw["latitude"]),
            longitude=float(raw["longitude"]),
            dataset_fingerprint=str(raw["dataset_fingerprint"]),
            sources=[str(source) for source in raw["sources"]],
            observation_at=raw.get("observation_at"),
            minutely=[MinutelyPoint(**point) for point in raw.get("minutely", [])],
            hourly=[HourlyPoint(**point) for point in raw.get("hourly", [])],
            daily=[DailyPoint(**point) for point in raw.get("daily", [])],
            timezone=str(raw.get("timezone", "UTC")),
            status=str(raw.get("status", "ready")),
            status_reason=raw.get("status_reason"),
            release_ids=[str(value) for value in raw.get("release_ids", [])],
            observation_source=(
                str(source)
                if (source := raw.get("observation_source")) is not None
                else None
            ),
        )


def _encode(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    msg = f"cannot serialize {type(value).__name__}"
    raise TypeError(msg)
