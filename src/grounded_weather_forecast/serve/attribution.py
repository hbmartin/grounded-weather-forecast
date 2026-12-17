"""Whether a served forecast carries its approvals, slice by slice.

``verify-attribution`` reads this. The top-level ``release_ids`` of a
document is the union over its points, so one attributed point made it
non-empty while whole products served unattributed. This joins each served
value to the newest approval through the lead buckets serving uses
(``leads``), and accounts for every value that does not carry its slice's
release by a named override.
"""

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.leads import (
    DAILY_BUCKETS,
    HOURLY_BUCKETS,
    HOURLY_HORIZON_HOURS,
    daily_bucket,
    hourly_bucket,
    minutely_bucket,
)
from grounded_weather_forecast.serve.approvals import read_approval_snapshot
from grounded_weather_forecast.serve.history import load_history
from grounded_weather_forecast.serve.predict import DAILY_HORIZON_DAYS
from grounded_weather_forecast.serve.rainfall import (
    ACCUMULATION_FLOOR,
    HOURLY_FALLBACK,
    HOURLY_SUM,
    MINUTELY_FLOOR,
    OBSERVED_OCCURRENCE,
    PROBABILITY_FLOOR,
)
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.serve.selection import _selections_from_release

type SliceKey = tuple[str, str, str]


class ApprovedSlices(NamedTuple):
    """The newest readable approval, its servable slices, and ledger faults."""

    release_id: str | None
    slices: dict[SliceKey, str]
    issues: tuple[str, ...] = ()


# Values reconciliation sets after selection; each drops the release it
# replaced (``rainfall._set_rain``), so their points carry none.
RAINFALL_OVERRIDES = frozenset(
    {
        HOURLY_SUM,
        ACCUMULATION_FLOOR,
        PROBABILITY_FLOOR,
        OBSERVED_OCCURRENCE,
        MINUTELY_FLOOR,
        HOURLY_FALLBACK,
    }
)
_PIN_REASON = "pinned in config"
_SAFEGUARD_PREFIX = "rainfall fallback:"
# ``predict._fallback_selection``: the approved method gave no value for one
# row. A slice that lost its approval says "no backtest evidence" instead.
_ROW_FALLBACK_PREFIX = "degraded fallback:"
# A minutely plan that did not apply (``predict._minutely_construction``): the
# hourly path was already anchored, or no observation was fresh enough.
_MINUTELY_PATHS = frozenset({"anchored_hourly_blend", "minutely_interp"})
_MINUTELY_FIELDS = (
    "temp_c",
    "humidity_pct",
    "dew_point_c",
    "wind_speed_ms",
    "precip_intensity_mmh",
    "pop",
)
_HOURLY_START = {bucket.label: bucket.lo for bucket in HOURLY_BUCKETS}
_DAILY_START = {bucket.label: bucket.lo for bucket in DAILY_BUCKETS}


@dataclass(frozen=True, slots=True)
class ServedValue:
    """One non-null value of a served document and how it was produced."""

    key: SliceKey
    method: str
    release_id: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class SliceAttribution:
    """A slice's served values: attributed, overridden by name, or neither."""

    key: SliceKey
    approved: str | None
    served: int
    attributed: int
    overrides: tuple[tuple[str, int], ...]
    unexplained: tuple[tuple[str, int], ...]

    @property
    def problem(self) -> str | None:
        if self.approved is not None and self.served == 0:
            return "approved but not served"
        if self.unexplained:
            listed = ", ".join(
                f"{label} ({count})" for label, count in self.unexplained
            )
            if self.approved is None:
                return f"carries a release the newest approval lacks: {listed}"
            return f"served without its approval: {listed}"
        return None


@dataclass(frozen=True, slots=True)
class HistoryAttribution:
    """The history rows the document's issue appended, and their builds."""

    issued_at: datetime
    rows: int
    builds: tuple[str | None, ...]
    expected_build: str

    @property
    def problem(self) -> str | None:
        if self.rows == 0:
            return f"no history rows for {self.issued_at.isoformat()}"
        if self.builds != (self.expected_build,):
            shown = ", ".join(str(build) for build in self.builds)
            return f"history rows served by {shown}, not {self.expected_build}"
        return None


@dataclass(frozen=True, slots=True)
class AttributionReport:
    release_id: str | None
    slices: tuple[SliceAttribution, ...]
    history: HistoryAttribution | None = None
    approval_issues: tuple[str, ...] = ()

    @property
    def problems(self) -> tuple[str, ...]:
        found = [f"approval ledger: {issue}" for issue in self.approval_issues]
        if self.release_id is None:
            found.append("no approved release")
        found += [
            f"{'.'.join(item.key)}: {problem}"
            for item in self.slices
            if (problem := item.problem) is not None
        ]
        if self.history is not None and (problem := self.history.problem):
            found.append(problem)
        return tuple(found)


def servable(key: SliceKey, method_id: str) -> bool:
    """Whether serving can emit an approval for this slice.

    Hourly serves leads below ``HOURLY_HORIZON_HOURS`` and daily below
    ``DAILY_HORIZON_DAYS``; approvals beyond them are scored but never
    served. Minutely serves only a ``minutely_*`` construction
    (``predict._minutely_plans``); any other approved method leaves the
    anchored hourly path in place.
    """
    product, _, bucket = key
    match product:
        case "hourly":
            return (
                _HOURLY_START.get(bucket, HOURLY_HORIZON_HOURS) < HOURLY_HORIZON_HOURS
            )
        case "daily":
            return _DAILY_START.get(bucket, DAILY_HORIZON_DAYS) < DAILY_HORIZON_DAYS
        case "minutely":
            return method_id.startswith("minutely_")
        case _:
            return False


def approved_slices(config: Config) -> ApprovedSlices:
    """The newest approval's release ID, and its servable slices' release IDs.

    Compatibility is not filtered here: an approval the candidate cannot
    honour shows up as its slices serving something else. Ledger entries
    that could not be read are returned as issues: the snapshot leaves them
    out of its records, so the newest approval may be among them, and the
    check passed against an older one (2026-12-17 review).
    """
    snapshot = read_approval_snapshot(config.artifacts_dir / "releases")
    issues = tuple(issue.diagnostic() for issue in snapshot.diagnostics)
    if not (records := snapshot.records()):
        return ApprovedSlices(None, {}, issues)
    release = records[0].release
    release_id = str(release["release_id"])
    selections = _selections_from_release(release) or {}
    slices = {
        key: choice.release_id or release_id
        for key, choice in selections.items()
        if servable(key, choice.method_id)
    }
    return ApprovedSlices(release_id, slices, issues)


def served_values(forecast: Forecast) -> Iterator[ServedValue]:
    """Every non-null value, in the slice the canonical lead buckets give it."""
    for hour in forecast.hourly:
        yield from _point_values(
            "hourly", hourly_bucket(hour.lead_hours), hour.values, hour
        )
    for day in forecast.daily:
        yield from _point_values("daily", daily_bucket(day.lead_days), day.values, day)
    for minute in forecast.minutely:
        values = {name: getattr(minute, name) for name in _MINUTELY_FIELDS}
        yield from _point_values(
            "minutely", minutely_bucket(minute.minutes_ahead / 60.0), values, minute
        )


def _point_values(
    product: str,
    bucket: str | None,
    values: Mapping[str, float | None],
    point: object,
) -> Iterator[ServedValue]:
    if bucket is None:
        return
    methods: Mapping[str, str] = getattr(point, "methods", {})
    releases: Mapping[str, str] = getattr(point, "release_ids", {})
    reasons: Mapping[str, str] = getattr(point, "selection_reasons", {})
    for variable, value in values.items():
        if value is not None:
            yield ServedValue(
                (product, variable, bucket),
                methods.get(variable, "unknown"),
                releases.get(variable),
                reasons.get(variable, ""),
            )


def _override(value: ServedValue) -> str | None:
    """The named override that explains a value without its release."""
    if value.method in RAINFALL_OVERRIDES:
        return value.method
    if value.reason.startswith(_SAFEGUARD_PREFIX):
        return "rainfall safeguard"
    if value.reason.startswith(_ROW_FALLBACK_PREFIX):
        return "row fallback"
    if value.reason == _PIN_REASON:
        return "pin"
    if value.key[0] == "minutely" and value.method in _MINUTELY_PATHS:
        return value.method
    return None


def _attribute(
    key: SliceKey, approved: str | None, values: list[ServedValue]
) -> SliceAttribution:
    attributed = 0
    overrides: Counter[str] = Counter()
    unexplained: Counter[str] = Counter()
    for value in values:
        if approved is not None and value.release_id == approved:
            attributed += 1
        elif value.release_id is not None:
            unexplained[f"release {value.release_id}"] += 1
        elif (override := _override(value)) is not None:
            overrides[override] += 1
        elif approved is None:
            overrides[value.method] += 1
        else:
            unexplained[f"{value.method}: {value.reason or 'no reason'}"] += 1
    return SliceAttribution(
        key,
        approved,
        len(values),
        attributed,
        tuple(sorted(overrides.items())),
        tuple(sorted(unexplained.items())),
    )


def attribution_report(
    forecast: Forecast,
    release_id: str | None,
    approved: Mapping[SliceKey, str],
    history: HistoryAttribution | None = None,
    *,
    approval_issues: tuple[str, ...] = (),
) -> AttributionReport:
    """Every approved slice, served or not, then every other served slice."""
    served: dict[SliceKey, list[ServedValue]] = {}
    for value in served_values(forecast):
        served.setdefault(value.key, []).append(value)
    keys = sorted(approved.keys() | served.keys())
    return AttributionReport(
        release_id,
        tuple(_attribute(key, approved.get(key), served.get(key, [])) for key in keys),
        history,
        approval_issues,
    )


def report_lines(report: AttributionReport) -> list[str]:
    """One line per slice, then the history check, for the operator."""
    width = max((len(".".join(item.key)) for item in report.slices), default=0)
    approved = sum(item.approved is not None for item in report.slices)
    lines = [f"approval {report.release_id or 'none'}: {approved} servable slices"]
    for item in report.slices:
        shown = ", ".join(
            f"{label} {count}" for label, count in (*item.overrides, *item.unexplained)
        )
        lines.append(
            f"{'.'.join(item.key):<{width}}  "
            f"{'approved' if item.approved else 'unapproved':<10}  "
            f"served {item.served:>4}  attributed {item.attributed:>4}  "
            f"{'PROBLEM' if item.problem else 'ok':<7}  {shown}".rstrip()
        )
    if (history := report.history) is not None:
        builds = ", ".join(str(build) for build in history.builds) or "none"
        lines.append(
            f"history {history.issued_at.isoformat()}: {history.rows} rows,"
            f" served by {builds} (expected {history.expected_build})"
        )
    return lines


def history_attribution(
    path: Path, forecast: Forecast, expected_build: str
) -> HistoryAttribution:
    """The rows recorded for the document's issue, and the builds that served them."""
    issued_at = datetime.fromisoformat(forecast.issued_at).astimezone(UTC)
    rows = load_history(path).filter(pl.col("issued_at") == issued_at)
    builds = tuple(sorted(set(rows["serving_build"].to_list()), key=str))
    return HistoryAttribution(issued_at, rows.height, builds, expected_build)
