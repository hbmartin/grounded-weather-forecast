"""Whether a served forecast carries its approvals, slice by slice.

``verify-attribution`` reads this. The top-level ``release_ids`` of a
document is the union over its points, so one attributed point made it
non-empty while whole products served unattributed. This joins each served
value to the newest approval through the lead buckets serving uses
(``leads``). In an approved slice, a value without the slice's release
passes only when a named override stood in for that release and its
``replaced_release_ids`` says so, or when a pin the config sets chose it;
elsewhere a named override is enough. The history check wants one numbered
revision of the issue holding exactly the document's rows, by this build,
and the issue's archive holding the document itself, which alone keeps its
override provenance, as the very text that revision recorded.
"""

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple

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
from grounded_weather_forecast.serve.approvals import (
    ApprovalEvent,
    read_approval_snapshot,
)
from grounded_weather_forecast.serve.history import (
    ForecastArchiveError,
    forecast_to_rows,
    load_archived_document,
    load_history,
    recorded_before_revisions,
    recorded_revisions,
)
from grounded_weather_forecast.serve.history_repairs import document_digest
from grounded_weather_forecast.serve.predict import DAILY_HORIZON_DAYS
from grounded_weather_forecast.serve.rainfall import (
    ACCUMULATION_FLOOR,
    HOURLY_FALLBACK,
    HOURLY_SUM,
    MINUTELY_FLOOR,
    OBSERVED_OCCURRENCE,
    ORIGINAL_SELECTION,
    PROBABILITY_FLOOR,
)
from grounded_weather_forecast.serve.schema import Forecast
from grounded_weather_forecast.serve.selection import _pins, _selections_from_release

type SliceKey = tuple[str, str, str]


class ApprovedSlices(NamedTuple):
    """The newest approval, its servable slices, and what is wrong with it."""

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
# Minute paths that stand in for a minutely plan (``predict._skipped_plan``):
# the hourly path was already anchored, or no observation was fresh enough.
_MINUTELY_PATHS = frozenset({"anchored_hourly_blend", "minutely_interp"})
# Reasons of values a config pin chose through a fallback, a cold start or a
# skipped minutely plan; each names the pinned method.
_PINNED_METHOD = re.compile(
    r"(?:degraded fallback|degraded cold start): (?P<method>\S+) \(pinned\)"
    r"|pinned minutely plan (?P<plan>\S+) "
)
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
    replaced_release_id: str | None = None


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
    """Whether this build recorded the document for its issue, and archived it.

    Counting the issue's rows and their builds passed a history holding a
    few of the document's rows, or another document's (2026-12-17 review);
    matching each row on its own passed rows of two revisions that together
    looked like a document neither served (2026-12-18 review). ``revision``
    is the numbered revision holding exactly the document's rows, all by
    ``expected_build``; other revisions of the issue may sit beside it.
    ``legacy`` says the rows were found only among rows written before
    revisions were numbered, which cannot say who served them. ``archive``
    is what is wrong with the issue's archive, which alone keeps the
    document's override provenance (``replaced_release_ids``).
    ``recorded_digest`` is the document digest ``revision`` recorded, and
    ``archived_digest`` the archive's: a reissue that added no rows could
    replace the archive with another build's text, which this build's
    revision then vouched for (2026-12-18 review).
    """

    issued_at: datetime
    rows: int
    builds: tuple[str | None, ...]
    expected_build: str
    document_rows: int = 0
    revision: int | None = None
    legacy: bool = False
    archive: str | None = None
    recorded_digest: str | None = None
    archived_digest: str | None = None

    @property
    def problem(self) -> str | None:
        issue = self.issued_at.isoformat()
        if self.rows == 0:
            return f"no history rows for {issue}"
        if self.revision is None and self.legacy:
            return (
                f"the document's rows for {issue} are recorded only in rows"
                " written before revisions were numbered"
            )
        if self.revision is None:
            return (
                f"no revision of {issue} by {self.expected_build} holds exactly"
                f" the document's {self.document_rows} rows"
            )
        if self.archive is not None:
            return self.archive
        if self.recorded_digest is None:
            return f"revision {self.revision} of {issue} records no document digest"
        if self.recorded_digest != self.archived_digest:
            return (
                f"the archive for {issue} holds a document that no revision by"
                f" {self.expected_build} recorded"
            )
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
    honour shows up as its slices serving something else. What the ledger
    cannot vouch for is returned as issues: entries it could not read; a
    newest approval event whose release is missing, unreadable or not the
    record serving would use; selections that do not parse. Each left the
    check comparing against an older or partial approval, and passing
    (2026-12-17 reviews).
    """
    snapshot = read_approval_snapshot(config.artifacts_dir / "releases")
    issues = [issue.diagnostic() for issue in snapshot.diagnostics]
    records = snapshot.records()
    newest = max(snapshot.events, key=_event_order, default=None)
    if newest is not None and (
        not records or records[0].approval_id != newest.approval_id
    ):
        issues.append(
            f"newest approval {newest.approval_id} (#{newest.sequence}) names"
            f" release {newest.release_id}, which the ledger cannot supply"
        )
    if not records:
        return ApprovedSlices(None, {}, tuple(issues))
    release = records[0].release
    release_id = str(release["release_id"])
    selections = _selections_from_release(release) or {}
    raw = release.get("selections")
    count = len(raw) if isinstance(raw, dict) else 0
    if not selections:
        issues.append(f"release {release_id} has no readable selections")
    elif len(selections) < count:
        issues.append(
            f"release {release_id}: {count - len(selections)} of {count}"
            " selections cannot be read"
        )
    slices = {
        key: choice.release_id or release_id
        for key, choice in selections.items()
        if servable(key, choice.method_id)
    }
    return ApprovedSlices(release_id, slices, tuple(issues))


def served_pins(config: Config) -> dict[tuple[str, str], str]:
    """The method of each ``(product, variable)`` pin serving honours."""
    return dict(_pins(config))


def _event_order(event: ApprovalEvent) -> tuple[int, str]:
    return event.sequence, event.approval_id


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
    replaced: Mapping[str, str] = getattr(point, "replaced_release_ids", {})
    for variable, value in values.items():
        if value is not None:
            yield ServedValue(
                (product, variable, bucket),
                methods.get(variable, "unknown"),
                releases.get(variable),
                reasons.get(variable, ""),
                replaced.get(variable),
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


def _pinned_method(reason: str, method: str) -> str | None:
    """The method a pin chose, as ``reason`` names it; ``method`` is the
    value's own, which ``pinned in config`` leaves unnamed."""
    if reason == _PIN_REASON:
        return method
    if (found := _PINNED_METHOD.search(reason)) is not None:
        return found["method"] or found["plan"]
    return None


def _pin(value: ServedValue) -> tuple[str, bool] | None:
    """The method a pin chose for the value, and whether the value's own
    reason says so rather than the selection an override replaced.

    A safeguard or reconciliation keeps the selection it overrode after
    ``ORIGINAL_SELECTION`` as ``method: reason``; reading only the outer
    reason failed a pinned daily rain amount the observed-rain floor had
    raised (2026-12-18 review), and keeping only the pin's reason let a
    pin changed since pass (2026-12-18 review).
    """
    own = value.reason.partition(ORIGINAL_SELECTION)[0]
    if (method := _pinned_method(own, value.method)) is not None:
        return method, True
    if ORIGINAL_SELECTION not in value.reason:
        return None
    original = value.reason.rpartition(ORIGINAL_SELECTION)[2]
    chosen, separator, reason = original.partition(": ")
    if separator and (method := _pinned_method(reason, chosen)) is not None:
        return method, False
    return None


type Account = tuple[Literal["attributed", "override", "unexplained"], str]


def _account(value: ServedValue, approved: str | None, *, pin: str | None) -> Account:
    """How one value relates to its slice's approval, and under what label.

    In an approved slice an override counts only when it is one serving
    names and it names the release it replaced, or the config's pin ``pin``
    chose the value: the row fallback and the rainfall safeguard are also
    what serves a slice whose approval was lost, so a reason alone hid that
    loss (2026-12-17 review), a replaced release alone let any method
    through (2026-12-18 review), and a pin's presence alone let a document
    served under another pin through (2026-12-18 review).
    """
    override = _override(value)
    label = override or value.method
    if approved is not None and value.release_id == approved:
        return "attributed", label
    if value.release_id is not None:
        return "unexplained", f"release {value.release_id}"
    if approved is None or (
        override not in {None, "pin"} and value.replaced_release_id == approved
    ):
        return "override", label
    if (chosen := _pin(value)) is not None:
        method, own = chosen
        if method == pin:
            return "override", "pin" if own else label
        return "unexplained", f"{label}: pinned {method}, config pins {pin or 'none'}"
    if value.replaced_release_id is not None:
        return "unexplained", f"{label} replacing release {value.replaced_release_id}"
    return "unexplained", f"{label}: {value.reason or 'no reason'}"


def _attribute(
    key: SliceKey,
    approved: str | None,
    values: list[ServedValue],
    *,
    pin: str | None = None,
) -> SliceAttribution:
    """Count a slice's values by how they relate to its approval (``_account``)."""
    attributed = 0
    overrides: Counter[str] = Counter()
    unexplained: Counter[str] = Counter()
    for value in values:
        match _account(value, approved, pin=pin):
            case ("attributed", _):
                attributed += 1
            case ("override", label):
                overrides[label] += 1
            case (_, label):
                unexplained[label] += 1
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
    pins: Mapping[tuple[str, str], str] | None = None,
) -> AttributionReport:
    """Every approved slice, served or not, then every other served slice.

    ``pins`` maps each ``(product, variable)`` the config pins to its
    method; only a value that method's pin chose is explained by a pin.
    """
    pins = pins or {}
    served: dict[SliceKey, list[ServedValue]] = {}
    for value in served_values(forecast):
        served.setdefault(value.key, []).append(value)
    keys = sorted(approved.keys() | served.keys())
    return AttributionReport(
        release_id,
        tuple(
            _attribute(
                key,
                approved.get(key),
                served.get(key, []),
                pin=pins.get(key[:2]),
            )
            for key in keys
        ),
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
        held = (
            "no revision holds the document"
            if history.revision is None
            else f"revision {history.revision} holds the document"
        )
        lines.append(
            f"history {history.issued_at.isoformat()}: {history.rows} rows,"
            f" served by {builds}; {held} as served by {history.expected_build};"
            f" archive {history.archive or 'holds the document'}"
        )
    return lines


def history_attribution(
    path: Path, forecast: Forecast, expected_build: str
) -> HistoryAttribution:
    """Whether ``expected_build`` recorded the document as one revision, and
    the issue's archive holds it, as the text that revision recorded."""
    issued_at = datetime.fromisoformat(forecast.issued_at).astimezone(UTC)
    rows = load_history(path).filter(pl.col("issued_at") == issued_at)
    builds = tuple(sorted(set(rows["serving_build"].to_list()), key=str))
    problem, archived = _archive_check(path, forecast, issued_at)
    revisions = recorded_revisions(rows, forecast, expected_build)
    # The revision that recorded the archived text, else the newest.
    chosen = next(
        (found for found in revisions if found.document_sha256 == archived),
        revisions[-1] if revisions else None,
    )
    return HistoryAttribution(
        issued_at,
        rows.height,
        builds,
        expected_build,
        forecast_to_rows(forecast).height,
        None if chosen is None else chosen.revision,
        recorded_before_revisions(rows, forecast),
        problem,
        None if chosen is None else chosen.document_sha256,
        archived,
    )


def _archive_check(
    path: Path, forecast: Forecast, issued_at: datetime
) -> tuple[str | None, str | None]:
    """What keeps the issue's archive from showing this document was served,
    and the digest of the archived text, both from one read: read twice, a
    publish in between let the digest match one document and the
    comparison another (2026-12-18 review)."""
    issue = issued_at.isoformat()
    try:
        archived = load_archived_document(path, forecast.issued_at)
    except (ForecastArchiveError,) as error:  # noqa: B013 -- reported, not raised
        return f"the archive for {issue} cannot be used: {error}", None
    if archived is None:
        return f"no archive for {issue}", None
    digest = document_digest(archived.text)
    if archived.forecast != forecast:
        return f"the archive for {issue} holds a different document", digest
    return None, digest
