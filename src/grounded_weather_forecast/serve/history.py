"""Archive of everything this system has itself emitted.

Every served forecast is appended here so it can later be scored against the
truth that arrives afterwards. Backtest skill is an estimate of live skill; the
history is what turns that estimate into a measurement, and it is the only way
to catch a live path that has quietly diverged from the backtested one.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast
from zoneinfo import ZoneInfo

import polars as pl

from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.serve.schema import DailyPoint, Forecast, HourlyPoint
from grounded_weather_forecast.storage import (
    atomic_write_parquet,
    atomic_write_text,
    locked_path,
    read_regular_bytes,
    regular_signature,
)
from grounded_weather_forecast.timeutil import local_day_start_utc

if TYPE_CHECKING:
    from grounded_weather_forecast.serve.schema import MinutelyPoint

HISTORY_SCHEMA: pl.Schema = pl.Schema(
    {
        "issued_at": pl.Datetime("us", "UTC"),
        "product": pl.String(),
        "variable": pl.String(),
        "valid_time": pl.Datetime("us", "UTC"),
        "valid_date": pl.Date(),
        "lead_hours": pl.Float64(),
        "method_id": pl.String(),
        "y_pred": pl.Float64(),
        "dataset_fingerprint": pl.String(),
        "release_id": pl.String(),
        "selection_reason": pl.String(),
        "truth_semantics": pl.String(),
        "quantiles_json": pl.String(),
        # null: the station's own reading (or none); "neighbor:..." when a
        # calibrated neighbour stood in (ADR 0006), never live-gate evidence.
        "observation_source": pl.String(),
        # ``evaluation.serving_identity()`` of the process that served the
        # row; null for rows written before it was recorded. Not part of the
        # public document, so rows rebuilt from an archive cannot carry it.
        "serving_build": pl.String(),
        # Which document of its issue appended the row: 1 for the first, one
        # more for each different document served for the same instant; null
        # for rows written before it was recorded. Each document is appended
        # whole, so the archived one's rows are found as one revision.
        "revision": pl.Int64(),
    }
)
# Columns an archived document reproduces exactly (not who appended it).
_DOCUMENT_COLUMNS: tuple[str, ...] = tuple(
    name for name in HISTORY_SCHEMA if name not in {"serving_build", "revision"}
)

_HOURS_PER_DAY = 24.0
_ARCHIVE_STEM = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})[Tt ]"
    r"(?P<time>\d{2}(?:-\d{2}){0,2}(?:[.,]\d+)?)"
    r"(?P<offset>Z|[_-]\d{2}(?:-\d{2}){0,2}(?:[.,]\d+)?)"
)


class ForecastArchiveError(ValueError):
    """An archive could not safely supply a stored forecast."""


class ForecastArchiveConflictError(ForecastArchiveError):
    """Different archived forecasts claim the same issue instant."""


class ForecastArchiveUnreadableError(ForecastArchiveError):
    """An archive could not be read, so what it holds is unknown."""


class ArchivedDocument(NamedTuple):
    """An archive file, the forecast it holds, and its text from that read."""

    path: Path
    forecast: Forecast
    text: str


def forecast_to_rows(
    forecast: Forecast, *, serving_build: str | None = None
) -> pl.DataFrame:
    """Flatten an emitted document into scoreable rows."""
    rows: list[dict[str, object]] = []
    # Per-variable provenance where the point carries it, falling back to the
    # document only when it names exactly one release. Joining several ids
    # into one string would match no selection and silently disarm the live
    # gate; a null is honest and simply drops out of the pool. Archived
    # schema-2 documents have no per-point ids, so the fallback is what keeps
    # them scoreable.
    document_release = (
        forecast.release_ids[0] if len(forecast.release_ids) == 1 else None
    )
    legacy_release = document_release if forecast.schema_version < 3 else None
    for point in forecast.minutely:
        values = {
            "temp_c": point.temp_c,
            "humidity_pct": point.humidity_pct,
            "dew_point_c": point.dew_point_c,
            "wind_speed_ms": point.wind_speed_ms,
            "precip_intensity_mmh": point.precip_intensity_mmh,
            "pop": point.pop,
        }
        for variable, value in values.items():
            if value is None:
                continue
            rows.append(
                {
                    "issued_at": forecast.issued_at,
                    "product": "minutely",
                    "variable": variable,
                    "valid_time": point.valid_time,
                    "valid_date": None,
                    "lead_hours": point.minutes_ahead / 60.0,
                    "method_id": point.methods.get(variable, "native_or_anchored"),
                    "y_pred": value,
                    "dataset_fingerprint": forecast.dataset_fingerprint,
                    "release_id": point.release_ids.get(variable, legacy_release),
                    "selection_reason": point.selection_reasons.get(variable),
                    "truth_semantics": point.truth_semantics.get(
                        variable, TruthSemantics.INSTANTANEOUS.value
                    ),
                    "quantiles_json": _quantiles_json(point.quantiles.get(variable)),
                }
            )
    for point in forecast.hourly:
        for variable, value in point.values.items():
            if value is None:
                continue
            rows.append(
                {
                    "issued_at": forecast.issued_at,
                    "product": "hourly",
                    "variable": variable,
                    "valid_time": point.valid_time,
                    "valid_date": None,
                    "lead_hours": point.lead_hours,
                    "method_id": point.methods.get(variable, "unknown"),
                    "y_pred": value,
                    "dataset_fingerprint": forecast.dataset_fingerprint,
                    "release_id": point.release_ids.get(variable, legacy_release),
                    "selection_reason": point.selection_reasons.get(variable),
                    "truth_semantics": point.truth_semantics.get(
                        variable, TruthSemantics.INSTANTANEOUS.value
                    ),
                    "quantiles_json": _quantiles_json(point.quantiles.get(variable)),
                }
            )
    for daily in forecast.daily:
        for variable, value in daily.values.items():
            if value is None:
                continue
            rows.append(
                {
                    "issued_at": forecast.issued_at,
                    "product": "daily",
                    "variable": variable,
                    "valid_time": local_day_start_utc(
                        date.fromisoformat(daily.date_local), forecast.timezone
                    ).isoformat(),
                    "valid_date": daily.date_local,
                    "lead_hours": daily.lead_days * _HOURS_PER_DAY,
                    "method_id": daily.methods.get(variable, "unknown"),
                    "y_pred": value,
                    "dataset_fingerprint": forecast.dataset_fingerprint,
                    "release_id": daily.release_ids.get(variable, legacy_release),
                    "selection_reason": daily.selection_reasons.get(variable),
                    "truth_semantics": daily.truth_semantics.get(
                        variable, TruthSemantics.INSTANTANEOUS.value
                    ),
                    "quantiles_json": _quantiles_json(daily.quantiles.get(variable)),
                }
            )
    if not rows:
        return pl.DataFrame(schema=HISTORY_SCHEMA)
    return (
        pl.DataFrame(
            rows,
            schema_overrides={
                "valid_date": pl.String(),
                "release_id": pl.String(),
                "selection_reason": pl.String(),
                "truth_semantics": pl.String(),
                "quantiles_json": pl.String(),
            },
        )
        .with_columns(
            pl.col("issued_at").str.to_datetime(time_unit="us", time_zone="UTC"),
            pl.col("valid_time").str.to_datetime(time_unit="us", time_zone="UTC"),
            pl.col("valid_date").str.to_date(strict=False),
            pl.lit(forecast.observation_source, dtype=pl.String()).alias(
                "observation_source"
            ),
            pl.lit(serving_build, dtype=pl.String()).alias("serving_build"),
            pl.lit(None, dtype=pl.Int64()).alias("revision"),
        )
        .select(HISTORY_SCHEMA.names())
        .cast(HISTORY_SCHEMA)
    )


def unrecorded_rows(
    history: pl.DataFrame, forecast: Forecast, serving_build: str
) -> pl.DataFrame:
    """The document's rows that no history row by ``serving_build`` reproduces."""
    return forecast_to_rows(forecast, serving_build=serving_build).join(
        history,
        on=[*_DOCUMENT_COLUMNS, "serving_build"],
        how="anti",
        nulls_equal=True,
    )


def _quantiles_json(quantiles: dict[str, float] | None) -> str | None:
    if not quantiles:
        return None
    return json.dumps(quantiles, sort_keys=True)


def _archive_name(issue: str) -> str:
    safe_issue = issue.replace(":", "-").replace("+", "_")
    return f"{safe_issue}.json"


def _archive_document(forecast: Forecast, history_path: Path) -> None:
    """Make the canonical archive for this issue hold exactly ``forecast``.

    Written only when it is missing or differs, so a reissue of the
    document already archived writes nothing, while one that differs only
    outside the history rows (its status reason, say), or that follows a
    different document for the same instant, replaces it: ``station_history``
    keeps the rows that match the archive, so it must be the latest served.
    """
    directory = history_path.parent / "served_forecasts"
    issue = _issue_key(forecast.issued_at)
    target = directory / _archive_name(issue)
    document = forecast.to_json()
    # One read of the canonical file, before anything changes, decides both
    # the seed and the write: a read after an alias was removed could fail
    # and turn a deferred write into a replacement (2026-12-17 review).
    current = _canonical_text(target)
    current = _retire_equivalent_aliases(history_path, issue, target, current)
    if current != document:
        _write_archive(document, target)


def _write_archive(text: str, target: Path) -> None:
    """The text exactly as given: a translated line ending would change an
    alias's seeded bytes and make every later comparison differ."""
    atomic_write_text(text, target, newline="")


def _retire_equivalent_aliases(
    history_path: Path, issue: str, target: Path, current: str | None
) -> str | None:
    """Leave the canonical name alone holding the document its aliases hold.

    Every step keeps the issue's archives agreeing, so an interruption at
    any point leaves a readable issue that the next append finishes: first
    the canonical name gets the old document if it lacks one, then the
    aliases go, and only then may the caller replace the document. Replacing
    first left an interrupted alias disagreeing with the new canonical file,
    a conflict no later append would resolve (2026-12-17 review). Returns
    the canonical text afterwards, given ``current`` before.
    """
    if (equivalent := _equivalent_aliases(history_path, issue, target)) is None:
        return current
    aliases, held = equivalent
    if current is None:
        # The alias's own text, from the read that validated it: a second
        # read could fail where validation did not (2026-12-17 review), and
        # reserializing dropped fields the document carried, or failed on a
        # legacy value the parser coerces, on every retry (2026-12-17 review).
        _write_archive(held.text, target)
        current = held.text
    for alias in aliases:
        alias.unlink(missing_ok=True)
    return current


def _canonical_text(path: Path) -> str | None:
    """The canonical archive's text; ``None`` when it is missing, a link or
    another kind of file, or not text, so that it is replaced.

    Raises ``ForecastArchiveUnreadableError`` when it cannot be read, so
    nothing is written: an issue archived only under its canonical name
    skipped every other read, and an unreadable file was replaced
    (2026-12-17 review).
    """
    try:
        if (signature := regular_signature(path)) is None:
            return None
        payload = read_regular_bytes(path, signature)
    except (OSError,) as error:  # noqa: B013 -- unknown contents, so defer
        raise ForecastArchiveUnreadableError(
            f"cannot read archived forecast {path}: {error}"
        ) from error
    try:
        return payload.decode("utf-8")
    except (UnicodeDecodeError,):  # noqa: B013 -- not a document, so replace it
        return None


def _equivalent_aliases(
    history_path: Path, issue: str, target: Path
) -> tuple[list[Path], ArchivedDocument] | None:
    """Legacy spellings of this issue's archive, and the one document all hold.

    Replacing only the canonical file would leave them disagreeing with it,
    and the reader rejects an issue whose archives disagree. Archives that
    already disagree, or hold an invalid document, are a genuine conflict:
    they are left for the reader to reject, never resolved here.

    Raises ``ForecastArchiveUnreadableError`` when the archive cannot be
    listed or read, so nothing is written: taken for "no alias", a transient
    read error let the canonical file be replaced beside an alias that,
    readable again, then disagreed with it for good (2026-12-17 review).
    """
    paths = _archive_paths(history_path)
    if not (aliases := [path for path in paths.get(issue, ()) if path != target]):
        return None
    try:
        archived = _archived_forecast(paths, issue)
    except (ForecastArchiveUnreadableError,):  # noqa: B013 -- unknown, so defer
        raise
    except (ForecastArchiveError,):  # noqa: B013 -- invalid or conflicting archives
        return None
    return None if archived is None else (aliases, archived)


def _surrogate_index(path: Path) -> Path:
    return path.with_suffix(".surrogate-issues.json")


def _issue_key(issued_at: str) -> str:
    instant = datetime.fromisoformat(issued_at)
    if instant.utcoffset() is None:
        raise ValueError("forecast issue must have a timezone")
    return instant.astimezone(UTC).isoformat()


def _archived_issue(path: Path) -> str | None:
    match = _ARCHIVE_STEM.fullmatch(path.stem)
    if match is None:
        return None
    day, clock, offset = match.groups()
    if offset != "Z":
        sign = "+" if offset[0] == "_" else "-"
        offset = sign + offset[1:].replace("-", ":")
    try:
        return _issue_key(f"{day}T{clock.replace('-', ':')}{offset}")
    except (ValueError, OverflowError):
        return None


def _archive_paths(history_path: Path) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = {}
    directory = history_path.parent / "served_forecasts"
    try:
        for path in directory.iterdir():
            if path.suffix == ".json" and (issue := _archived_issue(path)) is not None:
                paths.setdefault(issue, []).append(path)
    except (FileNotFoundError,):  # noqa: B013 -- no issuance has been archived
        pass
    except (OSError,) as exc:  # noqa: B013 -- identify the archive directory
        raise ForecastArchiveUnreadableError(
            f"could not list forecast archives at {directory}: {exc}"
        ) from exc
    return paths


def _read_archived_forecast(path: Path, issue: str) -> tuple[Forecast, str]:
    """The archived forecast and the text it was parsed from, in one read."""
    try:
        signature = regular_signature(path)
        payload = None if signature is None else read_regular_bytes(path, signature)
    except (OSError,) as exc:  # noqa: B013 -- unknown content, not invalid content
        raise ForecastArchiveUnreadableError(
            f"could not read archived forecast at {path}: {exc}"
        ) from exc
    try:
        if payload is None:
            raise ValueError("expected a regular archived forecast")
        text = payload.decode("utf-8")
        forecast = Forecast.from_json(text)
        if _issue_key(forecast.issued_at) != issue:
            raise ValueError(f"archived forecast issue does not match {issue}")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ForecastArchiveError(
            f"invalid archived forecast at {path}: {exc}"
        ) from exc
    return forecast, text


def _archived_forecast(
    paths: Mapping[str, list[Path]], issue: str
) -> ArchivedDocument | None:
    name = _archive_name(issue)
    chosen: ArchivedDocument | None = None
    for path in sorted(
        paths.get(issue, ()), key=lambda item: (item.name != name, item.name)
    ):
        forecast, text = _read_archived_forecast(path, issue)
        if chosen is None:
            chosen = ArchivedDocument(path, forecast, text)
        elif text != chosen.text and replace(
            chosen.forecast, issued_at=issue
        ) != replace(forecast, issued_at=issue):
            # Identical text is one document even where parsing makes it
            # unequal to itself (a legacy "NaN" coordinate), so a seeded
            # alias whose removal failed stays retryable (2026-12-17 review).
            raise ForecastArchiveConflictError(
                f"conflicting archived forecasts for {issue}: {chosen.path} and {path}"
            )
    return chosen


def _validate_number(value: object, name: str, *, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")


def _validate_point_values(values: object, name: str) -> None:
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be an object")
    for value in values.values():
        _validate_number(value, name, nullable=True)


def _validate_point_metadata(
    point: "MinutelyPoint | HourlyPoint | DailyPoint",
) -> None:
    fields = (
        "methods",
        "release_ids",
        "selection_reasons",
        "truth_semantics",
        "replaced_release_ids",
    )
    if isinstance(point, (HourlyPoint, DailyPoint)):
        fields = (*fields, "quantiles_source")
    for name in fields:
        mapping = getattr(point, name)
        if not isinstance(mapping, dict) or not all(
            isinstance(value, str) for value in mapping.values()
        ):
            raise ValueError(f"{name} must be an object with string values")
    if not isinstance(point.quantiles, dict):
        raise ValueError("quantiles must be an object")
    for quantiles in point.quantiles.values():
        _validate_point_values(quantiles, "quantile grid")


def validate_forecast_values(forecast: Forecast) -> None:
    """Raise when a parsed document holds a value of the wrong type or shape.

    ``Forecast.from_json`` checks only the top level, so a point with
    ``values: null`` parses and fails later, wherever it is first read.
    Raises ``ValueError``, ``TypeError``, ``KeyError``, ``AttributeError``,
    ``OverflowError`` or a Polars error.
    """
    ZoneInfo(forecast.timezone)
    for point in forecast.minutely:
        _issue_key(point.valid_time)
        _validate_number(point.minutes_ahead, "minutes_ahead")
        for name in (
            "temp_c",
            "humidity_pct",
            "dew_point_c",
            "wind_speed_ms",
            "precip_intensity_mmh",
            "pop",
        ):
            _validate_number(getattr(point, name), name, nullable=True)
        _validate_point_metadata(point)
    for hourly in forecast.hourly:
        _issue_key(hourly.valid_time)
        _validate_number(hourly.lead_hours, "lead_hours")
        _validate_point_values(hourly.values, "hourly values")
        _validate_point_metadata(hourly)
    for daily in forecast.daily:
        date.fromisoformat(daily.date_local)
        _validate_number(daily.lead_days, "lead_days")
        _validate_point_values(daily.values, "daily values")
        _validate_point_metadata(daily)
    forecast_to_rows(forecast)
    forecast.to_json()


def load_archived_forecast(history_path: Path, issued_at: str) -> Forecast | None:
    """Return the exact served document for an unambiguous archived instant."""
    archived = _archived_forecast(_archive_paths(history_path), _issue_key(issued_at))
    if archived is None:
        return None
    path, forecast, _ = archived
    try:
        validate_forecast_values(forecast)
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ForecastArchiveError(
            f"invalid archived forecast at {path}: {exc}"
        ) from exc
    return forecast


def _surrogate_issues(path: Path) -> set[str] | None:
    try:
        raw = _surrogate_index(path).read_text(encoding="utf-8")
    except (FileNotFoundError,):  # noqa: B013 -- the index has not been initialized
        return None
    values = json.loads(raw)
    if not isinstance(values, list) or any(
        not isinstance(item, str) for item in values
    ):
        raise ValueError("invalid surrogate issue index")
    return {_issue_key(item) for item in values}


def _archived_surrogate_issues(path: Path) -> set[str]:
    issues: set[str] = set()
    for archive in (path.parent / "served_forecasts").glob("*.json"):
        try:
            document = json.loads(archive.read_text(encoding="utf-8"))
            if isinstance(document, dict) and document.get("observation_source"):
                issues.add(_issue_key(document["issued_at"]))
        except (OSError, TypeError, ValueError, KeyError):
            continue
    return issues


def _record_surrogate_issue(
    path: Path, existing: pl.DataFrame, forecast: Forecast
) -> None:
    issues = _surrogate_issues(path)
    if issues is None:
        issues = _archived_surrogate_issues(path)
        issues.update(
            issue.isoformat()
            for issue in existing.filter(pl.col("observation_source").is_not_null())[
                "issued_at"
            ]
            .drop_nulls()
            .unique()
        )
    elif (
        forecast.observation_source is None or _issue_key(forecast.issued_at) in issues
    ):
        return
    if forecast.observation_source is not None:
        issues.add(_issue_key(forecast.issued_at))
    atomic_write_text(json.dumps(sorted(issues)), _surrogate_index(path), durable=True)


def station_history(history: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Keep only issues whose archived forecasts corroborate station provenance."""
    if history.is_empty():
        return history
    try:
        excluded = _surrogate_issues(path) or set()
        archives = _archive_paths(path)
    except (OSError, ValueError):
        return history.clear()
    excluded.update(
        issue.isoformat()
        for issue in history.filter(pl.col("observation_source").is_not_null())[
            "issued_at"
        ]
        .drop_nulls()
        .unique()
    )
    confirmed: list[pl.DataFrame] = []
    for (issued_at,), rows in history.drop_nulls("issued_at").group_by("issued_at"):
        issue = issued_at.isoformat()
        if issue in excluded:
            continue
        try:
            matched = _archived_forecast(archives, issue)
            if matched is None:
                continue
            archive = matched.forecast
            if archive.observation_source is not None:
                continue
            expected = forecast_to_rows(archive)
        except (
            OSError,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
            pl.exceptions.PolarsError,
        ):
            continue
        confirmed.append(_archived_revision(rows, expected))
    return pl.concat(confirmed) if confirmed else history.clear()


def collapse_repeated_rows(history: pl.DataFrame) -> pl.DataFrame:
    """Each document row once, however many revisions of its issue repeat it.

    Every revision of an issue is appended whole, so a row left unchanged by
    a revision appears once per revision. Scoring every copy weighted such
    rows by how often their issue was revised (2026-12-17 review). Rows
    that differ (another prediction, band or attribution) still count
    separately. The newest copy, and so its build, is kept.
    """
    return history.unique(
        subset=list(_DOCUMENT_COLUMNS), keep="last", maintain_order=True
    )


def _same_rows(left: pl.DataFrame, right: pl.DataFrame) -> bool:
    """Whether two frames hold the same document rows, ignoring order."""
    columns = list(_DOCUMENT_COLUMNS)
    return left.height == right.height and all(
        one.join(other, on=columns, how="anti", nulls_equal=True).is_empty()
        for one, other in ((left, right), (right, left))
    )


def _archived_revision(rows: pl.DataFrame, expected: pl.DataFrame) -> pl.DataFrame:
    """An issue's rows for its archived document, each counted once.

    The newest revision holding exactly the archived document's rows carries
    the build that served it. Matching row by row instead counted a row
    shared by two revisions twice, and keeping one copy per row attributed
    a restored document's rows to the build of the revision in between
    (2026-12-17 reviews). An issue written before revisions were recorded
    falls back to that row match, each row once. One with revisions, none
    of them archived, counts its legacy rows only when they hold the whole
    archived document, and otherwise yields nothing.
    """
    revisions = rows.drop_nulls("revision")
    for revision in sorted(revisions["revision"].unique().to_list(), reverse=True):
        candidate = revisions.filter(pl.col("revision") == revision)
        if _same_rows(candidate, expected):
            return candidate
    legacy = rows.filter(pl.col("revision").is_null())
    if not revisions.is_empty() and not _legacy_holds(legacy, expected):
        # A history read before a publish, beside an archive written after
        # it: the row match credited the older revisions' build with the
        # new document's shared rows (2026-12-17 review). The issue sits out
        # this read; the next one finds the archived revision. Legacy rows
        # holding the whole document still count: ``append_history`` takes
        # a reissue of such a document as recorded and appends no revision
        # (2026-12-17 review).
        return rows.clear()
    return legacy.unique(
        subset=list(_DOCUMENT_COLUMNS), keep="first", maintain_order=True
    ).join(
        expected,
        on=_DOCUMENT_COLUMNS,
        how="semi",
        nulls_equal=True,
        maintain_order="left",
    )


def append_history(
    forecast: Forecast, path: Path, *, serving_build: str | None = None
) -> int:
    """Append an emitted forecast; returns the number of rows added.

    ``serving_build`` is the serving identity of the process that produced
    ``forecast``, so the live gate can judge a serving change on its own.
    A document already recorded as one of the issue's revisions, identical
    in everything the document carries (``_DOCUMENT_COLUMNS``), is a reissue
    and adds nothing, so it cannot add cases or restamp their build. Any
    other document, including a different one for the same instant, is
    recorded whole as the issue's next revision; ``station_history`` counts
    only the archived revision's rows. Either way the issue's archive ends up holding this document
    (``_archive_document``), so a reissue after another document repairs it,
    as does a retry after a failed archive write. An archive that cannot be
    listed or read raises ``ForecastArchiveUnreadableError`` after the rows
    are recorded and before any archive changes. Only rows of the same
    issue are compared, so the check does not grow with the history.
    """
    fresh = forecast_to_rows(forecast, serving_build=serving_build)
    if fresh.is_empty():
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked_path(path):
        existing = load_history(path)
        same_issue = existing.join(
            fresh.select("issued_at").unique(), on="issued_at", how="semi"
        )
        added = 0
        if not _recorded(same_issue, fresh):
            _record_surrogate_issue(path, existing, forecast)
            latest = same_issue.select(pl.col("revision").max().fill_null(0)).item()
            revision = cast(int, latest) + 1
            stamped = fresh.with_columns(
                pl.lit(revision, dtype=pl.Int64()).alias("revision")
            )
            atomic_write_parquet(pl.concat([existing, stamped]), path)
            added = fresh.height
        _archive_document(forecast, path)
    return added


def _recorded(same_issue: pl.DataFrame, fresh: pl.DataFrame) -> bool:
    """Whether ``fresh`` is a document already recorded for its issue.

    One of the issue's revisions holds exactly its rows; rows written before
    revisions were recorded need only contain every one of them. A new issue
    has no rows to compare.
    """
    if same_issue.is_empty():
        return False
    revisions = same_issue.drop_nulls("revision")
    if any(
        _same_rows(rows, fresh)
        for _, rows in revisions.group_by("revision", maintain_order=True)
    ):
        return True
    return _legacy_holds(same_issue.filter(pl.col("revision").is_null()), fresh)


def _legacy_holds(legacy: pl.DataFrame, document: pl.DataFrame) -> bool:
    """Whether rows written before revisions contain every document row."""
    return (
        not legacy.is_empty()
        and document.join(
            legacy.select(_DOCUMENT_COLUMNS).unique(),
            on=list(_DOCUMENT_COLUMNS),
            how="anti",
            nulls_equal=True,
        ).is_empty()
    )


def load_history(path: Path) -> pl.DataFrame:
    """The served history, empty when there is none.

    Only a missing file is empty: one behind a directory that denies access
    raises, where ``Path.exists`` (from Python 3.14) called it missing.
    """
    try:
        frame = pl.read_parquet(path, glob=False)
    except (FileNotFoundError,):  # noqa: B013 -- nothing served yet
        return pl.DataFrame(schema=HISTORY_SCHEMA)
    missing = [
        pl.lit(None, dtype=dtype).alias(column)
        for column, dtype in HISTORY_SCHEMA.items()
        if column not in frame.columns
    ]
    return (
        frame.with_columns(*missing)
        .select(HISTORY_SCHEMA.names())
        .cast(HISTORY_SCHEMA, strict=False)
    )
