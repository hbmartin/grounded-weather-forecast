"""Archive of everything this system has itself emitted.

Every served forecast is appended here so it can later be scored against the
truth that arrives afterwards. Backtest skill is an estimate of live skill; the
history is what turns that estimate into a measurement, and it is the only way
to catch a live path that has quietly diverged from the backtested one.
"""

import errno
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast
from zoneinfo import ZoneInfo

import polars as pl

from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.serve.history_repairs import (
    ARCHIVE_ABSENT,
    ARCHIVE_UNCHANGED,
    COMPLETED,
    DROPPED,
    HELD_BACK_NOTES,
    RECORDED,
    HistoryRepair,
    document_digest,
    note_archive_write,
    note_attempt,
    pending_repairs,
    queue_repair,
    rebaseline,
    record_outcome,
    remove_repair,
    repair_directory,
    retire_held_back_notes,
    write_evidence_for,
)
from grounded_weather_forecast.serve.schema import DailyPoint, Forecast, HourlyPoint
from grounded_weather_forecast.storage import (
    FileSignature,
    atomic_write_parquet,
    atomic_write_text,
    file_signature,
    locked_path,
    publish_parquet,
    read_regular_bytes,
    regular_signature,
    temporary_sibling,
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
        # SHA-256 of the exact text the revision's document was archived
        # as; null for rows written before it was recorded. A reissue with
        # the same rows adds no revision yet may replace the archive with
        # other text, which the rows alone let another build's revision
        # vouch for (2026-12-18 review).
        "document_sha256": pl.String(),
    }
)
# Columns of who recorded a row and how, which no archived document carries.
_RECORDING_COLUMNS = frozenset({"serving_build", "revision", "document_sha256"})
# Columns an archived document reproduces exactly (not who appended it).
_DOCUMENT_COLUMNS: tuple[str, ...] = tuple(
    name for name in HISTORY_SCHEMA if name not in _RECORDING_COLUMNS
)
# ``HistoryDeferredError`` detail when nothing will complete the history;
# the serving-history alert raises red on it.
NOT_QUEUED = "repair not queued"

_HOURS_PER_DAY = 24.0
# Columns that place a row: only rows equal in all of them can repeat.
_REPEAT_KEY: tuple[str, ...] = (
    "issued_at",
    "product",
    "variable",
    "valid_time",
    "valid_date",
)
_ROW = "__history_row"
# Reads of a history that keeps changing before station evidence gives up.
_STATION_READS = 3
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


class HistoryMetadataError(ValueError):
    """Metadata kept beside the history rows, or a queued repair, is malformed.

    It is left as found, for an operator to repair: a decoder error escaped
    every handler and stopped the hourly run after its forecast was already
    written and activated (2026-12-17 review).
    """


class HistoryChangedError(ValueError):
    """The history file was replaced during every read of its archives."""


class AmbiguousRepairError(ValueError):
    """A queued document whose archive changed in a way that cannot say
    whether another build served the issue since; it waits for an operator.
    """


class HistoryDeferredError(Exception):
    """A served document's history could not be completed now.

    ``queued`` says whether the document waits in the repair queue, which
    the next append completes with the document's own serving build.
    """

    def __init__(self, reason: str, *, queued: bool, detail: str) -> None:
        super().__init__(f"{reason}; {detail}")
        self.queued = queued


def history_failure(error: BaseException) -> str:
    """How a failed history step reads in a run's warning or a publish
    receipt. Anything but a deferral escaped before queueing, so it says
    ``NOT_QUEUED``: publish recorded it without, and the alert stayed amber
    for a document no repair would complete (2026-12-18 review)."""
    if isinstance(error, HistoryDeferredError):
        return str(error)
    return f"{_cause(error)}; {NOT_QUEUED}"


class RecordedRevision(NamedTuple):
    """A numbered revision, and the document digest its rows carry: ``None``
    when they carry none, or disagree."""

    revision: int
    document_sha256: str | None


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
            pl.lit(None, dtype=pl.String()).alias("document_sha256"),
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


def recorded_revisions(
    history: pl.DataFrame, forecast: Forecast, serving_build: str
) -> tuple[RecordedRevision, ...]:
    """Each numbered revision holding exactly ``forecast``'s rows, all by
    ``serving_build``, with the document digest it recorded.

    Matching each row on its own let rows of two revisions certify a
    document neither of them served (2026-12-18 review).
    """
    document = forecast_to_rows(forecast, serving_build=serving_build)
    revisions = _issue_rows(history, document).drop_nulls("revision")
    found: list[RecordedRevision] = []
    for (revision,), rows in revisions.group_by("revision", maintain_order=True):
        if set(rows["serving_build"].to_list()) == {serving_build} and _same_rows(
            rows, document
        ):
            digests = set(rows["document_sha256"].to_list())
            digest = digests.pop() if len(digests) == 1 else None
            found.append(RecordedRevision(cast(int, revision), digest))
    return tuple(found)


def recorded_before_revisions(history: pl.DataFrame, forecast: Forecast) -> bool:
    """Whether rows written before revisions were numbered hold every row of
    ``forecast``; they cannot say which document or build wrote them."""
    document = forecast_to_rows(forecast)
    legacy = _issue_rows(history, document).filter(pl.col("revision").is_null())
    return _legacy_holds(legacy, document)


def _quantiles_json(quantiles: dict[str, float] | None) -> str | None:
    if not quantiles:
        return None
    return json.dumps(quantiles, sort_keys=True)


def _archive_name(issue: str) -> str:
    safe_issue = issue.replace(":", "-").replace("+", "_")
    return f"{safe_issue}.json"


def canonical_archive(history_path: Path, issue: str) -> Path:
    """Where the issue's archive is written: the file archive stamps time."""
    return history_path.parent / "served_forecasts" / _archive_name(issue)


def _archive_document(
    forecast: Forecast,
    history_path: Path,
    document: str | None = None,
    before_install: Callable[[Path], None] | None = None,
) -> bool:
    """Make the canonical archive for this issue hold exactly ``forecast``;
    whether it wrote it. ``before_install`` runs on the staged file of a
    write, before it is installed (``_write_archive``).

    Written only when it is missing or differs, so a reissue of the
    document already archived writes nothing, while one that differs only
    outside the history rows (its status reason, say), or that follows a
    different document for the same instant, replaces it: ``station_history``
    keeps the rows that match the archive, so it must be the latest served.
    ``document`` is the served text, when the caller has it.
    """
    directory = history_path.parent / "served_forecasts"
    issue = _issue_key(forecast.issued_at)
    target = directory / _archive_name(issue)
    document = forecast.to_json() if document is None else document
    # One read of the canonical file, before anything changes, decides both
    # the seed and the write: a read after an alias was removed could fail
    # and turn a deferred write into a replacement (2026-12-17 review).
    current = _canonical_text(target)
    current = _retire_equivalent_aliases(history_path, issue, target, current)
    if current == document:
        return False
    _write_archive(document, target, before_install)
    return True


def _write_archive(
    text: str, target: Path, before_install: Callable[[Path], None] | None = None
) -> None:
    """The text's own bytes, staged beside the target and then swapped in;
    ``before_install`` runs on the staged file just before the swap, which
    keeps its modification time.

    A text-mode write translates line endings, which changed an alias's
    seeded bytes on Windows and every later comparison with them. Written
    here rather than through a ``storage`` option, because ``storage`` is
    in the evidence identity's import closure: an option added there for
    archives rotated that identity and voided approvals (2026-12-17 review).
    """
    staged = temporary_sibling(target)
    try:
        staged.write_bytes(text.encode("utf-8"))
        if before_install is not None:
            before_install(staged)
        # Swaps in a closed staged file with the destination's permissions;
        # nothing in it is specific to Parquet.
        publish_parquet(staged, target)
    except (Exception, KeyboardInterrupt):
        staged.unlink(missing_ok=True)
        raise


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
    if (
        equivalent := _equivalent_aliases(history_path, issue, target, current)
    ) is None:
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
    history_path: Path, issue: str, target: Path, current: str | None
) -> tuple[list[Path], ArchivedDocument] | None:
    """Legacy spellings of this issue's archive, and the one document all hold.

    Replacing only the canonical file would leave them disagreeing with it,
    and the reader rejects an issue whose archives disagree. Archives that
    already disagree, or hold an invalid document, are a genuine conflict:
    they are left for the reader to reject, never resolved here.

    The canonical file is compared as ``current``, the text the caller
    already read: reading it again could fail and defer a write the first
    read had made safe (2026-12-17 review).

    Raises ``ForecastArchiveUnreadableError`` when the archive cannot be
    listed or read, so nothing is written: taken for "no alias", a transient
    read error let the canonical file be replaced beside an alias that,
    readable again, then disagreed with it for good (2026-12-17 review).
    """
    paths = _archive_paths(history_path)
    if not (aliases := [path for path in paths.get(issue, ()) if path != target]):
        return None
    try:
        archived = _archived_forecast(paths, issue, known={target: current})
    except (ForecastArchiveUnreadableError,):  # noqa: B013 -- unknown, so defer
        raise
    except (ForecastArchiveError,):  # noqa: B013 -- invalid or conflicting archives
        return None
    return None if archived is None else (aliases, archived)


def _surrogate_index(path: Path) -> Path:
    return path.with_suffix(".surrogate-issues.json")


def served_history_set(history_path: Path) -> tuple[Path, ...]:
    """The served history as one set, all beside the history file: the
    history, its surrogate-issue index, the archived documents, the repair
    queue and the notes beside it. Copied apart, the history can predate
    its archives; restored apart, a queue replays into another history
    (``scripts/history_snapshot.py``, the rollback runbook)."""
    return (
        history_path,
        _surrogate_index(history_path),
        history_path.parent / "served_forecasts",
        repair_directory(history_path),
        history_path.parent / HELD_BACK_NOTES,
    )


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


def _read_archived_forecast(path: Path, issue: str) -> ArchivedDocument:
    """The archived forecast and the text it was parsed from, in one read."""
    try:
        signature = regular_signature(path)
        payload = None if signature is None else read_regular_bytes(path, signature)
    except (OSError,) as exc:  # noqa: B013 -- unknown content, not invalid content
        raise ForecastArchiveUnreadableError(
            f"could not read archived forecast at {path}: {exc}"
        ) from exc
    return _parse_archived(path, payload, issue)


def _parse_archived(
    path: Path, payload: bytes | str | None, issue: str
) -> ArchivedDocument:
    """``payload`` as the archive at ``path``; ``None`` is not a regular text file."""
    try:
        if payload is None:
            raise ValueError("expected a regular archived forecast")
        text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        forecast = Forecast.from_json(text)
        if _issue_key(forecast.issued_at) != issue:
            raise ValueError(f"archived forecast issue does not match {issue}")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ForecastArchiveError(
            f"invalid archived forecast at {path}: {exc}"
        ) from exc
    return ArchivedDocument(path, forecast, text)


def _archived_forecast(
    paths: Mapping[str, list[Path]],
    issue: str,
    *,
    known: Mapping[Path, str | None] | None = None,
) -> ArchivedDocument | None:
    """The one document an issue's archives hold; ``known`` supplies texts
    already read, so those files are not read again."""
    name = _archive_name(issue)
    known = known or {}
    chosen: ArchivedDocument | None = None
    for path in sorted(
        paths.get(issue, ()), key=lambda item: (item.name != name, item.name)
    ):
        candidate = (
            _parse_archived(path, known[path], issue)
            if path in known
            else _read_archived_forecast(path, issue)
        )
        forecast, text = candidate.forecast, candidate.text
        if chosen is None:
            chosen = candidate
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
    _replayable_rows(forecast)


def _replayable_rows(forecast: Forecast) -> pl.DataFrame:
    """The document's history rows, once ``validate_forecast_values`` holds."""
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
    rows = forecast_to_rows(forecast)
    forecast.to_json()
    return rows


def load_archived_forecast(history_path: Path, issued_at: str) -> Forecast | None:
    """Return the exact served document for an unambiguous archived instant."""
    archived = load_archived_document(history_path, issued_at)
    return None if archived is None else archived.forecast


def load_archived_document(
    history_path: Path, issued_at: str
) -> ArchivedDocument | None:
    """The archived document of an unambiguous instant, with the text it was
    read from, so a caller can digest and compare the same read."""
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
    return archived


def _surrogate_issues(path: Path) -> set[str] | None:
    """The issues served from a stand-in observation; ``None`` before the
    index exists. Raises ``HistoryMetadataError`` for one that is malformed."""
    index = _surrogate_index(path)
    try:
        raw = index.read_bytes()
    except (FileNotFoundError,):  # noqa: B013 -- the index has not been initialized
        return None
    try:
        # Decoded here, so bytes that are not UTF-8 are malformed metadata too:
        # decoded while reading, they escaped as a ``UnicodeDecodeError`` and
        # stopped the hourly run (2026-12-18 review).
        values = json.loads(raw.decode("utf-8"))
        if not isinstance(values, list) or any(
            not isinstance(item, str) for item in values
        ):
            raise ValueError("expected a list of issue times")
        return {_issue_key(item) for item in values}
    except (ValueError, OverflowError) as error:
        raise HistoryMetadataError(
            f"invalid surrogate issue index {index}: {error}"
        ) from error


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

    return station_rows(
        history, excluded, lambda issue: _archived_forecast(archives, issue)
    )


def station_rows(
    history: pl.DataFrame,
    excluded: set[str],
    lookup: Callable[[str], ArchivedDocument | None],
) -> pl.DataFrame:
    """Apply one eligibility rule to both live files and verified frozen bytes."""
    excluded = excluded.copy()
    excluded.update(
        issue.isoformat()
        for issue in history.filter(pl.col("observation_source").is_not_null())[
            "issued_at"
        ]
        .drop_nulls()
        .unique()
    )
    confirmed: list[pl.DataFrame] = []
    for (issued_at,), rows in history.drop_nulls("issued_at").group_by(
        "issued_at", maintain_order=True
    ):
        issue = issued_at.isoformat()
        if issue in excluded:
            continue
        try:
            matched = lookup(issue)
            if matched is None:
                continue
            archive = matched.forecast
            if archive.observation_source is not None:
                continue
            # Only a document the reader can replay is evidence: an
            # identical-text alias pair admitted a legacy "NaN" document
            # that ``load_archived_forecast`` rejects (2026-12-17 review).
            expected = _replayable_rows(archive)
        except (
            OSError,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
            OverflowError,
            pl.exceptions.PolarsError,
        ):
            continue
        confirmed.append(_archived_revision(rows, expected))
    return pl.concat(confirmed) if confirmed else history.clear()


def read_station_history(
    path: Path,
    scope: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """``station_history`` over one version of the history file.

    ``append_history`` replaces the history before the archive, so a history
    read before a publish beside an archive read after it credited the
    older document's build with the newer one's shared rows, which no
    snapshot check can see on an issue's first numbered revision
    (2026-12-17 review). The file is examined again after the archives are
    read, and the read repeats when it changed. ``scope`` narrows each
    loaded history before its archives are read.
    """
    for _ in range(_STATION_READS):
        before = _history_version(path)
        history = load_history(path)
        kept = station_history(history if scope is None else scope(history), path)
        if _history_version(path) == before:
            return kept
    raise HistoryChangedError(
        f"{path} changed during each of {_STATION_READS} reads; try again"
    )


def _history_version(path: Path) -> FileSignature | None:
    try:
        return file_signature(path.stat())
    except (FileNotFoundError,):  # noqa: B013 -- nothing served yet
        return None


def collapse_repeated_rows(history: pl.DataFrame) -> pl.DataFrame:
    """Each document row once, however many revisions of its issue repeat it.

    Every revision of an issue is appended whole, so a row left unchanged by
    a revision appears once per revision. Scoring every copy weighted such
    rows by how often their issue was revised (2026-12-17 review). Rows
    that differ (another prediction, band or attribution) still count
    separately. The newest copy, and so its build, is kept.

    Unrecorded truth semantics take the scoring default first, so a row
    written before the column existed is the same row as its revision's
    copy (2026-12-17 review). Only rows sharing an issue, slot and time can
    repeat, so only those are compared in full: comparing every column of
    every row took about three times the memory (2026-12-17 review).
    """
    if history["truth_semantics"].null_count():
        history = history.with_columns(
            pl.col("truth_semantics").fill_null(TruthSemantics.INSTANTANEOUS.value)
        )
    possible = history.select(_REPEAT_KEY).is_duplicated()
    if not possible.any():
        return history
    indexed = history.with_row_index(_ROW)
    candidates = indexed.filter(possible)
    kept = candidates.unique(
        subset=list(_DOCUMENT_COLUMNS), keep="last", maintain_order=True
    )[_ROW]
    dropped = candidates.filter(~pl.col(_ROW).is_in(kept.implode()))[_ROW]
    return indexed.filter(~pl.col(_ROW).is_in(dropped.implode())).drop(_ROW)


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
    forecast: Forecast,
    path: Path,
    *,
    serving_build: str | None = None,
    notify: Callable[[str], None] | None = None,
) -> int:
    """Append an emitted forecast; returns the number of rows added.

    ``serving_build`` is the serving identity of the process that produced
    ``forecast``, so the live gate can judge a serving change on its own.
    A document already recorded as one of the issue's revisions, identical
    in everything the document carries (``_DOCUMENT_COLUMNS``), is a reissue
    and adds nothing, so it cannot add cases or restamp their build. Any
    other document, including a different one for the same instant, is
    recorded whole as the issue's next revision; ``station_history`` counts
    only the archived revision's rows. Either way the issue's archive ends
    up holding this document (``_archive_document``). An archive that cannot
    be listed or read fails after the rows are recorded and before any
    archive changes. Only rows of the same issue are compared, so the check
    does not grow with the history.

    Documents queued by earlier failures are completed first, in order
    (``_complete_repairs``); ``notify`` hears each outcome. When this
    document's rows or archive cannot be written, or an earlier document for
    its issue is still queued, it is queued too and ``HistoryDeferredError``
    is raised, saying whether queueing worked. It is queued before the
    history lock is released, so its place in the queue is its place in the
    publication order: queued after the lock was released, a document could
    land behind one another writer recorded in between, and later replace
    it (2026-12-18 review). Without the lock nothing is queued.
    """
    fresh = forecast_to_rows(forecast, serving_build=serving_build)
    if fresh.is_empty():
        return 0
    attempt = _Attempt(
        path, forecast.to_json(), _issue_key(forecast.issued_at), serving_build
    )
    with ExitStack() as held:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            held.enter_context(locked_path(path))
        except _DEFERRABLE as error:
            raise HistoryDeferredError(
                _cause(error),
                queued=False,
                detail="repair not queued: the history lock could not be taken",
            ) from error
        try:
            return _append_locked(forecast, fresh, attempt, notify or _quiet)
        except _DEFERRABLE as error:
            raise attempt.defer(_cause(error)) from error


# Failures that leave a served document's history to a repair. Value errors
# include the archive and metadata errors, and undecodable or misshapen
# data: a decoder or attribute error escaped them and stopped the hourly run
# (2026-12-18 review).
# What a file system that cannot flush a drive's cache answers F_FULLFSYNC.
_NO_FULL_FLUSH = frozenset({errno.EINVAL, errno.ENOTSUP, errno.ENOTTY})
_DEFERRABLE = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    OverflowError,
    pl.exceptions.PolarsError,
)


def _cause(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


@dataclass(slots=True)
class _Attempt:
    """One document's append, and what a repair of it needs to know."""

    path: Path
    document: str
    issue: str
    serving_build: str | None

    def defer(self, reason: str) -> HistoryDeferredError:
        """Queue the document after every entry; the caller holds the lock.

        The same document as its issue's newest entry is that publication
        retried, and keeps that entry, only while the entry is still to run
        and the archive still holds what the entry expects to replace (what
        it held when queued, or the document itself): a finished entry that
        could not be removed, or one an outside writer has since overtaken
        (whose drop a failed flush postponed), would drop or skip it, and
        the document served again was lost (2026-12-18 reviews). An extra
        entry for the same document costs nothing: its rows are already a
        revision. Any other document gets its own
        entry, even one queued earlier for its issue: served again after
        another document, it is the last served (2026-12-18 review). A
        queue that cannot be listed queues nothing: placed by the clock
        alone, a document could land ahead of an older one after the clock
        stepped back, and the older one was archived last (2026-12-18
        review).
        """
        try:
            listed = pending_repairs(self.path)
        except (OSError,) as error:  # noqa: B013 -- its place would be a guess
            return HistoryDeferredError(
                reason,
                queued=False,
                detail=(
                    f"{NOT_QUEUED}: the repair queue could not be listed:"
                    f" {_cause(error)}"
                ),
            )
        try:
            observed = _observe_archive(self.path, self.issue)
            newest = _newest_of_issue(listed, self.issue)
            if (retry := self._retry(newest, observed)) == KEPT:
                return HistoryDeferredError(
                    reason, queued=True, detail="repair already queued"
                )
            if unread := retry == UNREAD:
                pending = cast(HistoryRepair, newest)
                archive_before, stamp = pending.archive_before, pending.archive_stamp
            else:
                archive_before = None if observed is None else observed.state
                stamp = None if observed is None else observed.stamp()
            queue_repair(
                self.path,
                issue=self.issue,
                stem=_archive_name(self.issue).removesuffix(".json"),
                document=self.document,
                serving_build=self.serving_build,
                archive_before=archive_before,
                error=reason,
                after=_last_sequence(listed),
                baseline_unread=unread,
                archive_stamp=stamp,
                time_unread=unread and observed is not None,
            )
        except (OSError,) as error:  # noqa: B013 -- report it beside the cause
            return HistoryDeferredError(
                reason, queued=False, detail=f"{NOT_QUEUED}: {_cause(error)}"
            )
        return HistoryDeferredError(reason, queued=True, detail="repair queued")

    def _retry(
        self, newest: HistoryRepair | None, observed: "ArchiveObservation | None"
    ) -> str:
        """How this document is queued beside ``newest``: ``KEPT``, a retry
        that adds nothing; ``UNREAD``, a copy keeping ``newest``'s baseline
        and stamp, when whether an older build served the issue since cannot
        be read; ``FRESH``, a new entry for the archive as it is now. It is
        judged on the drain's evidence (2026-12-18 reviews):

        - on the digest alone, a retry after an older build had republished
          the archive byte for byte kept the pending entry, the drain dropped
          it as served again, and the latest publication was lost;
        - an entry queued before stamps never gained one, also when the
          archive already held its document, so the unread copy it held
          stayed held;
        - queued fresh while the archive's time could not be read, a retry
          had no stamp, and completed after an older build served the
          baseline again, which had dropped the stamped entry.
        """
        if newest is None or not self._pending_copy(newest):
            return FRESH
        if newest.archive_before is None:
            return KEPT  # it completes whatever the archive holds
        unknown = KEPT if newest.baseline_unread else UNREAD
        if observed is None:
            # A copy that read the archive's bytes speaks for its own
            # serving only: kept for this one, its reading dropped a later
            # publication as coming before a document served between them
            # (2026-12-18 review).
            return UNREAD if newest.time_unread else unknown
        if observed.state not in {
            newest.archive_before,
            document_digest(self.document),
        }:
            return FRESH
        try:
            moved = _stamp_moved(newest, observed)
        except (ForecastArchiveUnreadableError,):  # noqa: B013 -- no time: unknown
            return unknown
        if moved is None:  # no stamp for this archive: a fresh one adds one
            return KEPT if observed.mtime is None else FRESH
        return FRESH if moved else KEPT

    def _pending_copy(self, newest: HistoryRepair | None) -> bool:
        """Whether ``newest`` is still to run with this very text.

        When the archive cannot be read, a document identical to such an
        entry is queued again, keeping that entry's known baseline and
        marked ``baseline_unread``: given no baseline, it replaced a
        document an older build served after it; taken for a retry, it was
        lost when an older build had served before it (2026-12-18 reviews).
        Whether it came before or after a document the drain then finds
        cannot be told, so that waits for an operator (``_superseded``).
        """
        return (
            newest is not None
            and newest.outcome is None
            and newest.document == self.document
        )


KEPT, UNREAD, FRESH = "kept", "unread", "fresh"


def _newest_of_issue(
    repairs: Sequence[HistoryRepair], issue: str
) -> HistoryRepair | None:
    return next(
        (repair for repair in reversed(repairs) if _entry_issue(repair) == issue),
        None,
    )


def _last_sequence(repairs: Sequence[HistoryRepair]) -> int | None:
    return max(
        (repair.sequence for repair in repairs if repair.sequence is not None),
        default=None,
    )


def _quiet(_: str) -> None:
    return None


def _append_locked(
    forecast: Forecast,
    fresh: pl.DataFrame,
    attempt: _Attempt,
    notify: Callable[[str], None],
) -> int:
    path = attempt.path
    if attempt.issue in _complete_repairs(path, notify):
        # Appending it now would let the queued, older document land after
        # it and replace the newer archive (2026-12-17 review).
        raise attempt.defer("an earlier document for this issue awaits repair")
    existing = load_history(path)
    same_issue = _issue_rows(existing, fresh)
    return _record(path, existing, same_issue, forecast, fresh, attempt.document)


def _issue_rows(existing: pl.DataFrame, fresh: pl.DataFrame) -> pl.DataFrame:
    return existing.join(fresh.select("issued_at").unique(), on="issued_at", how="semi")


def _newest_revision(same_issue: pl.DataFrame) -> int:
    return cast(int, same_issue.select(pl.col("revision").max().fill_null(0)).item())


def _record(
    path: Path,
    existing: pl.DataFrame,
    same_issue: pl.DataFrame,
    forecast: Forecast,
    fresh: pl.DataFrame,
    document: str,
    *,
    archive: bool = True,
) -> int:
    """Record ``fresh`` unless its issue already holds it, then archive it,
    unless ``archive`` is false.

    A new revision carries the digest of ``document``, the exact text it is
    archived as. A reissue with the same rows adds no revision, so a
    revision's digest differs from its archive's once a different text for
    the same rows replaced it; ``verify-attribution`` then vouches for
    neither.
    """
    added = 0
    if not _recorded(same_issue, fresh):
        _record_surrogate_issue(path, existing, forecast)
        revision = _newest_revision(same_issue) + 1
        stamped = fresh.with_columns(
            pl.lit(revision, dtype=pl.Int64()).alias("revision"),
            pl.lit(document_digest(document), dtype=pl.String()).alias(
                "document_sha256"
            ),
        )
        atomic_write_parquet(pl.concat([existing, stamped]), path)
        added = fresh.height
    if archive:
        _archive_document(forecast, path, document)
    return added


def _archive_state(history_path: Path, issue: str) -> str | None:
    """The digest of the issue's archived document; ``ARCHIVE_ABSENT``
    without one; ``None`` when it cannot be read.

    Every build since the archive existed writes the issue's canonical name,
    so this changes whenever any of them serves a document for the issue.
    Without a canonical file, the legacy alias a seed would copy stands for
    it, the first by name (``_archived_forecast``): seeding copies its exact
    bytes, so the issue's state stays the same. Fingerprinting the canonical
    name alone took that seed for an outside writer, and a repair dropped
    its own document (2026-12-18 review).
    """
    target = canonical_archive(history_path, issue)
    try:
        if (canonical := _regular_digest(target)) is not None:
            return canonical
        aliases = [
            path
            for path in _archive_paths(history_path).get(issue, ())
            if path != target
        ]
        for alias in sorted(aliases, key=lambda path: path.name):
            if (digest := _regular_digest(alias)) is not None:
                return digest
    except (OSError, ForecastArchiveUnreadableError):
        return None  # unknown, which the caller records
    return ARCHIVE_ABSENT


class ArchiveObservation(NamedTuple):
    """One read of an issue's archive: its state (``_archive_state``) and,
    when that state is the bytes of a regular canonical file, the
    modification time, in nanoseconds, of the very file those bytes were
    read from."""

    state: str
    mtime: str | None

    def stamp(self) -> str | None:
        """``state@mtime``, an entry's ``archive_stamp``; a stamp counts
        only for the state it names, so setting an entry's
        ``archive_before`` by hand leaves no evidence, not stale evidence."""
        return None if self.mtime is None else f"{self.state}@{self.mtime}"


def _observe_archive(history_path: Path, issue: str) -> ArchiveObservation | None:
    """The issue's archive state and its canonical file's time; ``None``
    when the state cannot be read, or the file changed while it was read.
    ``mtime`` is ``None`` without a regular canonical file, or when its time
    cannot be read.

    This build writes the archive only when its text differs, and seeds the
    canonical name only when it is missing, but the build a rollback returns
    to (bf1547e) rewrites it at every serving, even with the same bytes. So
    while the digest still matches, a later time shows that build serving
    the issue again: a byte-identical republication of its document after a
    queued one left the digest as queued, and the queue archived the queued
    document while readers had the older build's (2026-12-18 review). The
    time is taken from the descriptor whose bytes match the state; without
    it, ``mtime`` is ``None``, and an entry stamped for that state waits
    (``_stamp_moved``): a failed lookup compared as a time had dropped a
    pending forecast (2026-12-18 review).
    Copies made with their times, as the rollback snapshot makes them, keep
    it.
    """
    if (state := _archive_state(history_path, issue)) is None:
        return None
    target = canonical_archive(history_path, issue)
    try:
        found = target.lstat()
        if not stat.S_ISREG(found.st_mode):
            return ArchiveObservation(state, None)
        opened, digest = _timed_digest(target)
    except (OSError,):  # noqa: B013 -- absent, or its time unknown
        return ArchiveObservation(state, None)
    if (opened.st_dev, opened.st_ino) != (found.st_dev, found.st_ino):
        return None  # replaced while read
    if digest != state:
        return None  # not the bytes the state was read from
    return ArchiveObservation(state, str(opened.st_mtime_ns))


def _timed_digest(target: Path) -> tuple[os.stat_result, str]:
    """The status and digest of ``target``, read through one descriptor."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(target, flags)
    try:
        opened = _file_time(descriptor)
        hasher = hashlib.sha256()
        while block := os.read(descriptor, 1 << 20):
            hasher.update(block)
    finally:
        os.close(descriptor)
    return opened, hasher.hexdigest()


def _file_time(descriptor: int) -> os.stat_result:
    """The status of an open archive: the time a stamp records."""
    return os.fstat(descriptor)


def _regular_digest(path: Path) -> str | None:
    """The digest of a regular file's bytes; ``None`` when it is not one."""
    if (signature := regular_signature(path)) is None:
        return None
    return hashlib.sha256(read_regular_bytes(path, signature)).hexdigest()


def queued_repairs(history_path: Path) -> tuple[HistoryRepair, ...]:
    """The repair queue in order, each document checked as a replay checks
    an archive; raises ``OSError`` when the queue cannot be listed.

    A document that does not parse or cannot give rows is malformed: its
    entry is returned without it, so it holds back only its own issue. It
    raised from inside every append, every hour (2026-12-18 review).
    """
    return tuple(_checked(repair) for repair in pending_repairs(history_path))


def _checked(repair: HistoryRepair) -> HistoryRepair:
    if repair.document is None:
        return repair
    try:
        forecast = Forecast.from_json(repair.document)
        validate_forecast_values(forecast)
        if _issue_key(forecast.issued_at) != repair.issue:
            raise ValueError(f"the document is not for {repair.issue}")
    except _DEFERRABLE as error:
        return repair._replace(
            document=None, error=f"malformed repair entry: {_cause(error)}"
        )
    return repair


def _entry_issue(repair: HistoryRepair) -> str | None:
    """The issue an entry holds back: from its content, else from its name."""
    if repair.issue is not None or repair.stem is None:
        return repair.issue
    return _archived_issue(Path(f"{repair.stem}.json"))


def _complete_repairs(path: Path, notify: Callable[[str], None]) -> set[str]:
    """Complete queued documents, in order; returns the issues still queued.

    An issue's entries run in order, each completing or, when a writer
    outside the queue served a document after it, dropped (``_superseded``),
    and each records that outcome durably before the next runs. They are
    removed only once every one of them ran, so an entry that waits still
    finds the entries ahead of it, whose documents its archive may now
    hold; one that ran never runs again, so a retry after a failed removal
    leaves the archive and the revisions alone. One that cannot run, is
    unreadable or malformed holds back its issue alone.

    Each attempt says why an issue waits, and records it on the issue's
    oldest entry for the alert: it showed only the error from when the
    entry was queued, and an unusable entry waited silently
    (2026-12-18 review).
    """
    waiting: set[str] = set()
    for issue, entries in _by_issue(queued_repairs(path)).items():
        if issue is None:
            # Nothing to hold back; the alert lists it.
            for entry in entries:
                notify(
                    f"cannot use history repair entry {entry.path.name}: {entry.error}"
                )
            continue
        outcomes, cause = _run_issue(path, entries)
        for outcome in outcomes:  # recorded, whatever happens next
            notify(outcome)
        if cause is not None:
            waiting.add(issue)
            notify(f"held back the queued history of {issue}: {cause}")
            _note(entries[0], cause, notify)
            continue
        if (kept := _remove_entries(entries)) is not None:
            # Every entry recorded its outcome, so the next attempt only
            # removes them; the entry records why it is still here, which
            # the alert showed as the error from when it was queued
            # (2026-12-18 review).
            entry, error = kept
            waiting.add(issue)
            notify(f"kept the finished queue entries of {issue}: {_cause(error)}")
            _note(
                entry,
                f"finished, but its queue entry could not be removed: {_cause(error)}",
                notify,
            )
        elif not outcomes:
            notify(f"removed the finished queue entries of {issue}")
    retire_held_back_notes(path)
    return waiting


def _note(entry: HistoryRepair, cause: str, notify: Callable[[str], None]) -> None:
    """Record why ``entry``'s issue waits, saying so when nothing could."""
    if (failure := note_attempt(entry, cause)) is not None:
        notify(f"could not record why {entry.issue} waits: {failure}")


def _remove_entries(
    entries: Sequence[HistoryRepair],
) -> tuple[HistoryRepair, OSError] | None:
    """Remove ``entries`` in order; the first one that stays, and why."""
    for entry in entries:
        try:
            remove_repair(entry)
        except (OSError,) as error:  # noqa: B013 -- the caller records it
            return entry, error
    return None


def _run_issue(
    path: Path, entries: Sequence[HistoryRepair]
) -> tuple[list[str], str | None]:
    """The outcome of each entry that ran now, in order, and what stopped
    them, if anything. An entry that already ran is skipped; one whose
    outcome cannot be recorded stops its issue, and runs again next time,
    harmlessly, as the newest document applied."""
    if (unusable := next((e for e in entries if e.document is None), None)) is not None:
        return [], f"unusable entry {unusable.path.name}: {unusable.error}"
    if (leftovers := _unrecorded_leftovers(entries)) is not None:
        return [], leftovers
    try:
        entries = _legacy_baselines(path, entries)
    except _DEFERRABLE as error:
        return [], _cause(error)
    outcomes: list[str] = []
    ahead = QueueAhead()
    for index, entry in enumerate(entries):
        recorded_entry = entry
        if recorded_entry.outcome is None:
            try:
                kind, message, written = _complete_repair(
                    path, recorded_entry, ahead, entries[index + 1 :]
                )
            except _DEFERRABLE as error:
                return outcomes, _cause(error)
            outcomes.append(message)
            try:
                record_outcome(recorded_entry, kind, archive_written=written)
            except (OSError, ValueError) as error:
                return outcomes, f"{kind}, but could not record that: {_cause(error)}"
            recorded_entry = _as_recorded(recorded_entry, kind, written)
        if recorded_entry.outcome == COMPLETED:
            ahead = _after(recorded_entry, ahead)
        elif recorded_entry.outcome == DROPPED:
            # A drop says the archive is no longer the queue's: an operator's
            # keeps it as another build's, and ``_superseded`` drops only
            # where ``ahead`` explains nothing in it (an archive it explains
            # without proof waits, ``_unproven``), so no evidence is lost.
            ahead = QueueAhead()
    return outcomes, None


def _unrecorded_leftovers(entries: Sequence[HistoryRepair]) -> str | None:
    """Why an issue waits for an operator: two or more of its entries were
    queued before entries were marked ``records_outcome``, and none
    recorded an outcome.

    The build that queued them may record no outcome, and may then have run
    them all and failed only to remove them; with two or more, the
    archive's digest cannot say how far it got: a retry rewrote B over the
    A that followed it, and recorded a dropped document after newer
    revisions (2026-12-18 review). An entry carries nothing that tells such
    a build from one that recorded outcomes before the marker existed and
    stopped at the first it could not record, of whose entries without one
    at most the first ran, so both wait (2026-12-18 reviews). One
    alone runs again harmlessly: its rows are already a revision, and it
    rewrites the document already archived.
    """
    unrecorded = [
        entry
        for entry in entries
        if not entry.records_outcome and entry.outcome is None
    ]
    if len(unrecorded) < 2:
        return None
    names = ", ".join(entry.path.name for entry in unrecorded)
    return (
        f"{len(unrecorded)} entries were queued by an earlier build, before"
        f' entries were marked "records_outcome" ({names}), so whether they ran'
        " cannot be told. If that build wrote an outcome on each entry it ran"
        " and stopped at the first it could not record, at most the first of"
        " these ran, completing or dropping, and running it again decides it"
        " again from the archive as it is now: set"
        ' "records_outcome": true on each. Otherwise drain them with that'
        " build until the queue is empty, or set each"
        ' one\'s "outcome" ("completed" or "dropped") if it ran, or'
        ' "records_outcome": true if it did not'
    )


def _by_issue(
    repairs: Sequence[HistoryRepair],
) -> dict[str | None, list[HistoryRepair]]:
    grouped: dict[str | None, list[HistoryRepair]] = {}
    for repair in repairs:
        grouped.setdefault(_entry_issue(repair), []).append(repair)
    return grouped


def _as_recorded(entry: HistoryRepair, kind: str, written: str | None) -> HistoryRepair:
    """``entry`` as ``record_outcome`` recorded it."""
    if written is None:
        return entry._replace(outcome=kind, archive_written=None, write_evidence=None)
    evidence = None if written == ARCHIVE_UNCHANGED else write_evidence_for(written)
    return entry._replace(
        outcome=kind, archive_written=written, write_evidence=evidence
    )


def _complete_repair(
    path: Path,
    repair: HistoryRepair,
    ahead: "QueueAhead",
    later: Sequence[HistoryRepair] = (),
) -> tuple[str, str, str | None]:
    """``repair``'s outcome, ``"completed"``, ``"dropped"`` or
    ``"recorded"`` (its rows, leaving the archive to an entry behind it),
    what to say, and for a completed one, what it wrote to the archive
    (``archive_written``), once the history and the archive it rests on are
    on disk.

    ``ahead`` is what the completed entries ahead of it did to the archive;
    ``later``, its issue's entries behind it. The staged file of a write is
    noted on the entry, with its time, before it is installed, so a repair
    interrupted after it still records it, and one whose install failed
    claims no file another build wrote (``_noted_install``).
    """
    document = cast(str, repair.document)
    forecast = Forecast.from_json(document)
    issue = cast(str, repair.issue)
    kind, reason = _superseded(path, repair, ahead, later) or (COMPLETED, "")
    if kind == DROPPED:
        _sync_issue(path, issue, completed=False)
        return (
            DROPPED,
            f"dropped the queued history of {repair.issue}: {reason}",
            None,
        )
    fresh = forecast_to_rows(forecast, serving_build=repair.serving_build)
    existing = load_history(path)
    same_issue = _issue_rows(existing, fresh)
    _record(path, existing, same_issue, forecast, fresh, document, archive=False)
    if kind == RECORDED:
        _sync_issue(path, issue, completed=False)
        return (
            RECORDED,
            f"recorded the queued history of {repair.issue} without archiving"
            f" it: {reason}",
            None,
        )
    digest = document_digest(document)
    installed: list[str] = []

    def note(staged: Path) -> None:
        stamp = f"{digest}@{_staged_time(staged)}"
        note_archive_write(repair, stamp)
        installed.append(stamp)

    _archive_document(forecast, path, document, note)
    # Complete only once the archive reads back as the document: beside a
    # corrupt legacy file, a repair said it completed and removed its entry
    # while the issue's archive stayed unusable (2026-12-18 review).
    archived = load_archived_document(path, cast(str, repair.issue))
    if archived is None or archived.forecast != forecast:
        raise ForecastArchiveError(
            f"the archive of {repair.issue} does not read back as its repaired document"
        )
    _sync_issue(path, issue, completed=True)
    return (
        COMPLETED,
        f"completed the queued history of {repair.issue} "
        f"(build {repair.serving_build or 'not recorded'})",
        installed[-1] if installed else _noted_install(repair, digest),
    )


def _staged_time(staged: Path) -> str:
    """The modification time, in nanoseconds, of a staged archive: the time
    it keeps once installed. Raises ``OSError`` when it cannot be read, and
    the archive is then not written."""
    return str(staged.stat().st_mtime_ns)


def _noted_install(repair: HistoryRepair, digest: str) -> str:
    """``archive_written`` for a repair that found its document archived:
    the file it noted installing, if this build noted one with its time
    (matching ``write_evidence_for(stamp)``); otherwise ``ARCHIVE_UNCHANGED``.
    An unversioned or earlier-build note proves no write (2026-12-19 review),
    so the next entry waits or is settled."""
    if (moment := _written_time(repair.archive_written, digest)) is None:
        return ARCHIVE_UNCHANGED
    stamp = f"{digest}@{moment}"
    if repair.write_evidence != write_evidence_for(stamp):
        return ARCHIVE_UNCHANGED
    return stamp


_NANOSECONDS = re.compile(r"0|-?[1-9]\d*", re.ASCII)


def _written_time(written: str | None, digest: str) -> str | None:
    """The time in ``written`` when it is exactly ``<digest>@<ns>``, the
    nanoseconds a canonical integer; ``None`` otherwise. Any suffix was
    once taken for a time, so a note reading ``<digest>@unreadable``
    vouched for the archive and dropped the next entry (2026-12-18
    review); it counts as no note."""
    stamped, at, moment = (written or "").partition("@")
    if stamped == digest and at and _NANOSECONDS.fullmatch(moment):
        return moment
    return None


def _sync_issue(history_path: Path, issue: str, *, completed: bool) -> None:
    """Flush the history, the issue's archive and both directories to disk.

    Both are replaced by renaming staged files, which a power loss can undo
    after the entry's outcome, written durably, reached the disk: the next
    drain then skipped the repair and removed its entry (2026-12-18
    review). A completed repair needs every one: each is opened directly,
    since ``Path.exists`` answers ``False`` for a file it cannot stat on
    Python 3.14, which skipped the history's flush (2026-12-18 review). A
    dropped one wrote nothing, and only a missing file is passed over.
    Raises ``OSError``, and the entry stays to run again.
    """
    if os.name != "posix":
        return
    archive = canonical_archive(history_path, issue)
    for target in (history_path, archive, archive.parent, history_path.parent):
        try:
            flush_to_storage(target)
        except (FileNotFoundError,):  # noqa: B013 -- named alone on purpose
            if completed:
                raise


def flush_to_storage(target: Path) -> None:
    """Flush ``target`` to stable storage: ``F_FULLFSYNC`` where the system
    offers it, since a plain ``fsync`` on macOS leaves the data in the
    drive's cache; ``fsync`` where the file system refuses it."""
    import fcntl  # noqa: PLC0415 -- POSIX only; Windows has no fcntl

    descriptor = os.open(target, os.O_RDONLY)
    try:
        if (full := getattr(fcntl, "F_FULLFSYNC", None)) is not None:
            try:
                fcntl.fcntl(descriptor, full)
            except (OSError,) as error:  # noqa: B013 -- unsupported here
                if error.errno not in _NO_FULL_FLUSH:
                    raise
            else:
                return
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _legacy_absent(entry: HistoryRepair) -> bool:
    """Queued as absent before legacy-named files were tracked, so a legacy
    file may have held the issue's archive then (``ARCHIVE_SCOPE``), and not
    yet run."""
    return (
        entry.archive_before == ARCHIVE_ABSENT
        and entry.archive_scope is None
        and entry.outcome is None
    )


def _legacy_baselines(
    path: Path, entries: Sequence[HistoryRepair]
) -> list[HistoryRepair]:
    """``entries``, those queued as absent before legacy files were tracked
    durably rebased on the legacy file's digest before anything seeds the
    canonical name.

    Round 11 (513dfb5) fingerprinted the canonical name alone, so it queued
    an issue archived only under a legacy name as absent. This build reads
    the legacy file there, took the difference for an outside writer, and
    dropped the queued document (2026-12-18 review). Every build writes the
    canonical name, so while it is still absent nothing served the issue
    since, and the legacy file is what was archived when the entry was
    queued. Seeding then deletes it, so the entry must name its digest
    first; one that cannot be rewritten waits. The archive reader validates
    the legacy file first: rebased on a corrupt one, a repair completed
    beside it and the issue's archive stayed unusable (2026-12-18 review).
    Once the canonical name exists, ``_superseded`` decides.
    """
    if not any(_legacy_absent(entry) for entry in entries):
        return list(entries)
    issue = cast(str, entries[0].issue)
    target = path.parent / "served_forecasts" / _archive_name(issue)
    if target.exists() or target.is_symlink():
        return list(entries)
    if load_archived_document(path, issue) is None:  # raises when unusable
        return list(entries)
    if (state := _archive_state(path, issue)) in (None, ARCHIVE_ABSENT):
        raise ForecastArchiveUnreadableError(f"cannot read the archive of {issue}")
    return [
        rebaseline(entry, cast(str, state)) if _legacy_absent(entry) else entry
        for entry in entries
    ]


def _superseded(
    path: Path,
    repair: HistoryRepair,
    ahead: "QueueAhead",
    later: Sequence[HistoryRepair] = (),
) -> tuple[str, str] | None:
    """``None`` when ``repair`` completes; otherwise its outcome and why:
    dropped when a writer outside the queue served its issue after it, or
    recorded without archiving when an entry behind it settles it.
    ``ahead`` is what the completed entries ahead of it did to the archive,
    and ``later`` its issue's entries behind it.

    Every append completes the queue first, queues a document behind any
    pending one of its issue, and queues under the history lock, so only a
    writer that ignores the queue (an older build) can serve a document
    after a queued one, and every build rewrites the issue's archive when it
    does, even for a document that adds no rows. So the archive must still
    hold what it held when the entry was queued, this document, or the one
    the queue last archived ahead of it. None behind it has run: an entry
    records its outcome before the next runs, and one that ran never runs
    again, so a retry after a failed removal cannot mistake a later queued
    document for an outside writer. Counting every queued document of the
    issue instead let an earlier entry rewrite a later archive, and record a
    dropped document after newer revisions; counting a dropped entry ahead,
    which archived nothing, let an outside writer serving its document be
    replaced (2026-12-18 reviews). Revision numbers could not see a reissue that
    added no rows, and an entry without one replaced the newer archive
    (2026-12-18 review).

    An entry queued while its archive could not be read cannot tell, and
    completes; the rollback runbook keeps older builds off the queue's
    history. An older build serving again exactly the document archived
    when the entry was queued shows only in the archive's modification time
    (``_stamp_moved``), and is seen when the entry recorded it; one serving
    again the document the queue last archived ahead of it is seen when the
    queue recorded a proven write with its time (``_left_by_queue``), as
    long as the modification time changed. Where the archive holds what the
    last completed entry ahead left there with no write this build proved
    (``_unproven``), the entry waits for an operator, or is settled by an
    entry behind it, even when its own stamp moved: an earlier build that
    drained A, B, then A again rewrote A itself, and its record of that
    write looks like another build serving A (2026-12-19 review).

    An entry queued as absent before legacy files were tracked
    (``_legacy_absent``) cannot tell either, once the canonical name exists:
    a round-11 retry that copied a legacy file there and then failed looks
    like another build serving the issue, and dropping it lost the queued
    document (2026-12-18 review). It waits, flagged, for an operator
    (``AmbiguousRepairError``).
    """
    if repair.archive_before is None:
        return None
    issue = cast(str, repair.issue)
    if (observed := _observe_archive(path, issue)) is None:
        raise ForecastArchiveUnreadableError(f"cannot read the archive of {issue}")
    current = observed.state
    if current == document_digest(cast(str, repair.document)):
        return None
    rewritten = (
        current == repair.archive_before and _stamp_moved(repair, observed) is True
    )
    if current == repair.archive_before and not rewritten:
        return None
    left = _left_by_queue(ahead.write, observed, issue)
    if left and not ahead.legacy:
        return None
    if current != repair.archive_before and _unproven(ahead, current, left=left):
        return _held_unproven(repair, observed, later, legacy=left)
    # A copy whose bytes were read when queued, but not their time, came
    # before any different document found now (2026-12-18 review).
    if repair.baseline_unread and (rewritten or not repair.time_unread):
        if (settling := _settling(later, observed)) is not None:
            return RECORDED, _settled_by(settling)
        raise AmbiguousRepairError(
            f"{repair.path.name} was served again while the archive of {issue},"
            " or its time, could not be read, so whether it came before or after"
            f" the archive's document ({current}) cannot be told"
            + (" (the archive was rewritten since)" if rewritten else "")
            + _unsettled(later, observed)
            + ". If it was served last, merge "
            + _override(archive_before=current, archive_stamp=None)
            + " into it to complete it; otherwise merge "
            + _override(outcome=DROPPED)
            + " into it to keep the archive"
        )
    if rewritten:
        # Its own stamp moved, but the entry ahead may have moved it: an
        # earlier build draining A, B, then A again rewrote A itself, and
        # dropping the entry behind lost the newest forecast (2026-12-19
        # review).
        if _rewritten_by_queue(ahead, current, left=left):
            return _held_unproven(repair, observed, later, legacy=left)
        return DROPPED, SERVED_AGAIN
    if _legacy_absent(repair):
        raise AmbiguousRepairError(
            f"{repair.path.name} was queued before legacy-named archives were"
            f" tracked, and the archive of {issue} changed since: a copy of a"
            " legacy file and another build's document look alike. Merge "
            + _override(archive_before=current, archive_stamp=None)
            + " into it to complete it, or "
            + _override(outcome=DROPPED)
            + " to keep the archive"
        )
    return DROPPED, OUTSIDE_WRITER


OUTSIDE_WRITER = (
    "a document served outside the queue replaced its archive after it was queued"
)
SERVED_AGAIN = (
    "a writer outside the queue served the issue again after it was queued:"
    " its archive holds the same bytes, rewritten since"
)


def _left_by_queue(
    wrote_last: "ArchiveObservation | None", observed: ArchiveObservation, issue: str
) -> bool:
    """Whether the archive is as the queue's last write left it: the same
    digest and, when that write recorded one, the same time.

    Only a write counts: an entry that completed because the archive
    already held its document wrote nothing, and counting it let the next
    entry skip its own stamp and replace a document an older build had
    served again (2026-12-18 review). The time also shows an older build
    serving that document again byte for byte, when it changed. A write
    recorded without a time, by an earlier build, matches on its digest
    alone; an earlier build's record proves no write (``QueueAhead``)."""
    if wrote_last is None or observed.state != wrote_last.state:
        return False
    if wrote_last.mtime is None:
        return True
    if observed.mtime is None:
        raise ForecastArchiveUnreadableError(
            f"cannot read the time of the archive of {issue}"
        )
    return observed.mtime == wrote_last.mtime


def _unproven(ahead: "QueueAhead", current: str, *, left: bool) -> bool:
    """Whether the archive holds the document of the last completed entry
    ahead, as it left it, with no write this build proved: it matches an
    earlier build's record of the write (``left``; this build's own records
    decide before this), or that entry recorded no write at all
    (``ahead.unwritten``). The queue may have written it, or another build
    served it; nothing in the queue tells which, so ``_superseded`` holds an
    entry that would otherwise replace it."""
    return left or current == ahead.unwritten


def _rewritten_by_queue(ahead: "QueueAhead", current: str, *, left: bool) -> bool:
    """Whether the last completed entry ahead may have rewritten the
    archive's document, the one an entry was queued against, with no write
    this build proved: an earlier build recorded that write (``left``), or a
    no-op ahead followed another document in the archive
    (``QueueAhead.after_another``), so an earlier build running it may have
    written its document back, interrupted before it recorded that. Dropped as served
    again, the entry behind an earlier build's A, B, then A again lost the
    newest forecast (2026-12-19 review). A no-op that followed no other
    document wrote nothing: every queue build writes the archive only when
    its text differs, so a rewrite then is another build's."""
    return left or (current == ahead.unwritten and ahead.after_another)


def _held_unproven(
    repair: HistoryRepair,
    observed: ArchiveObservation,
    later: Sequence[HistoryRepair],
    *,
    legacy: bool,
) -> tuple[str, str]:
    """``repair`` recorded without archiving when an entry behind it
    settles it (``_settling``); otherwise raises ``AmbiguousRepairError``
    with the JSON that completes it or keeps the archive."""
    if (settling := _settling(later, observed)) is not None:
        return RECORDED, _settled_by(settling)
    issue, current = cast(str, repair.issue), observed.state
    raise AmbiguousRepairError(
        _unproven_message(repair, issue, current, legacy=legacy)
        + _unsettled(later, observed)
        + ". If the queue wrote it, merge "
        + _override(archive_before=current, archive_stamp=None)
        + " into it to complete it; otherwise merge "
        + _override(outcome=DROPPED)
        + " into it to keep the archive"
    )


def _unproven_message(
    repair: HistoryRepair, issue: str, current: str, *, legacy: bool
) -> str:
    """Why ``repair`` waits for an operator, finding the document of the
    last entry ahead of it archived: where it expected another, or the
    document it was queued against, rewritten since."""
    held = (
        f"{repair.path.name} finds the archive of {issue} holding the document"
        f" of the last completed entry ahead of it ({current}), "
    )
    if current == repair.archive_before:
        held += "rewritten since it was queued against those bytes, "
    if legacy:
        return held + (
            "whose write an earlier build recorded: that build could record"
            " another build's file as its own, after an install that failed"
            " or was interrupted, so the record cannot tell the queue's write"
            " from another build serving that document"
        )
    return held + (
        "which recorded no write it made: a repair interrupted before it could"
        " record its write, by a build that did not note writes with their"
        " time, looks like another build serving that document"
    )


def _settled_by(settling: HistoryRepair) -> str:
    return (
        f"{settling.path.name}, served after it with nothing served since,"
        " archives the issue"
    )


class QueueAhead(NamedTuple):
    """What the completed entries ahead of one, in its issue, left in the
    archive: ``write``, the queue's write that the last of them found or
    left there, with ``legacy`` when an earlier build recorded it (proving
    no write: ``WRITE_EVIDENCE``), or ``unwritten``, the digest of the last
    of them when it completed without a write and no write of its document
    precedes it, with ``after_another`` when the entry before it found or
    left another document in the archive, so an earlier build running the
    no-op may have written its document back, unrecorded
    (``_rewritten_by_queue``). Each holds only while no entry completed a
    different document since: every completed entry found or left its
    document in the archive, so the archive holding an earlier one again
    shows another build serving it. Carried past a write of another
    document, a no-op held an entry that an older build serving the no-op's
    document again should drop (2026-12-18 review)."""

    write: ArchiveObservation | None = None
    legacy: bool = False
    unwritten: str | None = None
    after_another: bool = False

    def document(self) -> str | None:
        """The document the last completed entry found or left in the
        archive, when one is known."""
        return self.write.state if self.write is not None else self.unwritten


def _after(entry: HistoryRepair, ahead: QueueAhead) -> QueueAhead:
    """``ahead`` once completed ``entry`` ran."""
    digest = document_digest(cast(str, entry.document))
    written = entry.archive_written
    if (moment := _written_time(written, digest)) is not None:
        stamp = f"{digest}@{moment}"
        return QueueAhead(
            ArchiveObservation(digest, moment),
            legacy=entry.write_evidence != write_evidence_for(stamp),
        )
    if written is None or written == digest:  # an earlier build's, untimed
        return QueueAhead(ArchiveObservation(digest, None), legacy=True)
    if (
        written == ARCHIVE_UNCHANGED
        and ahead.write is not None
        and ahead.write.state == digest
    ):
        return ahead  # it found the queue's write of its document
    prior = ahead.document()
    # unchanged, or a malformed record
    return QueueAhead(
        unwritten=digest, after_another=prior is not None and prior != digest
    )


def _override(**fields: object) -> str:
    """Fields to merge into an entry, as JSON: setting ``archive_before``
    alone left a stamp for the same state in force, and the hold repeated
    (2026-12-18 review)."""
    return json.dumps(fields)


def _stamp_moved(entry: HistoryRepair, observed: ArchiveObservation) -> bool | None:
    """Whether the archive was written since ``entry`` stamped it holding
    what it holds now; ``None`` without such a stamp. When ``entry`` has
    one, the time must be known: a lookup that failed is no rewrite
    (2026-12-18 review), so the archive counts as unreadable."""
    if entry.archive_stamp is None:
        return None
    stamped, _, moment = entry.archive_stamp.rpartition("@")
    if stamped != observed.state:
        return None
    if observed.mtime is None:
        raise ForecastArchiveUnreadableError(
            f"cannot read the time of the archive of {entry.issue}"
        )
    return observed.mtime != moment


def _settling(
    later: Sequence[HistoryRepair], observed: ArchiveObservation
) -> HistoryRepair | None:
    """The first entry behind an unread copy, or behind one held for a
    document an entry ahead left without proven write evidence (``_unproven``),
    still to run,
    queued with the archive read as it is now, and with evidence that nothing served the
    issue since: no archive at all, or one whose time is the one it
    recorded. It was served after the archive's document and after the
    copy, and archives the issue after it, so the copy records its rows
    and leaves the archive to it. Every entry behind counts: stopping at
    the first whose digest matched hid a later one's evidence
    (2026-12-18 review).

    Held regardless, the copy stopped that entry, and stations scored the
    older build's document while the published file held the newer one;
    dropped, a different document lost its revision; settled on the digest
    alone, an older build serving its document again byte for byte went
    unseen; completed, its archive replaced the older build's when the
    settling entry then failed (2026-12-18 reviews)."""
    for entry in _reading(later, observed.state):
        if observed.state == ARCHIVE_ABSENT or _stamp_moved(entry, observed) is False:
            return entry
    return None


def _reading(later: Sequence[HistoryRepair], state: str) -> list[HistoryRepair]:
    """The entries behind, still to run, queued with the archive read as
    ``state``."""
    return [
        entry
        for entry in later
        if entry.outcome is None
        and not entry.baseline_unread
        and entry.archive_before == state
    ]


def _unsettled(later: Sequence[HistoryRepair], observed: ArchiveObservation) -> str:
    """Why the entries behind an unread copy do not settle it."""
    if not (candidates := _reading(later, observed.state)):
        return ""
    entry = candidates[-1]
    why = (
        "the archive was written again since"
        if _stamp_moved(entry, observed)
        else "it recorded no archive time to show nothing served it since"
    )
    return (
        f"; {entry.path.name}, served after it, read the archive as it is now,"
        f" but {why}, so an older build may have served its document again"
    )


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


def load_history(path: Path | bytes) -> pl.DataFrame:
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
