"""Join archived, confirmed public hourly bands to station truth."""

from collections.abc import Iterable
from datetime import datetime, timedelta
from itertools import chain
from typing import Any

import polars as pl

from grounded_weather_forecast.config import PublicationArchiveConfig
from grounded_weather_forecast.contracts import TruthSemantics, truth_col
from grounded_weather_forecast.leads import hourly_bucket_expr
from grounded_weather_forecast.reports.served_intervals import (
    WINDOW,
    ServedIntervalSummary,
    release_first_issues,
    served_interval_summary,
)
from grounded_weather_forecast.reports.verification import SCORED_SCHEMA
from grounded_weather_forecast.serve.publications import (
    Publication,
    PublicationEntry,
    PublicationIndexMismatchError,
    PublicationScan,
    publication_index,
)
from grounded_weather_forecast.shadow_artifacts import (
    EvidenceError,
    finite_number,
    object_value,
    required_string,
    timestamp,
)

_VARIABLES = (("temp_f", "temp_c", "F"), ("humidity_pct", "humidity_pct", "percent"))
_ISSUE_SCHEMA = {"release_id": pl.String, "issued_at": pl.Datetime("us", "UTC")}


def _strings(record: dict[str, Any], name: str) -> dict[str, Any]:
    return object_value(record.get(name, {}), name)


def _release_issues(entries: Iterable[PublicationEntry]) -> pl.DataFrame:
    pairs = [
        (release, entry.issued_at) for entry in entries for release in entry.release_ids
    ]
    return pl.DataFrame(pairs, schema=_ISSUE_SCHEMA, orient="row")


def _band_rows(publication: Publication) -> list[dict[str, Any]]:
    doc = publication.document
    units = _strings(doc, "units")
    semantics = _strings(doc, "truth_semantics")
    rows = []
    valid_times = set()
    for value in doc["hourly"]:
        row = object_value(value, "public hourly row")
        valid = timestamp(required_string(row.get("valid_time"), "public valid hour"))
        if valid in valid_times:
            raise EvidenceError("duplicate public valid hour")
        valid_times.add(valid)
        quantiles = _strings(row, "quantiles")
        for public, _, unit in _VARIABLES:
            if units.get(public) != unit or semantics.get(public) not in (
                "mean",
                "inst",
            ):
                continue
            grid = quantiles.get(public)
            if not isinstance(grid, dict):
                continue
            lower, upper = grid.get("0.05"), grid.get("0.95")
            if not (finite_number(lower) and finite_number(upper) and lower <= upper):
                continue
            rows.append(
                {
                    "product": "hourly",
                    "variable": public,
                    "truth_semantics": semantics[public],
                    "release_id": _strings(row, "release_ids").get(public),
                    "issued_at": publication.issued_at,
                    "valid_time": valid,
                    "lead_hours": (valid - publication.issued_at) / timedelta(hours=1),
                    "q05": lower,
                    "q95": upper,
                }
            )
    return rows


def _match_truth(
    rows: list[dict[str, Any]], hourly: pl.DataFrame, timezone: str
) -> pl.DataFrame:
    bands = pl.DataFrame(rows, schema={key: SCORED_SCHEMA[key] for key in rows[0]})
    matched = []
    for (variable, semantics), group in bands.partition_by(
        ["variable", "truth_semantics"], as_dict=True
    ).items():
        source = "temp_c" if variable == "temp_f" else "humidity_pct"
        column = truth_col(source, TruthSemantics(str(semantics)))
        if column not in hourly.columns:
            continue
        observed = pl.col(column)
        if variable == "temp_f":
            observed = observed * 1.8 + 32
        matched.append(
            group.join(
                hourly.select(
                    pl.col("valid_hour").alias("valid_time"), observed.alias("y_true")
                ),
                on="valid_time",
                how="inner",
            )
        )
    if not matched:
        return pl.DataFrame(schema=SCORED_SCHEMA)
    return pl.concat(matched).with_columns(
        hourly_bucket_expr(pl.col("lead_hours")).alias("lead_bucket"),
        pl.col("valid_time")
        .dt.convert_time_zone(timezone)
        .dt.date()
        .alias("valid_day"),
    )


def public_interval_summary(
    config: PublicationArchiveConfig,
    hourly: pl.DataFrame,
    *,
    timezone: str,
    now: datetime,
) -> tuple[ServedIntervalSummary, list[str], str | None]:
    """Score window bands and retry once if the index disagrees with the archive."""
    rows, starts, rejected, index_error = _archive_bands(config, now)
    scored = (
        _match_truth(rows, hourly, timezone)
        if rows
        else pl.DataFrame(schema=SCORED_SCHEMA)
    )
    summary = served_interval_summary(scored, now=now, first_issues=starts)
    return summary, rejected, index_error


def _archive_bands(
    config: PublicationArchiveConfig, now: datetime
) -> tuple[list[dict[str, Any]], pl.DataFrame, list[str], str | None]:
    try:
        with publication_index(config) as index:
            scan = index.scan(now, rebuild=False)
            try:
                rows, starts, rejected, unreadable = _window_bands(
                    scan, now, rebuild_on_mismatch=True
                )
            except (PublicationIndexMismatchError,):  # noqa: B013 -- start over
                scan = index.scan(now, rebuild=True)
                rows, starts, rejected, unreadable = _window_bands(
                    scan, now, rebuild_on_mismatch=False
                )
            return rows, starts, rejected, index.save(scan, unreadable)
    except (OSError, ValueError) as error:
        return [], release_first_issues(_release_issues(()), now), [str(error)], None


def _window_bands(
    scan: PublicationScan, now: datetime, *, rebuild_on_mismatch: bool
) -> tuple[list[dict[str, Any]], pl.DataFrame, list[str], set[str]]:
    since = now - WINDOW
    rows: list[dict[str, Any]] = []
    selected: list[PublicationEntry] = []
    rejected = list(scan.rejected)
    unreadable: set[str] = set()
    for publication in scan.publications(
        since,
        now,
        selected=selected,
        rejected=rejected,
        rebuild_on_mismatch=rebuild_on_mismatch,
        unreadable=unreadable,
    ):
        try:
            rows.extend(_band_rows(publication))
        except (EvidenceError,) as error:  # noqa: B013 -- isolate an invalid public issue
            rejected.append(f"{publication.commit}: {error}")
    starts = release_first_issues(
        _release_issues(chain(scan.historical_entries(since), selected)), now
    )
    return rows, starts, rejected, unreadable
