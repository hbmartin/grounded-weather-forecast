"""Calibration of the served 90% bands, as readers received them.

``verify_history`` scores each release cohort separately, which keeps the
attribution exact but leaves each cell with about a day of issues. Interval
coverage needs more than that to mean anything, so this module pools the
recent window across releases per slice, counts the distinct hours and local
days behind each estimate, and puts a calendar-day block-bootstrap interval
on the pooled coverage. The per-release breakdown stays alongside it so a
change in calibration can be tied to the release that introduced it.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from grounded_weather_forecast.contracts import daily_variable, hourly_variable
from grounded_weather_forecast.leads import lead_order_expr
from grounded_weather_forecast.metrics.resampling import (
    BLOCK_DAYS,
    INTERVAL_LEVEL,
    calendar_block_interval,
)
from grounded_weather_forecast.reports.render import frame_to_markdown
from grounded_weather_forecast.reports.verification import interval_metrics
from grounded_weather_forecast.storage import atomic_write_text

WINDOW = timedelta(days=30)
RELEASE_WINDOW = timedelta(days=14)
MIN_DAYS = 7
ALL_LEADS = "all"
REPORT_NAME = "served_intervals.md"
# The series the public feed draws as ranges; the per-release lead-bucket
# table is limited to them so the report stays readable.
DETAIL_SERIES = (("hourly", "temp_c"), ("hourly", "temp_f"), ("hourly", "humidity_pct"))
_SLICE = ("product", "variable", "truth_semantics", "lead_bucket")
_COUNT_SCHEMA = {
    "pairs": pl.Int64(),
    "valid_times": pl.Int64(),
    "valid_days": pl.Int64(),
}
_RATE_SCHEMA = {
    "coverage90": pl.Float64(),
    "coverage90_time_weighted": pl.Float64(),
    "below90": pl.Float64(),
    "above90": pl.Float64(),
    "width90_median": pl.Float64(),
}
POOLED_SCHEMA = pl.Schema(
    {
        **dict.fromkeys(_SLICE, pl.String()),
        **_COUNT_SCHEMA,
        **_RATE_SCHEMA,
        "coverage90_low": pl.Float64(),
        "coverage90_high": pl.Float64(),
        "status": pl.String(),
    }
)
RELEASE_SCHEMA = pl.Schema(
    {
        "release_id": pl.String(),
        "first_issued_at": pl.Datetime("us", "UTC"),
        **dict.fromkeys(_SLICE, pl.String()),
        **_COUNT_SCHEMA,
        **_RATE_SCHEMA,
        "status": pl.String(),
    }
)


@dataclass(frozen=True, slots=True)
class ServedIntervalSummary:
    """Pooled and per-release band calibration over one recent window."""

    pooled: pl.DataFrame
    by_release: pl.DataFrame
    window_start: datetime
    now: datetime

    @property
    def is_empty(self) -> bool:
        return self.pooled.is_empty()


def _banded(scored: pl.DataFrame) -> pl.DataFrame:
    return scored.filter(
        pl.col("q05").is_not_null()
        & pl.col("q95").is_not_null()
        & pl.col("y_true").is_finite()
    )


def _with_all_leads(banded: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(
        [banded, banded.with_columns(pl.lit(ALL_LEADS).alias("lead_bucket"))]
    )


def _cell(rows: pl.DataFrame) -> dict[str, object]:
    metrics = interval_metrics(rows)
    days = rows["valid_day"].n_unique()
    return {
        "pairs": rows.height,
        "valid_times": rows["valid_time"].n_unique(),
        "valid_days": days,
        "status": "ok" if days >= MIN_DAYS else "thin",
    } | {name: metrics[name] for name in _RATE_SCHEMA}


def _coverage_interval(rows: pl.DataFrame) -> tuple[float, float] | None:
    per_day = (
        rows.with_columns(
            (
                (pl.col("y_true") >= pl.col("q05"))
                & (pl.col("y_true") <= pl.col("q95"))
            ).alias("_inside")
        )
        .group_by("valid_day")
        .agg(pl.col("_inside").sum().alias("hits"), pl.len().alias("pairs"))
        .sort("valid_day")
    )
    return calendar_block_interval(
        per_day["valid_day"].to_list(),
        per_day["hits"].cast(pl.Float64).to_list(),
        per_day["pairs"].cast(pl.Float64).to_list(),
    )


def _pooled(banded: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for key, cell in (
        _with_all_leads(banded).partition_by(list(_SLICE), as_dict=True).items()
    ):
        summary: dict[str, object] = dict(
            zip(_SLICE, (str(part) for part in key), strict=True)
        )
        summary |= _cell(cell)
        bounds = _coverage_interval(cell) if summary["status"] == "ok" else None
        summary["coverage90_low"], summary["coverage90_high"] = bounds or (None, None)
        rows.append(summary)
    return pl.DataFrame(rows, schema=POOLED_SCHEMA).sort(
        "product", "variable", "truth_semantics", lead_order_expr()
    )


def release_first_issues(history: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """Find the first recorded issue, including rows without matching truth or bands."""
    return (
        history.filter(pl.col("issued_at") <= now)
        .drop_nulls("release_id")
        .group_by("release_id")
        .agg(pl.col("issued_at").min().alias("first_issued_at"))
    )


def _by_release(
    banded: pl.DataFrame, first_issue: pl.DataFrame, since: datetime
) -> pl.DataFrame:
    recent = (
        banded.drop_nulls("release_id")
        .join(first_issue, on="release_id", how="left")
        .filter(pl.col("first_issued_at") >= since)
    )
    rows: list[dict[str, object]] = []
    keys = ["release_id", "first_issued_at", *_SLICE]
    for key, cell in _with_all_leads(recent).partition_by(keys, as_dict=True).items():
        identity = dict(zip(keys, key, strict=True))
        rows.append(identity | _cell(cell))
    return pl.DataFrame(rows, schema=RELEASE_SCHEMA).sort(
        [
            "first_issued_at",
            "product",
            "variable",
            "truth_semantics",
            lead_order_expr(),
        ],
        descending=[True, False, False, False, False],
    )


def served_interval_summary(
    scored: pl.DataFrame, *, now: datetime, first_issues: pl.DataFrame | None = None
) -> ServedIntervalSummary:
    """Pool the last ``WINDOW`` of issues; break out releases from ``RELEASE_WINDOW``.

    ``scored`` is ``verification.scored_history`` output. Only rows with a
    usable band and a finite observation count toward a cell's pairs.
    """
    window_start = now - WINDOW
    banded = _banded(
        scored.filter(
            (pl.col("issued_at") >= window_start) & (pl.col("issued_at") <= now)
        )
    )
    if banded.is_empty():
        return ServedIntervalSummary(
            pl.DataFrame(schema=POOLED_SCHEMA),
            pl.DataFrame(schema=RELEASE_SCHEMA),
            window_start,
            now,
        )
    starts = release_first_issues(scored, now) if first_issues is None else first_issues
    return ServedIntervalSummary(
        _pooled(banded),
        _by_release(banded, starts, now - RELEASE_WINDOW),
        window_start,
        now,
    )


def variable_unit(product: str, variable: str) -> str:
    """The stored metric unit of a served variable, or an empty string."""
    if variable == "temp_f":
        return "°F"
    if variable == "humidity_pct":
        return "percentage points"
    for lookup in (
        (daily_variable, hourly_variable)
        if product == "daily"
        else (hourly_variable, daily_variable)
    ):
        try:
            return lookup(variable).unit
        except KeyError:
            continue
    return ""


def _percent(value: object) -> str:
    return f"{value:.1%}" if isinstance(value, float) else "—"


def _range(low: object, high: object) -> str:
    if isinstance(low, float) and isinstance(high, float):
        return f"{low:.1%}–{high:.1%}"
    return "—"


def _width(value: object, unit: str) -> str:
    return f"{value:.2f} {unit}".rstrip() if isinstance(value, float) else "—"


def _display(frame: pl.DataFrame, *, interval: bool) -> pl.DataFrame:
    """Format rates as percentages and widths with units for markdown."""
    rows: list[dict[str, object]] = []
    for row in frame.iter_rows(named=True):
        unit = variable_unit(str(row["product"]), str(row["variable"]))
        shown: dict[str, object] = {
            key: row[key] for key in ("release_id", "first_issued_at") if key in row
        } | {key: row[key] for key in _SLICE}
        shown |= {
            "pairs": f"{row['pairs']:,}",
            "valid times": f"{row['valid_times']:,}",
            "days": row["valid_days"],
            "inside": _percent(row["coverage90"]),
            "inside (hour-weighted)": _percent(row["coverage90_time_weighted"]),
        }
        if interval:
            shown[f"{INTERVAL_LEVEL:.0%} CI"] = _range(
                row["coverage90_low"], row["coverage90_high"]
            )
        shown |= {
            "below": _percent(row["below90"]),
            "above": _percent(row["above90"]),
            "median width": _width(row["width90_median"], unit),
        }
        shown["status"] = row["status"]
        rows.append(shown)
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _render_track(summary: ServedIntervalSummary) -> str:
    pooled = summary.pooled
    all_leads = pooled.filter(pl.col("lead_bucket") == ALL_LEADS)
    by_lead = pooled.filter(pl.col("lead_bucket") != ALL_LEADS)
    detail = summary.by_release.filter(
        pl.any_horizontal(
            (pl.col("product") == product) & (pl.col("variable") == variable)
            for product, variable in DETAIL_SERIES
        )
    )
    releases = summary.by_release.filter(pl.col("lead_bucket") == ALL_LEADS)
    parts = [
        (
            f"Forecasts issued {summary.window_start:%Y-%m-%d %H:%M} to "
            f"{summary.now:%Y-%m-%d %H:%M} UTC, scored against station truth. "
            "A pair is one served forecast and its observation. Valid times and "
            "days count distinct forecast targets and local valid dates: many "
            "issues predict the same hour, so days are the honest sample size. "
            "Inside is the share of observations within the 5th–95th "
            "percentile band (nominal 90%); hour-weighted gives each valid "
            "hour equal weight. Below and above are one-sided misses (nominal "
            f"5% each). The CI resamples {BLOCK_DAYS}-day calendar blocks. "
            f"Cells with fewer than {MIN_DAYS} days are marked thin.\n"
        ),
        "\n### All lead times by variable\n",
        frame_to_markdown(_display(all_leads, interval=True)),
        "\n### By lead bucket\n",
        frame_to_markdown(_display(by_lead, interval=True)),
        "\n### By release, all lead times\n",
        frame_to_markdown(_display(releases, interval=False)),
        "\n### By release and lead bucket for temperature and humidity\n",
        frame_to_markdown(
            _display(detail.filter(pl.col("lead_bucket") != ALL_LEADS), interval=False)
        ),
    ]
    return "\n".join(parts)


def render_served_intervals(
    local: ServedIntervalSummary, public: ServedIntervalSummary | None = None
) -> str:
    parts = [
        "# Served 90% interval calibration\n",
        "## Local forecast history\n",
        "Local forecast emissions scored against station truth. The local ledger keeps point and interval counts per cohort.\n",
        _render_track(local),
        "\n## Confirmed Open Sun coverage\n",
    ]
    if public is None:
        parts.append(
            "Pending public evidence. Publication archive is not configured.\n"
        )
    elif public.is_empty:
        parts.append(
            "Pending public evidence. No archived public bands have matching station truth in this window.\n"
        )
    else:
        parts.append(
            "Hourly bounds from verified public payloads scored against station truth. Each issue uses its earliest verified publication.\n"
        )
        parts.append(_render_track(public))
    return "\n".join(parts)


def write_served_interval_report(
    reports_dir: Path,
    summary: ServedIntervalSummary,
    public: ServedIntervalSummary | None = None,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / REPORT_NAME
    atomic_write_text(render_served_intervals(summary, public), path)
    return path


def summary_lines(
    summary: ServedIntervalSummary,
    product: str = "hourly",
    *,
    label: str = "local forecast history",
) -> list[str]:
    """One log line per variable of ``product``, pooled over all lead times."""
    lines: list[str] = []
    rows = summary.pooled.filter(
        (pl.col("product") == product) & (pl.col("lead_bucket") == ALL_LEADS)
    )
    for row in rows.iter_rows(named=True):
        unit = variable_unit(product, str(row["variable"]))
        thin = " (thin)" if row["status"] != "ok" else ""
        lines.append(
            f"served 90% band {product} {row['variable']} ({row['truth_semantics']}): "
            f"{_percent(row['coverage90'])} inside "
            f"[CI {_range(row['coverage90_low'], row['coverage90_high'])}], "
            f"{_percent(row['below90'])} below, {_percent(row['above90'])} above, "
            f"median width {_width(row['width90_median'], unit)}; "
            f"{row['valid_days']} days, {row['valid_times']:,} valid times, "
            f"{row['pairs']:,} pairs{thin} [{label}]"
        )
    return lines
