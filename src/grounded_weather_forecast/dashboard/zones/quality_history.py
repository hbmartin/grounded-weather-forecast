"""Zone H: quality over time, read from the artifacts/history ledgers.

Every panel is a trend view over a ledger the nightly report
maintains (``reports/evidence.py``). Unavailable history gets an informational
placeholder. Unreadable ledger files surface separately through
``unreadable_artifacts``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median

import polars as pl

from grounded_weather_forecast.dashboard.charts import bar_chart, line_chart
from grounded_weather_forecast.dashboard.context import DashboardContext
from grounded_weather_forecast.dashboard.copy import PANEL_COPY, ZONE_INTROS
from grounded_weather_forecast.dashboard.derive import Derived
from grounded_weather_forecast.dashboard.model import (
    Panel,
    PanelStatus,
    Stat,
    TableSpec,
    Zone,
)
from grounded_weather_forecast.dashboard.zones.common import empty_panel, fmt
from grounded_weather_forecast.reports.served_comparison import BACKTEST_PROVENANCE
from grounded_weather_forecast.selection_decisions import without_recorded_overflow

_MAX_SERIES = 8
_MAX_POINTS = 60
_TOP_PAIRS = 6
_DIFF_ROWS = 20
_CHURN_AMBER = 0.30
_CHURN_RED = 0.60
_TREND_AMBER = 1.15
_GAP_AMBER_DAYS = 4
_AGREE_AMBER = 0.80
_MIN_TREND_N = 8
_COVERAGE_TARGET = 0.80
_COVERAGE_AMBER = 0.10
_COVERAGE_BOUNDARY_TOLERANCE = 1e-9
_QUALITY_MAX_AGE = timedelta(hours=72)
_EVALUATION_KEYS = ("evaluation_created_at", "evaluation_id")
_TREND_IDENTITY = ("product", "variable")
_VARIABLE_EVALUATION = (*_TREND_IDENTITY, *_EVALUATION_KEYS)
_COVERAGE_IDENTITY = (*_TREND_IDENTITY, "method_id")
_TREND_KEYS = (*_EVALUATION_KEYS, *_TREND_IDENTITY, "config_fingerprint", "window")
_BUCKET_KEYS = ("truth_semantics", "lead_bucket")
_BUCKET_SCOPE = (*_TREND_IDENTITY, "config_fingerprint", "window", "truth_scope")
_ALL_INCOMPLETE = "All displayed evaluations are incomplete."
type _BucketSet = frozenset[tuple[str | None, str | None]]
type _BucketScope = tuple[str, str, str | None, str | None, tuple[str | None, ...]]


def _densify(labels: Sequence[str], values: Mapping[str, float]) -> list[float | None]:
    return [values.get(label) for label in labels]


def _series_is_worsening(points: Sequence[float]) -> bool:
    """Compare the latest of at least two verified points with its history."""
    if len(points) < 2:
        return False
    baseline = median(points[-8:-1])
    return baseline > 0.0 and points[-1] > _TREND_AMBER * baseline


def _recent_quality_window(points: pl.DataFrame) -> pl.DataFrame:
    labels = list(dict.fromkeys(points["label"].to_list()))[-_MAX_POINTS:]
    # Keep the last point per displayed date without reducing the scoped history.
    return points.filter(pl.col("label").is_in(labels)).unique(
        ["series", "label"], keep="last", maintain_order=True
    )


def _live_quality(quality: pl.DataFrame) -> pl.DataFrame:
    return quality.filter(
        pl.col("source_kind") == "live",
        pl.col("evaluation_created_at").is_not_null(),
    )


def _latest_quality_evaluations(
    live: pl.DataFrame, identity: tuple[str, ...], now: datetime
) -> pl.DataFrame:
    return (
        live.select(*identity, *_EVALUATION_KEYS)
        .unique()
        .sort(*_EVALUATION_KEYS)
        .unique(identity, keep="last")
        .with_columns(
            (pl.col("evaluation_created_at") < now - _QUALITY_MAX_AGE).alias("stale")
        )
    )


def _quality_evaluation_points(
    points: pl.DataFrame, latest: pl.DataFrame, identity: tuple[str, ...]
) -> pl.DataFrame:
    return (
        points.join(
            latest.select(
                *identity, pl.struct(*_EVALUATION_KEYS).alias("latest"), "stale"
            ),
            on=identity,
        )
        .with_columns(
            (
                (pl.struct(*_EVALUATION_KEYS) == pl.col("latest")) & ~pl.col("stale")
            ).alias("current"),
            pl.col("evaluation_created_at").dt.date().cast(pl.String).alias("label"),
        )
        .drop("latest", "stale")
        .sort(*_EVALUATION_KEYS)
    )


def _stale_dates(latest: pl.DataFrame, recent: pl.DataFrame) -> dict[str, str]:
    return dict(
        latest.filter(pl.col("stale"))
        .join(recent, on=_VARIABLE_EVALUATION, how="semi")
        .select(
            (pl.col("product") + "." + pl.col("variable")).alias("name"),
            pl.col("evaluation_created_at").dt.date().cast(pl.String),
        )
        .sort("name")
        .iter_rows()
    )


def _top_quality_series(
    recent: pl.DataFrame, breaches: Sequence[str], incomplete: Sequence[str]
) -> list[str]:
    return (
        recent.group_by("series")
        .agg(pl.col("current").any(), pl.col("weight").sum())
        .with_columns(
            pl.when(pl.col("series").is_in(breaches))
            .then(2)
            .when(pl.col("series").is_in(incomplete))
            .then(1)
            .otherwise(0)
            .alias("priority")
        )
        .sort(
            ["priority", "current", "weight", "series"],
            descending=[True, True, True, False],
        )
        .head(_MAX_SERIES)["series"]
        .to_list()
    )


def _incomplete_dates(points: pl.DataFrame) -> dict[str, list[str]]:
    return dict(
        points.filter(pl.col("incomplete"))
        .group_by("series")
        .agg(pl.col("label").sort())
        .sort("series")
        .iter_rows()
    )


def _quality_intro(
    shown: pl.DataFrame,
    current: pl.DataFrame,
    breach_title: str,
    breaches: Mapping[str, str],
    stale: Mapping[str, str],
    *,
    gap_messages: Sequence[str] | None = None,
) -> str | None:
    shown_names = shown["series"].unique().to_list()
    messages = list(gap_messages or ())
    if gap_messages is None:
        gaps = _incomplete_dates(shown)
        hidden_gaps = _incomplete_dates(
            current.filter(~pl.col("series").is_in(shown_names))
        )
        gap_details = [
            f"{name} ({', '.join(dates)})" for name, dates in gaps.items()
        ] + [
            f"{name} ({', '.join(dates)}, outside chart)"
            for name, dates in hidden_gaps.items()
        ]
        if gap_details:
            messages.append(f"Incomplete evaluations — {', '.join(gap_details)}")
    breach_details = [
        f"{detail} (outside chart)" if name not in shown_names else detail
        for name, detail in sorted(breaches.items())
    ]
    if breach_details:
        messages.append(f"{breach_title} — {', '.join(breach_details)}")
    if stale:
        details = ", ".join(f"{name} ({date})" for name, date in stale.items())
        messages.append(f"Stale evaluations — {details}")
    return ". ".join(messages) or None


def _bucket_set(buckets: Sequence[Mapping[str, str | None]] | None) -> _BucketSet:
    return frozenset(
        (bucket["truth_semantics"], bucket["lead_bucket"]) for bucket in buckets or ()
    )


def _mark_missing_buckets(points: pl.DataFrame) -> pl.DataFrame:
    expected: dict[_BucketScope, _BucketSet] = {}
    pending: dict[_BucketScope, _BucketSet] = {}
    incomplete: list[bool] = []
    for (
        product,
        variable,
        config,
        window,
        semantics,
        buckets,
        attempts,
        invalid,
        final_on_date,
    ) in points.select(
        *_BUCKET_SCOPE, "buckets", "attempted", "incomplete", "final_on_date"
    ).iter_rows():
        key = (product, variable, config, window, tuple(semantics))
        contributing = _bucket_set(buckets)
        prior = expected.get(key, frozenset())
        missing = prior - contributing
        if invalid or not contributing or missing & _bucket_set(attempts):
            pending.pop(key, None)
            if final_on_date:
                incomplete.append(True)
            continue
        if not final_on_date:
            continue
        if not prior or pending.get(key) == contributing:
            expected[key] = contributing
            missing = frozenset()
        if expected[key] == contributing:
            pending.pop(key, None)
        else:
            pending[key] = contributing
        incomplete.append(bool(missing))
    return (
        points.filter(pl.col("final_on_date"))
        .drop("final_on_date")
        .with_columns(pl.Series("incomplete", incomplete, dtype=pl.Boolean))
        .with_columns(
            pl.when(~pl.col("incomplete"))
            .then(pl.col("recent_mae"))
            .alias("recent_mae")
        )
    )


def _trend_evaluation_windows(
    live: pl.DataFrame, catalog: pl.DataFrame
) -> pl.DataFrame:
    if catalog.is_empty():
        return live.with_columns(pl.lit(None, dtype=pl.String).alias("window"))
    keys = ("evaluation_id", "product", "source_kind")
    windows = catalog.select(*keys, "window").filter(
        pl.col("window").is_in(["expanding", "rolling"])
    )
    return live.join(windows, on=keys, how="left")


def _backtest_trend_points(
    live: pl.DataFrame, catalog: pl.DataFrame, latest: pl.DataFrame
) -> pl.DataFrame:
    live = _trend_evaluation_windows(live, catalog)
    finite = pl.col("recent_mae").is_finite()
    usable = (
        without_recorded_overflow(live)
        .filter(
            pl.col("n") >= _MIN_TREND_N,
            pl.col("recent_mae").is_not_null(),
            pl.col("recent_n") > 0,
        )
        .with_columns(
            pl.col("n_overflow").is_null().alias("unverified")
            if "n_overflow" in live.columns
            else pl.lit(value=True).alias("unverified")
        )
    )
    # H1 can still use a bucket if another eligible method scored it.
    per_slice = usable.group_by([*_TREND_KEYS, *_BUCKET_KEYS]).agg(
        pl.col("recent_mae").filter(finite).min().alias("bucket_best"),
        pl.col("recent_n").filter(finite).max().alias("bucket_n"),
        pl.col("unverified").filter(finite).any(),
        (~finite.any()).alias("incomplete"),
    )
    per_variable = (
        per_slice.group_by(_TREND_KEYS)
        .agg(
            (
                (pl.col("bucket_best") * pl.col("bucket_n")).sum()
                / pl.col("bucket_n").sum()
            ).alias("recent_mae"),
            pl.col("bucket_n").sum().alias("weight"),
            pl.col("unverified").any(),
            pl.col("incomplete").any(),
            pl.struct(*_BUCKET_KEYS)
            .filter(pl.col("bucket_best").is_not_null())
            .sort()
            .alias("buckets"),
        )
        .with_columns(
            (pl.col("incomplete") | ~pl.col("recent_mae").is_finite()).alias(
                "incomplete"
            ),
        )
    )
    # Flag the final evaluation of each UTC date for comparison and confirmation.
    # Retain the attempted buckets even when no method provided a usable value.
    points = (
        live.select(*_TREND_KEYS, *_BUCKET_KEYS)
        .unique()
        .group_by(_TREND_KEYS)
        .agg(
            pl.struct(*_BUCKET_KEYS).alias("attempted"),
            pl.col("truth_semantics").unique().sort().alias("truth_scope"),
        )
        .join(per_variable, on=_TREND_KEYS, how="left", nulls_equal=True)
        .with_columns(
            pl.col("incomplete", "unverified").fill_null(value=False),
            pl.col("weight").fill_null(0),
            (pl.col("product") + "." + pl.col("variable")).alias("series"),
            pl.col("evaluation_created_at").dt.date().alias("date"),
        )
        .sort(*_EVALUATION_KEYS)
        .with_columns(
            pl.struct(*_EVALUATION_KEYS)
            .eq_missing(
                pl.struct(*_EVALUATION_KEYS).last().over(*_BUCKET_SCOPE, "date")
            )
            .alias("final_on_date")
        )
    )
    return _quality_evaluation_points(
        _mark_missing_buckets(points), latest, _TREND_IDENTITY
    )


def _backtest_worsening(points: pl.DataFrame) -> tuple[bool, list[str]]:
    assessable = False
    worsening: list[str] = []
    for (name,), rows in points.group_by("series"):
        latest = rows.row(-1, named=True)
        if (
            not latest["current"]
            or latest["unverified"]
            or latest["recent_mae"] is None
        ):
            continue
        verified = [
            mae
            for mae, buckets, semantics in rows.filter(
                ~pl.col("current"),
                ~pl.col("unverified"),
                pl.col("recent_mae").is_not_null(),
                pl.col("config_fingerprint").eq_missing(latest["config_fingerprint"]),
                pl.col("window").eq_missing(latest["window"]),
            )
            .select("recent_mae", "buckets", "truth_scope")
            .iter_rows()
            if buckets == latest["buckets"] and semantics == latest["truth_scope"]
        ]
        if verified:
            assessable = True
            if _series_is_worsening([*verified, latest["recent_mae"]]):
                worsening.append(name)
    return assessable, worsening


def _backtest_trend_panel(ctx: DashboardContext) -> Panel:
    quality = ctx.evidence_history.get("quality", pl.DataFrame())
    live = _live_quality(quality) if not quality.is_empty() else quality
    if live.is_empty():
        return empty_panel(
            "h1",
            "h1",
            "Recent-window backtest MAE",
            "info",
            "No usable live scores in the quality ledger yet.",
        )
    latest = _latest_quality_evaluations(live, _TREND_IDENTITY, ctx.now)
    per_variable = _backtest_trend_points(
        live, ctx.evidence_history.get("evaluations", pl.DataFrame()), latest
    )
    recent = _recent_quality_window(per_variable)
    current = per_variable.filter(pl.col("current"))
    incomplete = current.filter(pl.col("incomplete"))["series"].to_list()
    assessable, worsening = _backtest_worsening(per_variable)
    top = _top_quality_series(recent, worsening, incomplete)
    shown = recent.filter(pl.col("series").is_in(top))
    labels = list(dict.fromkeys(shown["label"].to_list()))
    series: list[tuple[str, list[float | None]]] = []
    unverified: dict[str, list[float | None]] = {}
    for name in top:
        rows = shown.filter(pl.col("series") == name)
        values = _densify(
            labels,
            dict(
                rows.filter(~pl.col("unverified"))
                .select("label", "recent_mae")
                .iter_rows()
            ),
        )
        provisional = rows.filter(
            pl.col("unverified"), pl.col("recent_mae").is_not_null()
        )
        if not provisional.is_empty():
            unverified[name] = _densify(
                labels, dict(provisional.select("label", "recent_mae").iter_rows())
            )
        series.append((name, values))
    status: PanelStatus = (
        "amber" if worsening else "info" if not assessable or incomplete else "ok"
    )
    return Panel(
        panel_id="h1",
        title="Recent-window backtest MAE",
        status=status,
        copy=PANEL_COPY["h1"],
        stats=(
            Stat("series", str(len(series))),
            Stat("evaluations", str(len(labels))),
            Stat("worsening", str(len(worsening)), status),
        ),
        intro=_quality_intro(
            shown,
            current,
            "Current worsening",
            {name: name for name in worsening},
            _stale_dates(latest, recent),
        ),
        empty_reason=_ALL_INCOMPLETE,
        chart=(
            line_chart(
                labels,
                series,
                y_label="recent MAE (14d window)",
                unverified=unverified,
                break_gaps=_incomplete_dates(shown),
            )
            if shown["recent_mae"].is_not_null().any()
            else None
        ),
    )


def _churn_panel(ctx: DashboardContext) -> Panel:
    churn = ctx.evidence_history.get("churn", pl.DataFrame())
    if churn.is_empty():
        return empty_panel(
            "h2",
            "h2",
            "Selection churn per release",
            "info",
            "young history — fewer than two promoted releases recorded",
        )
    transitions = (
        churn.group_by(
            [
                "from_release_id",
                "to_release_id",
                "from_approval_id",
                "to_approval_id",
                "to_approved_at",
                "to_approval_sequence",
            ]
        )
        .agg(
            pl.col("changed").mean().alias("rate"),
            pl.len().alias("slices"),
        )
        .with_columns(
            (pl.col("to_approval_sequence").fill_null(0) > 0).alias("managed")
        )
        .sort(["managed", "to_approval_sequence", "to_approved_at", "to_release_id"])
        .tail(30)
    )
    labels = [str(value)[:16] for value in transitions["to_approved_at"].to_list()]
    rates = [float(value) for value in transitions["rate"].to_list()]
    latest = rates[-1]
    status: PanelStatus = (
        "red" if latest >= _CHURN_RED else "amber" if latest >= _CHURN_AMBER else "ok"
    )
    newest = transitions.row(-1, named=True)
    identity = pl.lit(value=True)
    for column in (
        "from_release_id",
        "to_release_id",
        "from_approval_id",
        "to_approval_id",
        "to_approved_at",
        "to_approval_sequence",
    ):
        identity &= pl.col(column).eq_missing(newest[column])
    diff = churn.filter(identity & pl.col("changed")).sort("slice_key").head(_DIFF_ROWS)
    table = TableSpec(
        columns=("slice", "from", "to", "from mae", "to mae"),
        rows=tuple(
            (
                row["slice_key"],
                fmt(row["from_method"]),
                fmt(row["to_method"]),
                fmt(row["from_mae"], 3),
                fmt(row["to_mae"], 3),
            )
            for row in diff.iter_rows(named=True)
        ),
    )
    return Panel(
        panel_id="h2",
        title="Selection churn per release",
        status=status,
        copy=PANEL_COPY["h2"],
        stats=(
            Stat("latest churn", f"{latest:.0%}", status),
            Stat("transitions", str(transitions.height)),
        ),
        chart=bar_chart(labels, [("churn rate", rates)], y_label="changed share"),
        table=table,
    )


def _served_promise_panel(ctx: DashboardContext) -> Panel:
    failures = ctx.served_comparison_failures
    intro = (
        "Comparisons paused this run. "
        + " | ".join(
            f"{fault.product} (dataset/scores/{fault.filename}): {fault.reason}"
            for fault in failures
        )
        if failures
        else None
    )
    served = ctx.evidence_history.get("served_quality", pl.DataFrame())
    usable = (
        served.drop_nulls(BACKTEST_PROVENANCE.names()).filter(
            pl.all_horizontal(pl.col("backtest_mae", "live_mae", "mae_gap").is_finite())
            & (pl.col("n") > 0)
        )
        if set(BACKTEST_PROVENANCE.names()) <= set(served.columns)
        else pl.DataFrame()
    )
    if usable.is_empty():
        return Panel(
            panel_id="h3",
            title="Served MAE vs backtest promise",
            status="amber" if failures else "info",
            copy=PANEL_COPY["h3"],
            intro=intro,
            empty_reason="no served comparisons with verified backtest provenance yet",
        )
    pooled = (
        usable.group_by(["as_of_date", "product"])
        .agg(
            ((pl.col("live_mae") * pl.col("n")).sum() / pl.col("n").sum()).alias(
                "live"
            ),
            ((pl.col("backtest_mae") * pl.col("n")).sum() / pl.col("n").sum()).alias(
                "backtest"
            ),
        )
        .sort("as_of_date")
        .with_columns(pl.col("as_of_date").cast(pl.String).alias("label"))
    )
    labels = list(dict.fromkeys(pooled["label"].to_list()))[-_MAX_POINTS:]
    products = sorted(set(pooled["product"].to_list()))[:4]
    series = []
    status: PanelStatus = "ok" if len(labels) >= 2 else "info"
    stats: list[Stat] = []
    for product in products:
        rows = pooled.filter(pl.col("product") == product)
        live = dict(rows.select("label", "live").iter_rows())
        backtest = dict(rows.select("label", "backtest").iter_rows())
        series.append((f"{product} live", _densify(labels, live)))
        series.append((f"{product} backtest", _densify(labels, backtest)))
        recent = rows.tail(7)
        gaps = [
            float(row["live"]) - float(row["backtest"])
            for row in recent.iter_rows(named=True)
        ]
        latest = rows.row(rows.height - 1, named=True)
        gap = float(latest["live"]) - float(latest["backtest"])
        stats.append(Stat(f"{product} gap", fmt(gap, 3)))
        factor = ctx.config.promotion.live_gap_factor
        if latest["backtest"] and float(latest["live"]) > factor * float(
            latest["backtest"]
        ):
            status = "red"
        elif (
            status != "red"
            and sum(1 for value in gaps if value > 0.0) >= _GAP_AMBER_DAYS
        ):
            status = "amber"
    return Panel(
        panel_id="h3",
        title="Served MAE vs backtest promise",
        status="amber" if failures and status != "red" else status,
        copy=PANEL_COPY["h3"],
        intro=intro,
        stats=tuple(stats),
        chart=line_chart(labels, series, y_label="MAE"),
    )


def _verdicts_panel(ctx: DashboardContext) -> Panel:
    failed_files = ", ".join(
        f"dataset/scores/{name}" for name in ctx.recalibration_failures
    )
    failure_note = (
        f"Recalibration A/B failed this run: {failed_files}." if failed_files else ""
    )
    verdicts = ctx.evidence_history.get("verdicts", pl.DataFrame())
    if verdicts.is_empty():
        return empty_panel(
            "h4",
            "h4",
            "A/B verdicts over time",
            "amber" if failure_note else "info",
            failure_note
            or "young history — no recalibration or gate verdicts recorded yet",
        )
    daily = (
        verdicts.with_columns(
            pl.col("recorded_at").dt.date().cast(pl.String).alias("label")
        )
        .group_by(["label", "product", "name"])
        .agg(pl.col("value").mean().alias("value"))
        .sort("label")
    )
    labels = list(dict.fromkeys(daily["label"].to_list()))[-_MAX_POINTS:]
    products = sorted(set(daily["product"].to_list()))[:4]
    names = (
        (
            "recalib_win_share_raw",
            "recalib_win_share_pit",
            "recalib_win_share_cqr",
            "gate_agree_rate",
        )
        if len(products) == 1
        else ("recalib_win_share_cqr", "gate_agree_rate")
    )
    series = []
    latest_agree: float | None = None
    latest_cqr: float | None = None
    for product in products:
        for name in names:
            points = dict(
                daily.filter((pl.col("product") == product) & (pl.col("name") == name))
                .select("label", "value")
                .iter_rows()
            )
            if not points:
                continue
            short = name.replace("recalib_win_share_", "").replace(
                "gate_agree_rate", "gate agree"
            )
            series.append((f"{product} {short}", _densify(labels, points)))
            newest = points.get(labels[-1]) if labels else None
            if name == "gate_agree_rate" and newest is not None:
                latest_agree = newest
            if name == "recalib_win_share_cqr" and newest is not None:
                latest_cqr = newest
    agreement_status: PanelStatus = (
        "amber"
        if latest_agree is not None and latest_agree < _AGREE_AMBER
        else "info"
        if len(labels) < 2
        else "ok"
    )
    return Panel(
        panel_id="h4",
        title="A/B verdicts over time",
        status="amber" if failure_note else agreement_status,
        copy=PANEL_COPY["h4"],
        intro=failure_note,
        stats=(
            Stat("cqr win share", fmt(latest_cqr)),
            Stat(
                "gate agree",
                fmt(latest_agree),
                "amber" if agreement_status == "amber" else "ok",
            ),
        ),
        chart=line_chart(labels, series, y_label="share / rate"),
    )


def _wealth_panel(ctx: DashboardContext) -> Panel:
    wealth = ctx.evidence_history.get("eprocess_wealth", pl.DataFrame())
    if wealth.is_empty():
        return empty_panel(
            "h5",
            "h5",
            "E-process wealth trajectories",
            "info",
            "young history — no e-process snapshots recorded yet",
        )
    current_era = wealth.join(
        wealth.group_by("pair_key").agg(pl.col("resets").max()),
        on=["pair_key", "resets"],
        how="inner",
    ).sort("recorded_at")
    latest = (
        current_era.group_by("pair_key")
        .agg(pl.col("log_e").last().alias("latest"), pl.col("resets").max())
        .sort(["latest", "pair_key"], descending=[True, False])
        .head(_TOP_PAIRS)
    )
    threshold = math.log(1.0 / ctx.config.promotion.alpha)
    labels = list(
        dict.fromkeys(
            current_era.with_columns(
                pl.col("recorded_at").dt.date().cast(pl.String).alias("label")
            )["label"].to_list()
        )
    )[-_MAX_POINTS:]
    series = []
    for pair_key in latest["pair_key"].to_list():
        rows = current_era.filter(pl.col("pair_key") == pair_key).with_columns(
            pl.col("recorded_at").dt.date().cast(pl.String).alias("label")
        )
        points: dict[str, float] = {}
        for row in rows.iter_rows(named=True):
            points[row["label"]] = float(row["log_e"])
        series.append((_short_pair(pair_key), _densify(labels, points)))
    above = int((latest["latest"] > threshold).sum())
    return Panel(
        panel_id="h5",
        title="E-process wealth trajectories",
        status="ok",
        copy=PANEL_COPY["h5"],
        stats=(
            Stat("pairs tracked", str(int(wealth["pair_key"].n_unique()))),
            Stat("above threshold", str(above)),
        ),
        chart=line_chart(
            labels,
            series,
            y_label="log wealth",
            reference=("log(1/alpha)", threshold),
        ),
    )


def _short_pair(pair_key: str) -> str:
    parts = pair_key.split("|")
    if len(parts) != 6:
        return pair_key[:40]
    _product, variable, _semantics, bucket, candidate, reference = parts
    return f"{variable}.{bucket} {candidate}~{reference}"


@dataclass(frozen=True, slots=True)
class _CoverageExpectation:
    deadline: datetime
    in_grace: bool = False


def _coverage_attempts(
    methods: pl.DataFrame, latest: pl.DataFrame, now: datetime
) -> tuple[pl.DataFrame, dict[str, str], dict[str, str]]:
    """Track chart gaps, currently observed outages, and unattributed failures."""
    attempts = _quality_evaluation_points(
        methods.group_by(*_VARIABLE_EVALUATION).agg(
            pl.col("method_id").alias("emitted"),
            pl.col("method_id").filter(pl.col("has_interval")).alias("reported"),
            (pl.col("has_point") | pl.col("coverage80").is_not_null())
            .any()
            .alias("usable"),
        ),
        latest,
        _TREND_IDENTITY,
    )
    gaps: list[tuple[str, str, datetime, str | None, str, datetime]] = []
    observed: dict[str, str] = {}
    failed: dict[str, str] = {}
    for (product, variable), rows in attempts.group_by(*_TREND_IDENTITY):
        expected: dict[str, _CoverageExpectation] = {}
        last_attempt: dict[str, datetime] = {}
        attributable: set[str] = set()
        seen_interval = False
        evidence = rows.select(
            *_EVALUATION_KEYS, "emitted", "reported", "usable", "current", "label"
        )
        for (
            created,
            evaluation_id,
            emitted_ids,
            reported_ids,
            usable,
            current,
            label,
        ) in evidence.iter_rows():
            emitted, reported = set(emitted_ids), set(reported_ids)
            seen_interval |= bool(reported)
            # Omissions in a usable run restrict later attribution. A recorded
            # return restores it, even in a wholly failed run.
            attributable = emitted if usable else attributable | emitted
            expected = {
                method: expectation
                for method, expectation in expected.items()
                if created <= expectation.deadline
            }
            last_attempt = {
                method: attempted
                for method, attempted in last_attempt.items()
                if attempted >= created - _QUALITY_MAX_AGE
            }
            missing = (emitted - reported) & (last_attempt.keys() | expected.keys())
            last_attempt.update(dict.fromkeys(reported | missing, created))

            gap_methods = (attributable & expected.keys()) - reported
            deadline = created + _QUALITY_MAX_AGE
            for method in gap_methods:
                expectation = expected[method]
                if not expectation.in_grace:
                    expectation = _CoverageExpectation(deadline, in_grace=True)
                    expected[method] = expectation
                gaps.append(
                    (
                        product,
                        variable,
                        created,
                        evaluation_id,
                        method,
                        expectation.deadline,
                    )
                )
            expected.update(dict.fromkeys(reported, _CoverageExpectation(deadline)))

            if current:
                observed.update(
                    {f"{product}.{variable}.{method}": label for method in missing}
                )
                named_failure = bool(reported or missing) or any(
                    now <= expected[method].deadline for method in gap_methods
                )
                if not usable and seen_interval and not named_failure:
                    failed[f"{product}.{variable}"] = label

    identity = methods.select(*_VARIABLE_EVALUATION, "method_id").schema
    schema = {**identity, "inferred_until": identity["evaluation_created_at"]}
    gap_points = pl.DataFrame(gaps, schema=schema, orient="row").with_columns(
        pl.lit(None, dtype=pl.Float64).alias("coverage80"),
        pl.lit(0, dtype=pl.Int64).alias("weight"),
        pl.lit(value=True).alias("incomplete"),
    )
    return gap_points, observed, failed


def _recent_coverage_points(
    live: pl.DataFrame, latest: pl.DataFrame, now: datetime
) -> tuple[pl.DataFrame, dict[str, str], dict[str, str]]:
    weight = pl.col("recent_n").fill_null(pl.col("n"))
    coverage = pl.col("recent_coverage80")
    reported = coverage.is_not_null() & (weight > 0)
    finite = reported & coverage.is_finite()
    methods = (
        live.group_by(*_VARIABLE_EVALUATION, "method_id")
        .agg(
            (coverage.filter(finite) * weight.filter(finite)).sum().alias("covered"),
            weight.filter(finite).sum().alias("weight"),
            reported.any().alias("has_interval"),
            (reported & ~coverage.is_finite()).any().alias("incomplete"),
            ((pl.col("n") > 0) & pl.col("mae").is_finite()).any().alias("has_point"),
        )
        .with_columns(
            pl.when(pl.col("weight") > 0)
            .then(pl.col("covered") / pl.col("weight"))
            .alias("coverage80")
        )
        .with_columns(
            (
                pl.col("incomplete")
                | ~pl.col("coverage80").is_finite().fill_null(value=True)
            ).alias("incomplete")
        )
        .with_columns(
            pl.when(~pl.col("incomplete"))
            .then(pl.col("coverage80"))
            .alias("coverage80")
        )
    )
    fields = [*_VARIABLE_EVALUATION, "method_id", "coverage80", "weight", "incomplete"]
    gaps, observed, failed = _coverage_attempts(methods, latest, now)
    points = pl.concat(
        [methods.filter(pl.col("has_interval")).select(fields), gaps],
        how="diagonal",
    ).with_columns(pl.concat_str(_COVERAGE_IDENTITY, separator=".").alias("series"))
    points = (
        _quality_evaluation_points(points, latest, _TREND_IDENTITY)
        .with_columns(
            (
                pl.col("current")
                & (pl.col("inferred_until") >= now).fill_null(value=True)
            ).alias("current")
        )
        .drop("inferred_until")
    )
    return points, observed, failed


def _coverage_gap_messages(
    shown_names: Sequence[str],
    unavailable: Mapping[str, str],
    failed: Mapping[str, str],
    plotted_gaps: Mapping[str, Sequence[str]],
) -> list[str]:
    messages: list[str] = []
    if unavailable:
        latest = [
            f"{name} ({date}{'' if name in shown_names else ', outside chart'})"
            for name, date in sorted(unavailable.items())
        ]
        messages.append(f"Coverage unavailable — {', '.join(latest)}")
    if failed:
        failures = [f"{name} ({date})" for name, date in sorted(failed.items())]
        messages.append(f"Evaluation failed — {', '.join(failures)}")
    earlier = [
        f"{name} ({', '.join(dates)})"
        for name, gaps in plotted_gaps.items()
        if (dates := [date for date in gaps if date != unavailable.get(name)])
    ]
    if earlier:
        messages.append(f"Earlier gaps — {', '.join(earlier)}")
    return messages


def _recent_coverage_panel(ctx: DashboardContext) -> Panel:
    quality = ctx.evidence_history.get("quality", pl.DataFrame())
    points = pl.DataFrame()
    latest = pl.DataFrame()
    observed: dict[str, str] = {}
    failed: dict[str, str] = {}
    if "recent_coverage80" in quality.columns:
        live = _live_quality(quality)
        latest = _latest_quality_evaluations(live, _TREND_IDENTITY, ctx.now)
        points, observed, failed = _recent_coverage_points(live, latest, ctx.now)
    if points.is_empty():
        return empty_panel(
            "h6",
            "h6",
            "Recent-window interval coverage",
            "info",
            "No usable recent-window coverage in the quality ledger yet.",
        )
    recent = _recent_quality_window(points)
    finite_points = recent.drop_nulls("coverage80")
    enough_dates = finite_points["label"].n_unique() >= 2
    current = points.filter(pl.col("current"))
    current_labels = set(current["series"].to_list())
    current_gaps = _incomplete_dates(current)
    unavailable = {name: dates[0] for name, dates in current_gaps.items()} | observed
    current_coverage = dict(
        current.drop_nulls("coverage80").select("series", "coverage80").iter_rows()
    )
    off_target = {
        name: f"{name} ({value:.2%})"
        for name, value in current_coverage.items()
        if abs(value - _COVERAGE_TARGET)
        > _COVERAGE_AMBER + _COVERAGE_BOUNDARY_TOLERANCE
    }
    top = _top_quality_series(recent, list(off_target), list(current_gaps))
    shown = recent.filter(pl.col("series").is_in(top))
    labels = list(dict.fromkeys(shown["label"].to_list()))
    series: list[tuple[str, list[float | None]]] = []
    break_gaps: dict[str, list[str]] = {}
    gaps = _incomplete_dates(shown)
    for name in top:
        rows = shown.filter(pl.col("series") == name)
        values = dict(rows.select("label", "coverage80").iter_rows())
        label = name
        if name in unavailable:
            label = f"{name} (latest evaluation incomplete)"
        elif name not in current_labels:
            label = f"{name} (history only)"
        if name in gaps:
            break_gaps[label] = gaps[name]
        series.append((label, _densify(labels, values)))
    status: PanelStatus = (
        "amber"
        if enough_dates and off_target
        else "info"
        if not enough_dates or not current_coverage or unavailable or failed
        else "ok"
    )
    return Panel(
        panel_id="h6",
        title="Recent-window interval coverage",
        status=status,
        copy=PANEL_COPY["h6"],
        stats=(
            Stat("interval series", str(recent["series"].n_unique())),
            Stat("off target", str(len(off_target)), status),
        ),
        intro=_quality_intro(
            shown,
            current,
            "Current off target",
            off_target,
            _stale_dates(latest, recent),
            gap_messages=_coverage_gap_messages(top, unavailable, failed, gaps),
        ),
        empty_reason=_ALL_INCOMPLETE,
        chart=(
            line_chart(
                labels,
                series,
                y_label="coverage80 (14d window)",
                reference=("target 0.80", _COVERAGE_TARGET),
                break_gaps=break_gaps,
            )
            if shown["coverage80"].is_not_null().any()
            else None
        ),
    )


def build(ctx: DashboardContext, derived: Derived) -> Zone:  # noqa: ARG001
    intro = ZONE_INTROS["H"]
    if (
        ctx.served_comparison_failures
        or ctx.recalibration_failures
        or ctx.invalid_score_boards
    ):
        intro += " In score paths, dataset/ denotes the configured dataset root ([dataset].dir)."
    if ctx.invalid_score_boards:
        labels = ", ".join(
            f"dataset/scores/{name}" for name in ctx.invalid_score_boards
        )
        intro += f" Invalid score boards skipped this run: {labels}."
    return Zone(
        zone_id="H",
        title="Quality over time",
        intro=intro,
        panels=(
            _backtest_trend_panel(ctx),
            _churn_panel(ctx),
            _served_promise_panel(ctx),
            _verdicts_panel(ctx),
            _wealth_panel(ctx),
            _recent_coverage_panel(ctx),
        ),
    )
