"""Zone H: quality over time, read from the artifacts/history ledgers.

Every panel is a trend view over a ledger the nightly report
maintains (``reports/evidence.py``). Unavailable history gets an informational
placeholder. Unreadable ledger files surface separately through
``unreadable_artifacts``.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from statistics import median

import polars as pl

from grounded_weather_forecast.dashboard.charts import bar_chart, line_chart
from grounded_weather_forecast.dashboard.context import DashboardContext
from grounded_weather_forecast.dashboard.copy import PANEL_COPY, ZONE_INTROS
from grounded_weather_forecast.dashboard.derive import Derived
from grounded_weather_forecast.dashboard.model import (
    ChartSpec,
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
_INTERVAL_HISTORY_MAX_AGE = timedelta(days=30)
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
) -> str | None:
    shown_names = shown["series"].unique().to_list()
    gaps = _incomplete_dates(shown)
    hidden_gaps = _incomplete_dates(
        current.filter(~pl.col("series").is_in(shown_names))
    )
    gap_details = [f"{name} ({', '.join(dates)})" for name, dates in gaps.items()] + [
        f"{name} ({', '.join(dates)}, outside chart)"
        for name, dates in hidden_gaps.items()
    ]
    messages: list[str] = []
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


@dataclass(frozen=True, slots=True)
class _CoverageEvaluation:
    created: datetime
    evaluation_id: str | None
    emitted: set[str]
    reported: set[str]
    measured: set[str]
    usable: bool


@dataclass(frozen=True, slots=True)
class _CoverageNotice:
    created: datetime
    evaluation_id: str | None
    deadline: datetime
    unconfirmed: bool = False


@dataclass(slots=True)
class _CoverageMethodHistory:
    last_interval: datetime | None = None
    last_attempt: datetime | None = None
    missing: _CoverageNotice | None = None
    incomplete: _CoverageNotice | None = None


type _CoverageGap = tuple[str, str, datetime, str | None, str, datetime]
type _CoverageEvaluationKey = tuple[datetime, str | None]
type _CoverageFailures = Mapping[tuple[str, str], _CoverageEvaluationKey]


def _coverage_evaluations(attempts: pl.DataFrame) -> Iterator[_CoverageEvaluation]:
    for created, evaluation_id, emitted, reported, measured, usable in attempts.select(
        *_EVALUATION_KEYS, "emitted", "reported", "measured", "usable"
    ).iter_rows():
        yield _CoverageEvaluation(
            created, evaluation_id, set(emitted), set(reported), set(measured), usable
        )


def _inferred_coverage_gaps(
    evaluation: _CoverageEvaluation,
    expected: dict[str, _CoverageExpectation],
    attributable: set[str],
) -> dict[str, datetime]:
    """Advance chart expectations and return gaps with their fixed deadlines."""
    created = evaluation.created
    for method in list(expected):
        if created > expected[method].deadline:
            del expected[method]
    gaps: dict[str, datetime] = {}
    for method in (attributable & expected.keys()) - evaluation.reported:
        expectation = expected[method]
        if not expectation.in_grace:
            expectation = _CoverageExpectation(
                created + _QUALITY_MAX_AGE, in_grace=True
            )
            expected[method] = expectation
        gaps[method] = expectation.deadline
    expected.update(
        dict.fromkeys(
            evaluation.reported, _CoverageExpectation(created + _QUALITY_MAX_AGE)
        )
    )
    return gaps


def _record_coverage_attempt(
    state: _CoverageMethodHistory,
    evaluation: _CoverageEvaluation,
    method: str,
    *,
    required: bool | None,
) -> None:
    """Track missing-interval notices separately from inferred chart gaps."""
    created = evaluation.created
    previous = state.last_attempt
    state.last_attempt = created
    state.incomplete = None
    notice = _CoverageNotice(
        created, evaluation.evaluation_id, created + _QUALITY_MAX_AGE
    )
    if method in evaluation.reported:
        state.last_interval = created
        state.missing = None
        if method not in evaluation.measured:
            state.incomplete = notice
        return
    if required is True:
        state.missing = notice
        return
    if required is False or state.last_interval is None:
        return
    # Consecutive misses cannot renew an expired notice. A pause can start a new
    # notice if the last interval report is still within the 30-day lookback.
    episode = state.missing
    if episode is None or previous is None or created > previous + _QUALITY_MAX_AGE:
        interval_age = created - state.last_interval
        if interval_age <= _INTERVAL_HISTORY_MAX_AGE:
            state.missing = replace(notice, unconfirmed=interval_age > _QUALITY_MAX_AGE)
    elif created <= episode.deadline:
        state.missing = replace(
            episode, created=created, evaluation_id=evaluation.evaluation_id
        )


def _current_coverage_notices(
    history: Mapping[str, _CoverageMethodHistory], now: datetime
) -> dict[str, _CoverageNotice]:
    notices: dict[str, _CoverageNotice] = {}
    for method, state in history.items():
        active = [
            notice
            for notice in (state.missing, state.incomplete)
            if notice is not None and now <= notice.deadline
        ]
        if active:
            notices[method] = max(
                active, key=lambda notice: (notice.created, notice.evaluation_id or "")
            )
    return notices


def _unattributed_coverage_failure(
    latest: _CoverageEvaluation,
    last_usable: _CoverageEvaluation | None,
    history: Mapping[str, _CoverageMethodHistory],
    policies: Mapping[str, bool],
    notices: Mapping[str, _CoverageNotice],
    now: datetime,
) -> bool:
    if latest.usable or latest.created < now - _QUALITY_MAX_AGE:
        return False
    if any(
        (notice.created, notice.evaluation_id) == (latest.created, latest.evaluation_id)
        for notice in notices.values()
    ):
        return False
    cutoff = latest.created - _QUALITY_MAX_AGE
    return any(
        state.last_interval is not None
        and state.last_interval >= cutoff
        and policies.get(method) is not False
        for method, state in history.items()
    ) or (
        last_usable is not None
        and last_usable.created >= cutoff
        and any(policies.get(method) is True for method in last_usable.emitted)
    )


def _replay_coverage_attempts(
    attempts: pl.DataFrame,
    scope: tuple[str, str],
    policies: Mapping[str, bool],
    now: datetime,
) -> tuple[
    list[_CoverageGap], dict[str, _CoverageNotice], _CoverageEvaluationKey | None
]:
    expected: dict[str, _CoverageExpectation] = {}
    history: dict[str, _CoverageMethodHistory] = {}
    attributable: set[str] = set()
    gaps: list[_CoverageGap] = []
    last_usable: _CoverageEvaluation | None = None
    latest: _CoverageEvaluation | None = None
    for evaluation in _coverage_evaluations(attempts):
        latest = evaluation
        if evaluation.usable:
            last_usable = evaluation
        # An omitted method keeps existing evidence, but a usable run limits
        # subsequent inference until that method is explicitly evaluated again.
        emitted = evaluation.emitted
        attributable = emitted if evaluation.usable else attributable | emitted
        for method in emitted:
            if method not in history:
                history[method] = _CoverageMethodHistory()
            _record_coverage_attempt(
                history[method], evaluation, method, required=policies.get(method)
            )
        inferred = _inferred_coverage_gaps(evaluation, expected, attributable)
        for method, deadline in inferred.items():
            gaps.append(
                (*scope, evaluation.created, evaluation.evaluation_id, method, deadline)
            )
            if method not in emitted and policies.get(method) is not False:
                history[method].incomplete = _CoverageNotice(
                    evaluation.created, evaluation.evaluation_id, deadline
                )

    notices = _current_coverage_notices(history, now)
    failed = (
        (latest.created, latest.evaluation_id)
        if latest is not None
        and _unattributed_coverage_failure(
            latest, last_usable, history, policies, notices, now
        )
        else None
    )
    return gaps, notices, failed


def _coverage_attempts(
    methods: pl.DataFrame, now: datetime, expectations: Mapping[str, bool]
) -> tuple[pl.DataFrame, dict[str, _CoverageNotice], _CoverageFailures]:
    usable_coverage = pl.col("coverage80").is_not_null()
    attempts = (
        methods.group_by(*_VARIABLE_EVALUATION)
        .agg(
            pl.col("method_id").alias("emitted"),
            pl.col("method_id").filter(pl.col("has_interval")).alias("reported"),
            pl.col("method_id").filter(usable_coverage).alias("measured"),
            (pl.col("has_point") | usable_coverage).any().alias("usable"),
        )
        .sort(*_EVALUATION_KEYS)
    )
    gaps: list[_CoverageGap] = []
    notices: dict[str, _CoverageNotice] = {}
    failed: dict[tuple[str, str], _CoverageEvaluationKey] = {}
    for (product, variable), rows in attempts.group_by(*_TREND_IDENTITY):
        scope = f"{product}.{variable}"
        prefix = f"{scope}."
        policies = {
            series.removeprefix(prefix): required
            for series, required in expectations.items()
            if series.startswith(prefix)
        }
        inferred, current, failure = _replay_coverage_attempts(
            rows, (product, variable), policies, now
        )
        gaps.extend(inferred)
        notices.update({f"{prefix}{name}": notice for name, notice in current.items()})
        if failure is not None:
            failed[product, variable] = failure
    identity = methods.select(*_VARIABLE_EVALUATION, "method_id").schema
    schema = {**identity, "inferred_until": identity["evaluation_created_at"]}
    gap_points = pl.DataFrame(gaps, schema=schema, orient="row").with_columns(
        pl.lit(None, dtype=pl.Float64).alias("coverage80"),
        pl.lit(0, dtype=pl.Int64).alias("weight"),
        pl.lit(value=True).alias("incomplete"),
    )
    return gap_points, notices, failed


def _recent_coverage_points(
    live: pl.DataFrame,
    latest: pl.DataFrame,
    now: datetime,
    expectations: Mapping[str, bool],
) -> tuple[pl.DataFrame, dict[str, _CoverageNotice], _CoverageFailures]:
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
    gaps, notices, failed = _coverage_attempts(methods, now, expectations)
    points = pl.concat(
        [methods.filter(pl.col("has_interval")).select(fields), gaps],
        how="diagonal",
    ).with_columns(pl.concat_str(_COVERAGE_IDENTITY, separator=".").alias("series"))
    points = _quality_evaluation_points(points, latest, _TREND_IDENTITY).with_columns(
        (pl.col("current") & ~pl.col("incomplete")).alias("current")
    )
    return points, notices, failed


def _coverage_gap_dates(
    recent: pl.DataFrame,
    notices: Mapping[str, _CoverageNotice],
    failed: _CoverageFailures,
    now: datetime,
) -> tuple[list[str], dict[str, list[str]]]:
    """Group plotted gaps without repeating a displayed variable failure."""
    current: list[str] = []
    earlier: dict[str, list[str]] = {}
    gaps = recent.filter(pl.col("incomplete"))
    for (
        product,
        variable,
        name,
        label,
        created,
        evaluation_id,
        inferred_until,
    ) in gaps.select(
        *_TREND_IDENTITY, "series", "label", *_EVALUATION_KEYS, "inferred_until"
    ).iter_rows():
        key = (created, evaluation_id)
        notice = notices.get(name)
        if notice is not None and (notice.created, notice.evaluation_id) == key:
            if inferred_until is None or now <= inferred_until:
                current.append(name)
        elif failed.get((product, variable)) != key:
            earlier.setdefault(name, []).append(label)
    return current, earlier


def _coverage_intro(
    shown_names: Sequence[str],
    notices: Mapping[str, _CoverageNotice],
    failed: _CoverageFailures,
    off_target: Mapping[str, str],
    stale: Mapping[str, str],
    earlier_gaps: Mapping[str, Sequence[str]],
    *,
    amber: bool,
    unmatched: Sequence[str],
    undated: Sequence[str],
) -> str | None:
    messages: list[str] = []
    for unconfirmed, title in (
        (False, "Coverage unavailable"),
        (True, "Coverage unconfirmed"),
    ):
        details = [
            f"{name} ({notice.created.date().isoformat()}"
            f"{'' if name in shown_names else ', outside chart'})"
            for name, notice in sorted(notices.items())
            if notice.unconfirmed == unconfirmed
        ]
        if details:
            messages.append(f"{title} — {', '.join(details)}")
    if failed:
        failures = [
            f"{product}.{variable} ({created.date().isoformat()})"
            for (product, variable), (created, _) in sorted(failed.items())
        ]
        messages.append(f"Evaluation failed — {', '.join(failures)}")
    if off_target:
        breaches = [
            f"{detail} (outside chart)" if name not in shown_names else detail
            for name, detail in sorted(off_target.items())
        ]
        messages.insert(
            0 if amber else len(messages), f"Current off target — {', '.join(breaches)}"
        )
    if stale:
        details = ", ".join(f"{name} ({date})" for name, date in stale.items())
        messages.append(f"Stale evaluations — {details}")
    if unmatched:
        messages.append(f"Unmatched interval overrides — {', '.join(unmatched)}")
    if undated:
        messages.append(
            f"Interval overrides without a dated evaluation — {', '.join(undated)}"
        )
    earlier = [
        f"{name} ({', '.join(dates)})"
        for name, dates in sorted(earlier_gaps.items())
        if name in shown_names
    ]
    if earlier:
        messages.append(f"Earlier gaps — {', '.join(earlier)}")
    return ". ".join(messages) or None


def _coverage_chart(
    shown: pl.DataFrame,
    top: Sequence[str],
    current: set[str],
    active_gaps: Sequence[str],
) -> ChartSpec | None:
    if not shown["coverage80"].is_not_null().any():
        return None
    labels = list(dict.fromkeys(shown["label"].to_list()))
    series: list[tuple[str, list[float | None]]] = []
    break_gaps: dict[str, list[str]] = {}
    gaps = _incomplete_dates(shown)
    for name in top:
        rows = shown.filter(pl.col("series") == name)
        values = dict(rows.select("label", "coverage80").iter_rows())
        label = name
        if name in active_gaps:
            label = f"{name} (latest evaluation incomplete)"
        elif name not in current:
            label = f"{name} (history only)"
        if name in gaps:
            break_gaps[label] = gaps[name]
        series.append((label, _densify(labels, values)))
    return line_chart(
        labels,
        series,
        y_label="coverage80 (14d window)",
        reference=("target 0.80", _COVERAGE_TARGET),
        break_gaps=break_gaps,
    )


def _interval_override_notes(
    quality: pl.DataFrame, expectations: Mapping[str, bool]
) -> tuple[list[str], list[str]]:
    if not expectations or quality.is_empty():
        return [], []
    live = (
        quality.filter(pl.col("source_kind") == "live")
        .select(*_COVERAGE_IDENTITY, "evaluation_created_at")
        .drop_nulls(_COVERAGE_IDENTITY)
    )
    has_dated_evaluation: dict[str, bool] = dict(
        live.filter(pl.all_horizontal(pl.col(*_COVERAGE_IDENTITY) != ""))
        .group_by(series=pl.concat_str(_COVERAGE_IDENTITY, separator="."))
        .agg(pl.col("evaluation_created_at").is_not_null().any())
        .iter_rows()
    )
    unmatched = (
        sorted(expectations.keys() - has_dated_evaluation.keys())
        if has_dated_evaluation
        else []
    )
    undated = sorted(
        key for key in expectations if has_dated_evaluation.get(key) is False
    )
    return unmatched, undated


def _recent_coverage_panel(ctx: DashboardContext) -> Panel:
    quality = ctx.evidence_history.get("quality", pl.DataFrame())
    empty_coverage = "No usable recent-window coverage in the quality ledger yet."
    if "recent_coverage80" not in quality.columns:
        return empty_panel(
            "h6", "h6", "Recent-window interval coverage", "info", empty_coverage
        )
    live = _live_quality(quality)
    expectations = ctx.config.interval_expectations
    unmatched, undated = _interval_override_notes(quality, expectations)
    latest = _latest_quality_evaluations(live, _TREND_IDENTITY, ctx.now)
    points, notices, failed = _recent_coverage_points(
        live, latest, ctx.now, expectations
    )
    if points.is_empty() and not (notices or failed or unmatched or undated):
        return empty_panel(
            "h6", "h6", "Recent-window interval coverage", "info", empty_coverage
        )
    recent = _recent_quality_window(points)
    enough_dates = recent.drop_nulls("coverage80")["label"].n_unique() >= 2
    current = points.filter(pl.col("current"))
    current_coverage = dict(current.select("series", "coverage80").iter_rows())
    off_target = {
        name: f"{name} ({value:.2%})"
        for name, value in current_coverage.items()
        if abs(value - _COVERAGE_TARGET)
        > _COVERAGE_AMBER + _COVERAGE_BOUNDARY_TOLERANCE
    }
    active_gaps, earlier_gaps = _coverage_gap_dates(recent, notices, failed, ctx.now)
    top = _top_quality_series(recent, list(off_target), active_gaps)
    chart = _coverage_chart(
        recent.filter(pl.col("series").is_in(top)),
        top,
        set(current_coverage),
        active_gaps,
    )
    coverage_status: PanelStatus = (
        "amber"
        if enough_dates and off_target
        else "info"
        if not enough_dates or not current_coverage or notices or failed
        else "ok"
    )
    return Panel(
        panel_id="h6",
        title="Recent-window interval coverage",
        status="info" if unmatched and coverage_status == "ok" else coverage_status,
        copy=PANEL_COPY["h6"],
        stats=(
            Stat("interval series", str(recent["series"].n_unique())),
            Stat("off target", str(len(off_target)), coverage_status),
        ),
        intro=_coverage_intro(
            top if chart is not None else (),
            notices,
            failed,
            off_target,
            _stale_dates(latest, recent),
            earlier_gaps,
            amber=coverage_status == "amber",
            unmatched=unmatched,
            undated=undated,
        ),
        empty_reason=empty_coverage if points.is_empty() else _ALL_INCOMPLETE,
        chart=chart,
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
