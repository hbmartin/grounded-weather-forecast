"""Zone H: quality over time, read from the artifacts/history ledgers.

Every panel is a trend view over a ledger the nightly report
maintains (``reports/evidence.py``). Unavailable history gets an informational
placeholder. Unreadable ledger files surface separately through
``unreadable_artifacts``.
"""

import math
from collections.abc import Mapping, Sequence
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
_EVALUATION_KEYS = ("evaluation_created_at", "evaluation_id")


def _densify(labels: Sequence[str], values: Mapping[str, float]) -> list[float | None]:
    return [values.get(label) for label in labels]


def _series_is_worsening(points: Sequence[float]) -> bool:
    """Compare the latest of at least two verified points with its history."""
    if len(points) < 2:
        return False
    baseline = median(points[-8:-1])
    return baseline > 0.0 and points[-1] > _TREND_AMBER * baseline


def _recent_quality_window(points: pl.DataFrame) -> pl.DataFrame:
    # Timestamps and evaluation IDs order the points before the last-wins collapse.
    labels = list(dict.fromkeys(points["label"].to_list()))[-_MAX_POINTS:]
    return points.filter(pl.col("label").is_in(labels)).unique(
        ["series", "label"], keep="last", maintain_order=True
    )


def _incomplete_evaluations(points: pl.DataFrame) -> str | None:
    affected = (
        points.filter(pl.col("incomplete"))
        .group_by("series")
        .agg(pl.col("label").sort())
        .sort("series")
    )
    if affected.is_empty():
        return None
    details = ", ".join(
        f"{name} ({', '.join(dates)})" for name, dates in affected.iter_rows()
    )
    return f"Incomplete evaluations — {details}"


def _backtest_trend_points(quality: pl.DataFrame) -> pl.DataFrame:
    if quality.is_empty():
        return quality
    finite = pl.col("recent_mae").is_finite()
    usable = (
        without_recorded_overflow(quality)
        .filter(
            pl.col("source_kind") == "live",
            pl.col("evaluation_created_at").is_not_null(),
            pl.col("n") >= _MIN_TREND_N,
            pl.col("recent_mae").is_not_null(),
            pl.col("recent_n") > 0,
        )
        .with_columns(
            pl.col("n_overflow").is_null().alias("unverified")
            if "n_overflow" in quality.columns
            else pl.lit(value=True).alias("unverified")
        )
    )
    # H1 can still use a bucket if another eligible method scored it.
    per_slice = usable.group_by(
        [*_EVALUATION_KEYS, "product", "variable", "truth_semantics", "lead_bucket"]
    ).agg(
        pl.col("recent_mae").filter(finite).min().alias("bucket_best"),
        pl.col("recent_n").filter(finite).max().alias("bucket_n"),
        pl.col("unverified").filter(finite).any(),
        (~finite.any()).alias("incomplete"),
    )
    return (
        per_slice.group_by([*_EVALUATION_KEYS, "product", "variable"])
        .agg(
            (
                (pl.col("bucket_best") * pl.col("bucket_n")).sum()
                / pl.col("bucket_n").sum()
            ).alias("recent_mae"),
            pl.col("bucket_n").sum().alias("weight"),
            pl.col("unverified").any(),
            pl.col("incomplete").any(),
        )
        .with_columns(
            (pl.col("incomplete") | ~pl.col("recent_mae").is_finite()).alias(
                "incomplete"
            ),
            (pl.col("product") + "." + pl.col("variable")).alias("series"),
            pl.col("evaluation_created_at").dt.date().cast(pl.String).alias("label"),
        )
        .with_columns(
            pl.when(~pl.col("incomplete"))
            .then(pl.col("recent_mae"))
            .alias("recent_mae")
        )
        .sort(*_EVALUATION_KEYS)
    )


def _backtest_trend_panel(ctx: DashboardContext) -> Panel:
    per_variable = _backtest_trend_points(
        ctx.evidence_history.get("quality", pl.DataFrame())
    )
    if per_variable.is_empty():
        return empty_panel(
            "h1",
            "h1",
            "Recent-window backtest MAE",
            "info",
            "No usable live scores in the quality ledger yet.",
        )
    recent = _recent_quality_window(per_variable)
    top = (
        recent.group_by("series")
        .agg(pl.col("weight").sum().alias("total"))
        .sort(["total", "series"], descending=[True, False])
        .head(_MAX_SERIES)["series"]
        .to_list()
    )
    shown = recent.filter(pl.col("series").is_in(top))
    labels = list(dict.fromkeys(shown["label"].to_list()))
    series: list[tuple[str, list[float | None]]] = []
    unverified: dict[str, list[float | None]] = {}
    break_gaps = set(shown.filter(pl.col("incomplete"))["series"].to_list())
    latest_incomplete = (
        recent.group_by("series").agg(pl.col("incomplete").last())["incomplete"].any()
    )
    worsening = 0
    assessable = 0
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
        latest = rows.row(-1, named=True)
        verified = [value for value in values if value is not None]
        if (
            latest["recent_mae"] is not None
            and not latest["unverified"]
            and len(verified) >= 2
        ):
            assessable += 1
            worsening += int(_series_is_worsening(verified))
        series.append((name, values))
    status: PanelStatus = (
        "amber"
        if worsening
        else "info"
        if not assessable or latest_incomplete
        else "ok"
    )
    return Panel(
        panel_id="h1",
        title="Recent-window backtest MAE",
        status=status,
        copy=PANEL_COPY["h1"],
        stats=(
            Stat("series", str(len(series))),
            Stat("evaluations", str(len(labels))),
            Stat("worsening", str(worsening), status),
        ),
        intro=_incomplete_evaluations(recent),
        empty_reason="No usable live scores in the quality ledger yet.",
        chart=(
            line_chart(
                labels,
                series,
                y_label="recent MAE (14d window)",
                unverified=unverified,
                break_gaps=break_gaps,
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


def _recent_coverage_points(quality: pl.DataFrame) -> pl.DataFrame:
    if "recent_coverage80" not in quality.columns:
        return pl.DataFrame()
    live = quality.filter(
        pl.col("source_kind") == "live",
        pl.col("evaluation_created_at").is_not_null(),
    )
    latest = (
        live.select("product", *_EVALUATION_KEYS)
        .unique()
        .sort(*_EVALUATION_KEYS)
        .group_by("product")
        .agg(pl.struct(*_EVALUATION_KEYS).last().alias("latest"))
    )
    finite = pl.col("recent_coverage80").is_finite()
    return (
        live.filter(pl.col("recent_coverage80").is_not_null())
        .with_columns(pl.col("recent_n").fill_null(pl.col("n")).alias("weight"))
        .filter(pl.col("weight") > 0)
        .group_by([*_EVALUATION_KEYS, "product", "method_id"])
        .agg(
            (
                (
                    pl.col("recent_coverage80").filter(finite)
                    * pl.col("weight").filter(finite)
                ).sum()
                / pl.col("weight").filter(finite).sum()
            ).alias("coverage80"),
            pl.col("weight").filter(finite).sum().alias("weight"),
            (~finite.all()).alias("incomplete"),
        )
        .join(latest, on="product")
        .with_columns(
            (pl.col("incomplete") | ~pl.col("coverage80").is_finite()).alias(
                "incomplete"
            ),
            (pl.struct(*_EVALUATION_KEYS) == pl.col("latest")).alias("current"),
            (pl.col("product") + "." + pl.col("method_id")).alias("series"),
            pl.col("evaluation_created_at").dt.date().cast(pl.String).alias("label"),
        )
        .with_columns(
            pl.when(~pl.col("incomplete"))
            .then(pl.col("coverage80"))
            .alias("coverage80")
        )
        .sort(*_EVALUATION_KEYS)
    )


def _recent_coverage_panel(ctx: DashboardContext) -> Panel:
    per_method = _recent_coverage_points(
        ctx.evidence_history.get("quality", pl.DataFrame())
    )
    if per_method.is_empty():
        return empty_panel(
            "h6",
            "h6",
            "Recent-window interval coverage",
            "info",
            "No usable recent-window coverage in the quality ledger yet.",
        )
    recent = _recent_quality_window(per_method)
    top = (
        recent.group_by("series")
        .agg(
            (pl.col("current") & pl.col("coverage80").is_not_null())
            .any()
            .alias("has_current"),
            pl.col("weight").sum().alias("total"),
        )
        .sort(["has_current", "total", "series"], descending=[True, True, False])
        .head(_MAX_SERIES)["series"]
        .to_list()
    )
    shown = recent.filter(pl.col("series").is_in(top))
    labels = list(dict.fromkeys(shown["label"].to_list()))
    finite_points = shown.filter(pl.col("coverage80").is_not_null())
    enough_dates = finite_points["label"].n_unique() >= 2
    current_coverage = dict(
        finite_points.filter(pl.col("current"))
        .select("series", "coverage80")
        .iter_rows()
    )
    current_incomplete = recent.filter(pl.col("current"))["incomplete"].any()
    series: list[tuple[str, list[float | None]]] = []
    break_gaps: set[str] = set()
    for name in top:
        rows = shown.filter(pl.col("series") == name)
        points = dict(rows.select("label", "coverage80").iter_rows())
        label = name if name in current_coverage else f"{name} (history only)"
        if rows["incomplete"].any():
            break_gaps.add(label)
        series.append((label, _densify(labels, points)))
    off_target = sum(
        abs(value - _COVERAGE_TARGET) > _COVERAGE_AMBER + _COVERAGE_BOUNDARY_TOLERANCE
        for value in current_coverage.values()
    )
    status: PanelStatus = (
        "amber"
        if enough_dates and off_target
        else "info"
        if not enough_dates or not current_coverage or current_incomplete
        else "ok"
    )
    return Panel(
        panel_id="h6",
        title="Recent-window interval coverage",
        status=status,
        copy=PANEL_COPY["h6"],
        stats=(
            Stat("interval methods", str(len(series))),
            Stat("off target", str(off_target), status),
        ),
        intro=_incomplete_evaluations(recent),
        empty_reason="No usable recent-window coverage in the quality ledger yet.",
        chart=(
            line_chart(
                labels,
                series,
                y_label="coverage80 (14d window)",
                reference=("target 0.80", _COVERAGE_TARGET),
                break_gaps=break_gaps,
            )
            if not finite_points.is_empty()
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
