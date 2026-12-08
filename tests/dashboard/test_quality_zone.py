"""Zone H: quality-over-time panels reading the evidence ledgers."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from conftest import write_config

from grounded_weather_forecast.backtest.minutely import AnchorTau
from grounded_weather_forecast.dashboard.context import collect_context
from grounded_weather_forecast.dashboard.derive import derive
from grounded_weather_forecast.dashboard.zones import quality_history
from grounded_weather_forecast.reports.evidence import (
    CHURN_LEDGER,
    EPROCESS_WEALTH_LEDGER,
    EVALUATIONS_LEDGER,
    QUALITY_LEDGER,
    SERVED_QUALITY_LEDGER,
    VERDICTS_LEDGER,
    append_ledger,
    ledger_path,
)

NOW = datetime(2026, 8, 6, 12, 0, tzinfo=UTC)


def context_with(tmp_path, spec, rows, *, config=None):
    if config is None:
        config = write_config(tmp_path)
    # schema= so row dicts predating newer ledger columns null-fill them.
    frame = pl.DataFrame(rows, schema=dict(spec.schema)).select(spec.schema.names())
    append_ledger(frame, ledger_path(config, spec), spec, now=NOW)
    return collect_context(config, now=NOW)


def build_zone(ctx):
    return quality_history.build(ctx, derive(ctx))


def quality_rows(n_variables=1, evaluations=2, worsen=False):
    rows = []
    for evaluation in range(evaluations):
        for variable_index in range(n_variables):
            mae = 1.0
            if worsen and evaluation == evaluations - 1:
                mae = 5.0
            rows.append(
                {
                    "recorded_at": NOW,
                    "evaluation_id": f"eval{evaluation}",
                    "evaluation_created_at": NOW
                    - timedelta(days=evaluations - evaluation),
                    "product": "hourly",
                    "source_kind": "live",
                    "variable": f"var{variable_index}",
                    "truth_semantics": "mean",
                    "lead_bucket": "0-1h",
                    "method_id": "equal_weight",
                    "n": 100,
                    "n_overflow": 0,
                    "n_valid_times": 90,
                    "coverage": 1.0,
                    "mae": mae,
                    "rmse": mae,
                    "bias": 0.0,
                    "coverage80": None,
                    "coverage90": None,
                    "crps": None,
                    "pinball": None,
                    "recent_mae": mae,
                    "recent_n": 40,
                    "code_version": "code1",
                    "config_fingerprint": "cfg1",
                    "dataset_fingerprint": "ds1",
                }
            )
    return rows


class TestColdContext:
    def test_all_panels_render_young_history(self, tmp_path):
        ctx = collect_context(write_config(tmp_path), now=NOW)
        zone = build_zone(ctx)
        assert zone.zone_id == "H"
        assert len(zone.panels) == 6
        for panel in zone.panels:
            assert panel.status == "info"
            assert panel.empty_reason is not None


class TestBacktestTrend:
    def test_first_verified_evaluation_has_a_visible_point(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, quality_rows(evaluations=1))
        panel = build_zone(ctx).panels[0]
        assert panel.chart is not None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [1.0]
        assert dataset["pointRadius"] == 2

    def test_new_variable_has_a_visible_point_on_an_existing_chart(self, tmp_path):
        rows = quality_rows(evaluations=3)
        rows.append({**rows[-1], "variable": "new_variable", "recent_mae": 2.0})
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.chart is not None
        datasets = {row["label"]: row for row in panel.chart.config["data"]["datasets"]}
        assert datasets["hourly.new_variable"]["data"] == [None, None, 2.0]
        assert datasets["hourly.new_variable"]["pointRadius"] == 2
        assert datasets["hourly.var0"]["pointRadius"] == 0

    def test_series_capped_at_eight(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, quality_rows(n_variables=12))
        panel = build_zone(ctx).panels[0]
        assert panel.chart is not None
        datasets = panel.chart.config["data"]["datasets"]
        assert len(datasets) == 8
        assert all(dataset["pointRadius"] == 0 for dataset in datasets)

    def test_only_displayed_series_supply_axis_dates(self, tmp_path):
        rows = quality_rows(n_variables=8)
        rows.append(
            {
                **rows[-1],
                "variable": "hidden",
                "evaluation_id": "older",
                "evaluation_created_at": rows[0]["evaluation_created_at"]
                - timedelta(days=1),
                "recent_n": 1,
            }
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.chart is not None
        assert len(panel.chart.config["data"]["labels"]) == 2
        assert {stat.label: stat.value for stat in panel.stats}["evaluations"] == "2"

    def test_series_ranking_excludes_weight_outside_the_window(self, tmp_path):
        rows = quality_rows(n_variables=8, evaluations=60)
        rows.extend(
            (
                {
                    **rows[-1],
                    "variable": "low_weight",
                    "recent_n": 1,
                },
                {
                    **rows[0],
                    "variable": "low_weight",
                    "evaluation_id": "old",
                    "evaluation_created_at": rows[0]["evaluation_created_at"]
                    - timedelta(days=1),
                    "recent_n": 100_000,
                },
            )
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.chart is not None
        payload = panel.chart.config["data"]
        assert len(payload["labels"]) == 60
        assert {dataset["label"] for dataset in payload["datasets"]} == {
            f"hourly.var{index}" for index in range(8)
        }

    def test_worsening_series_goes_amber(self, tmp_path):
        ctx = context_with(
            tmp_path, QUALITY_LEDGER, quality_rows(evaluations=4, worsen=True)
        )
        panel = build_zone(ctx).panels[0]
        assert panel.status == "amber"

    def test_stable_series_is_ok(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, quality_rows(evaluations=4))
        assert build_zone(ctx).panels[0].status == "ok"

    @pytest.mark.parametrize("retired_mae", [math.inf, 5.0])
    def test_retired_series_is_history_only_for_status(self, tmp_path, retired_mae):
        active = quality_rows()
        retired = [
            {
                **row,
                "variable": "retired",
                "evaluation_id": f"retired-{row['evaluation_id']}",
                "evaluation_created_at": row["evaluation_created_at"]
                - timedelta(days=8),
                "recent_mae": mae,
            }
            for row, mae in zip(active, [1.0, retired_mae], strict=True)
        ]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, active + retired)
        ).panels[0]
        assert panel.status == "ok"
        assert panel.stats[2].value == "0"
        assert "hourly.retired" in {
            dataset["label"] for dataset in panel.chart.config["data"]["datasets"]
        }
        expected = "Stale evaluations — hourly.retired (2026-07-28)"
        if not math.isfinite(retired_mae):
            expected = (
                f"Incomplete evaluations — hourly.retired (2026-07-28). {expected}"
            )
        assert panel.intro == expected

    @pytest.mark.parametrize("days", [2, 200])
    def test_daily_worsening_expires_independently_of_hourly(self, tmp_path, days):
        hourly = quality_rows(evaluations=60)
        daily = [
            {
                **row,
                "product": "daily",
                "evaluation_created_at": row["evaluation_created_at"]
                - timedelta(days=days),
            }
            for row in quality_rows(worsen=True)
        ]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, hourly + daily)
        ).panels[0]
        if days == 2:
            assert panel.status == "amber"
            assert panel.intro == "Current worsening — daily.var0"
        else:
            assert panel.status == "ok"
            assert panel.intro is None
            assert all(
                not dataset["label"].startswith("daily.")
                for dataset in panel.chart.config["data"]["datasets"]
            )

    @pytest.mark.parametrize("attempted", [False, True])
    def test_partial_evaluation_retains_omitted_alert_but_flags_attempted_failure(
        self, tmp_path, attempted
    ):
        rows = quality_rows(n_variables=2, evaluations=3, worsen=True)
        healthy = {
            **rows[-2],
            "evaluation_id": "partial",
            "evaluation_created_at": rows[-2]["evaluation_created_at"]
            + timedelta(hours=1),
            "recent_mae": 1.0,
        }
        rows.append(healthy)
        if attempted:
            rows.append(
                {
                    **healthy,
                    "variable": "var1",
                    "mae": None,
                    "recent_mae": None,
                    "recent_n": None,
                }
            )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        if attempted:
            assert panel.status == "info"
            assert panel.stats[2].value == "0"
            assert panel.intro == "Incomplete evaluations — hourly.var1 (2026-08-05)"
        else:
            assert panel.status == "amber"
            assert panel.stats[2].value == "1"
            assert panel.intro == "Current worsening — hourly.var1"

    def test_h1_counts_and_names_current_issues_outside_the_chart(self, tmp_path):
        rows = quality_rows(n_variables=9, worsen=True)
        rows.append({**rows[-1], "variable": "incomplete", "recent_mae": math.inf})
        rows.append(
            {
                **rows[0],
                "variable": "historical",
                "evaluation_id": "historic",
                "evaluation_created_at": NOW - timedelta(days=4),
                "recent_mae": math.inf,
            }
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "amber"
        assert panel.stats[2].value == "9"
        assert "hourly.incomplete (2026-08-05, outside chart)" in panel.intro
        assert "hourly.var8 (outside chart)" in panel.intro
        assert "Stale evaluations — hourly.historical (2026-08-02)" in panel.intro

    def test_worsening_uses_the_median_of_an_even_history(self, tmp_path):
        rows = quality_rows(evaluations=3)
        for row, mae in zip(rows, [1.0, 3.0, 2.5], strict=True):
            row["recent_mae"] = mae
        assert (
            build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0].status
            == "amber"
        )

    @pytest.mark.parametrize("nonfinite", [math.inf, -math.inf, math.nan])
    def test_nonfinite_mae_does_not_count_toward_the_trend(self, tmp_path, nonfinite):
        rows = quality_rows()
        rows[-1]["recent_mae"] = nonfinite
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"
        assert panel.chart is not None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [
            {"x": "2026-08-04", "y": 1.0},
            {"x": "2026-08-05", "y": None},
        ]
        assert dataset["pointRadius"] == 2
        assert dataset["spanGaps"] is False
        assert panel.intro == "Incomplete evaluations — hourly.var0 (2026-08-05)"

    @pytest.mark.parametrize(
        "lost_bucket",
        [
            None,
            {"recent_mae": math.inf},
            {"recent_mae": None},
            {"n_overflow": 1},
            {"recent_n": 0},
        ],
        ids=["absent", "infinite", "null", "overflow", "zero-weight"],
    )
    def test_lost_bucket_leaves_a_gap_instead_of_an_improvement(
        self, tmp_path, lost_bucket
    ):
        rows = quality_rows(evaluations=3)
        bucket = [{**row, "lead_bucket": "1-6h", "recent_mae": 3.0} for row in rows]
        rows.extend(bucket[:-1])
        if lost_bucket is not None:
            rows.append({**bucket[-1], **lost_bucket})
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"
        assert panel.chart is not None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [
            {"x": "2026-08-03", "y": 2.0},
            {"x": "2026-08-04", "y": 2.0},
            {"x": "2026-08-05", "y": None},
        ]
        assert dataset["spanGaps"] is False
        assert dataset["pointRadius"] == 2

    def test_attempted_bucket_failures_stay_incomplete_until_recovery(self, tmp_path):
        rows = quality_rows(evaluations=4)
        rows.extend(
            {
                **row,
                "lead_bucket": "1-6h",
                "recent_mae": None if index == 1 else 3.0,
                "n_overflow": int(index == 2),
            }
            for index, row in enumerate(rows[:])
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "ok"
        assert (
            panel.intro
            == "Incomplete evaluations — hourly.var0 (2026-08-03, 2026-08-04)"
        )
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert [entry["y"] for entry in dataset["data"]] == [2.0, None, None, 2.0]

    @pytest.mark.parametrize("replacement", [None, "renamed"])
    def test_absent_bucket_set_is_replaced_after_two_distinct_dates(
        self, tmp_path, replacement
    ):
        rows = quality_rows(evaluations=5)
        candidate = rows[2]
        retry = {
            **candidate,
            "evaluation_id": "same-day-retry",
            "evaluation_created_at": candidate["evaluation_created_at"]
            + timedelta(minutes=30),
        }
        rows.extend(
            {**row, "lead_bucket": "1-6h", "recent_mae": 3.0} for row in rows[:2]
        )
        if replacement:
            rows.extend(
                {**row, "lead_bucket": replacement, "recent_mae": 2.0}
                for row in [*rows[2:5], retry]
            )
        rows.append(retry)
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "ok"
        assert panel.intro == "Incomplete evaluations — hourly.var0 (2026-08-03)"
        (dataset,) = panel.chart.config["data"]["datasets"]
        new_mae = 1.5 if replacement else 1.0
        assert [entry["y"] for entry in dataset["data"]] == [
            2.0,
            2.0,
            None,
            new_mae,
            new_mae,
        ]

    def test_same_day_bucket_failure_restarts_confirmation_before_later_omission(
        self, tmp_path
    ):
        seed, first_omission, failed, next_date = quality_rows(evaluations=4)
        rows = [
            seed,
            {**seed, "lead_bucket": "1-6h", "recent_mae": 3.0},
            first_omission,
            failed,
            {
                **failed,
                "lead_bucket": "1-6h",
                "recent_mae": 3.0,
                "n_overflow": 1,
            },
            {
                **failed,
                "evaluation_id": "same-day-omission",
                "evaluation_created_at": failed["evaluation_created_at"]
                + timedelta(hours=1),
            },
        ]
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"
        assert (
            panel.intro
            == "Incomplete evaluations — hourly.var0 (2026-08-03, 2026-08-04)"
        )
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert [entry["y"] for entry in dataset["data"]] == [2.0, None, None]

        updated = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [next_date])
        ).panels[0]
        (dataset,) = updated.chart.config["data"]["datasets"]
        assert [entry["y"] for entry in dataset["data"]] == [2.0, None, None, 1.0]

    def test_one_extra_bucket_does_not_change_the_expected_set(self, tmp_path):
        rows = quality_rows(evaluations=6)
        rows.append({**rows[2], "lead_bucket": "1-6h", "recent_mae": 3.0})
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "ok"
        assert panel.intro is None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [1.0, 1.0, 2.0, 1.0, 1.0, 1.0]

    def test_h1_accepts_a_new_truth_semantics_scope(self, tmp_path):
        rows = quality_rows(evaluations=6)
        for row in rows[3:]:
            row.update(truth_semantics="inst", recent_mae=3.0)
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "ok"
        assert panel.intro is None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]

    def test_alternating_windows_keep_independent_bucket_expectations(self, tmp_path):
        rows = quality_rows(evaluations=6)
        catalog = [
            {
                **row,
                "window": window,
            }
            for row, window in zip(rows, ["expanding", "rolling"] * 3, strict=True)
        ]
        rows.extend(
            {**row, "lead_bucket": "1-6h", "recent_mae": 3.0} for row in rows[::2]
        )
        context_with(tmp_path, QUALITY_LEDGER, rows)
        panel = build_zone(context_with(tmp_path, EVALUATIONS_LEDGER, catalog)).panels[
            0
        ]
        assert panel.status == "ok"
        assert panel.intro is None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [2.0, 1.0, 2.0, 1.0, 2.0, 1.0]

    def test_h1_uses_same_day_rolling_history_behind_expanding_chart_points(
        self, tmp_path
    ):
        rolling = quality_rows(evaluations=3, worsen=True)
        expanding = [
            {
                **row,
                "evaluation_id": f"expanding-{row['evaluation_id']}",
                "evaluation_created_at": row["evaluation_created_at"]
                + timedelta(hours=1),
                "recent_mae": 5.0,
            }
            for row in rolling[:-1]
        ]
        catalog = [{**row, "window": "rolling"} for row in rolling] + [
            {**row, "window": "expanding"} for row in expanding
        ]
        context_with(tmp_path, QUALITY_LEDGER, rolling + expanding)
        panel = build_zone(context_with(tmp_path, EVALUATIONS_LEDGER, catalog)).panels[
            0
        ]
        assert panel.status == "amber"
        assert panel.stats[-1].value == "1"
        assert panel.intro == "Current worsening — hourly.var0"
        chart = panel.chart.config["data"]
        assert chart["labels"] == ["2026-08-03", "2026-08-04", "2026-08-05"]
        (dataset,) = chart["datasets"]
        assert dataset["data"] == [5.0, 5.0, 5.0]

    def test_h1_resets_its_bucket_baseline_on_config_change(self, tmp_path):
        rows = quality_rows(evaluations=3)
        rows[-1].update(config_fingerprint="new", recent_mae=8.0)
        rows.extend(
            {**row, "lead_bucket": "1-6h", "recent_mae": 3.0} for row in rows[:-1]
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"
        assert panel.intro is None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [2.0, 2.0, 8.0]

    def test_h1_does_not_compare_two_different_complete_bucket_sets(self, tmp_path):
        rows = quality_rows()
        rows.append({**rows[-1], "truth_semantics": "inst", "recent_mae": 9.0})
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"
        assert panel.intro is None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [1.0, 5.0]

    def test_h1_explains_an_attempt_without_any_recent_weight(self, tmp_path):
        rows = [{**row, "recent_n": 0} for row in quality_rows()]
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.chart is None
        assert (
            panel.intro
            == "Incomplete evaluations — hourly.var0 (2026-08-04, 2026-08-05)"
        )
        assert panel.empty_reason == "All displayed evaluations are incomplete."

    def test_h1_explains_why_all_incomplete_points_cannot_be_plotted(self, tmp_path):
        rows = [{**row, "recent_mae": math.inf} for row in quality_rows()]
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.chart is None
        assert panel.empty_reason == "All displayed evaluations are incomplete."
        assert (
            panel.intro
            == "Incomplete evaluations — hourly.var0 (2026-08-04, 2026-08-05)"
        )

    def test_valid_method_covers_a_failed_peer_in_the_same_bucket(self, tmp_path):
        rows = quality_rows(evaluations=3, worsen=True)
        rows.append({**rows[-1], "method_id": "failed", "recent_mae": math.inf})
        rows.append({**rows[-1], "lead_bucket": "1-6h", "recent_mae": None})
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "amber"
        assert panel.intro == "Current worsening — hourly.var0"
        assert panel.chart is not None
        (dataset,) = panel.chart.config["data"]["datasets"]
        assert dataset["data"] == [1.0, 1.0, 5.0]

    def test_overflowed_method_does_not_improve_trend(self, tmp_path):
        rows = quality_rows()
        rows.append(
            {**rows[-1], "method_id": "challenger", "recent_mae": 0.1, "n_overflow": 1}
        )
        trend = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0].chart
        assert trend is not None
        assert trend.config["data"]["datasets"][0]["data"] == [1.0, 1.0]

    def test_unverified_history_is_visible_without_triggering_an_alert(self, tmp_path):
        rows = quality_rows(evaluations=4)
        rows.extend(
            {**row, "method_id": "challenger", "recent_mae": 0.1, "n_overflow": None}
            for row in rows[:2]
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "ok"
        datasets = panel.chart.config["data"]["datasets"]
        assert [point["y"] for point in datasets[0]["data"]] == [None, None, 1.0, 1.0]
        assert datasets[1]["label"].endswith("(overflow unverified)")
        assert [point["y"] for point in datasets[1]["data"]] == [0.1, 0.1, None, None]
        assert datasets[1]["pointRadius"] == 2
        assert datasets[1]["borderDash"] == [4, 4]

    def test_unverified_latest_point_keeps_the_trend_informational(self, tmp_path):
        rows = quality_rows(evaluations=4, worsen=True)
        rows[-1]["n_overflow"] = None
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[0]
        assert panel.status == "info"


@pytest.mark.parametrize("points", [[], [1.0]])
def test_short_history_cannot_assess_worsening(points):
    assert not quality_history._series_is_worsening(points)


def churn_rows(changed_count=2, total=4):
    rows = []
    for index in range(total):
        rows.append(
            {
                "recorded_at": NOW,
                "from_release_id": "relA",
                "to_release_id": "relB",
                "from_promoted_at": NOW - timedelta(days=1),
                "to_promoted_at": NOW,
                "slice_key": f"hourly.var{index}.0-1h",
                "product": "hourly",
                "variable": f"var{index}",
                "lead_bucket": "0-1h",
                "from_method": "equal_weight",
                "to_method": "harmonic" if index < changed_count else "equal_weight",
                "changed": index < changed_count,
                "from_mae": 1.0,
                "to_mae": 0.9,
                "from_n": 100,
                "to_n": 100,
                "dataset_fingerprint": "ds1",
                "config_fingerprint": "cfg1",
                "code_version": "code1",
            }
        )
    return rows


class TestChurnPanel:
    def test_rate_and_diff_table(self, tmp_path):
        ctx = context_with(tmp_path, CHURN_LEDGER, churn_rows())
        panel = build_zone(ctx).panels[1]
        assert panel.status == "amber"  # 2/4 = 0.5
        assert panel.table is not None
        assert len(panel.table.rows) == 2  # changed slices only
        assert panel.stats[0].value == "50%"

    def test_low_churn_is_ok(self, tmp_path):
        ctx = context_with(
            tmp_path, CHURN_LEDGER, churn_rows(changed_count=1, total=10)
        )
        assert build_zone(ctx).panels[1].status == "ok"


def served_rows(days=7, live=2.0, backtest=1.0):
    rows = []
    for day in range(days):
        recorded_at = NOW - timedelta(days=days - day)
        rows.append(
            {
                "recorded_at": recorded_at,
                "as_of_date": recorded_at.date(),
                "product": "hourly",
                "variable": "temp_c",
                "truth_semantics": "mean",
                "lead_bucket": "0-1h",
                "method_id": "equal_weight",
                "release_id": "relA",
                "dataset_fingerprint": "ds1",
                "n": 24,
                "live_mae": live,
                "live_rmse": live,
                "live_bias": 0.0,
                "backtest_mae": backtest,
                "mae_gap": live - backtest,
                "backtest_evaluation_id": "eval1",
                "backtest_evaluation_created_at": NOW - timedelta(days=days + 1),
                "backtest_dataset_fingerprint": "ds1",
                "backtest_code_version": "code1",
                "backtest_config_fingerprint": "cfg1",
                "code_version": "code1",
                "config_fingerprint": "cfg1",
            }
        )
    return rows


class TestServedPromise:
    def test_red_past_gap_factor(self, tmp_path):
        # live 2.0 > live_gap_factor (1.5) * backtest 1.0
        ctx = context_with(tmp_path, SERVED_QUALITY_LEDGER, served_rows())
        assert build_zone(ctx).panels[2].status == "red"

    def test_balanced_history_is_ok(self, tmp_path):
        ctx = context_with(
            tmp_path, SERVED_QUALITY_LEDGER, served_rows(live=1.0, backtest=1.0)
        )
        panel = build_zone(ctx).panels[2]
        assert panel.status == "ok"
        assert panel.chart is not None


def verdict_rows(agree=0.7, days=3):
    rows = []
    for day in range(days):
        moment = NOW - timedelta(days=days - day)
        for name, value in (
            ("recalib_win_share_cqr", 0.6),
            ("gate_agree_rate", agree),
        ):
            rows.append(
                {
                    "recorded_at": moment,
                    "evaluation_id": f"eval{day}",
                    "product": "hourly",
                    "source_kind": "live",
                    "name": name,
                    "value": value,
                    "code_version": "code1",
                    "config_fingerprint": "cfg1",
                    "dataset_fingerprint": "ds1",
                }
            )
    return rows


class TestVerdictsPanel:
    def test_amber_below_agree_threshold(self, tmp_path):
        ctx = context_with(tmp_path, VERDICTS_LEDGER, verdict_rows(agree=0.7))
        panel = build_zone(ctx).panels[3]
        assert panel.status == "amber"

    def test_healthy_agreement_is_ok(self, tmp_path):
        ctx = context_with(tmp_path, VERDICTS_LEDGER, verdict_rows(agree=1.0))
        assert build_zone(ctx).panels[3].status == "ok"

    def test_calibration_failure_preserves_verdicts_chart_and_stats(self, tmp_path):
        ctx = context_with(tmp_path, VERDICTS_LEDGER, verdict_rows(agree=1.0))
        original = build_zone(ctx).panels[3]
        panel = build_zone(
            replace(ctx, recalibration_failures=("scores_hourly_live.parquet",))
        ).panels[3]
        assert panel.status == "amber"
        assert "dataset/scores/scores_hourly_live.parquet" in panel.intro
        assert panel.chart == original.chart
        assert panel.stats == original.stats


def wealth_rows_fixture(pairs=10, resets=0):
    rows = []
    for index in range(pairs):
        for step in (1, 2):
            rows.append(
                {
                    "recorded_at": NOW - timedelta(days=2 - step),
                    "product": "hourly",
                    "pair_key": f"hourly|temp_c|mean|0-1h|cand{index}|ref",
                    "resets": resets,
                    "t": step * 10,
                    "log_e": float(index) + step * 0.1,
                    "lam": 0.3,
                    "scale": 1.0,
                    "config_fingerprint": "cfg1",
                    "code_version": "code1",
                }
            )
    return rows


class TestWealthPanel:
    def test_top_pairs_and_threshold_reference(self, tmp_path):
        ctx = context_with(tmp_path, EPROCESS_WEALTH_LEDGER, wealth_rows_fixture())
        panel = build_zone(ctx).panels[4]
        assert panel.chart is not None
        datasets = panel.chart.config["data"]["datasets"]
        # 6 pairs + the dashed threshold guide
        assert len(datasets) == 7
        guide = datasets[-1]
        assert guide["borderDash"] == [4, 4]
        alpha = ctx.config.promotion.alpha
        assert guide["data"][0] == math.log(1.0 / alpha)

    def test_only_newest_reset_era_plotted(self, tmp_path):
        old_era = wealth_rows_fixture(pairs=1, resets=0)
        new_era = [
            {**row, "resets": 1, "log_e": 9.0} for row in wealth_rows_fixture(pairs=1)
        ]
        ctx = context_with(tmp_path, EPROCESS_WEALTH_LEDGER, old_era + new_era)
        panel = build_zone(ctx).panels[4]
        series = panel.chart.config["data"]["datasets"][0]
        finite = [value for value in series["data"] if value is not None]
        assert all(value == 9.0 for value in finite)


def coverage_rows(coverage80, method_id="conformal_gew", evaluations=2):
    rows = []
    for evaluation in range(evaluations):
        rows.append(
            {
                "recorded_at": NOW,
                "evaluation_id": f"eval{evaluation}",
                "evaluation_created_at": NOW - timedelta(days=evaluations - evaluation),
                "product": "hourly",
                "source_kind": "live",
                "variable": "temp_c",
                "truth_semantics": "mean",
                "lead_bucket": "0-1h",
                "method_id": method_id,
                "n": 100,
                "recent_n": 40,
                "recent_coverage80": coverage80,
                "recent_coverage90": min(coverage80 + 0.1, 1.0),
                "recent_crps": 0.5,
                "code_version": "code1",
                "config_fingerprint": "cfg1",
                "dataset_fingerprint": "ds1",
            }
        )
    return rows


def failed_coverage(row, evaluation_id, created):
    return {
        **row,
        "evaluation_id": evaluation_id,
        "evaluation_created_at": created,
        "n": 0,
        "n_overflow": 30,
        "mae": None,
        "recent_n": None,
        "recent_coverage80": None,
        "recent_coverage90": None,
        "recent_crps": None,
    }


class TestRecentCoveragePanel:
    def test_first_evaluation_shows_the_point_and_coverage_target(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, coverage_rows(0.62, evaluations=1))
        panel = build_zone(ctx).panels[5]
        assert panel.chart is not None
        data = panel.chart.config["data"]
        assert len(data["labels"]) == 1
        series, guide = data["datasets"]
        assert series["pointRadius"] == 2
        assert guide["data"] == [0.80]
        assert guide["pointStyle"] == "line"
        assert guide["pointRadius"] == 5
        assert guide["pointHoverRadius"] == 5
        assert panel.status == "info"
        assert [
            (s.value, s.status) for s in panel.stats if s.label == "off target"
        ] == [("1", "info")]

    def test_off_target_is_amber_with_reference_line(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, coverage_rows(0.62))
        panel = build_zone(ctx).panels[5]
        assert panel.panel_id == "h6"
        assert panel.status == "amber"
        assert panel.chart is not None
        guide = panel.chart.config["data"]["datasets"][-1]
        assert guide["borderDash"] == [4, 4]
        assert guide["data"] == [0.80, 0.80]
        assert guide["pointRadius"] == 0

    def test_on_target_is_ok(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, coverage_rows(0.79))
        panel = build_zone(ctx).panels[5]
        assert panel.status == "ok"

    @pytest.mark.parametrize(
        ("coverage", "status"),
        [(0.70, "ok"), (0.90, "ok"), (0.699, "amber"), (0.901, "amber")],
    )
    def test_coverage_boundaries_are_symmetric(self, tmp_path, coverage, status):
        ctx = context_with(tmp_path, QUALITY_LEDGER, coverage_rows(coverage))
        assert build_zone(ctx).panels[5].status == status

    @pytest.mark.parametrize(
        ("coverages", "expected_status", "expected_points"),
        [
            ((math.nan, math.inf), "info", ()),
            ((0.62, -math.inf), "info", (0.62, None)),
            ((0.62, 0.62, math.nan), "info", (0.62, 0.62, None)),
        ],
    )
    def test_only_finite_coverage_dates_count(
        self, tmp_path, coverages, expected_status, expected_points
    ):
        rows = coverage_rows(0.8, evaluations=len(coverages))
        for row, value in zip(rows, coverages, strict=True):
            row["recent_coverage80"] = value
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert panel.status == expected_status
        assert panel.intro and "Coverage unavailable" in panel.intro
        if not expected_points:
            assert panel.chart is None
            assert panel.empty_reason == "All displayed evaluations are incomplete."
            assert "Earlier gaps" not in panel.intro
        else:
            assert panel.chart is not None
            series, _guide = panel.chart.config["data"]["datasets"]
            assert tuple(point["y"] for point in series["data"]) == expected_points
            assert (
                series["label"]
                == "hourly.temp_c.conformal_gew (latest evaluation incomplete)"
            )

    def test_lost_coverage_bucket_leaves_a_gap_for_the_method(self, tmp_path):
        rows = coverage_rows(0.80, evaluations=3)
        rows.extend(
            {
                **row,
                "lead_bucket": "1-6h",
                "recent_coverage80": math.nan if i == 2 else 0.62,
            }
            for i, row in enumerate(rows[:])
        )
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert panel.status == "info"
        assert panel.chart is not None
        series, _guide = panel.chart.config["data"]["datasets"]
        assert series["data"] == [
            {"x": "2026-08-03", "y": pytest.approx(0.71)},
            {"x": "2026-08-04", "y": pytest.approx(0.71)},
            {"x": "2026-08-05", "y": None},
        ]
        assert series["spanGaps"] is False
        assert (
            panel.intro
            == "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-05)"
        )

    def test_latest_point_only_evaluation_for_same_variable_leaves_history_only(
        self, tmp_path
    ):
        rows = coverage_rows(0.62)
        rows.append(
            {
                **rows[-1],
                "evaluation_id": "latest",
                "evaluation_created_at": NOW,
                "recent_coverage80": None,
                "method_id": "point_only",
                "mae": 1.0,
            }
        )
        # An older product can still have current coverage of its own.
        rows.extend({**row, "product": "daily"} for row in coverage_rows(0.8))
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert panel.status == "ok"
        assert panel.intro is None
        assert {stat.label: stat.value for stat in panel.stats}["off target"] == "0"
        assert panel.chart is not None
        assert {s["label"] for s in panel.chart.config["data"]["datasets"]} == {
            "daily.temp_c.conformal_gew",
            "hourly.temp_c.conformal_gew (history only)",
            "target 0.80",
        }

    @pytest.mark.parametrize("method_id", ["conformal_gew", "failed_point_only"])
    def test_failed_latest_evaluation_is_visible_alongside_healthy_daily(
        self, tmp_path, method_id
    ):
        hourly = coverage_rows(0.62)
        daily = [{**row, "product": "daily"} for row in coverage_rows(0.8)]
        failed = failed_coverage({**hourly[-1], "method_id": method_id}, "failed", NOW)
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, hourly + daily + [failed])
        ).panels[5]
        assert panel.status == "info"
        assert panel.stats[1].value == "0"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        chart = panel.chart.config["data"]
        hourly_series = next(
            d for d in chart["datasets"] if d["label"].startswith("hourly.")
        )
        assert (
            hourly_series["label"]
            == "hourly.temp_c.conformal_gew (latest evaluation incomplete)"
        )
        assert hourly_series["data"][-1] == {"x": "2026-08-06", "y": None}

        recovery = {
            **hourly[-1],
            "evaluation_id": "recovered",
            "evaluation_created_at": NOW + timedelta(hours=1),
        }
        refreshed = context_with(tmp_path, QUALITY_LEDGER, [recovery])
        recovered = build_zone(
            replace(refreshed, now=recovery["evaluation_created_at"])
        ).panels[5]
        assert recovered.status == "amber"
        assert (
            recovered.intro
            == "Current off target — hourly.temp_c.conformal_gew (62.00%)"
        )

    @pytest.mark.parametrize("unusable", [math.nan, math.inf])
    def test_nonfinite_interval_attempt_renews_expectation_before_total_failure(
        self, tmp_path, unusable
    ):
        seed, invalid = coverage_rows(0.80)
        seed["evaluation_created_at"] = NOW - timedelta(days=4)
        invalid["recent_coverage80"] = unusable
        failed = failed_coverage(seed, "latest", NOW)
        wind = {
            **seed,
            "evaluation_id": "latest",
            "evaluation_created_at": NOW,
            "variable": "wind_speed",
        }
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, invalid, failed, wind])

        panel = build_zone(ctx).panels[5]

        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06). "
            "Earlier gaps — hourly.temp_c.conformal_gew (2026-08-05)"
        )
        datasets = {
            entry["label"]: entry["data"]
            for entry in panel.chart.config["data"]["datasets"]
        }
        assert datasets["hourly.temp_c.conformal_gew (latest evaluation incomplete)"][
            -1
        ] == {
            "x": "2026-08-06",
            "y": None,
        }
        assert datasets["hourly.wind_speed.conformal_gew"][-1] == 0.80

    @pytest.mark.parametrize("point_only", [False, True], ids=["failed", "point-only"])
    @pytest.mark.parametrize("beyond_boundary", [False, True])
    def test_first_inferred_gap_requires_an_interval_attempt_within_72_hours(
        self, tmp_path, beyond_boundary, point_only
    ):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - timedelta(
            hours=72, microseconds=int(beyond_boundary)
        )
        failed = failed_coverage(seed, "latest", NOW)
        if point_only:
            failed.update(n=100, n_overflow=0, mae=1.0)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.80)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, failed, *healthy])

        panel = build_zone(ctx).panels[5]

        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unconfirmed — hourly.temp_c.conformal_gew (2026-08-06)"
            if beyond_boundary
            else "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        assert panel.chart is not None
        data = panel.chart.config["data"]
        assert ("2026-08-06" in data["labels"]) is (not beyond_boundary)
        legend = "history only" if beyond_boundary else "latest evaluation incomplete"
        assert f"hourly.temp_c.conformal_gew ({legend})" in {
            series["label"] for series in data["datasets"]
        }

    @pytest.mark.parametrize("point_only", [False, True], ids=["failed", "point-only"])
    def test_nightly_missing_intervals_cannot_renew_grace(self, tmp_path, point_only):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=10)
        failures = [
            failed_coverage(seed, f"failed-{days}", NOW - timedelta(days=days))
            for days in range(9, -1, -1)
        ]
        if point_only:
            failures = [
                {**row, "n": 100, "n_overflow": 0, "mae": 1.0} for row in failures
            ]
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.80)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, *failures, *healthy])

        panel = build_zone(ctx).panels[5]

        assert panel.status == "ok"
        assert panel.intro == (
            "Earlier gaps — hourly.temp_c.conformal_gew (2026-07-28, 2026-07-29, 2026-07-30, 2026-07-31)"
        )
        series = next(
            entry
            for entry in panel.chart.config["data"]["datasets"]
            if entry["label"] == "hourly.temp_c.conformal_gew (history only)"
        )
        assert [point["x"] for point in series["data"] if point["y"] is None] == [
            "2026-07-28",
            "2026-07-29",
            "2026-07-30",
            "2026-07-31",
        ]

        recovery = {
            **seed,
            "evaluation_id": "recovered",
            "evaluation_created_at": NOW + timedelta(hours=1),
        }
        recovered = context_with(tmp_path, QUALITY_LEDGER, [recovery])
        panel = build_zone(
            replace(recovered, now=recovery["evaluation_created_at"])
        ).panels[5]
        assert panel.status == "ok"
        assert panel.intro.startswith("Earlier gaps — hourly.temp_c.conformal_gew")

        retry = failed_coverage(seed, "failed-after-recovery", NOW + timedelta(hours=2))
        refreshed = context_with(tmp_path, QUALITY_LEDGER, [retry])
        panel = build_zone(
            replace(refreshed, now=retry["evaluation_created_at"])
        ).panels[5]
        assert panel.status == "info"
        assert panel.intro.startswith(
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        assert panel.intro.endswith("2026-07-30, 2026-07-31)")

    @pytest.mark.parametrize("required", [None, True], ids=["history", "required"])
    def test_grace_expires_at_the_dashboard_clock_without_a_new_run(
        self, tmp_path, required
    ):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - timedelta(hours=96)
        first = failed_coverage(seed, "first-failure", NOW - timedelta(hours=72))
        repeat = failed_coverage(seed, "repeat-failure", NOW - timedelta(hours=24))
        healthy = [
            {**row, "variable": f"healthy{i}"}
            for row in coverage_rows(0.8)
            for i in range(8)
        ]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, first, repeat, *healthy])
        if required is not None:
            ctx = replace(
                ctx,
                config=replace(
                    ctx.config,
                    interval_expectations={"hourly.temp_c.conformal_gew": required},
                ),
            )

        current = build_zone(ctx).panels[5]
        expired = build_zone(replace(ctx, now=NOW + timedelta(microseconds=1))).panels[
            5
        ]

        assert current.status == "info"
        assert "hourly.temp_c.conformal_gew (latest evaluation incomplete)" in {
            entry["label"] for entry in current.chart.config["data"]["datasets"]
        }
        assert expired.status == "info"
        assert expired.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-05, outside chart)"
            if required
            else "Evaluation failed — hourly.temp_c (2026-08-05)"
        )
        assert all(
            not entry["label"].startswith("hourly.temp_c.")
            for entry in expired.chart.config["data"]["datasets"]
        )

    @pytest.mark.parametrize("beyond_boundary", [False, True])
    def test_usable_run_preserves_expectation_for_an_omitted_method(
        self, tmp_path, beyond_boundary
    ):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - (
            timedelta(hours=72, microseconds=1)
            if beyond_boundary
            else timedelta(days=2)
        )
        omitted = {
            **failed_coverage(seed, "point_only", NOW - timedelta(days=1)),
            "method_id": "point_only",
            "n": 100,
            "n_overflow": 0,
            "mae": 1.0,
        }
        later = {
            **omitted,
            "method_id": "conformal_gew",
            "evaluation_id": "later",
            "evaluation_created_at": NOW,
        }
        healthy = [{**row, "product": "daily"} for row in coverage_rows(0.80)]

        before = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [seed, omitted, *healthy])
        ).panels[5]
        assert before.status == "ok"
        assert before.intro is None

        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, [later])).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unconfirmed — hourly.temp_c.conformal_gew (2026-08-06)"
            if beyond_boundary
            else "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        labels = {entry["label"] for entry in panel.chart.config["data"]["datasets"]}
        marker = "history only" if beyond_boundary else "latest evaluation incomplete"
        assert f"hourly.temp_c.conformal_gew ({marker})" in labels

    @pytest.mark.parametrize("beyond_boundary", [False, True])
    def test_expired_notice_reopens_only_after_a_pause_or_new_interval(
        self, tmp_path, beyond_boundary
    ):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=9)
        attempts = [
            {
                **seed,
                "evaluation_id": f"point-{i}",
                "evaluation_created_at": at,
                "recent_coverage80": None,
                "mae": 1.0,
            }
            for i, at in enumerate(
                (
                    NOW - timedelta(days=7),
                    NOW - timedelta(days=5),
                    NOW - timedelta(hours=72, microseconds=int(beyond_boundary)),
                    NOW,
                )
            )
        ]
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.80)]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [seed, *attempts, *healthy])
        ).panels[5]

        assert panel.status == ("info" if beyond_boundary else "ok")
        assert (
            "Coverage unconfirmed — hourly.temp_c.conformal_gew (2026-08-06)"
            in panel.intro
        ) is beyond_boundary
        assert panel.intro.endswith(
            "Earlier gaps — hourly.temp_c.conformal_gew (2026-07-30, 2026-08-01)"
        )

    @pytest.mark.parametrize("point_only", [False, True], ids=["failed", "point-only"])
    def test_notice_expiry_keeps_only_a_fresh_total_failure_visible(
        self, tmp_path, point_only
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - timedelta(hours=74)
        first = failed_coverage(seed, "first", NOW - timedelta(hours=73))
        latest = failed_coverage(seed, "latest", NOW - timedelta(hours=72))
        if point_only:
            latest.update(n=100, n_overflow=0, mae=1.0)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, first, latest, *healthy])
        notice_deadline = first["evaluation_created_at"] + timedelta(hours=72)
        active = build_zone(replace(ctx, now=notice_deadline)).panels[5]
        assert active.status == "info"
        assert (
            active.intro
            == "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-03)"
        )

        earlier_gap = "Earlier gaps — hourly.temp_c.conformal_gew (2026-08-03)"
        for timestamp in (notice_deadline + timedelta(microseconds=1), NOW):
            panel = build_zone(replace(ctx, now=timestamp)).panels[5]
            assert panel.status == ("ok" if point_only else "info")
            assert panel.intro == (
                earlier_gap
                if point_only
                else "Evaluation failed — hourly.temp_c (2026-08-03)"
            )
            assert panel.chart is not None
            affected = next(
                series
                for series in panel.chart.config["data"]["datasets"]
                if series["label"].startswith("hourly.temp_c.")
            )
            assert affected["label"] == "hourly.temp_c.conformal_gew (history only)"
            assert affected["data"][-1] == {"x": "2026-08-03", "y": None}

        stale = build_zone(replace(ctx, now=NOW + timedelta(microseconds=1))).panels[5]
        assert stale.status == "ok"
        assert (
            stale.intro
            == f"Stale evaluations — hourly.temp_c (2026-08-03). {earlier_gap}"
        )

    def test_earlier_gap_suppression_requires_the_exact_failure_identity(self):
        gap = {
            "product": "hourly",
            "variable": "temp_c",
            "evaluation_created_at": NOW,
            "evaluation_id": "failed",
            "label": NOW.date().isoformat(),
            "inferred_until": None,
            "incomplete": True,
        }
        points = pl.DataFrame(
            [
                {**gap, "series": "hourly.temp_c.failed"},
                {**gap, "series": "hourly.temp_c.other_id", "evaluation_id": "other"},
                {
                    **gap,
                    "series": "hourly.temp_c.other_time",
                    "evaluation_created_at": NOW - timedelta(hours=1),
                },
                {**gap, "series": "daily.temp_c.other_product", "product": "daily"},
                {
                    **gap,
                    "series": "hourly.wind_speed.other_variable",
                    "variable": "wind_speed",
                },
            ]
        )
        current, earlier = quality_history._coverage_gap_dates(
            points, {}, {("hourly", "temp_c"): (NOW, "failed")}, NOW
        )
        assert current == []
        assert earlier == {
            name: [NOW.date().isoformat()]
            for name in (
                "hourly.temp_c.other_id",
                "hourly.temp_c.other_time",
                "daily.temp_c.other_product",
                "hourly.wind_speed.other_variable",
            )
        }

    @pytest.mark.parametrize(
        ("age", "override", "expected"),
        [
            (timedelta(days=30), "", "Coverage unconfirmed"),
            (timedelta(days=30, microseconds=1), "", None),
            (timedelta(days=40), "", None),
            (
                timedelta(days=40),
                '"hourly.temp_c.conformal_gew" = true',
                "Coverage unavailable",
            ),
        ],
        ids=["inclusive", "over-boundary", "old-report", "required"],
    )
    def test_restart_notices_require_recent_interval_history_by_default(
        self, tmp_path, age, override, expected
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - age
        earlier = failed_coverage(seed, "earlier", NOW - timedelta(days=5))
        restarted = failed_coverage(seed, "restart", NOW)
        for row in (earlier, restarted):
            row.update(n=100, n_overflow=0, mae=1.0)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        config = write_config(
            tmp_path, extra_toml=f"[dashboard.interval_expectations]\n{override}"
        )
        ctx = context_with(
            tmp_path,
            QUALITY_LEDGER,
            [seed, earlier, restarted, *healthy],
            config=config,
        )

        panel = build_zone(ctx).panels[5]
        assert panel.status == ("info" if expected else "ok")
        assert panel.intro == (
            f"{expected} — hourly.temp_c.conformal_gew (2026-08-06)"
            if expected
            else None
        )

    def test_open_default_notice_keeps_its_deadline_after_interval_lookback_passes(
        self, tmp_path
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=31)
        first = failed_coverage(seed, "first", NOW - timedelta(days=1))
        latest = failed_coverage(seed, "latest", NOW)
        for row in (first, latest):
            row.update(n=100, n_overflow=0, mae=1.0)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, first, latest, *healthy])
        deadline = first["evaluation_created_at"] + timedelta(hours=72)

        active = build_zone(replace(ctx, now=deadline)).panels[5]
        assert active.status == "info"
        assert (
            active.intro
            == "Coverage unconfirmed — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        expired = build_zone(
            replace(ctx, now=deadline + timedelta(microseconds=1))
        ).panels[5]
        assert "Coverage unconfirmed" not in (expired.intro or "")

    def test_required_method_is_reported_without_any_interval_history(self, tmp_path):
        row = failed_coverage(coverage_rows(0.8)[-1], "first-attempt", NOW)
        row.update(n=100, n_overflow=0, mae=1.0)
        ctx = context_with(tmp_path, QUALITY_LEDGER, [row])
        assert build_zone(ctx).panels[5].intro is None
        ctx = replace(
            ctx,
            config=replace(
                ctx.config, interval_expectations={"hourly.temp_c.conformal_gew": True}
            ),
        )

        boundary = NOW + timedelta(hours=72)
        panel = build_zone(replace(ctx, now=boundary)).panels[5]
        assert panel.status == "info"
        assert panel.chart is None
        assert (
            panel.intro
            == "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06, outside chart)"
        )
        expired = build_zone(
            replace(ctx, now=boundary + timedelta(microseconds=1))
        ).panels[5]
        assert expired.intro is None

    @pytest.mark.parametrize("previously_scored", [False, True])
    def test_disabled_method_does_not_trigger_missing_interval_or_failure_alerts(
        self, tmp_path, previously_scored
    ):
        seed = coverage_rows(0.8)[0]
        failed = failed_coverage(seed, "failed", NOW)
        if not previously_scored:
            failed["method_id"] = "point_only"
            subset = failed_coverage(failed, "subset", NOW - timedelta(days=1))
            subset.update(n=100, n_overflow=0, mae=1.0)
        else:
            subset = failed_coverage(
                failed, "previous-failure", NOW - timedelta(days=1)
            )
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, subset, failed, *healthy])
        assert build_zone(ctx).panels[5].status == "info"
        ctx = replace(
            ctx,
            config=replace(
                ctx.config, interval_expectations={"hourly.temp_c.conformal_gew": False}
            ),
        )

        panel = build_zone(ctx).panels[5]
        assert panel.status == "ok"
        assert "Coverage unavailable" not in (panel.intro or "")
        assert "Evaluation failed" not in (panel.intro or "")

    @pytest.mark.parametrize("emitted", [False, True], ids=["inferred", "recorded"])
    def test_subset_run_preserves_a_known_outage_date_and_deadline(
        self, tmp_path, emitted
    ):
        seed = coverage_rows(0.8)[0]
        failure = failed_coverage(seed, "failed", NOW - timedelta(days=1))
        if not emitted:
            failure["method_id"] = "point_only"
        subset = {
            **seed,
            "method_id": "kept",
            "evaluation_id": "subset",
            "evaluation_created_at": NOW,
        }
        ctx = context_with(tmp_path, QUALITY_LEDGER, [seed, failure, subset])

        boundary = failure["evaluation_created_at"] + timedelta(hours=72)
        current = build_zone(replace(ctx, now=boundary)).panels[5]
        assert current.status == "info"
        assert (
            current.intro
            == "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-05)"
        )
        assert current.chart is not None
        chart = current.chart.config["data"]
        affected = next(
            s
            for s in chart["datasets"]
            if s["label"].endswith("(latest evaluation incomplete)")
        )
        assert affected["data"][-1] == {"x": "2026-08-05", "y": None}

        expired = build_zone(
            replace(ctx, now=boundary + timedelta(microseconds=1))
        ).panels[5]
        assert expired.status == "ok"
        assert (
            expired.intro == "Earlier gaps — hourly.temp_c.conformal_gew (2026-08-05)"
        )

    @pytest.mark.parametrize("last_interval_hours", [72, 73, 24 * 365])
    def test_unattributed_failure_requires_recent_interval_evidence(
        self, tmp_path, last_interval_hours
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - timedelta(hours=last_interval_hours)
        subset = failed_coverage(
            {**seed, "method_id": "point_only"}, "subset", NOW - timedelta(days=1)
        )
        subset.update(n=100, n_overflow=0, mae=1.0)
        failed = failed_coverage(subset, "failed", NOW)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [seed, subset, failed, *healthy])
        ).panels[5]

        if last_interval_hours == 72:
            assert panel.status == "info"
            assert panel.intro == "Evaluation failed — hourly.temp_c (2026-08-06)"
        else:
            assert panel.status == "ok"
            assert panel.intro is None

    @pytest.mark.parametrize("beyond_boundary", [False, True])
    def test_last_usable_run_with_a_required_method_is_interval_evidence(
        self, tmp_path, beyond_boundary
    ):
        seed = coverage_rows(0.8)[0]
        last_usable = failed_coverage(
            seed, "usable", NOW - timedelta(hours=72, microseconds=int(beyond_boundary))
        )
        last_usable.update(n=100, n_overflow=0, mae=1.0)
        failed = failed_coverage({**seed, "method_id": "point_only"}, "failed", NOW)
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, [last_usable, failed, *healthy])
        ctx = replace(
            ctx,
            config=replace(
                ctx.config, interval_expectations={"hourly.temp_c.conformal_gew": True}
            ),
        )

        panel = build_zone(ctx).panels[5]
        if beyond_boundary:
            assert panel.status == "ok"
            assert panel.intro is None
        else:
            assert panel.status == "info"
            assert panel.intro == (
                "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-03, outside chart). "
                "Evaluation failed — hourly.temp_c (2026-08-06)"
            )

    def test_outage_after_chart_grace_does_not_label_an_older_same_day_gap(
        self, tmp_path
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=4)
        first = failed_coverage(seed, "first", NOW - timedelta(days=3))
        last_gap = failed_coverage(seed, "last-gap", NOW)
        after_grace = failed_coverage(seed, "after-grace", NOW + timedelta(hours=1))
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(
            tmp_path, QUALITY_LEDGER, [seed, first, last_gap, after_grace, *healthy]
        )
        ctx = replace(
            ctx,
            now=after_grace["evaluation_created_at"],
            config=replace(
                ctx.config, interval_expectations={"hourly.temp_c.conformal_gew": True}
            ),
        )

        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06). "
            "Earlier gaps — hourly.temp_c.conformal_gew (2026-08-03, 2026-08-06)"
        )
        assert panel.chart is not None
        data = panel.chart.config["data"]
        affected = next(
            s for s in data["datasets"] if s["label"].startswith("hourly.temp_c.")
        )
        assert affected["label"] == "hourly.temp_c.conformal_gew (history only)"
        assert affected["data"][-1] == {"x": "2026-08-06", "y": None}

    def test_newer_active_notice_leaves_the_superseded_break_in_earlier_gaps(
        self, tmp_path
    ):
        seed = coverage_rows(0.8)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=3)
        recorded = failed_coverage(seed, "recorded", NOW - timedelta(days=2))
        recorded.update(n=100, n_overflow=0, mae=1.0)
        inferred = failed_coverage(
            {**seed, "method_id": "point_only"}, "inferred", NOW - timedelta(days=1)
        )
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        ctx = context_with(
            tmp_path, QUALITY_LEDGER, [seed, recorded, inferred, *healthy]
        )

        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-05). "
            "Earlier gaps — hourly.temp_c.conformal_gew (2026-08-04)"
        )
        assert panel.chart is not None
        affected = next(
            series
            for series in panel.chart.config["data"]["datasets"]
            if series["label"].startswith("hourly.temp_c.")
        )
        assert affected["data"][-2:] == [
            {"x": "2026-08-04", "y": None},
            {"x": "2026-08-05", "y": None},
        ]

    @pytest.mark.parametrize("kept_has_interval", [False, True])
    def test_total_failure_uses_recorded_methods_and_the_last_usable_run(
        self, tmp_path, kept_has_interval
    ):
        seed = coverage_rows(0.80, evaluations=1)[0]
        seed["evaluation_created_at"] = NOW - timedelta(days=2)
        kept = {
            **seed,
            "evaluation_id": "subset",
            "evaluation_created_at": NOW - timedelta(days=1),
            "method_id": "kept",
            "recent_coverage80": 0.8 if kept_has_interval else None,
            "mae": 1.0,
        }
        failed = failed_coverage(kept, "failed", NOW - timedelta(hours=2))
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.80)]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [seed, kept, failed, *healthy])
        ).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.kept (2026-08-06)"
            if kept_has_interval
            else "Evaluation failed — hourly.temp_c (2026-08-06)"
        )

        # An explicit return restores attribution even when no method produced scores.
        returning = failed_coverage(seed, "returns", NOW - timedelta(hours=1))
        retry = failed_coverage(kept, "fails-after-return", NOW)
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [returning, retry])
        ).panels[5]
        assert panel.status == "info"
        assert panel.intro.startswith(
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        assert "Earlier gaps" not in panel.intro

    @pytest.mark.parametrize("other_method", ["point_only", "conformal_gew"])
    def test_partial_run_preserves_omitted_coverage_until_it_expires(
        self, tmp_path, other_method
    ):
        original = coverage_rows(0.62)
        point_only = {
            **original[-1],
            "evaluation_id": "partial",
            "evaluation_created_at": NOW,
            "variable": "wind_speed",
            "method_id": other_method,
            "mae": 1.0,
            "recent_coverage80": None,
        }
        daily = [{**row, "product": "daily"} for row in coverage_rows(0.8)]
        ctx = context_with(tmp_path, QUALITY_LEDGER, original + daily + [point_only])
        boundary = original[-1]["evaluation_created_at"] + timedelta(hours=72)
        panel = build_zone(replace(ctx, now=boundary)).panels[5]
        assert panel.status == "amber"
        assert (
            panel.intro == "Current off target — hourly.temp_c.conformal_gew (62.00%)"
        )
        expired = build_zone(
            replace(ctx, now=boundary + timedelta(microseconds=1))
        ).panels[5]
        assert expired.status == "info"
        assert expired.stats[1].value == "0"
        assert (
            "Stale evaluations — daily.temp_c (2026-08-05), hourly.temp_c (2026-08-05)"
            == expired.intro
        )

    def test_missing_interval_method_does_not_clear_an_omitted_variables_breach(
        self, tmp_path
    ):
        original = coverage_rows(0.62)
        prior_other_variable = {
            **original[-1],
            "variable": "wind_speed",
            "recent_coverage80": 0.8,
        }
        earlier = {
            **prior_other_variable,
            "evaluation_id": "prior-wind",
            "evaluation_created_at": NOW - timedelta(days=4),
        }
        earlier_gap = failed_coverage(
            earlier, "prior-wind-gap", NOW - timedelta(days=3)
        )
        latest = {
            **prior_other_variable,
            "evaluation_id": "partial",
            "evaluation_created_at": NOW,
            "mae": 0.1,
            "recent_coverage80": None,
        }
        ctx = context_with(
            tmp_path,
            QUALITY_LEDGER,
            [*original, earlier, earlier_gap, prior_other_variable, latest],
        )
        panel = build_zone(ctx).panels[5]
        assert panel.status == "amber"
        assert panel.stats[1].value == "1"
        assert panel.intro == (
            "Current off target — hourly.temp_c.conformal_gew (62.00%). "
            "Coverage unavailable — hourly.wind_speed.conformal_gew (2026-08-06). "
            "Earlier gaps — hourly.wind_speed.conformal_gew (2026-08-03)"
        )

    def test_same_day_success_for_a_different_variable_leaves_the_failed_gap(
        self, tmp_path
    ):
        hourly = coverage_rows(0.8)
        failed = failed_coverage(hourly[-1], "failed", NOW - timedelta(hours=1))
        other_variable = {
            **hourly[-1],
            "evaluation_id": "success",
            "evaluation_created_at": NOW,
            "variable": "wind_speed",
        }
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, hourly + [failed, other_variable])
        ).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06)"
        )
        datasets = {
            entry["label"]: entry["data"]
            for entry in panel.chart.config["data"]["datasets"]
        }
        assert datasets["hourly.temp_c.conformal_gew (latest evaluation incomplete)"][
            -1
        ] == {
            "x": "2026-08-06",
            "y": None,
        }
        assert datasets["hourly.wind_speed.conformal_gew"][-1] == 0.80

    @pytest.mark.parametrize(
        ("previous", "latest", "breach", "fraction"),
        [(0.80, 0.62, "temp_c", "62.00%"), (0.50, 0.80, "wind_speed", "50.00%")],
    )
    def test_partial_interval_run_keeps_chart_and_alert_on_the_same_measurements(
        self, tmp_path, previous, latest, breach, fraction
    ):
        before, after = coverage_rows(previous)
        wind = {**before, "variable": "wind_speed"}
        after["recent_coverage80"] = latest

        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [before, wind, after])
        ).panels[5]

        assert panel.status == "amber"
        assert panel.stats[1].value == "1"
        assert (
            panel.intro
            == f"Current off target — hourly.{breach}.conformal_gew ({fraction})"
        )
        datasets = {
            entry["label"]: entry["data"]
            for entry in panel.chart.config["data"]["datasets"]
        }
        assert datasets["hourly.temp_c.conformal_gew"] == [previous, latest]
        assert datasets["hourly.wind_speed.conformal_gew"] == [previous, None]

    def test_opposite_coverage_breaches_are_counted_separately(self, tmp_path):
        temp = coverage_rows(0.62)
        wind = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.98)]

        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, temp + wind)).panels[
            5
        ]

        assert panel.status == "amber"
        assert panel.stats[0].label == "interval series"
        assert panel.stats[0].value == panel.stats[1].value == "2"
        assert panel.intro == (
            "Current off target — hourly.temp_c.conformal_gew (62.00%), "
            "hourly.wind_speed.conformal_gew (98.00%)"
        )

    def test_current_coverage_ranks_ahead_of_high_weight_history(self, tmp_path):
        rows = [
            {
                **row,
                "evaluation_id": f"historic-{row['evaluation_id']}",
                "evaluation_created_at": row["evaluation_created_at"]
                - timedelta(days=70),
                "recent_n": 400,
            }
            for index in range(8)
            for row in coverage_rows(0.62, method_id=f"old{index}")
        ] + coverage_rows(0.8, method_id="current")
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert panel.status == "ok"
        assert panel.chart is not None
        data = panel.chart.config["data"]
        assert data["labels"][-1] == (NOW - timedelta(days=1)).date().isoformat()
        assert data["datasets"][0]["label"] == "hourly.temp_c.current"
        assert {stat.label: stat.value for stat in panel.stats}["off target"] == "0"

    def test_low_weight_coverage_breach_gets_chart_priority(self, tmp_path):
        healthy = [
            row for i in range(8) for row in coverage_rows(0.80, method_id=f"ok{i}")
        ]
        breach = [
            {**row, "recent_n": 1} for row in coverage_rows(0.40, method_id="breach")
        ]
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, healthy + breach)
        ).panels[5]
        assert panel.status == "amber"
        assert panel.stats[1].value == "1"
        assert panel.intro == "Current off target — hourly.temp_c.breach (40.00%)"
        assert (
            panel.chart.config["data"]["datasets"][0]["label"] == "hourly.temp_c.breach"
        )

    def test_h6_counts_hidden_breaches_and_uses_all_usable_dates(self, tmp_path):
        breaches = [
            row
            for i in range(9)
            for row in coverage_rows(0.4, method_id=f"breach{i}", evaluations=1)
        ]
        historic, _latest = coverage_rows(0.8, method_id="healthy")
        incomplete = {
            **breaches[0],
            "method_id": "incomplete",
            "recent_coverage80": math.inf,
        }
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, breaches + [historic, incomplete])
        ).panels[5]
        assert panel.status == "amber"
        assert panel.stats[0].value == "11"
        assert panel.stats[1].value == "9"
        assert len(panel.chart.config["data"]["labels"]) == 1
        assert (
            len(panel.chart.config["data"]["datasets"]) == 9
        )  # Eight series and the target.
        assert "hourly.temp_c.breach8 (40.00%) (outside chart)" in panel.intro
        assert "hourly.temp_c.incomplete (2026-08-05, outside chart)" in panel.intro

    @pytest.mark.parametrize(
        ("recent_n", "n", "is_usable"),
        [(0, 100, False), (None, 0, False), (None, 100, True)],
    )
    def test_h6_requires_positive_weight_and_preserves_legacy_fallback(
        self, tmp_path, recent_n, n, is_usable
    ):
        rows = [{**row, "recent_n": recent_n, "n": n} for row in coverage_rows(0.62)]
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert (panel.chart is not None) is is_usable
        assert panel.status == ("amber" if is_usable else "info")

    @pytest.mark.parametrize("reverse_input", [False, True])
    def test_same_timestamp_breaks_ties_by_evaluation_id(self, tmp_path, reverse_input):
        rows = coverage_rows(0.8)
        rows.append({**rows[-1], "evaluation_id": "a-loses", "recent_coverage80": 0.62})
        if reverse_input:
            rows.reverse()
        panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, rows)).panels[5]
        assert panel.status == "ok"
        assert panel.chart is not None
        series, _guide = panel.chart.config["data"]["datasets"]
        assert series["data"] == [0.8, 0.8]

    def test_dotted_method_override_matches_an_unscored_live_attempt(self, tmp_path):
        method = AnchorTau(0.5).method_id
        series = f"minutely.temp_c.{method}"
        config = write_config(
            tmp_path,
            extra_toml=f'[dashboard.interval_expectations]\n"{series}" = true',
        )
        seed = {**coverage_rows(0.8)[0], "product": "minutely", "method_id": method}
        failed = failed_coverage(seed, "first-attempt", NOW)
        ctx = context_with(tmp_path, QUALITY_LEDGER, [failed], config=config)

        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"
        assert panel.chart is None
        assert (
            panel.intro
            == f"Coverage unavailable — {series} (2026-08-06, outside chart)"
        )

    @pytest.mark.parametrize(
        ("coverage", "panel_status", "stat_tone"),
        [(0.8, "info", "ok"), (0.62, "amber", "amber")],
    )
    def test_unmatched_overrides_consider_all_retained_live_series(
        self, tmp_path, coverage, panel_status, stat_tone
    ):
        config = write_config(
            tmp_path,
            extra_toml=(
                "[dashboard.interval_expectations]\n"
                '"hourly.wind_speed.synthetic_only" = false\n'
                '"hourly.temp_c.conformal_gw" = false\n'
                '"daily.temp_min_c.legacy" = false\n'
                '"daily.temp_min_c.undated" = false\n'
                '"hourly.temp_c.conformal_gew" = true\n'
            ),
        )
        rows = coverage_rows(coverage, evaluations=61)
        historic = {
            **rows[0],
            "evaluation_id": "historic",
            "evaluation_created_at": NOW - timedelta(days=200),
            "product": "daily",
            "variable": "temp_min_c",
            "method_id": "legacy",
        }
        synthetic = {
            **rows[-1],
            "variable": "wind_speed",
            "method_id": "synthetic_only",
            "source_kind": "synthetic",
        }
        undated = {
            **historic,
            "evaluation_id": "undated",
            "evaluation_created_at": None,
            "method_id": "undated",
        }
        ctx = context_with(
            tmp_path,
            QUALITY_LEDGER,
            [*rows, historic, synthetic, undated],
            config=config,
        )

        panel = build_zone(ctx).panels[5]
        assert panel.status == panel_status
        assert panel.stats[1].status == stat_tone
        assert panel.stats[1].value == ("1" if panel_status == "amber" else "0")
        override_notes = (
            "Unmatched interval overrides — hourly.temp_c.conformal_gw, "
            "hourly.wind_speed.synthetic_only. "
            "Interval overrides without a dated evaluation — daily.temp_min_c.undated"
        )
        if panel_status == "amber":
            assert panel.intro == (
                "Current off target — hourly.temp_c.conformal_gew (62.00%). "
                f"{override_notes}"
            )
        else:
            assert panel.intro == override_notes
        assert panel.chart is not None
        assert (
            historic["evaluation_created_at"].date().isoformat()
            not in panel.chart.config["data"]["labels"]
        )
        assert [
            series["label"] for series in panel.chart.config["data"]["datasets"]
        ] == ["hourly.temp_c.conformal_gew", "target 0.80"]

    @pytest.mark.parametrize("required", [True, False])
    def test_undated_override_note_without_a_chart(self, tmp_path, required):
        config = write_config(
            tmp_path,
            extra_toml=(
                "[dashboard.interval_expectations]\n"
                f'"hourly.temp_c.conformal_gew" = {str(required).lower()}\n'
                '"hourly.temp_c.conformal_gw" = true\n'
            ),
        )
        row = {**coverage_rows(0.8)[0], "evaluation_created_at": None}
        panel = build_zone(
            context_with(tmp_path, QUALITY_LEDGER, [row], config=config)
        ).panels[5]
        assert panel.status == "info"
        assert panel.chart is None
        assert panel.intro == (
            "Unmatched interval overrides — hourly.temp_c.conformal_gw. "
            "Interval overrides without a dated evaluation — hourly.temp_c.conformal_gew"
        )

    def test_only_a_dated_live_attempt_clears_the_undated_override_note(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml=(
                '[dashboard.interval_expectations]\n"hourly.temp_c.conformal_gew" = true'
            ),
        )
        undated = {**coverage_rows(0.8)[0], "evaluation_created_at": None}
        healthy = [{**row, "variable": "wind_speed"} for row in coverage_rows(0.8)]
        synthetic = {
            **failed_coverage(undated, "synthetic-attempt", NOW),
            "source_kind": "synthetic",
        }
        before = context_with(
            tmp_path, QUALITY_LEDGER, [undated, synthetic, *healthy], config=config
        )
        panel = build_zone(before).panels[5]
        assert panel.status == "ok"
        assert panel.chart is not None
        assert (
            panel.intro
            == "Interval overrides without a dated evaluation — hourly.temp_c.conformal_gew"
        )

        unscored = failed_coverage(undated, "live-attempt", NOW)
        after = context_with(tmp_path, QUALITY_LEDGER, [unscored], config=config)
        panel = build_zone(after).panels[5]
        assert panel.status == "info"
        assert panel.intro == (
            "Coverage unavailable — hourly.temp_c.conformal_gew (2026-08-06, outside chart)"
        )

    def test_point_only_ledger_shows_the_unmatched_override_without_a_chart(
        self, tmp_path
    ):
        config = write_config(
            tmp_path,
            extra_toml=(
                "[dashboard.interval_expectations]\n"
                '"hourly.var0.equal_weight" = false\n'
                '"hourly.var0.equal_weigh" = false\n'
            ),
        )
        ctx = context_with(tmp_path, QUALITY_LEDGER, quality_rows(), config=config)

        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"
        assert panel.chart is None
        assert panel.intro == "Unmatched interval overrides — hourly.var0.equal_weigh"
        assert (
            panel.empty_reason
            == "No usable recent-window coverage in the quality ledger yet."
        )

    @pytest.mark.parametrize(
        "ledger", ["missing", "empty", "unreadable", "synthetic-only"]
    )
    def test_unmatched_overrides_require_readable_live_evidence(self, tmp_path, ledger):
        config = write_config(
            tmp_path,
            extra_toml='[dashboard.interval_expectations]\n"hourly.temp_c.conformal_gew" = false',
        )
        path = ledger_path(config, QUALITY_LEDGER)
        if ledger != "missing":
            path.parent.mkdir(parents=True, exist_ok=True)
            if ledger == "empty":
                pl.DataFrame(schema=QUALITY_LEDGER.schema).write_parquet(path)
            elif ledger == "synthetic-only":
                rows = [
                    {**row, "source_kind": "synthetic"} for row in coverage_rows(0.8)
                ]
                pl.DataFrame(rows, schema=QUALITY_LEDGER.schema).write_parquet(path)
            else:
                path.write_text("not parquet")

        ctx = collect_context(config, now=NOW)
        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"
        assert panel.intro is None
        if ledger == "unreadable":
            assert "artifacts/history/quality.parquet" in ctx.unreadable_artifacts

    def test_point_only_history_renders_young(self, tmp_path):
        ctx = context_with(tmp_path, QUALITY_LEDGER, quality_rows())
        panel = build_zone(ctx).panels[5]
        assert panel.status == "info"


@pytest.mark.parametrize("panel_index", [0, 5], ids=["h1", "h6"])
def test_quality_alert_uses_elapsed_hours_and_resumes_on_a_fresh_run(
    tmp_path, panel_index
):
    rows = quality_rows(worsen=True) if panel_index == 0 else coverage_rows(0.4)
    ctx = context_with(tmp_path, QUALITY_LEDGER, rows)
    boundary = rows[-1]["evaluation_created_at"] + timedelta(hours=72)
    panel = build_zone(replace(ctx, now=boundary)).panels[panel_index]
    assert panel.status == "amber"

    expired = boundary + timedelta(microseconds=1)
    panel = build_zone(replace(ctx, now=expired)).panels[panel_index]
    assert panel.status == "info"
    assert panel.stats[-1].value == "0"
    name = "hourly.var0" if panel_index == 0 else "hourly.temp_c"
    assert panel.intro == f"Stale evaluations — {name} (2026-08-05)"
    assert panel.chart is not None

    fresh = {**rows[-1], "evaluation_id": "fresh", "evaluation_created_at": expired}
    refreshed = context_with(tmp_path, QUALITY_LEDGER, [fresh])
    panel = build_zone(replace(refreshed, now=expired)).panels[panel_index]
    assert panel.status == "amber"
    assert "Stale evaluations" not in panel.intro


def test_daily_coverage_can_expire_outside_the_chart(tmp_path):
    hourly = coverage_rows(0.8, evaluations=60)
    daily = [
        {
            **row,
            "product": "daily",
            "evaluation_created_at": row["evaluation_created_at"] - timedelta(days=200),
        }
        for row in coverage_rows(0.4)
    ]
    panel = build_zone(context_with(tmp_path, QUALITY_LEDGER, hourly + daily)).panels[5]
    assert panel.status == "ok"
    assert panel.stats[-1].value == "0"
    assert panel.intro is None
    assert all(
        not dataset["label"].startswith("daily.")
        for dataset in panel.chart.config["data"]["datasets"]
    )


def test_repeated_destination_release_uses_latest_transition_details(tmp_path):
    rows = []
    for sequence, mae in ((2, 0.7), (4, 0.9)):
        for row in churn_rows(changed_count=1, total=1):
            row.update(
                from_approval_id=f"event-{sequence - 1}",
                to_approval_id=f"event-{sequence}",
                from_approved_at=NOW,
                to_approved_at=NOW,
                from_approval_sequence=sequence - 1,
                to_approval_sequence=sequence,
                clock_schema_version=2,
                to_mae=mae,
            )
            rows.append(row)
    ctx = context_with(tmp_path, CHURN_LEDGER, rows)
    panel = build_zone(ctx).panels[1]
    assert panel.stats[1].value == "2"
    assert len(panel.table.rows) == 1
    assert panel.table.rows[0][-1] == "0.900"
