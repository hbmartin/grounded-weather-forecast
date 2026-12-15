import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from grounded_weather_forecast.reports import evidence
from grounded_weather_forecast.reports.served_intervals import (
    ALL_LEADS,
    MIN_DAYS,
    REPORT_NAME,
    render_served_intervals,
    release_first_issues,
    served_interval_summary,
    summary_lines,
    variable_unit,
    write_served_interval_report,
)
from grounded_weather_forecast.reports.verification import (
    SCORED_SCHEMA,
    cohort_quality,
    interval_metrics,
    scored_history,
    verify_history,
)
from grounded_weather_forecast.serve.history import HISTORY_SCHEMA

START = datetime(2026, 12, 2, 6, tzinfo=UTC)
BAND = json.dumps({"0.05": 19.0, "0.5": 20.0, "0.95": 21.0})


def _history_row(issued, valid, **overrides):
    return {
        "issued_at": issued,
        "valid_time": valid,
        "lead_hours": (valid - issued) / timedelta(hours=1),
        "product": "hourly",
        "variable": "temp_c",
        "truth_semantics": "mean",
        "method_id": "equal_weight",
        "dataset_fingerprint": "dataset",
        "release_id": "release-a",
        "y_pred": 20.0,
        "quantiles_json": BAND,
    } | overrides


def _write_history(tmp_path, rows):
    path = tmp_path / "history.parquet"
    pl.DataFrame(rows, schema=HISTORY_SCHEMA).write_parquet(path)
    return path


def _truth(values):
    return pl.DataFrame(
        {
            "valid_hour": list(values),
            "t__temp_c__mean": list(values.values()),
            "t__pop": [0.0] * len(values),
        },
        schema={
            "valid_hour": pl.Datetime("us", "UTC"),
            "t__temp_c__mean": pl.Float64(),
            "t__pop": pl.Float64(),
        },
    )


def _scored(rows):
    return pl.DataFrame(rows, schema=SCORED_SCHEMA)


def _scored_row(valid, y_true, *, q05=19.0, q95=21.0, **overrides):
    return {
        "product": "hourly",
        "variable": "temp_c",
        "truth_semantics": "mean",
        "lead_bucket": "6-12h",
        "method_id": "equal_weight",
        "dataset_fingerprint": "dataset",
        "release_id": "release-a",
        "issued_at": valid - timedelta(hours=8),
        "valid_time": valid,
        "valid_day": valid.date(),
        "lead_hours": 8.0,
        "y_pred": 20.0,
        "y_true": y_true,
        "q05": q05,
        "q95": q95,
    } | overrides


class TestIntervalMetrics:
    def test_inside_misses_and_width(self):
        metrics = interval_metrics(
            _scored(
                [
                    _scored_row(START, 20.0),
                    _scored_row(START + timedelta(hours=1), 18.0),
                    _scored_row(START + timedelta(hours=2), 22.0, q05=18.0, q95=21.5),
                    _scored_row(START + timedelta(hours=3), 21.0),
                ]
            )
        )
        assert metrics["n_interval"] == 4
        assert metrics["coverage90"] == pytest.approx(0.5)
        assert metrics["below90"] == pytest.approx(0.25)
        assert metrics["above90"] == pytest.approx(0.25)
        assert metrics["width90_median"] == pytest.approx(2.0)

    def test_each_valid_time_weighs_once(self):
        repeated = [
            _scored_row(START, 20.0, issued_at=START - timedelta(hours=h))
            for h in (7, 8, 9)
        ]
        metrics = interval_metrics(
            _scored([*repeated, _scored_row(START + timedelta(hours=1), 30.0)])
        )
        assert metrics["coverage90"] == pytest.approx(0.75)
        assert metrics["coverage90_time_weighted"] == pytest.approx(0.5)

    def test_unbanded_rows_report_no_rates(self):
        metrics = interval_metrics(_scored([_scored_row(START, 20.0, q05=None)]))
        assert metrics["n_interval"] == 0
        assert metrics["n_interval_valid_times"] == 0
        assert metrics["n_interval_valid_days"] == 0
        assert metrics["coverage90"] is None
        assert metrics["width90_median"] is None


class TestScoredHistory:
    def test_unusable_bands_are_unbanded_but_still_scored(self, tmp_path):
        valid = START + timedelta(hours=8)
        bands = [
            None,
            "not json",
            json.dumps({"0.05": 19.0}),
            json.dumps({"0.05": 21.0, "0.95": 19.0}),
            json.dumps({"0.05": "low", "0.95": 21.0}),
            BAND,
        ]
        rows = [
            _history_row(START + timedelta(minutes=i), valid, quantiles_json=band)
            for i, band in enumerate(bands)
        ]
        scored = scored_history(_write_history(tmp_path, rows), _truth({valid: 20.0}))
        assert scored.height == len(bands)
        assert scored["q05"].null_count() == len(bands) - 1
        assert scored.drop_nulls("q05")["q95"].to_list() == [21.0]

    def test_probability_bands_are_never_scored(self, tmp_path):
        valid = START + timedelta(hours=8)
        rows = [
            _history_row(
                START,
                valid,
                variable="pop",
                truth_semantics="inst",
                y_pred=0.1,
                quantiles_json=json.dumps({"0.05": 0.0, "0.95": 0.2}),
            )
        ]
        scored = scored_history(_write_history(tmp_path, rows), _truth({valid: 20.0}))
        assert scored.height == 1
        assert scored["q05"].to_list() == [None]

    def test_local_days_follow_the_station_timezone(self, tmp_path):
        # 06:00Z is 22:00 the previous evening in Los Angeles; 09:00Z is 01:00.
        first, second = START, START + timedelta(hours=3)
        rows = [
            _history_row(first - timedelta(hours=8), first),
            _history_row(second - timedelta(hours=8), second),
        ]
        path = _write_history(tmp_path, rows)
        truth = _truth({first: 20.0, second: 20.0})
        local = scored_history(path, truth, timezone="America/Los_Angeles")
        assert sorted(local["valid_day"].to_list()) == [
            date(2026, 12, 1),
            date(2026, 12, 2),
        ]
        assert scored_history(path, truth)["valid_day"].n_unique() == 1


def test_verify_history_adds_interval_and_distinct_counts(tmp_path):
    hours = [START + timedelta(hours=h) for h in range(2)]
    rows = [
        _history_row(valid - timedelta(hours=8, minutes=m), valid)
        for valid in hours
        for m in range(3)
    ]
    truth = _truth({hours[0]: 20.0, hours[1]: 25.0})
    cohort = verify_history(
        _write_history(tmp_path, rows), truth, timezone="America/Los_Angeles"
    ).row(0, named=True)
    assert cohort["n"] == 6
    assert cohort["n_valid_times"] == 2
    assert cohort["n_valid_days"] == 1
    assert cohort["n_interval"] == 6
    assert cohort["coverage90"] == pytest.approx(0.5)
    assert cohort["above90"] == pytest.approx(0.5)
    assert cohort["below90"] == pytest.approx(0.0)
    assert cohort["live_mae"] == pytest.approx(2.5)


def _pooled_rows(days, *, release="release-a"):
    rows = []
    for offset in range(days):
        valid = START + timedelta(days=offset)
        rows.append(_scored_row(valid, 20.0, release_id=release))
        rows.append(_scored_row(valid + timedelta(hours=1), 25.0, release_id=release))
    return rows


class TestSummary:
    def test_pools_releases_with_an_all_leads_row_and_marks_thin_cells(self):
        now = START + timedelta(days=MIN_DAYS + 1)
        scored = _scored(
            _pooled_rows(MIN_DAYS)
            + [
                _scored_row(START + timedelta(hours=2), 18.0, release_id="release-b"),
                _scored_row(
                    START + timedelta(hours=3), 20.0, lead_bucket="0-1h", q05=None
                ),
            ]
        )
        summary = served_interval_summary(scored, now=now)
        pooled = {row["lead_bucket"]: row for row in summary.pooled.to_dicts()}
        assert set(pooled) == {"6-12h", ALL_LEADS}
        six = pooled["6-12h"]
        assert six["pairs"] == 2 * MIN_DAYS + 1
        assert six["valid_days"] == MIN_DAYS
        assert six["status"] == "ok"
        assert six["coverage90_low"] <= six["coverage90"] <= six["coverage90_high"]
        assert six["below90"] == pytest.approx(1 / (2 * MIN_DAYS + 1))
        releases = summary.by_release.filter(pl.col("lead_bucket") == ALL_LEADS)
        assert releases["release_id"].to_list() == ["release-b", "release-a"]

    def test_window_excludes_old_issues_and_reports_thin(self):
        now = START + timedelta(days=60)
        scored = _scored(
            _pooled_rows(2)
            + [
                _scored_row(
                    now - timedelta(hours=1), 20.0, issued_at=now - timedelta(hours=9)
                )
            ]
        )
        summary = served_interval_summary(scored, now=now)
        assert summary.pooled["pairs"].to_list() == [1, 1]
        assert set(summary.pooled["status"]) == {"thin"}
        assert summary.pooled["coverage90_low"].to_list() == [None, None]

    def test_empty_input_renders_no_data(self, tmp_path):
        summary = served_interval_summary(_scored([]), now=START)
        assert summary.is_empty
        assert summary_lines(summary) == []
        path = write_served_interval_report(tmp_path / "reports", summary)
        assert path.name == REPORT_NAME
        assert "_no data_" in path.read_text()

    def test_render_and_log_lines_name_units_and_counts(self):
        summary = served_interval_summary(
            _scored(_pooled_rows(MIN_DAYS)), now=START + timedelta(days=MIN_DAYS)
        )
        text = render_served_intervals(summary)
        assert "## By release and lead bucket" in text
        assert "2.00 °C" in text
        (line,) = summary_lines(summary)
        assert line.startswith("served 90% band hourly temp_c (mean): 50.0% inside")
        assert f"{MIN_DAYS} days, {2 * MIN_DAYS} valid times" in line


def test_units_come_from_the_variable_contracts():
    assert variable_unit("hourly", "temp_c") == "°C"
    assert variable_unit("daily", "precip_sum_mm") == "mm"
    assert variable_unit("minutely", "precip_intensity_mmh") == ""


def test_served_quality_ledger_without_interval_columns_still_reads(tmp_path):
    legacy = [
        name
        for name in evidence.SERVED_QUALITY_SCHEMA.names()
        if name
        not in {
            "n_valid_times",
            "coverage90",
            "width90_median",
            "n_interval_valid_times",
            "n_interval_valid_days",
        }
    ]
    path = tmp_path / "served_quality.parquet"
    pl.DataFrame(
        schema={name: evidence.SERVED_QUALITY_SCHEMA[name] for name in legacy}
    ).write_parquet(path)
    frame = evidence.read_ledger(path, evidence.SERVED_QUALITY_SCHEMA)
    assert frame.schema == evidence.SERVED_QUALITY_SCHEMA


def test_release_window_uses_unmatched_issue_and_renders_thin_release():
    now = START + timedelta(days=20)
    visible = _scored_row(now, 20.0, release_id="recent")
    older = visible | {"release_id": "old"}
    scored = _scored([visible, older])
    history = _scored([visible, older | {"issued_at": START, "q05": None}])
    summary = served_interval_summary(
        scored, now=now, first_issues=release_first_issues(history, now)
    )
    assert summary.by_release["release_id"].unique().to_list() == ["recent"]
    assert summary.by_release["status"].to_list() == ["thin", "thin"]
    assert summary.pooled["coverage90_low"].null_count() == summary.pooled.height


def test_point_days_do_not_inflate_interval_evidence():
    rows = [
        _scored_row(
            START + timedelta(days=offset), 20.0, q05=19.0 if offset == 0 else None
        )
        for offset in range(9)
    ]
    row = cohort_quality(_scored(rows)).row(0, named=True)
    assert row["n_valid_days"] == 9
    assert row["n_interval_valid_times"] == row["n_interval_valid_days"] == 1
