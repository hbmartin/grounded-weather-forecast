import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from conftest import synthetic_hourly_matrix, utc, write_config

from grounded_weather_forecast.contracts import (
    DAILY_VARIABLES,
    HOURLY_VARIABLES,
    hourly_variable,
)
from grounded_weather_forecast.reports.drift import (
    _MIN_EVENT_ROWS,
    _PAIR_RESOLUTION,
    CONSENSUS_SKIPPED_TIER,
    RESIDUAL_SKIPPED_TIER,
    _event_evidence,
    _event_window,
    _pair_differences,
    _pair_scale,
    _pair_series,
    consensus_alarms,
    drift_report,
    page_hinkley,
    peer_standouts,
    residual_alarms,
    write_drift_artifact,
)
from grounded_weather_forecast.reports.alerts import AlertInputs, evaluate_alerts

TEMP = hourly_variable("temp_c")
PRECIP = hourly_variable("precip_mm")
WIND = hourly_variable("wind_speed_ms")
PRESSURE = hourly_variable("pressure_sea_hpa")


def swap_matrix(offset=5.0, days=40, sources=("a", "b", "c", "d", "e")):
    """Source ``a`` swaps its backend three days before the end."""
    matrix = synthetic_hourly_matrix(days=days, sources=sources, noise_sd=0.4, seed=51)
    cutover = matrix["issue_time"].max() - pl.duration(days=3)
    return matrix.with_columns(
        pl.when(pl.col("issue_time") > cutover)
        .then(pl.col("fx__a__temp_c") + offset)
        .otherwise(pl.col("fx__a__temp_c"))
        .alias("fx__a__temp_c")
    )


def precip_matrix(forecasts, truths):
    """A single-source, single-lead precip matrix from parallel value lists."""
    issues = [utc(2026, 6, 1) + timedelta(hours=12 * i) for i in range(len(forecasts))]
    return pl.DataFrame(
        {
            "issue_time": issues,
            "valid_time": [issue + timedelta(hours=1) for issue in issues],
            "lead_hours": [1.0] * len(forecasts),
            "t__precip_mm": truths,
            "fx__a__precip_mm": forecasts,
        },
        schema_overrides={"t__precip_mm": pl.Float64, "fx__a__precip_mm": pl.Float64},
    )


def dry_july_matrix(snapshots=120, burst_mm=8.6):
    """A dry month of perfect zero forecasts with one missed monsoon burst."""
    truths = [0.0] * snapshots
    truths[snapshots // 2] = burst_mm
    return precip_matrix(forecasts=[0.0] * snapshots, truths=truths)


def drizzle_bias_matrix(snapshots=120, bias_mm=0.4, seed=7):
    """Dry truth throughout; the source starts inventing drizzle mid-window."""
    rng = np.random.default_rng(seed)
    onset = snapshots // 3
    forecasts = [
        0.0 if i < onset else bias_mm + float(rng.normal(0.0, 0.05))
        for i in range(snapshots)
    ]
    return precip_matrix(forecasts=forecasts, truths=[0.0] * snapshots)


class TestPageHinkley:
    def test_detects_a_step(self):
        rng = np.random.default_rng(3)
        series = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(3.0, 1.0, 100)])
        alarmed, excursion = page_hinkley(series)
        assert alarmed
        assert excursion > 12.0

    def test_quiet_on_stationary(self):
        rng = np.random.default_rng(4)
        alarmed, _ = page_hinkley(rng.normal(0.0, 1.0, 300))
        assert not alarmed

    def test_detects_a_downward_step(self):
        rng = np.random.default_rng(3)
        series = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(-3.0, 1.0, 100)])
        alarmed, excursion = page_hinkley(series)
        assert alarmed
        assert excursion > 12.0


class TestConsensusTier:
    def test_swapped_source_alarms_fast(self):
        alarms = consensus_alarms(swap_matrix(), TEMP)
        assert any(a.source == "a" for a in alarms)
        assert all(a.tier == "consensus" for a in alarms)

    def test_partially_rejected_source_still_alarms(self):
        """Provider QC nulls some of a broken source's values; the remaining
        rows must still carry its deviation (NaN used to poison the group
        mean, so a partly rejected source could never alarm)."""
        matrix = swap_matrix().with_columns(
            pl.when(pl.col("lead_hours") % 2 == 0)
            .then(None)
            .otherwise(pl.col("fx__a__temp_c"))
            .alias("fx__a__temp_c")
        )
        alarms = consensus_alarms(matrix, TEMP)
        assert any(a.source == "a" for a in alarms)

    def test_partially_missing_healthy_source_stays_quiet(self):
        matrix = synthetic_hourly_matrix(
            days=40, sources=("a", "b", "c", "d", "e"), noise_sd=0.4, seed=52
        ).with_columns(
            pl.when(pl.col("lead_hours") % 2 == 0)
            .then(None)
            .otherwise(pl.col("fx__b__temp_c"))
            .alias("fx__b__temp_c")
        )
        assert consensus_alarms(matrix, TEMP) == []

    def test_stationary_sources_stay_quiet(self):
        matrix = synthetic_hourly_matrix(
            days=40, sources=("a", "b", "c", "d", "e"), noise_sd=0.4, seed=52
        )
        assert consensus_alarms(matrix, TEMP) == []

    def test_needs_a_crowd(self):
        matrix = synthetic_hourly_matrix(days=40, noise_sd=0.4, seed=53)  # 2 sources
        assert consensus_alarms(matrix, TEMP) == []

    def test_zero_variance_baseline_notes_instead_of_alarming(self):
        """A +0.01 mm drift over an all-zero baseline used to produce z-scores
        in the tens of thousands (future-work #22a); it must skip, not page."""
        issues = [utc(2026, 6, 1) + timedelta(hours=i) for i in range(40 * 24)]
        cutover = issues[-1] - timedelta(days=2)
        columns: dict[str, object] = {
            "issue_time": issues,
            "valid_time": [issue + timedelta(hours=1) for issue in issues],
            "lead_hours": [1.0] * len(issues),
            "t__precip_mm": [0.0] * len(issues),
            "fx__a__precip_mm": [0.01 if issue > cutover else 0.0 for issue in issues],
        }
        for source in ("b", "c", "d", "e"):
            columns[f"fx__{source}__precip_mm"] = [0.0] * len(issues)
        matrix = pl.DataFrame(
            columns,
            schema_overrides={
                name: pl.Float64
                for name in columns
                if name.endswith("precip_mm") or name == "lead_hours"
            },
        )
        alarms = consensus_alarms(matrix, PRECIP)
        assert alarms
        assert all(a.tier == CONSENSUS_SKIPPED_TIER for a in alarms)
        assert all(abs(a.statistic) <= 1.0 for a in alarms)


class TestResidualTier:
    def test_persistent_shift_alarms(self):
        alarms = residual_alarms(swap_matrix(offset=6.0), TEMP)
        assert any(a.source == "a" and a.tier == "residual" for a in alarms)

    def test_report_combines_tiers(self):
        report = drift_report(swap_matrix(offset=6.0), (TEMP,))
        assert not report.is_empty()
        assert set(report["tier"].unique().to_list()) <= {"consensus", "residual"}
        assert report["lead_bucket"].null_count() == 0

    def test_horizon_row_duplication_does_not_change_residual_alarms(self):
        matrix = swap_matrix(offset=6.0)
        original = residual_alarms(matrix, TEMP)
        duplicated = residual_alarms(pl.concat([matrix] * 16), TEMP)
        assert duplicated == original

    def test_healthy_variable_is_never_skipped(self):
        rows = residual_alarms(swap_matrix(offset=6.0), TEMP)
        assert rows
        assert not any(r.tier == RESIDUAL_SKIPPED_TIER for r in rows)

    def test_stationary_temp_stays_quiet_without_notes(self):
        matrix = synthetic_hourly_matrix(
            days=40, sources=("a", "b", "c", "d", "e"), noise_sd=0.4, seed=52
        )
        assert residual_alarms(matrix, TEMP) == []

    def test_artifact_is_schema_version_two(self, tmp_path):
        path = tmp_path / "drift.json"
        write_drift_artifact(drift_report(swap_matrix(), (TEMP,)), path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 2


class TestResidualTierZeroInflated:
    def test_dry_month_single_burst_skips_with_a_note(self):
        rows = residual_alarms(dry_july_matrix(), PRECIP)
        assert [r.tier for r in rows] == [RESIDUAL_SKIPPED_TIER]
        assert "skipped_degenerate" in rows[0].detail
        assert rows[0].source == "a"

    def test_jittery_dry_month_burst_neither_alarms_nor_notes(self):
        """Tiny forecast jitter defeats the degenerate guard; the clipped
        standardization must still keep a lone burst below lambda."""
        rng = np.random.default_rng(11)
        forecasts = np.abs(rng.normal(0.0, 0.05, 120)).tolist()
        truths = [0.0] * 120
        truths[60] = 8.6
        assert residual_alarms(precip_matrix(forecasts, truths), PRECIP) == []

    def test_sustained_drizzle_bias_still_alarms(self):
        rows = residual_alarms(drizzle_bias_matrix(), PRECIP)
        assert any(r.source == "a" and r.tier == "residual" for r in rows)
        assert not any(r.tier == RESIDUAL_SKIPPED_TIER for r in rows)

    def test_artifact_splits_notes_from_alarms(self, tmp_path):
        path = tmp_path / "drift.json"
        write_drift_artifact(drift_report(dry_july_matrix(), (PRECIP,)), path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 2
        assert payload["alarms"] == []
        notes = payload["notes"]
        assert notes
        assert all(note["tier"] == RESIDUAL_SKIPPED_TIER for note in notes)
        assert "skipped_degenerate" in notes[0]["detail"]

    def test_artifact_keeps_real_alarms_out_of_notes(self, tmp_path):
        path = tmp_path / "drift.json"
        write_drift_artifact(drift_report(swap_matrix(offset=6.0), (TEMP,)), path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert any(alarm["tier"] == "residual" for alarm in payload["alarms"])
        assert payload["notes"] == []


def truth_shift_matrix(offset=6.0, days=40, sources=("a", "b", "c", "d", "e")):
    """The TRUTH shifts three days before the end: every source alarms."""
    matrix = synthetic_hourly_matrix(days=days, sources=sources, noise_sd=0.4, seed=51)
    cutover = matrix["valid_time"].max() - pl.duration(days=3)
    return matrix.with_columns(
        pl.when(pl.col("valid_time") > cutover)
        .then(pl.col("t__temp_c__inst") + offset)
        .otherwise(pl.col("t__temp_c__inst"))
        .alias("t__temp_c__inst")
    )


def dated_verdict(matrix, **verdict):
    """A truth-QC payload dated the matrix's newest issue, as truth-qc writes it."""
    newest = matrix["issue_time"].max()
    return {"drift_verdict": {**verdict, "as_of_date": newest.date().isoformat()}}


class TestCommonMode:
    def test_wall_of_alarms_collapses_to_an_attributed_headline(self):
        matrix = truth_shift_matrix()
        truth_qc = dated_verdict(matrix, latched=True, attribution="station_drift")
        report = drift_report(matrix, (TEMP,), truth_qc)
        tiers = report["tier"].to_list()
        assert "common_mode" in tiers
        assert "residual" not in tiers  # every per-source row demoted
        headline = report.filter(pl.col("tier") == "common_mode").row(0, named=True)
        assert "suspect station truth" in headline["detail"]
        assert headline["source"] == "(common)"

    def test_regime_verdict_reads_as_regime(self):
        matrix = truth_shift_matrix()
        truth_qc = dated_verdict(matrix, latched=False, attribution="regime")
        report = drift_report(matrix, (TEMP,), truth_qc)
        headline = report.filter(pl.col("tier") == "common_mode").row(0, named=True)
        assert "regime event" in headline["detail"]

    def test_missing_verdict_asks_for_truth_qc(self):
        report = drift_report(truth_shift_matrix(), (TEMP,), None)
        headline = report.filter(pl.col("tier") == "common_mode").row(0, named=True)
        assert "run truth-qc" in headline["detail"]

    def test_outlier_source_stays_pageable_inside_a_wall(self):
        """A source whose own break dwarfs the shared shift must not be folded
        into the common-mode headline (weatherapi, 2026-11-13)."""
        matrix = truth_shift_matrix().with_columns(
            pl.when(
                pl.col("issue_time") > pl.col("issue_time").max() - pl.duration(days=25)
            )
            .then(pl.col("fx__a__temp_c") + 8.0)
            .otherwise(pl.col("fx__a__temp_c"))
            .alias("fx__a__temp_c")
        )
        report = drift_report(matrix, (TEMP,), None)
        assert "common_mode" in report["tier"].to_list()
        residual = report.filter(pl.col("tier") == "residual")
        assert set(residual["source"].to_list()) == {"a"}
        assert "separated from every peer" in residual["detail"][0]
        demoted = report.filter(pl.col("tier") == "residual_common")
        assert "a" not in demoted["source"].to_list()

    def test_single_source_alarm_stays_per_source(self):
        report = drift_report(swap_matrix(offset=6.0), (TEMP,))
        tiers = report["tier"].to_list()
        assert "common_mode" not in tiers
        assert "residual" in tiers

    def test_artifact_routes_demoted_rows_to_notes(self, tmp_path):
        path = tmp_path / "drift.json"
        write_drift_artifact(drift_report(truth_shift_matrix(), (TEMP,), None), path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        alarm_tiers = {alarm["tier"] for alarm in payload["alarms"]}
        note_tiers = {note["tier"] for note in payload["notes"]}
        assert "common_mode" in alarm_tiers
        assert "residual_common" not in alarm_tiers
        assert "residual_common" in note_tiers


STATION_DRIFT = {"drift_verdict": {"latched": True, "attribution": "station_drift"}}


def station_drift(matrix):
    return dated_verdict(matrix, **STATION_DRIFT["drift_verdict"])


def shifted(matrix, *, forecast=None, truth=0.0, forecast_days=25, truth_days=3):
    """Shift some sources' forecasts and, separately, the verifying truth."""
    newest_issue = matrix["issue_time"].max()
    newest_valid = matrix["valid_time"].max()
    late_issue = pl.col("issue_time") > newest_issue - timedelta(days=forecast_days)
    late_valid = pl.col("valid_time") > newest_valid - timedelta(days=truth_days)
    columns = [
        pl.when(late_issue)
        .then(pl.col(f"fx__{source}__temp_c") + offset)
        .otherwise(pl.col(f"fx__{source}__temp_c"))
        .alias(f"fx__{source}__temp_c")
        for source, offset in (forecast or {}).items()
    ]
    columns.append(
        pl.when(late_valid)
        .then(pl.col("t__temp_c__inst") + truth)
        .otherwise(pl.col("t__temp_c__inst"))
        .alias("t__temp_c__inst")
    )
    return matrix.with_columns(columns)


def covered_unequally(matrix, frequent="a"):
    """Peers forecast one issue in four and agree exactly with ``frequent``."""
    sparse = pl.col("issue_time").dt.hour() % 12 != 0
    peers = [c for c in matrix.columns if c.startswith("fx__") and frequent not in c]
    return matrix.with_columns(
        pl.when(sparse).then(None).otherwise(pl.col(f"fx__{frequent}__temp_c")).alias(c)
        for c in peers
    )


def provider_alerts(matrix, truth_qc, tmp_path, variables=(TEMP,)):
    path = tmp_path / "drift.json"
    write_drift_artifact(drift_report(matrix, variables, truth_qc), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    inputs = AlertInputs(
        config=write_config(tmp_path), now=utc(2026, 3, 1), drift=payload
    )
    return [
        alert
        for alert in evaluate_alerts(inputs)
        if alert.panel_id == "provider-drifting"
    ]


def red_sources(alerts):
    return {alert.message.split(" ")[0] for alert in alerts if alert.severity == "red"}


class TestStandoutEvidence:
    """A residual alarm inside a wall pages red only with truth-free evidence."""

    def test_genuine_break_in_a_three_source_wall_pages_red(self, tmp_path):
        matrix = shifted(
            synthetic_hourly_matrix(days=40, sources=("a", "b", "c"), noise_sd=0.4),
            forecast={"a": 8.0},
            truth=6.0,
        )
        alerts = provider_alerts(matrix, None, tmp_path)
        assert red_sources(alerts) == {"a"}
        assert any("common_mode" in alert.message for alert in alerts)
        assert all(
            "separated from every peer" in alert.message
            for alert in alerts
            if alert.severity == "red"
        )

    def test_full_coverage_source_is_not_red_for_a_station_shift(self, tmp_path):
        """4x the issues used to mean 4x the excursion, and a red standout."""
        matrix = shifted(
            covered_unequally(
                synthetic_hourly_matrix(
                    days=40,
                    sources=("a", "b", "c", "d", "e"),
                    noise_sd=0.4,
                    snapshots_per_day=8,
                )
            ),
            truth=2.0,
            truth_days=10,
        )
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path)
        assert red_sources(alerts) == set()
        headlines = [alert for alert in alerts if "common_mode" in alert.message]
        assert len(headlines) == 1
        assert headlines[0].severity == "amber"

    def test_unequal_noise_cannot_page_red_for_a_station_shift(self, tmp_path):
        """The quiet provider alarms alone (no wall) because each source is
        standardized by its own noise; a station verdict needs peer evidence."""
        matrix = shifted(
            synthetic_hourly_matrix(
                days=100,
                sources=("a", "b", "c"),
                noise_sd={"a": 0.3, "b": 3.0, "c": 3.0},
                seed=4,
                max_lead=24,
            ),
            truth=1.0,
            truth_days=8,
        )
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path)
        assert red_sources(alerts) == set()
        suspect = [alert for alert in alerts if "residual_suspect" in alert.message]
        assert suspect
        assert all(alert.severity == "amber" for alert in suspect)
        assert all("check the station" in alert.message for alert in suspect)

    def test_lone_alarm_without_a_station_verdict_still_pages_red(self, tmp_path):
        matrix = shifted(
            synthetic_hourly_matrix(
                days=100,
                sources=("a", "b", "c"),
                noise_sd={"a": 0.3, "b": 3.0, "c": 3.0},
                seed=4,
                max_lead=24,
            ),
            truth=1.0,
            truth_days=8,
        )
        assert red_sources(provider_alerts(matrix, None, tmp_path)) == {"a"}

    def test_genuine_break_under_a_station_verdict_carries_the_verdict(self, tmp_path):
        matrix = shifted(
            synthetic_hourly_matrix(days=40, sources=("a", "b", "c"), noise_sd=0.4),
            forecast={"a": 8.0},
            truth=6.0,
        )
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path)
        assert red_sources(alerts) == {"a"}
        assert all(
            "station truth is also suspect" in alert.message
            for alert in alerts
            if alert.severity == "red"
        )

    def test_a_stale_station_verdict_is_not_cited(self):
        matrix = shifted(
            synthetic_hourly_matrix(days=40, sources=("a", "b", "c"), noise_sd=0.4),
            truth=6.0,
        )
        stale = {
            "drift_verdict": STATION_DRIFT["drift_verdict"]
            | {"as_of_date": "2025-12-01"}
        }
        headline = drift_report(matrix, (TEMP,), stale).filter(
            pl.col("tier") == "common_mode"
        )
        assert "suspect station truth" not in headline["detail"][0]
        assert "run truth-qc" in headline["detail"][0]

    def test_peer_evidence_ignores_a_station_shift(self):
        matrix = shifted(
            synthetic_hourly_matrix(days=40, sources=("a", "b", "c", "d")),
            truth=6.0,
        )
        assert peer_standouts(matrix, "temp_c") == {}

    def test_sources_drifting_apart_together_are_not_evidence(self):
        """Live 2026-12-16: most sources separated from half their peers."""
        sources = ("a", "b", "c", "d", "e")
        base = synthetic_hourly_matrix(days=40, sources=sources)
        staggered = {s: 0.6 * rank for rank, s in enumerate(sources)}
        assert peer_standouts(shifted(base, forecast=staggered), "temp_c") == {}
        broken = shifted(base, forecast=staggered | {"c": 6.0})
        standouts = peer_standouts(broken, "temp_c")
        assert standouts
        assert {source for source, _bucket in standouts} == {"c"}


class TestConsensusSupport:
    """A consensus needs four finite forecasts in the row, not in the schema."""

    def test_vanished_peers_do_not_make_an_unchanged_source_alarm(self):
        """Alone, ``a`` is its own median: its usual +1 deviation reads as 0."""
        matrix = synthetic_hourly_matrix(
            days=40,
            sources=("a", "b", "c", "d", "e"),
            noise_sd=0.4,
            seed=51,
            biases={"a": 1.0},
        )
        late = pl.col("issue_time") > matrix["issue_time"].max() - timedelta(days=3)
        matrix = matrix.with_columns(
            pl.when(late).then(None).otherwise(pl.col(column)).alias(column)
            for column in (
                "fx__b__temp_c",
                "fx__c__temp_c",
                "fx__d__temp_c",
                "fx__e__temp_c",
            )
        )
        assert consensus_alarms(matrix, TEMP) == []

    def test_frequent_source_is_not_skipped_as_degenerate(self):
        matrix = synthetic_hourly_matrix(
            days=40,
            sources=("a", "b", "c", "d", "e"),
            noise_sd=0.4,
            snapshots_per_day=8,
        )
        sparse = pl.col("issue_time").dt.hour() % 12 != 0
        matrix = matrix.with_columns(
            pl.when(sparse).then(None).otherwise(pl.col(column)).alias(column)
            for column in (
                "fx__b__temp_c",
                "fx__c__temp_c",
                "fx__d__temp_c",
                "fx__e__temp_c",
            )
        )
        skipped = [
            alarm
            for alarm in consensus_alarms(matrix, TEMP)
            if alarm.tier == CONSENSUS_SKIPPED_TIER
        ]
        assert skipped == []


def as_variable(matrix, name):
    """The same synthetic series, read as another variable (forecasts and truth)."""
    return matrix.rename(
        {
            column: column.replace("temp_c", name)
            for column in matrix.columns
            if "temp_c" in column
        }
    )


def as_wind(matrix):
    return as_variable(matrix, "wind_speed_ms")


def lone_alarm_matrix():
    """A quiet provider alarms alone after a station-only shift."""
    return shifted(
        synthetic_hourly_matrix(
            days=100,
            sources=("a", "b", "c"),
            noise_sd={"a": 0.3, "b": 3.0, "c": 3.0},
            seed=4,
            max_lead=24,
        ),
        truth=1.0,
        truth_days=8,
    )


class TestVerdictScope:
    """S-1: the temperature verdict only speaks for temperature-derived truth."""

    def test_a_wind_provider_break_stays_red_under_a_temperature_latch(self, tmp_path):
        matrix = as_wind(
            shifted(
                synthetic_hourly_matrix(days=40, sources=("a", "b"), noise_sd=0.4),
                forecast={"a": 3.0},
            )
        )
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path, (WIND,))
        assert red_sources(alerts) == {"a"}
        assert not any("residual_suspect" in alert.message for alert in alerts)

    def test_a_lone_pressure_alarm_folds_under_a_temperature_latch(self, tmp_path):
        # Sea-level pressure is reduced with station temperature, so a
        # thermistor fault moves it with the raw barometer held fixed.
        matrix = as_variable(lone_alarm_matrix(), "pressure_sea_hpa")
        unlatched = provider_alerts(matrix, None, tmp_path, (PRESSURE,))
        assert red_sources(unlatched) == {"a"}
        latched = provider_alerts(matrix, station_drift(matrix), tmp_path, (PRESSURE,))
        assert red_sources(latched) == set()

    @staticmethod
    def station_shift_weeks_ago(name):
        """A lone alarm verified by truth that shifted 50 to 42 days ago."""
        base = synthetic_hourly_matrix(
            days=100,
            sources=("a", "b", "c"),
            noise_sd={"a": 0.3, "b": 3.0, "c": 3.0},
            seed=4,
            max_lead=24,
        )
        newest = base["valid_time"].max()
        shifted_truth = pl.col("valid_time").is_between(
            newest - timedelta(days=50), newest - timedelta(days=42)
        )
        matrix = base.with_columns(
            pl.when(shifted_truth)
            .then(pl.col("t__temp_c__inst") + 1.0)
            .otherwise(pl.col("t__temp_c__inst"))
            .alias("t__temp_c__inst")
        )
        return as_variable(matrix, name) if name != "temp_c" else matrix

    @pytest.mark.parametrize(
        ("name", "variable"),
        [("pressure_sea_hpa", PRESSURE), ("temp_c", TEMP)],
        ids=["pressure", "temperature"],
    )
    @pytest.mark.parametrize(
        ("break_days_ago", "red"),
        [(20, {"a"}), (55, set())],
        ids=["break-after-the-alarm", "break-before-the-alarm"],
    )
    def test_a_latch_speaks_only_for_alarms_verified_after_its_break(
        self, tmp_path, name, variable, break_days_ago, red
    ):
        """A fresh latch demoted an alarm whose verifying observations all
        preceded the station's break (2026-12-17 review)."""
        matrix = self.station_shift_weeks_ago(name)
        assert red_sources(provider_alerts(matrix, None, tmp_path, (variable,))) == {
            "a"
        }
        broke = matrix["issue_time"].max() - timedelta(days=break_days_ago)
        verdict = dated_verdict(
            matrix,
            latched=True,
            attribution="station_drift",
            break_date=broke.date().isoformat(),
        )
        alerts = provider_alerts(matrix, verdict, tmp_path, (variable,))
        assert red_sources(alerts) == red

    def test_a_wind_wall_is_not_blamed_on_the_temperature_sensor(self):
        matrix = as_wind(truth_shift_matrix())
        report = drift_report(matrix, (WIND,), station_drift(matrix))
        headline = report.filter(pl.col("tier") == "common_mode").row(0, named=True)
        assert "suspect station truth" not in headline["detail"]
        assert "covers station temperature" in headline["detail"]


class TestStableLeadSupport:
    """S-2: a lead going missing is not a forecast change."""

    @staticmethod
    def lead_offsets_then_dropout(second_lead=2.0):
        """``a`` is +3 at hour 1 and -3 at ``second_lead`` throughout; its peers
        stop supplying ``second_lead`` for the last 20 days.

        Collection snapshots land on a 10-minute grid, so leads are
        fractional: at 1.5 h both leads share a whole hour.
        """
        matrix = synthetic_hourly_matrix(
            days=60,
            sources=("a", "b", "c"),
            noise_sd=0.4,
            snapshots_per_day=4,
            max_lead=2,
        )
        offset = pl.when(pl.col("lead_hours") < 1.5).then(3.0).otherwise(-3.0)
        late = pl.col("issue_time") > matrix["issue_time"].max() - timedelta(days=20)
        dropped = late & (pl.col("lead_hours") > 1.5)
        return matrix.with_columns(
            (pl.col("fx__a__temp_c") + offset).alias("fx__a__temp_c"),
            *(
                pl.when(dropped).then(None).otherwise(pl.col(column)).alias(column)
                for column in ("fx__b__temp_c", "fx__c__temp_c")
            ),
        ).with_columns(
            pl.when(pl.col("lead_hours") > 1.5)
            .then(second_lead)
            .otherwise(pl.col("lead_hours"))
            .alias("lead_hours")
        )

    def test_a_lead_bin_on_a_bucket_edge_is_centred_within_each_bucket(self):
        """57 and 63 minutes share a 10-minute bin but not a bucket: a stable
        offset at 63 minutes moved the 1-3h mean when the peer stopped
        forecasting that lead (2026-12-17 review)."""
        issues = [
            datetime(2026, 9, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(80)
        ]
        leads = (57 / 60, 63 / 60, 2.0)
        rows = [(issue, lead) for issue in issues for lead in leads]
        offset = {57 / 60: 0.0, 63 / 60: 2.0, 2.0: 0.0}
        matrix = pl.DataFrame(
            {
                "issue_time": [issue for issue, _ in rows],
                "lead_hours": [lead for _, lead in rows],
                "fx__a__temp_c": [offset[lead] for _, lead in rows],
                "fx__b__temp_c": [
                    None if lead == 63 / 60 and issue >= issues[40] else 0.0
                    for issue, lead in rows
                ],
            }
        )
        differences = _pair_differences(matrix, "temp_c", ["a", "b"])
        one_to_three = differences.filter(pl.col("lead_bucket") == "1-3h")["a|b"]
        assert float(one_to_three.max() - one_to_three.min()) == pytest.approx(0.0)

    @pytest.mark.parametrize("second_lead", [2.0, 1.5], ids=["whole", "fractional"])
    def test_a_dropped_lead_is_not_peer_evidence(self, second_lead):
        matrix = self.lead_offsets_then_dropout(second_lead)
        assert peer_standouts(matrix, "temp_c") == {}

    def test_a_dropped_lead_does_not_page_a_station_shift_red(self, tmp_path):
        matrix = shifted(self.lead_offsets_then_dropout(), truth=6.0)
        assert red_sources(provider_alerts(matrix, None, tmp_path)) == set()


class TestEventMatching:
    """S-3: peer evidence must come from the residual alarm's own event."""

    @staticmethod
    def recovered_split_then_station_shift():
        base = synthetic_hourly_matrix(
            days=100, sources=("a", "b", "c"), noise_sd=0.4, seed=51
        )
        newest = base["issue_time"].max()
        early = pl.col("issue_time").is_between(
            newest - timedelta(days=60), newest - timedelta(days=40)
        )
        return shifted(
            base.with_columns(
                pl.when(early)
                .then(pl.col(column) + 4.0)
                .otherwise(pl.col(column))
                .alias(column)
                for column in ("fx__b__temp_c", "fx__c__temp_c")
            ),
            truth=6.0,
            truth_days=10,
        )

    def test_a_recovered_split_cannot_corroborate_a_later_alarm(self, tmp_path):
        matrix = self.recovered_split_then_station_shift()
        # Over the whole history, ``a`` did separate from both peers.
        assert any(source == "a" for source, _ in peer_standouts(matrix, "temp_c"))
        report = drift_report(matrix, (TEMP,), None)
        assert "a" in set(report.filter(pl.col("tier") == "residual_common")["source"])
        alerts = provider_alerts(matrix, None, tmp_path)
        assert red_sources(alerts) == set()

    def test_a_long_split_that_recovered_cannot_corroborate_a_later_alarm(
        self, tmp_path
    ):
        # The split covers most of the history, so its level is the pairs'
        # median and its recovery, 35 days before the newest issue and well
        # before the station shift's alarm, is the pairs' largest excursion.
        base = synthetic_hourly_matrix(
            days=100, sources=("a", "b", "c"), noise_sd=0.4, seed=51
        )
        newest = base["issue_time"].max()
        split = pl.col("issue_time").is_between(
            newest - timedelta(days=95), newest - timedelta(days=35)
        )
        matrix = shifted(
            base.with_columns(
                pl.when(split)
                .then(pl.col(column) + 8.0)
                .otherwise(pl.col(column))
                .alias(column)
                for column in ("fx__b__temp_c", "fx__c__temp_c")
            ),
            truth=6.0,
            truth_days=10,
        )
        alerts = provider_alerts(matrix, None, tmp_path)
        assert red_sources(alerts) == set()

    def test_a_contemporaneous_break_still_pages_red(self, tmp_path):
        matrix = shifted(
            synthetic_hourly_matrix(
                days=100, sources=("a", "b", "c"), noise_sd=0.4, seed=51
            ),
            forecast={"a": 8.0},
            truth=6.0,
        )
        assert red_sources(provider_alerts(matrix, None, tmp_path)) == {"a"}

    def test_the_detail_allows_station_error_either_way(self, tmp_path):
        matrix = shifted(
            synthetic_hourly_matrix(days=40, sources=("a", "b", "c"), noise_sd=0.4),
            forecast={"a": 8.0},
            truth=6.0,
        )
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path)
        red = [alert for alert in alerts if alert.severity == "red"]
        assert red
        assert all("overstate or mask" in alert.message for alert in red)


class TestEventWindow:
    """A pair is evidence for an event only through a change across it."""

    START = datetime(2026, 9, 1, tzinfo=UTC)

    @classmethod
    def pair(cls, differences):
        times = [cls.START + timedelta(hours=6 * i) for i in range(len(differences))]
        return pl.DataFrame(
            {"issue_time": times, "a|b": np.asarray(differences, dtype=float)}
        )

    @staticmethod
    def span(present, first, last):
        return (present["issue_time"][first], present["issue_time"][last])

    @staticmethod
    def separation(present, event):
        pair = _pair_series(present, "a|b", spread_floor=1.0, resolution=0.1)
        assert pair is not None
        if (evidence := _event_evidence(pair, event)) is None:
            return None
        return evidence.separation if evidence.carried else 0.0

    def test_a_baseline_cannot_reach_back_across_a_forecast_gap(self):
        # 100 issues, a 60-day gap in which the pair broke, then the event:
        # nothing in the event length before it, so no baseline.
        times = [self.START + timedelta(hours=6 * i) for i in range(100)]
        resumed = times[-1] + timedelta(days=60)
        times += [resumed + timedelta(hours=6 * i) for i in range(20)]
        present = pl.DataFrame({"issue_time": times, "a|b": [0.0] * 100 + [5.0] * 20})
        assert self.separation(present, self.span(present, 100, 119)) is None

    @pytest.mark.parametrize(
        "differences",
        [
            [0.0] * 164 + [6.0] * 12 + [0.0] * 24,
            [0.0] * 150 + [6.0] * 20 + [0.0] * 30,
        ],
        ids=["inside-baseline", "ends-mid-baseline"],
    )
    def test_a_split_gone_before_the_event_is_not_evidence(self, differences):
        present = self.pair(differences)
        assert self.separation(present, self.span(present, 180, 199)) == 0.0

    def test_a_small_shift_held_through_a_long_event_is_evidence(self):
        # 0.7 noise sds over 1,000 issues: Page-Hinkley sees it, and the
        # event's median sits many standard errors from the earlier one.
        noise = np.random.default_rng(3).normal(size=2500)
        present = self.pair(noise + np.r_[np.zeros(1500), np.full(1000, 0.7)])
        evidence = self.separation(present, self.span(present, 1500, 2499))
        assert evidence is not None
        assert evidence > 1.0

    @pytest.mark.parametrize("seed", range(20))
    def test_noise_cannot_carry_a_split_that_recovered(self, seed):
        noise = np.random.default_rng(seed).normal(size=250)
        split = np.zeros(250)
        split[214:226] = 6.0
        present = self.pair(noise + split)
        pair = _pair_series(present, "a|b", spread_floor=1.0, resolution=0.1)
        assert pair is not None
        evidence = _event_evidence(pair, self.span(present, 230, 249))
        assert evidence is not None
        assert evidence.separation > 1.0  # the window still sees the split
        assert not evidence.carried

    def test_an_early_onset_split_that_persists_is_evidence(self):
        present = self.pair([0.0] * 177 + [-8.0] * 23)
        separation = self.separation(present, self.span(present, 180, 199))
        assert separation is not None
        assert separation > 1.0

    def test_a_spike_that_recovered_at_onset_is_not_evidence(self):
        """Settled at +1 over an older 0, a brief +9 spike ends as the event
        begins: the event sits at its local level, not a change from it, even
        though it differs from the long-run median (2026-12-17 review)."""
        present = self.pair([0.0] * 100 + [1.0] * 76 + [9.0] * 4 + [1.0] * 20)
        assert self.separation(present, self.span(present, 180, 199)) == 0.0

    def test_a_change_back_to_an_older_level_at_onset_is_evidence(self):
        """Settled at +3 for 80 issues, back to the pair's older 0 as the event
        begins: a change at the event, though 0 is its long-run median
        (2026-12-17 review)."""
        present = self.pair([0.0] * 100 + [3.0] * 80 + [0.0] * 20)
        separation = self.separation(present, self.span(present, 180, 199))
        assert separation is not None
        assert separation > 1.0

    def test_twelve_rows_at_one_cadence_make_a_baseline(self):
        """Twelve inclusive event issues span eleven steps; a baseline of that
        length held only eleven issues at the same cadence (2026-12-17
        review)."""
        present = self.pair([0.0] * _MIN_EVENT_ROWS + [-8.0] * _MIN_EVENT_ROWS)
        issue_us = present["issue_time"].dt.epoch("us").to_numpy()
        event = self.span(present, _MIN_EVENT_ROWS, 2 * _MIN_EVENT_ROWS - 1)
        window = _event_window(issue_us, event)
        assert window is not None
        assert (window.baseline, window.event) == (0, _MIN_EVENT_ROWS)

    @pytest.mark.parametrize(
        ("before", "after", "constant"),
        [
            (20.0, 20.1, True),
            (10.0, 10.1, True),
            (1013.2, 1013.3, True),
            (20.0, 20.2, False),
        ],
    )
    def test_one_published_step_is_rounding_at_any_magnitude(
        self, before, after, constant
    ):
        """20.1 - 20.0 is 0.10000000000000142, just over a 0.1 step
        (2026-12-17 review)."""
        series = np.array([before - before, after - before] * 30)
        scale = _pair_scale(series, spread_floor=0.0, resolution=0.1)
        assert (scale is None) is constant

    def test_every_variable_has_a_published_resolution(self):
        names = {spec.name for spec in (*HOURLY_VARIABLES, *DAILY_VARIABLES)}
        assert names <= _PAIR_RESOLUTION.keys()

    def test_rounding_in_a_dry_bucket_is_not_separation(self):
        # Three zero-rain sources: the bucket's forecast IQR is 0, so only
        # the variable's resolution keeps six 0.01 mm steps from counting.
        issues = [self.START + timedelta(hours=i) for i in range(120)]
        blip = [0.01 if 60 <= i < 66 else 0.0 for i in range(120)]
        matrix = pl.DataFrame(
            {
                "issue_time": issues,
                "lead_hours": [2.0] * 120,
                "fx__a__precip_mm": blip,
                "fx__b__precip_mm": [0.0] * 120,
                "fx__c__precip_mm": [0.0] * 120,
            }
        )
        assert peer_standouts(matrix, "precip_mm") == {}

    def test_a_split_that_recovered_before_the_event_is_not_evidence(self):
        present = self.pair([0.0] * 10 + [-8.0] * 60 + [0.0] * 30)
        event = self.span(present, 85, 99)
        assert self.separation(present, event) == 0.0

    def test_a_split_across_the_event_is_evidence(self):
        present = self.pair([0.0] * 85 + [-8.0] * 15)
        event = self.span(present, 85, 99)
        separation = self.separation(present, event)
        assert separation is not None
        assert separation > 1.0

    def test_a_further_change_in_an_already_distant_pair_is_evidence(self):
        # Centred on the whole history, 20 and 30 both clip to the same
        # ceiling; centred on the window, the change is plain.
        present = self.pair([0.0] * 170 + [20.0] * 15 + [30.0] * 15)
        event = self.span(present, 185, 199)
        separation = self.separation(present, event)
        assert separation is not None
        assert separation > 1.0

    def test_a_pair_with_no_rows_in_the_event_is_not_evidence(self):
        present = self.pair([0.0] * 20 + [-8.0] * 30)
        newest = present["issue_time"][-1]
        event = (newest + timedelta(days=5), newest + timedelta(days=8))
        assert self.separation(present, event) is None

    def test_too_few_rows_on_either_side_are_not_evidence(self):
        present = self.pair([0.0] * 60 + [-8.0] * (_MIN_EVENT_ROWS - 1))
        late = self.span(present, 60, present.height - 1)
        assert self.separation(present, late) is None
        early = self.span(present, _MIN_EVENT_ROWS - 1, 40)
        assert self.separation(present, early) is None

    def test_peers_absent_from_the_event_cannot_make_a_standout(self):
        base = synthetic_hourly_matrix(
            days=60, sources=("a", "b", "c"), noise_sd=0.4, seed=7
        )
        newest = base["issue_time"].max()
        split = pl.col("issue_time").is_between(
            newest - timedelta(days=45), newest - timedelta(days=25)
        )
        absent = pl.col("issue_time") > newest - timedelta(days=10)
        matrix = base.with_columns(
            pl.when(absent)
            .then(None)
            .when(split)
            .then(pl.col(column) + 8.0)
            .otherwise(pl.col(column))
            .alias(column)
            for column in ("fx__b__temp_c", "fx__c__temp_c")
        )
        whole = peer_standouts(matrix, "temp_c")
        assert {source for source, _ in whole} == {"a"}
        span = (newest - timedelta(days=8), newest)
        events = {key: span for key in whole}
        assert peer_standouts(matrix, "temp_c", events) == {}


class TestComparisonPopulation:
    """S-4: no standout without another source to compare against."""

    def test_peers_that_never_overlap_cannot_make_a_standout(self):
        matrix = synthetic_hourly_matrix(
            days=60, sources=("a", "b", "c"), noise_sd=0.4, snapshots_per_day=4
        )
        hour = pl.col("issue_time").dt.hour()
        late = pl.col("issue_time") > matrix["issue_time"].max() - timedelta(days=20)
        schedules = {"fx__b__temp_c": hour % 12 == 0, "fx__c__temp_c": hour % 12 != 0}
        matrix = matrix.with_columns(
            pl.when(~present)
            .then(None)
            .when(late)
            .then(pl.col(column) + 4.0)
            .otherwise(pl.col(column))
            .alias(column)
            for column, present in schedules.items()
        )
        # ``b`` and ``c`` both broke; ``a`` is only the one source both met.
        assert peer_standouts(matrix, "temp_c") == {}


class TestIdenticalBaseline:
    """S-5: a step after an identical baseline is separation, not degeneracy."""

    @staticmethod
    def identical_providers(days=40):
        matrix = synthetic_hourly_matrix(
            days=days, sources=("a", "b", "c"), noise_sd=0.4
        )
        return matrix.with_columns(
            pl.col("fx__a__temp_c").alias("fx__b__temp_c"),
            pl.col("fx__a__temp_c").alias("fx__c__temp_c"),
        )

    def test_a_step_after_an_identical_baseline_stands_out(self):
        matrix = shifted(
            self.identical_providers(), forecast={"a": -8.0}, forecast_days=18
        )
        standouts = peer_standouts(matrix, "temp_c")
        assert standouts
        assert {source for source, _ in standouts} == {"a"}

    def test_rounding_blips_between_identical_providers_are_not_evidence(self):
        matrix = self.identical_providers()
        blip = (pl.int_range(pl.len()) % 20) == 0
        matrix = matrix.with_columns(
            pl.when(blip)
            .then(pl.col("fx__a__temp_c") + 0.01)
            .otherwise(pl.col("fx__a__temp_c"))
            .alias("fx__a__temp_c")
        )
        assert peer_standouts(matrix, "temp_c") == {}


class TestVerdictValidity:
    """S-6: an undated or future-dated verdict cannot downgrade a red."""

    @pytest.mark.parametrize(
        "stamp",
        [None, 20261216, "2099-01-01"],
        ids=["missing", "integer", "future"],
    )
    def test_an_unusable_verdict_leaves_the_red(self, tmp_path, stamp):
        verdict = dict(STATION_DRIFT["drift_verdict"])
        if stamp is not None:
            verdict["as_of_date"] = stamp
        alerts = provider_alerts(
            lone_alarm_matrix(), {"drift_verdict": verdict}, tmp_path
        )
        assert red_sources(alerts) == {"a"}

    def test_a_future_generated_at_is_unusable(self, tmp_path):
        matrix = lone_alarm_matrix()
        payload = station_drift(matrix) | {"generated_at": "2099-01-01T00:00:00+00:00"}
        assert red_sources(provider_alerts(matrix, payload, tmp_path)) == {"a"}

    def test_a_dated_verdict_still_demotes_a_lone_alarm(self, tmp_path):
        matrix = lone_alarm_matrix()
        alerts = provider_alerts(matrix, station_drift(matrix), tmp_path)
        assert red_sources(alerts) == set()
