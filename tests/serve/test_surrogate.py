"""Neighbour stand-in for a silent station (ADR 0006): calibration, fill, labels."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from conftest import canonical_minute_frame, utc, write_config

from grounded_weather_forecast.reports.verification import verify_history
from grounded_weather_forecast.serve.history import append_history, forecast_to_rows
from grounded_weather_forecast.serve.predict import (
    Snapshot,
    _latest_observation,
    _served_snapshot,
)
from grounded_weather_forecast.serve.schema import Forecast, HourlyPoint
from grounded_weather_forecast.serve.surrogate import (
    MIN_CALIBRATION_ISSUES,
    calibrate,
    fill_from_neighbors,
)

TZ = "America/Los_Angeles"
# 20:00Z is 12:00 PST: local bin 4
ISSUE = datetime(2026, 11, 30, 20, 0, tzinfo=UTC)


def overlap_history(days=40, *, offsets=None, end=ISSUE, seed=0):
    """Two issues per day in the same local bin; each station reads
    ``truth - offset`` plus station-specific noise."""
    offsets = offsets or {"E9934": (0.5, 0.1), "F0025": (2.0, 1.0)}
    rng = np.random.default_rng(seed)
    issues = [
        end - timedelta(days=day) + timedelta(minutes=minutes)
        for day in range(days, 0, -1)
        for minutes in (0, 30)
    ]
    truth = 10.0 + rng.normal(0.0, 3.0, len(issues))
    columns = {"issue_time": issues, "obs__temp_c": truth}
    for station, (offset, noise) in offsets.items():
        columns[f"nbr__{station}__temp_c"] = (
            truth - offset + rng.normal(0.0, noise, len(issues))
        )
        columns[f"nbr__{station}__age_min"] = np.full(len(issues), 30.0)
    return pl.DataFrame(columns).with_columns(
        pl.col("issue_time").dt.cast_time_unit("us")
    )


def predict_rows(readings, ages=None):
    ages = ages or {}
    columns = {
        "issue_time": [ISSUE, ISSUE],
        "valid_time": [ISSUE + timedelta(hours=1), ISSUE + timedelta(hours=2)],
        "obs__temp_c": [None, None],
    }
    for station, reading in readings.items():
        columns[f"nbr__{station}__temp_c"] = [reading, reading]
        columns[f"nbr__{station}__age_min"] = [ages.get(station, 30.0)] * 2
    return pl.DataFrame(
        columns, schema_overrides={"obs__temp_c": pl.Float64}
    ).with_columns(pl.col("issue_time", "valid_time").dt.cast_time_unit("us"))


def make_forecast(temp=20.0):
    issued = utc(2026, 3, 22, 17)
    return Forecast(
        schema_version=1,
        issued_at=issued.isoformat(),
        latitude=34.28,
        longitude=-117.17,
        dataset_fingerprint="abc123",
        sources=["nws"],
        observation_at=None,
        minutely=[],
        hourly=[
            HourlyPoint(
                valid_time=utc(2026, 3, 22, 18).isoformat(),
                lead_hours=1.0,
                lead_bucket="1-3h",
                values={"temp_c": temp},
                methods={"temp_c": "grounded_equal_weight"},
            )
        ],
        daily=[],
    )


def hourly_truth(value):
    return pl.DataFrame(
        {"valid_hour": [utc(2026, 3, 22, 18)], "t__temp_c__inst": [value]},
        schema={"valid_hour": pl.Datetime("us", "UTC"), "t__temp_c__inst": pl.Float64},
    )


def neighbors_config(tmp_path, serve=True):
    flag = "true" if serve else "false"
    return write_config(
        tmp_path,
        extra_toml=(
            f'[neighbors]\nstations = ["E9934", "F0025"]\nserve_surrogate = {flag}\n'
        ),
    )


class TestCalibration:
    def test_learns_the_station_minus_neighbour_offset(self):
        offsets = calibrate(overlap_history(days=60), ("E9934", "F0025"), TZ)
        e9934 = offsets[("E9934", "temp_c", 4)]
        assert e9934.median == pytest.approx(0.5, abs=0.05)
        assert e9934.mad < offsets[("F0025", "temp_c", 4)].mad

    def test_needs_enough_distinct_issues(self):
        thin = overlap_history(days=MIN_CALIBRATION_ISSUES // 2 - 1)
        assert calibrate(thin, ("E9934",), TZ) == {}

    def test_uses_the_latest_overlap_not_the_latest_days(self):
        """A month-long outage must not leave the stand-in uncalibrated."""
        before_outage = overlap_history(days=60, end=ISSUE - timedelta(days=31))
        offsets = calibrate(before_outage, ("E9934",), TZ)
        assert ("E9934", "temp_c", 4) in offsets

    def test_rows_of_one_issue_count_once(self):
        history = overlap_history(days=MIN_CALIBRATION_ISSUES // 2 - 1)
        repeated = pl.concat([history, history, history])
        assert calibrate(repeated, ("E9934",), TZ) == {}


class TestFill:
    def test_fills_from_the_most_consistent_neighbour(self, tmp_path):
        config = neighbors_config(tmp_path)
        fill = fill_from_neighbors(
            predict_rows({"E9934": 9.0, "F0025": 7.0}),
            overlap_history(days=60),
            config,
            ISSUE,
        )
        assert fill is not None
        assert fill.stations == ("E9934",)
        assert fill.source == "neighbor:E9934"
        assert fill.observation["temp_c"] == pytest.approx(9.5, abs=0.05)
        assert (
            fill.hourly["obs__temp_c"].to_list() == [pytest.approx(9.5, abs=0.05)] * 2
        )

    def test_a_station_reading_is_never_replaced(self, tmp_path):
        config = neighbors_config(tmp_path)
        rows = predict_rows({"E9934": 9.0}).with_columns(
            pl.lit(11.0).alias("obs__temp_c")
        )
        assert (
            fill_from_neighbors(rows, overlap_history(days=60), config, ISSUE) is None
        )

    def test_no_calibration_no_fill(self, tmp_path):
        config = neighbors_config(tmp_path)
        rows = predict_rows({"E9934": 9.0})
        assert fill_from_neighbors(rows, overlap_history(days=5), config, ISSUE) is None


class TestServedSnapshot:
    def snapshot(self, observation_at=None):
        return Snapshot(
            issue_time=ISSUE,
            hourly=predict_rows({"E9934": 9.0}),
            daily=pl.DataFrame(),
            minutely=pl.DataFrame(),
            observation={"rain_observed_today_mm": 0.0},
            observation_at=observation_at,
            truth_hourly=pl.DataFrame(),
            completions=pl.DataFrame(),
        )

    def test_off_by_default(self, tmp_path):
        snapshot = self.snapshot()
        served, source = _served_snapshot(
            snapshot, overlap_history(days=60), neighbors_config(tmp_path, serve=False)
        )
        assert served is snapshot
        assert source is None

    def test_a_reporting_station_is_never_overridden(self, tmp_path):
        snapshot = self.snapshot(observation_at=ISSUE - timedelta(minutes=2))
        served, source = _served_snapshot(
            snapshot, overlap_history(days=60), neighbors_config(tmp_path)
        )
        assert served is snapshot
        assert source is None

    def test_silent_station_is_stood_in_for_and_labelled(self, tmp_path):
        snapshot = self.snapshot()
        served, source = _served_snapshot(
            snapshot, overlap_history(days=60), neighbors_config(tmp_path)
        )
        assert source == "neighbor:E9934"
        assert served.observation_at is None
        assert served.observation["temp_c"] == pytest.approx(9.5, abs=0.05)
        assert served.observation["rain_observed_today_mm"] == 0.0
        # the original stays the station's own, for the shadow capture
        assert snapshot.hourly["obs__temp_c"].null_count() == 2

    def test_recent_qc_empty_row_does_not_suppress_fill(self, tmp_path):
        minute = canonical_minute_frame(
            [ISSUE - timedelta(minutes=1)], rain_counter_mm=[3.0]
        )
        observation, observation_at = _latest_observation(minute, ISSUE)
        snapshot = replace(
            self.snapshot(), observation=observation, observation_at=observation_at
        )
        served, source = _served_snapshot(
            snapshot, overlap_history(days=60), neighbors_config(tmp_path)
        )
        assert observation_at is None
        assert source == "neighbor:E9934"
        assert served.observation["temp_c"] == pytest.approx(9.5, abs=0.05)


class TestLabels:
    def test_station_documents_are_unchanged_on_the_wire(self):
        document = make_forecast()
        assert "observation_source" not in document.to_json()
        assert Forecast.from_json(document.to_json()).observation_source is None

    def test_neighbour_label_round_trips(self):
        document = replace(make_forecast(), observation_source="neighbor:E9934")
        assert '"observation_source": "neighbor:E9934"' in document.to_json()
        restored = Forecast.from_json(document.to_json())
        assert restored.observation_source == "neighbor:E9934"

    def test_history_rows_carry_the_label(self):
        rows = forecast_to_rows(
            replace(make_forecast(), observation_source="neighbor:E9934")
        )
        assert set(rows["observation_source"].to_list()) == {"neighbor:E9934"}
        assert forecast_to_rows(make_forecast())["observation_source"].null_count() > 0

    def test_neighbour_rows_never_count_as_gate_evidence(self, tmp_path):
        path = tmp_path / "history.parquet"
        station = (19.0, 20.0, 21.0, 20.0, 19.0, 21.0)
        surrogate = tuple(temp + 10.0 for temp in station)
        start = datetime.fromisoformat(make_forecast().issued_at)
        for index, temp in enumerate((*station, *surrogate)):
            issue = (start + timedelta(minutes=index)).isoformat()
            source = "neighbor:E9934" if index >= len(station) else None
            append_history(
                replace(
                    make_forecast(temp), issued_at=issue, observation_source=source
                ),
                path,
            )
        truth = hourly_truth(20.0)
        hourly = pl.col("product") == "hourly"
        reported = verify_history(path, truth).filter(hourly)
        gated = verify_history(path, truth, station_anchored_only=True).filter(hourly)
        assert reported["n"].item() == 12
        assert gated["n"].item() == 6
        assert gated["live_mae"].item() == pytest.approx(4 / 6)

        # An old writer drops the new parquet column and replaces the archived
        # document when it publishes another forecast for the same issue.
        old = replace(
            make_forecast(30.0), issued_at=(start + timedelta(minutes=6)).isoformat()
        )
        rows = pl.concat([pl.read_parquet(path), forecast_to_rows(old)])
        rows.drop("observation_source").write_parquet(path)
        archive = (
            tmp_path
            / "served_forecasts"
            / f"{old.issued_at.replace(':', '-').replace('+', '_')}.json"
        )
        archive.write_text(old.to_json(), encoding="utf-8")
        assert verify_history(path, truth, station_anchored_only=True)["n"].item() == 6

        erased = start.isoformat().replace(":", "-").replace("+", "_")
        (tmp_path / "served_forecasts" / f"{erased}.json").unlink()
        assert verify_history(path, truth, station_anchored_only=True)["n"].item() == 5
        assert verify_history(path, truth)["n"].item() == 13
