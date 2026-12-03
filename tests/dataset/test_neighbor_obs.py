"""Neighbour-station reports: parsing, the first-fetch store, as-of features."""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from conftest import write_config

from grounded_weather_forecast.config import ConfigError
from grounded_weather_forecast.dataset import neighbor_obs
from grounded_weather_forecast.dataset.neighbor_obs import (
    append_neighbor_obs,
    fetch_station,
    ingest_neighbors,
    load_neighbor_obs,
    nbr_age_col,
    nbr_col,
    neighbor_features,
    parse_observations,
)

NOW = datetime(2026, 11, 30, 20, 30, tzinfo=UTC)


def quantity(value, unit):
    return {"value": value, "unitCode": unit}


def report(timestamp, temp=9.5, wind_kmh=7.2, pressure_pa=101410, sea_level=None):
    return {
        "properties": {
            "timestamp": timestamp,
            "temperature": quantity(temp, "wmoUnit:degC"),
            "dewpoint": quantity(8.0, "wmoUnit:degC"),
            "relativeHumidity": quantity(90.0, "wmoUnit:percent"),
            "windSpeed": quantity(wind_kmh, "wmoUnit:km_h-1"),
            "windGust": quantity(None, "wmoUnit:km_h-1"),
            "barometricPressure": quantity(pressure_pa, "wmoUnit:Pa"),
            "seaLevelPressure": quantity(sea_level, "wmoUnit:Pa"),
        }
    }


def neighbors_config(tmp_path, stations=("E9934", "F0025"), extra=""):
    listed = ", ".join(f'"{station}"' for station in stations)
    return write_config(
        tmp_path, extra_toml=f"[neighbors]\nstations = [{listed}]\n{extra}"
    )


class TestParse:
    def test_units_are_canonical_and_pressure_falls_back(self):
        frame = parse_observations(
            {"features": [report("2026-11-30T20:00:00+00:00")]}, "E9934", NOW
        )
        row = frame.row(0, named=True)
        assert row["wind_speed_ms"] == pytest.approx(2.0)
        assert row["pressure_sea_hpa"] == pytest.approx(1014.1)
        assert row["wind_gust_ms"] is None
        assert row["fetched_at"] == NOW

    def test_sea_level_pressure_wins_when_reported(self):
        frame = parse_observations(
            {"features": [report("2026-11-30T20:00:00Z", sea_level=98000)]},
            "KSBD",
            NOW,
        )
        assert frame["pressure_sea_hpa"][0] == pytest.approx(980.0)

    def test_malformed_and_empty_reports_are_skipped(self):
        empty = report("2026-11-30T20:05:00Z")
        for name in ("temperature", "dewpoint", "relativeHumidity", "windSpeed"):
            empty["properties"][name] = quantity(None, "wmoUnit:degC")
        empty["properties"]["barometricPressure"] = quantity(True, "wmoUnit:Pa")
        payload = {
            "features": [
                {"properties": {"timestamp": "not a time"}},
                "junk",
                empty,
                report("2026-11-30T20:10:00Z"),
            ]
        }
        frame = parse_observations(payload, "E9934", NOW)
        assert frame.height == 1
        assert parse_observations({"features": None}, "E9934", NOW).is_empty()


class TestFetch:
    def test_page_receipt_controls_when_the_report_appears(self):
        observed = NOW - timedelta(minutes=15)
        receipt = NOW + timedelta(minutes=2, microseconds=123)
        frame = fetch_station(
            "E9934",
            lambda _: {"features": [report(observed.isoformat())]},
            NOW,
            receipt_clock=lambda: receipt,
        )
        issues = pl.Series("issue_time", [NOW + timedelta(minutes=1), receipt])
        features = neighbor_features(frame, issues, ("E9934",), 90.0)
        assert frame["fetched_at"].item() == receipt
        assert features[nbr_col("E9934", "dew_point_c")].to_list() == [None, 8.0]

    def test_follows_the_cursor_until_an_empty_page(self):
        pages = {
            "first": {
                "features": [report("2026-11-30T20:00:00Z")],
                "pagination": {"next": "https://api.weather.gov/stations/E9934/p2"},
            },
            "https://api.weather.gov/stations/E9934/p2": {
                "features": [report("2026-11-30T19:45:00Z")],
                "pagination": {"next": "https://api.weather.gov/stations/E9934/p3"},
            },
            "https://api.weather.gov/stations/E9934/p3": {"features": []},
        }
        seen = []

        def fetcher(url):
            seen.append(url)
            return pages[url if url in pages else "first"]

        frame = fetch_station("E9934", fetcher, NOW)
        assert frame.height == 2
        assert len(seen) == 3

    def test_off_site_cursor_is_never_followed(self):
        def fetcher(url):
            return {
                "features": [report("2026-11-30T20:00:00Z")],
                "pagination": {"next": "https://example.com/elsewhere"},
            }

        assert fetch_station("E9934", fetcher, NOW).height == 1

    def test_one_failing_station_does_not_block_the_rest(self, tmp_path):
        config = neighbors_config(tmp_path)

        def fetcher(url):
            if "F0025" in url:
                raise OSError("timed out")
            return {"features": [report("2026-11-30T20:00:00Z")]}

        result = ingest_neighbors(config, fetcher, NOW)
        assert result.frame["stid"].to_list() == ["E9934"]
        assert set(result.failures) == {"F0025"}


class TestStore:
    def test_future_report_survives_compaction_and_resolves_receipt_ties(
        self, tmp_path
    ):
        path = tmp_path / neighbor_obs.NEIGHBOR_STORE
        observed = NOW + timedelta(minutes=2)
        first = store(("E9934", observed, NOW, 9.0))
        append_neighbor_obs(path, first)
        polls = [NOW + timedelta(minutes=30 * i) for i in range(1, 4)]
        for poll in polls:
            assert append_neighbor_obs(path, store(("E9934", observed, poll, 9.0))) == (
                0,
                1,
            )
        persisted = load_neighbor_obs(path)
        assert persisted["fetched_at"].to_list() == [NOW]
        issues = pl.Series("issue_time", [NOW, observed, *polls])
        features = neighbor_features(persisted, issues, ("E9934",), 90.0)
        assert features[nbr_col("E9934", "temp_c")].to_list() == [
            None,
            9.0,
            9.0,
            9.0,
            9.0,
        ]
        assert features[nbr_age_col("E9934")].to_list() == [None, 0.0, 28.0, 58.0, 88.0]

        corrected = store(
            ("E9934", observed, NOW + timedelta(minutes=1), 10.0),
            ("E9934", NOW, observed, 8.0),
        )
        append_neighbor_obs(path, corrected)
        features = neighbor_features(load_neighbor_obs(path), issues, ("E9934",), 90.0)
        assert features[nbr_col("E9934", "temp_c")].to_list() == [
            None,
            10.0,
            10.0,
            10.0,
            10.0,
        ]

    def test_keeps_each_revision_at_its_first_fetch(self, tmp_path):
        path = tmp_path / neighbor_obs.NEIGHBOR_STORE
        payload = {"features": [report("2026-11-30T20:00:00Z", temp=9.0)]}
        payload["features"][0]["properties"]["relativeHumidity"]["value"] = None
        first = parse_observations(payload, "E9934", NOW)
        revision = {"features": [report("2026-11-30T20:00:00Z", temp=9.9)]}
        later = parse_observations(revision, "E9934", NOW + timedelta(minutes=30))
        retry = parse_observations(revision, "E9934", NOW + timedelta(minutes=35))
        assert append_neighbor_obs(path, first) == (1, 1)
        assert append_neighbor_obs(path, later) == (1, 2)
        assert append_neighbor_obs(path, retry) == (0, 2)
        stored = load_neighbor_obs(path)
        issues = pl.Series("issue_time", [NOW, NOW + timedelta(minutes=30)])
        features = neighbor_features(stored, issues, ("E9934",), 1440.0)
        assert features[nbr_col("E9934", "temp_c")].to_list() == [9.0, 9.9]
        assert features[nbr_col("E9934", "humidity_pct")].to_list() == [None, 90.0]


def store(*rows):
    """(stid, observed, fetched, temp) tuples -> a store frame."""
    frames = [
        parse_observations(
            {"features": [report(observed.isoformat(), temp)]}, stid, fetched
        )
        for stid, observed, fetched, temp in rows
    ]
    return pl.concat(frames)


class TestFeatures:
    def issues(self, *moments):
        return pl.Series("issue_time", list(moments), dtype=pl.Datetime("us", "UTC"))

    def test_reports_appear_only_once_fetched(self):
        observed = NOW - timedelta(minutes=40)
        reports = store(("E9934", observed, NOW, 9.0))
        features = neighbor_features(
            reports,
            self.issues(NOW - timedelta(minutes=10), NOW + timedelta(minutes=10)),
            ("E9934",),
            90.0,
        )
        assert features[nbr_col("E9934", "temp_c")].to_list() == [None, 9.0]
        assert features[nbr_age_col("E9934")].to_list() == [None, pytest.approx(50.0)]

    def test_stale_reports_are_nulled(self):
        reports = store(("E9934", NOW - timedelta(hours=3), NOW, 9.0))
        features = neighbor_features(
            reports, self.issues(NOW + timedelta(minutes=5)), ("E9934",), 90.0
        )
        assert features[nbr_col("E9934", "temp_c")][0] is None
        assert features[nbr_age_col("E9934")][0] is None

    def test_a_late_older_report_never_rewinds_the_view(self):
        reports = store(
            ("E9934", NOW - timedelta(minutes=20), NOW, 10.0),
            ("E9934", NOW - timedelta(minutes=50), NOW + timedelta(minutes=30), 7.0),
        )
        features = neighbor_features(
            reports, self.issues(NOW + timedelta(minutes=40)), ("E9934",), 90.0
        )
        assert features[nbr_col("E9934", "temp_c")][0] == 10.0

    def test_first_poll_history_resolves_to_its_newest_report(self):
        reports = store(
            ("E9934", NOW - timedelta(minutes=30), NOW, 9.0),
            ("E9934", NOW - timedelta(minutes=15), NOW, 9.5),
            ("E9934", NOW - timedelta(minutes=45), NOW, 8.5),
        )
        features = neighbor_features(reports, self.issues(NOW), ("E9934",), 90.0)
        assert features[nbr_col("E9934", "temp_c")][0] == 9.5

    def test_every_configured_station_gets_columns(self):
        reports = store(("E9934", NOW - timedelta(minutes=20), NOW, 9.0))
        features = neighbor_features(
            reports, self.issues(NOW), ("E9934", "HHPC1"), 90.0
        )
        assert nbr_col("HHPC1", "pressure_sea_hpa") in features.columns
        assert features[nbr_col("HHPC1", "temp_c")].dtype == pl.Float64
        assert features[nbr_col("HHPC1", "temp_c")][0] is None


class TestConfig:
    def test_defaults_are_off(self, tmp_path):
        config = write_config(tmp_path)
        assert config.neighbors.stations == ()
        assert config.neighbors.serve_surrogate is False
        assert neighbor_obs.active_neighbor_obs(config) is None

    def test_parses_and_validates(self, tmp_path):
        config = neighbors_config(tmp_path, extra="max_age_minutes = 45\n")
        assert config.neighbors.stations == ("E9934", "F0025")
        assert config.neighbors.max_age_minutes == 45.0
        with pytest.raises(ConfigError, match="true or false"):
            neighbors_config(tmp_path, extra='serve_surrogate = "yes"\n')
        with pytest.raises(ConfigError, match="repeat"):
            neighbors_config(tmp_path, stations=("E9934", "E9934"))

    def test_active_store_is_limited_to_configured_stations(self, tmp_path):
        config = neighbors_config(tmp_path, stations=("E9934",))
        path = neighbor_obs.neighbor_store_path(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        append_neighbor_obs(
            path,
            store(
                ("E9934", NOW, NOW, 9.0),
                ("KSBD", NOW, NOW, 12.0),
            ),
        )
        active = neighbor_obs.active_neighbor_obs(config)
        assert active is not None
        assert active["stid"].to_list() == ["E9934"]
