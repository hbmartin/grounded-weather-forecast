"""The orographic prior script pairs gauge days with matching forecast windows."""

import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "orographic_prior.py"
LA = ZoneInfo("America/Los_Angeles")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("orographic_prior", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["orographic_prior"] = module
    spec.loader.exec_module(module)
    return module


def test_acis_values(script):
    assert script._acis_value_mm("1.00") == pytest.approx(25.4)
    assert script._acis_value_mm("T") == 0.0
    for value in ("M", "S", "0.50A", "", None, "bad"):
        assert script._acis_value_mm(value) is None, value


def test_window_ends_at_the_local_observation_hour_across_dst(script):
    # 2026-11-01 07:00 PST is 15:00Z; its window starts 2026-10-31 07:00 PDT
    # (14:00Z), so it spans 25 UTC hours and the 24 h window is the last 24.
    end = datetime(2026, 11, 1, 15, tzinfo=UTC)
    forecast = {end - timedelta(hours=lag): 1.0 for lag in range(24)}
    assert script.window_total(forecast, date(2026, 11, 1), LA) == 24.0
    del forecast[end]
    assert script.window_total(forecast, date(2026, 11, 1), LA) is None


def fake_fetcher(days, observed_in, forecast_mm_per_hour):
    def fetch(url):
        if "rcc-acis" in url:
            return {
                "meta": {"name": "TEST", "ll": [-117.27, 34.24], "elev": 4577.0},
                "data": [[day.isoformat(), observed_in] for day in days],
            }
        start = datetime.combine(days[0] - timedelta(days=1), datetime.min.time())
        hours = [start + timedelta(hours=h) for h in range(24 * (len(days) + 2))]
        return {
            "hourly": {
                "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
                "precipitation": [forecast_mm_per_hour] * len(hours),
            }
        }

    return fetch


def test_main_reports_the_ratio_of_totals(script, tmp_path, capsys):
    days = [date(2026, 1, 1) + timedelta(days=d) for d in range(30)]
    # 0.5 in = 12.7 mm observed per day, 24 x 0.4 = 9.6 mm forecast per day
    fetcher = fake_fetcher(days, "0.50", 0.4)
    out = tmp_path / "prior.json"
    code = script.main(
        ["--start", "2026-01-01", "--end", "2026-01-30", "--out", str(out)],
        fetcher=fetcher,
    )
    assert code == 0
    result = json.loads(out.read_text())
    assert result["wet_days"] == 30
    assert result["ratio_of_totals"] == pytest.approx(12.7 / 9.6, abs=1e-3)
    assert result["ci_low"] <= result["ratio_of_totals"] <= result["ci_high"]
    assert result["water_years"] == {"2026": pytest.approx(12.7 / 9.6, abs=1e-3)}
    assert '"sid": "US1CASR0084"' in capsys.readouterr().out


def test_no_wet_days_is_reported_not_crashed(script, capsys):
    days = [date(2026, 7, 1) + timedelta(days=d) for d in range(5)]
    code = script.main(
        ["--start", "2026-07-01", "--end", "2026-07-05"],
        fetcher=fake_fetcher(days, "0.00", 0.0),
    )
    assert code == 2
    assert "no wet days" in capsys.readouterr().err


def test_acis_errors_are_reported(script, capsys):
    code = script.main([], fetcher=lambda _url: {"error": "unknown sid"})
    assert code == 2
    assert "unknown sid" in capsys.readouterr().err
