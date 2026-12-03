"""How much more rain falls here than the gridded forecast says? (PRIOR_SCALE)

Compares a CoCoRaHS gauge's daily totals (RCC-ACIS, keyless) with Open-Meteo
Historical Forecast ``best_match`` hourly precipitation at the gauge's own
coordinates, summed over the same 24 h window (CoCoRaHS reports about 07:00
local for the 24 h ending then). The estimate is the ratio of totals over
wet days, those where either side reached ``--wet-mm``, with a day-resampled
bootstrap interval; the median of per-day ratios on days both sides were wet is
reported as a robustness check. ``blenders/orographic.py::PRIOR_SCALE`` records
the result, and docs/research/orographic-prior-2026-11-30.md the run.

    uv run python scripts/orographic_prior.py [--sid US1CASR0084] [--out prior.json]
"""

import argparse
import json
import sys
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from grounded_weather_forecast.dataset.backfill import http_fetcher

ACIS_DATA_URL = "https://data.rcc-acis.org/StnData"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MM_PER_INCH = 25.4
OBSERVATION_HOUR = 7
WINDOW_HOURS = 24
BOOTSTRAP_DRAWS = 2000
CI_PERCENTILES = (5.0, 95.0)

type Fetcher = Callable[[str], Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class Gauge:
    name: str
    latitude: float
    longitude: float
    elevation_ft: float | None
    totals_mm: dict[date, float]


@dataclass(frozen=True, slots=True)
class PriorEstimate:
    sid: str
    name: str
    latitude: float
    longitude: float
    start: str
    end: str
    paired_days: int
    wet_days: int
    observed_mm: float
    forecast_mm: float
    ratio_of_totals: float
    ci_low: float
    ci_high: float
    median_daily_ratio: float
    both_wet_days: int
    water_years: dict[str, float]


def _acis_value_mm(value: object) -> float | None:
    """Inches -> mm; trace is 0; missing, subsequent and accumulated are None.

    An ``A`` suffix totals several days, which no single forecast window
    matches, so it is skipped rather than spread.
    """
    match value:
        case "T":
            return 0.0
        case str() as text if (
            text and text not in {"M", "S"} and not text.endswith("A")
        ):
            try:
                return float(text) * MM_PER_INCH
            except ValueError:
                return None
        case _:
            return None


def fetch_gauge(sid: str, start: date, end: date, fetcher: Fetcher) -> Gauge:
    query = urllib.parse.urlencode(
        {
            "sid": sid,
            "sdate": start.isoformat(),
            "edate": end.isoformat(),
            "elems": "pcpn",
            "meta": "name,ll,elev",
            "output": "json",
        }
    )
    payload = fetcher(f"{ACIS_DATA_URL}?{query}")
    if "error" in payload or "data" not in payload:
        msg = f"ACIS returned no data for {sid}: {payload.get('error')}"
        raise ValueError(msg)
    meta = payload["meta"]
    longitude, latitude = meta["ll"]
    totals = {
        date.fromisoformat(day): mm
        for day, value in payload["data"]
        if (mm := _acis_value_mm(value)) is not None
    }
    return Gauge(
        name=str(meta.get("name", sid)),
        latitude=float(latitude),
        longitude=float(longitude),
        elevation_ft=float(meta["elev"]) if meta.get("elev") is not None else None,
        totals_mm=totals,
    )


def fetch_hourly_forecast(
    gauge: Gauge, start: date, end: date, fetcher: Fetcher
) -> dict[datetime, float]:
    """UTC hour-ending precipitation, so local windows survive DST."""
    query = urllib.parse.urlencode(
        {
            "latitude": gauge.latitude,
            "longitude": gauge.longitude,
            # The window's first hour ends at 08:00 local the day before.
            "start_date": (start - timedelta(days=1)).isoformat(),
            "end_date": (end + timedelta(days=1)).isoformat(),
            "hourly": "precipitation",
            "models": "best_match",
            "timezone": "GMT",
        }
    )
    hourly = fetcher(f"{HISTORICAL_FORECAST_URL}?{query}").get("hourly", {})
    return {
        datetime.fromisoformat(stamp).replace(tzinfo=UTC): float(value)
        for stamp, value in zip(
            hourly.get("time", []), hourly.get("precipitation", []), strict=True
        )
        if isinstance(value, (int, float))
    }


def window_total(
    forecast: Mapping[datetime, float], day: date, timezone: ZoneInfo
) -> float | None:
    """Forecast total for the 24 h ending at the gauge's observation time."""
    end = datetime.combine(day, time(OBSERVATION_HOUR), tzinfo=timezone).astimezone(UTC)
    hours = [forecast.get(end - timedelta(hours=lag)) for lag in range(WINDOW_HOURS)]
    if any(value is None for value in hours):
        return None
    return float(sum(value for value in hours if value is not None))


def _water_year(day: date) -> int:
    return day.year + (day.month >= 10)


def estimate(
    gauge: Gauge,
    forecast: Mapping[datetime, float],
    *,
    sid: str,
    timezone: ZoneInfo,
    wet_mm: float,
    seed: int = 0,
) -> PriorEstimate:
    pairs = [
        (day, observed, predicted)
        for day, observed in sorted(gauge.totals_mm.items())
        if (predicted := window_total(forecast, day, timezone)) is not None
    ]
    if not pairs:
        msg = "no day has both a gauge total and a complete forecast window"
        raise ValueError(msg)
    days = [day for day, _, _ in pairs]
    observed = np.array([value for _, value, _ in pairs])
    predicted = np.array([value for _, _, value in pairs])
    wet = (observed >= wet_mm) | (predicted >= wet_mm)
    if not wet.any() or predicted[wet].sum() <= 0:
        msg = "no wet days to estimate a ratio from"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    wet_index = np.flatnonzero(wet)
    draws = [
        observed[sample].sum() / predicted[sample].sum()
        for sample in (
            rng.choice(wet_index, wet_index.size) for _ in range(BOOTSTRAP_DRAWS)
        )
        if predicted[sample].sum() > 0
    ]
    low, high = np.percentile(draws, CI_PERCENTILES)
    both = (observed >= wet_mm) & (predicted >= wet_mm)
    years = np.array([_water_year(day) for day in days])
    return PriorEstimate(
        sid=sid,
        name=gauge.name,
        latitude=gauge.latitude,
        longitude=gauge.longitude,
        start=days[0].isoformat(),
        end=days[-1].isoformat(),
        paired_days=len(pairs),
        wet_days=int(wet.sum()),
        observed_mm=round(float(observed[wet].sum()), 1),
        forecast_mm=round(float(predicted[wet].sum()), 1),
        ratio_of_totals=round(float(observed[wet].sum() / predicted[wet].sum()), 3),
        ci_low=round(float(low), 3),
        ci_high=round(float(high), 3),
        median_daily_ratio=round(
            float(np.median(observed[both] / predicted[both]))
            if both.any()
            else np.nan,
            3,
        ),
        both_wet_days=int(both.sum()),
        water_years={
            str(year): round(
                float(observed[wet & (years == year)].sum())
                / float(predicted[wet & (years == year)].sum()),
                3,
            )
            for year in sorted(set(years[wet].tolist()))
            if predicted[wet & (years == year)].sum() > 0
        },
    )


def main(argv: list[str] | None = None, fetcher: Fetcher = http_fetcher) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sid", default="US1CASR0084", help="ACIS/GHCN station id")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2022, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 29))
    parser.add_argument("--timezone", default="America/Los_Angeles")
    parser.add_argument("--wet-mm", type=float, default=2.5)
    parser.add_argument("--out", type=Path, default=None, help="write JSON here")
    args = parser.parse_args(argv)
    try:
        gauge = fetch_gauge(args.sid, args.start, args.end, fetcher)
        forecast = fetch_hourly_forecast(gauge, args.start, args.end, fetcher)
        result = estimate(
            gauge,
            forecast,
            sid=args.sid,
            timezone=ZoneInfo(args.timezone),
            wet_mm=args.wet_mm,
        )
    except (OSError, KeyError, ValueError) as exc:
        print(f"orographic prior unavailable: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(asdict(result), indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
