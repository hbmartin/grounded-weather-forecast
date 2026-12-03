# Orographic precipitation prior (2026-11-30)

**Question.** By how much does the gridded forecast under-forecast precipitation
on this slope? The estimate supplies an optional Crestline site prior for
`orographic_equal_weight`. Station training moves the fit away from the prior
as wet seasons accumulate.

**Why not the station.** The station's daily rain truth holds 83 valid days
(2025-06-15 to 2026-10-26), only six of them at or above 2.5 mm. Its receiver
also hung for most of November 2026. A nearby CoCoRaHS gauge has four winters.

## Method

`uv run python scripts/orographic_prior.py` (defaults as run):

- **Gauge:** US1CASR0084, "CRESTLINE 1.4 ESE", 34.2403 N 117.2722 W, 4577 ft
  (1395 m). Daily totals come from RCC-ACIS `StnData` (`elems=pcpn`). Trace
  counts as 0. Missing, subsequent (`S`) and multi-day accumulated (`A`) values
  are skipped, because no single forecast window matches them.
- **Forecast:** Open-Meteo Historical Forecast API, `models=best_match`, hourly
  `precipitation` at the gauge's own coordinates (model elevation 1385 m),
  requested in UTC.
- **Pairing:** each gauge total is compared with the forecast summed over the 24
  hours ending at 07:00 local on its date, the CoCoRaHS observation time. The
  window is computed in UTC, so DST days still get their own 24 hours.
- **Wet day:** either side ≥ 2.5 mm. The estimate is the ratio of totals over
  wet days, with a 2000-draw day-resampled bootstrap.

## Result

| Statistic | Value |
|---|---|
| Period | 2022-01-01 to 2026-11-29 |
| Paired days | 1761 |
| Wet days (either ≥ 2.5 mm) | 190 |
| Gauge total / forecast total on wet days | 5126.0 / 4131.5 mm |
| **Ratio of totals** | **1.241** |
| 90% bootstrap interval | 1.159–1.343 |
| Median per-day ratio (132 days both ≥ 2.5 mm) | 1.281 |

| Water year | Ratio |
|---|---|
| 2022 (from January only) | 2.09 |
| 2023 | 1.09 |
| 2024 | 1.31 |
| 2025 | 1.27 |
| 2026 | 1.23 |
| 2027 (October–November only) | 1.51 |

## Reading

The under-forecast is real and stable. The interval excludes 1, and every full
water year lands between 1.09 and 1.31. WY2023 is the low point: its huge
atmospheric-river totals were well forecast in absolute terms. The two partial
years are noisy and should not be read alone.

The Crestline example uses **1.24**, the ratio of totals, because
`orographic_equal_weight` estimates the same statistic on its training slice.
It is shrunk with a pseudo-count of 100 mm of forecast precipitation, so roughly
one wet season of station data outweighs it.

## Caveats

- The gauge is not the station. They share the slope and its exposure to
  south-westerly flow, but a gauge-to-station factor is not measured here, and
  the station's own data takes over as it accumulates.
- `best_match` changes underlying models over time. The forecast providers in
  the live blend are not `best_match`, and their own bias may differ. The scale
  is fitted per training slice against the live blend's provider mean, and this
  number is only its prior.
- CoCoRaHS observation times vary around 07:00. Timing slop moves rain between
  adjacent days, but it barely affects a ratio of totals over 190 days.
