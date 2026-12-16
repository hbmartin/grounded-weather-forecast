# Comprehensive Project Review: Evidence, Models, Evaluation, Data & Architecture (2026-12-15)

_2026-12-15. Full read-only technical audit of `grounded-weather-forecast` (`0.4.0+0388ae7a8013`) against its goal of a **robust, accurate, and precise** station-grounded weather prediction system. Every claim below is verified against source code, configuration (`config.toml`, fingerprint `71b11744d37df5c3`), documentation, and live production data/reports as of `2026-12-16T00:54Z`: dataset manifest `90ab694048c0946f` (`data/manifest.json`), active release `c540cb031df1cd55` (`artifacts/releases/c540cb031df1cd55.json`), latest evaluation score files (`ed807fdaf2c3791f` hourly, `3a7582355f8ef47a` daily, `d0b5010cd6430e76` minutely), live `forecast.json`, `reports/served_intervals.md`, `reports/pipeline_health.md`, `reports/drift.md`, `reports/alignment.md`, `reports/selection_churn.md`, `artifacts/truth_qc.json`, `artifacts/eprocess/*.json`, `artifacts/history/*.parquet`, and `data/runs.parquet`._

---

## 1. Executive Summary & Overall Verdict

### What the project gets right
The repository exhibits **unusually strong engineering discipline and scientific honesty**:

- **Zero static-analysis or hygiene failures** across `40,758` NLOC (`1,786` functions): `ruff check src`, `pyrefly check src`, `ty check src`, `deptry src`, and `lizard -Eduplicate -C 27` all pass with zero errors and `0.19%` duplication, backed by **4,623 collected tests** (`65,460` LOC in `tests/`).
- **Strong causal integrity in the core backtest engine**: rolling-origin splits gate training on `truth_known_at <= origin` (`backtest/splits.py:118`), the blender registry stores factories rather than stateful instances (`backtest/engine.py:169-178`), `ForecastMatrix.__post_init__` forbids any `t__` column from reaching a blender, `obs__*` features use causal QC (`apply_causal_qc`), live ensemble joins enforce `fetched_at <= issue_time` (`dataset/snapshots.py:54-63`), and live/synthetic data are never pooled (`MixedProvenanceError`).
- **Genuine empirical self-audit**: [Limitations](../limitations.md), the `docs/research/` series, `served_intervals.md`, and `artifacts/history/served_quality.parquet` surface real failures instead of hiding them.

### Why the live system is currently failing its accuracy, precision, and robustness goals
Measured against live production outputs in November–December 2026, the system is failing on all three axes of the stated goal:

1. **Accuracy is dominated by systematic bias (`68–100%` of realized MAE is pure bias):**
   - `hourly.temp_c` has `+1.68 °C` bias at `24-48h` (`MAE 1.82 °C`, `|bias|/MAE = 92%`) and `+1.79 °C` at `48-96h` (`MAE 1.97 °C`, `91%`).
   - `daily.temp_max_c` has `+2.12..+3.44 °C` bias (`95–100%` of MAE); `daily.temp_min_c` has `+1.38..+3.10 °C` bias (`89–100%`).
   - `hourly.wind_speed_ms` (`-0.27..-0.38 m/s`, `61–79%`), `hourly.wind_gust_ms` (`-0.50..-1.04 m/s`, `58–71%`), and `hourly.pressure_sea_hpa` (`-1.58..-1.85 hPa`, `68–73%`) are likewise bias-dominated.
   - Root drivers: an undetected **+7.7 to +12.7 °C step-change in `weatherapi`** active since `2026-11-14`, a **30-day station outage in November 2026** compounded by a verified-day (non-calendar) EWMA decay bug, expanding-window summer-to-winter dilution, and additive grounding injecting **+4.4 mm of phantom rain on bone-dry days**.
2. **Precision (uncertainty quantification & interval calibration) is severely broken:**
   - Served 90% intervals (`reports/served_intervals.md`) hit only **79.2%** on `hourly.temp_c` (**20.4% below `q05`, 0.3% above `q95`**; **69.2% / 30.8% below** at `24-48h`), **65.6%** on `daily.temp_max_c` (**34.4% below, 0.0% above**), **56.6%** on `hourly.wind_speed_ms` (**36.1% above `q95`**), **48.4%** on `hourly.precip_mm`, and **11.9%** on `daily.precip_sum_mm` (**88.1% below `q05`**, **54.13 mm median width**).
   - Selection optimizes point MAE exclusively while treating `crps`, `pinball`, `coverage90`, and `brier` as display-only. `daily = "cqr"` in `config.toml` is **dead code** (100% of served daily temp/precip intervals are `dressed_bucket`), and **177 ingested ML+physics ensemble members (`ens__*`)** go unused by nearly every blender.
3. **Statistical selection, data QC, and operational scaling are misaligned:**
   - `pop` is promoted on **MAE rather than Brier score**, promoting near-binary 0/1 predictors (`analog_ensemble`, `idr_bucket_dcp`) with up to **71% worse Brier score**.
   - `seq_mcs` (`reports/eprocess.py`) violates Ville's supermartingale assumption on 1-hour autocorrelated weather residuals — fabricating $e \in [10^4, 10^{32}]$ when DM $p \in [0.11, 0.66]$ and rubber-stamping **78/80 hourly slices** — while starving **15/20 daily slices** (`seq_e_below_threshold`).
   - `truth-qc` is permanently blind (`44` overlap hours / `2` days out of 30) due to unpaginated, unpersisted NWS METAR fetches; `sea_level_pressure_expr` injects a `3.24 hPa` artificial diurnal wave (`r = -0.853` with temperature); and **73% of the 58,251-LOC codebase** is operational/shadow/pruning scaffolding while daily maintenance now takes **10–13.5 hours/day** (`backtest` 3.2–8.5h + `report` 1.5–5.3h) and `data/scores/` occupies **6.34 GB**.

---

## 2. Live Data, Evidence & Operational Telemetry

### 2.1 Station Truth Completeness & Seasonal Regime Cliff
From `data/truth_minute.parquet` (`183,118` rows, median cadence `60 s`, `p99 = 538 s`), `data/truth_hourly.parquet` (`3,805` rows), and `data/truth_daily.parquet` (`179` rows):

| Month | Minute rows | Hourly `mean` valid | Hourly `inst` valid | Median hr cov | Mean Temp (°C) | Mean Wind (m/s) | % Calm | Precip (mm) | Wet hrs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025-06 | 24,750 | 319 | 353 | 0.983 | 20.65 | 0.301 | 34.8% | 0.0 | 0 |
| 2025-07 | 10,628 | 90 | 585 | 0.133 | 21.59 | 0.283 | 37.6% | 8.6 | 1 |
| _2025-08..2026-02_ | _0_ | _0_ | _0_ | — | — | — | — | — | — |
| 2026-03 | 10,778 | 144 | 224 | 0.833 | 19.23 | 0.514 | 27.8% | 0.0 | 0 |
| 2026-04 | 24,103 | 381 | 456 | 0.983 | 10.22 | 0.361 | 34.4% | 35.3 | 16 |
| 2026-05 | 6,235 | 68 | 72 | 0.967 | 17.92 | 0.345 | 38.7% | 0.0 | 0 |
| _2026-06_ | _0_ | _0_ | _0_ | — | — | — | — | — | — |
| 2026-07 | 12,039 | 195 | 196 | 1.000 | 24.58 | 0.269 | 39.6% | 0.0 | 0 |
| 2026-08 | 36,454 | 413 | 632 | 1.000 | 25.50 | 0.228 | 45.1% | 0.0 | 0 |
| 2026-09 | 22,320 | 369 | 373 | 1.000 | 17.01 | 0.280 | 41.7% | 29.5 | 13 |
| 2026-10 | 25,596 | 371 | 530 | 1.000 | 13.13 | 0.265 | 44.2% | 144.0 | 37 |
| **2026-11** | **434** | **7** | **7** | 1.000 | **9.22** | **0.648** | **11.3%** | **0.0** | **0** |
| **2026-12 (to 14th)** | **9,781** | **147** | **206** | 1.000 | **3.79** | **0.735** | **20.0%** | **201.2** | **51** |

Key structural facts from the truth tables:

- **Severe receiver outages create a seasonal cliff**: Almost all of November 2026 is missing (7 valid hours in 30 days), followed by a second outage Dec 5–12 (`coverage_frac = 0.002..0.52`, Dec 9–11 completely absent, triggering `thin truth (373 samples/24h < 1000)` in `reports/pipeline_health.md:8`). Models trained on expanding summer/autumn truth (`25.5 → 13.1 °C`, calm `0.23–0.28 m/s` winds) hit winter December (`3.8 °C`, `0.74 m/s` winds — **~3× windier** — and a genuine `166.9 mm` atmospheric river on `2026-12-01`) with virtually zero November transition data.
- **50.8% of `truth_daily` rows are null**: Only **88 / 179** daily rows clear `min_day_coverage = 0.8`, containing only **12 wet days total** (`2026-04-21/25/26`, `2026-09-06`, `2026-10-10/21/22/23`, `2026-12-01..04`; `383.54 mm` total across valid days).
- **31.1% of `truth_hourly` rows are lost under `mean` semantics**: `t__temp_c__inst` has `3,634` valid hours vs `2,504` for `t__temp_c__mean` (`1,130` hours dropped by `min_hour_coverage = 0.8`).
- **Zero station QC flags**: Every `{channel}_qc` column in `truth_minute.parquet` is `0` across all `183,118` rows; `wind_speed`, `wind_gust`, and `rain_counter` have no spike or flatline checks configured (`config.py:53-70`).

### 2.2 Live 30-Day Realized Quality & Interval Calibration (`2026-11-16` to `2026-12-16`)
Combining `reports/served_intervals.md:8-88` and `artifacts/history/served_quality.parquet`:

| Product / Variable | Lead | Pairs | Days | Realized MAE | Realized Bias | `|Bias|/MAE` | 90% Inside (Nom 90%) | Below `q05` (Nom 5%) | Above `q95` (Nom 5%) | Median 90% Width |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hourly.temp_c` | 0–1h | 154 | 8 | 0.57 °C | **+0.35 °C** | 61% | 96.6% | 1.1% | 2.3% | 3.77 °C |
| `hourly.temp_c` | 1–3h | 312 | 8 | 0.80 °C | **+0.38 °C** | 47% | 94.6% | 3.0% | 2.4% | 4.30 °C |
| `hourly.temp_c` | 12–24h | 1,892 | 10 | 1.08 °C | **+0.80 °C** | **74%** | 96.8% | 2.6% | 0.6% | 4.61 °C |
| `hourly.temp_c` | 24–48h | 3,747 | 10 | 1.82 °C | **+1.68 °C** | **92%** | **69.2%** | **30.8%** | **0.0%** | 5.11 °C |
| `hourly.temp_c` | 48–96h | 7,507 | 10 | 1.97 °C | **+1.79 °C** | **91%** | **77.3%** | **22.4%** | **0.2%** | 5.20 °C |
| `hourly.temp_c` | **all** | 10,329 | 10 | — | — | — | **79.2%** | **20.4%** | **0.3%** | 5.20 °C |
| `daily.temp_max_c` | D1–D8-10 | 790 | 5 | 2.19–3.44 °C | **+2.12..+3.44 °C** | **95–100%** | **65.6%** | **34.4%** | **0.0%** | 7.01 °C |
| `daily.temp_min_c` | D1–D8-10 | 790 | 5 | 1.55–3.12 °C | **+1.38..+3.10 °C** | **89–100%** | **70.5%** | **29.5%** | **0.0%** | 5.17 °C |
| `hourly.dew_point_c` | all | 12,193 | 13 | 0.29–1.59 °C | **+0.42..+1.37 °C** | **84–86%** | 93.3% | 6.2% | 0.5% | 8.42 °C |
| `hourly.humidity_pct` | all | 11,228 | 10 | 4.56 % | +0.74 % | — | 87.9% | 10.1% | 2.0% | 20.37 % |
| `hourly.pressure_sea_hpa` | 48–96h | 7,577 | 12 | 2.33 hPa | **-1.58 hPa** | **68%** | **59.6%** | 10.5% | **30.0%** | 5.21 hPa |
| `hourly.pressure_sea_hpa` | **all** | 12,880 | 13 | — | — | — | **71.8%** | 9.0% | **19.2%** | 5.45 hPa |
| `hourly.wind_speed_ms` | all | 11,190 | 10 | 0.44–0.50 m/s | **-0.27..-0.38 m/s** | **61–79%** | **56.6%** | 7.3% | **36.1%** | 0.68 m/s |
| `hourly.wind_gust_ms` | all | 10,375 | 10 | 1.17–1.47 m/s | **-0.50..-1.04 m/s** | **58–71%** | **68.4%** | 6.2% | **25.4%** | 3.07 m/s |
| `hourly.precip_mm` | all | 11,018 | 10 | 0.55–0.93 mm | **-0.14..-0.38 mm** | — | **48.4%** | **25.6%** | **26.0%** | 0.08 mm |
| `daily.precip_sum_mm` | all | 101 | 3 | 7.7–36.6 mm | **-6.1..-28.6 mm** | — | **11.9%** | **88.1%** | **0.0%** | **54.13 mm** |
| `minutely.temp_c` | 0–5m | 703 | — | 0.45 °C | **+0.35 °C** | **77%** | — | — | — | — |

### 2.3 Monthly Provider Bias Shifts (`hourly_matrix_live`, `temp_c`, `12-24h`)
Mean `(forecast - truth)` in °C across all live providers:

| Month | `n` | Truth (°C) | `met_norway` | `meteosource` | `nbm` | `nws` | `open_meteo` | `pirate_w` | `stormglass` | `tomorrow` | `visual_c` | **`weatherapi`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-07 | 1,797 | 24.94 | -0.90 | -0.15 | -3.69 | -0.38 | -1.20 | -0.48 | -0.34 | -0.59 | -0.15 | -0.34 |
| 2026-08 | 2,709 | 26.07 | -0.54 | +0.51 | -3.94 | -0.46 | -0.43 | -0.35 | +0.01 | +0.16 | -0.18 | +0.28 |
| 2026-09 | 2,129 | 17.39 | +0.56 | +0.59 | -4.80 | +1.27 | -0.13 | +1.35 | +1.80 | +0.45 | +2.15 | -0.22 |
| 2026-10 | 3,693 | 12.63 | +0.32 | +0.86 | -3.91 | +0.70 | -0.34 | +0.86 | +1.88 | +0.23 | +2.10 | +0.03 |
| 2026-11 | 84 | 9.22 | -0.32 | +0.36 | +0.77 | +0.50 | -1.76 | +0.19 | +0.55 | -0.94 | +1.66 | **+7.68** |
| 2026-12 | 1,725 | 3.85 | +0.42 | +1.52 | -3.33 | +0.99 | -0.16 | +1.05 | +2.41 | +0.42 | +2.31 | **+7.66** |

Two distinct physical phenomena are visible immediately:

1. **Every single provider shifts `+1.0` to `+2.8 °C` warmer relative to station truth from summer to winter** (`open_meteo`: `-1.20 → -0.16`, `met_norway`: `-0.90 → +0.42`, `nws`: `-0.38 → +0.99`, `visual_crossing`: `-0.15 → +2.31`), consistent with summer daytime shield warming and/or winter nocturnal cold-pooling at 1,400 m.
2. **`weatherapi` broke catastrophically on `2026-11-14`**: `weatherapi - open_meteo` jumped from `-0.31 / -1.63 °C` (Nov 12–13) to `+5.53 °C` (Nov 14) and **`+6.15` to `+9.75 °C` every single day from Nov 16 through Dec 16** (`+8.2` to `+12.7 °C` on `daily.temp_max_c`). Simultaneously its wind bias fell from `+2.3 m/s` to `+0.37 m/s`, strongly suggesting a silent backend grid/station switch to the San Bernardino valley floor (~1,050 m lower: $1.05\text{ km} \times 6.5^\circ\text{C/km} \approx +6.8^\circ\text{C}$).

### 2.4 Operational Runtime & Storage Telemetry (`data/runs.parquet`, 30-Day Window)

| Command | Runs (30d) | Median | p95 | Max | Non-zero exits |
|---|---:|---:|---:|---:|---:|
| `backtest` | 30 | **3.15 h** (11,334 s) | **7.95 h** (28,635 s) | **8.47 h** (30,491 s) | 1 |
| `report` | 22 | **1.48 h** (5,311 s) | **3.69 h** (13,300 s) | **5.27 h** (18,969 s) | 0 |
| `predict` | 740 | 40.2 s | **5.40 min** (324 s) | **41.8 min** (2,511 s) | 0 |
| `build-dataset` | 31 | 74.6 s | 146 s | 26.8 min (1,606 s) | 0 |
| `truth-qc` | 25 | 11.2 s | 19.9 s | 21.5 s | 2 (incl. `2026-12-15 23:00Z`) |
| `ingest-ensembles` | 150 | 8.6 s | 18.3 s | 204 s | 0 |
| `verify-served` | 72 | 6.7 s | 54.8 s | 191 s | 0 |
| `prune-scores` | 22 | 4.1 s | 8.1 s | 8.9 s | 0 |

**Disk usage:**

- `data/`: **7.53 GB** (`2,521` files), dominated by `data/scores/` (**6.34 GB**, 37 files — 7 live hourly score parquets at **770–864 MB each**, `106,131,604` rows in the latest file with repeated `source_set_json`, `feature_set_json`, `quantile_levels_json`, `quantiles_json` strings on every row) and `data/served_forecasts/` (**1.04 GB**, `2,430` JSON files, unbounded append-only).
- `reports/`: **378.9 MB** (`524` files; dozens of `2.8–3.4 MB` historical hourly leaderboards + `6.9 MB` `dashboard.html`).
- `artifacts/`: **103.9 MB** (`2,653` files, including `1,003` files in `artifacts/releases/` and `56.6 MB` in `artifacts/memory/`).

A single daily maintenance cycle now consumes **10–13.5 hours of continuous CPU/disk**, causing hourly `predict` to spike to `12–42` minutes under contention (`2026-12-15 23:45Z`: `740 s`).

---

## 3. Prioritized Defect Analysis (P0 → P2)

### P0 — Active Production Failures

#### P0.1 Undetected Live Provider Corruptions & `provider_qc` / `drift.md` Blind Spots
1. **`weatherapi` (+8 to +12.7 °C) evaded every guard:**
   - **81–100% of `weatherapi`'s corrupted temperature rows survived `provider_qc`** because `mad_k = 5.0` (`config.toml:66`) against a wide cross-source spread (`nbm` at `-3.5 °C` vs `stormglass`/`visual_crossing` at `+2.3 °C`) puts the rejection threshold around `8–10 °C`. Only on `2026-12-12` (`+11.59 °C`) did `provider_qc` reject `98%` of `weatherapi`.
   - **`reports/drift.md` emitted zero consensus alarm for `weatherapi` on `temp_c`**: The consensus test compares only trailing 3 days vs trailing 21 days. Because the break occurred 32 days earlier (`2026-11-14`), both windows absorbed `+8 °C` as the new baseline.
   - **Equal-weight blenders averaged `weatherapi` verbatim**: Dropping `weatherapi` + `nbm` from raw equal-weight on December 2026 `hourly.temp_c` immediately reduces MAE from **`1.63 → 1.21 °C` (-26%)** at `12-24h` and **`1.75 → 1.27 °C` (-28%)** at `24-48h` (and `bias` from `+1.53/+1.62` to `+1.05 °C`).
   - `config.toml:41` only excludes `weatherapi:dew_point_c` and `weatherapi:pop`; `weatherapi:wind_speed_ms` (`r = 0.160–0.174` in `artifacts/alignment.json:355-360`) and `temp_c` remain active.
2. **`stormglass_sg` leaks `3,500` unreduced surface pressures (`863–893 hPa`) into `pressure_sea_hpa`:**
   - Despite the stale comment in `config.toml:44` claiming `stormglass_sg` payment-lapsed on `2026-08-03`, `forecasts_long.parquet` shows `1,158` continuous fetches through `2026-12-15 09:25Z` (`277,920` rows).
   - **`141,414 / 277,920` (50.9%)** of its pressure rows are `< 950 hPa` (unreduced surface pressure at 1,400 m; `r = 0.291`, `std = 24.77 hPa`).
   - **`3,500` rows leak into `hourly_matrix_live.parquet`** (down to `873.55 hPa`) because `DEFAULT_PROVIDER_QC_BOUNDS["pressure_sea_hpa"] = (850.0, 1090.0)` (`config.py:84`) passes 1,400 m station pressure, and **100% (`3,500 / 3,500`)** of leaked rows occur when `n_p_sources == 3 < min_sources = 4` (`config.toml:67`, e.g., leads `> 72h`).
3. **`weatherbit` is a dead zombie source**: Exactly 1 fetch (`2026-03-22`, 48 rows in `forecasts_long`, 38 with truth), yet it permanently injects 11 near-null columns (`fx__weatherbit__*`, `age__weatherbit`, `fxd__weatherbit__*`, `path__weatherbit__*`) into every matrix and blender.
4. **Missing cross-source outlier filters**: `wind_speed_ms`, `wind_gust_ms`, and `pop` have no MAD filter (`config.py:94-103`), and the comment at `config.py:93` inaccurately claims precip is excluded even though `precip_mm` and `precip_sum_mm` are listed on lines 101–102.

#### P0.2 Proper-Scoring-Rule Violation on `pop` (Promoted on MAE, Not Brier Score)
- **Code**: `reports/leaderboard.py:265-266` (DM loss), `L454` (ranking), `L520-529` (reference fallback), `L700` (pooled daily gate), `L970-977` (`_slice_choice`), `reports/mcs.py:142` (`collapsed_loss_matrix`), and `serve/selection.py:680, 1188, 1212-1219` (incumbent retention & live demotion) **all minimize L1 absolute error `|y_pred - y_true|` for every variable including `pop`**.
- `brier` (`reports/leaderboard.py:332`) is strictly a display column; log-loss is not implemented in `metrics/probabilistic.py`. This contradicts [Methods: precipitation](../methods/precipitation.md) (`brier` as the primary score).
- **Mathematical consequence**: For binary $Y \in \{0, 1\}$, MAE is **not** a proper scoring rule for probability — its unique Bayes-optimal point forecast is the **median** $\mathbb{1}\{P(Y=1) \ge 0.5\}$, which equals `0.0` whenever rain probability is under 50%. At a 4–12% base rate, median-returning or binary-output blenders beat genuinely calibrated probability models on MAE.
- **Empirical damage in active release `c540cb031df1cd55`:**
  - **9 of 10 `hourly.pop.*` buckets promote non-PoP-calibrators**: `boa` (`0-1h`), `analog_ensemble` (`1-3h`, `3-6h`, `6-12h`, `24-48h`, `240h+`), `seamless_regression` (`48-96h`), `gbm_quantile` (`96-168h`, `168-240h`); only `12-24h` selects `pop_beta`.
  - **`hourly.pop.1-3h`** (`leaderboard_hourly_live_expanding_ed807fdaf2c3791f.md:848-850`): promoted `analog_ensemble` has `mae = 0.041`, **`brier = 0.041`** (`mae == brier` proves 0/1 binary output!), `bias = -0.032` — rejecting `pop_beta` (`mae = 0.047`, **`brier = 0.024`**, `bias = +0.001`) and `pop_platt` (`mae = 0.047`, **`brier = 0.024`**, `bias = 0.000`) — **71% worse Brier score**. On `2026-12-04 13:45Z` (live storm), `analog_ensemble` logged `live_mae = 0.694, live_bias = -0.694`.
  - **`hourly.pop.0-1h`**: promoted `boa` has `brier = 0.029` vs `pop_platt`/`pop_beta` `brier = 0.023`.
  - **`daily.pop.D5-7`**: promoted `idr_bucket_dcp` has `mae = 0.118, brier = 0.118, bias = -0.117` (essentially constant `0.0`) vs `pop_beta`/`pop_platt` `brier = 0.098`.
- **Registry gap**: `blenders/registry.py:70-72` blocks `emos` and `idr` on `pop`, but does **not** block `idr_bucket`, `idr_bucket_dcp`, `analog_ensemble`, `gbm_quantile`, `conformal_gew`, or `conformal_ewma` — allowing them both to win `pop` via degenerate zero-predictions and to emit meaningless binary quantile grids into the recalibration A/B.

#### P0.3 Supermartingale Violation in `seq_mcs` (`eprocess.py`) + Daily Starvation
- **Hourly false-positive explosion (`reports/eprocess.py:164-201`)**: `EProcessStore._advance_pair` bets via ONS on **every single collapsed `valid_time`** (every hour for `hourly`, every minute for `minutely`):
  $$z_t = \operatorname{clip}\!\left(\frac{L_{\text{ref},t} - L_{\text{cand},t}}{\text{scale}_{t-1}}, -1, 1\right), \qquad \log E_t = \log E_{t-1} + \log(1 + \lambda_t z_t).$$
  Ville's inequality ($P(\sup_t E_t \ge 1/\alpha) \le \alpha$) strictly requires $\mathbb{E}[z_t \mid \mathcal{F}_{t-1}] \le 0$ under $H_0$ (a test supermartingale). Consecutive hourly weather forecast errors have strong positive serial correlation ($\rho_1 > 0.9$) across multi-day synoptic regimes. During a single 3–5 day regime favoring a candidate, ONS cranks up $\lambda_t \to 0.5$ and compounds across 72–120 correlated hours as if they were independent coin flips:

  | Live Hourly Slice (`ed807fdaf2c3791f`) | Candidate vs Reference | Skill | DM $p$ | Bootstrap `mcs` | `seq_mcs` $e$-value | Decision |
  |---|---|---:|---:|---|---:|---|
  | `pressure_sea_hpa.240h+` | `conformal_gew` vs `grounded_eq` | +0.4% | **0.663** | `mcs_not_separated` | **$7.55 \times 10^{16}$** | **Promoted** |
  | `dew_point_c.168-240h` | `anchored_ewma10` vs `best_prov` | +2.1% | **0.566** | `mcs_not_separated` | **$2.58 \times 10^{12}$** | **Promoted** |
  | `pop.0-1h` | `boa` vs `best_prov` | +2.8% | **0.431** | `mcs_not_separated` | **$2.94 \times 10^{4}$** | **Promoted** |
  | `dew_point_c.12-24h` | `ewma_daily10` vs `best_prov` | +2.9% | **0.353** | `mcs_not_separated` | **$2.28 \times 10^{4}$** | **Promoted** |
  | `pressure_sea_hpa.168-240h` | `analog_ensemble` vs `grounded_eq` | +5.8% | **0.352** | `mcs_not_separated` | **$1.11 \times 10^{10}$** | **Promoted** |
  | `humidity_pct.240h+` | `idr_bucket_dcp` vs `best_prov` | +5.2% | **0.114** | `mcs_not_separated` | **$2.15 \times 10^{32}$** | **Promoted** |

  Result: **`seq_mcs` promotes 78 of 80 hourly slices**, disagreeing with block-bootstrap `mcs` on ~30+ slices.
- **Daily promotion starvation (15 of 20 `daily.*` slices hit `seq_e_below_threshold`):**
  1. Only **`t = 32..39` unique test days** remain after `initial_train_days = 90` (`artifacts/eprocess/daily_live.json`).
  2. `entry.scale = max(entry.scale, abs(differential))` (`eprocess.py:197`) is a **non-decaying running maximum** — one single storm outlier (`57.64 mm` on `daily.precip_sum_mm.D5-7`, `9.07 °C` on `daily.temp_max_c.D8-10`) permanently inflates `scale` and crushes all subsequent $z_t$ toward zero.
  3. `"seq_e_below_threshold"` is omitted from `_POOLABLE_REASONS` (`leaderboard.py:650-663`), so D3–10 pooling never rescues it; and `daily_live.json:5` shows **`23` resets** from `code_version` rotations.

#### P0.4 Broken Uncertainty Quantification, Dead `daily = "cqr"`, and Phantom-Rain Daily Bands
1. **Probabilistic quality is invisible to selection**: `crps`, `pinball`, `coverage80/90`, `pit_chi2_p`, and `sharpness` (`leaderboard.py:154-207`) are display-only. Consequently, point-MAE selection routinely promotes collapsed-interval models over well-calibrated `emos`:
   - `hourly.pressure_sea_hpa.48-96h`: promoted `analog_ensemble` (`coverage90 = 41.3%`, `crps = 1.315`) over `emos` (`coverage90 = 95.9%`, `crps = 1.284`).
   - `hourly.pressure_sea_hpa.168-240h`: promoted `analog_ensemble` (`coverage90 = 50.9%`, `crps = 2.329`) over `emos` (`coverage90 = 72.1%`, `crps = 2.169`).
   - `hourly.pressure_sea_hpa.240h+`: promoted `conformal_gew` (`mae = 3.252`, `coverage90 = 57.7%`, `crps = 3.068`) over `emos` (`mae = 3.276` — 0.024 hPa difference! — `coverage90 = 69.4%`, `crps = 2.529`).
   - `hourly.humidity_pct.240h+`: promoted `idr_bucket_dcp` (`coverage90 = 52.1%`, `crps = 13.072`) over `emos` (`coverage90 = 71.3%`, `crps = 12.675`).
   - On `hourly.temp_c` (`ed807fdaf2c3791f`, `0-1h` through `48-96h`), `emos` achieves **`90.1%, 89.8%, 90.7%, 93.5%` 90%-coverage**, whereas `conformal_gew` drops `78.7% → 56.9%` and `idr_bucket_dcp` collapses to **`38.0% → 29.9%`** (`0.96 °C` width).
2. **`daily = "cqr"` in `config.toml:128` is dead code**: `dress_variable` runs *before* `recalibrate_variable` (`serve/predict.py:813-841`), and `serve/recalibration.py:339` skips any row with a non-null `quantiles_source`. Because 15/20 daily slices fall back to point-only references, `ewma_daily*` is point-only, and `daily_path_extreme` abstains on `D3-4` (`daily_heads.py:217-235`, falling back to point-only `grounded_equal_weight`), **100% of served daily temperature and precipitation bands in `forecast.json` are `dressed_bucket`**, never CQR.
3. **Structural flaws in `serve/dressing.py` (`ResidualDresser`):**
   - Collects **all-history, unweighted, uncollapsed** backtest errors `y_true - y_pred` (`dressing.py:124`, `score_pool.py:75-122`), emits only 6 levels `(0.05, 0.1, 0.25, 0.75, 0.9, 0.95)` (**no `q50`**), and adds constant homoscedastic offsets `point + offsets` (`dressing.py:202-208`).
   - **Anatomy of `daily.precip_sum_mm` (`11.9%` inside, `88.1%` below `q05`, `54.13 mm` median width)**:
     1. All 5 buckets fall back to `grounded_equal_weight` (`config.toml:169`), which applies **additive** `AffineGrounding` (not blocked on precip in `registry.py:53-72`).
     2. Orographic storm under-forecasts create a positive mean bias `mean(y - x) ≈ +4.4 mm`, so `grounded_equal_weight` predicts **`4.399 mm` of phantom rain on bone-dry `2026-12-15`** (`forecast.json`, `lead_days = 0`, `pop = 0.09`).
     3. `ResidualDresser` adds historical residuals (`[-3.01, +39.4] mm` mixing dry days and the 166.9 mm Dec 1 storm), emitting **`q05 = 1.389 mm > 0`** and **`q95 = 43.8 mm`**.
     4. `reconcile_daily_rain` (`serve/rainfall.py:230-232, 415-425`) overwrites complete `D1–D3` days to `0.0 mm` and **deletes `quantiles`** on modified rows — leaving only partial `lead_days=0` and `D4+` phantom-rain rows with intervals, where dry truth (`0.0 < q05 = 1.389 mm`) falls below `q05` **88–100% of the time**.
   - **Anatomy of `daily.temp_max_c` (`65.6%` inside, `34.4%` below `q05`, `0.0%` above `q95`)**: In `forecast.json` (`2026-12-15`), `best_provider` outputs **`point = 13.5 °C`** with **`q25 = 13.689 °C` (> point!)** and `[q05, q95] = [12.389, 17.222]`. Summer/fall cold bias (`y_true - y_hat = +1.29 °C`) shifts the entire dressed interval upward by `+1.3 °C` right as December bias flips warm (`+2.1..+3.4 °C`), pushing realized temperatures below `q05` on `34–62%` of cases.
   - **Anatomy of `hourly.wind_speed_ms` (`56.6%` inside, `36.1%` above `q95`, `0.68 m/s` width)**: Calm summer errors (`mean = 0.25 m/s`) dress 3× windier winter storms (`0.74 m/s`) with a fixed homoscedastic band.

#### P0.5 Station Pressure Physics Bug & Permanently Blind `truth-qc`
1. **Spurious `3.24 hPa` diurnal pressure wave (`units.py:74-102`, `truth.py:61-63`):**
   - `sea_level_pressure_expr` plugs **instantaneous `temp_c`** into the hypsometric denominator:
     $$P_{\text{sea}} = P_{\text{abs}} \left(1 - \frac{0.0065 z}{T_{\text{inst}} + 0.0065 z + 273.15}\right)^{-5.257}.$$
   - Unlike WMO sea-level reduction (12-hour mean temperature) or standard-atmosphere altimeter reduction, using $T_{\text{inst}}$ couples surface diurnal heating directly into sea-level pressure. Empirically in `hourly_matrix_live.parquet`, **`corr(t__pressure_sea_hpa__inst - fx__open_meteo__pressure_sea_hpa, t__temp_c__inst) = -0.8529`**, swinging station-minus-Open-Meteo pressure from `-24.54 hPa` (06:00 local) to `-27.78 hPa` (14:00) — a **`3.24 hPa` artificial diurnal wave** on top of the `-25..-28.5 hPa` barometer/elevation offset (`median P_sea = 985.58 hPa`; implied `AbsPress = 838.6 hPa` vs expected `861.9 hPa` at 1,400 m).
   - This explains why `harmonic_grounded_equal_weight` wins `pressure_sea_hpa` (`MAE 1.27 hPa` vs `2.21` for `grounded_equal_weight`): it is fitting the artificial solar-elevation diurnal error created by the station's own reduction formula.
2. **`truth-qc` is permanently starved (`artifacts/truth_qc.json`: `history_days: 30`, `overlap_hours: 44`, `days_used: 2`):**
   - `fetch_nws_neighbors` (`dataset/neighbors.py:56, 195-202, 263-300`) requests `limit = 500` with **zero pagination** (unlike `neighbor_obs.py:138-173`) and **zero local persistence**.
   - On 5-minute ASOS/AWOS METAR stations (KSBD, KRIV, L35: 12 obs/h), 500 observations cover **41.7 hours (< 2 days)** — contradicting the comment at `neighbors.py:22-24`. Even paginated, `api.weather.gov` retains only ~7 days.
   - Because SNHT/Pettitt drift requires $\ge 7$ screened days and `fit_shield_error` requires `_MIN_DAYTIME_ROWS = 100` (`truth_qc.py:34`), **both drift attribution and radiation-shield fitting are permanently dead**, leaving `drift.md`'s common-mode alarms unarbitrated even while `truth_qc.json` reports `-2.85` to `-3.84 °C` station-minus-consensus bias and `correlation_alert: true (0.854)`.

---

### P1 — High-Impact Modeling, Data & Evaluation Flaws

#### P1.1 Specific Mathematical & Implementation Bugs in `blenders/`

| Component | Exact Location | Bug & Measured Impact |
|---|---|---|
| `EwmaBiasGrounding` (`update="daily"`) | `blenders/ewma_grounding.py:158-161` | Decays per **verified day**, not calendar day. Across the 30-day Nov 2026 outage, Oct 30 bias enters Dec 1 at `0.90` weight instead of $0.9^{30} = 0.042$. Also zero hierarchical shrinkage across thin `(bucket, 3h_bin)` cells. |
| Grounding composition | `emos.py:284`, `csgd.py:175`, `idr.py:469`, `conformal.py:328`, `damped.py:119`, `raft.py:58`, `experts.py:191`, `daily_heads.py:271` | **Every downstream distributional & expert head is hardcoded to static `AffineGrounding`**, never `ewma_daily10` — locking all probabilistic heads out of seasonal adaptation. |
| `AnchoredEmpirical` / `Anchored` | `blenders/anchoring.py:67-76, 116-126, 195-198, 302-310`; `reports/leaderboard.py:392, 970` | `_weights_at` tapers strictly to **`0.0` at `24.0 h`** (`71.9 h` for `Anchored`), producing bit-for-bit identical predictions to `ewma_daily10_equal_weight` at `>= 24h`; alphabetical tie-break (`"a" < "e"`) credits `anchored_fitted_ewma_daily10` for all long-lead wins. Also `issue_residuals` lacks lead-0 extrapolation (unlike `minutely.py:86-92`), `AnchoredEmpirical.fit` uses end-of-window EWMA retroactively across train, and `Anchored._search_tau` weights all leads equally (dominated by `12–48h`). |
| `Emos` / `CsgdEmos` / `DailyMarginalEmos` | `blenders/emos.py:72-73, 165, 220`; `csgd.py:95, 133`; `daily_heads.py:128, 155` | When 1 source is available (or all forecast 0), `nanstd = 0 → log(max(0, 1e-3)) = -6.91`, collapsing $\sigma$ precisely when uncertainty is highest. Also `emos` fits one global 4-param model across all leads and mixes `ens__sd` & `provider_sd` into one slope $d$. |
| `Conformal` PID | `blenders/conformal.py:87, 250, 292-302, 332` | Updates per **row**, not per valid day (`_SCALE_WINDOW = 50` spans ~4 hours at `24-48h`!); strictly symmetric intervals (`±radius`, no `q50`); frozen at end of train; `conformal_ewma` wraps cadence-bugged row-update EWMA. Backtest `temp_c` `cov90` falls from `78.7%` (`0-1h`) to `56.9%` (`48-96h`). |
| `IdrBucketDcp` | `blenders/idr.py:112, 202-203, 315-316, 434-439` | Hard-clamped to `[Q_0.02(y_train), Q_0.98(y_train)]` (cannot extrapolate into winter lows: `temp_c` backtest `cov90 = 30–38%`, `daily.temp_max_c.D5-7` bias `+4.07 °C`); fits `_base` on calibration rows and splits by row count without `truth_known_at` gap. |
| `GbmStacker` / `GbmQuantile` | `blenders/gbm.py:85, 302-406` | `gbm` & `gbm_quantile` predict raw level `y` (cannot extrapolate into winter: `hourly.temp_c` `24-48h` MAE `2.44 °C` vs `1.22`, `daily.temp_max_c.D5-7` bias `+3.80 °C`); `gbm_quantile` retains `valid_month` (dropped in `gbm_residual`); `gbm.py:85` feature allowlist omits `"path__"`; no `gbm_residual_quantile`, no recency weights. |
| `HarmonicGrounding` | `blenders/harmonic_grounding.py:40-117` | Thin source in a populated bucket returns `np.zeros` (raw ungrounded!) instead of `global_state` (lines `103-104`); annual/semiannual harmonics on <1 yr archive exploded to **`5.04 °C` MAE in Sep** and **`3.75 °C` in Dec**. |
| `SeamlessRegression` | `blenders/seamless.py:101, 139` | Ridge penalty `_RIDGE * np.eye(columns)` (`λ = 10`) penalizes the trailing intercept column. |
| Ungrounded combiners | `blenders/trimmed.py`, `cluster.py:59`, `invcov.py:116-117` | Operate on raw ungrounded `x.values` (dead on pressure/wind/biased temp); `inverse_covariance` requires complete cases across all sources (`n = 40` at `0-1h` `pop`). |

#### P1.2 Registry Bloat: 51 Registered Blenders (+ 9 Minutely) vs ~13 Orthogonal Axes
`docs/theory.md:293` is stale at "40 methods / 10 quantile emitters"; the live registry has **51 blenders** (48 without LightGBM, 11 native quantile emitters). Roughly **18–20 entries are redundant, cadence-bugged, or structurally dominated**:

- **7 anchored long-lead duplicates** (`anchored_fitted_*` past 24h, `anchored_*` past 72h).
- **4 cadence-bugged row-update EWMA variants** (`ewma_grounded_equal_weight`, `ewma_inverse_mae`, `anchored_fitted_ewma`, `conformal_ewma` — half-life collapses to ~3.6 hours at `96-168h`).
- **3 ungrounded combiners** (`trimmed_mean`, `cluster_equal_weight`, `inverse_covariance`).
- **6+ superseded/control variants** (`idr`, `idr_bucket`, raw `gbm`, `affine_equal_weight`, `grounded_median_equal_weight`, duplicate `inverse_mse`/`inverse_mae`).

This bloats backtest time, inflates BH/e-BH family sizes, weakens MCS power, and creates alphabetical tie-break artifacts.

#### P1.3 Feature Utilization Audit Across All 51 Blenders

| Feature Class (in `matrix.py:1077-1097`) | Consumed By | Count / 51 | Live Coverage & Audit Gap |
|---|---|---:|---|
| `ens__*__sd` | `emos`, `csgd_emos`, `daily_marginal_emos`, `gbm*` | **6 / 51** | `99.5–100%` since Sep 2026, positive spread-skill (`r = 0.184` at `12-24h` & `48-96h`, `mean_ens_sd ≈ mean_abs_err`); ignored by `conformal*`, `idr*`, `analog_ensemble`, `ewma*`, `experts`. |
| `ens__*__mean` | `ens_grounded_equal_weight` (daily Tmax/Tmin `>=96h` only), `gbm*` | **4 / 51** | **Completely unused for hourly variables** outside `gbm*` — 177 ML+physics members (WeatherNext 2, AIFS-ENS, AIGEFS, GEFS) sit idle. |
| `ens__*__p10/p25/p50/p75/p90` | `gbm`, `gbm_quantile`, `gbm_residual` ONLY | **3 / 51** | **Zero** distributional heads (`emos`, `idr*`, `conformal*`, `csgd_emos`) read ensemble percentiles! |
| `ens__*__pexc` | `ens_exceedance_pop`, `ens_exceedance_platt`, `gbm*` | **5 / 51** | Only `9.8%` live coverage (started `2026-12-01`); unused by `csgd_emos`, `pop_platt`, `pop_beta`. |
| `nbr__*` | `gbm*` ONLY (+ disabled `serve/surrogate.py`) | **3 / 51** | **`0` columns in live matrices** (`[neighbors]` unconfigured in `config.toml` despite Nov outage). |
| `age__*` | `gbm*` ONLY | **3 / 51** | **48 / 51 blenders ignore forecast age** across 0–12h polling staleness. |
| `solar_elevation_deg` | `harmonic_grounded`, `conformal_*` (binary `>0`), `gbm*` | **6 / 51** | Ignored by `emos`, `ewma*`, `idr*`, `anchoring`. |
| `path__*` | `daily_marginal_emos`, `daily_path_extreme` ONLY | **2 / 51** | Omitted from `gbm.py:85`; **`path__nbm__max/min` is `0.0%`** (see P1.4). |
| `ewagg__*` | `gbm*` ONLY | **3 / 51** | Un-gated on D0 partial days (see P1.4). |

#### P1.4 Data Pipeline, Ensemble & Alignment Defects
1. **`daily_matrix` feature bugs (`dataset/matrix.py:552-593`):**
   - **`path__nbm__max/min` is `0 / 28,842 (0.0%)`**: `matrix.py:583-588` requires `>= 0.8 * 24` timestamps/day, which 3-hourly NBM (max 8 timestamps/day) can never pass. Similarly `met_norway` drops out past 64h when its step widens to 6h (`17.5%` coverage).
   - **`ewagg__*` is NOT coverage-gated on partial days**: **79.6% (`2,087 / 2,622`)** of `lead_days == 0` rows (`min_cov = 0.04` = 1 hour) emit truncated remaining-day highs/lows/sums. `ewagg__coverage_frac` only checks `ew_temp`, ignoring missing `ew_pop`/`ew_precip`.
2. **Ensemble ingestion gaps (`dataset/ensembles.py:427-432, 610-617`):**
   - Backfilled ensemble vintages join only **`1.97%` (`651 / 32,976`)** of pre-live hourly matrix rows because each stamped `fetched_at` contains only 7 single hours (`+24h..+168h`).
   - `ensembles.parquet` has **36 live poll gaps `> 12h`** (`p95 = 23h`, `max = 52h` on `ncep_gefs025`) causing full `ens__*` dropout under `max_forecast_age_hours = 12.0`, retains `160,722` past rows (`valid_time < fetched_at`), and `_ensemble_daily_extremes` (`matrix.py:446-493`) takes max/min of the hourly ensemble mean rather than mean of member extremes (attenuating extremes via Jensen's inequality).
3. **`alignment.py` distortions (`dataset/alignment.py:42-106`):**
   - Pools all leads (`0–360h`) using scale-invariant Pearson `r` with zero tie margin (`r_inst >= r_mean`), giving `visual_crossing` (`305,820` rows, `36%` of votes) **13–16× the vote weight** of `meteosource`/`nbm`. On `dew_point_c`, long-lead `visual_crossing` (`r_inst = 0.6168` vs `r_mean = 0.6157`) outvotes short-lead `mean` preference (`24-48h`: `mean` 112,903 vs `inst` 29,970).
   - Ignores the **31.1% truth loss** (`1,130 / 3,634` hours) incurred by choosing `mean` semantics.
4. **Shipped domain fixes sitting unconfigured**: [Orographic precipitation prior](orographic-prior-2026-11-30.md) measured a stable **`1.241×`** orographic factor (90% CI `[1.159, 1.343]`, 190 wet days), yet `[precipitation.orographic_prior]` is not enabled in `config.toml`.
5. **Physical & horizon incoherence in live `forecast.json`:**
   - `hr[0]` emits `precip_mm = 0.117 mm` (`affine_equal_weight`) with `pop = 0.009`.
   - `hr[12]` emits `T = 4.439 °C, Td = -11.015 °C, RH = 39.836%` — Magnus inversion gives `RH = 31.7%` (8.1% inconsistent).
   - Bucket-boundary cliff jumps: `wind_speed_ms` drops `0.739 → 0.279 m/s` (`2.6×` drop from `hr[0]` `damped_grounded_equal_weight` to `hr[1]` `idr_bucket_dcp`); `pressure_sea_hpa` jumps `991.97 → 993.50 hPa` (`+1.53 hPa` in 1 hour from `persistence` to `anchored_fitted_ewma_daily10`).

#### P1.5 Multiplicity, Dependence & Train/Serve Skew
1. **No multiplicity control in serving gates**: `bh_adjusted` (`leaderboard.py:1168-1188`), `ebh_adjusted` (`L1191-1252`), and `winner_curse_adjusted` (`reports/winner_curse.py`) are report-only diagnostics. `_slice_choice` mines ~50 candidates for argmin MAE and tests only that winner against 2–3 references at unadjusted $\alpha = 0.1$; `mcs` restricts its matrix to `(candidate, *refs)` (`leaderboard.py:863-876`) rather than all eligible methods. Incumbent retention (`should_retain_incumbent`) is disabled when the incumbent is a reference.
2. **Long-lead autocorrelation & pseudo-replication**:
   - DM caps Bartlett HAC lag at **`47` hours** even for 10-day leads (`leaderboard.py:210-289`).
   - MCS circular block length is $n^{1/3} \approx 11\text{ hours}$ (`mcs.py:70`) — less than half a diurnal cycle.
   - Raw `mae` and `aggregate_leaderboard` (`leaderboard.py:478`) weight by raw `(issue_time, valid_time)` rows, giving unserved `240h+` (`125k` rows) **~90:1 weight** over `0-1h` (`1.4k` rows).
3. **Train/serve skew & dead configuration knobs**:
   - Six post-blend serving passes (`dress_variable`, `recalibrate_variable`, `_cohere_hourly`/`_cohere_daily`, wet-day rainfall guard, rain reconciliation, abstention fallbacks) **never run in `backtest/engine.py`**.
   - `rolling_window_days = 180` (`config.toml:111`) is dead (`cli.py:351` defaults to `expanding`, and `backtest/minutely.py:433` omits the rolling lower bound even when requested).
   - `training_cutoff` (`serve/score_scan.py:348-353`) is display-only metadata; `serve/predict.py:1713-1836` refits fresh on the entire expanding archive every hour while `ResidualDresser` stays frozen on the last backtest's expanding pool.
   - **Minutely skew (`backtest/minutely.py:444-451` vs `serve/predict.py:1572-1641`)**: Backtest fits minutely paths atop `GroundedEqualWeight` and promoted `minutely_persistence` (`0-5m`) / `minutely_ramp` (`5-60m`), yet serving skips minutely plans whenever the hourly winner starts with `anchored_` and serves `anchored_hourly_blend` — producing **`+0.35 °C` bias at `0-5m`** on `minutely.temp_c`!
   - **Unserved horizon waste**: Hourly serving truncates at `96h` (`serve/predict.py:128`), yet **`51.7%` of `hourly_matrix_live.parquet`** (`30.9%` is `visual_crossing` `240h+` alone) and >50% of 864 MB score files & 8.5h backtest runtime evaluate unserved `96–360h` slices.

---

### P2 — Data Edge Cases & Architectural / Maintenance Debt

1. **`rain_counter` (`eventrain`) gap vulnerabilities (`dataset/truth.py:38, 73-120, 237-238`)**:
   - Any increment spanning a `> 10 min` gap is dropped (`1.27 mm` lost in the live archive), yet the hour still passes `precip_cov >= 0.8` (which allows 12 missing minutes) as valid `0.0 mm` rather than null.
   - If `eventrain` resets during an outage and accumulates $\ge 0.5 \times \text{prev}$ before logging resumes, `_reset` evaluates `False` and **silently zeroes all rain up to `prev`**. Switching to a monotonic cumulative counter (`totalrain`/`yearlyrain`) eliminates heuristic event-reset ambiguity.
2. **Codebase ROI Inversion (27% Core Forecasting vs. 73% Operational Scaffolding)**:
   Across **58,251 LOC** (`src/` + `scripts/` + `docs/launchd/`):
   - **Core forecasting (`27.0%` / `15,725` LOC)**: `blenders/` (`6,137`), `dataset/` (`5,443`), `backtest/` (`3,821`), `metrics/` (`324`).
   - **Operational, serving, reporting, shadow & wrapper scaffolding (`73.0%` / `42,526` LOC)**:
     - **~`4,725` LOC** for an **expired, never-enrolled** Nov 2 – Dec 14 temperature shadow rollout (`docs/launchd/shadow_supervisor.py` `1,967` LOC implementing bespoke POSIX "protocol 5" process-group guardianship + `scripts/temperature_shadow.py` `1,602` + `shadow_evidence.py` `578` + `shadow_artifacts.py` `387` + `shadow_candidate_v1.py` `183`) — **25× larger than the 183-LOC challenger model** and inactive (`docs/shadow-rollout.md:113`).
     - **~`3,000+` LOC** of `prune-scores` audit-of-audits accounting (`retention_audit.py` `908`, `retention_status.py` `862`, `cleanup_status.py` `189`, `status.py` `453`, `verification_text.py`, `diagnostic_*.py`, `run_health.py`, `health_policy.py`), while `data/scores/` still holds `6.34 GB`.
     - Monolithic `cli.py` (`2,906` LOC / `105 KB`), `config.py` (`1,444` LOC), `daily_read.py` (`1,385` LOC), `reports/` (`8,411` LOC), `dashboard/` (`6,074` LOC), `serve/` (`7,896` LOC), and 200-word dense contract paragraphs stuffed into `README.md:81-99` table cells.
   - `report` re-scans and re-bootstraps **all 29 retained score files** every night (`1.5–5.3` hours) instead of caching immutable per-`evaluation_id` summaries.
   - `semgrep/artifact-pointer-paths.yml` hardcodes variable name `^raw_pointer$` (brittle), while domain invariants (no additive grounding on precip, Brier on PoP) lack static checks.

---

## 4. Prioritized Roadmap Toward a Robust, Accurate & Precise System

Sequenced by highest accuracy, calibration, and reliability payoff per unit of complexity:

### Phase 1 — Stop the Active Bleeding (Data, QC & Config Hygiene)
1. **Quarantine broken providers & harden `provider_qc` / `drift.md`:**
   - Exclude `weatherapi:temp_c`, `weatherapi:temp_max_c`, `weatherapi:temp_min_c` (or drop `weatherapi` entirely), exclude `stormglass_sg:pressure_sea_hpa`, and filter dead `weatherbit`.
   - Tighten `provider_qc` bounds for `pressure_sea_hpa` to `[940, 1060]` hPa (blocking 1,400 m surface pressures regardless of `n_p_sources`) and lower cross-source MAD `min_sources` to `3` (or check against an anchor subset).
   - Fix `drift.md` consensus detection to compare against a long-term / anchored reference baseline (not just 3d vs 21d) and wire persistent multi-sigma consensus breaks to automatic per-source down-weighting/quarantine.
2. **Fix `truth-qc` persistence & pagination**: Paginate NWS METAR queries and persist observations to a local parquet store (sharing infrastructure with `neighbor_obs_v2.parquet`) so SNHT drift attribution and radiation-shield checks have full 30-day overlap.
3. **Fix `sea_level_pressure_expr`**: Replace instantaneous `temp_c` in `units.py:74-102` with WMO 12-hour mean temperature (or standard-atmosphere altimeter reduction) to remove the `-0.853` / `3.24 hPa` artificial diurnal wave.
4. **Enable shipped site features in `config.toml`**: Turn on `[precipitation.orographic_prior]` (`scale = 1.24`, `effective_from = 2026-12-01`) and configure `[neighbors]` (`ingest-neighbors`) so `nbr__*` features and outage surrogates protect against future receiver hangs.
   - _Erratum (2026-12-16):_ the key is `effective_at`, a timezone-aware timestamp: `effective_at = 2026-12-01T00:00:00-08:00`. `effective_from` is not a key, so the table above leaves `effective_at` missing and every job stops with a `ConfigError` ([configuration](../reference/configuration.md)).
5. **Fix `daily_matrix` & `rain_counter` bugs**: Normalize `path__*` coverage by each provider's native step cadence (unblocking `path__nbm__*`), gate `ewagg__*` on `coverage_frac >= 0.8`, null hours with dropped `> 10 min` rain-gap increments, and consider `totalrain` instead of `eventrain`.

### Phase 2 — Repair Scoring, Selection & Promotion Integrity
1. **Proper scoring rules per variable class:**
   - Score, rank, test (DM/MCS/sequential), retain, and live-gate **`pop` strictly on Brier score** (and report log-loss + reliability). Block non-probability/median blenders (`idr_bucket*`, `analog_ensemble`, `gbm_quantile`, `conformal_*`) from `pop` in `blenders/registry.py`.
   - For **continuous banded variables**, promote on **CRPS (or pinball loss) with an explicit `coverage90` calibration guard** — never let a 0.02-unit point-MAE win promote a 41–58% coverage model over a calibrated 90% model.
2. **Block additive grounding on non-negative skewed precipitation**: Exclude `grounded_equal_weight`, `ewma_*`, `harmonic_*`, `damped_*`, and `affine_*` from `precip_mm` / `precip_sum_mm`, and replace `[promotion.references]` for `precip_sum_mm` with multiplicative/orographic or zero-inflated references (`orographic_equal_weight`, `csgd_emos`, `precip_sparse_shrink`) so dry days remain `0.0 mm`.
3. **Fix `seq_mcs`, `mcs`, and DM statistical validity:**
   - **Never run hourly/minutely ONS betting e-processes on 1-hour correlated residuals.** Aggregate losses to non-overlapping blocks of length $\ge \max(24\text{h}, \text{lead})$ (or use HAC-studentized/block-valid sequential tests) and replace the permanent running-max `entry.scale` (`eprocess.py:197`) with a causal rolling/winsorized scale so a single storm cannot permanently kill daily e-processes.
   - Lift DM's `47h` Bartlett HAC lag cap to match `lead_hours`, raise MCS block length to $\ge \max(24\text{h}, \text{lead})$, and run MCS over **all eligible candidates** (enforcing multiplicity control in the actual serving gate, not just report diagnostics).
   - Exclude `anchored_*` from buckets `>= 24h` (and `Anchored` from `>= 72h`) and break exact ties in favor of the simpler base model.

### Phase 3 — Rebuild Uncertainty Quantification & Adaptive Probabilistic Models
1. **Fix `ResidualDresser` (`serve/dressing.py`) & `reconcile_daily_rain`:**
   - Collapse backtest residuals per `valid_time`, apply **recency weighting** (30–45 day exponential decay or rolling window) so summer residuals never dress winter serves, emit `q50`, and use **multiplicative / log-space / zero-inflated dressing** for wind and precipitation.
   - Preserve or propagate calibrated quantiles through `reconcile_daily_rain` rather than deleting them.
2. **Fix and unify adaptive grounding (`ewma_daily10`) as the shared base:**
   - Fix `EwmaBiasGrounding._fit_daily` to decay by **calendar days** (`(1 - w) ** delta_days`) with hierarchical shrinkage across thin `(bucket, 3h_bin)` cells.
   - Wire `emos`, `conformal`, `idr_residual`, `damped`, and `experts` onto `ewma_daily10` rather than static `AffineGrounding`.
3. **Upgrade the native probabilistic heads to exploit `ens__*` and extrapolate cleanly:**
   - **Fix `emos`**: Handle 1-source/zero-spread via an indicator + baseline variance instead of `log(1e-3) = -6.91`, stratify by lead (or fit lead-as-covariate tsEMOS), shrink/fix slope $b$, and consume `ens__*__sd` + `ens__*__p10..p90` directly (and enable `ens__*__mean` on hourly variables).
   - **Build `gbm_residual_quantile`**: Predict quantiles of $y - \bar{x}$ (dropping `valid_month`, adding `path__*` and recency sample weights) so nonlinear tree stacking extrapolates across seasons using `ens__*`, `nbr__*`, `age__*`, and `solar_elevation_deg`.
   - **Fix `conformal` PID**: Update per **valid day** with **asymmetric signed scores** instead of symmetric row-cadence updates.
   - **Move `idr_bucket_dcp` to residual space** (`y - ewma_base`) and fix its calibration split leakage (`truth_known_at` gap + separate base fit).
4. **Close train/serve skew & add physical coherence:**
   - Evaluate dressed/recalibrated bands, coherence clipping (including Magnus T/Td/RH coherence and serve-time PoP↔precip coherence), and smooth cross-bucket transitions inside the backtest harness.
   - Resolve the minutely `anchored_hourly_blend` vs promoted minutely plan mismatch (fixing the `+0.35 °C` `0-5m` bias), and enforce `rolling_window_days` consistently across `backtest/engine.py`, `backtest/minutely.py:433`, `serve/predict.py`, and `serve/dressing.py`.

### Phase 4 — Slash Runtime & Operational Complexity (10–13h → <30 min)
1. **Prune the 51-method registry to ~18–20 genuinely orthogonal, bug-free candidates.**
2. **Stop backtesting unserved `96–360h` hourly slices** (immediately cutting hourly matrix/score size and backtest compute by **~52%**, and eliminating `visual_crossing`'s 90:1 vote distortion in `alignment.py` and `aggregate_leaderboard`).
3. **Normalize score parquet schemas & cache immutable report summaries**: Move repeated `source_set_json` / `feature_set_json` strings out of 106M-row score tables into per-evaluation metadata (or dictionary encoding — ~3–5× smaller files), and stop `report` from re-computing MCS/winner-curse bootstraps over all 29 retained score files every night.
4. **Fix `alignment.py`**: Restrict to served `<= 96h` leads, score on MAE alongside `r`, and account for the 31% truth coverage cost of `mean` vs `inst`.
5. **Retire/simplify low-ROI operational scaffolding**: Archive or remove the expired 4,725-LOC shadow supervision stack if no new enrollment is planned, split monolithic `cli.py`, add bounded retention for `data/served_forecasts/` and `reports/`, and trim the `README.md` command table back to readable summaries.
