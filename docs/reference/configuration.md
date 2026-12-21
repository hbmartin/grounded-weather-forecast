# Configuration reference

Every key in `config.toml`, its type, default, validation rule, and effect.

Configuration is loaded by `config.py` into **frozen dataclasses** with explicit
validation — an unknown value fails at load with a `ConfigError` naming the key,
not at 3 a.m. inside a blender. Start from `config.example.toml`.

`--config PATH` selects the file; the default is `config.toml` in the working
directory.

!!! tip "Only `[station]` and `[forecasts]` are mandatory"
    Every other section has working defaults. A first config is about twelve
    lines — see [Getting started](../getting-started.md).

---

## Environment variables

In `config.toml`, a value of the form `"$VARNAME"` in
`[truth_qc] synoptic_token` is read from the environment at use time.

```toml
[truth_qc]
synoptic_token = "$SYNOPTIC_TOKEN"
```

No other setting consults the environment. Everything else is in the file, which
is what makes the `config_fingerprint` a complete description of how a run was
configured. The fingerprint deliberately leaves out `[promotion]`, `[reports]
dir`, `[artifacts] dir`, `[dashboard.interval_expectations]` and
`[reports.publication]`. They decide where evidence goes and how it is judged,
not what a score row contains, so changing them keeps existing evaluations and
approvals valid
([ADR 0007](../adr/0007-evidence-identity-is-the-evaluation-import-closure.md)).

---

## `[station]` — where truth comes from

| Key | Type | Default | Meaning |
|---|---|---|---|
| `db_path` | path | *required* | the `ambientweather2sqlite` SQLite file |
| `timezone` | IANA name | `UTC` | defines the **local day** for daily products and DST handling |
| `latitude` | float | *required* | decimal degrees, north positive |
| `longitude` | float | *required* | decimal degrees, east positive |
| `elevation_m` | float | *required* | metres; used for pressure reduction (about 11 hPa per 100 m) and neighbour lapse adjustment. Changing it moves the whole pressure truth series, so it needs a dataset rebuild and fresh backtests, and `[truth_qc] elevation_band_m` is measured from it |
| `immutable` | bool | `false` | open the DB with `?immutable=1` |

!!! warning "`immutable` must be `false` for a live database"
    `immutable = true` is only safe for a static snapshot file. A live WAL
    database opened immutable will return stale or inconsistent reads. The
    default is the safe one.

### `[station.columns]` — DB column → canonical channel

Maps your station's column names onto the channels the pipeline understands.
Defaults cover a standard AmbientWeather unit:

```toml
[station.columns]
outTemp = "temp"
outHumi = "humidity"
avgwind = "wind_speed"
gustspeed = "wind_gust"
eventrain = "rain_counter"
AbsPress = "pressure_station"
```

Canonical channels: `temp`, `humidity`, `wind_speed`, `wind_gust`,
`rain_counter`, `pressure_station`.

### `[station.units]` — channel → source unit

```toml
[station.units]
temp = "degF"
humidity = "pct"
wind_speed = "mph"
wind_gust = "mph"
rain_counter = "inch"
pressure_station = "inHg"
```

Accepted units: `degF`, `degC`, `pct`, `mph`, `ms`, `inch`, `mm`, `inHg`, `hpa`.
Everything is normalized to metric on ingest.

!!! note "`rain_counter` must be the *event* counter"
    The pipeline expects a monotone counter that resets between events, and
    computes reset-aware increments from it. A field that already reports hourly
    accumulation is a different quantity — see
    [Methods: precipitation §2](../methods/precipitation.md#2-truth-side-accumulation).

Run `grounded-weather-forecast qc` after editing either table. A wrong mapping
shows up immediately as a channel that is 100% null.

---

## `[forecasts]` — where the providers' opinions come from

| Key | Type | Default | Meaning |
|---|---|---|---|
| `db_path` | path | *required* | the `omni-weather-forecast-apis` archive |
| `immutable` | bool | `false` | as above — keep `false` while the collector writes |
| `sources` | list of str | `[]` | allowlist of source slugs; empty means every source discovered |
| `max_forecast_age_hours` | float > 0 | `12.0` | staleness cap: a source older than this is unavailable at that snapshot |
| `exclude` | list of `"source:variable"` | `[]` | null one variable of one source without excluding the source |

`max_forecast_age_hours` materially determines which sources count as available
for 6-hourly providers, and therefore what the blend is actually averaging.
Raising it admits staler forecasts; lowering it thins coverage. Check its effect
against the correlation report rather than guessing.

### `[forecasts.max_lead_hours]`

Per-source lead cap in hours. Rows beyond the cap are dropped at matrix build,
trimming a provider's degraded horizon tail.

```toml
[forecasts.max_lead_hours]
stormglass_sg = 120
```

---

## `[dataset]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `dir` | path | `data` | where parquet outputs go |
| `min_hour_coverage` | fraction in $[0,1]$ | `0.8` | minute coverage required for an interval-mean hourly truth |
| `min_day_coverage` | fraction in $[0,1]$ | `0.8` | minute coverage required for a daily truth, against the day's *actual* length |
| `pop_threshold_mm` | float > 0 | `0.254` | the "measurable precipitation" threshold defining PoP — 0.01 inch |
| `precip_reset_fraction` | fraction | `0.5` | a counter drop below this fraction of the prior value is a genuine reset; a smaller dip is noise |

`pop_threshold_mm` changes what every PoP number in the system asserts. It is a
convention, not a constant of nature.

---

## `[qc]` — station quality control

Metric units throughout. Defaults exist for every standard channel; override
per channel.

```toml
[qc.bounds]
temp = [-40.0, 55.0]

[qc.max_step]
temp = 5.0

[qc.flatline_minutes]
temp = 180
```

| Sub-table | Type | Meaning |
|---|---|---|
| `bounds` | `[low, high]` | outside → `OUT_OF_BOUNDS` |
| `max_step` | float > 0 | per-minute rate limit for the two-sided spike rule; scales with the actual sample gap |
| `flatline_minutes` | int > 0 | run of bit-identical values that counts as a stuck sensor |

Flagged samples become `NULL`, never corrected. See
[Methods: truth and QC §1](../methods/truth-qc.md#1-station-quality-control).

---

## `[provider_qc]` — plausibility QC on forecast values

Applied *before* grounding, so a single bad provider value cannot poison the fit.
Truth is never consulted here, so it introduces no leakage.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `enabled` | bool | `true` | master switch |
| `mad_k` | float > 0 | `5.0` | scaled-MAD multiple for the cross-source outlier test |
| `min_sources` | int > 0 | `4` | providers required before the cross-source test runs at all |
| `bounds` | table of `[low, high]` | per-variable defaults | absolute physical bounds |
| `cross_source_variables` | list of str | temp/dew/humidity/pressure/precip | which variables get the outlier test |
| `min_deviation` | table of float | per-variable defaults | absolute deviation floor |

A value is nulled only when it exceeds **both** `mad_k` scaled MADs **and** the
`min_deviation` floor.

!!! danger "Never add a variable to `cross_source_variables` without a `min_deviation`"
    On a dry day the cross-source median and MAD are both zero, so
    `mad_k × MAD` is zero and the MAD test alone flags *any* lone nonzero value.
    Without a floor, a variable added here will null all light precipitation.
    Always set both together. See
    [Methods: precipitation §4](../methods/precipitation.md#4-cross-source-qc-guards).

Gusts and PoP are deliberately excluded from the cross-source pass: a gust
disagreeing with its peers is often correct, and that is the point of a gust
field.

---

## `[maintenance]` — standalone daily wrapper only

| Key | Type | Default | Meaning |
|---|---|---|---|
| `synthetic_backtest` | `auto` \| `required` \| `off` | `auto` | UTC Sunday synthetic evaluation: auto runs when both hourly/daily matrices exist, skips when both are absent, and fails on partial inputs; required fails on any absence; off skips |

The daily wrapper validates this setting after acquiring the job lock and before
checking its success stamp. It uses the package's `[dataset].dir` parser, resolving
relative paths against the project. In `auto` mode, both matrix entries must be
absent in an accessible dataset directory to skip; broken links, missing storage,
read faults and corrupt matrices remain failures. Live-only restore ignores this
scheduling setting. This setting
does not enter the scientific configuration fingerprint or affect core CLI
`maintain` scheduling. The wrapper must run with the matching package version
that supplies the exit-status protocol.

## `[backfill.open_meteo]` / `[backfill.dynamical]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `models` | list of str | per provider | models to fetch |
| `start_date` | date | — | first date to backfill |
| `publication_lag_hours` | float > 0 | `6.0` | **`dynamical` only** — `fetched_at = init + lag` |
| `max_lead_hours` | float > 0 | `48.0` | **`dynamical` only** — cap on backfilled lead |

`publication_lag_hours` is a leakage control, not a performance knob. A model
cycle initialized at 00Z is not *published* until hours later; pretending it was
visible at init would inflate short-lead skill with information nobody had.

---

## `[ensembles]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `models` | list of str | — | Open-Meteo ensemble models to poll; empty disables ingestion |
| `variables` | list of str | `temp_c`, `dew_point_c`, `wind_speed_ms`, `wind_gust_ms`, `pressure_sea_hpa`, `precip_mm` | which variables to reduce |

Open-Meteo keeps only the latest run's members, so run `ingest-ensembles` at
least once per model cycle or the members are gone. `build-dataset` must run
after each ingest before the `ens__*` features are visible to backtests and
serving.

Member exceedance uses the threshold stored at ingestion. After changing
`pop_threshold_mm`, eligible exceedance features accumulate through new polls.
Daily member totals also carry the timezone used to define each day.

---

## `[neighbors]` — neighbour-station features

| Key | Type | Default | Meaning |
|---|---|---|---|
| `stations` | list of str | `[]` | api.weather.gov station ids whose reports become `nbr__{station}__*` features; empty disables ingestion and the features |
| `max_age_minutes` | float > 0 | `90.0` | a report older than this at the issue instant is nulled, age included |
| `serve_surrogate` | bool | `false` | let serving stand a calibrated neighbour in for a silent station ([ADR 0006](../adr/0006-neighbour-observations-are-features-not-truth.md)) |

```toml
[neighbors]
stations = ["E9934", "F0025", "HHPC1"]
```

Reports reach the API 10–25 minutes after observation and `ingest-neighbors`
polls every 30 minutes, so typical ages run 15–70 minutes; 90 keeps one
missed poll usable. Every configured station gets its columns even without
data, so adding or removing a station changes the feature signature (and
invalidates releases) but a quiet neighbour does not.

The receipt-timed store is `neighbor_obs_v2.parquet`. On upgrade, retain the
original `neighbor_obs.parquet` as an archive and start collecting v2 receipts.
Backtests and surrogate calibration use the new store.

!!! warning "`serve_surrogate` is off by default, deliberately"
    The stand-in fills the station's issue-time reading, which anchoring and
    persistence trust. Enable it only after `scripts/evaluate_surrogate.py`
    shows a 0–6 h gain over two to three weeks of overlap. Changing it changes
    the config fingerprint, so time it with another deploy.

---

## `[precipitation.orographic_prior]`

This optional table enables `orographic_equal_weight` for the configured
station. The provider mean is the rain-amount fallback before the effective
time and when the table is absent.

| Key | Type | Meaning |
|---|---|---|
| `scale` | finite float in `[0.5, 2.5]` | measured station-specific ratio of observed to forecast precipitation |
| `effective_at` | timezone-aware TOML datetime or ISO 8601 string | earliest forecast issuance or backtest fold origin that can use the prior |

Use the date the supporting analysis was available. The
[Crestline study](../research/orographic-prior-2026-11-30.md) supports the
example configuration for that site. Adding or changing a prior requires
fresh backtests and compatible approvals.

---

## `[backtest]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `initial_train_days` | int > 0 | `90` | archive span required before the first fold origin |
| `step_days` | int > 0 | `7` | spacing between rolling origins |
| `rolling_window_days` | int > 0 | `180` | training window length when `--window rolling` |
| `max_scored_lead_hours` | int ≥ 96 | `96` | hourly test rows at or beyond this lead are not scored |

The issue-time span must exceed `initial_train_days` before the first test
origin, more than 90 days by default, and usable training/test data must exist.
`step_days` sets spacing between origins; the first test interval may be partial.
Valid short history or expected future test truth returns 3 (pending). Truth
maturity uses the hash-validated manifest's `truth_snapshot_at`, captured at the
observation read, rather than publication `created_at` or backtest wall time.
Neither field changes scientific configuration or dataset content fingerprints.
A missing/malformed maturity cutoff cannot block positive scoring but cannot
justify future-truth pending status. Legacy manifests remain scoreable.

`max_scored_lead_hours` defaults to the served hourly horizon
(`leads.py::HOURLY_HORIZON_HOURS`, 96), so the `96-168h`, `168-240h` and `240h+`
buckets get no scores, boards or selections. Only test rows are capped. Training
rows, fold origins and the daily aggregates built from hourly paths are
unchanged, so the scores on leads below the cap equal an uncapped run's. Raise
it, for example to `1000`, to score every hourly lead for research. A value
below 96 is refused: serving selects per lead bucket up to 96 h, so a 72 h cap
would elect the `48-96h` bucket from leads 48–71 only, and a 48 h cap would
leave that bucket without evidence.

---

## `[predict]`

| Key | Type | Default | Meaning |
|---|---|---|---|
| `selection` | str | `skill_per_slice` | how methods are chosen per slice |
| `history_path` | path | `data/predict_history.parquet` | where served forecasts are appended for self-verification |
| `minutely_tau_hours` | float > 0 | `3.0` | anchor decay for the minutely **fallback** path |
| `quantile_recalibration` | str or per-product table | `none` | one of `none`, `pit`, `cqr` |

`history_path` is what self-verification reads. Point it somewhere durable —
losing it loses the only measurement of serving-path drift.

`minutely_tau_hours` applies **only when no minutely evidence exists**. Once a
minutely leaderboard has promoted constructions, serving uses those per
(variable, bucket) and this value is inert. See
[Methods: combination §8](../methods/combination.md#8-minutely-path-constructions).

`quantile_recalibration` may be a single string or a per-product table:

```toml
[predict.quantile_recalibration]
hourly = "none"
daily = "cqr"
minutely = "none"
```

### `[predict.methods]` — per-slice pins

```toml
[predict.methods]
"hourly.temp_c" = "gbm"
```

A pin overrides the leaderboard. Useful for reproducing an old serving decision
or isolating a method in production; it bypasses the promotion gate, so it is a
deliberate override of the system's own evidence rather than a tuning knob.
Without training truth or a release, a pin to `grounded_equal_weight` can
serve the provider mean labelled `equal_weight` as a cold start.

A pin must be servable: a registered method, on a served product variable, that
the method supports (no quantile point head for `pop`, for example). A minutely
pin (`"minutely.<variable>"`, for `temp_c`, `humidity_pct`, `dew_point_c` or
`wind_speed_ms`) names a minutely path method (`minutely_interp`,
`minutely_persistence`, `minutely_anchor_tau_<h>h`, `minutely_anchor_full`,
`minutely_ramp`, `minutely_fitted_slope`), never a blender.
`orographic_equal_weight`, as a pin or a gate reference, needs
`[precipitation.orographic_prior]`; without it the method serves NaN. Otherwise
promotion stops with `UnservableConfigError` before committing an approval, and
serving ignores the pin with a logged warning (`report` raises a red
`config unservable` alert) until the pin is fixed.

Every pin, minutely included, applies at serve time over any approval
(`serve/selection.py::method_for`). A minutely pin serves its path method with
no release attribution, whether or not a minutely approval exists.

Pins are not part of the config fingerprint (`PredictConfig.methods` is
`repr=False`), so editing one never voids approved evidence. They are part of
the election identity (`evaluation.election_identity`), so the next live
backtest elects again, from the retained scores when it skips.

!!! note "Retired for rain amounts: `grounded_median_equal_weight`"
    Since 2026-12 the median twin is withheld for `precip_mm` and
    `precip_sum_mm`, where it was bit-identical to ratio grounding. Replace a
    pin or reference to it for those variables with `grounded_equal_weight`,
    which serves the same values.

---

## `[promotion]` — the statistical gate

| Key | Type | Default | Meaning |
|---|---|---|---|
| `rule` | `mcs` \| `legacy` \| `seq_mcs` | `mcs` | which promotion gate to apply |
| `alpha` | float with $0 < \alpha < 1$ | `0.1` | level for the MCS, the e-process threshold $\ln(1/\alpha)$, and FDR control |
| `live_gap_factor` | float > 0 | `1.5` | demote when realized MAE exceeds this multiple of backtest MAE |
| `min_live_n` | int > 0 | `24` | scored live cases required before demotion can fire |
| `report_gap_threshold` | float > 0 | `0.15` | relative gap above which a slice is listed under "Approved-method backtest gaps" |
| `mcs_bootstrap` | int > 0 | `500` | moving-block bootstrap replicates |
| `mcs_block_length` | int ≥ 0 | `0` | block length; `0` means the product default (hourly 24, daily 3, minutely 60, at most half the series) |

### `[promotion.references]`

Per-variable overrides of the default reference set
(`best_provider`, `equal_weight`, `damped_grounded_equal_weight`). The leaderboard
computes columns for the *union* of defaults and overrides, so a pinned
`skill_vs_equal_weight` column never silently changes meaning.

The list is both the bar a candidate must clear and the pool a failed gate
serves from. Where raw provider values carry a site bias, name grounded methods
so the fallback is corrected for the station:

```toml
[promotion.references]
humidity_pct = ["grounded_equal_weight"]
temp_c = ["grounded_equal_weight"]
temp_min_c = ["grounded_equal_weight"]
```

Under `mcs` the candidate meets each reference separately, so listing more
references never hides its advantage; it only adds bars to clear.

Each listed method must be one the engine scores for that variable in every
product it gates (hourly and daily): registered, and not withheld by
`supports_product`. An unscorable reference stops promotion with
`UnservableConfigError` and a red `config unservable` alert, because no fresh
evaluation could satisfy the gate.

Full treatment: [Methods: model selection](../methods/model-selection.md).

---

## `[truth_qc]` — neighbour cross-checks

| Key | Type | Default | Meaning |
|---|---|---|---|
| `synoptic_token` | str | — | Synoptic Data token; `"$VAR"` reads the environment |
| `radius_km` | float > 0 | `25.0` | neighbour search radius |
| `elevation_band_m` | float > 0 | `300.0` | neighbour elevation band around the station |
| `lapse_k_per_km` | float > 0 | `6.5` | lapse rate used to adjust neighbour temperatures to station elevation |
| `drift_statistic` | `snht` \| `pettitt` | `snht` | change-point test |
| `gate_fitting` | bool | `false` | null temperature labels under a latched drift verdict |

NWS METAR neighbours need no token; Synoptic is the optional richer source.

`lapse_k_per_km = 6.5` is the *standard* environmental lapse rate, not your
mountainside's. A strong inversion reverses its sign — if your station sits in a
cold-air pool, this default will systematically misjudge neighbour agreement.

!!! warning "`gate_fitting` is off by default, deliberately"
    Turning it on lets a drift verdict delete temperature truth. A wrong
    quarantine silently destroys the labels everything is scored against. Turn it
    on only after you have watched the verdict behave for a while.

---

## `[reports]` and `[artifacts]`

| Key | Type | Default |
|---|---|---|
| `[reports] dir` | path | `reports` |
| `[artifacts] dir` | path | `artifacts` |

Enable confirmed public interval verification with the optional
`[reports.publication]` table. All three fields are required when enabled.

| Key | Type | Meaning |
|---|---|---|
| `archive_dir` | absolute path | Private archive for exact public payloads. Under `GWF_RUNTIME_ROOT` on managed hosts. |
| `remote` | string | Nonempty Git URL without surrounding whitespace. Must match the publisher receipt and local Git origin exactly. |
| `branch` | string | Literal Git branch name, for example `data` or `weather+data`. Git revision expressions and prior-checkout shorthand are rejected. |

The publisher and verifier use the same configured archive. `verify-served`
keeps a private, checksummed `metadata-index.json` in `archive_dir`. Warm scans
check file identity across the archive and decode only new or changed records
and selected window payloads. A missing, unreadable, or incompatible index
is rebuilt from the archive, including historical records. If a previously indexed publication fails verification, it is removed from the index and retried on a later scan. Reported bands
always come from verified payloads. The reporting settings do not alter the
evaluation configuration fingerprint.

See [Outputs](outputs.md) for what lands in each.

---

## `[dashboard.interval_expectations]`

Set a Boolean per H6 series. Quote the full `product.variable.method` key,
including any dots in the method ID. Each dot-separated segment must be
nonempty and contain no whitespace. TOML can parse an unquoted or partially
quoted key as a nested table. The error reports the immediate child keys when
present. It prints a copyable assignment if the malformed table has a single
unbranched path to a valid series key and a Boolean, every intermediate parsed
key prefix is incomplete, and the recovered key is available. A nested key that
is itself a valid series key requires a manual repair.

The error checks every complete key formed by a parsed path, including deeper
prefixes. It reports collisions within and across tables when multiple paths
form the same key and at least one has a value. If two or more empty paths form
the same key, remove the listed empty paths and any enclosing tables that become
empty. Preserve sibling overrides and add a Boolean at the shared key only if
you intended to set it. The error identifies any non-empty table that
occupies the quoted key, whether the competing path is a value or an empty
table. Before assigning a Boolean at a key with table paths, move any intended
child overrides to their own quoted assignments and remove those paths. Tables
can share a prefix while holding overrides for distinct series. The error
shows which paths occur in the same or different entries, quotes each segment
separately, and shows whether the path holds a table, a Boolean, or a
non-Boolean value. It also names non-Boolean children under the tables it asks
you to resolve. Choose one Boolean if the entries target the same series.
Give distinct series their own quoted assignments.

Check the original entry. If TOML split a dotted key, quote the complete series
key. If you wrote a table explicitly and it has a single unbranched path to a
value or empty table, the first complete prefix can be the key for a Boolean
replacement. This option can apply even when the longer key conflicts or the
leaf value is invalid. Resolve any empty aliases and other table paths at the
shorter key before assigning a Boolean there. For an invalid leaf under an
incomplete prefix, the error names the full key to quote if you intend to keep
the override. For a lone empty table, including a single unbranched path to a
nested empty table, delete it and any wrappers it leaves empty if you intended
no override. Use the full quoted key if the empty path names the intended series.
Resolve any paths at that key before choosing a Boolean. If the empty path has
an incomplete key, the error still identifies the empty table for removal. To
set an override in that case, supply a complete key for the intended series.
For a branched table, give each intended override its own quoted assignment.
Preserve the value of each nonconflicting Boolean override and choose an
explicit Boolean for each non-Boolean override you intend to keep before
removing a malformed entry. Put the corrected entries under
`[dashboard.interval_expectations]`. If adding that header, move any other
interval overrides into it too.

```toml
[dashboard.interval_expectations]
"hourly.temp_c.conformal_gew" = true
"daily.temp_max_c.idr" = false
"minutely.temp_c.minutely_anchor_tau_0.5h" = false
```

`true` expects an interval when that method is evaluated. A missing interval
keeps **Coverage unavailable** active while its latest recorded attempt is at
most 72 hours old. `false` disables missing-interval notices for the method
and excludes its evidence from the variable-level failure fallback. H6 still
shows actual interval measurements, invalid measurements, and bounded chart gaps.

An omitted setting uses interval history. A recorded miss can start a fixed
72-hour notice when the method last reported an interval at most 30 days
earlier, including after a pause. A run that omits the method keeps existing
evidence until it expires.

H6 lists **Unmatched interval overrides** when the quality ledger contains live
series but none match the configured key. It checks live rows with a complete
product, variable, and method, including unscored attempts, rows without an
evaluation timestamp, and rows outside the chart window. Unmatched keys set H6
to `info` unless coverage warrants amber. **Interval overrides without a dated
evaluation** lists keys found only in undated live rows. Those rows establish
the series identity. A dated live attempt, including an unscored attempt,
clears the note. The note itself has no effect on H6 status. These settings
apply whenever the dashboard is generated, including by `report`.
They preserve the configuration fingerprint used for evaluation and approvals.

---

## LaunchAgent environment

| Variable | Use |
|---|---|
| `GWF_REQUIRED_MOUNT` | Absolute mount path required by a runtime-backed agent. |
| `GWF_RUNTIME_ROOT` | Existing directory below the mount for runtime logs, cache, scratch, publication state, and recovery data. |
| `GWF_LAUNCH_PYTHON` | Absolute system-disk Python 3.13+ executable for the startup supervisor. Local unmanaged installs can use a compatible `python3` on the agent's PATH. |
| `GWF_LAUNCH_BUNDLE` | Git revision pinned by the plist staging tool. It must match the installed bundle directory and manifest. |
| `GWF_JOB_LOG_VIA_UV` | Use `1` for native uv commands, `off` for standalone prediction and maintenance wrappers, or `0` for direct command logging. |

See the [cutover runbook](../launchd/runtime-cutover.md) for staging and rollback.

## Keeping `config.toml` out of git

`config.toml` holds your station's real coordinates and local paths.
`config.example.toml` is the committed template; copy it, edit the copy, and keep
the copy untracked.
