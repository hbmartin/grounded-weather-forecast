# Truth, quality control, and drift detection

Everything in this system is scored against one backyard thermometer. If that
thermometer is wrong, every leaderboard number is wrong in a way no amount of
statistical care downstream can detect — the errors would be *consistent*.

So truth gets its own verification stack: per-sample quality control, an
aggregation ladder with coverage gates, an empirical study of what providers'
numbers even mean, a spatial cross-check against neighbours, formal change-point
tests, and a physical error model for the specific failure mode consumer stations
actually have.

The governing rule throughout: **truth is never silently adjusted.** Every
mechanism here either nulls a value or raises an alarm. None of them correct one.

---

## 1. Station quality control

*Implemented in: `dataset/qc.py::apply_qc`, `apply_causal_qc`*

Three classic failure modes, three filters, recorded as a per-minute bitmask on
each channel (`{channel}_qc`):

| Flag | Bit | Detects |
|---|---|---|
| `OUT_OF_BOUNDS` | 1 | Physically implausible values — a −60 °C reading in July. |
| `SPIKE` | 2 | An isolated excursion exceeding a per-minute rate limit against **both** neighbours **with opposite signs**. |
| `FLATLINE` | 4 | A run of bit-identical values longer than a per-channel threshold: a stuck sensor. |

The spike rule's two-sidedness is what distinguishes a radiation-shield transient
from real weather: a fast but *monotone* ramp trips only one side and is not a
spike. The rate limit scales with the actual gap between samples, so a 10-minute
gap tolerates 10 minutes' worth of change rather than one minute's.

**A flagged sample becomes `NULL`.** It is never imputed, corrected, or
interpolated, and the row is excluded from both training and scoring. Optimizing
against imputed truth optimizes against your own imputation.

### The causal variant

`apply_causal_qc` produces the `obs__` features a blender sees at issue time. It
applies bounds immediately, flags a flatline only from the instant its duration
crosses the threshold, and **omits the isolated-spike rule entirely** — because
that rule requires a *following* observation.

This is a leakage defence, not a simplification. An `obs__` feature filtered by
the two-sided spike rule would be a feature that consulted the future.

---

## 2. The aggregation ladder

*Implemented in: `dataset/truth.py`*

Minute samples aggregate up to hourly and daily truth. Per-minute truth's job in
this system is **aggregating up** — it is not a per-minute prediction target
([ADR 0002](../adr/0002-anchored-nowcast-instead-of-temporal-disaggregation.md)).

### Dual hourly semantics

For state variables the temporal operator is ambiguous, so both are materialized
and the choice is measured rather than assumed:

$$
t^{\text{inst}}_V = \operatorname{mean}\{y_u : |u - V| \le 5\text{ min}\},
\qquad
t^{\text{mean}}_V = \operatorname{mean}\{y_u : u \in [V, V{+}1\text{h})\}
$$

with the instantaneous window widening to $\pm 10$ min on failure, and the
interval mean requiring $\ge 80\%$ minute coverage (`min_hour_coverage`).

The stakes: on a clear day temperature ramps ~2 °C/hour, so choosing the wrong
convention manufactures a systematic error of ~1 °C **that looks exactly like
provider bias**. Correcting a bias that is really your own misalignment is worse
than useless — it will fight the real bias.

### Unambiguous operators

| Variable | Operator |
|---|---|
| gust | $\max$ over the hour |
| precipitation | $\sum$ over $[V, V{+}1\text{h})$ — see [precipitation §2](precipitation.md#2-truth-side-accumulation) |
| PoP | $\mathbb{1}\{\text{precip} \ge 0.254\text{ mm}\}$ |
| daily hi/lo | $\max/\min$ over the **local** calendar day |

"Local day" is the station timezone's calendar day, with DST handled by computing
coverage against the day's *actual* length — 1380, 1440, or 1500 minutes —
rather than assuming 1440. `min_day_coverage` defaults to 0.8.

### Derived quantities

Units are normalized to metric on the way in (`units.py`).

**Dew point**, Magnus approximation with Alduchov–Eskridge (1996) constants
$a = 17.625$, $b = 243.04$:

$$\gamma = \ln\frac{\text{RH}}{100} + \frac{aT}{b + T},
\qquad
T_d = \frac{b\gamma}{a - \gamma}$$

**Sea-level pressure.** The station's `RelPress` is *not* sea-level reduced — it
is `AbsPress` plus a console offset — so `AbsPress` is reduced explicitly with
the international barometric formula:

$$p_{\text{SL}} = p_{\text{station}}\left(1 - \frac{Lh}{\overline{T}_{24} + Lh + 273.15}\right)^{-5.257},
\qquad L = 0.0065\ \text{K/m}$$

$h$ is `[station] elevation_m`. $\overline{T}_{24}$ is the mean of the QC-clean
temperatures in the trailing 24 hours, ending with the current minute
(`dataset/truth.py::_reduction_temperature`, `_PRESSURE_TEMPERATURE_WINDOW`). It
looks back only, so an issue-time observation reduces exactly as the same minute
does in truth. After an outage it averages what the window holds, and a flagged
temperature no longer removes the pressure beside it.

The window matters because the instantaneous temperature writes its own daily
cycle into the result. A trailing 12-hour mean still passes $2/\pi$ of that
cycle; a whole day passes none of it. Measured against five providers' analyses
at 1,646 m (59 days to 2026-12-21, forecasts up to 6 h ahead):

| Temperature | Daily range of station minus provider | Within-day sd |
|---|---:|---:|
| instantaneous | 4.2–4.8 hPa | 2.0–2.2 hPa |
| 12 h mean | 3.6–4.3 hPa | 1.4–1.7 hPa |
| mean of now and 12 h ago | 2.0–2.2 hPa | 0.9–1.0 hPa |
| **24 h mean** | **1.0–1.3 hPa** | **0.7–0.8 hPa** |

The lag costs little: in December the 24 h mean was within 0.13 hPa of the
instantaneous reading's mean absolute gap. A wrong `elevation_m` costs far more,
about 11 hPa per 100 m.

The reduction exists so that it is comparable with what providers publish as `pressure_sea`. If your
station *does* reduce properly, this is wrong for you and the column mapping
should change.

---

## 3. Truth-semantics calibration

*Implemented in: `dataset/alignment.py`*

Rather than guessing which operator each provider uses, the `alignment` command
**measures** it: per provider and variable, which of `_inst` and `_mean` that
provider's forecasts actually track. `_MIN_ROWS = 72`; the recommendation is an
$n$-weighted majority across providers, written to `artifacts/alignment.json`
and consumed by `--semantics auto`.

Recorded as [ADR 0003](../adr/0003-empirical-truth-semantics-calibration.md).

---

## 4. Neighbour cross-check

*Implemented in: `dataset/neighbors.py`*

The station cannot validate itself. The homogenization literature's framing is
**relative testing**: judge a candidate only against its spatial context, never
against forecasts — because the forecasts are the thing under test.

Neighbours come from NWS METAR (keyless) and optionally Synoptic Data (token via
`"$VARNAME"` in config). Selection is by `radius_km` (default 25) and
`elevation_band_m` (default 300), and neighbour temperatures are **lapse-adjusted**
to the station's elevation before comparison:

$$T^{\text{adj}}_{\text{neighbour}} = T_{\text{neighbour}} - \Gamma\,(h_{\text{station}} - h_{\text{neighbour}})/1000,
\qquad \Gamma = 6.5\ \text{K/km}$$

`lapse_k_per_km` is configurable because 6.5 K/km is the *standard* environmental
lapse rate, not this mountainside's — a strong inversion reverses its sign, which
is exactly the situation a Crestline station sits in on winter mornings.

---

## 5. Change-point statistics

*Implemented in: `dataset/drift_stats.py`*

Applied to station-minus-neighbour **difference series**.

**SNHT** (Alexandersson 1986) is the primary statistic — most sensitive to breaks
near the series *end*, which is exactly the monitoring case. For a standardized
series $z$ and candidate break at position $a$:

$$T_a = a\,\bar{z}_1^2 + (n - a)\,\bar{z}_2^2,
\qquad
T = \max_a T_a$$

Critical values are **Monte Carlo against this implementation** (20k replicates),
not taken from a table:

| $n$ | 7 | 10 | 14 | 21 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|---|
| 95% critical | 5.5 | 6.29 | 6.93 | 7.51 | 8.05 | 8.46 | 8.72 |

The $n = 30$ value of 8.05 matches the published Khaliq & Ouarda (2007) scale.
The multi-year $T > 100$ convention does not apply at monitoring-window lengths,
and using it would make the test never fire.

**Pettitt** (1979) is the rank-based robust alternative — a Mann–Whitney
statistic maximized over split points, insensitive to the outliers that a
misbehaving sensor produces by definition.

**Craddock cusum** (1979) is the operator's corroborating visual.

**Attribution** (`attribute_break`) follows Menne & Williams' pairwise logic in
miniature: a break belongs to the series common to *all* breaking pairs. A
station drift shows coincident breaks in most station-minus-neighbour series
while neighbour-minus-neighbour pairs stay quiet; a genuine regional weather
regime breaks the neighbour network too. `_MIN_ATTRIBUTION_SERIES = 3`.

!!! note "Prewhitening is deliberately refused"
    Daily difference series are autocorrelated, which inflates end-of-series test
    statistics. The standard remedy is prewhitening. This code instead guards with
    **persistence** — consecutive evaluations above threshold — on the reasoning
    that *drifts persist and regimes revert*. Prewhitening would also remove part
    of the slow trend that a failing sensor produces, which is the signal.

**The latch.** `cli.py::_drift_verdict_block` requires 3 consecutive days of
verdict before quarantining. One noisy day is not a broken station.

Quarantine (`apply_truth_quarantine`) nulls temperature labels under a latched
drift verdict, and only when `[truth_qc] gate_fitting = true`. It is off by
default: a wrong quarantine silently deletes truth. It labels every matrix a
build writes: `dataset/matrix.py::read_station_truth` reads the station once
and quarantines that read, the live matrices and `build-dataset`'s synthetic
rebuild share it, and `backfill` labels its synthetic matrices the same way.

---

### Retained verdict freshness

*Implemented in: `cli.py::_cmd_truth_qc`;
`health_policy.py::truth_qc_freshness`; `daily_read.py::read_qc`;
`health_policy.py::FRESHNESS_THRESHOLDS`; `health_policy.py::truth_qc_age_limit`;
`reports/alerts.py::_truth_qc_alerts`;
`dashboard/zones/data_trust.py::_truth_cross_check`*

New schema-v3 QC artifacts carry a UTC ISO `generated_at` timestamp.
`FRESHNESS_THRESHOLDS["truth_qc_age_minutes"] = 2880` (48 hours) is the shared
operational panel/alert threshold, allowing two
nightly cycles; it is not a statistical drift threshold. The panel retains the
verdict and chart but shows amber for old evidence, unknown refresh time, or
a completed failed refresh not superseded by success. Both CLI invocation and
maintenance-stage records count; unfinished and future records are ignored.
A latched verdict remains red, and freshness changes neither latching nor
quarantine. The dashboard derives one assessment for the panel and central
alerts. Verdict, refresh-time, age, and failed-attempt chips use independent
conditions; failures do not change a fresh age’s color. One amber alert combines
all freshness warnings. Failed attempts use the optional run-ledger
`error_detail`, normalized to one line and at most 400 characters; legacy records
fall back to exception class and exit code. Unexpected exceptions display class
and detail together; identical class/detail strings are shown once. Stale warning
text and alert provenance format the same policy duration. The shared policy
mapping covers pipeline collectors and central alerts; QC adds no pipeline-history
columns. Missing alert assessments remain distinguishable from an assessed
absence of a QC verdict.

Older `drift_verdict.as_of_date` values establish only a UTC date. The panel
labels that precision and calls them stale only after the latest possible time
that day is more than 48 hours old. Undated, invalid, naive, or future timestamps
do not establish freshness. Filesystem mtime is never used. A handled fetch
failure preserves the previous artifact; report can finish using it while
maintenance still returns failure.

---

## 6. The radiation-shield error model

*Implemented in: `dataset/truth_qc.py::solar_load`, `fit_shield_error`*

Consumer weather stations have one characteristic, well-understood error: a
passively ventilated radiation shield reads warm in sun and calm air. The error
increases with solar load and decreases with ventilation — the Nakamura–Mahrt
form. 1–3 °C of spurious warmth at high sun and low wind is typical.

The station has a co-located anemometer, and top-of-atmosphere irradiance comes
from the dependency-free NOAA solar code in `solar.py`, so the signature is
directly fittable:

$$\text{residual} \sim \beta_0 + \beta_1 \cdot \frac{S}{1 + u}$$

on daytime rows (`_DAYTIME_TOA_WM2 = 50.0`, `_MIN_DAYTIME_ROWS = 100`), reporting
slope, intercept, standard error, and $n$.

Reading it:

- a **significant positive slope** means sunny-calm readings run warm relative to
  the residual baseline — a shield conversation;
- a **slope growing across refits** is the failing-shield trajectory;
- the fitted curve doubles as a correction *candidate* and as an
  observation-error inflation signal for anchoring.

**Neither is auto-applied.** Truth is never silently adjusted.

!!! note "Gauge catch efficiency is deliberately deferred"
    WMO-SPICE transfer functions (Kochendorfer et al. 2018) would correct
    under-catch of precipitation in wind. The coefficients must be transcribed
    with care, and this archive has essentially no precipitation to validate
    against. Deferred rather than guessed.

---

## 7. Pipeline-level alarms

*Implemented in: `reports/drift.py`, `reports/operations.py`, `reports/alerts.py`*

Beyond the sensor, the *pipeline* can drift.

- **Provider drift** (`reports/drift.py`) catches a provider that silently swapped
  its backend model. This is the failure mode
  [fixed share](combination.md#why-fixed-share-is-load-bearing) exists to absorb.
  There are two tiers.
  - **The fast tier needs no truth.** Each source's deviation from the
    cross-source median is averaged per issue and lead bucket. A value that
    provider QC rejected is missing and simply excluded from that average. A
    row needs at least `_MIN_CONSENSUS_SOURCES = 4` finite forecasts to have a
    consensus; with fewer, a lone forecast would be its own median and read as
    a zero deviation, so the row's deviations are dropped. The tier alarms
    when the mean of the last 3 days sits more than 6 robust standard errors
    from the source's own 21-day baseline.
  - **The slow tier is Page–Hinkley** on each source's robustly standardized
    residuals against truth.
  - **Truth-free peer evidence** (`peer_standouts`). For each pair of
    sources, Page–Hinkley runs on their per-issue difference, on the issues
    both forecast, per lead bucket. Each row's difference is first centred by
    the pair's median at that lead over the window, and only then averaged
    over the bucket. Leads are fractional (an issue is the newest collection
    in its 10-minute cell), so the median is taken per 10-minute lead bin
    (`round(6 × lead_hours)`, `_LEAD_BINS_PER_HOUR = 6`) within each bucket.
    A bin on a bucket edge (57 and 63 minutes both round to 60) is centred
    separately on each side, so one bucket's leads never set the other's
    centre. An offset that is stable within each bin then contributes
    nothing, and the mean does not move when a lead goes missing; one that
    varies inside a bin, on a steep lead curve, is only partly removed. Each
    excursion is divided by its own alarm threshold
    $\lambda = \max(25, 4\sqrt{n})$, so pairs with more shared issues do not
    look more separated. A source's *separation* is its weakest pair's value,
    over at least `_MIN_PEERS = 2` comparable peers. The source stands out
    when its separation exceeds 1 (it separated from every peer) and is at
    least `_STANDOUT_RATIO = 3` times the median separation of the other
    sources in that bucket. There must be other sources to compare with: a
    source whose peers never share an issue with each other cannot stand out.
    - A difference that never moves more than the variable's published
      resolution has separation 0: two sources serving one model, or
      rounding. The resolutions (`_PAIR_RESOLUTION`) are 0.1 for
      temperatures, dew point, sea-level pressure, wind, gust and rain
      amounts, 1 % for humidity and 0.01 for PoP. The comparison allows a
      relative error of `_RESOLUTION_RTOL = 1e-9`: in floating point,
      20.1 − 20.0 is 0.10000000000000142, still one step. A difference that is mostly
      constant, such as an identical baseline before a step, is standardized
      by at least `_SCALE_IQR_FRACTION = 0.1` of the interquartile range of
      the variable's forecasts in that bucket, so the step counts and rounding
      blips do not. No pair's scale is below the resolution either. A dry
      rain bucket's forecasts have an IQR of 0, so without that floor six
      0.01 mm steps scored a separation of 1.65. Two near-twin sources
      (met_norway and tomorrow_io temperature at 96–168 h, with a robust
      scale of 0.03 °C) no longer count each 0.1 °C rounding step as three
      scale units.
    - The evidence must belong to the alarm. A residual alarm's *event* runs
      from the estimated start of its shift (the single-change CUSUM estimator
      of Hinkley 1970, up to the excursion's peak) to the peak. For that alarm
      a pair is measured only on its window (`drift.py::_event_window`): the
      pair's issues inside the event, and its issues in the event's own length
      just before it, $[t_0 - L,\, t_0)$. The event's issues are inclusive at
      both ends, so its length is $L = t_1 - t_0 + s$, where $s$ is the median
      spacing of its issues: twelve issues at one cadence span eleven steps,
      and a baseline at the same cadence then also holds twelve. The baseline
      is bounded in time, not in rows, so a forecast gap or a slower early
      collection cadence cannot stretch it back months. Each side needs at least
      `_MIN_EVENT_ROWS = 12` shared issues, or the pair is not comparable for
      this alarm. The robust scale still comes from the pair's whole history
      (at least `_MIN_ROWS = 48` issues), but the window is centred on its own
      median before the ±8 clip (`drift.py::_standardized`), so a pair already
      far from its usual level still shows a further change. The
      Page-Hinkley threshold is the window's own.
    - The change Page-Hinkley scores must be the event's, and the event must
      hold it (`drift.py::_carried_change`). Let $t_c$ be where the window's
      scored excursion began (the same change-point estimator).
      - $t_c$ must lie in the event, or at most
        `_EVENT_ONSET_TOLERANCE = 0.25` of $L$ before $t_0$: an early onset
        counts, a split that came and went before the event does not. A
        residual event's start is itself an estimate, so a change inside a
        long event still counts (on 2026-12-16 weatherapi temperature broke
        against every peer 14 days into a 47-day event).
      - The level before the change is the median of the pair's issues in
        $[t_c - L,\, t_c)$, at least 12 of them. It must be settled: at
        least `_SETTLED_SHARE = 0.75` of those issues within
        `_SETTLED_SIGMA = 2` pair scales of it. The end of a transient is not
        a change from a level, so a split that recovered just before the
        event cannot corroborate it.
      - The median of the event's $n_e$ issues from $t_c$ on (at least 12)
        must differ from that level, over its $n_b$ issues, by at least
        $$\max\Bigl(0.25,\; 3\sqrt{\tfrac{\pi}{2}}\sqrt{\tfrac{1}{n_e} + \tfrac{1}{n_b}}\Bigr)$$
        pair scales: three standard errors of the difference of two medians
        (`_EVENT_LEVEL_SE = 3`; a median's standard error is
        $\sqrt{\pi/2}$ times the mean's for normal data, Hampel et al. 1986).
      - The level is local, not the pair's long-run median. A provider
        settled at +1 that spiked to +9 and came back before the event has
        no change at the event, though +1 differs from its older history. A
        provider that moved from +1 back to an older 0 at the event changed,
        though 0 is its long-run median (2026-12-17 review).
      The floor, `_EVENT_LEVEL_FLOOR_SIGMA = 0.25`, is there because issues
      are autocorrelated, so the white-noise standard error is optimistic for
      a long event. A short event needs a large shift: about 1.5 scales for
      12 rows against 12. A small one held through a long event counts. A
      flat one-scale bar would have dropped three live standouts (on
      2026-12-16, sources that moved 0.45–1.6 scales against every peer over
      45–86 days).
    - Only the judged source's evidence is screened this way. A pair whose
      change the event does not carry counts 0 for it. The sources it is
      compared with keep their plain window separations, because they set
      the bucket's ordinary rate of separation. Screening them too drops the
      typical separation to 0 and lets any source that passes the screen
      stand out: on 2026-12-16 that would have paged 27 temperature, dew-point
      and pressure alarms under a latched verdict, instead of 5.
    - So only a change across the event's window that the event still
      carries corroborates it. A change up to a quarter of the event's length
      before the alarm's start counts as the same event, because both starts
      are estimates. A split that recovered earlier, or one the pair never
      forecast into, does not. A provider that broke well before the alarm
      and stayed broken shows no change across it, so its break is evidence
      only for an alarm that starts with it.
    - A station shift moves every residual but no difference.
    - Unequal issue counts and noise scales cannot create a standout, because
      each difference uses only shared rows.
    - The weakest pair keeps one broken source from making the peers it is
      compared with look separated too.
    - Live providers drift apart from each other all the time. On 2026-12-16
      most temperature, humidity and wind sources separated from at least
      half of their peers, so "separated" alone is not evidence. The ratio
      sets the bar instead. weatherapi temperature separated 6.3× and 8.8×
      the other sources' median in the 1–3 h and 12–24 h buckets. No other
      source on those three variables exceeded 2.7× in the buckets checked.
  - **When truth is in doubt, a red page needs that evidence.** Truth is in
    doubt when at least ⅔ of at least 3 sources raise slow-tier alarms on one
    variable together (a common-mode wall), or when a fresh truth-QC verdict
    says the station drifted (latched `station_drift`).
    - The verdict judges the station's temperature sensor, so it only puts
      truth in doubt for variables whose truth reads it: `temp_c`, `temp_max_c`,
      `temp_min_c`, `dew_point_c` (computed from temperature) and
      `pressure_sea_hpa`, which is reduced from station pressure with the same
      station temperature, so +2 K moves it by about −1.1 hPa at 1,400 m
      (`_STATION_TEMPERATURE_VARIABLES`). A wind or rain alarm is judged on its
      own, and a wall on those variables is reported as one the cross-check
      cannot attribute.
    - The verdict only speaks for alarms verified after the station broke.
      Truth is quarantined from the verdict's `break_date`
      (`truth_qc.quarantine_dates`). An alarm whose verifying observations all
      precede local midnight of that date, in the station's time zone, was
      judged against good truth, so the latch leaves it red
      (`drift.py::_latch_covers`). The newest verifying time is the latest
      `valid_time` of the matrix rows in the alarm's bucket issued inside its
      event; issue times alone could precede the observations by days. A
      verdict without a break date covers every alarm.
    - The verdict must carry a valid refresh time, read as the health check
      reads it (`health_policy.truth_qc_refresh_time`: an aware `generated_at`,
      or a date-only `drift_verdict.as_of_date`, never in the future). It must
      be no more than `_VERDICT_MAX_AGE` = 2 days older than the newest issue.
      An undated, malformed or future-dated verdict changes no severity.
    - A residual alarm with evidence in its own bucket stays `residual` (red).
      Its detail gives the separation and its ratio to the other sources, and
      repeats the station verdict when one applies: station error can then
      overstate or mask the provider's own break in the residual size.
    - Inside a wall, a row without evidence folds into one `common_mode`
      headline (amber), which the neighbour verdict attributes.
    - Outside a wall, under a station verdict, a row without evidence drops
      to `residual_suspect` (amber): check the station before the provider.

    Peaks are no longer compared across lead buckets. Page–Hinkley grows with
    the number of post-change issues, so a source with four times the issues
    of its peers scored about four times their excursion after a shift in the
    station alone, and paged red.
- **Baseline-relative truth alarm** (`reports/operations.py`) — fires when the
  *baselines* degrade together. If persistence and climatology both get worse at
  once, the likely explanation is not that weather became unpredictable but that
  truth changed underneath them.
- **Structural alarms** (`reports/alerts.py`) — lead contraction, coverage
  collapse, build-funnel drops, staleness against the observation-lag cap,
  and identity changes. Rendered in dashboard zones A and I.

The unifying idea: a metric that only ever compares methods to each other cannot
detect a problem that moves them all. Every alarm here is anchored to something
outside the method pool.

The read-only daily reader shares this assessment, including date-only intervals
and latest failed refreshes. Optional null shield diagnostics do not invalidate
other fresh evidence. Malformed optional verdict metadata retains valid freshness
and alert flags with a limitation. Date-only results do not invent an exact
refresh instant. `reports/truth_qc.py` preserves the existing import API.

A valid refresh also supersedes malformed attempt evidence whose ending clock is
provably older than the earliest refresh bound. Equal/newer or unorderable damaged
evidence remains an unknown-refresh warning. Failure and uncertainty share one
run assessment; dashboard consumers reuse the derived freshness result.
