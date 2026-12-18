# Precipitation

Precipitation breaks almost every assumption the rest of the system rests on. It
is not Gaussian, not continuous, not symmetric, and — on this archive — mostly
absent. Nearly every precipitation-specific guard in the codebase exists because
a general-purpose method did something indefensible on a dry day.

This page collects that machinery. Symbols follow [notation](notation.md).

---

## 1. Why it is a different problem

A temperature forecast is a location estimate on a roughly Gaussian variable.
Hourly precipitation is a **mixed discrete–continuous** random variable:

$$Y = \begin{cases}
0 & \text{with probability } 1 - \pi \quad (\text{it does not rain})\\
Z > 0 & \text{with probability } \pi,\quad Z \text{ heavily right-skewed}
\end{cases}$$

Consequences that propagate everywhere:

- **The mean is not a useful summary.** A forecast of 0.3 mm may mean "certainly
  a light drizzle" or "10% chance of 3 mm". These are different forecasts and
  MAE cannot tell them apart.
- **Averaging is not neutral.** Equal-weighting eight providers, two of whom
  forecast a storm, produces a value no provider believes and that will verify
  against neither outcome.
- **Robust statistics degenerate.** On a dry day the cross-source median is 0 and
  the MAD is 0, so any deviation is infinitely many MADs. Every outlier rule
  needs an absolute floor or it flags all rain as an error.
- **Fits starve.** A five-parameter distribution needs wet cases, and a Southern
  California summer supplies almost none.

---

## 2. Truth-side accumulation

*Implemented in: `dataset/truth.py::_precip_deltas`*

The station reports `eventrain`: a counter that climbs monotonically within a
rain event and resets toward zero when the event ends. Converting it to hourly
rainfall looks trivial and is not.

The naive rule — "a decrease means a reset, so credit the new value as fresh
rain" — turns one count of sensor jitter into phantom rainfall. A sequence
$10.0 \to 9.8 \to 10.0$ produces $9.8 + 10.0 = 19.8$ mm of rain that never fell.

The implemented rule is a **reset-epoch running maximum**. A decrease opens a new
epoch only when it falls below `precip_reset_fraction` (default 0.5) of the prior
value; within an epoch, rain is credited only above the highest value seen since
the last reset:

$$
\Delta_t =
\begin{cases}
c_t, & c_t < f\,c_{t-1} \quad \text{(reset: new epoch)}\\[4pt]
c_t - M_{t-1}, & c_t > M_{t-1} \quad \text{(new epoch high)}\\[4pt]
0, & \text{otherwise}
\end{cases}
\qquad
M_t = \max_{\substack{s \le t \\ s \in \text{epoch}(t)}} c_s
$$

The dip-and-rebound now contributes exactly zero. Deltas spanning gaps beyond
`_GAP_ATTRIBUTION_LIMIT_MINUTES = 10.0` are dropped as unattributable to any one
hour — a 40-minute logging gap containing 3 mm cannot be assigned.

!!! warning "The 0.5 fraction is calibrated against jitter, not against a storm"
    The reference archive contains almost no heavy rain (max event total 1.31 in),
    so the reset fraction has never been tested against a real event where the
    counter legitimately drops by more than half. `rainofhourly` is retained as a
    cross-validator. See [Limitations §8](../limitations.md#8-known-assumptions-worth-challenging).

---

## 3. PoP

Probability of precipitation is defined against the standard "measurable"
threshold:

$$\text{PoP}_V = \mathbb{1}\{\text{precip accumulation over } [V, V{+}1\text{h}) \ge 0.254\text{ mm}\}$$

0.254 mm is 0.01 inch. It is the conventional choice, and it is a *choice* — the
threshold is `[dataset] pop_threshold_mm` and moving it changes what every PoP
number in the system asserts.

PoP is scored by **Brier score and reliability bins**, never by MAE. A
probability judged by MAE is a probability whose calibration nobody is checking:
a forecaster who always says 0.1 on a 10%-rain climate has excellent MAE and has
told you nothing.

Selection uses the same rule. Every board ranking, DM, MCS and e-process
comparison, winner's-curse correction and the live gate judge PoP by
squared error, whose mean is the Brier score
([model selection](model-selection.md#selection-loss)). Until 2026-12-16 they
used absolute error, whose optimum is the median outcome: `analog_ensemble`'s
PoP was then the analog median, always exactly 0 or 1, and it won slices on MAE.
Its PoP point is now the analogs' wet fraction. Heads whose point is a
distribution's median, or that only add intervals (`gbm_quantile`, `idr*`,
`emos`, `conformal_*`), are not offered for PoP.

Two calibration maps are registered — `pop_platt` and `pop_beta` — with the
critical `_MIN_EACH_CLASS = 5` guard that returns the **identity map** when a
window contains only one class. See
[calibration §5](calibration.md#5-probability-calibration-for-pop).

### Member exceedance

*Implemented in: `dataset/ensembles.py::parse_ensemble`,
`dataset/ensembles.py::parse_ensemble_daily`,
`blenders/exceedance.py::EnsembleExceedancePop` — `ens_exceedance_pop`,
`blenders/exceedance.py::EnsembleExceedancePlatt` — `ens_exceedance_platt`*

Vendor PoP is a probability-shaped score. The fraction of an ensemble's members
reaching the threshold is a probability by construction, and for exactly the
event scored here. For model $m$ with $M$ members $x_{m,j}$:

$$\text{pexc}_m = \frac{1}{M}\sum_{j=1}^{M} \mathbb{1}\{x_{m,j} \ge \tau\},
\qquad \tau = \texttt{pop\_threshold\_mm} = 0.254\text{ mm}$$

Hourly, $x_{m,j}$ is the member's hourly precipitation, stored as
`ens__{m}__precip_mm__pexc`. Daily, it is the member's **local-day total**,
summed at ingest from the hours whose interval starts on that day (23, 24 or 25
of them). A day missing any hour is dropped, and so is any member missing an
hour of it. Days whose boundaries fall between UTC hour intervals are dropped
as well. These totals are stored as `ens__{m}__precip_sum_mm__pexc` and
`__mean` in `ensembles_daily.parquet`. Daily exceedance cannot be rebuilt from
hourly statistics, and Open-Meteo keeps only the latest run's members, so both
stores fill forward from the first ingest. At matrix build and serve time the
threshold must match the configured event. Daily totals also require the
recorded station timezone.

`ens_exceedance_pop` serves the mean of $\text{pexc}_m$ over the reporting
models. `ens_exceedance_platt` passes that mean through the per-bucket Platt
map above, which returns the exact input fraction until a bucket holds five
wet and five dry labels paired with finite member probabilities. Shrinkage in
qualified buckets uses the count of those pairs. Members are under-dispersed,
and a 0.254 mm threshold at a mountain
gauge is sensitive to the orographic under-forecast in §5. Both abstain where
no model reports, so the coverage bar excludes them until the stores fill.
Hamill & Scheuerer (2018) post-process exceedance probabilities from ensembles
in the same way.

---

## 4. Cross-source QC guards

*Implemented in: `dataset/provider_qc.py`, defaults in `config.py`*

Provider rows are otherwise trusted verbatim, so a single bad value flows
straight into the grounding fit and the blend. Two conservative filters run
before grounding. Truth is never consulted, so this introduces no leakage.

### Absolute bounds

Gross unit and garbage errors:

| Variable | Bounds |
|---|---|
| `precip_mm` | $[0, 500]$ |
| `precip_sum_mm` | $[0, 2000]$ |
| `pop` | $[0, 1]$ |

### Robust cross-source outlier pass

A value is nulled when it disagrees with the other providers at the same valid
time by **both** more than `mad_k` scaled MADs **and** more than an absolute
floor:

$$\bigl|x_i - \operatorname{med}(x)\bigr| > k \cdot 1.4826 \cdot \operatorname{MAD}(x)
\quad\textbf{and}\quad
\bigl|x_i - \operatorname{med}(x)\bigr| > \texttt{min\_deviation}$$

with `mad_k = 5.0`, `min_sources = 4`. A nulled value becomes `NaN` in the matrix
and drops out of every blender's availability mask, so no blender needs to change.

**The conjunction is the whole design.** On a dry day
$\operatorname{med} = \operatorname{MAD} = 0$, so $k \cdot \text{MAD} = 0$ and the
MAD test alone would flag every nonzero forecast as an outlier. The floor carries
the entire test:

| Variable | `min_deviation` |
|---|---|
| `temp_c`, `temp_max_c`, `temp_min_c`, `dew_point_c` | 8.0 |
| `humidity_pct` | 40.0 |
| `pressure_sea_hpa` | 20.0 |
| `precip_mm` | 10.0 |
| `precip_sum_mm` | 25.0 |

The precipitation floors are deliberately generous. At 10 mm/hour they null a
lone hallucination — one provider stored 138 mm for a bone-dry 2026-08-06 — while
leaving ordinary drizzle disagreement untouched. And in a genuine storm multiple
providers forecast heavy rain, the median rises, and a large value stops being an
outlier at all. The filter is designed to be **wrong in the direction of keeping
data**: genuine provider diversity is what the blend relies on.

!!! note "Gusts and PoP are excluded from the cross-source pass"
    `wind_gust_ms` and `pop` are in the bounds table but not in
    `cross_source_variables`. Gusts are genuine extremes — a provider forecasting
    a much higher gust than its peers is often *right*, and the whole point of a
    gust field is to capture the tail. PoP is bounded in $[0,1]$ where a robust
    outlier test has little to add.

---

## 5. Precipitation-aware methods

### Ratio grounding

Every grounded blend corrects an amount by a ratio through the origin, not by
an intercept, so a dry consensus is served as 0.0 mm. The estimator, its
shrinkage and the methods withheld from amounts are in
[grounding §1](grounding.md#precipitation-amounts-ratio-grounding). The
climatology-damped reference keeps that zero too
([combination §3](combination.md#damped-blend)).

### CSGD

`csgd_emos` is the one method whose distributional assumption matches the
variable: a censored shifted gamma whose censored mass **is** the probability of
a dry hour, giving PoP and the amount distribution from one consistent fit.
`_MIN_WET_ROWS = 10`, below which it abstains with
`fit_status = "insufficient_wet_rows"`. Full derivation in
[calibration §2](calibration.md#2-csgd-censored-shifted-gamma).

### Sparse shrinkage

*Implemented in: `blenders/sparse_shrink.py::SparseShrink` — `precip_sparse_shrink`,
scoped to `precip_sum_mm`*

$$\hat{y} = w\cdot\overline{x} + (1 - w)\cdot\text{climatology},
\qquad
w = \frac{n}{n + k},\qquad k = 2.0$$

where $n$ is the count of providers available **in that row**.

The failure it addresses is specific: past day six only one or two providers
still publish daily precipitation, so equal weight degenerates to a single
provider's monsoon guess served nearly undiluted. `damped_grounded_equal_weight`
already regresses toward climatology, but its $\alpha$ is fitted by MAE search —
and the far buckets where the problem lives are exactly where that fit is
noisiest.

So this method imposes the trust schedule **structurally**: with one provider
available, $w = 1/3$; with four, $w = 2/3$. **No skill parameter is estimated**,
which makes the method well-defined on slices with almost no evidence — the exact
regime it exists for. The A/B against `damped_grounded_equal_weight` is arbitrated
by the leaderboard, not by this argument.

### Orographic scaling

*Implemented in: `blenders/orographic.py::OrographicEqualWeight` —
`orographic_equal_weight`, scoped to `precip_mm` / `precip_sum_mm`;
`scripts/orographic_prior.py`*

Gridded models smooth the San Bernardino Mountains' south face, so less of a
storm's water reaches the model's grid point than reaches the gauge. The
equal-weight provider mean $\overline{x}$ is multiplied by one scale per fit:

$$\hat{y} = s\,\overline{x},\qquad
s = \operatorname{clip}\!\left(\frac{\sum_t y_t + s_0 F_0}{\sum_t \overline{x}_t + F_0},
\ 0.5,\ 2.5\right),\qquad F_0 = 100\text{ mm}$$

The sums run over distinct targets (valid hours, or local days), each averaged
over the issues that forecast it. The prior is therefore worth the same 100 mm
of forecast rain in both products, however many overlapping issues the training
slice holds. A dry window serves $s_0$, and a wet season moves $s$ toward the
station's own ratio. A ratio of totals weights storms by their size, which is
what an amount bias is.

The site config supplies $s_0$ and the time it became available. The Crestline
example uses $s_0 = 1.24$ from `scripts/orographic_prior.py`, run on 2026-11-30. It
compared the Crestline 1.4 ESE CoCoRaHS gauge (US1CASR0084, 1395 m) with
Open-Meteo Historical Forecast `best_match` precipitation at the gauge,
summed over the same 07:00-to-07:00 local windows.

| Statistic | Value |
|---|---|
| Ratio of totals, 190 wet days (either side ≥ 2.5 mm) | 1.241 |
| 90% bootstrap interval | 1.159–1.343 |
| Median per-day ratio, 132 days both sides wet | 1.281 |
| Full water years 2023–2026 | 1.09, 1.31, 1.27, 1.23 |

The [research memo](../research/orographic-prior-2026-11-30.md) has the run.
`orographic_equal_weight` is the rain-amount fallback for an effective prior
when a lead bucket has fewer than `MIN_WET_DAYS = 5` wet training days or has
no release evidence. The provider mean covers PoP and rain amounts without an
effective prior. The orographic candidate abstains in backtest folds before
the configured effective time.

### Method scoping

*Implemented in: `blenders/registry.py::supports_product`, and per-method `variables`*

Precipitation heads are registered with an explicit variable scope —
`csgd_emos` to `precip_mm` / `precip_sum_mm`, `precip_sparse_shrink` to
`precip_sum_mm`, `orographic_equal_weight` to `precip_mm` / `precip_sum_mm`,
`pop_platt` / `pop_beta` / `ens_exceedance_pop` / `ens_exceedance_platt` to
`pop`. A method whose assumptions
only hold for one variable is not offered the others, so the leaderboard never
has to discover by measurement that a gamma likelihood is a bad model for
temperature.

---

## 6. Coherence

*Implemented in: `serve/rainfall.py::RainfallTimeline`; `serve/rainfall.py::RainfallEffects`;
`serve/predict.py::_point_fields`; `serve/predict.py::_blend_variable`;
`serve/predict.py::_fit_methods`;
`serve/diagnostics.py::UnavailableFit`; `serve/diagnostics.py::FitDiagnostics`;
`serve/diagnostics.py::FitDiagnostics.resolve_training`;
`serve/selection.py::no_evidence_reason`;
`dataset/truth.py::observed_rainfall`;
`dataset/providers.py::align_hourly_rain`; `dataset/matrix.py`;
`dataset/ensembles.py::ensemble_features`*

Daily rain is initially fitted as a separate supervised target. Automatic
serving reconciles it with the hourly and minute paths after fitting:

A prediction-local timeline parses each hourly/minute timestamp once and shares
point indices across fallback, floors, daily containment, and prefix calculation.
It stores no point references: minute replacements remain visible to later
steps. Minute intervals use `(start, end]`; hourly day membership uses
`[start, end)`. Direct helper calls create their own timeline when none is supplied.

- Native minute rain uses only the latest vintage per source. Open-Meteo's
  rate represents a preceding **15-minute** accumulation: its converted rate
  is held constant over those 15 minutes, preserving the published amount.
  Other native rates and probabilities use linear interpolation across gaps
  of at most **15 minutes**, inside each source's published range. One extra
  endpoint up to **15 minutes** beyond the output horizon supplies its final
  interval or interpolation bracket. Missing probability uses the matching
  parent hour's PoP. Missing rate uses a named `hourly_rainfall_fallback`:
  with native accumulation $M$ over $K$ minute slots and original hourly
  amount $H$, the remaining $60-K$ slots share $\max(H-M,0)$ mm uniformly.
  Slots outside the displayed horizon retain their share. This assumes a
  fallback shape; it is not native minute evidence. Missing hourly evidence
  remains null, and the first future hour is never borrowed into its prefix.
- Open-Meteo hourly amount and PoP end their **preceding hour**. Canonical
  rainfall targets start their hour, so these two fields move back **one hour**
  during live archive reading, including composite model sources. Synthetic
  archives and ensemble stores retain their native interval-end timestamps;
  matrix and ensemble-feature assembly align them before use, including old
  stored rows. Availability times and instantaneous state variables are unchanged.
  Synthetic rain leads are therefore $24d-1$ hours for Previous Runs offset $d$;
  state leads remain $24d$. Missing state hours do not erase known rain.
- A minute rate represents the minute interval ending at its timestamp.
  Its contribution is `precip_intensity_mmh / 60` mm. Each parent hour's
  accumulation is raised only by contained native minute contributions.
  Hourly-derived fallback minutes cannot raise their own parent. Filling occurs
  before this floor, using the original hourly amount; if native rain exceeds
  that amount, missing slots receive zero and the native accumulation raises
  the parent. Missing original hourly amounts leave missing minute rates null.
- A complete future local day uses the exact sum of its hourly accumulations,
  with **23, 24, or 25 hours** according to the station timezone. Partial days
  receive a lower bound rather than treating absent hours as dry.
- A day counts only the hours that lie wholly inside it
  (`serve/rainfall.py::RainfallTimeline.hours_between`), for its amount and
  its probability floor. An hour that spans local midnight, as in a
  fractional-offset zone, counts toward neither date: its rain may fall on
  either side, so counting it would break the earlier date's lower bound.
- Completeness is judged by timestamps (`serve/rainfall.py::_complete_day`).
  A future local day is complete when it lasts a whole number of hours, its
  hourly points start at local midnight and at every whole hour after it, up
  to the next local midnight (23, 24 or 25 starts), and each carries a finite
  amount. Hourly points stop
  below the served horizon (lead < 96 h), so the day must also end less than
  97 elapsed hours after the issue. A scheduled :45 issue has leads
  0.25–95.25 h.
  - The lead shortcuts below hold only when the station's UTC offset is a
    whole number of hours and stays the same from the issue to the day's end.
  - Every exact sum and every lower bound needs the day's hourly intervals
    to be unique and not to overlap. Two contained intervals from different
    grids (5 mm each, say) would give a 10 mm floor though both may describe
    the same rain. Non-overlap is an assumption about the upstream archive,
    not a check: the hourly reader (`dataset/providers.py`) converts each
    row's Unix timestamp as given, and the matrix can combine starts from
    different providers. A repeated start is refused: that day gets no
    hourly sum or hourly floor, since summing both rows could count one
    hour's rain twice. Today still keeps the rain already observed, plus the
    native minute rain between the issue and the first hourly start, as its
    floor. The daily probability is floored at the largest contained native
    minute or hourly probability, so conflicting probabilities at one start
    floor it at the higher one. The floor never lowers the daily value, and
    measurable rain already observed today sets it to 100%.
  - Alignment is a separate property. The archive's hourly intervals start
    on whole UTC hours: every valid time in the live matrix on 2026-12-17
    (927,499 rows) and every hourly point in the 2,473 retained served
    documents (230,021), with no start off a whole hour and none repeated.
    Alignment decides which local midnights the intervals can tile, not
    whether a partial sum is a floor. Two kinds of day are lower bounds:
    - An ordinary 24-hour day in a zone whose offset has a fractional hour,
      such as Asia/Kolkata (+05:30), Asia/Kathmandu (+05:45) or
      Australia/Lord_Howe at its +10:30 standard offset. Whole-UTC-hour
      intervals never start at its local midnight. Intervals aligned to the
      offset would tile it exactly, and would floor its partial days just as
      validly. (Lord Howe at its +11:00 summer offset behaves like a
      whole-hour zone.)
    - Lord Howe's change days: 24.5 hours in April and 23.5 in October. No
      one-hour intervals tile a day that is not a whole number of hours, so
      these are lower bounds whatever the alignment.
  - On days with no DST change before D+4 ends, an issue after 23:00 local
    completes D+4. At 23:45 local, D+4's last hour starts at lead 95.25, so
    D+4 is summed exactly; at any other :45, the day holding lead 96 is
    partial.
  - A manual issue exactly at 23:00 local loses lead 96 as the last hour of
    D+4: that day's amount becomes the `rainfall_accumulation_floor` lower
    bound over 23 hours, and its PoP a floor over the same hours. A lower
    bound only raises a daily amount, so a higher daily forecast (30 mm
    against 23 served hours of 1 mm) is kept.
  - A DST change moves D+4's end by an hour. From 23:45 PDT on 2026-10-28,
    the 25-hour 2026-11-01 ends at elapsed hour 97.25, and its last hour
    starts at lead 96.25, so it gets 24 of 25 hours and a lower bound. From
    23:00 PST on 2026-03-04, the 23-hour 2026-03-08's last hour starts at
    lead 95, so it is summed exactly.
- Today's lower bound includes causal, QC-clean station counter increments
  since local midnight, the native minute prefix before the first future hour, and
  remaining hourly rain. The event counter is not itself today's rain. Gaps
  longer than **10 minutes** are unattributable; the shared **0.5** reset rule
  handles resets and ignores small dips and rebounds.
  Already observed accumulation remains a known lower bound if the live
  stream becomes stale; instantaneous observation anchoring expires separately.
- Parent hourly PoP is at least the largest contained native minute PoP;
  daily PoP includes every contained native minute probability, including the
  prefix. This remains necessary in timezones whose local midnight falls inside
  a canonical hour: a minute after midnight belongs to the next day even when
  its parent hour starts on the preceding day. Probabilities are
  **not** summed and hours are not assumed independent. Today becomes 100%
  occurrence once observed accumulation meets `pop_threshold_mm` (default
  **0.254 mm**, the NWS measurable-precipitation threshold).

Before fitting automatic rain selections, fewer than **5 distinct wet local
days** in the causal training data for that lead bucket triggers an uncalibrated
equal-weight provider mean for `pop`, `precip_mm`, and `precip_sum_mm`. Repeated
forecast vintages of one storm count as one day. This operational safeguard
prevents a mostly dry archive from licensing suppression of current rain;
five days is a minimum evidence guard, not a claim of calibration. Pins bypass
this guard. Explicit `predict --method` experiments also bypass reconciliation.
Guarded rainfall rows skip residual dressing and native-grid recalibration
before any score pools or fitted diagnostics are requested; eligible rows and
non-rain variables retain their existing uncertainty paths.

Fallback and changed reconciled fields name their actual calculation in `methods`
and `selection_reasons`. Changed values discard inherited quantiles and release
attribution because the prior model did not produce the adjusted value. A
reconciliation within absolute tolerance **1e-12** leaves the original value and
all its attribution unchanged; hourly releases are never synthesized into a
daily release. Hourly and daily release maps use the normalized emitted values:
finite values (including zero) can retain a release; null and nonfinite values
cannot. A cold-start blend with no scoreable training truth clears release IDs
and guard-loss bookkeeping, even when providers supply finite values.
Null normalized points omit inherited quantiles and their source; source labels
require usable emitted quantiles. Internal `FitDiagnostics` separately records
unavailable promoted fits by product, variable, and truth semantics, capturing
the selection after method/semantics validation and before rainfall guards.
The fitter records its actual unavailable branch: no provider forecast columns
or an empty supervised slice. Observed training facts distinguish missing/empty
matrices, absent finite truth, pending truth on already-issued rows, and finite
truth available only on later-issued archive rows. Pending truth takes precedence
when both exclusion types occur. Polling can help as live issuance advances;
repeating a fixed historical `--now` cannot admit future evidence. A rebuild is
not automatically required. Unexplained branches use unknown-history advice. The diagnostic also covers methods returning no
blend. Raw matrices remain local while each product fits, then only failed
promoted truth columns are aggregated once to resolve their cause. Successful
fits request no diagnostic truth scans. The context retains counts and records,
never training frames, performs no extra matrix reads, and is not serialized.

Promoted failures belong to that product snapshot: later unpromoted or successful
attempts do not erase them. Each failure keeps its actual branch and truth column
while waiting for resolution, so later attempt metadata cannot change its cause.
Output records are sorted and deduplicated by scope/cause. Unresolved empty-slice
attempts remain pending, without a provisional unknown-history diagnosis. The
compatibility availability flag includes them; reading `failures` before
resolution raises `RuntimeError`, naming the pending products and required
`resolve_training` step. Branchless unknown-history records are already final.
Internal callers must capture training before fitting and resolve after all fits
while raw history is local. Incremental resolution merges facts and aggregates
only truth columns not yet cached, once per snapshot. The raw matrix and issuance
cutoff must stay fixed until the next capture. Capturing a new snapshot resets
only that product's facts and failures. It remains
separate from rainfall effects. Archive absence and identity mismatches keep
their precedence; when identities match, the document names only the unavailable
fits, without claiming that all training or every forecast is unavailable.
Otherwise it states that no promoted release produced a finite hourly/daily forecast, rather
than asserting that no slice passed promotion gates.
Prediction-local `RainfallEffects` records a wet-day guard only
when it replaces a release-bearing selection on a fitted blend for a finite emitted field, and
records reconciliation only when a changed, previously finite field loses an
existing release. Changes within **1e-12**, missing releases, and nonfinite rows
record no loss. When no hourly or daily release remains, the degraded reason
names a guard that removed attribution first, then reconciliation that removed
attribution; otherwise the usual evidence diagnosis is retained. Labels alone
do not establish the cause of degraded serving. Native minute floors that fill
an unattributed null do not create a release or an attribution-loss event; the
usual evidence diagnosis remains visible.
Non-rain variables keep their existing selection and prediction paths.
