> **Historical working notes (2026-12-16).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. The published synthesis is in [Review assessment (2026-12-16)](../docs/research/review-assessment-2026-12-16.md).

assessment of comprehensive-review-2026-12-15.md

Bottom line

The review is right about what is broken but often wrong about why, and several of its fixes would cause harm or break things.

- The numbers are mostly real. Nearly every table reproduces from the data, often exactly.
- About a third of the explanations are wrong or attributed to the wrong cause. Examples: why drift.md missed weatherapi, why CQR is inert, why the daily e-process starves, and why the alignment vote flips.
- Some fixes would do damage. The literal orographic config key breaks every job. CRPS-based selection worsens point accuracy. A MAD filter on wind would remove the best wind source.
- It misses several issues as serious as the ones it lists. The most important is a NaN bug that has silently disabled drift detection.
- "Failing on all three axes" is overstated in magnitude, not direction. The live evidence covers 8–14 valid days for hourly, 5 for daily (4 of them during the atmospheric river), and 3 for daily precip (89 of 101 pairs from one dry day). served_intervals.md marks the daily cells "thin" and prints confidence intervals; the review dropped both. Some defects are structural regardless of sample size: PoP scored on MAE, the anti-conservative seq_mcs, the weatherapi break, the stormglass leak, phantom precip, and summer-trained dressing.

How I checked:
- Six independent read-only passes, one per area, plus my own checks of the most surprising claims: the drift NaN bug, the CQR/dressing overlap, the parquet column sizes, the promotion rule, the analog median, the DM lag formula, the 96h cap and elevation_m.
- The live jobs run this working tree (bf1547e).
- The active release moved to 7ed9b736, but all 120 of its selections are identical to the reviewed c540cb03. The dataset was rebuilt after the review, so expect small numeric drift.
- One agent made 4 anonymous requests to api.weather.gov for public airport stations to test the pagination claim. No site coordinates were sent.
- Scripts are in (local temporary scratchpad, not committed) (one agent-* folder per area).

---

1. Evidence tables (§2)

| Claim | Verdict | What the evidence says |
|---|---|---|
| Monthly truth table, outages | Confirmed | Outages are still happening: daily truth coverage on Dec 14–16 is 0.42 / 0.55 / 0.27. |
| 166.9 mm atmospheric river is real | Confirmed | The counter rose smoothly, pressure fell, and providers forecast 143–253 mm. This one day is 43% of all valid-day rain. |
| "December ~3× windier" | Wrong cause | Providers' wind did not rise. The station-to-provider ratio went from 0.06–0.085 to 0.19, which points to a change in anemometer exposure: truth-side, not weather. |
| 31.1% hourly loss under mean semantics | Arithmetic confirmed, cause misread | 495 of the 1,131 lost hours are July 2025, when the logger ran at about 8 samples/h. The trade-off is documented in ADR 0003. |
| Zero station QC flags | True, but harmless | There is no evidence of missed bad data. Flatline checks would be wrong for calm wind and a dry rain counter. The one worthwhile addition is an up-spike guard on rain_counter. |
| §2.2 served-interval table | Mostly confirmed | The "Pairs" column mixes point pairs with banded pairs. The dew-point |bias|/MAE figure is wrong (4–83%, not 84–86%). |
| "Every provider shifts +1.0 to +2.8 °C warmer" | Wrong | Jul→Dec: nbm +0.27, open_meteo +0.91. The shift is daytime-only (09–17h moved from −1..−2.5 to +1.1..+1.7), while nights moved the other way. That contradicts "nocturnal cold-pooling" and points to the station overheating in summer sun (truth-side). |
| nbm cold by −3.3 to −4.8 °C | Confirmed, but it's a location offset | The collector's "nbm" is the NBS MOS forecast for KL35 (Big Bear airport, about 660 m higher). Grounding removes that. Don't drop nbm. |
| weatherapi break | Confirmed, serious | Onset is Nov 13 between 08:10 and 09:10Z. It is not +6–10 °C "every single day": Nov 28, Nov 29 and Dec 11 were +3.4 to +5.1. |
| "Valley-floor grid switch" | Speculation | Our request and weatherapi's resolved location (North Shore, 34.268/−117.183) are unchanged. Its humidity, wind and gust changed at the same moment too. |
| Runtime 10–13.5 h/day | Partly true | That is the latest cycles. The 30-day median of backtest plus report is about 5.7 h, but the trend is steep: backtest went from 2.2 h to 8.5 h in a month. |
| Repeated JSON strings bloat score files | Wrong | Those columns are dictionary-encoded and cost 0.3%. I measured the bytes: quantiles_json 57.6%, y_pred 21%, lead_hours 16%. |

---

2. P0.1: providers, provider QC and drift detection

weatherapi is the most urgent real problem, but the review misdiagnoses why every guard missed it.

- Provider QC. 89% of post-break rows survived. What binds is the 8 °C min_deviation floor, not mad_k: surviving values sit a median 6.3 °C from consensus. The "98% rejected on Dec 12" figure is a 55-row slice; across all Dec 12 rows, 35.6% were rejected.
- drift.md missed it because of a NaN bug, not the 3-day vs 21-day window. I verified this.
  - reports/drift.py:157-188 builds deviations in numpy, so a missing value becomes NaN.
  - Polars group_by().mean() returns NaN if any value in the group is NaN, and .drop_nulls() doesn't remove NaN.
  - So any source that QC partly nulls gets NaN z-scores and can never alarm. About 60% of weatherapi's cells were affected, and 98% of nbm's.
  - Replayed with a NaN-aware mean, it fires on Nov 14 at z = 7–23.
  - The window critique applies only after about Dec 2.
- The Page-Hinkley residual tier did fire. weatherapi had the largest statistics of any source. _collapse_common_mode then demoted them to non-pageable notes, because 10 of 11 sources alarmed together.
- "Drop weatherapi + nbm → MAE 1.63 → 1.21": wrong attribution. The whole gain comes from weatherapi (1.67 → 1.21). Also dropping nbm makes it worse (1.27).
- Raw equal-weight is not what's served. Served temperature at 24–96h comes from the EWMA-daily-grounded blend, which partly learns a constant offset once truth returns.
  - My rough estimate (not measured): weatherapi still accounts for a few tenths of a °C of the +1.5 °C served 24–48h bias by mid-December, and more in early December.
  - The rest is the seasonal daytime shift and grounding memory. Measuring this split would be worthwhile.
- stormglass pressure: confirmed exactly. There are 3,500 leaked rows, all when only 3 pressure sources were present. The config.toml:44 comment is wrong rather than stale: the 402 responses are a free-tier daily quota (dailyQuota=10), not a lapsed subscription. Stormglass reports surface pressure up to about 126h and sea-level pressure after.
- weatherbit causes real harm the review didn't spot. Its single March fetch counts as "observed", so no training row has every source present, and inverse_covariance can never fit (0 complete rows). That is why invcov covers 0.6–4.5% of rows everywhere.
- Missing MAD filters: true, but adding one for wind would be wrong. Every provider reads +3 to +5.7 m/s above the sheltered anemometer. Since the break weatherapi is the wind outlier and the closest to truth, so a filter would null it for the wrong reason. Fix the stale comment instead.

My view of the remedies:
- Do:
  - Exclude all weatherapi variables.
  - Exclude stormglass_sg:pressure_sea_hpa.
  - Exclude weatherbit on the grounded side; the collector setting alone won't remove its archived rows.
  - Bundle these into one config change, because every edit changes the config fingerprint and forces a full re-backtest.
- Optional: the [940, 1060] pressure bounds are safe at this site but redundant once stormglass pressure is excluded. If you add them, put them in config.toml, not the shared default.
- Low value: min_sources = 3.
- Auto-quarantine: fix the NaN bug first. Consensus alarms currently fire on 0.2–0.4 °C shifts, so a quarantine triggered on z alone would fire on noise. Gate it on effect size and persistence, and require manual release. No provider quarantine mechanism exists today.

---

3. P0.2: PoP promoted on MAE, not Brier — the review's strongest claim, fully confirmed

- Every selection path uses absolute error for PoP. The docs say the opposite: docs/methods/precipitation.md:89 says "PoP is scored by Brier… never by MAE".
- "mae == brier proves binary output" is mathematically sound, because (p−y)² ≤ |p−y| holds row by row.
- The data confirm it: analog_ensemble's 305,666 PoP predictions are exactly {0, 1}.
  - The cause: the point forecast is the analog median (blenders/analog.py:151, verified).
  - gbm_quantile is 90% zeros, and idr_bucket_dcp is constant 0 in 7 of 10 buckets.
- Missing context — the live backstop resets on every deploy.
  - The live gate did demote these winners on Dec 6–11.
  - But live evidence pools only across releases with an identical code_version (serve/selection.py:527-591).
  - So every deploy resets it, and analog_ensemble was serving PoP again at 15:45Z today.
- Remedy: yes.
  - Brier already exists on the board (rmse² = Brier for PoP) and in served_quality (live_rmse).
  - The real work is threading a per-variable loss through collapsed_loss_frame (which also feeds the e-process and incumbent retention), the reference fallback, the ranking and the live gate.
  - Also make probability point forecasts the predictive mean (fraction of wet analogs), not the median.
  - Brier won't rescue daily PoP: there are only 34–39 days.

---

4. P0.3: the seq_mcs e-process — right conclusion, imprecise theory, and worse than stated

- The theory needs correcting. The bets are causal: λ and the scale use only past valid times. Ville's inequality holds, but only for a conditional null. The real defect is that the documented null (marginal mean skill) is much broader than what is tested. With autocorrelated differentials, the ONS bettor raises λ in regimes favouring the candidate and can't bet against it, so wealth grows under zero true skill.
- The empirical evidence is strong.
  - The six e-values reproduce exactly.
  - The best constant bet in hindsight reaches only log-e 0.3–6 on five of them, against the 10–39 achieved.
  - Negative-skill pairs pass the gate (dew point 24–48h: −0.7% skill, e = 3.5×10³).
  - A Monte Carlo of the exact code under zero-mean AR(1) differentials:

┌───────────────────┬──────────────────────────────────────┐
│ Autocorrelation ρ │ Chance of reaching e ≥ 10 (n = 1500) │
├───────────────────┼──────────────────────────────────────┤
│ 0.5               │                                44.5% │
├───────────────────┼──────────────────────────────────────┤
│ 0.9               │                                98.5% │
└───────────────────┴──────────────────────────────────────┘

- The promotion threshold is 1/α = 10 (eprocess.py:8), and the measured lag-1 autocorrelation is 0.48–0.95.
- Another flaw the review missed: the candidate is the argmin over about 38 methods, and every new pair replays history from t = 0. Ville's inequality only covers pairs specified in advance.
- This is the live rule (config.toml:138). The 2026-08-07 comment justifying it ("~40 log units vs the threshold") describes the symptom, not evidence.
  - Under seq_mcs there are 73 non-reference hourly promotions; under MCS, 42.
  - 18 of the 31 disagreements are in served buckets, 7 of them PoP.
- Daily starvation: facts right, cause wrong. The binding constraint is 34–39 scored days with weak signals. The running-max scale costs a little power, resets are harmless (deterministic replay), and pooling D3–10 adds no days.
- Remedies.
  - The interim fix is config-only: rule = "mcs".
  - Block-aggregated e-processes have almost no power at long leads (6–7 blocks at 240h+).
  - MCS over all candidates is the honest fix, but promotions would fall to 18 (12 with 24h blocks). That means much more reference fallback, so reference quality starts to matter a lot. Prune bit-identical candidates first.

Multiplicity and dependence (P1.5.1–2):
- BH, e-BH and winner-curse adjustments are report-only: confirmed.
- The DM HAC cap of 47 is the wrong target.
  - DM is display-only under seq_mcs, and raising the cap barely moves p.
  - The real DM bug is at short leads. I verified the formula: horizon = int(lead_lo) + 1, so 0–1h gets zero HAC lags and 1–3h gets one, despite autocorrelation of about 0.5–0.6.
  - Example: PoP 1–3h goes from p = 0.017 to 0.335 with proper lags.
- The aggregate row weighting is display-only.
- A related inconsistency the review missed: the board ranks on per-row MAE while the gates use per-valid-time losses, and the two can disagree in sign.

---

5. P0.4: uncertainty and dressing

- Probabilistic metrics are display-only: confirmed, but the leverage is overstated.
  - Three of the four emos examples are in buckets beyond 96h, which are never served.
  - Within the served horizon, only 10 of 56 slices have winners with native quantiles. About 82% of served slices get dressed bands.
- CRPS selection as proposed would hurt the point forecast.
  - A coverage-guarded CRPS pick costs a median +13% point MAE (pressure 48–96h: +15%).
  - CRPS isn't comparable across 6-level and 19-level quantile grids, and the references are point-only.
  - Better: keep the point on MAE and calibrate the band separately, or use CRPS only to break ties between methods whose MAE can't be told apart.
- daily = "cqr" is "dead": the effect is real, the mechanism is wrong. I verified this: dressing fills only rows with empty quantiles (dressing.py:185), and CQR touches only rows that have them (recalibration.py:339). They never overlap, so call order is irrelevant. CQR does run on daily PoP. It is inert for daily temperature and precip because 15 of 20 daily slices fall back to point-only references, which links straight back to §4.
- ResidualDresser: confirmed, and it is the core calibration problem.
  - The pool is heavily pseudo-replicated: 1,653 rows from 39 days.
  - The daily Tmax pool's mean residual is +1.285 (summer) against −0.52 in December, which is exactly why realized values fall below q05.
  - "q25 above the point" is the documented asymmetric design.
  - The dresser serves about 82% of slices yet has no offline evaluation at all.
- Phantom precip: confirmed and still live. Every provider forecast 0.0 mm for D0, but per-source additive grounding learned 2.2–5.9 mm from 8 wet days. The result:

┌─────────────────────┬───────────────┬─────────────────────────────────────┐
│ Served row (15:45Z) │     Value     │         Source of the value         │
├─────────────────────┼───────────────┼─────────────────────────────────────┤
│ D0                  │      4.399 mm │ grounding offset on a dry consensus │
├─────────────────────┼───────────────┼─────────────────────────────────────┤
│ D8, D9              │ 9.733 mm each │ pure intercepts                     │
└─────────────────────┴───────────────┴─────────────────────────────────────┘

- The config.toml:147-163 rationale assumed a dry archive.
- The wet-day guard passes because 8 ≥ 5.
- "Preserve quantiles through reconcile_daily_rain": I disagree. The old band belongs to a different point, and hourly quantiles can't be summed. Either dress the reconciled sum from its own residuals or leave it unbanded.
- Recency weighting is the right direction but not a free win. A retrospective 21-day half-life improved wind coverage from 83% to 94% but worsened temperature from 77% to 66%, because the regime flipped on Dec 14–16. It needs:
  - decay by calendar day, with a minimum number of effective days;
  - online adaptive coverage control;
  - and "collapse per valid_time" must mean weighting each valid time 1/k, not averaging, because averaging shrinks the spread.

---

6. P0.5: pressure reduction and truth-QC

- Pressure reduction: right in substance; I'd call it P1, not P0.
  - The −0.853 correlation doesn't reproduce as stated: −0.31 across all leads, −0.63 under 24h, −0.83 to −0.96 within summer months.
  - Re-reducing with a 12h or 24h mean temperature cuts the diurnal range from 4.32 to 1.49 hPa, which matches the real atmospheric tide of 1.48.
  - It erases harmonic grounding's advantage (gap 0.69 → 0.03 hPa). So the review is right that harmonic wins pressure by fitting the artifact.
  - Reject the constant-T / altimeter option. It swaps the diurnal artifact for a seasonal one of about 5 hPa.
- New finding — the station elevation may be wrong.
  - AbsPress implies a station elevation of 1,620–1,650 m, while config.toml:8 says elevation_m = 1400.0. Either that or AbsPress reads 20–23 hPa low.
  - The docs blame the console's RelPress calibration, but the pipeline reads AbsPress, and RelPress's offset changed on Dec 12 with no step in truth.
  - Resolve this before changing the reduction, so the pressure truth series breaks only once. The same fix won't remove the served pressure bias, which comes from a seasonal drift in the offset and needs adaptive grounding.
- truth-QC: "500 obs cover 41.7 h" is wrong.
  - The live API returns exactly 7 days (KSBD: 246 obs), so the limit never binds. Pagination is irrelevant; persisting observations locally is the real fix.
  - With only 7 days, the radiation-shield fit is structurally impossible and SNHT is practically dead.
  - The −3 to −4 °C "drift" is likely a comparison artifact: valley METARs at 250–350 m, lapse-adjusted at a fixed 6.5 K/km over about 1.1 km, plus the possible elevation error. If you persist observations without fixing the consensus (similar-elevation neighbours, daytime only, verified elevation), the tripwire will fire constantly.

---

7. P1.1–P1.3: blenders, registry and features

What actually serves. 25 methods serve some slice; 3 win only in unserved buckets (beyond 96h); 23 are never selected. A bug in a never-selected method matters far less.

Item: EWMA decays per verified day
Verdict: True but intentional and documented (grounding.md §3)
My take: The review's "0.042" arithmetic is wrong (about 0.25 under calendar decay, because the normalizer
  decays too). Served impact is small apart from weatherapi. Missing hierarchical shrinkage matters more:
  warm-up shrinks toward the raw forecast (pressure MAE 17.2 hPa in July), which biases the aggregate board
  against EWMA on pressure.
────────────────────────────────────────
Item: Heads hard-coded to AffineGrounding
Verdict: Partly true
My take: Most heads accept a base_factory; only raft and the experts are hard-coded. EMOS already uses
  45-day recency weights. Don't rewire wholesale: EWMA is worse for wind, gust, precip and pressure.
────────────────────────────────────────
Item: Anchored is identical to its base beyond 24h
Verdict: Confirmed
My take: The served values are the same, so the harm is only skill misattribution, wasted compute and
  release churn. Fix: drop bit-identical predictions per slice and keep the simpler method.
────────────────────────────────────────
Item: EMOS σ collapse
Verdict: Depends on the variable
My take: For temperature σ collapses, but 0% of ≤96h rows have zero spread. For humidity σ explodes (25
  %RH). EMOS is the best-calibrated head on temperature at served leads (cov90 0.90–0.94), and is never
  served only because selection uses MAE.
────────────────────────────────────────
Item: Conformal PID
Verdict: Confirmed, never served
My take: Missed: its base is fit on only 70% of the training rows, so it is worse than its own base.
────────────────────────────────────────
Item: IDR clamp
Verdict: Confirmed; "leakage" overstated
My take: It is served on wind 1–48h, where working in level space is an advantage (MAE 0.18–0.21 vs 0.79).
  Add residual-space IDR as a variant, not a replacement.
────────────────────────────────────────
Item: GBM level-space
Verdict: Confirmed, unserved
My take: Missed: the served gbm_residual keeps doy_sin/doy_cos, which carry the same unseen-season risk.
────────────────────────────────────────
Item: Harmonic
Verdict: Confirmed
My take: Root cause: the ridge λ = 1 isn't scaled by n.
────────────────────────────────────────
Item: Seamless intercept penalty
Verdict: True but negligible
My take: —
────────────────────────────────────────
Item: Ungrounded combiners "dead"
Verdict: Misleading
My take: trimmed_mean and cluster_equal_weight serve precip, where being ungrounded is correct.
────────────────────────────────────────
Item: Registry counts (51 / 48 / 9 / 11)
Verdict: Confirmed
My take: Docs are stale. The proposed cut to 18–20 would drop about 10 current winners. About 11
  never-selected methods are safe to prune.
────────────────────────────────────────
Item: "177 ensemble members sit idle"
Verdict: Rhetorical
My take: I checked: ensembles.parquet stores per-model summaries for 4 models (mean, sd, p10–p90,
  exceedance), not members. The bottleneck is selection, not features; EMOS already uses ensemble sd.

---

8. P1.4–P1.5 and P2: pipeline, serving skew and operations

Data pipeline:
- path__nbm at 0%: confirmed. Normalizing by cadence is fine for 3-hourly NBM but risky for 6-hourly met_norway, whose samples miss the afternoon peak. Better: ingest NBM's native daily max/min.
- ewagg__ on D0: not a demonstrated defect. The only consumer gets coverage_frac and serves no daily slice, and gating at 0.8 would null almost every D0 row. The real gap is that D0 has no observed-so-far feature; a max(observed so far, remaining forecast) construction would fix it.
- Ensemble claims: the backfill join rate is by design and documented, the poll gaps are historical (Aug–Sep), and the Jensen issue is documented with a consumer that is never selected.
- Alignment: "visual_crossing outvotes" is wrong; dropping visual_crossing still gives inst. The proposed Phase 4.4 fixes contradict each other: restricting to ≤96h flips dew point to mean and its ~30% truth loss. "MAE alongside r" is unsound, because raw MAE is confounded by bias.
- Orographic prior: confirmed not enabled. The roadmap's effective_from key is wrong — the parser requires effective_at (config.py:835), so following the roadmap literally raises ConfigError in every job.
- [neighbors] unconfigured: confirmed. Enable it soon, because neighbour history only accumulates from the day ingestion starts.

Serving skew:
- Minutely skew: confirmed, and the cheapest clear win in the review.

┌──────────────────────────────┬─────────────────────────────────┬───────┬───────┐
│                              │             Method              │  MAE  │ Bias  │
├──────────────────────────────┼─────────────────────────────────┼───────┼───────┤
│ Promoted for 0–5m            │ minutely_persistence (backtest) │ 0.137 │     — │
├──────────────────────────────┼─────────────────────────────────┼───────┼───────┤
│ Actually served              │ anchored_hourly_blend           │  0.45 │ +0.35 │
├──────────────────────────────┼─────────────────────────────────┼───────┼───────┤
│ Dew point (its plan did run) │ —                               │  0.13 │ 0.004 │
└──────────────────────────────┴─────────────────────────────────┴───────┴───────┘

- The skip is intended in the code's docstring but contradicts ADR 0002.
- Physical incoherence: confirmed. The review missed a larger +3.9 hPa jump at hour 23→24, where the method switches. The RH vs Magnus gap is systematic (median +3.5 points).
- The ">96h is 51.7%" figure is wrong: it is 72.4% of matrix rows and 70.6% of score rows.
  - Pitfall: truncate scoring, not the matrix. D3–D10 daily features need long hourly leads, and daily_path_extreme (serving temp_min D3–4) would abstain.
  - Bucket shrinkage and GBM train across all leads, so re-validate after the change.

Operations:
- Rain counter: the 1.27 mm figure is exact but only 0.33% of rain. The hourly failure mode never happened. The review missed a daily undercount: Dec 2 was 17.5 mm against 18.0 mm implied by the counter. totalrain isn't in the station DB, so switching needs a collector change. Low priority.
- "27% core / 73% scaffolding": the categories are crude. A fairer split is about 37–41% modelling/serving/evaluation and about 60% ops. My own commit analysis supports the review's direction: of 87 commits in the window, about 6 touched forecasting; 23 were interval-override/H6 diagnostics and 16 were score quarantine/receipts; blenders and dataset got about 1.6k of 37.7k added lines.
- Shadow stack: confirmed expired. Retirement pitfall: the installed hourly-predict-publish.py imports run_shadow_child at import time, so retire the wrapper and its helpers together or hourly predict breaks.
- 6.4 GB in data/scores: this is the retention policy working as designed, not a pruning failure.
- "<30 min" target: unsupported. Scoring only ≤96h, pruning about 11 methods and caching reports plausibly gives 3–5×, i.e. about 2–3 h. The missing lever is incremental evaluation (next section).

---

9. What the review missed (most important first)

1. The drift NaN bug. It silently disabled the consensus tier, and its tests only use complete matrices.
2. Whole-repo code_version as the evidence key. This one design choice causes three problems the review lists separately:
   - full 6.5 h re-backtests for unrelated commits (ed807 vs dbd52: same dataset, same 106M rows);
   - the live-gate demotion backstop resetting on every deploy (how analog PoP came back);
   - the e-process resets.
3. Station elevation vs AbsPress (an implied 1,620–1,650 m). It touches pressure truth, the truth-QC lapse adjustment and the docs.
4. The truth side causes a lot of the "provider bias": summer daytime sun on the station, seasonal anemometer exposure, and additive grounding being the wrong shape for wind.
5. Bands disappear silently while the status still reads "ready", so coverage is measured on a non-random subset. PoP also gets dressed or CQR'd bands (e.g. pop 0.09 published with [0.034, 0.94]).
6. weatherbit makes inverse_covariance ineligible everywhere.
7. The DM test has no HAC correction at 0–1h; the e-process uses a hindsight-selected candidate and replays history.
8. runs.parquet doesn't record failed or killed heavy runs, and backtests fail late. The Dec 14 PermissionError surfaced after 6.4 h; a storage preflight would catch it.
9. Station uptime itself. The ObserverIP hangs drive most of the thin evidence, the outage-memory effects and the blind QC. A hardware watchdog that power-cycles the receiver may be the highest-leverage robustness fix, and it isn't code.

---

10. My recommended order (not the review's)

Now (config-only or tiny changes):
1. Exclude weatherapi (all variables), stormglass_sg:pressure_sea_hpa, and weatherbit, in one config change.
2. Fix the drift NaN bug.
3. Let the promoted minutely plan serve 0–5m.
4. Set [promotion].rule = "mcs" as an interim measure. Expect more reference fallback.

Next (small, high-value code):
5. Brier for PoP end to end, with a predictive-mean point for probability targets.
6. No additive grounding on precip amounts; keep zero-consensus rows at zero.
7. Key live and evidence identity by method-relevant code, not the whole repo.
8. Fix the DM short-lead lags.

Then:
9. Verify the station elevation, then switch the pressure reduction to a 12h/24h mean temperature (one truth break).
10. Build a causal offline evaluation of the dresser before redesigning it, then recency weighting with adaptive coverage. Stop dressing PoP.
11. EWMA hierarchical shrinkage toward the static intercept.

Ops:
12. Incremental evaluation.
13. Score only ≤96h hourly, keeping the matrix.
14. Prune about 11 never-selected methods.
15. Cache report results.
16. Make runs.parquet record failures, and add a storage preflight.
17. Retire the shadow stack (together with the installed wrapper).
18. Persist neighbour observations, but fix the truth-QC consensus before trusting its tripwire.

Skip or rework from the review's roadmap:
- CRPS-driven selection
- MAD filter on wind
- ewagg__ 0.8 gate
- dropping nbm
- the altimeter reduction
- preserving quantiles through rain reconciliation
- wholesale rewiring of heads onto EWMA
- the literal effective_from key
- truncating the hourly matrix at 96h
