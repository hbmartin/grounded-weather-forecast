# Assessment of the comprehensive review (2026-12-16)

_2026-12-16. A claim-by-claim check of [the comprehensive project review](comprehensive-review-2026-12-15.md), made against the code at `bf1547e`, `config.toml`, the docs and the live data._

The review's data snapshot was `90ab694048c0946f`. This check used the rebuilt dataset `e03b442f232a6d07`, so small numeric drift is expected. The active release moved from `c540cb031df1cd55` to `7ed9b736456a2cdf`, but all 120 selections are identical.

## Verdict

The review is right about *what* is broken and often wrong about *why*.

- **Its numbers hold up.** Nearly every table reproduces, often exactly.
- **About a third of its mechanisms are wrong.** These include why `drift.md` missed weatherapi, why daily CQR is inert, why the daily e-process starves, and why the alignment vote flips.
- **Several of its remedies would cause harm:**
  - the literal orographic config key raises `ConfigError` in every job;
    - _Erratum (2026-12-16):_ the working form is `effective_at = 2026-12-01T00:00:00-08:00`, a timezone-aware timestamp ([configuration](../reference/configuration.md)).
  - CRPS-driven selection worsens the served point;
  - a cross-source MAD filter on wind would remove the best wind source.
- **Its live-quality picture rests on a thin sample.** It covers 8–14 valid days for hourly, 5 for daily (four of them in the 2026-12-01 atmospheric river), and 3 for daily precip (89 of 101 pairs from one dry day). `served_intervals.md` marks these cells "thin"; the review dropped that caveat.
- **Some defects are structural whatever the sample size:**
  - PoP is selected on MAE;
  - `seq_mcs` is anti-conservative;
  - weatherapi has been broken since 2026-11-13;
  - stormglass surface pressure leaks in;
  - additive grounding invents precip;
  - the dresser is pooled on summer residuals.

## Findings that changed the plan

### Drift detection was silently disabled

`reports/drift.py:_fast_deviations` builds deviations in numpy, so a missing value becomes NaN. A polars mean propagates NaN, and `drop_nulls()` does not remove it. Any source that provider QC partly nulls therefore gets a NaN z-score and can never raise a consensus alarm.

- About 60% of weatherapi's (issue, bucket) cells after its break were affected.
- Replayed with a NaN-aware mean, the tier fires on 2026-11-14 at z = 7–23.

The Page-Hinkley tier did flag weatherapi on temperature with the largest statistic of any source (1963, against a peer median of 600). The common-mode collapse then demoted it to a non-pageable note.

### weatherapi broke between 2026-11-13 08:10Z and 09:10Z

- Its current temperature jumped from 4.0 to 13.7 °C.
- Its humidity turned drier, and its wind and gusts collapsed.
- The request URL and the resolved location (`North Shore`, 34.268/−117.183) did not change on our side.
- 89% of its post-break temperature rows survived provider QC. The binding constraint was the 8 °C `min_deviation` floor, not `mad_k`.
- Dropping it from raw equal weight cuts December 12–24h MAE from 1.67 to 1.21 °C.
- Dropping nbm as well makes it *worse* (1.27). nbm is NBS MOS for KL35, about 660 m above the station: a location offset that grounding removes.

### stormglass pressure and weatherbit

- **stormglass.** The "sg" blend reports *surface* pressure out to about 126 h. The 3,500 leaked rows all occurred where only three pressure sources were present. The 402 responses are a free-tier daily quota (`dailyQuota=10`), not a lapsed subscription.
- **weatherbit.** It has a single archived fetch, from March. Because of it, no training row has every source present, so `inverse_covariance` can never fit.

### PoP is selected on MAE

Every selection path uses absolute error for PoP, contradicting [Methods: precipitation](../methods/precipitation.md):

- the DM loss;
- the board ranking;
- the reference fallback;
- the collapsed loss behind the MCS, e-process and retention;
- the live gate.

`analog_ensemble`'s 305,666 PoP predictions are exactly 0 or 1, because its point is the analog median. On 1–3h it carries a Brier score of 0.041, against 0.024 for `pop_platt`.

The live gate demoted these winners on Dec 6–11. However, live evidence pools only across identical code versions, so the next deploy reset it, and `analog_ensemble` served PoP again on Dec 16.

### `seq_mcs` is anti-conservative

The bets are predictable, so Ville's inequality holds for the conditional null it actually tests. The problem is that, with autocorrelated loss differentials, the adaptive bettor raises its stake in regimes that favour the candidate and cannot bet against it. Wealth therefore grows under zero mean skill.

- The best constant bet in hindsight reaches log-e 0.3–6 on pairs where the gate recorded 10–39.
- Negative-skill pairs pass: dew point 24–48h has skill −0.7% and e = 3.5×10³.
- A Monte Carlo of the exact code under zero-mean AR(1) differentials (n = 1500):

| Autocorrelation ρ | Chance of reaching e ≥ 10 |
|---|---:|
| 0.5 | 44.5% |
| 0.9 | 98.5% |

- The measured lag-1 autocorrelation of the collapsed differentials is 0.48–0.95.
- The candidate is also an argmin over about 38 methods, and each new pair replays history from the start.

Under `seq_mcs` there were 73 non-reference hourly promotions, against 42 under the block-bootstrap MCS.

### Precip intercepts invent rain

With bias-only additive grounding, each source's mean(y − x) at lead 0 is 2.2–5.9 mm, learned from 8 wet days that include the 166.9 mm storm. A dry consensus of 0.0 mm was therefore served as 4.399 mm on 2026-12-15. D8 and D9 carry 9.7 mm of pure intercept.

### The minutely 0–5m plan never serves

- The release promoted `minutely_persistence` for temperature at 0–5m, with a backtest MAE of 0.137.
- Serving skips every minutely plan when the hourly winner is `anchored_*`. Readers therefore received `anchored_hourly_blend`, with MAE 0.45 and bias +0.35 °C, over 709 verified minutes.
- Dew point, whose plan does run, had MAE 0.13 and bias 0.004.

### Station elevation

AbsPress against provider sea-level pressure implies a station elevation of 1,620–1,650 m. The confirmed value is 1,646 m; the configuration says 1,400 m.

Reducing with instantaneous temperature adds a diurnal artifact. A 12 h mean temperature cuts the station-minus-provider diurnal range from 4.3 to 1.5 hPa, close to the real tide of 1.48 hPa.

  - _Erratum (2026-12-21):_ that figure does not hold for a *trailing* 12 h mean, the only kind available at issue time. Over 59 days against five providers it leaves 3.6–4.3 hPa, and a trailing 24 h mean leaves 1.0–1.3. The code uses 24 h ([truth and QC](../methods/truth-qc.md)).

## Corrections to the review's other claims

| Review claim | Finding |
|---|---|
| "Every provider shifts +1.0 to +2.8 °C warmer" in winter | nbm shifts +0.27 and open_meteo +0.91 (Jul→Dec). The shift is daytime-only, consistent with summer sun on the station rather than winter cold-pooling. |
| "December is about 3× windier" | Provider wind did not rise. The station-to-provider ratio went from 0.06–0.085 to 0.19: an exposure change at the anemometer. |
| Daily CQR is dead because dressing runs first | Dressing and CQR touch disjoint rows, so order is irrelevant. CQR is inert for temperature and precip because the daily winners are point-only reference fallbacks. |
| Score files repeat JSON strings on every row | Those columns are dictionary-encoded (0.3%). The bytes are `quantiles_json` (57.6%), `y_pred` (21%) and `lead_hours` (16%). |
| `truth-qc` sees only 41.7 h because of `limit=500` | The API returns its full 7-day retention; the limit never binds. |
| The DM HAC cap of 47 is the problem | The real defect is at short leads: zero HAC lags at 0–1h and one at 1–3h. |
| visual_crossing's votes flip dew point alignment | Dropping visual_crossing still selects `inst`; every source's long leads drive it. |
| 51.7% of hourly rows are past the served 96 h | The figure is 72.4% of matrix rows and 70.6% of score rows. Truncate scoring, not the matrix, because D3–D10 daily features need long hourly leads. |
| Phase 4 reaches under 30 minutes | Not supported. Scope cuts plausibly give 3–5×. Incremental per-fold evaluation is the missing lever. |

## Action list

The 18 actions are tracked in the implementation plan:

| # | Action | # | Action |
|---|---|---|---|
| 1 | Exclude weatherapi, stormglass pressure and weatherbit | 10 | Causal offline evaluation and redesign of the residual dresser |
| 2 | Fix the drift NaN bug | 11 | EWMA hierarchical shrinkage |
| 3 | Serve minutely persistence | 12 | Incremental evaluation |
| 4 | Switch to `rule = "mcs"` | 13 | Score hourly ≤96 h only |
| 5 | Brier for PoP | 14 | Prune never-selected methods |
| 6 | Zero-preserving precip grounding | 15 | Cache report summaries |
| 7 | Identity of evidence | 16 | A run ledger that records failures, plus storage preflight |
| 8 | Dependence-aware DM and MCS | 17 | Retire the expired shadow stack |
| 9 | Pressure reduction at the confirmed elevation | 18 | Truth-QC on persisted neighbours |
