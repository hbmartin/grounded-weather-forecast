# Combination and blending

Once sources are grounded, they must be combined. This page gives every
registered combiner as implemented. Symbols follow [notation](notation.md); the
narrative case for the design is [Theory §4.2](../theory.md#42-blending-the-modest-hard-fought-win).

---

## 1. The availability algebra

*Implemented in: `blenders/protocol.py::renormalize_weights`, `masked_average`*

Every weighting scheme in this system produces a weight vector over *all* sources
and then renormalizes over the ones actually present in each row:

$$w_{ti} = \frac{w_i\,a_{ti}}{\sum_j w_j\,a_{tj}},
\qquad
\hat{y}_t = \sum_i w_{ti}\,x_{ti}$$

with the row set to `NaN` when $\sum_j w_j a_{tj} = 0$. This is not
error-handling bolted on; it is why ragged provider horizons need no special
casing anywhere else in the codebase. A source outside its horizon has
$a_{ti} = 0$ and simply drops out of that row's normalization.

Two shared finalizers close every path:

- **`finalize_point`** — clips `TargetKind.PROBABILITY` outputs to $[0,1]$, then
  clamps to the variable's declared `minimum`/`maximum`.
- **`finalize_quantiles`** — applies **monotone rearrangement** (row-wise
  `np.sort`) before the same clamps. Rearrangement never worsens a proper scoring
  rule, so it is free insurance against a fitted head emitting crossed quantiles.
  *Every* quantile emitter routes through it.

---

## 2. The diversification ceiling

Before any weighting scheme, the question of how much averaging can possibly buy.
For $k$ sources with equicorrelated errors of correlation $\rho$ and common
variance $\sigma^2$:

$$\operatorname{Var}\!\left(\frac{1}{k}\sum_i e_i\right)
= \frac{\sigma^2}{k}\bigl(1 + (k-1)\rho\bigr)
= \sigma^2\left(\frac{1}{k} + \left(1 - \frac{1}{k}\right)\rho\right)$$

Defining $k_{\text{eff}}$ as the number of *independent* sources giving the same
variance reduction:

$$\frac{\sigma^2}{k_{\text{eff}}} = \frac{\sigma^2}{k}\bigl(1 + (k-1)\rho\bigr)
\quad\Longrightarrow\quad
k_{\text{eff}} = \frac{k}{1 + (k-1)\rho}$$

As $k \to \infty$ this tends to $1/\rho$ — a hard ceiling independent of how many
providers you add. At $\rho = 0.51$ the ceiling is under 2. Most consumer weather
APIs repackage the same handful of global NWP models, so $\rho$ is structurally
large, and **this is the quantitative reason grounding matters more than
weighting**: no convex combination can remove a bias every source shares.

The error correlation matrix is reported by `reports/correlation.py` and rendered
in dashboard zone D.

---

## 3. Linear weighting schemes

| `method_id` | Class | Weights | Key constants |
|---|---|---|---|
| `equal_weight`, `grounded_equal_weight`, `affine_equal_weight`, `grounded_median_equal_weight` | `combine.GroundedEqualWeight` | $w_i = 1/k$ over available sources | — |
| `inverse_mse`, `inverse_mae` | `combine.InverseErrorWeights` | Bates–Granger, below | `_MIN_LOSS = 1e-6`, `_MIN_ROWS_PER_SOURCE = 12` |
| `trimmed_mean`, `grounded_trimmed_mean` | `trimmed.TrimmedMean` | symmetric trimmed mean | `TRIM_FRACTION = 0.2` |
| `inverse_covariance` | `invcov.InverseCovariance` | GLS, below | `_MIN_COMPLETE_ROWS = 30`, cap $2/k$ |
| `cluster_equal_weight` | `cluster.ClusterEqualWeight` | de-duplicate, then equal weight | threshold 0.9, `_MIN_OVERLAP = 24` |
| `damped_grounded_equal_weight` | `damped.DampedBlend` | shrink toward climatology | `_ALPHA_GRID` = 21 points |
| `precip_sparse_shrink` | `sparse_shrink.SparseShrink` | count-based shrinkage | $k_{\text{pseudo}} = 2.0$ |

### Bates–Granger inverse-error weights

$$w_i \propto \frac{1}{\frac{1}{n_i}\sum_t |e_{ti}|^p},
\qquad p = 2\ (\texttt{inverse\_mse}),\quad p = 1\ (\texttt{inverse\_mae})$$

fitted per lead bucket, then renormalized per row over availability. Correlation-
ignoring by design (Timmermann's argument: error covariances are too hard to
estimate to be worth estimating). A source with fewer than
`_MIN_ROWS_PER_SOURCE = 12` training rows is not dropped — it is assigned the
*worst observed loss*, so it participates weakly rather than being silently
excluded from a slice it might genuinely serve.

### Inverse covariance — the counterfactual

`inverse_covariance` exists to *test* Timmermann rather than assume him. It is
the minimum-variance (GLS) portfolio,

$$w \propto \Sigma^{-1}\mathbf{1}$$

with $\Sigma$ the Ledoit–Wolf-shrunk error covariance, implemented explicitly:

$$
S = \tfrac{1}{n}X_c^\top X_c,
\qquad
T = \mu I \ \text{ with } \ \mu = \tfrac{\operatorname{tr} S}{k},
$$
$$
d^2 = \|S - T\|_F^2,
\qquad
\bar{b}^2 = \frac{1}{n^2}\sum_t \bigl\|x_t x_t^\top - S\bigr\|_F^2,
\qquad
\delta = \min\!\left(1, \frac{\bar{b}^2}{d^2}\right),
$$
$$
\hat{\Sigma} = \delta\,T + (1 - \delta)\,S
$$

Raw GLS weights can be large and negative — an unbiased-but-wild portfolio. They
are clipped at 0 and projected onto the **capped simplex** with cap $2/k$.
`_capped_simplex` fixes over-cap entries and redistributes the remainder among
the free entries, iterating at most $k$ passes; a plain clip-then-renormalize can
push an already-capped weight back over the ceiling.

Requires ≥ 2 observed sources and `_MIN_COMPLETE_ROWS = 30` complete rows, else
abstains with `NaN`.

### Trimmed mean

Drop $\lfloor 0.2\,k_{\text{avail}} \rfloor$ from each end of the row's sorted
available values and average the rest. Robustness with **zero estimated
parameters** — it cannot overfit, which makes it a genuinely informative
competitor rather than a strawman.

### Cluster equal weight

Greedy correlation clustering on training errors: sources whose error correlation
exceeds 0.9 are near-duplicates, so keep the lowest-MAE member of each group and
equal-weight the survivors. This attacks $k_{\text{eff}}$ directly rather than
accepting it. `_MIN_OVERLAP = 24` shared rows are required to estimate a
correlation; an *unestimable* $\rho$ never counts as duplication — the failure
mode must be "keep both", not "silently drop a source we could not compare".

### Damped blend

$$\hat{y} = \alpha\,\text{base} + (1 - \alpha)\,\text{climatology}$$

with $\alpha$ chosen per bucket by **direct MAE grid search** over
`np.linspace(1.0, 0.0, 21)`, then EB-shrunk like any other bucket state. The grid
is ordered *descending* so that argmin ties resolve to $\alpha = 1$ — i.e. ties
go to "do not damp". At long lead the optimizer discovers on its own that a
forecast should decay toward climatology; this is Monhart et al.'s
lead-dependent correction, learned rather than imposed. It is also one of the
three default leaderboard references.

For precipitation amounts (`contracts.py::PRECIP_AMOUNTS`) a base of exactly
zero is served as zero (`damped.py::_damp`): $\hat{y} = 0$ wherever
$\text{base} = 0$, and the formula above elsewhere. The harmonic climatology of
an amount is positive, so without the zero case any $\alpha < 1$ would turn the
ratio-grounded dry consensus back into rain. A row with no base value at all
(no provider) still falls back to climatology.

The $\alpha$ search scores the residual form
$\operatorname{mean}|\alpha(\text{base} - y) + (1 - \alpha)(\text{climatology} - y)|$
for every target (`damped.py::_residual_losses`), amounts included. For an
amount this is not exactly what is served. A zero-base row is served as zero
at any $\alpha$, but its residual $|(1 - \alpha)\,\text{climatology} - y|$
still shapes the fit. With dry truth ($y = 0$) it pulls $\alpha$ toward 1.
With wet truth and a positive climatology $c$ it pulls toward climatology: its
minimum on the searched range $[0, 1]$ is at $\alpha = \max(0, 1 - y/c)$. With
$c = 0$ the residual is $|y|$ at every $\alpha$, so such a row does not shape
the fit. The held-out (scored, not training) rows of the 2026-12-16 replay
below had 568 hourly and 464 daily zero-base cases with wet truth.

Fitting the served expression instead was replayed on the live dataset on
2026-12-16, scoring every candidate for `precip_mm` and `precip_sum_mm`. It
made the damped blend better at 12–96 h hourly but worse at 0–1 h and in four
of the five daily buckets. Rerunning the elections under `mcs`, the planned
cutover rule (the host still runs `seq_mcs`), with the live references, it
moved four:

| Slice | Residual fit elects (MAE, mm) | Served-expression fit elects (MAE, mm) |
|---|---|---|
| hourly 12–24 h | `grounded_equal_weight` (0.2394) | damped fallback (0.2374) |
| hourly 24–48 h | `grounded_equal_weight` (0.2785) | damped fallback (0.2517) |
| hourly 48–96 h | `equal_weight` (0.2052) | damped fallback (0.2154) |
| daily D2, raw | damped fallback (4.1601) | `grounded_equal_weight` (4.1679) |

Every choice in the table except the residual fit's hourly 48–96 h one is
an `mcs_not_separated` fallback: the model confidence set did not separate
the best candidate from the references, so the slice fell back to the best
reference by selection loss
([model selection](model-selection.md)). At hourly 48–96 h the residual
fit's `equal_weight` was elected outright. Under the served-expression fit,
`equal_weight` was no longer separated from the references, and the damped
blend served as the best of them, not as an elected winner.

The agreed rule was to keep the residual fit if the change moved any election
to a method with higher MAE on this replay, and hourly 48–96 h did: 0.2052 mm
became 0.2154 mm on the same board. The residual fit was kept on that rule.
The margin is narrow. The damped fallback had the lower MAE on the 3,636 wet
forecast rows (2.1226 mm against 2.2711 mm). Those rows are 92 distinct wet
hours on 10 local dates, each forecast from many issues. Dropping 2026-12-04
alone reverses the aggregate ranking (0.2027 mm against 0.2043 mm). On that
data the residual fit gave exactly the predictions it had given before the
zero rule existed.

These boards were scored with the pre-cutover providers. The planned cutover
drops WeatherAPI and Weatherbit, and WeatherAPI rain was finite in 10,502 of
the 42,802 scored 48–96 h rows (987 of the 3,636 wet ones). A read-only refit
of the four methods at issue, including the configured `grounded_equal_weight`
reference, on one common set of 43,738 rows at 48–96 h keeps their order
without the two providers (MAE, mm; 2026-12-17, live matrix and config):

| 48–96 h refit | `equal_weight` | damped, served-expression fit | damped, residual fit | `grounded_equal_weight` |
|---|---|---|---|---|
| with WeatherAPI and Weatherbit | 0.2008 | 0.2108 | 0.2539 | 0.2544 |
| without them | 0.2012 | 0.2129 | 0.2559 | 0.2565 |

That is a fixed-method comparison, not an election. Before the switch, the
`mcs` election is re-run under both fits on the rebuilt cutover dataset
with every candidate and reference, and the
[cutover rehearsal](../launchd/runtime-cutover.md#rehearse) says when that
result proceeds and when it stops the switch.

That argument is specific to `mcs`. Under `seq_mcs`, the rule the host still
runs, the same boards elect the other way at 48–96 h when each arm bets fresh
wealth: the residual fit elects the damped fallback (0.2594 mm) and the
served-expression fit `equal_weight` (0.2052 mm). Daily D2 moves as it does
under `mcs` (4.1601 → 4.1679 mm), and no other slice changes. That replay
tests the rule's sensitivity only. A production `seq_mcs` election also
carries the historical wealth and the approvals in force, which it did not
reproduce.

The D2 scores are raw daily scores, but readers receive a daily amount
reconciled with the hourly path
([rainfall coherence](precipitation.md#6-coherence)). A retrospective replay
reconciled the 745 retained D2 backtest predictions that have truth, with
each fit's `mcs` elections held fixed. Each was reconciled with the hourly
predictions of the same fold and issue from that fit's elected hourly path
(`serve/rainfall.py::reconcile_daily_rain`, empty minute path). The 745 are
issue/date forecasts across 34 target dates, eight of them wet: repeated
issues for one target date share one verifying total.

The backtest predicts only hours with finite hourly precipitation truth. On
those scored hours, 117 of the forecasts are incomplete, across five target
dates (2026-08-07, 08-17, 10-08, 12-02 and 12-13). The 423 starts they lack
all had finite provider rainfall inputs and no finite hourly precipitation
truth; 332 had some rain-channel coverage, not enough for hourly truth.
Refitting the six affected folds matched every overlapping recorded
prediction checked (2,385 per fit and method, largest difference zero). It
also predicted all 423 starts, so both fits have a complete hourly path for
all 745 forecasts. This replay ran on 2026-12-17, over the 2026-12-16 score
files and that day's matrix and truth. Reconciled D2 MAE:

| Hourly path | Residual fit (mm) | Served-expression fit (mm) |
|---|---|---|
| raw daily election, either rule | 4.1601 | 4.1679 |
| `mcs` elections, scored hours | 4.6389 | 4.5502 |
| `mcs` elections, all hours | 4.6651 | 4.5819 |
| `mcs` elections, all hours, without 2026-12-01 | 2.9443 | 3.1824 |
| fresh-wealth `seq_mcs` elections, all hours | 3.2216 | 5.0025 |

Under `mcs`, reconciliation reverses the raw ranking whether or not the
missing hours are filled, so missing-hour coverage does not explain it. The
reversal rests on one storm: without the 24 forecasts for 2026-12-01, the
residual fit is ahead again. Under the fresh-wealth `seq_mcs` elections, the
residual fit is far ahead. All of these hold retrospective elections fixed
against one daily truth. Production approvals, accumulated wealth and the
live serving safeguards are outside them, so D2 does not decide between the
fits, and the decision rests on the 48–96 h rule above. Elections that score
daily rain after reconciliation are planned work.

---

## 4. Gradient-boosted stacking

*Implemented in: `blenders/gbm.py::GbmStacker` — `gbm`; `GbmQuantile` — `gbm_quantile`*

One LightGBM model per variable, mapping

$$\bigl[\,x_{t,1..k},\ \ell,\ \sin/\cos(\text{hour}),\ \sin/\cos(\text{doy}),\
\texttt{age}\_\_\ast,\ \texttt{obs}\_\_\ast,\ \texttt{ewagg}\_\_\ast,\
\texttt{ens}\_\_\ast,\ \operatorname{nanstd}(x_t),\ n_{\text{avail}},\
\bar{x}_t\,\bigr]
\;\longrightarrow\; y$$

where $\bar{x}_t$ (`blend_mean`) is the equal-weight consensus over available
sources — the same `masked_average` that `equal_weight` serves.

| Parameter | Value | Why |
|---|---|---|
| `objective` | `huber` | LightGBM forbids `monotone_constraints` under leaf-renewing objectives (`regression_l1`, `quantile`); huber keeps L1's outlier robustness while admitting the constraint |
| `monotone_constraints` | `+1` on `blend_mean`, `0` elsewhere (`monotone_constraints_method="advanced"`) | guarantees non-decreasing isolated partial dependence when `blend_mean` changes and every other feature is fixed |
| `_NUM_ROUNDS` | 300 | |
| `learning_rate` | 0.05 | |
| `num_leaves` | 31 | |
| `min_child_samples` | 20 | |
| `feature_fraction` / `bagging_fraction` | 0.9 / 0.9, `bagging_freq=1` | |
| `seed` | 20260713, `deterministic=True`, `force_row_wise=True` | byte-reproducible refits |
| `min_fit_rows` | 500 | below this it **abstains with `NaN`** |

Trees absorb missing sources natively through learned default branches — no
imputation, no availability special-casing — and they express *interactions* (a
provider bad only on winter mornings) that no per-bucket affine model can. It is
the ceiling of the method set, and the `min_fit_rows = 500` abstention is what
keeps it from being the ceiling of the *overfitting* too.

The constraint is deliberately only a partial-dependence statement.
`blend_mean` is derived from the raw source features, which remain
unconstrained; changing a source changes both inputs and may move the fitted
prediction in either direction.

**`gbm_quantile`** trains one pinball-loss booster per level of the standard
19-level grid (`_QUANTILE_ROUNDS = 150` each; the finalized median is the
point), so its cells carry *native* quantiles instead of serve-time residual
dressing and the leaderboard scores its CRPS/pinball/coverage columns directly.
The quantile objective cannot carry the monotone constraint (same LightGBM
restriction). Its safeguards are the shared `min_fit_rows` floor, per-row
sorting of the level grid, and board arbitration. Boosters at adjacent levels
can cross in finite samples; `finalize_quantiles` sorts each row.

### Residual target

*Implemented in: `blenders/gbm.py::GbmResidual` — `gbm_residual`*

A regression tree's output is a training-label average, so the level model
cannot leave the range of $y$ it was fitted on: a November after a summer-only
archive is clipped toward the nearest warm month. `gbm_residual` learns the
correction instead,

$$\hat y_t = \bar{x}_t + f(\text{features}_t), \qquad
f \text{ fitted to } y_t - \bar{x}_t,$$

so the season arrives through the providers and the booster only learns the
station-specific error, which transfers across seasons. It differs from `gbm`
in three constants:

| Parameter | Value | Why |
|---|---|---|
| target | $y - \bar{x}$ on rows with a finite consensus | trees cannot extrapolate a level |
| `objective` | `regression_l1` | the loss promotion is decided on; no monotone constraint is needed or allowed |
| `_RESIDUAL_EXCLUDED_FEATURES` | `("valid_month",)` | with under a year of archive an unseen month lands on an arbitrary split |

Rows without any source have no consensus and stay `NaN`. It is registered for
continuous variables only (`_RESIDUAL_VARIABLES`): the L1 residual of a 0/1
outcome has a median of 0 or 1, not a probability.

---

## 5. Online expert aggregation

*Implemented in: `blenders/experts.py` — `ewa`, `boa`*

Philosophically disjoint from the regression family: no distributional
assumptions, no refits, sequential weight updates with regret guarantees.
Experts are the grounded sources; one state per lead bucket.

Each round, losses are **range-normalized** over the awake set — the precondition
for both regret bounds:

$$\tilde{\ell}_i = \frac{\ell_i}{\max_{j \in \text{awake}} \ell_j} \in [0,1],
\qquad
\ell_{\text{mix}} = \sum_{i \in \text{awake}} \tilde{w}_i\,\tilde{\ell}_i$$

$$
\begin{aligned}
\textbf{EWA:}\quad & \text{factor}_i = \exp\!\bigl(-\eta\,(\tilde{\ell}_i - \ell_{\text{mix}})\bigr),
&& \eta = \min\!\bigl(0.5,\ \sqrt{8\ln k / T}\bigr)\\[4pt]
\textbf{BOA:}\quad & r_i = \ell_{\text{mix}} - \tilde{\ell}_i,\quad V_i \mathrel{+}= r_i^2, \\
& \text{factor}_i = \exp\!\bigl(\eta_i r_i - (\eta_i r_i)^2\bigr),
&& \eta_i = \min\!\bigl(0.5,\ \sqrt{\ln k / V_i}\bigr)
\end{aligned}
$$

$$\textbf{fixed share:}\quad
w \leftarrow (1 - s)\,w^{\text{updated}} + s\,\frac{\text{mass}}{k_{\text{awake}}},
\qquad s = 0.005$$

then a global renormalization. Exponents are clipped to $[-50, 50]$;
$\eta_{\max} = 0.5$.

**The loss is absolute error.** This changed in state schema v3, to match the MAE
the leaderboard promotes on. The version is gated hard — a v2 state on disk
*raises* rather than being reinterpreted — because mixing two loss definitions
inside one weight trajectory produces a number that means nothing.

### Sleeping experts

A source outside its horizon is **absent from the round**: neither updated nor
penalized. Blum's standard reduction assigns a sleeping expert the awake
mixture's loss, giving update factor exactly 1. This is why $k$ in the learning
rates is the count of *awake* experts — a merely-absent source must not perturb
$\eta$. A round with fewer than `_MIN_AWAKE = 2` awake experts is skipped
entirely rather than handing the lone survivor a free win.

### Why fixed share is load-bearing

Vanilla EWA/BOA use a learning rate decaying like $1/\sqrt{t}$. An expert that
dominates early accumulates a lead later evidence cannot overturn. Implemented
without fixed share, this system's aggregators put weight **0.9999 on the wrong
expert** on a synthetic stream where the good and bad experts swap halfway
through — precisely the regime (a provider silently swapping its backend model)
that justifies having online experts at all.

Fixed share floors every weight, capping the achievable weight *ratio*, so a
recovering source can climb back. At $s = 0.005$ drift adaptation turned out to
be free: the aggregators track the regime change **and** match the best single
expert on stationary data.

### Replay and state

Replay cursors are keyed by **target-resolution time** — `truth_known_at`, then
`valid_time`, then `forecast_date`, then $T + \ell$ — with SHA-256 prefix digests
to detect archive corrections. A grounding refit invalidates the state and forces
a full replay, because the experts' losses were computed against a correction
that no longer exists.

---

## 6. Other combiners

**Seamless regression** (`seamless_regression`, Dabernig & Atencia 2024). Per-bucket
ridge over $[\text{forward-filled sources},\ \texttt{obs}\_\_\ast,\ 1]$:

$$\beta = (X^\top X + \rho I)^{-1} X^\top y, \qquad \rho = 10.0,\ \texttt{\_MIN\_FIT\_ROWS} = 48$$

Missing sources take the row mean of the available ones. This collapses
grounding, weighting, and anchoring into one coefficient vector — it is the
explicit test of whether the three-stage decomposition earns its keep, and it is
on the leaderboard so that question gets an answer rather than an opinion.

Columns never observed during training are excluded. If none remain, the method
can fit an observation-plus-intercept model with at least 48 usable observation/
target pairs, with or without `issue_time`. Without enough usable predictors it
abstains with NaN. Selecting zero source columns retains the row count without
empty-mean warnings. Refitting replaces the previous fit, or clears it when
insufficient usable rows remain. The ridge penalty remains 10.0.

*Implemented in: `blenders/seamless.py::SeamlessRegression`, `_forward_filled`*

**Analog ensemble** (`analog_ensemble`, Delle Monache et al. 2011/2013). Normalized
Euclidean distance over the sources finite in *both* rows:

$$d(x, x_t) = \sqrt{\frac{1}{|\mathcal{S}|}\sum_{s \in \mathcal{S}}
\left(\frac{x_s - x_{t,s}}{\sigma_s}\right)^{2}}$$

with $\sigma_s$ from the training archive (`_MIN_SIGMA = 1e-6`, ≥2 finite rows
required). `n_analogs = 25`; the pool is the lead bucket if it holds at least
$25 \times 2 = 50$ rows, else the full archive. Point forecast = analog median;
quantiles = analog empirical quantiles — which makes it one of the few methods
whose uncertainty is *nonparametric and conditional*. `_MIN_FIT_ROWS = 100`.

**RAFT** (`raft_grounded`, Schuhen et al. 2020) and **cluster** are covered above and
in the registry.

**Single-source passthrough** (`provider_nbm`).
*Implemented in: `blenders/baselines.py::SingleSource` — `provider_nbm`*
The station-tuned National Blend of Models as an explicit leaderboard row:
"does the blend beat station NBM" is the project's most informative single
number, so it is scored like any method instead of rederived. Abstains (NaN)
wherever the `nbm` column is missing (it carries no humidity, pressure, or
daily rows), so the coverage bar excludes those slices; it is promotable like
any method, and the report prints an n-weighted blend-vs-NBM benchmark line
from the verdicts ledger. Deliberately **not** a promotion reference: a
reference with no complete evaluation fails the gate closed, and NBM's
partial variable coverage would trip exactly that.

---

## 7. Anchoring

*Implemented in: `blenders/anchoring.py`*

Anchoring is a **wrapper**: it takes any base blend and adds back the issue-time
residual, decayed in lead.

$$r_0 = \text{obs}(t_0) - \text{blend}(\ell \approx 0),
\qquad
\hat{y}(\ell) = \text{blend}(\ell) + \omega(\ell)\,r_0$$

$$\omega(\ell) = \begin{cases}
e^{-\ell/\tau}, & e^{-\ell/\tau} \ge 0.05\\
0, & \text{otherwise}
\end{cases}$$

The floor (`_WEIGHT_FLOOR = 0.05`) makes a decayed correction *stop* rather than
trail off asymptotically.

$\tau$ is selected by a one-dimensional search over

$$\tau \in \{\texttt{None}\} \cup \{0.5,\ 1,\ 2,\ 3,\ 6,\ 12,\ 24\}\ \text{h}$$

`None` — no anchoring at all — is a first-class candidate, so a residual carrying
no signal degrades the wrapper exactly to its base rather than injecting noise.

Two properties a reader should carry away:

!!! warning "The search minimizes MSE; promotion is on MAE"
    `_search_tau` minimizes $\frac{1}{n}\sum(\hat{y} - y)^2$. The leaderboard
    promotes on MAE. The selected $\tau$ is therefore not the MAE-optimal one.
    This is an acknowledged inconsistency, recorded rather than hidden — see
    [notation §5](notation.md#5-estimands-and-losses).

!!! warning "No short-lead row, no anchor"
    `_ANCHOR_MAX_LEAD = 6.0` hours. A snapshot whose earliest forecast row is
    beyond 6 h yields no residual, and the anchored method collapses to its base.
    This is why anchored variants are numerically identical to their bases on the
    synthetic backfill, whose instantaneous leads begin at 24 h and rain
    interval-start leads at 23 h.

Anchoring is the useful core of a Kalman filter's "correct toward the
observation" step, extracted without the state-space machinery, the covariance
tuning, or the loss of ability to A/B test the pieces.

### Neighbour stand-in for a silent station

*Implemented in: `dataset/neighbor_obs.py::_frontier`,
`dataset/neighbor_obs.py::neighbor_features`,
`serve/surrogate.py::calibrate`, `serve/surrogate.py::fill_with_offsets`*

Anchoring needs $\text{obs}(t_0)$; while the station is down there is none and
every anchored method collapses to its base. Configured neighbours
(`[neighbors].stations`) reach the hourly matrix as features
$n_{s,v}(t_0)$ (`nbr__{s}__{v}`). A revision becomes visible at
`max(fetched_at, observed_at)`. Age is measured from `observed_at`, and
values are nulled beyond `max_age_minutes` (default 90).
With `serve_surrogate` on and every
stand-in channel unavailable after station QC, serving fills the predict
rows' observation from a neighbour, never the matrix
([ADR 0006](../adr/0006-neighbour-observations-are-features-not-truth.md)):

$$\widehat{\text{obs}}_v(t_0) = n_{s^\ast,v}(t_0) + \operatorname{median}_{t \in W}
\bigl(\text{obs}_v(t) - n_{s^\ast,v}(t)\bigr)$$

per 3-hour local bin of $t_0$ (`HOURS_PER_BIN = 3`), where $W$ is the latest
`CALIBRATION_DAYS = 30` days of station/neighbour *overlap* (not of calendar
time, which a long outage would empty) and at least
`MIN_CALIBRATION_ISSUES = 48` distinct issues. $s^\ast$ is the reporting
neighbour with the smallest median absolute deviation of that offset, the
freshest breaking ties. The document labels the fill in `observation_source`,
and those history rows are excluded from live-gate evidence. Peduto et al.
(2026) found the latest nearby observation-minus-forecast pairs cut 1 h error
by a third even from a simple linear correction; whether a single calibrated
neighbour helps here is measured by `scripts/evaluate_surrogate.py` before the
flag is turned on.

---

## 8. Minutely path constructions

*Implemented in: `backtest/minutely.py::minutely_methods`, `serve/predict.py::_minutely_plans`*

The minutely product is **not one formula**. Nine candidate path constructions
are registered and scored on minutely lead buckets like any other method:

| `method_id` | Construction |
|---|---|
| `minutely_interp` | interpolate the hourly path to lead $m/60$; no anchor |
| `minutely_persistence` | hold the current observation constant |
| `minutely_anchor_tau_0.25h` … `_3h` | exponential anchoring at $\tau \in \{0.25, 0.5, 1, 3\}$ h |
| `minutely_anchor_full` | undecayed residual across the whole minutely horizon |
| `minutely_ramp` | fitted response, clipped, constrained monotone non-increasing |
| `minutely_fitted_slope` | fitted response, clipped, unconstrained |

Serving consults the promoted construction **per (variable, minutely bucket)** —
so `0-5m` may serve persistence while `45-60m` serves interpolation, which is
exactly the crossover the physics implies. When the hourly winner is an
`anchored_*` blender, its path already carries the anchor, so path-dependent
constructions are skipped and the anchored path is interpolated. A promoted
`minutely_persistence` still serves, because it never reads the path. Without
a fresh observation the anchored path stays in place. The config's `minutely_tau_hours` is
the **no-evidence fallback only**: until a minutely leaderboard exists the
selection map is empty, `_minutely_plans` returns `None`, and the fallback path
runs untouched.

Precipitation is the exception. It is the one variable for which some providers
publish a genuine minute-resolution nowcast, and those native minutely points are
blended directly rather than constructed from the hourly path.

---

## 9. Daily heads

*Implemented in: `blenders/daily_heads.py`*

Daily max/min are **nonlinear** aggregates, which is why hierarchical
reconciliation is refused ([ADR 0002](../adr/0002-anchored-nowcast-instead-of-temporal-disaggregation.md)
and [Theory §5](../theory.md#daily-a-hybrid-supervised-target-not-reconciliation)).
They are treated as their own supervised targets:

**`daily_path_extreme`** — take each source's hourly-path extreme as an ensemble
member, bias-correct per bucket ($\text{bias} = \operatorname{mean}(y - \text{member})$,
EB-shrunk), then `nanmedian` for the point and `nanquantile` for the spread.
`_MIN_MEMBERS = 3`, `_MIN_FIT_ROWS = 60`. The members' rank structure is
Schefzik's ensemble copula coupling collapsed to the scalar extreme.

**`daily_marginal_emos`** — see [calibration](calibration.md#4-daily-marginal-emos).

Both heads read the `path__{source}__{max,min}` columns, which reach the blender
contract through `dataset/matrix.py::matrix_feature_columns` (before
2026-11-30 the allowlist omitted `path__`, so production fits fell back to the
source values).

### Ensemble means as long-lead sources

*Implemented in: `dataset/matrix.py::_ensemble_daily_extremes`,
`blenders/ensemble_sources.py::EnsembleAugmentedGrounded` —
`ens_grounded_equal_weight`*

Past about four days a single deterministic run's error is mostly unpredictable
synoptic detail, which an ensemble mean averages away. The daily matrix carries
each ensemble model's local-day max and min of its hourly mean temperature as
`ens__{model}__temp_{max,min}_c__mean`, kept only where at least
`_MIN_PATH_COVERAGE = 0.8` of the local day's hours are present (the same gate
as the `path__` extremes). The max of a mean path is not the mean of the
members' maxima — it runs cold on highs and warm on lows — so the columns are
never served raw.

`ens_grounded_equal_weight` (daily `temp_max_c` and `temp_min_c`) appends them as
extra sources on rows with `lead_hours >= ENSEMBLE_MIN_LEAD_HOURS = 96` and
delegates to `grounded_equal_weight`, so each gets its own per-bucket offset.
A model is appended only with at least `ENSEMBLE_MIN_TRAINING_ROWS = 30`
long-lead training rows, and only fitted models are read at predict time, so
an ungrounded ensemble never passes through. Sop Nkuiate et al. (2026) found
AI-model ensembles add skill to a multi-model blend; here the leaderboard
decides whether they do at this station.
