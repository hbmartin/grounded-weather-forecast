# Model selection and promotion

This is the part of the system with the least prior documentation and the most
statistical content. It answers one question: **given a leaderboard, which method
should actually be served?**

Taking the argmin is wrong three separate ways.

1. **Multiplicity.** Forty methods against three references across ten lead
   buckets and eight variables is thousands of comparisons. At $\alpha = 0.05$,
   hundreds are "significant" by construction.
2. **Optional stopping.** The leaderboard is regenerated nightly and read every
   morning. A fixed-$\alpha$ test read repeatedly has type-I error approaching 1.
3. **The winner's curse.** The MAE of the *selected* method is a biased estimate
   of its true MAE, because selection preferentially picks methods that got
   lucky on this sample.

Each has a machine here. The output of all of it is a `ModelRelease` — the
serving boundary of [ADR 0005](../adr/0005-promoted-model-releases-are-the-serving-boundary.md).

---

## 1. Model Confidence Set

*Implemented in: `reports/mcs.py::model_confidence_set`*

Hansen, Lunde & Nason (2011). The MCS answers the right question: not "which
method is best?" but "**which methods can I not rule out as best?**" — returning a
set with the property that it contains the true best model with probability
$\ge 1 - \alpha$.

The $T_{\max}$ variant, implemented from scratch:

$$
\text{rel}_{ij} = L_{ij} - \overline{L_{i\cdot}},
\qquad
t_j = \frac{\overline{\text{rel}_{\cdot j}}}{\widehat{\text{sd}}^\ast_j},
\qquad
T_{\max} = \max_j t_j
$$

$$p = \mathbb{P}^\ast\bigl(T^\ast_{\max} \ge T_{\max}\bigr),
\qquad
p_{\text{MCS}} \leftarrow \max\bigl(p_{\text{MCS}},\ p\bigr)$$

Eliminate $\arg\max_j t_j$ while $p_{\text{MCS}} < \alpha$; the survivors are the
confidence set. $\widehat{\text{sd}}^\ast_j$ comes from bootstrap deviations, and
$p_{\text{MCS}}$ is forced **non-decreasing** along the elimination sequence,
which is what makes the sequence of tests jointly valid rather than a chain of
independent ones.

| Constant | Value |
|---|---|
| `_DEFAULT_BOOTSTRAP` | 500 |
| `_MIN_TIMES` | 8 |
| `_SEED` | 20260718 |
| `block_length` | hourly 24, daily 3, minutely 60 by default; $\lceil n^{1/3} \rfloor$ for an unknown product; at most $n/2$ |

**Moving-block bootstrap.** Loss differentials are serially correlated, so an iid
bootstrap understates variance. `_block_indices` draws circular blocks (indices
wrap modulo $n_{\text{times}}$) — Künsch/Politis–Romano. The length follows the
product, not $n^{1/3}$ (`reports/mcs.py::block_length_for`). Collapsed losses
tick in the product's own step and stay correlated for about a day of weather
regime. The live slices' lag-1 autocorrelation was 0.48–0.95, which
$n^{1/3}$ blocks of 4–11 resampled as nearly independent. The same length
drives the winner's-curse bootstrap and the retention guard. A positive
`[promotion] mcs_block_length` overrides it. Configured or default, the length
is capped at half the series, so the bootstrap always joins at least two
blocks.

**`_MIN_TIMES = 8`: below eight distinct valid times, nothing is eliminated.**
Thinness is never evidence. A three-observation slice cannot rule anything out,
and a procedure that lets it would demote standing winners on noise.

**`MIN_BLOCKS = 8`: the bootstrap needs eight distinct blocks.** A
moving-block bootstrap can only resample the blocks the series has. One rule,
`reports/mcs.py::too_few_blocks`, counts them two ways and needs eight of
both. The first is clock time: distinct block-length windows that hold a row
(`clock_blocks`), because a slice's valid times have gaps. The second is rows:
$\lfloor n_{\text{rows}} / L \rfloor$ with $L$ from `block_length_for`, the
blocks the sampler actually draws. Without the second, eight sparse daily rows
spread over eight 3-day windows passed the floor and were resampled as two
blocks. The promotion gate, the winner's-curse correction, the retention
guard and overflow attribution all use this rule. Below eight, the promotion
gate holds the reference with `mcs_thin_matrix`
(which a far daily bucket may still pool), the winner's-curse correction is
left null, and the retention guard does not retain. In simulation (two
equal-skill methods, $\alpha = 0.1$, iid and AR(0.6) noise, block lengths
12, 24 and 48), two blocks falsely separated the pair 31–36% of the time and
eight blocks 13–23% (`tests/reports/test_mcs.py`). The bootstrap stays
oversized at these lengths, but the floor removes the worst of it. In
practice an hourly slice needs 192 valid times spread over eight days, and a
pooled far daily slice 24 dates.

**The common-case filter.** `collapsed_loss_frame` keeps only
$(\text{issue\_time}, \text{valid\_time})$ cases that *every* method scored, then
averages absolute loss per valid time per method. Comparing methods on different
case sets is not a comparison.

!!! warning "Scope the matrix to the decision"
    The loss matrix covers the candidate **plus its references only**, not the
    whole method pool. This was a fix, and the failure it repaired is instructive:
    intersecting cases over the full pool let a *newly registered, abstaining*
    method shrink the common-case sample, which mechanically widened the
    max-statistic null and demoted four standing winners on 2026-08-04. Adding a
    method that forecasts nothing must not change the verdict on methods that do.

### Candidate against references: one pair at a time

*Implemented in: `reports/mcs.py::separated_from_references`*

The gate does not ask which methods survive together. It runs a two-method MCS
for the candidate and *each* reference, and promotes only when the candidate is
the sole survivor of every pair.

One joint set over the candidate and all its references asks a different
question. $T_{\max}$ is the largest loss above the **set average**, so the
references' disagreement with each other enters every
$\widehat{\text{sd}}^\ast_j$, and a candidate far *below* the average
contributes a negative $t_j$ that the maximum ignores. A clear winner can leave
every reference standing. On the 2026-12-21 live scores,
`anchored_inverse_mse` had 30% less humidity error at 1–3 h than the best of
three references over 1,211 valid times, and the joint set kept all four.

In a pair, $\text{rel}_{i1} = -\text{rel}_{i2}$, so $T_{\max}$ is the
two-sided statistic of the loss differential and nothing else adds noise.
Requiring every pair is an **intersection-union test** (Berger 1982): a false
promotion needs a false rejection in the pair of the reference that is not
worse, so each pair is tested at $\alpha$ with no multiplicity correction. The
pairs share one common-case matrix, so all of them are judged on the same cases.
That bound is for a candidate named in advance. The gate's candidate is the board
minimum, so some winner's curse remains, as it did under the joint set; §4
corrects the reported loss for it, not the verdict.

| Simulated advantage (AR(0.9), references that disagree) | Joint set | Pairs |
|---|---:|---:|
| none | 0% | 1% |
| 0.3 sd | 5% | 27% |
| 0.6 sd | 32% | 75% |
| 1.0 sd | 98% | 100% |

Share of runs that promote (1,100 hourly times, three references, 60 runs per
row and 150 for the first). With references that agree, no-advantage runs
promoted 7% of the time at most. On the live scores the pairs promote 8 more of
55 hourly slices and 3 more of 19 daily ones, each with 6–30% less backtest loss
than the reference it replaces.

---

## 2. Anytime-valid testing with e-processes

*Implemented in: `reports/eprocess.py::EProcessStore.update_pair`*

The MCS is a fixed-sample procedure, and this leaderboard is read every day. The
principled fix is a **test martingale**: a nonnegative process $e_t$ with
$\mathbb{E}[e_t] \le 1$ under $H_0$, so that by **Ville's inequality**

$$\mathbb{P}\bigl(\exists t:\ e_t \ge 1/\alpha\bigr) \le \alpha$$

You may look whenever you like, stop whenever you like, and the guarantee holds.
That is exactly the property a nightly cron needs.

The wealth process is a betting scheme with ONS (online Newton step) bet sizing,
in the Waudby-Smith & Ramdas lineage:

$$
z_t = \operatorname{clip}\!\left(\frac{\ell^{\text{ref}}_t - \ell^{\text{cand}}_t}{\text{scale}_{t-1}},\ -1,\ 1\right)
$$

$$
\log e \mathrel{+}= \log(1 + \lambda_t z_t),
\qquad
g_t = \frac{z_t}{1 + \lambda_t z_t},
\qquad
A_t \mathrel{+}= g_t^2,
\qquad
\lambda_{t+1} = \operatorname{clip}\!\left(\lambda_t + \frac{c\,g_t}{A_t},\ 0,\ \tfrac{1}{2}\right)
$$

| Constant | Value |
|---|---|
| `_ONS_RATE` $c$ | $2/(2 - \ln 3) \approx 2.2226$ |
| `_LAMBDA_INIT` | 0.1 |
| `_LAMBDA_MAX` | 0.5 |
| `ons_a` init | 1.0 |

The **scale is predictable** — a running max of $|{\cdot}|$ from strictly prior
rounds — which is what keeps the normalized differential from peeking at the
current observation and breaking the martingale property. $\lambda$ is confined
to $[0, 1/2]$ so wealth can never go non-positive.

The gate fires when $\log e \ge \ln(1/\alpha)$ against **every** reference.

Two operational properties make this safe to run nightly:

- **Idempotence.** Each entry carries a `cursor_valid_time`; re-running the
  report does not re-bet on cases already wagered. A bet, once made, is never
  revised — which is precisely what anytime validity requires.
- **Reset on identity change.** The store resets on a `config_fingerprint` or
  code-version change, because a different implementation is a different null
  hypothesis. Its code version extends the evidence closure with
  `reports/eprocess.py`, so a changed bettor also resets it. It is deliberately **not** keyed to the dataset fingerprint: new
  data arriving is the normal case, and resetting on it would destroy the
  accumulated evidence the method exists to accumulate.
- **Only current evidence bets.** `report` advances and saves the store only
  from a live score board whose every row carries the current evidence code
  and config identity (`reports/eprocess.py::evidence_matches`). An older
  board is still compared and reported, on `EProcessStore.detached()`, a copy
  that cannot be saved. Otherwise a reset store would be seeded with bets on
  obsolete evidence, and its cursor would then skip those times when current
  scores arrive.

### Lab checkpoints and scoped elections

Implemented in: `lab_decisions.py::checkpoint`, `advance`, `promote`, and
`serve/selection.py::_eprocess_store_for`.

The Lab maintains a separate checkpoint stream for each product. On a
configuration or bettor code change the next compatible live board starts
from empty entries, increments the reset count by one and records the
previous checkpoint sequence. Prior entries remain available for audit.
An election limited to explicit evaluation IDs uses an empty in-memory
store for `seq_mcs`. The election never reads or advances persisted bets.
The betting constants above apply unchanged.

The decision binds the hourly and daily matrices to their retained Parquet
SHA-256 digests and stores the served cohorts as Arrow IPC (`arrow-ipc-v1`).
Checkpoints hash an ordered, typed score board in chunks of 4,096 rows
(`csv-v1`). Both records pin the Polars version for replay. An identical
release ID already at the head of the approval history retains its sequence.

---

## 3. False discovery rate

*Implemented in: `reports/leaderboard.py::bh_adjusted`, `ebh_adjusted`*

**Benjamini–Hochberg**, per reference family:

$$q_{(i)} = \min_{j \ge i}\left(\frac{p_{(j)}\,m}{j}\right)$$

clipped to $[0,1]$, with NaN passthrough. Emits `dm_q_vs_*`. Report-layer only —
BH never changes what is stored, only what is called a discovery.

**e-BH** (Wang & Ramdas 2022) is the e-value analogue, and it is the one that
composes with the e-processes above. Sort finite e-values descending and reject
the top

$$k^\ast = \max\left\{k:\ \frac{k\,e_{(k)}}{K} \ge \frac{1}{\alpha}\right\}$$

This controls FDR $\le \alpha$ under **arbitrary dependence** — which matters
enormously here, because leaderboard comparisons share cases, share references,
and are about as far from independent as tests get. BH's guarantee requires PRDS;
e-BH's requires nothing.

The board emits `e_vs_*`, `ebh_sig_vs_*`, and

$$\texttt{ebh\_threshold\_vs\_*} = \frac{K}{\alpha\,\max(k^\ast, 1)}$$

which is the wealth a pair must reach to count as a discovery — this is what
explains the otherwise confusing case of a pair that passed its Ville threshold
and still is not an FDR discovery. Untracked pairs stay null: they are not
hypotheses, and are never max-pooled into the family.

`reports/evidence.py::discovery_verdicts` records the running
`pbh_discoveries` / `ebh_discoveries` A/B with **separate denominators**, because
the two families genuinely differ in size.

---

## 4. The winner's curse

*Implemented in: `reports/winner_curse.py`*

The selected method's reported MAE is optimistically biased. Two mutually
exclusive estimands are computed, both report-layer, and both applied only where
the served row really was chosen by argmin: its canonical decision is null or
`eligibility`, and its evidence scope is `slice`. Statistical rejections never
become eligibility just because another board row is ineligible.

### Bootstrap bias

Efron–Tibshirani plug-in bias of the `min` functional, reusing the MCS
moving-block bootstrap:

$$\text{winner\_bias} = \mathbb{E}^\ast\!\left[\min_k \overline{L^\ast_k}\right] - \min_k \overline{L_k} \;\le\; 0$$

$$\texttt{mae\_debiased} = \texttt{mae} - \text{winner\_bias}$$

Unconditional: it corrects for the fact that *some* minimum was taken, not for
which method won.

### AKM hybrid

Andrews, Kitagawa & McCloskey (2024). Conditional on **which** method won —
the sharper and more delicate estimand.

Model $X = -\text{column\_means} \sim \mathcal{N}(\mu, \Sigma)$ with $\Sigma$ the
covariance of bootstrap replicate means. Conditioning on "$w$ won" is
conditioning on a polyhedron. `_truncation_bounds` derives it in closed form:
substituting $X_j = Z_j + (\Sigma_{jw}/\Sigma_{ww})X_w$ gives, for each competitor
$j$, a one-sided bound

$$\frac{\Sigma_{ww}\,z_j}{\Sigma_{ww} - \Sigma_{jw}}$$

whose *direction* flips with $\operatorname{sign}(\Sigma_{ww} - \Sigma_{jw})$ —
a competitor more variable than the winner truncates from the other side.

`_solve_mu` then bisects (80 steps) for the $\mu$ solving

$$F_{\text{TN}}\bigl(x;\ \mu,\ [\text{lo}', \text{hi}']\bigr) = \tau$$

with the truncation additionally intersected with $[\mu - \text{cap}, \mu + \text{cap}]$,
$\text{cap} = c_\beta\,\text{sd}_w$ the **projection half-width**
(`_projection_halfwidth`, 2000 SVD-method multivariate-normal draws,
$\beta = \alpha/10$). This hybridization is what keeps the estimator from
degenerating when the conditioning event is nearly deterministic — pure
conditional inference has unbounded length there.

Outputs: `loss_hybrid` (median-unbiased, $\tau = 0.5$) and `loss_hybrid_upper`
at level $(\alpha - \beta)/(1 - \beta)$, beside `loss_debiased` (the bootstrap
estimate). They are in the slice's [selection loss](#selection-loss), named by
the `curse_metric` column: `mae`, or `brier` for PoP. The `mae_debiased`,
`mae_hybrid` and `mae_hybrid_upper` columns repeat them for MAE slices only and
stay null for a Brier slice, so a Brier correction is never read as degrees.
The verdicts ledger likewise keeps `winner_bias_mean` over MAE slices only and
records Brier slices as `winner_bias_brier_mean`.

### Guards

`near_tie_flag` fires when the two estimates disagree by more than the winner's
bootstrap SE, or when the common-case argmin disagrees with the served own-case
winner — in which case only the unconditional bias applies. (Fang & Santos: at
exact ties the bootstrap is only first-order valid.)

Deltas are applied as **labeled shifts** to the own-case selection loss, never
as a recomputed number from the smaller common-case sample. A Brier row without
a recorded `loss` is left uncorrected rather than shifting its MAE. Otherwise the correction
would silently change the sample the headline number refers to.

---

## 5. Promotion gates

### Selection loss

*Implemented in: `metrics/selection_loss.py`*

Every ranking and test below uses one loss per target kind. A probability
target (PoP) uses squared error, so its mean is the Brier score. Every other
target uses absolute error, whose mean is the MAE.

The board carries this as its `loss` column, next to the reported `mae`.
Squared error is used for probabilities because it is strictly proper for a
binary outcome: only the true probability minimizes it. Absolute error is
minimized by the median outcome, 0 or 1.

The rule applies to:

- the board order and the reference fallback;
- DM skill and losses, so PoP skill is a Brier skill score;
- the MCS loss matrix, the e-process and the incumbent retention guard;
- the winner's-curse shifts, which apply to the selection loss (§4);
- the selection reason: "lowest backtest Brier among promotable common-case
  methods" for PoP;
- the gap ratio in "Blocked promotions";
- the live gate (§6).

`best_mae` and `mae_gap` remain true MAE.

*Implemented in: `reports/leaderboard.py::slice_winners`,
`reports/leaderboard.py::_slice_choice`, `reports/leaderboard.py::_mcs_gate`,
`reports/leaderboard.py::_pooled_daily_gate`,
`serve/selection.py::_elect_slices`,
`reports/eprocess.py::EProcessStore.preview_pair`,
`reports/approval_report.py::approved_board_scores`*

**Serving eligibility** requires all four conditions:

$$\text{coverage} \ge 0.8, \qquad n \ge 8, \qquad n_{\text{valid\_times}} \ge 8, \qquad n_{\text{overflow}} = 0$$

The comparison uses every configured reference. An overflowing reference can
still supply finite losses when it clears the coverage and sample floors and
the comparison has at least eight paired valid times. Legacy DM and sequential
tests pair the candidate with each reference. MCS also tests pairs, on the
cases the candidate and all its references share. Incomplete sequential comparisons assess usable pairs on copies of
their betting state. The store advances only when all required comparisons can run.

Then one of three rules (`[promotion] rule`):

| Rule | Condition to promote |
|---|---|
| `legacy` | $\text{skill} > 0$ **and** $p_{\text{DM}} < 0.05$ against every reference |
| `mcs` | candidate alone survives a two-method MCS with **each** reference (§1) |
| `seq_mcs` | e-process wealth $\ge \ln(1/\alpha)$ against every reference |

`mcs` is the code default and the recommended rule; `alpha = 0.1`. A host's
`config.toml` sets the rule it actually runs, and the release records it.
`seq_mcs` remains available, but its wealth grows on serially correlated loss
differentials even when mean skill is zero
([theory](../theory.md#but-dm-is-no-longer-what-decides-promotion),
[assessment](../research/review-assessment-2026-12-16.md#seq_mcs-is-anti-conservative)).

Gate failures can fall back to the best eligible reference by selection loss, with
`equal_weight` breaking exact ties. To attribute a shortfall to overflow, count
the flagged reference rows as available on their original issue and valid times
and check whether that restores the applicable coverage and sample floors.
This availability check supplies zero additional loss rows to the tests. An
available pairwise rejection keeps its ordinary gate label. MCS evaluates its
pairs on the observed shared matrix at eight or more valid times. A rejection keeps
`mcs_not_separated`. A favorable result still needs each reference to meet its
coverage and sample floors. If overflow is the remaining barrier, the decision
uses `reference_overflow`, but only when the restored valid times also clear
the block floor above (`_ReferenceAvailability.reason`). A restored matrix that
is still too thin to bootstrap is labelled `mcs_thin_matrix`, because restoring
the reference would not have made the slice decidable. A shortfall that
persists after counting the flagged rows keeps its ordinary missing or thin
label.
Promotion carries a compatible incumbent that meets serving eligibility in
the decision scope, preserving its existing evidence and live quality checks.

`_DAILY_GATE_POOL` pools `D3-4` / `D5-7` / `D8-10` **for the gate only** —
scoring and selection stay per fine bucket — labeled `gate = "pooled_D3-10"`.
The gate ranks eligible methods by point MAE and uses the same serving and
comparison eligibility rules on the pooled rows. MCS and sequential MCS try
pooling for a fine bucket with no eligible method, a missing comparison matrix,
a thin MCS matrix, or a `reference_overflow` verdict. They also try pooling when
every reference is present and at least one still falls below the sample or
coverage floors after counting flagged cases. A pooled `missing_reference`
verdict leaves the fine-bucket verdict in effect, including a `reference_overflow`
deferral. The pool can supply a healthy fallback when the fine bucket has no
eligible method. Quantile grids are evaluated within each fine bucket.
Long daily leads individually have too few valid times to clear $n \ge 8$, and
pooling for the *decision* while keeping the fine buckets for the *estimate* is
the honest compromise.

The report's approved-method gap uses the currently approved method's backtest
MAE and the lowest MAE with zero recorded overflow on the same live board and
fine bucket. Healthy methods below the coverage or sample floors can establish
that benchmark. The default alert threshold is a relative gap greater than
0.15, and a positive gap over a zero minimum also qualifies. The approval
lookup uses the serving compatibility checks for the requested truth semantics.

### Incumbent retention — the winner-curse guard

*Implemented in: `serve/selection.py::_retained_incumbent`,
`reports/winner_curse.py::should_retain_incumbent`*

The raw argmin churns on near-ties: two methods separated by less than their
sampling noise trade the slice back and forth, and every trade re-realizes the
argmin's optimism (§4). Selection therefore keeps the **previous release's
method** when all of the following hold:

1. today's winner was a true slice argmin pick (canonical decision ∈ {∅,
   `eligibility`} and `evidence_scope="slice"`); a gate-forced reference or pooled
   winner is never overridden;
2. the incumbent is a *different* method, is **not** `equal_weight` or a
   configured safety-class reference (retaining a fallback by name would
   outlast the demotion's own 14-day re-hearing), and passes the
   eligibility bar on the **current** board with the same truth semantics;
3. $\overline{d} \le \texttt{\_RETENTION\_SE\_MULT} \times
   \widehat{SE}_{\text{boot}}(\overline{d})$, where
   $d_t = \ell_t^{\text{incumbent}} - \ell_t^{\text{winner}}$ is the **paired**
   per-valid-time loss difference on the collapsed common-case matrix and the
   SE is its mean's standard error under the same moving-block bootstrap the
   MCS gate and §4's bias estimate use. Pairing is deliberate (the
   Diebold–Mariano logic): shared weather variance cancels, so a level-based
   SE would overstate the noise and retain too freely.
   `_RETENTION_SE_MULT = 1.0` (a module constant — a config key would rotate
   the config fingerprint on every tweak). Either method missing from the
   common-case matrix, or a thin matrix, means no retention.

A retained `Selection` carries the incumbent's **current-board** `n`/`mae`
(so the live demotion gate in §6 judges it on today's promise, and keeps the
last word), sets the `retained` flag, and persists it in the release payload.
Consequence, documented deliberately: the release id becomes a function of
(evidence, config, code, **previous release**) — path-dependent, but a fixed
point under fixed evidence: re-running with the retained release as the
previous one re-derives the same selections, hashes to the same id, and
dedupes on write. Config pins override retention entirely: pinned slices skip
the guard and always set `retained=False`. Their `n` and `mae` come from the
pinned method's current board row, even when it misses the coverage or sample
floors. An absent or overflowing pinned method has `n=0`, `mae=null`, and no
evaluation attribution.

`reports/eprocess.py::promotion_comparison` computes **both** rules on every
report so the operator can watch them disagree, and
`evidence.gate_verdicts` records the running `gate_agree_rate`.

---

## 6. The live demotion gate

The gate runs during live backtest promotion. Current-time prediction consumes
approved releases and retains its prediction-time safeguards; it does not elect
or demote methods or write another release. Pending or failed products preserve
compatible incumbents until an eligible replacement is approved. Within completed
products, carried choices still pass the live gate even when no new winner exists.
Replacement candidates must have validated current evidence; without a qualifying
reference the incumbent stays and records the blocked verdict.

*Implemented in: `serve/selection.py::apply_live_gate`, `_live_verdict`, `_gate_failure`*

Promotion is not permanent. An unpinned method whose realized error exceeds
its backtest promise fails the live gate:

$$\text{live gate fails if } \quad \text{live\_mae} > \texttt{live\_gap\_factor} \times \text{backtest\_mae}
\quad \text{with } n \ge \texttt{min\_live\_n}$$

For a probability target both sides are Brier scores in place of MAE. The live
side is the n-weighted mean of `live_rmse`², which is exact for mean squared
error. The backtest side is the `loss` recorded on the selection; a release
without one leaves the slice standing. Replacement candidates are ranked in
the same loss. The live-gate ledger's `live_mae` and `backtest_mae` stay MAE;
its `metric`, `live_loss` and `backtest_loss` columns record the comparison the
gate made (null on rows recorded before them, which were all MAE).

The dashboard's `serving diverged` alert is the live gate's verdict on the
current approvals (`serve/selection.py::live_gate_review`). It runs
`apply_live_gate` over the approvals serving resolves now, with each
approval's eligible releases and the gate's evidence (`live_evidence`: truth
rebuilt from the station database, station-anchored cohorts from the last 14
days, every cohort however short, pooled, then the current serving build). A
slice is red when that gate fails it now, in the gate's words. It is not a
forecast of the next promotion, which first elects from the newest scores and
may replace the slice before gating it. No replacement is offered: whether a
reference replaces it is promotion's call. A slice whose `(product, variable)`
has a valid `[predict.methods]` pin is never gated, whatever method its
approval holds, in promotion and in the alert; the pins are listed.
Promotion reads no gate evidence when every slice in scope is pinned. A slice
counts as judged only with `min_live_n` pooled eligible cases **and** a finite
backtest promise in its selection loss (`_backtest_loss`: MAE, or Brier for a
probability), because the gate skips one without. The alert is not evaluable
with no compatible approval, or with none judged; it then says how many
approvals are below the floor and how many have no promise. Approvals still
below the floor are listed with their counts. An approved slice with live
evidence but no promise is named as not evaluable, by its missing metric
("no backtest MAE" or "no backtest Brier"). The served-vs-realized panel
stays broad: every release cohort in the history with at least five scored
rows, from the dataset's saved truth tables, each beside the promise its own
release recorded for the method it served
(`reports/verification.py::compare_to_release_promises`), in the same
`live_loss` and `backtest_loss`, with the release and truth target shown. The
release's truth target is resolved as serving resolves it
(`serve/provenance.py::selection_truth_semantics`, which reads a legacy
release's evaluation context). A cohort of a method its release did not
approve, such as a pin or a fallback, or of another truth target, or of a
release with no resolvable target, has no promise.

`live_gap_factor = 1.5`, `min_live_n = 24`, evidence window
`_LIVE_EVIDENCE_WINDOW = 14 days`.

`pooled_live_skill` pools eligible release cohorts with an $n$-weighted mean
(exact for MAE). This is necessary rather than convenient: a release lives about
a day, while a 24–48 h forecast's truth arrives a day or two later, so no single
release ever accumulates 24 scored cases on its own. Without pooling the gate
would never fire.

Pooling also dilutes a serving change: a serving-only commit keeps the score
approvals, so up to 14 days of healthy cases from the previous build sit beside
the new build's errors. Each history row records the `serving_build` that
served it (`evaluation.serving_identity()`), and the gate applies the same test
to the current build's cases alone. When an issue was served more than once,
only the archived document's rows count, each once and under the build that
served that document, so a restored earlier document is not charged to the
build of the revision in between. Once those reach `min_live_n`, a failure
there demotes even when the pooled evidence passes; the verdict ends "in the
current serving build".
The current build can only add a demotion, never keep a method the pooled
evidence fails. Rows written before the column existed, or rebuilt from an
archived document, have no build and count only in the pool.

The gate counts every release cohort, however short. Reports keep a cohort
only from five scored rows (`reports/verification.py::cohort_quality`), but
`live_evidence` passes `min_rows=1` and applies `min_live_n` after
pooling: six day-long releases of four cases are 24 cases. History records a
served document once. `serve/history.py::append_history` adds nothing when
every row of a document is already recorded among the rows of the same issue,
and `predict --now` never appends the archived document it replays, so
reissuing a forecast cannot add cases or restamp them with the running build.
Every append, including one that adds no rows, then leaves the issue's archive
in `served_forecasts/` holding the document it was given. Only rows that match
the archive count (`station_history`), so after A, then B, then A again at one
instant the gate scores A's rows, not B's.

Replacement candidates are eligible members of `gate_references`, including
per-variable overrides and the minutely interpolation/persistence references.
References themselves are monitored. The current method cannot replace itself.
A candidate must have finite nonnegative backtest MAE **strictly below** the
failing method's live MAE in every cohort that fails it (pooled, the current
build, or both). Its own live evidence is then read cohort by cohort, pooled
and the current build, and compared with the failing method's evidence in the
same cohort, never with another cohort's (`_replacement_rank`). In each cohort
where it has at least `min_live_n` compatible cases:

- it must not exceed `live_gap_factor` times its own backtest MAE, since a
  mature failure in either cohort would demote it once it served;
- in a cohort that fails the incumbent, its live MAE must be strictly lower
  than the incumbent's there;
- in the current build, when the incumbent also has `min_live_n` cases there,
  its live MAE must be strictly lower too, so a pooled failure never swaps in
  a method the running build serves worse.

Where the incumbent has too few cases in a cohort, only the candidate's own
guard applies there. With promises of 1.0 (incumbent) and 1.2 (candidate) and
the factor 1.5, an incumbent failing pooled at 1.60 and in the current build at
4.00 is replaced by a candidate at 1.30 pooled and 1.70 in the current build.
One failing pooled at 1.60 but healthy in the current build at 1.40 is not
replaced by a candidate at 1.30 and 1.45.

Rank qualifying candidates by the largest of backtest MAE and each mature live
MAE; without mature live evidence use backtest MAE. Exact ties prefer `equal_weight`,
then configured reference order. Backtest qualification is an operational
**proxy**, not a guarantee of better realized accuracy: methods can have
served different recent cases. If none qualifies, keep the current method and
statistics. `live gate failed` / `replacement blocked` measurements are
separate typed diagnostics in `history/live_gate.parquet`, not changes to the
incumbent's approval reason or content identity. No unscored fallback is synthesized. Config pins remain exempt.

**Pins and references must be servable.** Promotion refuses to run, before
any approval is committed (`UnservableConfigError`), when:

- a `[predict.methods]` pin names an unregistered method, a target that is not
  served, or a method `supports_product` rejects for that target. Promotion
  used to approve such a pin and every `predict` then refused it;
- a `[promotion.references]` method is unregistered or withheld for that
  variable in a product it gates. The engine never scores it, so every fresh
  evaluation of the slice would be skipped.

Serving ignores a bad pin with a logged warning and keeps the approved choice;
references do not affect serving. `report` raises a red `config unservable`
alert per problem (`serve/selection.py::servable_config_problems`). These are
checked at promotion, not when the config loads, so a bad entry stops the next
approval without stopping `predict`.

`apply_live_gate(fallbacks=...)` remains a compatibility adapter: its candidates
must pass the same scored quality guard as `replacement_candidates`. Supplying
an unscored fallback does not make it eligible.

Schema-6 minutely points carry the release and reason of the path construction
actually used. History and verification retain that provenance, enabling
prospective minutely live gating. Substituted/native paths and older minutely
history cannot testify for a promoted construction they did not serve.

---

## 7. What all of this produces

A `ModelRelease` — an immutable record pinning method, product, variable, lead
bucket, the evaluation that justified it, and the dataset/config/code
fingerprints under which it was earned. Serving reads releases, not leaderboards;
a release whose fingerprints no longer match the live system is not used, and
`predict` reports `status="degraded"` rather than serving evidence it cannot vouch
for.

*Implemented in: `serve/selection.py::degraded_method_for`, `serve/selection.py::fallback_chain`, `serve/predict.py::_with_fallbacks`, `serve/predict.py::_cold_start_allowed`*

| Situation | Served method | Release id |
|---|---|---|
| slice without compatible evidence (`DEGRADED_METHOD`) | `grounded_equal_weight` refit on the as-of training slice | none |
| …for `precip_mm`, `precip_sum_mm` | `orographic_equal_weight` with an effective station prior, otherwise `equal_weight` | none |
| …for `pop` | `equal_weight` under the wet-evidence guard | none |
| automatic degraded selection or unreleased config pin to `grounded_equal_weight` or `orographic_equal_weight` with no training truth | `equal_weight`, labelled cold start | none |
| promoted method abstains (NaN) for a row | first finite degraded method, then `equal_weight` | none |

Degraded rows use the station bias correction where the training data support it. The fit-free provider mean had served
console offsets straight to readers: in October 2026, degraded rows averaged
+26.6 hPa pressure, +3.2 m/s wind and −11 %RH humidity bias against the station.
A row served by `fallback_chain` is labelled `degraded fallback: <method> gave no
value for this row`. Rows with no finite fallback can remain null. An explicit
`--method` keeps its selected method even during cold start.
### Evidence consistency and memory

*Implemented in: `serve/evidence.py`, `serve/score_scan.py`*

Each evaluation must have one source/feature set, window, creation time, and
identity, plus one semantics value per variable. Conflicting evaluations are
logged and excluded as a whole, including fragments across files. Selection
then considers the older complete evaluations. Contexts, evaluation IDs, and
training cutoff travel together in one typed release-evidence summary. Null
semantics normalize to `inst` in both scan phases. Context conflicts are
validated before requested-semantics filtering; fragment counts and decoded
rows use the same normalized eligibility rule.

Selection first scans compact metadata and method-presence summaries, then
materializes only the newest complete evaluation for each slice. Compatibility
filters run in lazy Parquet scans; source provenance is checked before those
filters. `SCORE_BATCH_ROWS = 65_536` bounds each materialization batch.
`MAX_SCORE_SCAN_ATTEMPTS = 3` bounds fresh catalog attempts. Within each catalog,
a materialization disappearance/change invalidates every known affected
evaluation across all slices and reconsiders the newest remaining complete
evaluation. Each fallback must enlarge the invalid set, so the finite catalog
bounds that loop without capping the number of older evaluations considered.
Catalog disappearance or a materialization failure without invalidation progress
restarts from a fresh listing, carrying known exclusions into later attempts.
Evaluation identity is read from columns rather than inferred from filenames.
Exhausting the fresh-catalog budget returns no evidence. Null semantics are
normalized to `inst` at the live-scan boundary. Degraded diagnosis reads only
identity columns.

The scan returns selected slices, validated evaluation contexts, and each
slice's maximum valid time. Release evidence reuses those contexts and cutoffs
only for selections with evaluation attribution, projecting semantics to their
selected variables in deterministic order. It does not scan retained score
frames again to reconstruct contexts.

The shared `reports/eprocess.py::product_eprocess_store` loads each product's
live wealth once per caller-owned cache, keyed by product and pinned to the
configuration/code identities. It has no promotion-rule policy and never
persists state. Serving and standalone dashboard readers consult it only under
`seq_mcs`; report loads live wealth under every rule so its rule comparison and
wealth ledger remain available. Only report saves the store, following the
[sequential evidence convention](bibliography.md#verification-testing-and-selection).

Report passes its raw leaderboard and corrected winners into
`dashboard/score_summary.py::summarize_scores` under `mcs` and `legacy`, bypassing
those derivations while still collecting calibration/provenance/fold summaries.
Under `seq_mcs`, dashboard derivation remains independent after all report wealth
updates are persisted, preserving the final-store interpretation of earlier
evaluations. No full score frames or wealth stores are retained in dashboard
summaries.

Leaderboard and loss builders project required columns before partitions,
filters, and joins, and reference frames are cached per slice. Polars generally
shares long string payload buffers through these operations while allocating
column views and numeric buffers; memory savings therefore depend on rows,
columns, and retained buffers, not simply JSON string length. See the Polars
StringView reference in [Bibliography](bibliography.md#3-operational-analogues)
and the [score fallback and report-reuse benchmark](../research/score-readers-2026-10-11.md).

Deploying these source changes changes the code fingerprint and requires fresh
compatible `backtest --source live` / `report` evidence. Existing artifacts
remain intact. Attributed minutely live evidence accumulates from schema-6
forecasts prospectively.

### Decision metadata

Implemented in: `selection_decisions.py`, `reports/leaderboard.py`,
`serve/selection.py`, `reports/winner_curse.py`, `reports/eprocess.py`.

`decision_gate` retains the statistical decision. The canonical accessor prefers
its non-null value, otherwise uses `gate` for compatible rows. The producer never
replaces a rejection with eligibility. `board_minimum_ineligible` is independent
Boolean context, and `evidence_scope` is `slice` or `pooled_D3-10`. Pooled rejection
retains both its scope and its rejection/exclusion explanation. Comparison gate
columns use the canonical decision with corresponding scope and exclusion columns.
This repairs decision propagation; tests, thresholds and candidate mathematics
are unchanged. Selection-reason formatting remains shared through serialization.
