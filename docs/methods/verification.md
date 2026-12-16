# Verification and the evaluation protocol

A forecasting system that cannot honestly measure itself is a random number
generator with good marketing. This page specifies the scores, the significance
machinery, and the protocol that makes both meaningful. The *decision* procedure
built on top — which method actually gets promoted — is
[model selection](model-selection.md).

---

## 1. Point scores

*Implemented in: `metrics/deterministic.py`*

$$\text{MAE} = \frac{1}{n}\sum_t |y_t - \hat{y}_t|
\qquad
\text{RMSE} = \sqrt{\frac{1}{n}\sum_t (y_t - \hat{y}_t)^2}
\qquad
\text{bias} = \frac{1}{n}\sum_t (\hat{y}_t - y_t)$$

MAE is the promotion metric. Bias gets its own column rather than being folded
into MAE, because a method can have unremarkable MAE while being systematically
and *correctably* wrong — that column is what caught the defect recorded in
[ADR 0004](../adr/0004-grounding-defaults-to-bias-only.md).

Note the estimand mismatch this creates: MAE is minimized by the conditional
median, RMSE by the conditional mean. Methods fitted by least squares and
promoted on MAE are optimizing one functional and judged on another. See
[notation §5](notation.md#5-estimands-and-losses).

---

## 2. Probabilistic scores

*Implemented in: `metrics/probabilistic.py` — the only module that touches `scoringrules`*

### Pinball loss

$$\rho_\tau(y, q) = \max\bigl(\tau(y - q),\ (\tau - 1)(y - q)\bigr)$$

The proper scoring rule for a single quantile; minimized in expectation by the
true $\tau$-quantile.

### CRPS

The continuous ranked probability score is the integral of the Brier score over
all thresholds, and equivalently $2\int_0^1 \rho_\tau\,d\tau$. The leaderboard
reports the **energy form for an ensemble**, evaluated on the sorted quantile
grid treated as members (`crps_ensemble`, via `scoringrules`).

A quantile-grid approximation also exists, and it is worth being precise about
because a common shorthand gets it wrong. `crps_from_quantiles` is **not** twice
the mean pinball loss — it is a weighted rectangle rule over probability levels:

$$\widehat{\text{CRPS}} = 2\sum_i w_i\,\overline{\rho_{\tau_i}},
\qquad
w_i = \frac{\tau_{i+1} - \tau_{i-1}}{2}$$

with the first and last weights closed against the boundaries $0$ and $1$:
$w_1 = (\tau_1 + \tau_2)/2 - 0$ and $w_m = 1 - (\tau_{m-1} + \tau_m)/2$. The two
coincide only for an equally-spaced grid; the board reports the energy form.
Levels must be strictly increasing within $(0,1)$ or the function raises.

### Brier score and reliability

$$\text{BS} = \frac{1}{n}\sum_t (p_t - o_t)^2$$

for PoP against binary occurrence. `reliability_bins` produces the calibration
table — forecast probability versus observed frequency over 10 bins — because a
probability scored only by MAE is a probability nobody is checking the
calibration of.

### PIT and coverage

$$\text{PIT}_t = \widehat{F}_t(y_t)$$

computed by interpolating truth into the quantile grid (clipped to $[0,1]$ at the
ends). A calibrated forecast has uniform PIT; the histogram's shape names the
failure — U-shaped means under-dispersed, hump-shaped over-dispersed, sloped
means biased. `empirical_coverage` reports the fraction of truths inside a
declared interval, checked against nominal.

### Dashboard diagnostics

*Implemented in: `dashboard/score_summary.py`, `dashboard/zones/evaluation.py`*

The dashboard retains a 10-bin PIT histogram on `[0, 1]` from the largest
[usable decoded level group](calibration.md#6-post-hoc-quantile-recalibration)
and PoP reliability bins when at least 20 probability rows are available. PIT and reliability
derivation have independent failure guards: either failed diagnostic receives
an amber warning while valid leaderboard, winner, and other diagnostic results
remain available. The summary flags `pit_unusable` and `reliability_unusable`
describe these local failures; `unusable` is reserved for core scoring failures.
These views use the proper-score conventions cited in
[Bibliography](bibliography.md#verification-testing-and-selection).

---

## 3. Skill

Skill is always relative, and always relative to a **named** reference:

$$\text{skill} = 1 - \frac{\text{MAE}_{\text{method}}}{\text{MAE}_{\text{reference}}}$$

The default references are three:

| Reference | What beating it proves |
|---|---|
| `best_provider` | you beat the best single API, chosen per bucket by training MAE |
| `equal_weight` | the **raw**, ungrounded arithmetic mean — beating it proves *grounding* works |
| `damped_grounded_equal_weight` | grounded, climatology-damped equal weight — the strong baseline |

Three, not one, because each answers a different question, and "we beat the worst
provider" is not a claim worth making. Per-variable overrides live in
`[promotion.references]`; the leaderboard computes columns for the *union* of
defaults and overrides so a pinned `skill_vs_equal_weight` column never silently
changes meaning when someone edits config.

The floor every method must clear is the baseline set: `persistence` (the current
station reading held constant), `climatology` (ridge-regularized Fourier
regression of truth on month and hour), and `best_provider`.

---

## 4. Diebold–Mariano

*Implemented in: `metrics/dm.py::diebold_mariano`*

An MAE difference of 0.02 °C over 700 samples is noise. DM tests
$H_0$: equal expected loss, on the **paired** loss differentials
$d_t = \ell^A_t - \ell^B_t$.

$$\text{DM} = \frac{\bar{d}}{\sqrt{\widehat{\operatorname{Var}}(\bar{d})}} \cdot \text{HLN}(n, h)$$

**Bartlett-kernel HAC variance.** At multi-hour leads, consecutive forecast errors
are serially correlated and the naive variance is far too small. With bandwidth
$L$:

$$\widehat{\operatorname{Var}}(\bar{d}) = \frac{1}{n}\left(\hat\gamma_0 +
2\sum_{j=1}^{\min(L,\,n-1)} \left(1 - \frac{j}{L+1}\right)\hat\gamma_j\right)$$

floored at 0 (a truncated HAC estimator can go negative).

**Harvey–Leybourne–Newbold correction**, with a Student-$t(n-1)$ reference,
because these slices have hundreds rather than millions of samples:

$$\text{HLN}(n, h) = \sqrt{\frac{n + 1 - 2h + h(h-1)/n}{n}}$$

**Horizon and bandwidth are separate.** `reports/leaderboard.py::_dm_columns`
sets the forecast horizon $h$ from the comparison's shortest lead $\ell$,
counted in the product's step (hours, minutes or days), and passes the floor
$f$ as `hac_lags`:

$$h - 1 = \min\bigl(\ell,\ \max(47, f),\ n - 2\bigr),
\qquad L = \max(h - 1,\ f)$$

The floor $f$ is 24 for hourly, 60 for minutely and 2 for daily
(`_DM_LAG_FLOOR`). Collapsed losses stay correlated for about a day at every
lead, so a 0–1 h comparison runs with 24 lags rather than none. The floor
widens only the HAC bandwidth $L$; HLN uses $h$. Until 2026-12 the floor was
passed as $h$ itself, so HLN shrank every short-series statistic toward zero
($p \approx 1$ for $n \le 25$ hourly). The differentials are absolute
errors, or squared errors for PoP
([selection loss](model-selection.md#selection-loss)).

**Guards.** `MIN_SAMPLES = 8`; $h \ge 1$ and $h < n$ required. With
$n < 2(L + 1)$ the variance cannot be estimated at that bandwidth, so the
p-value is null (not significant) rather than a number that only looks like
evidence: 50 hourly, 122 minutely or 6 daily samples at the floors. A zero variance
with a nonzero mean yields $\pm\infty$ and $p = 0$ — the honest reading of "these
two methods differ identically on every case".

$n$ is printed next to every leaderboard row, so a thin daily slice announces its
own lack of power rather than hiding behind a p-value.

!!! warning "DM is a test, not a decision procedure"
    A leaderboard runs dozens of these every night, on overlapping data, and
    re-reads them daily. Taking the argmin and calling it the winner commits
    three errors at once — multiplicity, optional stopping, and the winner's
    curse. What DM feeds is [model selection](model-selection.md); it is no
    longer the arbiter itself.

---

## 5. Rolling-origin protocol

*Implemented in: `backtest/splits.py`, `backtest/engine.py`*

At each origin $O$:

$$\text{train} = \{t : \texttt{truth\_known\_at}_t \le O\},
\qquad
\text{test} = \{t : T_t \in (O,\ O + \text{step}]\}$$

The subtlety is entirely in the first line. It is **not** $T_t \le O$. A row
issued yesterday *about tomorrow* has an issue time in the past and a truth that
has not happened yet; training on it is leakage.

$$
\texttt{truth\_known\_at} = \begin{cases}
V + 5\text{ min}, & \text{minutely}\\
V + 2\text{ h}, & \text{hourly (the hour must end, plus ingest lag)}\\
\text{end of local day} + 1\text{ h}, & \text{daily}
\end{cases}
$$

Fold plans are computed in epoch microseconds. Both **expanding** and **rolling**
(180-day) windows are supported and reported side by side, because they answer
different questions: expanding asks *what do you know?*, rolling asks *what have
you learned lately?*

### Scored hourly horizon

*Implemented in: `backtest/engine.py::_scored_lead_mask`, `leads.py::HOURLY_HORIZON_HOURS`*

Hourly test rows are scored only when $\ell < L_{\max}$, where
$L_{\max}$ is `[backtest] max_scored_lead_hours`. It defaults to
`HOURLY_HORIZON_HOURS` = 96, the horizon the hourly product serves
(`serve/predict.py` keeps $\ell < 96$), so the last scored bucket is `48-96h`.
`config.py::_scored_lead_cap` refuses $L_{\max} < 96$, which would approve a
method for served leads it was never scored on.

The cap applies to the test set only. Training rows, fold origins and
`truth_known_at` are as above, and the daily product is never capped. Blender
predictions are row-wise given the fitted state, so a capped run's scores equal
an uncapped run's on every lead both score. The longer buckets used to cost a fit
on every fold for selections that no served value used.

### Evaluation outcomes and snapshot clock

*Implemented in: `backtest/splits.py`, `backtest/outcomes.py`,
`backtest/engine.py`, `backtest/minutely.py`,
`dataset/evaluation_snapshot.py`, `cli.py`*

The planner's first origin is the first issue plus `initial_train_days`
(default 90); an issue must occur strictly after it. `step_days` (default 7)
spaces later origins, rather than requiring a full first test interval.
Producers distinguish `evaluated`, `pending`, `not_applicable`, and `failed`.
Any emitted scores complete a product. Otherwise valid short clocks are pending;
future test truth is pending only when slices with usable training have eligible
test truth clocks later than the observation cutoff. Unusable variables do not
veto usable slices; all-unusable training, due-but-missing truth, and mature
zero-score output remain failures. Truth delays above are unchanged.

Live and synthetic manifests add `truth_snapshot_at`, captured before the
consistent observation read; `created_at` remains publication time. Synthetic
truth and causal features use the same read. Virtual synthetic issue times need
not precede those clocks. Neither timestamp enters the content fingerprint.
Input hashes and required schemas are always validated. Missing/malformed maturity
clocks permit positive scoring and short-history pending, but cannot grant
`awaiting_truth`; publication time, file modification time, and backtest wall time
are never substitutes. CLI pending exit 3 retains the historical `no_folds` ledger
classification. Products are evaluated independently under unchanged gates.

### Approved decisions and compatible retention

*Implemented in: `serve/selection.py`, `serve/score_scan.py`, `reports/leaderboard.py`,
`serve/evidence.py`, `serve/approvals.py`,
`reports/evidence.py`, `reports/operations.py`, `serve/provenance.py`, `evaluation.py`, `cli.py`, `status.py`, `runs.py`*

Only completed products in a live backtest may receive new selections. Prediction
loads approvals without elections, promotion-time live gates, or release writes.
Promotion validates the selected point score boards before elections and pooled
daily gates. An invalid board reports `promotion_evidence_invalid`, the evaluation,
the slice, and the validation reason. Existing approvals and completed score files are preserved.
Automatic eligibility requires at least 80% case coverage, eight answers on at
least eight distinct valid times, and zero recorded point overflows. An overflow
excludes the method from new selections and renewal on the affected slice or
pooled D3–10 evidence. A reference can supply usable finite paired losses even
when it cannot serve. A thin comparison caused by reference overflow can defer
renewal and preserve a compatible incumbent with its original evidence. See
[promotion gates](model-selection.md#5-promotion-gates).
Explicit config pins use unscored selections when
the pinned method's latest evidence overflowed.
Compatible incumbents survive pending, failed, unrequested, and completed slices
without a qualifying replacement. Code, configuration, product sources, exact
feature set, and truth semantics must match; data-only fingerprint rotation does
not retire an approval. Each selection and context retain their original dataset
and evaluation identity and available cutoff. New releases identify their creation
dataset separately from retained evidence. Legacy records remain readable without
invented context. Historical reconstruction retains exact dataset and issue-time
checks. `PromotionResult.created` is decided under the release write lock so
retention and duplicate writes are never logged as new promotions.

A single locked approval snapshot supplies promotion decisions. Current managed
approvals follow committed sequence without wall-clock eligibility checks; legacy
implicit approvals require publication-time eligibility behind managed events.
UTC conversion overflow, missing zones and malformed clocks are excluded.
Historical queries require publication, approval and conservative visibility within
the cutoff. `visible_at` is the maximum of actual approval time, stored publication
time and all preceding managed visibility floors; older events derive this floor
without rewrites. Events retain actual commit time in `approved_at`. First approval
versus reapproval uses committed history, independently of historical visibility.

Only final selected-variable contexts are merged. Required context omissions and
conflicts are typed failures before any content/event publication. Known legacy
references survive missing context without invented cutoffs. Blocked live gates
retain selection identity and record measurements separately in the bounded
`live_gate` telemetry ledger (730 days, 100,000 rows); statistical constants and
reference qualifications remain unchanged. The diagnostic batch captures identity
once and records after unlocking, even when approval publication fails.
Active/recent-served legacy references
can protect scores without authorizing predictions. Churn uses separate publication
and approval clocks, sequence order and approval identity; old rows normalize in
memory without rewriting evidence.

Snapshot enumeration uses explicit directory scans. Typed path/category/detail
issues retain damaged release/event files, invalid identities/clocks and listing
failures. Visibility and authorization ordering are cached once per snapshot.
Historical adapters also check externally supplied content publication clocks.
Expected publication failures and stale decisions are typed promotion-only
outcomes, preserving evaluation failures and diagnostics. Unknown evaluation
placeholders never enter live-gate cohorts.

### Bounded score persistence

*Implemented in: `backtest/engine.py::iter_backtest_scores`,
`backtest/minutely.py::iter_minutely_scores`, `backtest/scores.py`,
`backtest/score_storage.py`, `storage.py`,
`reports/operations.py::prune_scores_files`, `cli.py`*

Published retention keeps the newest 3 scores per product/source/window group,
current active evidence and approvals from the last 7 days. A genuinely missing
active pointer protects the newest current approval together with ready documents
served in the last 6 hours; an explicit empty pointer preserves degraded semantics.
Corrupt pointers, unreadable archives, unverifiable release/event metadata and
listing failures suspend all published-score deletion in actual and dry runs.
Future managed clocks remain usable under current sequence ordering. Uncertain
legacy clocks suspend protection decisions rather than authorize serving or lose
scores. `PruneResult.skipped` identifies the exact affected paths; exits retain
existing semantics and temporary cleanup remains independent. Dashboard artifact
warnings expose verification failures. No historical artifact is repaired or
rewritten automatically.

The CLI retains the same fold/variable/method order and fits exactly the same
models. `SCORE_BATCH_ROWS = 65_536` slices predictions before stamping or quantile
JSON serialization. Stamping sets the Boolean `prediction_overflow` for either
infinity, stores non-finite point predictions as null, and retains their truth
rows for coverage. `NaN` remains an abstention. Leaderboards count marked rows
with finite truth as `n_overflow` before dropping null predictions for point
metrics. Readers default the flag to false for legacy score files. All string
columns except `quantiles_json` use dynamic categorical codes inside these
batches. The writer buffers at most 65,536 rows
and writes one Parquet row group per full buffer, then the final partial buffer.

PyArrow writes with Zstandard level 3, dictionary encoding for categorical
columns and `store_schema=False`; omitting Arrow schema metadata preserves the
existing String columns when Polars reads the stored file. UTC timestamps,
nulls, Float64 predictions and quantile JSON retain their existing meanings.
One evaluation ID spans each product's batches. Schema or identity mismatch,
iteration/write/close failure, or handled interruption before commit aborts publication.
The producer and writer close before atomic replacement, with existing output
permissions preserved. Empty score streams use the score schema, including the flag.

Full prediction and truth arrays must have exactly one value per key before
batching; quantiles must be two-dimensional with the same row count and a width
matching nonempty quantile levels. Levels must be finite, strictly increasing and
inside `(0, 1)`; nonempty levels without quantiles are rejected. Point-only
`None`/empty level metadata retains its historical JSON representation. Hourly
and daily keys and supervised arrays share the same finite-truth filter, as does
minutely proxy training; invalid truth is excluded before empty-fold checks. Each compact
batch is cast directly to the canonical schema, retaining the former timestamp
and numeric normalization. Naive datetimes are interpreted as UTC, matching the
materializing API; aware datetimes convert to UTC while preserving instants.
PyArrow loads only in the writer. Ordinary secondary
close failures annotate the original error; a new cancellation or process-exit
exception during cleanup propagates with its original exception context.
Both score writers use independent OS-backed leases for private
`.score-stage-v1.<destination>.<16 lowercase hex>.tmp` stages and their `.lease`
companions. Leases span encoding, producer closure and atomic replacement, while
`.score-stage-v1.lock` guards only allocation, replacement and removal. Writers
can encode concurrently, including to the same destination (last replacement
wins). The guard reenters on the same process/thread using the directory's
filesystem identity; recovery always uses fresh lease handles, so it cannot
reclaim a live stage even inside the writer thread.

`SCORE_COORDINATION_TIMEOUT_S = 60.0` bounds each publication guard acquisition.
Allocation and publication each have that budget (up to 120 seconds combined,
excluding model computation and other locks). Only acquisition contention becomes
`ScoreCoordinationTimeout`; CLI backtest, maintenance and recovery return 75,
release the pipeline lock and skip promotion. Cleanup acquisitions are nonblocking. Readers never take these locks. Backtest startup
and `prune-scores` discover candidates outside coordination and revalidate each
under its own short guard and fresh lease. The guard releases between candidates;
contention defers the remainder. Only inactive private stages are reclaimed,
including payload-only allocation and lease-only publication remnants. Legacy names, unrelated stores,
symlinks and malformed names remain untouched. Dry runs may create lock metadata
but never explicitly unlink payloads or companions. Only payloads contribute to
temporary counts/bytes, and completed-evaluation retention meanings are unchanged.
Ordinary housekeeping errors after publication produce diagnostics without
turning a committed write into failure. Deletion accounting survives release
errors; `ScoreCoordinationReleaseError` retains the guard path and original cause,
supports ordinary pickle round trips with notes and cause chaining, and stops
recovery by raising if guard release fails. Its optional `partial_result` contains
a `ScoreTempCleanup` with completed payload paths, decimal megabytes and prior
nonfatal `skipped` diagnostics; the exception also carries the partial-counts/bytes
note. The fatal release failure is not duplicated in `skipped`. Pickle and process
transport preserve this partial result, metadata and notes. Current CPython process
executors may substitute a remote traceback as `__cause__`; callers use `.cause`
for original exception metadata rather than depending on that representation.
Backtest startup catches the release error before invoking product writers and
prints partial progress plus one fatal diagnostic. Both startup
and uncommitted writer release failures are handled by CLI backtest, maintenance
and recovery with exit 1, journal failure kind `score_coordination_release`, the
diagnostic in `error_detail`, and no promotion. `prune-scores` retains its partial
temporary counts and diagnostic while continuing published-score retention.
It then returns exit 1, including for dry runs and unverifiable-release early
returns, and journals the same failure kind. `PruneResult.coordination_release_failure`
contains an immutable `ScoreCoordinationFailure`: lock path, cause type name,
message and notes. Neither this snapshot nor `ScoreTempCleanup` contains an
exception, traceback or lock reference.

Every failed directory-guard release, including during an existing failure or
control-flow exception, records a snapshot in a process-wide registry protected
by a mutex. The key is `(pid, st_dev, st_ino)`, separate from thread-local reentrant
ownership. Acquisition checks this registry before reentrant bypass and before
translating a timeout; known failures raise fresh typed exceptions with synthetic
causes describing the original failure. Aliases and other threads therefore fail
immediately rather than waiting `SCORE_COORDINATION_TIMEOUT_S = 60.0`. Markers
persist until process exit, even if finalization subsequently unlocks the guard.
An `os.register_at_fork` child callback resets the registry and mutex. Committed
publications retain warning-only behavior; a final-product release warning alone
does not fail backtest or suppress promotion. Later coordination still fails.

Diagnostics identify the affected
resource and cleanup phase. Unexpected programming errors in recovery work
propagate with partial payload counts and bytes in an exception note. One internal
progress accumulator records these immediately after each successful payload
action, before housekeeping. Expected standalone `OSError` lease-release and
companion-removal errors remain best effort; standalone programming errors in
either phase propagate. Ordinary secondary cleanup errors annotate a pending
failure, while new control-flow exceptions propagate with the
original context. Committed warnings retain all secondary notes and distinguish
release attempts, retry outcomes and the lease's final reported ownership state
(`still held`, `reported released` or `not held on entry`). Companion-removal
completion is recorded separately, without additional filesystem probes. Expected
payload disappearance is handled before secondary cleanup, so disappearance alone
is silent while later release/companion errors follow the standalone-error policy.

Directory acquisition I/O errors stop the pass with one directory-level diagnostic;
per-file I/O errors under coordination can continue. Recovery skips candidates
whose payload and companion are both absent. It rechecks directory existence
before each acquisition and stops on observed disappearance. Directory removal
after the existence check can race with parent creation by `score_write_lock`,
`locked_path` or FileLock; no strict noncreation guarantee or alternative recovery
lock backend is introduced.

Disposal retains its zero-wait guard attempt. Even handled failures or successful
publications can leave payloads or lease companions when that attempt loses
contention; a later recovery pass reclaims them. The per-thread reentrancy state
is explicitly typed and initialized separately for each thread.

The DataFrame-returning library APIs remain materializing compatibility paths.
The [backtest memory benchmark](../reference/cli.md#backtest-memory-benchmark)
measures score construction and writing separately from model fitting.
The encoding follows the [Polars categorical data guide](https://docs.pola.rs/user-guide/expressions/categorical-data-and-enums/)
and [PyArrow Parquet writer documentation](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetWriter.html).

---

## 6. Leakage: assumed present until proven absent

Four defences, all executable:

1. **Fold-plan invariants** — property-based, via Hypothesis over randomized
   configurations:
   $\max(\texttt{truth\_known\_at}[\text{train}]) \le O < \min(T[\text{test}])$,
   $\text{train} \cap \text{test} = \emptyset$, rolling windows really are bounded.

2. **The poisoning sentinel.** For each fold, corrupt *every* truth value not yet
   knowable at that fold's origin (add $10^6$) and re-run the whole engine.
   Assert the fold's test predictions are **bit-identical**. If future truth
   reaches a model through *any* path — a feature, a fitted aggregate, a stateful
   blender — this test fails. It is the single most valuable test in the codebase,
   because it does not require anyone to have anticipated the leak.

3. **Fresh instances.** The registry stores *factories*, never instances; the
   engine constructs a new blender per fold. A stateful method (the online
   experts) cannot leak yesterday's weights into today's fit.

4. **Feature audit.** No column beginning `t__` may reach a blender —
   enforced in `ForecastMatrix.__post_init__`, so the illegal object cannot be
   constructed.

A fifth discipline sits in the dataset layer rather than the engine: the
**causal QC variant**. Issue-time `obs__` features are filtered by
`apply_causal_qc`, which applies bounds immediately, flags flatlines only once
their duration crosses the threshold, and **omits the isolated-spike rule
entirely** — because that rule needs a *later* sample to fire. See
[truth QC](truth-qc.md#1-station-quality-control).

---

## 7. The provenance wall

Backfilled ("synthetic") and live rows are **never pooled**. They live in
separate files, carry a `source_kind` tag, and any attempt to mix them raises
`MixedProvenanceError`. The provenance is a *filesystem* property — it is in the
matrix filename — not merely a runtime check.

This is not fastidiousness. The synthetic archive contains three open NWP models
at whole-day native offsets (canonical rain starts one hour earlier); the live
archive contains eleven commercial providers
at native cadence. A leaderboard built on the former says nothing about the
latter, and a number quietly averaging the two would be worse than no number.

Identity is tracked by three fingerprints — `dataset_fingerprint` (byte-level,
over stably-sorted parquet), `config_fingerprint`, and `code_identity` — and
new elections require matching fingerprints. `code_identity` digests only the
modules reachable by import from the backtest engines, blenders and dataset
build, and `config_fingerprint` leaves out `[promotion]` and the output
directories, so serving, report and dashboard changes keep evidence valid
([ADR 0007](../adr/0007-evidence-identity-is-the-evaluation-import-closure.md)). Approved decisions may survive a
new dataset fingerprint only under the compatibility checks above; original
evidence retains its own fingerprint. See
[ADR 0005](../adr/0005-promoted-model-releases-are-the-serving-boundary.md).

---

### Approval events and retained evidence

*Implemented in: `serve/approvals.py`, `serve/selection.py`, `serve/evidence.py`,
`evaluation.py`*

Release content is immutable; changed approval decisions commit separate ordered
events under one ledger lock. A → B → A records reapproval, while A → A is unchanged.
Managed content without an event is not approved. Legacy releases use their aware
`promoted_at` clock with publication-time eligibility. Current managed decisions
follow sequence across clock corrections. Historical replay requires publication,
approval and the nondecreasing `visible_at` floor within its cutoff, retaining exact
dataset and issue-time constraints. Invalid, naive and overflowing clocks are
excluded in both modes. Reporting shares the same snapshot; operational pruning
protects current decisions. Nullable approval IDs in
the churn ledger distinguish repeated transitions without duplicating unchanged
reports; legacy ledger rows remain readable.

Combined releases validate shared evaluation identity and union variable semantics.
Nullable per-slice `training_cutoff` values determine the remaining context/release
summaries after replacement; a legacy aggregate never supplies an unknown slice's
cutoff. This is operational provenance policy, not a new statistical gate. Existing
live-gate constants apply to carried choices in completed products, while pending,
failed and unrequested products preserve their approvals.

Missing legacy context is marked per slice with `legacy_context_missing`. It is
inferred only through accepted exact-dataset compatibility and cannot borrow
another selected variable's context or authorize cross-dataset serving. Historical
`"unknown"` evaluation IDs normalize to missing provenance. Raw contexts always
validate conflicts; promotion consumes a typed, once-merged context set.
Evaluation failures take precedence over promotion-only failures while nullable
`failure_details_json` component diagnostics retain both; completed scores remain.

### Published-score protection verification

*Implemented in: `reports/operations.py`, `retention_status.py`, `retention_audit.py`, `clocks.py`,
`artifact_labels.py`, `verification_text.py`, `diagnostic_values.py`, `cleanup_status.py`,
`cli.py::_cmd_prune_scores`, `cli.py::_record_run`, `cli.py::main`, `status.py::diagnostic_progress`,
`status.py::record_verification_progress`, `status.py::record_progress`,
`status.py::merge_diagnostics`, `run_health.py`,
`status.py::effective_progress_id`, `status.py::assess_progress_identity`,
`status.py::failure_details_json`, `status.py::write_outcome_hint`, `status.py::CommandOutcome.normalize`,
`dashboard/context.py`, `dashboard/zones/operations.py`.*

Pruning freshly verifies release/event metadata, the active pointer and required
served-document references before deleting published scores. Uncertainty suspends
all published deletions, including dry runs, with exact affected-path diagnostics;
temporary cleanup and existing exit meanings remain intact. Retention still keeps
the newest three files per group, active/recent-served references and approvals
from the preceding seven days. Legacy reference protection does not authorize
serving. Pointer-field diagnostics remain distinct from referenced-output errors.

Each completed check carries an additive typed `PruneResult.verification` result
and records informational `retention_verification` components in the existing
run ledger, using exit 0 and `retention_clear`/`retention_suspended`; details are
bounded to 400 characters per component; an additive optional `path` preserves
the complete affected path independently. Archive errors are collected per file,
not stopped at the first failure. An optional `recorded_at` carries the completed
check clock. Invocation/stage-scoped context-local progress preserves completed
checks before audit I/O and through catchable audit/deletion/output exceptions without duplicate journal rows
or changed exception semantics. Coordination failures keep their own failure
status. Reports/dashboard display the last recorded check and its age separately
from the latest eligible attempt, without rescanning the archive. Failed or
unverified attempts cannot erase a suspension or establish a clean check. Missing
legacy metadata is unverified; only an explicit later clear check establishes
verified protection. See the [operational references](bibliography.md#3-operational-analogues).
Direct loaded-artifact checks remain live. A valid legacy omission of `release_id`
is compatibility information for retention, not an unreadable-file alarm or a
serving approval. No ledger migration or historical rewrite is required.

Each new check has a unique ID. Run diagnostics retain one summary and at most
20 issue samples with 400-character bounded explanations and separate exact paths;
full path/category/detail records stream to an immutable JSON Lines audit beneath
`artifacts/history/pruning_verifications/`. Its schema-1 header identifies the
check/time/dry-run, and its footer confirms the total issue count. Exclusive
publication flushes and synchronizes the complete staged stream before linking,
then synchronizes the directory; incomplete or colliding publication cannot
overwrite an audit. Hard-link and synchronization support are required for a
confirmed audit. Audit failure is explicit and cannot lift
suspension. Dry runs still record diagnostics without deleting scores or audits.
Audits expire only after 90 days and after all retained run references disappear;
uncertain references or audit metadata prevent cleanup. This does not change
scientific-evidence retention. A dedicated nonblocking audit lock coordinates
publishers and cleanup; contention remains informational. Cleanup scans candidates
before reading run references. Exact known staging names are reclaimed only when
regular, unchanged and older than 90 days under the same lock. Other uncertain
metadata still prevents deletion. SIGKILL and power loss do not guarantee journaling.

A successful exclusive link records nullable `audit_candidate_path` immediately in
bounded progress, before directory synchronization. This complete but unconfirmed
reference remains separate from confirmed `audit_path` until synchronization and
lock release succeed. Catchable post-link failures preserve the candidate; collisions
never adopt an existing file. Both relative references remain protected by retained
run diagnostics. Valid legacy check IDs protect exact matching complete audits
without inventing publication confirmation. Per-file cleanup failures retain that
candidate and allow independent verified candidates to proceed. Global reference
uncertainty continues to block all audit/staging cleanup. The 20-note cleanup bound
reserves room for an overall abort summary and reports omitted file issues.

Public explanations use fixed category/reason templates, validated when reading
run diagnostics; raw exception prose is never public text. Unknown codes and
unstructured legacy details use a neutral diagnostic reference. Full original
path/category/detail and nullable reason code remain in audit evidence. Unknown
issue paths remain null. Exact legacy path/category prefixes are removed once only through explicit
legacy ingestion; embedded prose and raw constructor inputs are not rewritten. Audit-publication causes have separate templates.
This retains the existing `fsync` policy without a stronger power-loss guarantee.

`RetentionVerification` stores canonical immutable typed issues. Constructor
`details=` and text-only replacements preserve literal raw text, so reconstruction
from `details`, `paths`, `categories`, and `reason_codes` is lossless. Labelled
legacy strings use `from_legacy_details(...)`, which strips exact recorded prefixes
once. Known prefixed callers use this adapter; format is never inferred from prose.
Its typed arguments match the constructor's positional metadata and support null
sequences and typed issues. Only supplied labelled text authorizes prefix removal;
typed issues alone retain their raw evidence.
Metadata-only replacements retain canonical issues, and journal reads stay raw.
Accepted mutable sequences and compatible issue objects are frozen through the
shared converter; already canonical immutable tuples are reused. Equal objects
have identical issue projections; no hidden normalization mode is carried across
replacements. `details` exposes canonical raw evidence and `formatted_details`
explicitly composes labels. Legacy text edits retain positional metadata, explicit
legacy metadata fields override corresponding structured projections, and empty
details clear issues. These metadata associations do not authorize prefix stripping. New code replaces complete typed issues; journal reads never strip
genuine raw evidence prefixes. The bounded `sample_issues()` projection shares these
canonical values. Input adapters normalize empty
paths to null, empty/missing categories to `verification_invalid`, and absent
reason codes to null. All renderers and run diagnostic serialization share it;
the full legacy audit adapter streams every supplied issue through the same
normalizer. Unknown codes retain their internal evidence but render neutrally.
Report explanations deduplicate in first-seen order without collapsing paths,
samples or full audit rows. Required-path `ApprovalIssue` remains distinct from
nullable-path `VerificationIssue`, with a shared conversion preserving normalized
instances.

Audit classification is operation-specific. Only `filelock.Timeout` during lock
acquisition establishes contention; ordinary I/O timeouts remain I/O, link or sync
failures. `audit_reason_code` preserves the failed operation, while additive nullable
`audit_cause_code` records a known cause independently. Link EPERM/ENOENT do not
erase exclusive-publication context or establish filesystem capabilities. Busy
publication is skipped for that check without a retry. Missing referenced releases,
absent eligible approvals and malformed evidence have distinct typed reason codes;
unlocated failures remain pathless.

Cleanup yields a typed bounded result and safe tuple compatibility notes. Raw
exception prose never supplies public cleanup text, including global aborts.
Typed audit failures carry the operation, nullable path, reason and underlying
cause at the failure site. Cleanup uses this context rather than a mutable location
sentinel. Captured issue details use the shared single-line 400-character bound;
original raw failure details and nullable exception `error_type` remain internal.
Omitted typed context may use verified caller metadata; explicitly unknown paths
stay null. Canonical cleanup entries own issue and optional original failure
evidence together, so issue replacement cannot inherit unrelated operation/cause
metadata. The `issues` and `raw_failures` compatibility views are derived, not
independently indexed stores. With explicit issues, compact failures require a
unique order-preserving association by validated issue content. The earliest and
latest compatible index sequences must agree; otherwise attribution is ambiguous
and rejected. Unmatched issues retain no invented metadata. The nullable
`aligned_failures` view and input preserve every position, including duplicate
issues and absent evidence; length and each non-null pair are validated.
Nonempty compact and aligned inputs cannot be combined. Without explicit issues,
nonempty `raw_failures` replaces the failure-derived entries completely, truncates
old tails and retains recorded failure roles. Aligned input provides
explicit annotation of canonical entries. Excess or mismatched metadata is rejected.
Empty `raw_failures=()` does not erase canonical entries. Explicit `issues=()` still
clears issues; replacing an issue collection does not borrow old failure metadata.
Nullable `AuditCleanupFailure.failure_role` is `abort_cause`, `file_local`, or
unknown. Producers set it at capture; neither position, result outcome, operation
name nor raw prose establish a role. Explicit legacy categories are recorded role
evidence and are preserved through canonical entries and compact/aligned views.
Unclassified raw failures use the neutral `audit_cleanup_failure` category.
The explicit `issue(aborted=...)` adapter cannot override a known role. Known
abort-cause evidence requires `aborted=True`; inconsistent completed copies fail
until their evidence is explicitly corrected or replaced. Filtering out an abort
cause cannot transfer its role to another failure. No historical artifact is
rewritten; raw details, paths and operation/cause data remain unchanged.
`operation` also survives publication
summary round-trips: pre-link failures report no audit publication, while post-link
failures retain an unconfirmed candidate. Historical contention and link failures
also prove pre-link failure when no candidate exists; legacy sync failures with
unknown phases remain neutral.

Every cleanup emits one informational summary with nullable `dry_run`,
`deleted_audit_count`, and `deleted_staging_count`. New counts increase only after
successful unlink, including before a later lock-release failure; dry runs record
zero, and missing legacy values remain unknown. Nullable `eligible_audit_count`
and `eligible_staging_count` increase only for unreferenced candidates passing
final signature revalidation. A completed dry run reports “Would delete” counts;
aborts report verified eligibility so far. Eligibility is independent of unlink
success. The typed `CleanupOutcome` property classifies `unknown`, `completed`, or
`incomplete` once for all renderers. Contradictory legacy flags such as
`aborted=True, completed=True` are rejected. Nullable `cleanup_completed` is derived
from that outcome; known deletions never establish overall completion. Unknown
summaries distinguish final status from recorded deletions. Default results
emit no execution diagnostic, and recorded unknown outcomes use
`audit_cleanup_unverified` instead of claiming success. Cleanup abort wording uses
recorded progress without suggesting deletion before acquisition. The same
`AuditCleanupRecord` binds the immutable cleanup source, check ID, and its diagnostic
batch. The producer records that exact batch immediately and reuses it in the
command outcome, including through later output/deletion failures. Metadata-only
prune-result copies reuse the record; cleanup or check-ID changes rebind once.
Compatibility constructors and readable result views remain available; an explicitly
supplied incompatible nonempty diagnostic batch is rejected; an empty tuple retains
the legacy omitted-batch meaning. A standalone bound record keeps
its known identity unless verification explicitly changes it. Journal merging uses
the later authoritative verification or cleanup batch, replacing earlier samples
and summary together for that stage. A nullable `progress_id` starts from the
first identified check and survives copies even when `check_id` changes. Both
progress capture and final merging key batches by stage and this stable identity,
falling back to check ID for older diagnostics. Each new physical verification
gets its own identity; genuinely independent checks and unrelated diagnostics survive;
without a returned outcome, captured progress remains authoritative. Legacy batches
without either identity retain exact-deduplication behavior. This is additive JSON
metadata, not a new ledger column or historical rewrite. No CLI recomputation occurs.
Identified batches preserve identical sample occurrences and their order; repeated
delivery replaces a whole batch rather than deduplicating its evidence. Counts,
the 20-sample cap and omitted counts therefore remain consistent with full audits.
Progress-only verifications emit summaries and group by effective identity before
legacy clocks, preserving independent checks at equal timestamps. Older rows can
recover consistent identity from samples without a summary. Invalid or conflicting
identity metadata cannot establish a clear check. The same pure resolver is used
by binding, merge, reading and serialization. JSON omits only redundant progress
IDs equal to that row's check ID; renamed and progress-only samples retain their
owner. Summary-only identity storage is deliberately not used.
Strict domain construction retains identity validation. Journal boundaries use
non-raising identity assessment. Merging and serialization execute inside the
recorder's protected boundary; progress capture independently contains ordinary
telemetry failures. A recognized retention stage and valid progress/check identity
establish replacement ownership independently of other payload validity. Valid
final snapshots supersede damaged progress; malformed ownership cannot replace
another batch. Malformed payload fields serialize as
bounded invalid metadata with `metadata_invalid`; `invalid_diagnostic_metadata`
marks core-row fallback if optional processing fails. The original result,
exception/cancellation and one invocation/stage row are preserved when ledger
storage is available. Public warnings never render raw metadata prose. Safe exact
deduplication contains only built-in keys; opaque/cyclic values use object identity,
not bounded preview text. Different evidence is not collapsed by truncation.
Identity assessment is reused once per object during a merge. Indexed batch
replacement uses valid summary boundaries, including within concatenated inputs,
without moving surviving interleaved items; summary-less legacy samples remain
one batch per owner per input. Repeated sample
values never establish a delivery boundary.
Cached declared annotations govern field validation, including nullable values and
supported string/integer subclasses or enums. Serialization projects primitives
from one assessment per field; booleans do not satisfy integer annotations.
The cached schema follows the concrete diagnostic class. Supported declarations
are primitive/null unions of `str`, `int`, `bool`, and `None`; supported extension
fields retain their values, while unsupported annotations damage only their own
fields without losing base stage/identity. Primitive checks use actual classes,
rejecting spoofed `__class__` objects without invoking built-in descriptors on
them. Invalid strict identities and retention states raise deliberate `ValueError`.
Command outcomes normalize before policy, hint transport and storage. Actual
integer subclasses/enums retain their integer values, including signed signal
results; booleans, floats, strings and integers outside signed 64-bit ledger range
become exit 1 / `invalid_command_outcome` with bounded original evidence. They stop
dependent stages without pending/promotion exemptions. Invalid optional
classifications retain valid exits and become null plus damage evidence.
Normalization is idempotent. Explicit invocation/stage exception capture replaces
ambient exception inspection, so caller-handled errors do not taint successful
records; original invocation exceptions/cancellation still propagate and journal.
Optional backtest outcome-hint validation, encoding and filesystem failures are
contained before the recorder attempt. Malformed optional classifications are
null in hints and stored as null with bounded damage evidence; they never
grant continuation exemptions. Cancellation propagates with the existing
null-exit/error journal convention. The last-resort core-row marker remains
independent of the serializer it replaces.

Recorded groups are assessed independently. Invalid identity, clock or summary
metadata quarantines its affected group, including related known ownership hints,
without discarding unrelated valid checks. The additive report/status field
`verification_unknown` keeps damaged evidence amber while retaining the last valid
check. Its uncertainty boundary is the damaged run's validated ending clock. Only
a valid clear check strictly later than that boundary resolves it; a clear dry run
can resolve check uncertainty independently of outstanding execution failure.
Successful apply invocations with an independently valid selected clear check clear
execution failure even when unrelated damage occurs in that row. Equal-clock or
suspended checks cannot resolve damaged verification evidence. Malformed entries,
missing/non-string stages and contradictory retention-stage data are uncertain;
valid unrelated stages remain unrelated. Group assessment is repeatable and does
not mutate ingestion state. Valid equal-clock checks continue to use persisted order.
Known cleanup-stage damage remains separate even when it shares verification
lineage. Cleanup data claiming a verification verdict is still contradictory and
quarantines affected evidence.
An independent typed cleanup assessment retains valid cleanup summaries and tracks
damaged cleanup evidence with `cleanup_evidence_unknown`. Reports expose the last
valid `cleanup_recorded_at`, `cleanup_outcome`, and a fixed safe warning; dashboard
amber presentation remains separate from verification and execution recovery.
Only a valid cleanup summary recorded strictly after the damaged run's validated
ending time resolves cleanup uncertainty; dry runs and incomplete summaries can
establish valid evidence, while equal clocks cannot. Known cleanup outcomes remain
informational. Missing legacy evidence is `not_recorded`, and missing clocks are
unavailable. No counts are inferred from damaged fields, no failed-run counter or
exit changes, and no archive rescan is introduced.

Historical detail-only samples are retained literally with duplicate occurrences.
Only the exact fallback markers `published-score protection verified` and
`published-score deletion suspended: protection could not be verified` may be
sample-free verdicts. Summary and omitted-count metadata distinguish genuine
samples whose text equals a marker; ambiguous subsets or inconsistent counts
remain uncertain. Frozen `bd9f70c` and `35fc7e0` wire fixtures establish historical
compatibility without requiring Git history in tests or rewriting evidence.
Legacy clear and suspended verdict-only rows are excluded from samples.
Explicitly empty recorded category/path fields on suspended samples retain their
canonical unknown-category/null-path normalization. A suspended
verdict with no samples or recorded total carries `issue_count_known=False`, showing
an unavailable count without fabricating an issue. Nullable diagnostic metadata
preserves this knowledge through summary and sample round trips. Unknown totals
and omissions render as null in reports and an em dash in the dashboard; older
zero-valued omission placeholders remain readable. Integer library
views retain zero recovered samples. Explicit totals and omitted counts remain
validated. Ownerless groups retain raw recorded-clock boundaries, including absent
versus explicit clocks and equivalent offset strings; parsed aware clocks control
validation and stable chronological sorting. Invalid summaries or totals smaller
than observed occurrences cannot prove clear protection. No failure counter or
run-ledger column changes.

Informational `retention_audit_cleanup` components preserve bounded details and
separate full paths in the existing journal row; they cannot change command exits or failure
counters. The 20-note cap still reserves abort and omission slots, and dry runs
retain deletion-phase revalidation for diagnostic parity. Structured compatibility
notices supply artifact labels and fixed informational text; legacy string notes
remain informational without being trusted as prose. Legacy strings display the
full aggregate count; structured notices display at most 20 individual entries
with an omitted count. Normal dashboard collection derives the string view from
structured notices and uses direct typed access. The old string constructor
remains a compatibility helper, not a rendering trust marker.

Checks group by ID, or by recorded clock for legacy diagnostics. Multiple checks
in one row select the latest completed clock, with persisted order breaking ties.
The report's nullable `check_age_minutes` and dashboard age share the explicit
reporting cutoff. Relevant malformed newer/unorderable runs remain unknown/amber;
provably superseded damage is informational. Exit 75 is contention, not a new
protection failure, and cannot clear a suspension/outstanding failure. Only a
later successful clear non-dry-run check clears an execution failure. Nullable
`dry_run` metadata takes precedence over recorded arguments; unknown legacy mode
cannot establish execution recovery. A dry run may still establish a clear
protection check. Progress replacement uses check identity and preserves unrelated
diagnostics and distinct checks. Path labels use
lexical relative paths with specific-root precedence and never edit prose or
resolve links. Unsafe legacy/raw explanations receive neutral public text while
original detail remains in diagnostic evidence. Audit availability and at most
20 compatibility notes are separate from the 20 issue samples; omitted notes are
counted. The [operational references](bibliography.md#3-operational-analogues)
cover the clock, stream, and atomic-publication mechanisms.

## 8. Self-verification

*Implemented in: `cli.py::_cmd_verify_served`, `reports/verification.py`,
`reports/served_comparison.py`, and `reports/evidence.py::record_served_quality`*

The backtest can only measure the backtest. Serving has its own code path,
its own snapshot construction, and its own failure modes, so the system scores
**what it actually served** against truth as truth arrives.

`verify_history` joins served forecasts to subsequently-arrived truth and
computes `live_mae`, `live_rmse`, `live_bias` per
(product, variable, truth semantics, lead bucket, method, dataset fingerprint,
release id), with `_MIN_SCORED = 5`. Each qualifying cohort records the maximum `issued_at`
among its truth-matched scored rows as `latest_scored_issue_at`; unmatched newer
forecasts do not advance it. This metadata changes neither the cohort nor its
metrics or live gates. The served-quality ledger deduplicates by UTC day,
dataset, and release cohort, keeping the first sample's live metrics and its
500,000-row cap. `verify-served` may record a cohort before `report`, initially
with null `backtest_mae` and `mae_gap`. One UTC report-start time determines the
day for every product. A same-day report with matching recorder code and config
can complete a pending comparison. A released cohort uses the release's
identified evaluation and exact score slice, including product, variable,
truth semantics, lead bucket, and method. For reporting, the evaluation dataset
is resolved from the selection, its matching recorded evaluation context, then
the release. Explicit malformed fingerprints make the selection ineligible
for attribution. A cohort without a release uses the
latest live evaluation with matching product, dataset, config, and code.
Creation time orders these evaluations, with evaluation ID breaking ties.
Missing or incompatible evidence leaves a pending comparison. A failed live
score input pauses new comparisons for its entire product for that run. Readable
legacy boards without an evaluation ID and valid empty boards provide no
comparison evidence. Each completed
comparison records its own evaluation identity and uses the original live
MAE. H3 uses attributed comparisons only. The [operational references](bibliography.md#3-operational-analogues)
describe the recording policy. The gap is

$$\text{mae\_gap} = \text{live\_mae} - \text{backtest\_mae}$$

(n-weighted when pooled). A persistent positive gap is serving-path drift — a bug
no backtest can find, because the backtest is not the thing that is broken.
The gap also drives the [live demotion gate](model-selection.md#6-the-live-demotion-gate).

### Served interval calibration

*Implemented in: `reports/verification.py::scored_history`,
`reports/verification.py::interval_metrics`,
`reports/served_intervals.py::served_interval_summary`,
`reports/public_ranges.py::public_interval_summary`,
`serve/publications.py::scan_publications`, and
`metrics/resampling.py::calendar_block_interval`*

The local band is the emitted row's 5th to 95th percentile, read from
`quantiles_json` at the levels `"0.05"` and `"0.95"`. A band counts only when
both bounds are finite and $q_{0.05} \le q_{0.95}$, and never for probability
variables (`pop`): a band around a probability is not an interval for the 0/1
outcome. Rows without a usable band are still scored for their point. For the
$n_I$ banded pairs with finite truth $y_i$:

$$\text{coverage}_{90} = \frac{1}{n_I}\sum_i \mathbf 1[q_{0.05,i} \le y_i \le q_{0.95,i}],\qquad
\text{below}_{90} = \frac{1}{n_I}\sum_i \mathbf 1[y_i < q_{0.05,i}],\qquad
\text{above}_{90} = \frac{1}{n_I}\sum_i \mathbf 1[y_i > q_{0.95,i}]$$

Nominal values are 0.90, 0.05 and 0.05. `width90_median` is the median of
$q_{0.95} - q_{0.05}$ in the variable's stored unit (sharpness). Many issues
predict the same hour, so `coverage90_time_weighted` first averages the
indicator within each valid time and then across valid times. Each cohort also
records `n_valid_times` and `n_valid_days`, the distinct valid times and local
valid dates in `[station].timezone` (daily rows keep their own local date).

`verify-served` writes `reports/served_intervals.md` from forecasts issued in the
last **30 days**. It pools releases per product, variable, truth semantics, and
lead bucket, plus an `all` lead row. Cells with fewer than **7** local days are
marked `thin`. The pooled coverage carries an equal-tailed **90%** interval from
a random-start circular calendar-block bootstrap: **3-day** blocks over the
calendar span with missing dates retained, **2000** replicates, seed
**20261214**. Each replicate's statistic is the pooled ratio
$\sum_d \text{hits}_d / \sum_d \text{pairs}_d$ over its resampled days.
Coverage intervals are omitted for thin cells and when a block spans the
entire sample calendar. The report breaks out releases whose first recorded
issue falls in the last **14 days**, using issue history before the truth join
or band validity filter. Release tables also mark thin cells.

Confirmed Open Sun coverage uses exact payloads from successful publisher
receipts or bounded imports of verified Git commits from the push log. It
scores explicit hourly temperature and humidity bands in the public payload
units. Within each issue, it checks candidate records in publication-time and
commit order and uses the first one that verifies. A release's
first issue is its earliest verified publication anywhere in the archive, not
only in the 30-day window, so a release that returns after a long absence is
not broken out as new. Local point
and interval counts remain in the served-quality ledger. The interval-specific
time and day counts describe the scored-band sample.
[Gneiting, Balabdaoui & Raftery (2007)](bibliography.md#verification-testing-and-selection)
frame the goal: maximize sharpness subject to calibration.

### Backtest quality history

*Implemented in: `reports/evidence.py::record_quality`,
`reports/evidence.py::_with_unscored_quality_rows`,
`reports/evidence.py::_complete_quality_overflow`,
`reports/evidence.py::_legacy_quality_slices`,
`reports/evidence.py::_repair_quality_semantics`,
`backtest/scores.py::with_default_score_semantics`,
`reports/evidence.py::quality_delta_line`,
`dashboard/zones/quality_history.py::_backtest_trend_panel`,
`dashboard/zones/quality_history.py::_backtest_trend_points`,
`dashboard/zones/quality_history.py::_mark_missing_buckets`,
`dashboard/zones/quality_history.py::_backtest_worsening`,
`dashboard/zones/quality_history.py::_recent_coverage_panel`,
`dashboard/zones/quality_history.py::_recent_coverage_points`,
`dashboard/zones/quality_history.py::_coverage_attempts`,
`dashboard/zones/quality_history.py::_coverage_evaluations`,
`dashboard/zones/quality_history.py::_replay_coverage_attempts`,
`dashboard/zones/quality_history.py::_inferred_coverage_gaps`,
`dashboard/zones/quality_history.py::_record_coverage_attempt`,
`dashboard/zones/quality_history.py::_current_coverage_notices`,
`dashboard/zones/quality_history.py::_unattributed_coverage_failure`,
`dashboard/zones/quality_history.py::_coverage_gap_dates`,
`dashboard/zones/quality_history.py::_coverage_intro`,
`dashboard/zones/quality_history.py::_coverage_chart`,
`dashboard/zones/quality_history.py::_interval_override_notes`,
`dashboard/zones/quality_history.py::_stale_dates`,
`dashboard/zones/quality_history.py::_latest_quality_evaluations`,
`dashboard/zones/quality_history.py::_quality_evaluation_points`,
`dashboard/zones/quality_history.py::_recent_quality_window`,
`dashboard/zones/quality_history.py::_trend_evaluation_windows`,
`dashboard/zones/quality_history.py::_top_quality_series`,
`dashboard/charts.py::line_chart`, and `dashboard/charts.py::_line_data`*

The quality ledger's overflow count is filled from the same retained
evaluation, provenance, slice, and method when the file carries the flag.
Unscored live attempts carry verified board counts when available, including
`n=0` for overflow-only rows. Their MAE and recent metrics remain null. Null
score semantics default to `inst` for the board, attempt identities and both
recent metric calculations. On replay, retained null-semantics scores can
recompute a matching row's recent metrics and remove the redundant placeholder.
Repair uses evaluation ID, creation time, source kind, product, variable, lead
bucket, method, dataset and config fingerprints, and code version. The
canonical row retains its recording time and full-window metrics. If only the
placeholder exists, the canonical row uses the placeholder's recording time.
Best-MAE trends exclude recorded overflow. The
CLI compares verified slices shared by the two newest live evaluations with
recorded MAE for the selected product.
H1 selects the latest recorded live attempt for each product and variable.
An omitted variable keeps its previous assessment. A variable with emitted
scores and no usable recent MAE is incomplete. H6 also selects each variable's
latest live attempt. Omitted variables retain their prior assessments. In both panels,
the latest timestamp and then greatest evaluation ID determine recency.
An evaluation remains eligible for alerts for 72 hours from its UTC
creation time, including the boundary. Older evidence is dated as stale when
it falls within the 60-date chart window before series ranking.
Within the last 60 evaluation dates, both charts show up to eight series. Current
breaches rank first, then current incomplete series, then other current series,
then history. Within each group, total sample weight ranks descending and
series name breaks ties ascending. The chart shows the latest point per series
and date and uses dates from the selected series. H1 assessment retains the
final point per scope and date for comparable history. Current issues outside
the chart are named in the panel.

H1 uses methods with at least eight scored cases, positive recent sample
counts, and no recorded overflow. Each product, variable, configuration,
truth-semantics set, and backtest window has its own expected bucket set.
The evaluation catalog supplies the window. An unmatched evaluation uses
the unknown-window scope. The first usable evaluation establishes the set.
An expected bucket without finite eligible MAE leaves a gap. An eligible
non-finite MAE without a finite peer also leaves a gap. A changed nonempty
set becomes expected after two consecutive evaluation dates in the same
scope. Only the final evaluation on a UTC date counts toward confirmation.
An attempted expected bucket that failed clears the pending change, including
earlier failures followed by an omission on the same date. A final omission
after such a failure starts a new confirmation streak. The confirming
evaluation contributes a point, and any earlier gap remains.
H6 charts and assesses one series per product, variable, and method. An
evaluation's coverage is a weighted mean across its contributing lead-bucket
slices. Weight comes from a positive recent count, with a fallback to the full
count for a null recent count. A contributing non-finite value leaves a gap.
Any reported interval with positive weight establishes a 72-hour expectation
for its method, including a non-finite result. The first inferred gap starts
one fixed 72-hour grace period for chart gaps. A newly reported interval
resets the expectation. A usable evaluation can leave inferred gaps only for
methods it emitted. If an evaluation has no usable point or interval scores,
an expected method can have an inferred gap if it appeared in the last usable
evaluation of that variable or in a subsequent recorded attempt. Omitted
methods keep their deadlines.

Missing-interval notices use the method's recorded attempts. By default, its
first recorded miss starts a fixed 72-hour notice when the last positive-weight
interval report was at most 30 elapsed days earlier. H6 uses **Coverage
unavailable** when the last report was within 72 hours and **Coverage unconfirmed**
when it was older. Subsequent misses inside the fixed period update the date.
A new report or more than 72 hours between attempts allows a new notice within
the same lookback. The 30-day limit applies when a notice opens. A non-finite
interval with positive weight is a direct incomplete measurement and starts
fresh evidence. A subset run that omits the method preserves its notice and
deadline. Attributed chart gaps can also supply a notice within chart grace.
All 72-hour boundaries are inclusive.

A `true` [interval expectation](../reference/configuration.md#dashboardinterval_expectations)
keeps **Coverage unavailable** current for 72 hours after each recorded miss.
A `false` expectation suppresses missing-interval notices and removes that
method from the variable-level fallback. If a fresh variable evaluation has
no usable scores and no active method notice for that exact evaluation, H6 reports
**Evaluation failed** when a monitored method reported an interval in the
preceding 72 hours or a required method appeared in that variable's last usable
evaluation within 72 hours. A total failure can become visible when a method
notice expires before the latest evaluation reaches 72 hours of age.

On amber, **Current off target** comes first. An active notice gets the
incomplete-evaluation legend suffix and chart priority when its evaluation
appears as a gap after per-date chart deduplication and any chart grace still
applies. H6 displays one current notice per series. **Earlier gaps** includes
plotted breaks the displayed notice supersedes, even when their original
deadlines are still open. A displayed **Evaluation failed** message suppresses
**Earlier gaps** entries for the same product, variable, evaluation timestamp,
and evaluation ID. The break remains on the chart. An override is unmatched
when a readable ledger contains live series and none has that product,
variable, and method. H6 checks all retained live attempts with a complete
series identity, including those without a timestamp. Unmatched overrides make
H6 informational when coverage would otherwise give it an `ok` status. H6
lists overrides backed only by undated live rows in a separate note. Any
retained dated live attempt clears the note for that series. The note has no
effect on status.

Incomplete evaluations are labeled gaps with visible markers for the remaining
points. The line bridges ordinary missing dates. A current incomplete
evaluation gets informational status unless complete evidence warrants amber.

H1 shows historical points affected by unknown overflow counts in a labeled
series with a dashed line and visible markers. Lines break at changes in
verification status and bridge ordinary missing dates in either series.
A current verified H1 point turns amber when it exceeds 1.15 times the median
of up to seven prior verified
points with the same scope and contributing bucket set. H6 counts all distinct
interval series in the last 60 evaluation dates, including those outside the
eight-series chart. It also counts every current series whose coverage differs
from 0.80 by more than 0.10, with
an absolute tolerance of $10^{-9}$. A breach turns the panel amber once the
assessment window contains two dates of usable coverage across all series,
including those outside the chart. Before two dates, the count is informational.

A series with one finite value has a dot about 4 px across. In fully verified
charts, series with multiple finite values and no incomplete evaluations use a
line without point markers.
A reference guide uses a 10 px horizontal tick, including on hover, on a chart
with one x-axis label and a dashed line on charts with multiple labels. The
[approved-method gap](model-selection.md#5-promotion-gates) uses the approved
method's score on the displayed backtest board. The served-quality gap above
uses forecasts joined to realized truth.

## 9. Diagnostic integrity and daily freshness

Implemented in: `diagnostic_values.py`, `diagnostic_groups.py`, `status.py`, `cli.py`,
`cleanup_status.py`, `retention_status.py` and `docs/launchd/daily-maintenance.py`.

Inherited primitive fields retain their wire schema; optional annotations resolve
independently and incomplete resolutions are not cached. Journal rows decode once
with shared identity/conflict grouping. Verification and cleanup have independent
validity checks, recovery boundaries and dashboard status colors. Each requires
valid evidence strictly later than its own damaged check to clear uncertainty. Contradictory cleanup
verdicts and multiple owners sharing a check ID quarantine that cleanup lineage.

Command exits are integers 0–255; recognized negative subprocess signals map to
`128 + signal`. Invalid exits return 1 with a shared invalid-outcome classification
and bounded original exit/failure-kind evidence. Such outcomes cannot receive
pipeline continuation exemptions. Daily freshness covers a successful start
since the latest host-local slot, default 02:15 (`--scheduled-at` for custom
schedules). Fold times use the first occurrence; gaps use the first valid minute.
Failed/pending/restore runs retain the old stamp, including its mode and symlink.

## Morning temperature evaluation

*Implemented in: `scripts/evaluate_morning_temperature.py::evaluate`, `_matches`,
and `_metrics`.*

The study joins Open Sun successful-push issue times to local served archives
and station truth from 06:00 through 11:59 in the station timezone. Hourly and
minutely forecasts are reported independently, and lead buckets use the
elapsed time from issue to valid timestamp. Station persistence uses the
latest observation available at issue, with an age strictly below 30 minutes.
Provider values are available only after both fetching and run completion.
An intermediate valid minute uses linear interpolation between available
bounding hourly provider values.

Use two adjacent, equal windows of `--days` local mornings each. For each
product, select the provider with the lowest mean of daily mean absolute errors
over the earlier window, requiring at least five distinct mornings and breaking
ties by provider name. Apply that selection to the later window. Report
day-weighted bias and MAE. Comparisons pair the served and baseline values on
matched observations and compute daily MAE differences in sorted date order.
With at least two paired mornings, draw 2,000 bootstrap samples of mornings with
replacement using NumPy seed 42 and report the 2.5th and 97.5th percentiles of
their mean differences. See [Efron and Tibshirani](bibliography.md).
