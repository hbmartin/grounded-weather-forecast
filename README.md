# grounded-weather-forecast

Station-grounded blending of multi-provider weather forecasts: bias correction,
anchoring, and blending judged by a rolling-origin backtest leaderboard.

grounded-weather-forecast turns two SQLite files — a personal weather station's minute-level
observation log ([ambientweather2sqlite](https://github.com/hbmartin/ambientweather2sqlite))
and a multi-provider forecast archive
([omni-weather-forecast-apis](https://github.com/hbmartin/omni-weather-forecast-apis)) —
into three forecast products for one location:

- **next hour, by minute** — an anchored nowcast blending the live station reading into
  the hourly blend, plus native minutely precipitation where providers supply it
- **next day, by hour**
- **next 10 days, by day**

## How it works

Three composable stages. Nothing ships because it sounds good — a stage is used
for a given variable and lead time only if it wins that slice on the backtest
leaderboard.

1. **Grounding** — per-source correction toward the station, fitted per
   variable × lead bucket. Most providers repackage the same global models, so
   their *shared* bias is invisible to any weighting scheme; only correction
   removes it. A bias correction by default — the slope is opt-in, for reasons
   the data taught us (see [ADR 0004](https://hbmartin.github.io/grounded-weather-forecast/adr/0004-grounding-defaults-to-bias-only/)).
2. **Blending** — combining grounded sources: equal weight, trimmed mean
   (drops the extremes per row — robustness with zero parameters),
   inverse-MSE and inverse-MAE weighting, gradient-boosted stacking, and
   online expert aggregation with sleeping experts (ragged provider horizons
   need no special casing) and fixed share (so a provider that silently swaps
   its backend model loses weight in days). Grounding also comes in a
   MAE-consistent median-intercept variant.
3. **Anchoring** — short-lead correction toward the latest live observation,
   decaying exponentially with lead. Your thermometer is the one input no
   provider has.

Ground truth is QC'd (plausibility bounds, spike and flatline filters) and
aggregated from minute data. Provider forecasts get their own conservative
QC before grounding: absolute physical bounds plus a robust cross-source
outlier pass (temperature, humidity, pressure, dew point, and — since a
provider stored a 138 mm cloudburst for a bone-dry day — precipitation,
whose generous floors null a lone hallucination but never drizzle
disagreement or genuine storm consensus). Scoring uses MAE/RMSE/bias, CRPS, and
Brier/reliability for precipitation probability, with Diebold–Mariano
significance per variable × lead bucket, under strict rolling-origin splits.
Live and synthetic (backfilled) data are never pooled.

## Installation

grounded-weather-forecast requires Python 3.13 or newer. Install the command in an isolated
environment with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install grounded-weather-forecast
grounded-weather-forecast --version
```

## Usage

Download the [example configuration](https://github.com/hbmartin/grounded-weather-forecast/blob/main/config.example.toml),
edit the two database paths and your station's coordinates, then:

```bash
grounded-weather-forecast qc              # check your column mapping is right
grounded-weather-forecast build-dataset   # truth tables + supervised matrices
grounded-weather-forecast predict         # a forecast, as JSON on stdout
```

That works on day one. Everything else needs an archive with some history — see
[Getting started](https://hbmartin.github.io/grounded-weather-forecast/getting-started/).

### Commands at a glance

| Command | What it does | Flags |
|---|---|---|
| `qc` | summarize station truth quality control | — |
| `read-daily-report` | read schema-1 daily JSON with write-free SQLite snapshots, fail-closed WAL fallback, deterministic attributed quality using scored-issue recency (unresolved ties stay unknown), and independent component retries; missing realized recency is explicitly null; see [caller contract](https://hbmartin.github.io/grounded-weather-forecast/reference/cli/#read-daily-report) | `--start` `--as-of` `--hours` `--forecast` `--published-station` |
| `build-dataset` | materialize truth tables and supervised matrices as parquet, after reclaiming abandoned score stages; rebuilds stored synthetic matrices on the live build's truth, leaving their archive as it is and refusing one that holds a live row; publishes the synthetic files all together or not at all, and a failure is a warning that says what synthetic evaluation sees (the previous files, a refusal, one of the two, or that the outcome is unknown); see [synthetic publication](https://hbmartin.github.io/grounded-weather-forecast/reference/cli/#build-dataset) | — |
| `backtest` | Recover abandoned leased score stages and run a rolling-origin backtest. Store non-finite point predictions as null and flag infinities. Exclude overflowing methods from automatic selection. Run MCS on the candidate and each reference in turn, over their shared observed losses, before deferring for overflow. MCS and sequential MCS can pool D3–10 evidence when the fine bucket has no eligible method, a missing comparison matrix, a thin MCS matrix, or a `reference_overflow` verdict. They can also pool when every reference is present and at least one still falls below its sample or coverage floor after counting flagged cases. Keep the fine-bucket verdict when one exists and the pool returns `missing_reference`. Preserve an eligible prior approval when reference overflow is the remaining barrier. Reject invalid stored point score boards during promotion and preserve current approvals. Allocation and publication each wait up to 60 seconds. Startup-recovery and uncommitted writer guard-release failures return 1 and suppress promotion. Live `--skip-if-truth-unchanged` skips scoring, not approvals: when `[promotion]` or the selection code changed since the retained scores last elected, it elects them again before skipping, and warns on every run about any slice or variable the current policy decided nothing for. Warn when `--methods` lacks a requested variable's gate references. It also resumes recorded quarantine moves, verifies file hashes on new records, and archives unreadable legacy scores before rescoring. Recovery verifies marker identity and syncs archive destinations before syncing `scores/`. A failed archive barrier stops pending-move recovery. Recovery labels marker inspection, read, and deletion failures and includes the error from a failed identity check. It warns once per failed orphan receipt inspection. Best-effort historical repair reports how many regular orphan receipts await complete archive discovery. It publishes without overwriting archived receipts and syncs the archive before removing the active receipt where directory sync is supported. Skipping requires a valid regular receipt for each retained hourly or daily score. Recovery and verification failures return 1 and identify the locations for [operator recovery](https://hbmartin.github.io/grounded-weather-forecast/reference/cli/#recovering-from-a-damaged-score-file). Contention during quarantine or pending-move recovery returns 75. A pending-record recheck error after a score-lock timeout also preserves exit 75. | `--methods` `--hourly-variables` `--daily-variables` `--products` `--window` `--source` `--semantics` `--skip-if-truth-unchanged` |
| `maintain` | Run one locked live build → backtest → truth-QC → report transaction. Finish diagnostics after a handled promotion-evidence or truth-QC failure, then return failure. | `--methods` `--hourly-variables` `--daily-variables` `--products` `--window` `--semantics` `--skip-if-truth-unchanged` `--truth-qc-days` |
| `uv run python scripts/evaluate_morning_temperature.py` | compare published morning forecasts with causal provider and station-persistence baselines using Open Sun publisher logs | `--config` `--publish-log` `--end` `--days` `--out` |
| `report` | Write leaderboards, evidence ledgers, and the dashboard. Show score-gate decisions and current approvals for the requested truth semantics, with comparable approved-method backtest gaps on live boards. Load each score file once with `mcs`/`legacy`. Reject raw non-finite point predictions and treat null predictions as missing for point metrics. Keep flagged methods out of best-MAE summaries, repair matching quality counts and legacy null-semantics rows from retained scores, and mark incomplete H1 and H6 evaluations as gaps, including lost H1 lead buckets. Assess H1 and H6 on each variable's latest live attempt. Chart and assess H6 by product, variable, and method. Limit inferred chart gaps to one 72-hour grace period. Open default 72-hour missing-interval notices using a 30-day lookback. Support per-series overrides in `[dashboard.interval_expectations]` and flag keys absent from retained live series as info unless coverage warrants amber. List overrides seen only in undated live rows. Preserve notices across subset runs, surface fresh total failures when an earlier notice expires, and list earlier gaps on rendered charts that are not already named as current failures. Count all interval series in the 60-date window, limit stale notes to that window, confirm H1 bucket changes across two evaluation dates, restart confirmation after recorded failures, and name current problems outside the chart. Preserve scoped H1 assessment history when chart dates overlap. Keep single-label guide ticks steady on hover. Show a stacked bar in F2 for one served date. Pause affected live comparisons and show score failures in H3. Show recalibration A/B failures in H4. Unreadable score files, invalid boards, A/B failures, and approval lookup failures return 1 after partial output. Comparison-only failures warn and allow success. Preserve an unreadable served-quality ledger. | `--semantics` |
| `verify-attribution` | check that a served forecast (`--forecast PATH`) carries the newest approval (the highest approval event's release, readable and whole) on every servable slice, that every override in an approved slice is one serving names and names the release it replaced (`replaced_release_ids`), or is a value the configured pin for its product and variable chose, by that pin's method (including through a rainfall safeguard's `original selection`), that this build recorded the document as exactly one numbered history revision, and that the issue's archive holds the very text that revision recorded (`document_sha256`); reads only, and exits 1 on any problem or a malformed document | `--forecast` |
| `verify-served` | score local forecast history and the earliest verified Open Sun publication per issue, write `served_intervals.md`, and refresh the station freshness receipt independently of backtests | — |
| `import-public-forecasts --public-repo --push-log --since --until [--dry-run]` | validate and archive exact public forecasts from local Git objects and a successful-push log, reporting rejected push entries | — |
| `alignment` | study truth semantics per provider; write the alignment artifact | — |
| `backfill` | fetch archived forecasts into the synthetic matrix or ensemble store; refuse live rows and publish the synthetic files all together or not at all, exiting 1 when that publication fails or its outcome is unknown (one that stands despite a late error warns and exits 0); report incompatible shared column types or failed HTTP responses and preserve the existing ensemble store | `--provider` `--models` `--start` `--end` `--chunk-days` |
| `truth-qc` | cross-check truth against lapse-adjusted neighbors and fit the radiation-shield error model; failed HTTP responses preserve the last artifact | `--days` |
| `ingest-ensembles` | poll the Open-Meteo Ensemble API for per-model spread features and member exceedance PoP (hourly, and daily from member day totals); report incompatible shared column types or failed HTTP responses and preserve the store | `--models` |
| `ingest-neighbors` | collect receipt-timed neighbour report revisions for `nbr__` features and preserve successful pages when a later page fails | — |
| `uv run python scripts/orographic_prior.py` | re-measure the orographic precipitation prior: a CoCoRaHS gauge's totals against Open-Meteo historical forecasts at the gauge | `--sid` `--start` `--end` `--wet-mm` `--out` |
| `uv run python scripts/evaluate_surrogate.py` | simulate a station outage and report paired short-lead MAE and coverage before enabling `[neighbors].serve_surrogate` | `--config` `--start` `--out` |
| `uv run python scripts/history_snapshot.py` | find the jobs' history, save the served-history set (history, surrogate index, archives, repair queue, notes) before a rollback, and restore it to roll forward, against an exact recorded inventory, archive times included; a restore refuses an incomplete or altered snapshot, and one without recorded times whose archives lost the times queued repairs recorded (in the snapshot or as staged, checked before the swap, each archive listed with the remedy for where its time differs; a repair of the very document archived is not counted), unless given `--accept-archive-times` (which still refuses an archive whose snapshot time differed while staging rounded it back to the stamp), and swaps by rename with undo, and a split set is put back by a resumable recovery plan ([runbook](https://hbmartin.github.io/grounded-weather-forecast/launchd/runtime-cutover/#keep-history-across-a-rollback)) | `where --project`, `save --history --snapshot`, `restore --history --snapshot --away`, `recover --plan` |
| `uv run python scripts/check_precip_cutover.py` | cutover check of the damped rain blend's residual α fit: elect each rain slice under both fits and `PROCEED` only when every served hourly slice is elected by both and the served-expression fit worsens one; reads only a manifest-verified dataset and requires current identities on every score row, and, verified again under the dataset lock held through the receipt, a dataset, config (scoring, election under `mcs` and the deployed rule, the `--config` path still naming the same file) and script unchanged at the end of the run; `--out` must not exist yet and gets a receipt binding the identities, the script and each file's digest; `--scores` re-elects saved scores without backtesting and exits 2 (`UNCHECKED`) without a receipt | `--config` `--out` `--scores` |
| `predict` | Consume approved releases without electing methods. Emit schema-6 JSON with rainfall guards and finite-value release attribution. Fit recalibration on demand using valid rows with matching quantile levels. Keep native quantiles when no fit qualifies. Preserve original bands and labels when dressing or recalibration fails. Disable recalibration for the product on score I/O or Polars errors during collection or fitting and on value errors during collection. Keep later variables eligible after a fitting value error. `--now` validates archives before replay, including with `--no-history`. A history append or archive write that fails after the document is written and activated warns `history deferred`, queues the exact document with its serving build in `history_repairs/` under the history lock (a retry keeps its entry; a document served again after another queues again), is recorded in the run ledger, and exits 0, so the hourly wrapper still publishes; any other history error also exits 0, warning `repair not queued`. The next `predict` or `publish` completes the queue first, in serving order, and drops an entry whose issue's archive a writer outside the queue changed since it was queued; a malformed entry holds back only its issue. Handled errors use stderr with `--out -`. `--method` bypasses automatic rain safeguards for experiments. `--shadow-capture` exports exact inputs. | `--out` `--method` `--no-history` `--semantics` `--now` `--shadow-capture` |
| `uv run python scripts/temperature_shadow.py` | `preflight --protocol FILE` emits versioned readiness/refusal JSON; `finalize --publication-receipt` requires prospective mode; validate output paths before sealing, share verified v3 evidence, and atomically freeze/evaluate private snapshots | `--input` `--out` `--protocol` `--mode` `--truth` `--truth-lock` `--capsules` `--publication-receipt` `--source` |
| `publish` | safely publish an automatic forecast, holding a matching ready document for up to six hours; completes queued history repairs, printing what that said, and records a history failure, the pending repair count and the queue's notes in `latest_publish_attempt.json`; a published document whose history alone failed warns `history deferred` and exits 0, and an unqueued loss raises the red `serving-history` alert; a `--recovery-methods` value naming no method exits 2 | `--out` `--semantics` `--recovery-methods` `--recovery-window` |
| `recover` | Recheck degradation, then rebuild live evidence and reports when recovery is still needed. Stop at a backtest promotion failure. | `--semantics` `--methods` `--window` |
| `uv run python docs/launchd/stage_launch_bundle.py` | stage an exact launch bundle and matching plists without loading agents | `REVISION BUNDLE_ROOT OUTPUT PYTHON PLIST...` |
| `daily-maintenance.py` (standalone wrapper) | skip only after a successful start since the latest host-local daily slot; preserve stamp permissions/symlinks | `--restore` `--scheduled-at` |
| `hourly-predict-publish.py` (standalone launchd wrapper) | predict first, then render live station data; retain staged station files on render failure; paired shadow flags require matching protocol-5 helpers, pre-fork authorization, acknowledged ownership and one normal shutdown authority; cancellation/timeouts stay latched through cleanup; helper or status-reader resource failures preserve ordinary publication | `--station-project` `--shadow-root` `--shadow-protocol` |
| `prune-scores` | delete superseded scores, recover inactive leased stages one at a time, and sweep abandoned historical receipt stages, show paths relative to `scores/`, and estimate reclaimed stage bytes from single-link files; `--dry-run` updates verification but cannot clear execution failures; retain completed checks through audit interruptions and later failures, distinguish contention/unknown attempts, and display check age; unverifiable protection suspends score deletion; full JSONL audits retain all issues while samples stop at 20; safe category/reason explanations, including cleanup aborts, keep raw paths in diagnostics; audit failures preserve both operation and cause; compatible legacy notes remain informational; audit publication requires hard links and synchronization, and linked but unconfirmed audits remain separately referenced and protected; cleanup previews verified eligible audit/staging counts separately from completed deletions and mode, leaves unknown outcomes unverified, preserves literal raw evidence and uniquely attributable sparse metadata with aligned compatibility input, restores failure-only replacement, keeps copied verification/cleanup batches under one stable journal identity, preserves duplicate samples and progress-only checks, isolates malformed check evidence with an explicit `verification_unknown` warning until a strictly later clear check, contains malformed fields inside the recorder while retaining a core row, preserves interleaved sample order, separates apply-run execution recovery from unrelated verification uncertainty, and labels sample-free legacy suspensions with an unknown count, records abort/file roles without positional inference, rejects completed copies retaining abort causes, preserves bounded abort summaries, and continues after file-local failures; publication diagnostics distinguish pre-link failure from linked-but-unconfirmed content; recovery guard-release errors retain partial counts, finish published-score retention, then return 1 | `--dry-run` |
| `uv run --group profiling python scripts/profile_memory.py -- <command>` | capture a command's memory allocations and write a peak-memory HTML report | `--output-dir` `--trace-python-allocators` `--no-native` `--no-report` |
| `uv run python scripts/benchmark_selection_memory.py` | compare full selection runs against a Git baseline in fresh processes | `--baseline` `--runs` `--evaluations` `--cases` |
| `uv run python scripts/benchmark_backtest_memory.py` | compare streamed score generation and writing against an immutable Git baseline | `--baseline` `--runs` `--rows` `--output` |
| `uv run python scripts/benchmark_fit_diagnostics.py` | compare diagnostic collection and real fitting with verified source imports; journal completed samples, refuse overwrites, and rescue failed runs | `--baseline` `--runs` `--output` |
| `uv run --frozen python scripts/qualification_snapshot.py` | capture a clean Git checkout’s private station baseline and bounded SQLite backups | `--project` `--runtime` `--output` |
| `uv run --frozen python -I -B scripts/qualification_restore.py` | verify a disposable restore with the original private config on standard input | `--snapshot` `--config-stdin` `--report` |
| `uv run --frozen python scripts/qualify_baseline.py` | compare stored Parquet schemas, typed evidence, and archived and fresh predictions offline on identical generated inputs | `--reference` `--candidate` `--output` |
| `uv run python scripts/benchmark_score_readers.py` | compare selection, dashboard, and report score readers; journal completed samples, use unique ignored outputs, and rescue failed runs | `--baseline` `--runs` `--evaluations` `--cases` `--output` |

#### Isolated Option B rehearsal & qualification tools (`release: hold`)

| Command | What it does | Flags |
|---|---|---|
| `backtest` (isolated rehearsal) | run an isolated Lab evaluation, or retry its prepared Runtime handoff without advancing statistics | `--lab-journal BINDING` `--runtime-journal BINDING` `--resume-handoff` |
| `report` (isolated rehearsal) | print the last committed Lab election without changing the evidence | `--lab-journal BINDING` |
| `predict`, `publish` (isolated rehearsal) | observe file outcomes in an isolated shadow store (`--shadow-journal`), or rehearse activated policies with single-pass calibration freezing and frozen retries (`--managed-journal`) | `--shadow-journal` `--managed-journal` `--request-id` |
| `uv run --frozen python scripts/option_b.py` | initialize, inspect, back up, restore, replay, reconcile, and shadow-compare isolated Option B Runtime/Lab journals | `--root` `init --station` `shadow-init --station` `shadow-receipt --receipt --remote --branch` `shadow-compare --history --public --remote --branch --through --allow-empty-public` `inventory --source` `audit` `pending` `resolve-local --position --reason` `retire-local --position --reason` `refuse-dispatch --position --evidence` `resume-local` `backup --output` `restore --output` `dataset --fingerprint --output` `rebuild` `decision --position --config` `replay --issue --revision --source` `reconcile --request-id --receipt --remote --branch` |
| `uv run --frozen python scripts/qualify_recovery.py` | verify a local two-store restore, policy replay and fold reuse with generated inputs | `--pair` `--output` |
| `uv run --frozen python scripts/qualify_reuse.py` | compare three fold reuse trials against independent fits | `--pair` `--output` |
| `uv run --frozen python scripts/qualify_score_memory.py` | compare peak memory, Arrow schema, and ordered scores for streamed and materialized publication on generated data | `--folds` `--max-streamed-ratio` |

Global: `--config PATH` (default `config.toml`), `--version`. Exit codes: `0` ok,
`1` command failure, `2` config error, `3` evaluation pending because history is
too short or test truth is still future at the observation snapshot cutoff, `75` lock contention (retry later).

Configuration errors identify the offending setting. For example, `max_step = 1`
under `[qc]` reports `[qc.max_step] must be a table`. Interval override errors
show how to correct entries under `[dashboard.interval_expectations]` and flag
duplicate empty paths and keys already occupied by another entry. Delete a lone
empty table, including one nested under a dotted key, and any wrappers it leaves
empty if you intended no override. Use a complete key for an intended override.
For an explicit table with a single nested empty path, the first complete prefix
may be the intended key. Before assigning a Boolean at either key, resolve its
empty aliases and table paths while preserving intended child and sibling
overrides. When resolving a conflict, keep the Boolean values of nonconflicting
overrides. A single unbranched Boolean path can yield a copyable repair.

Backtests own promotions and live-gate method changes. Prediction reads approved
choices across compatible rebuilds: code, config, product sources, features, and
truth semantics must match. Retained choices keep their original evaluation
dataset identity. Pending, failed, unrequested, and completed slices with no
qualifying replacement keep compatible incumbents. Completed products' carried
choices still pass the live gate; pending, failed, and unrequested products retain
their approvals. Immutable release content has separate ordered approval events:
A → B → A reapproves A, while A → A adds no event. Event-managed releases are not
visible before their approval commits. Committed sequence determines approval
order for current serving, even across clock corrections. Historical reads use
conservative `visible_at` floors: the maximum of the actual approval clock,
stored content publication clock, and preceding managed visibility times.
Older events derive these floors without rewrites. Malformed, timezone-less,
and overflowing clocks remain invalid. New release objects require an event by default; legacy JSON
without the marker retains implicit approval. First approval of existing content
is distinguished from reapproval. An unchanged release is not reported as newly promoted. Input hashes remain mandatory when a manifest is
present; missing or malformed maturity clocks do not prevent positive scoring.
The additive manifest field `truth_snapshot_at` records the observation-read
cutoff; `created_at` records publication. Legacy manifests remain scoreable but
cannot establish future-truth pending status.

Blocked live-gate measurements are recorded in `artifacts/history/live_gate.parquet`
and shown in the dashboard, without changing carried approval reasons or creating
new releases. Known legacy evaluation references remain protected even without
full contexts; explicit active/recent-served legacy references protect scores
without authorizing serving. A per-slice `legacy_context_missing` marker preserves
exact-dataset restrictions when other selected variables share the evaluation ID.
The historical `"unknown"` placeholder remains missing provenance. Churn keeps publication and approval clocks separate,
with additive nullable approval timestamps, sequences and a clock-schema version.
If the active pointer is genuinely absent, retention protects both the newest current
approval and recent served references. Corrupt pointers, unreadable archives/events,
denied listings and uncertain legacy clocks suspend published-score deletion with
specific diagnostics. Explicit empty pointers retain degraded-output semantics;
pruning exit codes remain unchanged. Repair the named source before expecting
retention to resume.

Historical pruning journals retain detail-only samples, including duplicates;
only the documented fallback verdict markers may represent sample-free checks.
Unknown aggregate totals and omissions display as unavailable. Valid final
snapshots replace damaged progress using stage and identity, while cleanup damage
stays separate from verification. Damaged cleanup evidence has its own amber
warning, cleared by a valid cleanup summary recorded strictly after the damaged
run ends; dry runs and incomplete cleanup outcomes can supply valid evidence.
Legacy absence means cleanup was not recorded. Verification and apply-run
execution recovery remain independent of this warning.

Command outcomes are normalized before policy, hint transport, and journaling.
An invalid exit (including a float, string, boolean, or integer outside the ledger
range) returns 1 with `invalid_command_outcome`, never a coerced success or pending
exemption. Invalid optional classifications retain valid exits and bounded damage
evidence. Explicit invocation exceptions keep callers' handled exceptions out of
the run journal. Optional hint failures cannot prevent the recording attempt;
original exceptions and cancellation still propagate.

Daily reads query rollback-mode SQLite bytes in memory and never pass source
filenames to SQLite. WAL or journal-dependent sources fail closed: station reads
use the published JSON fallback and provider health becomes explicitly unknown.
Quality keeps evaluation provenance across compatible dataset rebuilds. Realized
evidence prefers the exact release; otherwise a compatible older cohort is labelled
with nullable `evidence_match`, `evidence_release_id` and
`evidence_dataset_fingerprint`, while the forecast release identity remains intact.
No cohort scores are pooled. Changed inputs invalidate only dependent components.

Approval verification diagnostics are shared by pruning and dashboard warnings.
Expected approval publication failures record `promotion_publication_failed`; stale
elections record `promotion_snapshot_stale`. Both retain completed evaluation
diagnostics and permit maintenance diagnostics when evaluation succeeded. Events
remain append-only. Rolling back below the #79 approval reader requires a parser
compatibility backport: old readers silently discard events containing `visible_at`.

The hourly wrapper publishes even if optional restore launch fails, then returns
1 so monitoring sees that failure. Startup/configuration errors return 2; later
runtime errors return 1.
If the coordination check after a product failure also fails, the command records
`score_coordination_probe` with both errors, stops remaining score writers, and
suppresses promotion. Prediction reads observations once for truth and causal
features; code-change diagnosis takes precedence over data rotation so restoration
remains actionable. Minutely-only approvals do not satisfy hourly/daily readiness.

Score guard-release failure during startup recovery or an uncommitted write
returns 1 from backtest, maintain or recover, records `score_coordination_release`
and its diagnostic in the run journal, and suppresses promotion, including when
unlocking fails alongside another uncommitted publication error. Startup recovery
reports completed cleanup and stops before invoking writers. Recovery preserves
secondary cleanup diagnostics after payload disappearance, preserves pending
cancellation, and attaches partial counts/bytes to unexpected errors. Standalone
programming errors during lease release or companion removal propagate. A failed
guard release marks that directory for the rest of the process: later acquisitions,
including through aliases or other threads, fail immediately with exit 1 rather
than waiting for contention. A committed publication remains successful with a
warning; a final-product warning alone does not suppress promotion. Pruning retains
its partial progress, finishes published-score retention, then returns 1 and journals
`score_coordination_release`, including with `--dry-run`. Recovery stops on
directory coordination I/O failure or observed directory disappearance; removal
after the existence check can still race with parent creation by project helpers
or FileLock. Disposal remains best effort with a zero-wait guard attempt, even after publication, so
recoverable payloads or companions may remain. Legacy temporaries stay untouched.
Pipeline mutators serialize on `<dataset dir>/pipeline.lock`;
scheduled `maintain` waits for it and holds it across the whole transaction.
Build and ordinary backtest failures stop CLI maintenance. Promotion-evidence
failures preserve completed scores and allow truth-QC/report diagnostics, while
maintenance still returns failure. Coordination failures still stop immediately.
Evaluation failures outrank promotion-only errors; both are recorded in the nullable
`failure_details_json` run-ledger field. Completed independent products may still
promote when another product fails, unless coordination or evidence validation prevents it.
Conflicting selected provenance blocks every approval change and records
`promotion_evidence_conflict`. A missing evaluation context or invalid point score
board records `promotion_evidence_invalid`. Both failures preserve current
approvals and the success stamp. Insufficient-history
backtests (exit 3) continue to diagnostics without a failure alarm. A handled truth-QC
failure still permits report, which may use the previous QC artifact; the failed
refresh stays in the run ledger and maintenance returns the first nonzero stage
result. A refreshed dashboard therefore does not imply successful maintenance.
The truth cross-check panel retains the available verdict and chart, showing amber
after a failed QC refresh, beyond 48 hours, or when refresh time is unknown; a
latched drift verdict remains red. Serving diagnoses name affected promoted
variables and distinguish causally excluded training from missing matrices or
invalid truth. Pending truth can become eligible as live issuance advances; future-issued
archive rows remain excluded at a fixed historical `--now`. A rebuild does not
make future evidence available at that issuance. QC chips show their own health;
the central alert list shares the panel’s 48-hour freshness and failure assessment.
Failed QC runs retain a bounded diagnostic detail in the ledger.
`predict` and `publish` copy and validate the live dataset under the short
`<dataset dir>/dataset.lock`, then select and fit outside it.

**Full semantics for every flag — defaults, choices, what each command reads and
writes — are in the
[CLI reference](https://hbmartin.github.io/grounded-weather-forecast/reference/cli/).**
Every configuration key is in the
[configuration reference](https://hbmartin.github.io/grounded-weather-forecast/reference/configuration/),
and the emitted document is specified in
[Forecast JSON](https://hbmartin.github.io/grounded-weather-forecast/reference/forecast-json/).

### Running it for real

Steady state is four crons — poll, ingest ensembles, `publish`, and nightly
`maintain`. Cadence rationale and
launchd templates are in
[Scheduling](https://hbmartin.github.io/grounded-weather-forecast/scheduling/).
The daily wrapper defaults to the host-local 02:15 slot (`--scheduled-at HH:MM`
for custom schedules). A successful run covers its start's latest slot, so a late
wake or manual start cannot suppress the next daily slot. Invalid command exits
fail closed; negative subprocess signals are converted to portable nonzero exits.

Reports retain `decision_gate` and add `board_minimum_ineligible` and
`evidence_scope`. Statistical rejection takes precedence over eligibility in
selection, incumbent retention, winner-bias correction and rule comparisons.
Forecast `selection_reasons` retain pooled scope and exclusion context.

Shadow v3 requires fresh enrollment with a frozen numerical runtime. Complete
contemporaneous evidence seals allow deterministic late recovery; held pushes
reuse original evidence. Truth and record audit digests identify the bytes scored.
All six methods still restrict the common cohort, including descriptive
persistence/climatology. The November 2 proposal has started and remains inactive; a
future window needs explicit approval. Existing artifacts are preserved.

The daily wrapper passes `--skip-if-truth-unchanged` to its live backtest.
It skips scoring when the scoring inputs are unchanged, prior score files and
required receipts verify, and each evaluated product has a compatible approval.
A skip can still change approvals: if `[promotion]` or the selection code
changed since those scores last elected, it elects them again first, so a
promotion edit applies at the next run without a new fit.
Report and pruning still run. It treats backtest exit 3 as pending and continues diagnostics;
it returns 0 if the remaining required work passes, but preserves its success
stamp until every requested, applicable evaluation completes. All other nonzero
stage exits fail maintenance. Sunday synthetic evaluation follows the wrapper-only
`[maintenance].synthetic_backtest` setting (`auto`, `required`, or `off`; default
`auto` skips when both backfill matrices are absent in an accessible dataset directory).
Completed products may promote independently; unsupported individual products
are skipped, while entirely inapplicable requests exit 2. Pending stage counts
are visible during report generation and deduplicated against their parent run.
The hourly wrapper prefers `UV` over `PATH` and resolves station prerequisites
after prediction. Its collector working directory selects `aw2sqlite.toml`; the
forecast evaluation database may remain a static snapshot.

## Status

Alpha, and honest about it: with a young forecast archive the backtest reports
that it has no folds rather than inventing a leaderboard, and `predict` refuses
to serve from stale provider data rather than guessing.

## Documentation

Full docs: **<https://hbmartin.github.io/grounded-weather-forecast/>**

**Using it**

- **[Getting started](https://hbmartin.github.io/grounded-weather-forecast/getting-started/)** — install, configure, first forecast
- **[Concepts](https://hbmartin.github.io/grounded-weather-forecast/concepts/)** — the ideas in plain language, no equations
- **[FAQ and troubleshooting](https://hbmartin.github.io/grounded-weather-forecast/faq/)** — every error message, and what to do about it
- **[Glossary](https://hbmartin.github.io/grounded-weather-forecast/glossary/)** — every term, one line each

**Operating it**

- **[Advanced usage](https://hbmartin.github.io/grounded-weather-forecast/advanced-usage/)** — backfilling, tuning, adding your own blending method
- **[CLI](https://hbmartin.github.io/grounded-weather-forecast/reference/cli/)** · **[Configuration](https://hbmartin.github.io/grounded-weather-forecast/reference/configuration/)** · **[Forecast JSON](https://hbmartin.github.io/grounded-weather-forecast/reference/forecast-json/)** · **[Outputs](https://hbmartin.github.io/grounded-weather-forecast/reference/outputs/)** — complete references
- **[Scheduling](https://hbmartin.github.io/grounded-weather-forecast/scheduling/)** — the four crons, with launchd templates
- **[Operator dashboard](https://hbmartin.github.io/grounded-weather-forecast/dashboard/)** — the nine-zone offline console `report` writes

**The mathematics**

- **[Theory and concepts](https://hbmartin.github.io/grounded-weather-forecast/theory/)** — why grounding beats weighting, what the
  forecast-combination puzzle costs you, and how the evaluation is kept honest
- **[Methods](https://hbmartin.github.io/grounded-weather-forecast/methods/)** — ten deep-dive pages specifying every estimator, score,
  and decision rule as implemented: grounding, combination, calibration,
  uncertainty quantification, verification, model selection, precipitation,
  truth QC, and a [bibliography](https://hbmartin.github.io/grounded-weather-forecast/methods/bibliography/) matched to modules
- **[Architecture](https://hbmartin.github.io/grounded-weather-forecast/architecture/)** — layers, contracts, storage, libraries, leakage defences
- **[Limitations](https://hbmartin.github.io/grounded-weather-forecast/limitations/)** — what this cannot do, and the three real
  bugs the evaluation harness caught. **Read before trusting any number.**
- **[API reference](https://hbmartin.github.io/grounded-weather-forecast/reference/api/)** — the importable public surface

**Project**

- [`CONTRIBUTING.md`](https://github.com/hbmartin/grounded-weather-forecast/blob/main/CONTRIBUTING.md) — dev setup and the gates CI enforces
- [`CHANGELOG.md`](https://github.com/hbmartin/grounded-weather-forecast/blob/main/CHANGELOG.md) — release history and migration instructions
  (0.3.0 changed scoring semantics; re-run backtest before comparing eras)
- [`CONTEXT.md`](https://github.com/hbmartin/grounded-weather-forecast/blob/main/CONTEXT.md) — the project's naming discipline
- **[Decisions](https://hbmartin.github.io/grounded-weather-forecast/adr/0004-grounding-defaults-to-bias-only/)** — architecture decision records

## Development

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
uv run ruff check src --fix && uv run ruff format src tests
uvx --from semgrep==1.170.0 semgrep scan --test --config semgrep/provider-qc.yml semgrep/tests/provider_qc_grouping.py
uvx --from semgrep==1.170.0 semgrep scan --metrics=off --error --config semgrep/provider-qc.yml src/grounded_weather_forecast/dataset/matrix.py
uvx --from semgrep==1.170.0 semgrep scan --test --config semgrep/artifact-pointer-paths.yml semgrep/tests/artifact_pointer_paths.py
uvx --from semgrep==1.170.0 semgrep scan --metrics=off --error --config semgrep/artifact-pointer-paths.yml src/grounded_weather_forecast/artifacts.py
uv run pyrefly check src && uv run ty check src
uv run deptry src
uv run pyroma --strict --min 10 .
uv run lizard -Eduplicate -C 27 -x "*/dashboard/assets/*" src
uv run pytest tests/ --cov=src --cov-report=term-missing
```

The packaging check uses [pyroma621](https://hbmartin.github.io/pyroma621/),
installed with the development dependencies as the `pyroma` command. CI
requires a score of 10/10 with `--strict`, including advisory checks.

See the [release guide](https://github.com/hbmartin/grounded-weather-forecast/blob/main/docs/releasing.md)
for the TestPyPI and PyPI trusted publishing setup and checklist.

## License

Apache-2.0
