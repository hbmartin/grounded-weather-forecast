> **Historical design note (pre-implementation, 2026-12-19).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. See [Option B qualification and release review](../../docs/qualification.md) and [ADR 0009](../../docs/adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for what was actually implemented and the recorded deviations.

# Forecasts, evidence and decisions

[Delivery sequence](index.md) · Proposed design for B5–B8

Preserve what each evaluation actually measured. The current method tournament
answers which candidate performed best under its backtest protocol. A replay
of an approved policy answers what the station would have emitted. A verified
receipt answers what the public received. Store those answers separately.

## Extract responsibilities at existing seams

| Starting modules | Target responsibility | Enforced boundary |
|---|---|---|
| `contracts.py`, `leads.py`, `blenders/`, `metrics/` | Shared types, lead semantics, model factories and losses | No scheduling, publication, approval lookup or mutable cross-fold objects |
| `dataset/`, `backtest/inputs.py`, `serve/dataset_snapshot.py` | Source adapters, as-of feature construction, training snapshot validation | Database and file access ends at the input adapter. A numerical kernel receives typed arrays and frames. |
| `serve/assemble.py`, `serve/predict.py`, `serve/rainfall.py`, minutely path code | Forecast calculation and product assembly | Inject a complete immutable request. Return forecast, provenance and diagnostics. |
| `serve/score_pool.py`, dressing and recalibration | Lab prepares eligible residual inputs. Shared functions apply them. | No score-directory scan during calculation. Preserve original scope and error fallbacks. |
| `reports/leaderboard.py`, `mcs.py`, `winner_curse.py`, `eprocess.py`, `serve/selection.py` | Lab decisions and statistical transitions | No renderers, clocks or storage writes inside a decision. Explicit input and proposed next state. |
| `serve/approvals.py`, `serve/provenance.py`, `evaluation.py`, `backtest/skip.py` | Approval repository, compatibility and evaluation catalog | One verified snapshot per operation. Keep release content separate from approval events. |
| `reports/verification.py`, `serve/attribution.py`, `reports/alerts.py`, `dashboard/`, `daily_read.py` | Verification jobs produce evidence. Read models expose it. Renderers format it. | Reports cannot promote, advance statistical state or silently broaden eligibility. |
| `cli.py`, `runs.py`, `run_health.py`, `docs/launchd/` | Parse, compose, execute and supervise | Preserve arguments, exit mapping, job ownership and monitoring. No scientific policy in wrappers. |

Keep the current public imports working through small adapters while callers
move. Test the import graph at module level, including function-local and
type-only imports. Preserve the blender boundary in
[Architecture](../../docs/architecture.md). New application packages expose narrow
entry points. Prevent reverse imports from the numerical code into either
application. Reject new cycles in CI.

## B5. Establish the Lab record of authority

Define the following immutable records before moving the decision code.
Use typed values instead of passing nullable dictionaries through every layer.
Decode and validate legacy formats at the repository boundary.

| Record | Minimum contents |
|---|---|
| Dataset generation | Manifest ID, input watermarks, as-of cutoff, truth and feature versions, station, source kind, ordered signatures, per-file hashes and row counts |
| Evaluation run | Unique run ID, scoring specification, dataset, requested product scope, methods, window, semantics, planned work and publication clock |
| Product result | Product, outcome, counts, diagnostics and complete artifact references. Distinguish pending, failed, unrequested, inapplicable and completed. |
| Evidence snapshot | Verified evaluations and receipts, score row identities, compatible live cohorts, truth snapshot, event positions, incumbent approval and statistical checkpoint |
| Slice decision | Product, variable, lead bucket, evidence and incumbent references, eligible cases, exclusions, metric, candidates, verdict, selected method, reasons, training cutoff and context |
| Release content | Immutable mapping of approved slices, each with its own evaluation, evaluation dataset, original cutoff and compatibility context |
| Approval event | Ordered sequence, release ID, actual approval time, historical visibility floor, predecessor and disposition |
| Statistical checkpoint | Evidence and rule identity, ordered board scope, cursor, per-pair state, input position, result digest and predecessor |
| Quality observation | Original recording day, cohort, underlying issue and valid-day counts, metrics, interval counts, recorder identities and optional subsequent comparison link |

Migrate the existing release directory and approval ledger as a unit. Preserve
managed ordering and the distinction between current and historical retrieval.
Retain implicit approvals only where the legacy reader already grants them.
Enforce the original publication, approval and preceding visibility bounds.
An approval clock moving backward cannot resurrect an earlier managed sequence.
Missing legacy context stays limited to its recorded dataset. Preserve original
IDs alongside internal keys. Never authorize through an active output pointer.

Compare old and new approval reads for **every retained transition** at the
preceding instant, at the boundary and just after. Include A → B → A
reapproval, unchanged A → A, unreadable objects and conflicting contexts.
Cut over catalog reads and writes under a single generation fence. A failed
promotion preserves completed evidence. An evaluation failure retains its
own status even when promotion also fails.

## B6. Make decisions reproducible

### One calculation, explicit state

Use a function shaped like
`decide(request, evidence, incumbents, policy, checkpoint) -> DecisionBatch`.
Inputs contain all timestamps and random seeds. The result carries per-slice
decisions, unchanged incumbents, proposed release content, gate observations,
an optional checkpoint transition and the exact input versions it used.

1. Validate completed products, request scope, source kind, feature signatures,
   semantics, training cutoffs, references and effective pins. Explicitly
   distinguish incompatible inputs, missing evidence and no qualifying winner.
2. Read the exact verified files or partitions in scope. Keep compatible
   same-evaluation sibling buckets for pooled daily tests. Preserve common-case
   masks, coverage, reference fallback order, overflow handling and abstention.
3. Use the single selection-loss implementation throughout ranking,
   pair comparisons, retention and live gating. Preserve Brier for probability
   targets and MAE for other points. Keep descriptive metrics distinct from
   the election objective. Preserve the configured gate and dependence rules.
4. Apply retention with the supplied incumbent. Carry compatible decisions
   when replacement is unwarranted. Leave pending, failed and unrequested
   products untouched. Apply the live gate to completed products, including
   carried eligible slices. An all-pinned scope must be evaluable without
   station history. A missing finite promise is unjudged.
5. Compute pooled and current-serving-cohort verdicts from the same
   station-only snapshot. Preserve the minimum count and the extra cohort's
   demotion-only role. Keep gate evidence, fallback decisions, failed
   measurements and missing evidence visible even when content is unchanged.
6. Commit in a short Lab transaction. Compare the expected approval and
   checkpoint heads and pinned evidence references. If another operation
   changed them, re-read and recompute. Insert decision records even when
   there is no promotion. Emit an approval only for changed content or a
   genuine reapproval. Diagnostic observations cannot change release identity.

The batch distinguishes the **approved choice**, **effective pin**, **actual
method applied to a row** and **final post-processing**. The runtime records
each where relevant. A pin, fallback or forecast reconciliation must never
borrow an unrelated method's approval.

### Replace hidden report writes

Today `_bank_eprocess_wealth` advances durable evidence through `report`.
Move that write into an explicit Lab evidence-update operation. Capture
the existing multi-day sequence first. Simulate the scoped election against
its own empty scratch state. Keep obsolete and synthetic boards detached.
The durable update consumes eligible current live boards in the original
order once, independent of which report pages were requested.

Give each update a unique input range and expected prior checkpoint.
Commit its cursor and state together. A retry reads the committed result.
Preserve the operation order between promotion, full-board accumulation
and the following election. Test both a skipped and a failed report, a
same-day rerun, partial product failure, re-election of a strict subset,
and an interrupted checkpoint update. A change in which historical bets
count is a scientific change. Require a separate decision for it.

Move served-quality sampling, comparison enrichment, station freshness
receipts and other health writes to explicit jobs. Preserve the first sample
and same-day compatible comparison rules. Schedule those jobs in maintenance
and standalone verification before removing implicit report work. Give
standalone operators an equivalent documented sequence. After the switch a
report may write rendered outputs and operational invocation telemetry only.
Test it with read-only scientific stores. Show the last committed decision
and a separately labelled current assessment if new truth has arrived.

## B7. Share forecast construction

### Request and result

The input adapter builds one request per issue. Provide a read-only view
over pinned frames so that large matrices need not be copied. No path,
database connection, random global state or wall-clock lookup enters the
calculation.

```text
ForecastRequest
  station, timezone, issue instant, requested products and mode
  source snapshot, availability, issue observations and provenance
  training views, feature order, truth semantics and available cutoffs
  approved slices, effective pins, fallbacks and method parameters
  calibration inputs, policy versions, seeds and diagnostic facts

ForecastResult
  wire document and canonical serialized bytes
  slice and row provenance, substitutions, calibration and rain effects
  fit outcomes, degradation reasons, useful exclusion counts
```

Move the calculation in the order the current request uses it.

1. Separate exact archive replay from computation. Resolve release and
   evidence as of the request. Choose one verified training generation.
   Capture sources by availability, retrieval time and staleness. Respect
   station location, neighbour receipt time and prior effective dates.
2. Construct truth-bounded training views. Pass labels only through
   `SupervisedSlice`. A fresh factory handles each fit. Preserve feature
   alignment, availability renormalization and stateful method resets.
3. Perform hourly and daily selection routing, fitting, abstention, fallback
   and quantile work. Make the optional neighbour stand-in apply only to
   the intended prediction copies. Preserve station-only training, original
   station nulls and the explicit observation-source label.
4. Construct the minute path from the actual hourly result and eligible
   minute plans. Preserve the stricter hourly truth clock for the grounding
   proxy. Compare anchored paths, persistence, missing observations and
   lead-zero behaviour with explicit fixtures.
5. Reconcile rain on the shared timeline, respecting forced-method behaviour,
   native amounts, the observed prefix, local day boundaries, repeated hours,
   dry consensus, horizons and incomplete days. Preserve coherence guards,
   ordered quantiles, final status, emitted release IDs and reason strings.
6. Return diagnostics as data. Archive reads, shadow capture, reporting,
   journaling, rescheduling and all output writes belong to adapters.

### Calibration as explicit input

First extract the current `collect_live_pool` eligibility logic without
changing its numerical behaviour. Choose one eligible evaluation per method,
retain original receipt and truth-prefix evidence and limit historical rows
by both issue and truth-known time. Validate product, variable, semantics,
source signature and feature signature. Store the selected residual rows
and native quantile inputs in a reproducible calibration snapshot.

Include fallback method needs. Preserve the variable-wide fallback for thin
buckets, native versus dressed masks, configured recalibration modes and
failure scope. A degraded calibration path must expose what was omitted.
Use these exact snapshots locally in B and as [bundle inputs](split.md#bundle-contract)
in C. Compress to sufficient statistics only after a separate equivalence test
proves every selected quantile and guard is reproduced.

### Three evaluation tracks

| Track | Inputs | What it can authorize |
|---|---|---|
| Candidate scores | Current fold plans and individual methods, including the minute proxy protocol | Existing election and retention under the approved policy |
| Full policy replay | Issue-time inputs and a policy available at that instant, run through the shared forecast calculation | Operational parity and comparative experiments, initially advisory |
| Realized delivery | Corroborated local revision or independently verified public payload joined to matured truth | Existing live gate only from its station view. Public measurements remain separate. |

Prevent look-ahead in policy replay. Either use the actual historical approval
and retained input snapshot, or elect inside each training prefix before
scoring its untouched future interval. Never select a policy on a full window
and claim out-of-sample performance on that window. Label retrospective
experiments, frozen-deployment simulations and exact replay distinctly.
If historical availability cannot be established, report the exclusion and
do not fill it with today's release or residuals.

## Compatibility without unnecessary resets

Retain the full build and dependency lock for audit. Compute additional
compatibility keys over canonical resolved inputs and narrow, automatically
enumerated implementation dependencies. Record both old and new identities
during shadow comparison. Neither a manually bumped string nor a source file
allowlist alone establishes scientific equivalence.

| Identity | Inputs that must change it | Consequence |
|---|---|---|
| Data generation | Exact files, row counts, ordered schemas and input provenance | Pin the new generation. A compatible approval can still serve across data-only refreshes. |
| Feature and truth semantics | Source mapping, QC, units, aggregation, timezone rules, availability, feature code and resolved defaults | Rebuild affected inputs and invalidate dependent evidence |
| Method calculation | Factory, transitive numerical helpers, parameters, seeds and relevant numerical environment | Recompute affected predictions. Preserve unrelated method work only when independent. |
| Evaluation protocol | Split rules, truth-known clocks, lead scope, row filtering, scoring schema and request | Rebuild affected plan and evidence |
| Election | Eligible evidence implementation, loss, gate, reference and retention rules, pins and policy configuration | Re-elect from verified evidence. Do not refit solely for a decision-rule edit. |
| Sequential evidence | Scoring compatibility, rule implementation, comparison and accumulation scope | Keep distinct checkpoints. Reset only under an explicit, recorded transition. |
| Serving cohort | Numerical model and effective construction rules, fallback, calibration and reconciliation code | Attribute new cases to the right cohort. Preserve release and actual input IDs separately. |
| Operational build | Full revision, packaging, environment and storage protocol | Diagnose exact deployment. A lock timeout, retry or text change alone leaves scientific identities intact. |

Classify every configuration field and new source dependency in tests.
Use typed projections with stable ordering and explicit defaults. Moving
code out of a hashed module requires a compatibility review. Until the new
keys are qualified, keep the existing conservative hashes authoritative.
Prepare a fresh complete live evaluation under the final identity on an
isolated volume when equivalence is unproven. Stage a compatible release
before switching. Never rewrite old fingerprints or transfer sequential
wealth by assertion. Keep old cohorts visible with their original keys.

## B8. Incremental and resumable evaluation

1. **Plan first.** Freeze the dataset, signatures, exact request and
   evaluation protocol. Derive folds from the full eligible timeline and
   truth-known masks. Enumerate expected work by product, fold,
   variable and method. Include explicit exclusions and empty outcomes.
   Route minutely work through its own snapshot clock, hourly path and
   minute truth grid.
2. **Fingerprint the work.** Hash ordered train and test membership,
   values, masks, applicable truth and availability cutoffs, effective
   transforms, window bounds, semantics, source kind, model and protocol
   keys. Include all shared fitting inputs and cross-variable dependencies.
   Non-reproducible methods stay uncached. A global dataset change alone
   need not invalidate every identical historical slice.
3. **Compute or reuse.** Verify payload digest, schema, case keys, count,
   ordering, provenance and coverage before accepting a cached unit. Keep
   the original computation ID. Carry the new evaluation ID, creation time
   and dataset context on the new manifest. Materialize a compatible long
   score export when a legacy reader needs those fields. Never relabel an
   existing score file.
4. **Checkpoint.** Compute with fresh factories. Stage and validate bounded
   fragments. Register completion only after durable installation. Group
   small logical units into fold files with an index if file count is costly.
   Keep progress, capacity probes and cancellation at fold boundaries.
   A second worker must obtain an exclusive work claim or reuse the verified
   result. Start with one worker.
5. **Finalize per product.** Require exactly the planned disjoint coverage
   with no unexplained omissions or duplicate cases. Publish the complete
   product manifest and receipt. Partial work can resume but cannot elect.
   Other completed products retain today's independent promotion path.
6. **Reuse reporting work.** Key immutable summaries by verified score
   identity, exact scope, statistical rules and relevant truth or delivery
   watermarks. Keep rendering-only keys separate. Do not reuse an aggregate
   where the analysis requires individual paired cases. Invalidate stale
   summaries on late deliveries or changed truth.

### Required invalidation examples

| Mutation | Expected work |
|---|---|
| Append one new day | Replan and recompute new or changed folds, including a previously incomplete tail. Reuse identical completed units. |
| Correct an old station sample | Rebuild affected truth and features, then every test or training unit whose content or eligibility changed. An expanding window may invalidate all later folds. |
| Change a source's availability or neighbour receipt | Recompute affected snapshots, masks and dependent units, including any resulting signature or plan changes. |
| Change the hourly score horizon | Recompute affected score scope. Preserve long hourly inputs needed by daily features. |
| Change one shared grounding helper | Invalidate every dependent method and path, including the minute proxy. |
| Change references or a compatible pin | Revisit eligibility, election and the effective serving policy. Retain verified raw scores. |
| Change report labels or archive retries | Refresh presentation or operations only. |
| Lose or corrupt one partition | Quarantine proven corruption. Defer unreadable storage. Recompute only after safe access and revalidate the product. |

Benchmark clean, unchanged, append-only, corrected-history and interrupted
workloads. Count actual fits and scanned bytes as well as elapsed time.
Run an independent uncached comparison before declaring any reuse path safe.
The [qualification plan](qualification.md) specifies the comparisons and
the conditions for disabling reuse.
