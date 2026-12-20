> **Historical design note (pre-implementation, 2026-12-19).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. See [Option B qualification and release review](../../docs/qualification.md) and [ADR 0009](../../docs/adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for what was actually implemented and the recorded deviations.

# Separating Weather Lab and Weather Runtime

[Delivery sequence](index.md) · Proposed design for C0–C5 after a qualified B release

The decisive test is to stop Lab, remove access to its environment, score
directory and database, and run the station through fresh observations,
a training refresh, a restart and a publication. Then reconnect Lab and
reproduce the next decision from what Runtime actually did.

## C0. Define the boundary

```text
    Upstream station and forecast databases (read-only)
                          │
                   Runtime refresh ──────── pinned input generations ──┐
                          │                                           │
              ┌───────────▼───────────┐                    ┌──────────▼─────────┐
              │ Weather Runtime       │   release bundles  │ Weather Lab        │
              │ local training views  │ ◀───────────────── │ datasets and folds │
              │ current observations  │                    │ scoring and gates  │
              │ calculation and push  │ ─────────────────▶ │ approvals, reports │
              │ runtime.sqlite        │   evidence batches │ lab.sqlite         │
              └───────────┬───────────┘                    └────────────────────┘
                          ▼
                 Local JSON and Open Sun
```

Use one repository with independent build targets first. Make a package
split a change in distribution and ownership. Preserve the B implementation
of calculation, journal, decisions and manifest validation.

| Proposed distribution | Contains | Must work without |
|---|---|---|
| Shared core | Contracts, clocks and leads, deterministic feature and truth transformations, model factories, numerical dependencies, product assembly, wire and exchange schemas | Either application, schedulers, persistence, remote publisher |
| Weather Runtime | Live input adapters and refresh, approved-plan reader, as-of fitting, calculation invocation, output, journal, local health, delivery and evidence export | Lab installation, backtests, election modules, report templates and score trees |
| Weather Lab | Historical data preparation, experiments, backtests, statistical decisions, approvals, verification, research, pruning, bundle export and analytical reports | Runtime process, its database, deployment helpers, station publisher and publication credentials |
| Compatibility launcher | Legacy command parsing and routing to the appropriate installed environment | Cross-importing both applications into one interpreter |

Provide a tested contract for any numerical extension that must be installed
on both sides. Lab may experiment with additional factories under a distinct
registry. An experimental method cannot ship until a compatible core and
Runtime advertise it and the new computation has qualified evidence.

## C1. Package and install independently

1. Inventory imports, assets, optional extras, entry points, numerical
   versions and dynamic method registration. Keep the existing
   `grounded_weather_forecast` public API compatible through intentional
   re-exports. Choose one owning distribution for each import path.
2. Build core, Runtime, Lab and the optional compatibility dispatcher as
   separate wheels. Use one pinned core build for the first pair. Record
   the supported core versions, numerical environment, lock and capability
   fingerprints per artifact. Include the reference implementation and
   wire fixtures in release checks. Do not require exact equality of
   unrelated application versions.
3. Install each into a clean environment outside the checkout. Disable
   accidental imports from the working directory. Exercise command help,
   packaged assets and one offline end-to-end fixture on Python 3.13 and
   3.14. Verify Runtime cannot import Lab and vice versa. Test missing extras
   and a bundle requesting an unavailable factory.
4. Retain the configured volume, supervisor, process-group cleanup, mounted
   storage checks and revision-pinned launch staging. Use independent paths
   for interpreters, executable generations, state, scratch, logs and
   scheduling. Record the exact Runtime and Lab build IDs for each cycle.
   A package rollback leaves persistent state in its supported generation.

### Command and schedule ownership

| Existing entry point | C owner and compatibility behaviour |
|---|---|
| `predict`, `publish`, scheduled predict and Open Sun wrapper | Runtime. Share one job lock, one journal and one external destination owner. |
| Live `ingest-ensembles`, `ingest-neighbors`, training refresh | Runtime-side collection jobs. Preserve receipt times and deliver immutable generations to Lab. Keep fetches out of the prediction call. |
| `qc`, `alignment`, `build-dataset`, `backfill`, `truth-qc` | Lab for analysis and historical builds. Runtime refresh uses the same pinned transformations and approved semantics. It cannot re-elect semantics. |
| `backtest`, `maintain`, `prune-scores`, research and shadow studies | Lab. Consume a complete input generation, never edit active Runtime state. |
| `verify-served`, `report`, dashboard and historical public imports | Lab consumes the return feed. Deliver local health immediately from Runtime. Preserve separate public and local views. |
| `verify-attribution` | Runtime can check installed policy, document and local journal. Lab verifies the full approval and evaluation chain from returned evidence. The compatibility command requires both proofs for full success. |
| `read-daily-report` | Existing lightweight reader consumes versioned local and Lab summaries with their separate ages. Keep its resource and dependency limits. |
| `recover` | Runtime rechecks local readiness and can restore a compatible local plan. Evidence rebuilds are deduplicated Lab requests. The compatibility caller distinguishes requested, pending, completed and unavailable. |

Retain arguments, output contracts, scheduling cadence and meaningful exit
codes where the operation is equivalent. Document intentional changes,
including remote unavailability and any asynchronous recovery, before
changing the dispatcher. Inventory the installed jobs instead of assuming
the sample plists match the operator's schedule.

## C2. Release distribution

### Bundle contract

Lab produces an immutable, self-contained policy package. The bundle must
resolve every approved slice and its fallback requirements on an isolated
Runtime. No absolute Lab paths, live database handles, executable code,
pickled objects, publisher secrets or implicit lookups of the latest score
directory are permitted.

| Member | Required contents and validation |
|---|---|
| Manifest | Format version, producer build, intended station and product scope, content ID, required capabilities, core compatibility, data and serving contracts, file names, sizes and full digests |
| Release | Original release ID, selected and retained slices, original approval references, per-slice evidence contexts, evaluation datasets, cutoffs, missing legacy context and reasons |
| Effective policy | Ordered methods and parameters, pin policy, allowed overrides, truth semantics, lead and time grids, timezone and units, staleness rules, source and feature signatures, fallback order, rain and interval rules |
| Calibration | Per-method eligible residual and native quantile inputs, original receipt clocks, truth-prefix checks, selection scope and explicit absent or thin pools. Include fallback needs. |
| Acceptance examples | Small synthetic input fixtures, expected method and provenance traces, canonical output fingerprints and declared numerical tolerances |
| Approval envelope | Separate ordered dispatch record binding release content, calibration version and station to an approval and predecessor, issue and visibility clocks, reason and authority |

Compute content IDs over canonical manifest fields and member digests. Keep
approval sequence, dispatch time and transport metadata outside immutable
release content. A → B → A has a new authorization for the old content.
Use a separate monotone dispatch sequence for a compatible calibration refresh
under unchanged selections. Record which combination actually served.

Version each format explicitly. Readers ignore documented optional additions,
reject missing required fields and reject unknown major versions. Producers
publish a compatibility matrix with the tested previous generation. Require
an authenticated local handoff from the approved Lab export location and
verify content integrity. A digest alone cannot authorize a release.
Keep distribution on the same managed host for the initial rollout.

### Prepare, activate and revert

1. Lab reads one committed decision snapshot and builds the complete package
   in staging. Check evaluation completeness, station, live provenance,
   fallback coverage, references, temporal visibility and all required inputs.
   Publish immutable members first and the dispatch envelope last. Persist
   pending export work alongside the Lab approval so a crash can replay it.
2. Runtime copies into private staging. Validate names, member inventory,
   sizes, digests, authorization, sequence, station, clocks and supported
   capabilities. Reject path escapes, links and unexpected executable
   members. A stale dispatch never supersedes a newer activation. Identical
   retries return their recorded outcome.
3. Verify the local feature contract, effective overrides, truth semantics,
   calibration eligibility and model availability. Run acceptance fixtures
   and a no-output calculation against a pinned local generation. Mark
   unready packages with a structured rejection. Continue current operation.
4. Install the complete immutable package under its content ID. Acquire
   the activation lock, recheck the predecessor and append the activation
   with its previous head in one Runtime transaction. A forecast already
   running completes on its pinned generation. The next forecast uses one
   complete generation. Never mix policy, residuals and code from two installs.
5. Return installed, activated, rejected or superseded status with reason
   and local sequence. Lab distinguishes an approval from its activation
   and from its first confirmed emission. Reconcile missed acknowledgements
   by event ID.
6. On regression, activate the previous qualified complete set with an
   explicit new rollback event and a hold on automatic updates. Preserve
   the latest dispatch watermark so an old delivery cannot undo rollback.
   Require a newer authorized dispatch or deliberate operator release of
   the hold. Preserve all intervening forecasts and inform Lab.

Pin running jobs to the selected paths and retain both generations until
their readers finish. Keep at least the active and last qualified rollback
pair, including code, calibration, settings and schema reader. Reject an
incompatible package before it can change the active head.

### Override and age policy

Preserve today's compatible site pins during B. In C validate each against
the installed allowlist and local capabilities. Record the effective override,
config digest, time and precedence in every affected issue and export it to
Lab. Preserve warnings for an incompatible pin. Never attribute a pin to
the displaced approval. A forced experiment cannot silently become the
scheduled policy.

Record separate limits for live source age, training data age, calibration
availability, release review and the return feed. Derive operational limits
from B's actual cadence and existing config. Treat any new forced expiry as a
behaviour change requiring measurement and approval. For each failure,
expose last success, age, affected products and action.

| Condition | Runtime response |
|---|---|
| Lab unavailable, installed policy and local data valid | Continue normal calculation, issue local health warnings and retain unacknowledged evidence. |
| New package invalid or incomplete | Reject it. Continue the previous compatible plan. |
| Provider or station outage | Follow existing freshness, masking, abstention, surrogate and degradation rules. Never impute truth. |
| Training snapshot refresh fails | Keep the last validated generation within its qualified limits. Otherwise use compatible fallbacks and surface the reason. |
| Calibration pool missing or incompatible | Preserve the scoped fallback and correct interval provenance. Never use a newer incompatible pool to fill historical gaps. |
| No compatible release | Apply B's explicit degraded or cold-start policy and existing hold-last-good rules. Request Lab recovery. |
| Outbox growing or volume near capacity | Alert, stop optional work and protect delivery evidence. Apply the journal's pre-intent rule when durable delivery is impossible. |

## C3. Make both directions independent

### Input refresh

At issue time Runtime reads fresh station and provider observations from
the existing read-only sources. Its refresh job builds deterministic training
generations using the shared transformations, deployed configuration and
the approved truth semantics. Keep ingestion, refresh and prediction as
separate operations. An input job cannot publish forecasts.

Write an immutable generation and validate every member before making its
manifest visible. Publish a transfer record containing generation ID, input
watermarks, row counts, source kind and signatures, timestamp availability,
time grids and truth/QC configuration. Lab copies or materializes its own
verified snapshot, preserving immutable upstream observations and receipt
times for historical experiments. Lab-only backfill stays isolated from the
live path. Do not build two competing live source archives.

Current-time refitting can use a compatible newer generation. Keep the
original evaluation dataset, actual training generation, input cutoff and
release context distinct. Archive the exact issue inputs or immutable
references needed for defined reproduction windows. Preserve exact document
replay beyond those windows. Label reconstruction unsupported when the
required source evidence has expired.

### Returning evidence

Runtime owns a durable export cursor. Lab owns its import cursor. Use
versioned, immutable, bounded batches and explicit acknowledgements in
separate exchange directories. There is no shared write connection.

1. Read a contiguous committed range. Include station, store ID, producer
   epoch, lower and upper positions, predecessor, schema, item IDs, payload
   digests and the event high-water mark. Include activation, issue, exact
   emission, receipt, correction, gap and health records. Reference earlier
   document bytes only after the recipient has acknowledged them.
2. Write members to staging and publish the verified manifest last. Retry
   exports from the same range after interruption. No event becomes eligible
   in Lab just because a file appeared.
3. Lab validates the complete range and dependencies. Insert facts, deduplicate
   by stable producer event identity and advance the contiguous cursor in
   one transaction. The same identity with different bytes is a conflict.
   A missing range stops advancement. Request replay and keep later batches
   staged. Never silently skip a hole.
4. Acknowledge only after commit. If the acknowledgement is lost, reimport
   is idempotent. Keep the Runtime journal through the configured recovery
   period even after acknowledgement. Lag can suspend transfer cleanup.
5. A restored database may be behind its peer. Compare epochs and last
   acknowledged digests first. If they diverge, fence the old producer,
   establish a new epoch, replay the common prefix or a verified full
   snapshot and reconcile overlap by original identities. Resume only
   after a recorded comparison of both heads.
6. Lab binds each live gate to an imported position, truth snapshot and
   completeness interval. Wait or explicitly defer affected live decisions
   across a transport gap. Distinguish a fully delivered feed containing
   an uncertain public push from an incomplete feed. Public uncertainty
   alone cannot erase proven local delivery.

### Independent release cycles

Run two cycles in rehearsal. First have Lab release A, Runtime activate
it and return observations. Then keep Runtime fixed, upgrade Lab, ingest
new truth, elect B and measure the complete return path. Repeat with Lab
fixed and a compatible Runtime upgrade. Change a shared numerical dependency
in a separate rehearsal. A new method requires an accepting Runtime and
fresh evidence before activation.

## C4–C5. Finish the separation

1. Start C in isolated roots with the last qualified B snapshot and a fake
   publisher. Run the [qualification matrix](qualification.md) and compare
   actual local and public evidence after the same mock transformations.
2. Switch Lab consumers first, leaving B as the sole live publisher. Feed
   C Lab through a B export adapter. Keep C approval output inactive until
   the B and C decision results agree. Transfer Lab writer ownership once.
3. Stage C Runtime with the last approved compatible package. Pause B
   delivery, capture the last sequence and any external effect, stop the
   old supervisor, verify the new writer fence and transfer scheduled
   ownership. Check the first issue, receipt, returned event, quality
   observation and subsequent approval.
4. Drill independent rollback. Keep B's exchange adapters until the
   supported pair can be restored without a state downgrade. Allow only
   one active producer per station and epoch, with explicit operator
   ownership of the transition.
5. Remove in-process cross-owner calls and direct filesystem discovery.
   Keep the versioned exchange fixtures as permanent interoperability
   tests. Document independent installation, supported pairings, upgrade
   order, release promotion, incident response and retirement policy.
