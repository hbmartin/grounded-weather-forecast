> **Historical design note (pre-implementation, 2026-12-19).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. See [Option B qualification and release review](../../docs/qualification.md) and [ADR 0009](../../docs/adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for what was actually implemented and the recorded deviations.

# From one forecasting application to Weather Lab and Weather Runtime

**Implementation proposal · 19 December 2026 · No migration has run**

First make a single installation dependable and testable (**Option B**).
Then let research and hourly forecasting ship independently (**Option C**).
Both stages keep the existing scientific Python stack and can run on one
station's machine. A successful B release is a useful stopping point if the
split needs more qualification.

The central design decision is who may assert that something happened.
A forecast calculation can say what it produced. Only the local writer
can attest to local output. Only a confirmed publisher receipt or verified
historical import establishes public delivery. Only an approval event
authorizes a new selection. Every downstream view must be able to name the
record behind its claim.

## Reading and execution order

| Document | What to decide or implement |
|---|---|
| This page | Scope, dependencies, ownership, proposed delivery units and gates |
| [Publication and storage](journal.md) | SQLite contracts, delivery state machine, evidence views, legacy import, retention and recovery |
| [Forecasts and decisions](science.md) | Deterministic calculation, statistical authority, compatibility, incremental evaluation and report isolation |
| [Lab and Runtime](split.md) | Package boundary, protocol, release contents, independent data refresh, activation, return feed and version skew |
| [Qualification and cutover](qualification.md) | Fixtures, equivalence rules, failure injection, acceptance thresholds, rehearsals, rollback and removal |

Use the identifiers below for work items. Each row describes an independently
reviewable outcome. Split a row into additive code, comparison, switch and removal
changes where necessary. Keep a single owner for each switch. **Finish the B
exit review before starting the distribution split.** Early B interfaces should
work in process without a server, network, message broker or second installer.

## Why change the design

The starting point for this proposal is merged [PR #253](https://github.com/hbmartin/grounded-weather-forecast/pull/253)
on top of `0675f68`. A deployed checkout can be older. Re-inventory the actual
writer versions, schedules and data before preparing a migration.

* In the seven days ending 19 December, 34 of 81 merges changed
  `serve/history.py`, including all 24 from #230 through #253. Five changed
  blenders. Counts are by first-parent merge and overlap. The [repair
  sequence](https://github.com/hbmartin/grounded-weather-forecast/pull/246)
  shows why an archive timestamp became evidence about another build's writes.
* In one local snapshot there were 2,519 issue times and one with duplicated
  forecast slots. Its 760 distinct rows each appeared twice. This is a useful
  legacy fixture. It cannot tell us how many external deliveries occurred.
  The local schema lacked revision, build and document digest fields.
* That week's five completed backtests had a median duration of about 6 h
  28 min. Five reports had a median of about 2 h 9 min. These observations
  come from an older build. Measure the qualified starting build again.
* At #253 the static import closures for evidence, election and serving
  include 61, 93 and 106 of 159 package modules respectively. Selection
  reaches history through verification. A retry change can split a serving
  cohort and trigger another election. Shared storage also reaches the
  evidence closure. See [ADR 0007](https://github.com/hbmartin/grounded-weather-forecast/blob/564354e0476b3d932f142ac77b0aa9cf9cf3d596/docs/adr/0007-evidence-identity-is-the-evaluation-import-closure.md).
* The [December assessment](https://github.com/hbmartin/grounded-weather-forecast/blob/564354e0476b3d932f142ac77b0aa9cf9cf3d596/docs/research/review-assessment-2026-12-16.md)
  documents errors in the scoring objective, rain construction and minutely
  routing. Several fixes have since merged. Use those incidents as end-to-end
  tests. A refactor cannot establish a forecast skill improvement by itself.

## Decisions to record before implementation

These are proposed defaults. Record each in a short architecture decision
record (ADR) with alternatives, consequences, supported version range and
a reversal procedure. Retain the history of existing ADRs.

| Decision | Proposed default | Consequence to accept explicitly |
|---|---|---|
| State and deployment | One install in B. Two separately owned local SQLite files from B onward. Immutable bulk data stays in Parquet. | Cross-owner transfers use durable identifiers and acknowledgements. No transaction spans both databases. |
| Issue semantics | Keep legitimate same-issue corrections. Distinguish document bytes, forecast rows, attempts and deliveries. | Repeated delivery cannot inflate sample size. A correction can be audited without destroying earlier bytes. |
| Publication availability | Require a durable intent for a new managed emission. Preserve the current output when that commit fails. Continue delivery through failures of derived history exports. | This changes the present availability trade-off before output. Qualify it with the operator before switching writers. Already-visible output can never be undone by a bookkeeping error. |
| Compatibility | Support explicit schema generations, one current writer per store and isolated legacy rollback. | An old binary cannot write a new live directory. Inventory deployed intermediate formats before setting the support floor. |
| Scientific authority | Separate method scores, policy replay, decision records, approvals and actual emissions. Retain the existing promotion rule during migration. | A change to the decision objective requires separate evidence and review. |
| Runtime autonomy | Keep as-of refitting. Supply a versioned policy and calibration bundle. Runtime owns its current-input and training refresh. | Runtime still needs numerical dependencies, upstream data and regular local refresh. Lab can be offline. |
| Distribution | One repository, versioned wheels, file-based exchange on the configured volume, two independent installation environments in C. | No service orchestration or shared writable application state. Move to another host only after proving the protocols locally. |

### Invariants across both stages

1. Uphold the [current architectural contracts](../../docs/architecture.md),
   [upstream SQLite boundary](../../docs/adr/0001-sqlite-files-are-the-only-upstream-contract.md)
   and [neighbour rules](../../docs/adr/0006-neighbour-observations-are-features-not-truth.md).
   Source availability, issue time, validity and truth availability are
   distinct clocks. Truth may be null and is never imputed or corrected.
2. Preserve exact feature order, stable byte-reproducible dataset builds,
   independent live and synthetic evidence, truth-free blender inputs,
   fresh factories per fold and the long score frame. No election in a scorer.
3. Preserve [per-slice approval semantics](../../docs/adr/0005-promoted-model-releases-are-the-serving-boundary.md),
   historical visibility, incumbent retention, availability masks, abstention,
   explicit degradation and the distinction between station and surrogate.
4. Keep the current forecast wire schema and CLI compatibility unless an
   intentional difference is documented, qualified and released separately.
   Never infer original build, approval, delivery or event order from missing
   legacy evidence.
5. Give the hourly job priority over evaluation, maintenance, report generation
   and pruning. No unbounded read or write lock across fitting or external I/O.

**Out of scope** are a new model family, new promotion statistics, replacing
the upstream collectors, changing pressure or precipitation calibration,
automatically quarantining providers, freezing model weights, rewriting the
dashboard, distributed workers and moving the station into a hosted service.
Measure those proposals in Lab after the boundaries hold.

## Option B delivery sequence

The existing package continues to install and run. The names below describe
responsibilities. Move code when a caller has a tested replacement. Avoid a
repository-wide rename while source bytes still determine evidence identity.

```text
CLI and launch adapters
    ├── runtime operations ── forecast calculation ── contracts, leads, blenders
    │       ├── current input reader and training snapshot
    │       └── delivery coordinator ── runtime.sqlite ── history exports
    └── lab operations ── evaluation ── immutable score partitions
            ├── evidence and decisions ── lab.sqlite ── approved plan
            └── read models ── reports, dashboard, operator summaries

Runtime receives an approved plan. Lab receives emission and receipt facts.
In B, typed local adapters carry both exchanges.
```

| ID | Depends on | Work and owner | Evidence required before proceeding |
|---|---|---|---|
| B0 | Current supported release | Maintainer inventories writers, readers, schemas, schedules, existing backups and active releases. Record the decisions above. | Baseline tag, frozen input manifest, supported-format matrix, owner for each migration and tested restore of an isolated copy. |
| B1 | B0 | Test owner builds the comparison harness. Introduce explicit clocks, IDs, fixture stores and mock publisher at existing seams. | Baseline compared with itself twice. Comparator detects planted differences in bytes, chronology, selection, bands and attribution. |
| B2 | B1 | Storage owner implements versioned stores, migrations, append-only facts, projectors and verified backups. Runtime owner adds legacy inventory and read-only import. | Repeating import produces identical facts. Every old asset is accounted for. Corrupt inputs have typed findings. Live writers are unchanged. |
| B3 | B2 | Runtime owner records shadow publication events and compares journal-derived local, station and public views. Add read adapters for replay, attribution, verification, alerts and retention. | Existing path is the sole publisher. Shadow exceptions cannot stop it. Reissue, held, failed and uncertain histories pass the fault suite. |
| B4 | B3 | Operator fences old writers, switches history authority and routes scheduled and manual output through the coordinator. | Journal is the only managed writer. Projection deletion and rebuild pass. One rollback rehearsal and a qualified observation window pass. |
| B5 | B1, B4 | Lab owner catalogs evaluations and immutable artifacts, migrates approval events, the run lifecycle, verification and statistical checkpoints. Introduce the local approved-plan and evidence adapters. | Same current and historical choices, including partial promotion and refusal cases. Lab state rebuild and cross-store interruption tests pass. |
| B6 | B5 | Science owner extracts pure selection and gate decisions, moves durable statistics out of rendering and implements shared evidence queries. | Actions, explanations and next-cycle decisions match the reference. Rendering twice changes no scientific state. |
| B7 | B6 | Forecast owner extracts one forecast calculation, supplies explicit calibration inputs and introduces causal policy replay. | All three products, fallbacks and provenance match. Replay has no production side effects. Identity boundaries are qualified before activation. |
| B8 | B7 | Evaluation owner introduces resumable fold partitions, complete manifests, retention roots and reusable summaries. | Clean, incremental and interrupted runs agree. Resource use and invalidation results are measured. |
| B9 | B4–B8 | Maintainer cuts one supported B release, removes superseded production paths and rehearses disaster recovery. | B exit review below. Keep a tested legacy reader and migration utility for the declared support window. |

### First changes to open

1. **Baseline and decisions.** Add the deployment inventory template, the
   first ADRs and fixtures for the highest-risk sequences. Capture a manifest
   on a copy of the deployed data. Keep private data outside Git.
2. **Comparison harness.** Run two revisions in isolated directories, block
   publication, pin the same clocks and inputs, and produce a machine-readable
   diff. Make a deliberately wrong serving build fail even when points match.
3. **Journal primitives.** Introduce only storage creation, schema negotiation,
   append, read snapshot, backup and recovery tests. No CLI call site yet.
4. **Legacy reader.** Produce a dry-run inventory and reconciliation report
   from the supported fixtures. Demonstrate the duplicated August rows,
   conflicting archives and the interrupted A → B → A → C sequence.
5. **Shadow adapter.** Capture existing outcomes into an isolated journal
   and compare all three evidence views. A single flag at the composition
   boundary controls capture. Remove it after B4 qualification.

Treat every following row the same way. Name the old behaviour, new owner,
expected differences, evidence, switch, rollback and code to delete in each PR.
Merge behind a disabled adapter until the switch can be exercised as a whole.

### B exit review

The operator should be able to reconstruct an issue and its release, restore
an interrupted write and restart an evaluation using documented tools. A
reviewer should be able to reproduce a gate decision from frozen evidence
without running a report. Require the [B acceptance suite](qualification.md#release-gates),
a measured performance report and zero unresolved correctness differences.

Leave B running if the return feed or release packaging still needs design.
Never make continued operation of B depend on unfinished C infrastructure.

## Option C delivery sequence

| ID | Depends on | Work and owner | Evidence required before proceeding |
|---|---|---|---|
| C0 | B9 | Maintainer freezes the public interfaces of the shared numerical code, policy format, delivery feed and compatibility matrix. | Contract fixtures for current, previous and unsupported versions. No direct state access across the boundary. |
| C1 | C0 | Packaging owner builds separate Lab and Runtime wheels and environments with shared, pinned numerical code. Retain the old CLI as a dispatcher. | Each environment installs in isolation. Runtime can forecast and refresh without importing Lab. Lab replays without a running Runtime. |
| C2 | C1 | Lab exports complete immutable bundles. Runtime validates, stages, activates and rolls them back locally. | Inactive bundle tests, interrupted installs and reordered approvals pass. An unchanged reapproval remains distinguishable from a stale transfer. |
| C3 | C2 | Runtime exports an ordered evidence feed and refreshes training and live inputs independently. Lab imports events, tracks completeness and returns the next qualified release. | Lost acknowledgements, gaps, restored snapshots, duplicates, stale data and offline operation are rehearsed. A complete two-release cycle matches B. |
| C4 | C3 | Operator runs both candidates against isolated copies, compares B and C, then transfers writer ownership one schedule at a time. | Exactly one scheduled publisher. No double election, duplicate push or missing evidence interval. Each side can roll back alone. |
| C5 | C4 | Maintainer retires B-only adapters after the supported rollback period, publishes separate release procedures and records the final inventory. | C exit gates pass, independent upgrades are demonstrated, and the rollback pair remains recoverable. |

## Managing scope and review

* Track **one active change to a durable format at a time**. Publish a
  compatibility fixture before the first writer. Record which candidate
  revisions have actually written lasting state. Keep experimental stores
  disposable and away from production.
* Estimate delivery after B1 from the cost of preparing fixtures, replaying
  a fixed window and restoring a real copy. Re-estimate at B4 and B9. The
  critical path includes observation time and recovery drills. PR count is
  a poor estimate of either cost.
* If a review finds two histories with indistinguishable stored facts and
  different required outcomes, return to the state contract. Record the
  missing fact or classify that case as unknown. Do not add a timing heuristic.
* Keep statistical changes, storage migrations and operational switches
  separately reversible. A valid forecast-quality improvement requires its
  own experiment and decision.
* Each milestone ends with a named maintainer decision to continue, hold
  or revert, the measured results, open risks, rollback build and expiry of
  any temporary adapter. See the [qualification record](qualification.md#decision-record).
