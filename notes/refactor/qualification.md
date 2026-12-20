> **Historical design note (pre-implementation, 2026-12-19).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. See [Option B qualification and release review](../../docs/qualification.md) and [ADR 0009](../../docs/adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for what was actually implemented and the recorded deviations.

# Qualification, cutover and rollback

[Delivery sequence](index.md) · Proposed evidence requirements for B0–C5

This is a checklist for future implementations. No rollout is authorized
by the existence of this document. Use isolated copies for every rehearsal.
Keep one production publisher throughout comparisons.

## B0. Establish a baseline

- [ ] Name the operator, scientific reviewer, release owner and rollback
  decision maker. One maintainer can perform all roles at this scale.
- [ ] Pin the deployed revision, latest supported reader and planned target
  separately. Record Python, lock, numerical libraries, clock source,
  timezone data, thread settings, CPU, mount and storage configuration.
- [ ] Inventory actual launch agents, standalone wrappers, manual commands,
  upstream collectors, active publishers, public receipt format, deployed
  overrides, output consumers and retention rules. Confirm which installations
  wrote each historical format. Check the configured volume and resolved
  output target, including symlinks.
- [ ] Capture the complete current [output inventory](../../docs/reference/outputs.md),
  live approval chain, dataset manifests, per-slice cutoffs, active pointer,
  historical scores and receipts, statistical state, observed quality,
  operational runs, pending repairs and publication floor. Include any
  station staging or shadow inputs that cannot be reconstructed.
- [ ] Freeze representative source snapshots with consistent SQLite backups,
  manifest and original time bounds. Keep private station data, coordinates,
  logs and configs out of public fixtures and PR artifacts.
- [ ] Measure actual free space, largest concurrent artifacts, staging and
  rollback copies, WAL growth, restoration time and the next publication
  deadline. Reserve space for a full rollback before copying production data.
  Refuse a switch that depends on deleting its only backup.
- [ ] Capture a prior compatible executable, dependency environment, settings,
  launcher and state snapshot. Restore them into an isolated root and exercise
  prediction, verification and one complete evaluation. Record the result.

Keep the [existing runbook](../../docs/launchd/runtime-cutover.md) in force until
its replacement has passed the same drills. In particular, qualify the
deployment's actual evidence identity, precipitation check, attribution,
log locations, missing-mount behaviour and wrapper process ownership.

## B1. Build a reusable comparison harness

Provide one harness that runs a reference and candidate under separate
roots, processes and environments, with the same inputs and clocks. Fix
seeds, thread settings, starting incumbents, policies, event order and
publication responses. Disable production writes, external scheduling
and all real pushes. Tests synthesize upstream SQLite fixtures and use
`httpx2.MockTransport` for provider calls. Keep optional operator replays
over private copies out of CI.

Retain an input manifest, reference and candidate build IDs, normalized
config digests, timing and memory measures, exact output digests, per-view
counts and a structured diff. List the first mismatched case with the
input, expected and observed values and paths to the retained artifacts.
Use separate exit results for mismatch, unsupported historical reconstruction
and an incomplete run. An empty comparison never passes as parity.

### Comparison rules

| Subject | Required comparison |
|---|---|
| Input generation | Byte-identical dataset files and manifest for unchanged inputs and settings. Compare sort order, schema, masks, missingness, bounds and both truth semantics. |
| Exact replay and publication | Byte-for-byte local and public payloads against their own references. Include units, rounding, quantile levels, schema, status, reason, release IDs and visible timestamps. |
| Forecast calculation | Match all case keys, nulls, points, intervals, methods, availability, fallback status, post-processing and attribution. Default to identical serialized results under the pinned environment. |
| Numerical internals | Start with exact equality. If a platform difference is reproducible, predeclare a per-field tolerance, justification and maximum before accepting that pairing. No tolerance may alter output rounding, eligibility, a gate or an approval. |
| Evaluation and caching | Compare full multisets and deterministic order of case keys, labels, truth, predictions, quantiles, overflow flags and eligibility. Map run-specific IDs explicitly. Preserve distinct evaluation identities and original artifact references. |
| Decision and verification | Compare every candidate mask, denominator, threshold, loss, retained or rejected choice, reference, statistical cursor, stage outcome, release context, gate reason and historical cutoff. Compare local, public and station views independently. |
| Operations | Match command semantics, exit classes, warnings, pending outcomes, recovery cooldown, ownership, expected files and log paths. Check both manual and scheduled entry points. |

Permit only enumerated differences such as newly assigned run IDs or
documented diagnostic text. Record the mapping. Do not normalize away a
different build, approval, dataset, receipt, time, method or sample count.
Require an independent fixture for every accepted behaviour change.

### Minimum scenario library

| Fixture family | Replays and assertions |
|---|---|
| Legacy data | Duplicate the 760-row issue, missing digests and build fields, equivalent UTC aliases, conflicting archives, corrupt queue entries, unknown surrogate index, partial and empty directories. Account for every record. |
| Time and leakage | Delayed fetch completion, stale sources, late truth, a corrected prior observation, mixed timestamp precision, spring and autumn local days, lead zero, horizon edge, incomplete rain day, prior effective instant and a receipt just after issuance. |
| Forecast routing | No truth, no approval, cold start, unavailable source, abstaining method, valid and invalid pins, minute persistence under anchored hourly output, station outage, surrogate on and off, forced methods, native and dressed bands and a dry consensus. |
| Decision state | Brier versus MAE disagreement, reference exclusion, sparse daily pooling, missing finite promise, gate below and at minimum sample, current-build veto, unchanged skip, scoped re-election, one failed product, no folds, stale checkpoint and A → B → A. |
| Delivery | Same request retry and deliberate identical republication, same rows with different bytes, A archived then B → A → C queued, hold-last-good, no-history, external payload rounding, missing receipt, rejected push and stale branch evidence. |
| Storage and concurrency | Full disk, permission loss mid-fold, unmounted volume, busy writer, unreadable manifest, changed score after verification, stale output projection, pruning with active readers, two schedulers and a child surviving supervisor termination. |
| C interoperability | Older compatible reader, rejected major version, wrong station, missing factory, missing or mismatched bundle member, delayed dispatch, lost acknowledgement, missing event range, stale checkpoint after restore and Lab offline. |

Seed these from the existing history, approval, attribution, rainfall,
selection, skip, source closure, launch, retention and public-verification
tests. Keep the incidents from [#188](https://github.com/hbmartin/grounded-weather-forecast/pull/188),
[#193](https://github.com/hbmartin/grounded-weather-forecast/pull/193),
[#220](https://github.com/hbmartin/grounded-weather-forecast/pull/220),
[#249](https://github.com/hbmartin/grounded-weather-forecast/pull/249)
and [#253](https://github.com/hbmartin/grounded-weather-forecast/pull/253)
as named behavioural tests after implementation details disappear.

## Failure injection and recovery

Create a small in-memory reference model of issue revisions, attempts,
approved plans, destination heads and acknowledgements. Use Hypothesis
stateful tests to generate interleaved operations. Generate a new issue,
repeat an old request, correct one issue, deliver, interrupt, restart,
recover, hold, restore, promote, expire a reader and import receipts.
Compare the durable state with the reference after each transition. Save
minimal failing sequences as fixtures.

Also run real disposable processes against a temporary filesystem and
SQLite. Terminate immediately before and after each boundary below. A
raised exception alone does not exercise process death. On the actual
deployment volume use an isolated copy for storage and remount drills.

| Interruption | Invariant on recovery |
|---|---|
| Prepare commit, file flush, rename, local confirmation | No uncommitted head. No older intent overwrites a newer result. Ambiguous effects remain explicit. |
| Public dispatch, return, receipt archive and acknowledgement | No blind double push. Delivered bytes require independent evidence. A missed confirmation can be reconciled. |
| Export creation, manifest switch and cursor advance | Projection is old or complete. Deleting a projection and rebuilding never triggers delivery. |
| Fold staging, installation, registration and product finalization | Only verified complete work can be reused. Incomplete products cannot promote. |
| Checkpoint, election and approval commit | One valid transition or the previous state. No duplicated bet or approval. Completed score evidence survives. |
| Bundle copy, verification, switch and Runtime restart | Old or new complete generation, exact preceding activation retained, no mixed members. |
| Feed write, Lab import, acknowledgement and restore | Gaps block completeness, duplicates give the same result and divergent histories are fenced. |
| Backup, schema migration and pruning | Previous supported recovery set remains usable. Missing proof prevents deletion. |

## Release gates

The time windows and performance thresholds below are **proposed defaults**
for planning. Record the adopted numbers and baseline measurements at B0.
Keep correctness gates even if machine resources change.

| Gate | Minimum pass evidence |
|---|---|
| B1 harness | Two identical baseline replays plus negative controls for wrong source kind, changed row, future receipt, wrong approval, duplicate event and missing case |
| B3 shadow | Seven consecutive days covering all scheduled job types and at least one successful maintenance cycle. Every production issue reconciled. No second real push. Exercise rare cases with fixtures. |
| B4 journal | Zero unexplained document, eligibility or attribution differences. Restore, restart, reader, backlog and projection-rebuild drills pass. Observe at least one further maintenance cycle after switch. |
| B5–B7 science | Every retained approval transition and all synthetic scenarios agree. Replay a representative 30-day interval and separate outage, storm and clock-change cases where inputs exist. List every excluded issue and why. |
| B8 reuse | Unchanged verified work requires zero repeated fits. New, corrected and interrupted workloads agree with clean runs. Verify reuse with actual invocation counters. |
| B9 monolith | Seven consecutive days after the last behavioural switch, two complete maintenance cycles and an isolated rollback. No unresolved severe issue or unsupported production format. |
| C1–C3 isolation | Each clean installation passes independently. Simulate 14 days of Lab absence including restarts, fresh input generations, delayed receipts, one correction and reconnection. Match a connected control using the same frozen policy. |
| C4–C5 independence | Seven-day parallel comparison on isolated outputs, two complete release/feedback cycles, a real schedule handoff and independent upgrade and rollback drills for each side. |

### Performance and operational evidence

Use the existing backtest memory, selection memory, score reader and fit
diagnostic benchmark scripts as a starting point. Measure on the same
hardware, thread limits and fixed workload. Separate warm and cold caches.
Run at least three repetitions per isolated benchmark. Use the observed
schedule window for percentiles of actual jobs. Report sample counts.

* Track end-to-end prediction and delivery latency, oldest pending intent,
  refresh and projection age, transfer lag, unknown outcomes, last confirmed
  public issue, backup age and active versus approved plan.
* Track fits executed and reused by product, peak RSS, bytes read and
  written, disk headroom, write contention, maximum lock duration, approval
  age, gate denominators and per-stage time. Compare with concurrent
  maintenance as well as an idle machine.
* Propose a maximum 10% increase in prediction p95 and peak evaluation
  memory over the qualified baseline. No missed scheduled delivery due to
  Lab or a migration job. Target at least a twofold improvement for the
  append-only daily evaluation and warm report, measured separately.
  If targets are missed, profile invalidation, materialization and scans
  before adding workers. Correctness takes precedence over speed.
* Define an operator alert for a missing expected cycle, stale activation,
  unknown public outcome, stalled return range, storage refusal and failed
  backup. Include station, affected scope, last successful position and
  next safe step. Distinguish pending truth from missing ingestion.
* Measure realized forecast quality by product, target, lead and valid days.
  Keep thin samples marked and compare paired cases. A week of delivery
  parity cannot demonstrate seasonal calibration or a new method's skill.

## Switching writers

Apply this procedure separately to Runtime history, Lab approvals and each
later application handoff. Never switch both stores and all schedules in
one unobserved step.

1. **Prepare.** Record the reference and candidate, exact root paths,
   active releases, state epochs, final expected sequences, backup location,
   rollback build and owner. Pin the recovery window and latest safe abort
   time before the next scheduled output.
2. **Pause.** Stop the relevant scheduled and manual writers. Check child
   processes and confirm exclusive ownership. Leave the last verified
   forecast and publisher floor in place. Suspend pruning.
3. **Finalize.** Capture and reconcile the last immutable delta, all
   pending external effects, the actual published head, checkpoints and
   acknowledgements. Verify the backup and restoration manifest. Abort
   on any unexplained discrepancy.
4. **Switch.** Fence the old writer by generation, installation and data
   path. Activate the rehearsed executable and store. Run a no-push probe
   and compare status, per-slice attribution, data generation, history and
   effective policy.
5. **Observe.** Enable one real scheduled writer. Check the local result,
   actual publisher receipt, station staging, journal, verification and
   downstream consumers. Verify a second scheduled run, then resume
   maintenance. Resume pruning only after all protection roots reconcile.
6. **Decide.** Continue, hold or roll back. Store the measured evidence and
   unresolved gaps. Re-run the affected gate after a behavioural fix.

### Rollback paths

* **Before first new write** revert the installation pointer after checking
  the old store is unchanged. Re-enable only the old scheduler.
* **After new writes** pause, preserve the new journal and stop further
  delivery attempts. Prefer a compatible previous executable on the current
  schema. Otherwise run an older writer only on an isolated compatible
  copy with an explicit transition inventory. Maintain the public floor.
  Preserve intervening events and import the rollback period as a separate
  source before switching forward again. Never overwrite a newer history with
  the pre-cutover snapshot. If safe reconciliation is impossible, keep the
  last verified output and restore a compatible writer before resuming.
* **Incorrect calculation or approval** suspend activation and revert the
  full qualified plan and matching core. Preserve actual emitted bytes and
  mark affected cohorts. Never remove a real issue to make comparisons pass.
* **Bad cache or report** disable reuse or rebuild projections from verified
  immutable evidence. Do not roll back valid public deliveries.
* **Independent C failure** hold the affected producer. Runtime continues
  on its compatible local policy during a Lab rollback. A Runtime rollback
  preserves export positions and reconciles its last publication before
  any new push. Never roll back the peer's database to match a software tag.

## Retiring old paths

| After | Remove from active execution | Retain until the compatibility window closes |
|---|---|---|
| B4 | Repair-queue writer, timestamp-based supersession, per-append rewrite of history, competing local output writers | Read-only legacy decoder, original files, tested isolated rollback tools and behavioural fixtures |
| B5 | Directory scans as approval authority, mutable skip hints as evidence, independent run-ledger writers | Import, comparison and export adapters, original receipts and legacy visibility fixtures |
| B6 | Decision logic in dashboards, report-driven statistical mutations, repeated live-gate interpretations | Decision snapshots, historical labels and independent reference tests |
| B7 | Duplicate product construction, time and filesystem lookups inside calculation, live score scans in numerical helpers | Reference replay corpus, per-issue provenance and qualified prior build |
| B8–B9 | Temporary dual readers and feature switches, obsolete storage probes specific to removed paths | Volume guards, recovery tooling and uncached reference execution |
| C5 | In-process Lab access from Runtime, shared installation assumptions and obsolete scheduler paths | Supported protocol adapters, compatibility launcher, prior wheels and activation records |

Before removal, search product code, documentation, scripts, plists,
dashboard readers, benchmarks and operational tooling for remaining consumers.
Require a clean recovery rehearsal without the retired path. Do not remove
unrelated shadow experiments or their historical evidence as collateral work.

### Documentation and CI for each change

Follow the repository's `CONTRIBUTING.md`, including its Semgrep rules,
both type checkers, packaging and dependency gates, complexity ceiling,
coverage floor and strict documentation build. Keep SDK and CLI tests running
through the installed entry points as well as the source tree. Update the
lock and test optional groups when package dependencies change.

Maintain README command rows and the full [CLI contract](../../docs/reference/cli.md),
[configuration reference](../../docs/reference/configuration.md), [forecast wire
format](../../docs/reference/forecast-json.md), [output inventory](../../docs/reference/outputs.md),
[scheduling](../../docs/scheduling.md), [dashboard](../../docs/dashboard.md), architecture,
deployment runbooks and release notes in the same change as each switch.
Document any actual method changes with implementation location, constants
and bibliography under methods. Keep theoretical motivation in the theory
guide. Update invariant checks when a protected implementation moves.

## Decision record

Complete this record for each gate. Keep private evidence in the operator's
archive and publish only sanitized results.

| Field | Required entry |
|---|---|
| Scope | Milestone, exact candidate and reference revisions, owner, station and environment IDs |
| Authority | Writer before and after, active plan, database generations, transfer positions, protected artifacts |
| Test evidence | Fixture manifest, completed scenarios, coverage, CI links, comparison counts and first difference |
| Operational evidence | Observation window, last confirmed issue, unresolved effects, latency, resources, recovery duration and headroom |
| Exceptions | Each intentional change, rationale, affected clients, disposition and expiry date |
| Recovery | Restore-tested snapshot, executable and schema pair, latest safe abort point and roll-forward reconciliation |
| Decision | Continue, hold or revert, approver, timestamp, next owner and removal deadline |

The programme is complete when Runtime can keep producing attributable
forecasts while Lab is unavailable, Lab can reproduce decisions from returned
evidence, and either application can be upgraded or recovered without
rewriting the other's history.
