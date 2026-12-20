# Option B rehearsal stores and scoped elections

## Status

Accepted for isolated rehearsal adapters (B2–B9). Production writers,
schedules, and release pointers remain unchanged and `release` stays `hold`
until the cutover gates in
[Option B qualification and release review](../qualification.md#evidence-and-outstanding-decisions)
pass.

## Context

[ADR 0008](0008-qualify-before-replacing-writers.md) established the B0
baseline snapshot, the B1 offline comparator, and the direction for separate
Runtime and Lab stores. During the B2–B9 rehearsal build, three concrete
implementation choices diverged from the earlier design sketch preserved in
`notes/refactor/`:

1. **Store schema.** Building and maintaining ten normalized relational tables
   with a multi-version migration runner before the operational workflows had
   been exercised would lock in table layouts prematurely.
2. **Election scoping under `seq_mcs`.** The Lab maintains per-product
   checkpoint streams for auditing `seq_mcs` wealth progression, yet empirical
   review ([review assessment (2026-12-16)](../research/review-assessment-2026-12-16.md#seq_mcs-is-anti-conservative))
   confirmed that `seq_mcs` accumulates wealth on serially correlated loss
   differences, making `mcs` the default promotion rule. Re-reading persisted
   wealth across promotions also conflates past decisions with a scoped
   re-election.
3. **Locking and crash-recovery boundaries.** Rehearsal runs exercise
   `dataset.lock` alongside SQLite journal locks and must remain immune to
   lock-order inversion, restored-Lab split-brain activations, and partial
   directory replacement.

## Decisions

### 1. Append-only hash-chained v1 rehearsal stores

The B2–B9 rehearsal adapters use a single v1 SQLite schema (`schema = 1`) for
both Runtime and Lab:

* Each store records an append-only `facts` log chained by SHA-256 over the
  canonical JSON payload and prior event digest, indexed by stream `heads` and
  fenced by a strictly monotonic `generation > 0`.
* Bulk artifacts (datasets, fold partitions, published score Parquets,
  receipts, and Runtime calibration directories) live outside SQLite as
  content-addressed immutable files under `objects/` and `calibration/`,
  verified by digest and size before use.
* Legacy B0 directories are sealed in place by `legacy_inventory` metadata
  rather than mutating or bulk-importing historical rows.
* Schema v1 is explicitly a rehearsal format. Production cutover still
  requires addressing the remaining scale bottlenecks tracked in
  [qualification](../qualification.md#evidence-and-outstanding-decisions)
  (O(N) full-stream projection rebuilds, per-activation full score Parquet
  copies, and unbounded Lab retention).

### 2. Scoped Lab elections (`scoped=True`) without persisted `seq_mcs` reads

* `lab_decisions.promote()` and `scripts/option_b.py decision` always run
  scoped elections (`scoped=True`): they evaluate the explicit retained
  evaluation IDs for the decision from the pinned dataset generation, score
  receipts, station cohorts, and approval prefix, using fresh in-memory state
  when `seq_mcs` is configured rather than reading or advancing persisted
  `wealth/{product}` checkpoints. See
  [Lab checkpoints and scoped elections](../methods/model-selection.md#lab-checkpoints-and-scoped-elections).
* `lab_decisions.advance()` updates the Lab's audit checkpoint stream
  separately after a decision commits, using compact score loading and
  deterministic sorted quality rows.
* Standalone callers of `lab_decisions.decide(..., scoped=False, checkpoints=...)`
  may still supply explicit product checkpoints for offline `seq_mcs`
  experiments; `serve/selection.py` validates checkpoint presence,
  `config_fingerprint`, and `code_identity` before detaching per-product state.

### 3. Global lock order, lineage fencing, and single-pass managed issuance

* **Lock order:** `dataset.lock` is always acquired and released *outside*
  `runtime.lock()` and `lab.lock()`. Managed serving (`delivery.managed()`)
  snapshots the live dataset before taking the Runtime lock, and Lab
  evaluation/handoff (`journal_pipeline.py`) never holds `dataset.lock` across
  SQLite registration, handoff, or recovery (`--resume-handoff`).
* **Approval lineage fencing:** Each Runtime activation records the Lab
  `approval_lineage` digest chain and verifies that the previously active
  approval and its lineage remain present in Lab, preventing a restored or
  divergent Lab from silently superseding Runtime's active plan. Activation
  clocks must advance monotonically in UTC.
* **Single-pass managed issuance:** `policy_inputs.issue_current()` resolves
  compatible Runtime activations, verifies multi-release calibration digests
  with `available_at >= installed_at`, and freezes queried calibration pools in
  the same fit pass that produces the candidate forecast, avoiding duplicate
  model fitting. Calibration integrity and mixed-provenance faults fail closed
  rather than silently disabling calibration. Only this managed and replayed
  calibration (frozen pools, or a context collecting receipts) fails closed
  and scans each score file's `source_kind`. Ordinary `predict` and `publish`
  keep falling back to bare points and skip that scan.
* **Managed build identity:** Managed emissions record
  `managed_serving_identity()`, the closure of the production serving roots
  plus `policy_inputs`. Production `serving_identity()` excludes
  `policy_inputs`, the journal and the Lab catalog. Rehearsal edits therefore
  never rotate the production `serving_build` that the live gate's
  current-build cohort filters on. A document that production serving made
  keeps its production build when it is delivered through a Runtime.

## Consequences

* Rehearsal stores are self-verifying, crash-resumable, and safe to inspect
  alongside the live installation while keeping `release: hold`.
* `option_b.py decision` and `report --lab-journal` stay purely read-only and
  reproducible under the pinned lock and Polars version without depending on
  mutable e-process wealth files.
* Before authorizing any production writer switch, a subsequent ADR must
  record the production retention/pruning policy, incremental projection or
  relational indexing decision, compact calibration snapshots, and passing
  seven-day shadow and timed rollback evidence.
