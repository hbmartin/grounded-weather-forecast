> **Historical design note (pre-implementation, 2026-12-19).** Preserved outside `docs/` so it is excluded from the Zensical documentation site. See [Option B qualification and release review](../../docs/qualification.md) and [ADR 0009](../../docs/adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for what was actually implemented and the recorded deviations.

# Publication and storage

[Delivery sequence](index.md) · Proposed design for B2–B5 and B9

The test for this design is an interrupted publication. Given an issue,
an operator should be able to identify the candidate, exact local bytes,
any confirmed public bytes, the responsible build and the next safe action.
Where the evidence ends, the answer must say what remains unknown.

## Storage ownership

Use the standard Python SQLite driver behind typed repositories. Place both
stores under the configured persistent volume, outside any versioned application
installation. Resolve paths once per operation. A missing volume, unexpected
database identity or newer writer schema stops that writer before it creates
an empty substitute. Upstream SQLite databases remain read-only.

| Owner | Authoritative records | Rebuildable outputs |
|---|---|---|
| Runtime | Exact forecast documents, intentions, emissions, holds, delivery events, verified public payloads, local activation history, input snapshot references, Runtime runs and export cursors | Forecast output mirror, history Parquet, archive aliases, surrogate index, last-attempt summaries, local health and release pointers |
| Lab | Dataset and evaluation manifests, artifact catalog, evidence imports, verified quality samples, statistical checkpoints, decisions, releases, approvals, Lab runs and export cursors | Skip hints, analytical summaries, dashboards, comparison tables, release listings, operator reports |
| Bulk storage | Immutable dataset generations, truth, provider and neighbour records, score partitions, retained recovery snapshots and bundle objects under their owner's root | Temporary staging, indexes, caches and disposable comparison workspaces |

Do not treat unique source captures, past quality samples or a published
payload as reproducible from a current dataset. Keep the original evidence.
Keep files used by external readers at their documented paths during the
transition. Each projection carries a schema version, owner, source position
and generation fingerprint in its manifest. Readers requiring freshness check
the manifest or query the owner.

### Database operating rules

* Store a stable database identifier, station identifier, schema generation,
  migration history and writer generation. Require foreign keys on each
  connection. Use explicit transactions, unique constraints, checked enums
  and UTC instants with consistent precision. Keep the exact source timestamp
  spelling inside original payloads.
* Start with short write transactions, bounded busy waits and full durability.
  Qualify WAL, synchronous settings and filesystem flush behaviour on the
  intended local volume before enabling them. Exercise the actual mount,
  concurrent readers, abrupt termination and remount. Use a qualified rollback
  journal configuration if WAL is unsuitable. Never place a live database in
  a transport directory.
* Acquire the process-level job lock before selecting a writer generation.
  Serialize delivery for a station and destination across the external call.
  Recheck active generation and expected head in each committing transaction.
  Never hold a SQLite transaction open across network, filesystem export,
  training, verification or rendering. Use a bounded snapshot for long readers.
* Allocate monotone event sequences inside the owner's write transaction.
  Make committed facts immutable. Update indexes, current heads and work
  claims in the same transaction as the fact they reflect. Correct a fact by
  appending a linked correction with reason and actor. A mutable cache can
  always be discarded.
* Separate lock contention, invalid input, insufficient space, unsupported
  format, permission loss and corruption in typed errors. Keep the CLI exit
  classes in the [reference](../../docs/reference/cli.md). Capture start and finish
  independently for each run and child stage. When storage cannot record an
  outcome, write an actionable diagnostic to the existing job log.
* Use an online SQLite backup or a stopped, checkpointed copy. Verify the
  restored database, foreign keys, station, event positions and referenced
  artifact digests before resuming. Copying a live main file alone is unsafe.
  Apply numbered migrations on a verified copy first. Prefer additive
  changes, a reader transition and later removal. Refuse an unknown newer
  format for writing.

## Logical Runtime schema

Names below define the responsibilities and required constraints for the
first migration. Keep full canonical payloads alongside indexed fields.

| Relation | Key and required fields | Integrity rule |
|---|---|---|
| `issue` | ID, station, UTC issue instant, original spelling | Unique station and instant. Normalize equivalent offsets. Keep local date and timezone for daily targets. |
| `document` | Full byte digest, exact bytes, length, wire schema, issue ID, payload kind | Immutable. Compare length and bytes before accepting a duplicate. Local and transformed public payloads are distinct. |
| `revision` | Issue, ordinal, document digest, semantic row fingerprint, original build, dataset, observation source, provenance grade | Unique issue and ordinal. New exact content can share row semantics. Historic unknown attributes stay null. |
| `revision_slice` | Revision, product, variable, bucket or row override, selected and applied methods, release and evaluation references, reasons | Preserve per-row fallbacks and transformed bands. No fabricated release for an unapproved row. |
| `attempt` | Stable request ID, station, destination, mode, candidate, chosen revision, expected prior head, activation ID, writer generation | Unique request token. Reject reuse with different intent. Keep the original choice and the actual serving build separately. |
| `event` | Sequence, ID, request ID, effect, outcome, recorded time, observation time, evidence reference, optional superseded event | Unique event and transition key. Validate predecessor, destination and generation. Index request, issue and destination by sequence. |
| `head` | Station, destination, event ID, sequence, revision | Advance only for a confirmed local replacement or independently confirmed public publication. Preserve per-issue lookup separately from current output. |
| `receipt` | Publisher, destination, remote commit or receipt ID, public digest, published time, linked attempt when proven, exact receipt | Unique publisher, destination and external identity. A conflicting duplicate becomes an investigation. An unlinked historical receipt can verify public intervals. |
| `activation` | Sequence, bundle or plan ID, approval event, previous activation, actual activation time, reason | Append activation or rollback. Make the active pointer and retained references consistent with that event. |
| `run`, `transfer`, `import_item` | Stable owner-specific IDs, parent, work key, start, terminal event, cursor or source fingerprint as applicable | Track interrupted work, import provenance and acknowledged ranges. Never reuse a run ID for a retry. |

Keep exact payloads in the Runtime store initially. The baseline archive is
about 1.08 GB before indexes or backups. Measure growth, write latency,
backup time and storage headroom using a representative copy. If bulk
payloads later move to immutable files, use the same publication protocol as
score partitions and keep the reference and receipt transactionally linked.

### Identity examples

| Operation | Durable effect | Scoring consequence |
|---|---|---|
| Request X retries A | Return X's recorded result, or resume a proven incomplete effect | No extra case |
| New request Y emits the exact A again | Distinct attempt and delivery, same immutable revision | No new prediction and no reassignment of its original build |
| New text has identical forecast rows | Store its exact digest and link the shared row identity | Preserve exact attribution separately. Identical rows count once under the defined view. |
| A, B, then A again for one issue | Three emissions, two documents, head points to the last A event | Station view uses A's complete revision. Audit retains B. |
| Candidate C is held behind ready A | Record C and a hold referencing A | No claim that C was emitted or publicly delivered |
| Historical replay reads A | Return A without a new managed emission | No new evidence for the current build |

The request ID is assigned once by the invoking coordinator before its first
attempt and reused across retries of that operation. A subsequent scheduled
invocation gets its own ID. The document digest never stands in for a delivery
ID. A revision identifies content. Its emission identifies the occasion.

## Publication protocol

Bring `cli._cmd_predict`, `cli._cmd_publish`, `serve/publish.py` and
`docs/launchd/hourly-predict-publish.py` behind the same coordinator.
Today the hourly wrapper runs `predict` and an external Open Sun publisher.
Replacing only the CLI's `publish` path would miss the scheduled writer.

1. **Generate.** Pin input snapshot, effective policy, deployment, station
   and clock. Produce exact candidate bytes in memory. Reject invalid values
   or incompatible schema. Retain the current `predict` versus `publish`
   behaviour. For `publish`, preserve the matching ready document hold
   within six hours, clock-skew bound, matching location, schema and timezone.
   The external publisher may also choose a held document. Capture its actual
   source independently.
2. **Prepare.** Under the destination lock, reconcile earlier unresolved
   work and check the current activation. In one short transaction persist
   the request, candidate, chosen revision, previous head and intended
   effects. A hold ends the local replacement path. Make the next eligible
   work visible by the same commit.
3. **Emit locally.** Write the exact chosen bytes to a staged file beside
   the resolved destination, flush, atomically replace and verify the installed
   bytes. Preserve supported symlink behaviour. Record local success and
   advance the local head together. For stdout, record stream-write success
   only. It cannot prove downstream receipt.
4. **Publish externally if requested.** Persist intent for the selected
   source, station staging inventory and destination before dispatch.
   Pin the bytes the wrapper passes to the publisher. Preserve combined
   forecast and station publishing, hold behaviour and the existing
   publishing floor. Capture the returned document, commit and exact receipt.
   Record public success independently of local success. A successful call
   without verifiable payload evidence remains unverified for public scoring.
5. **Project.** Consumers advance from a committed event position. Generate
   history Parquet, compatibility archives, active release references,
   operational diagnostics and return-feed batches independently. Stage
   immutable output and publish the manifest last. A failed projection has
   an observable lag and a replay cursor. Retry it without invoking delivery.
6. **Complete.** Return separate outcomes for generation, local output,
   external delivery, bookkeeping and recovery scheduling. Preserve existing
   operator warnings and exit contracts unless the approved pre-intent
   behaviour change applies. Schedule recovery once per existing cooldown
   signature. Never run a backtest inside the delivery lock.

Keep `predict --no-history`, forced experiments and offline reconstruction
explicit. A no-history operation has no evidence side effects. Preserve any
documented local output and active-reference protection separately. Prohibit a
managed wrapper from treating an experimental or replay output as fresh managed
evidence. Characterize every CLI mode in B1 before unifying the writers.

### Restart decisions

| Last proven fact | Observation on restart | Required action |
|---|---|---|
| No committed intent | Storage refused preparation | Keep last output, signal failure and retry on the normal schedule. Never announce a new issue. |
| Prepared, no dispatch | Active generation and prior head still match | Resume exactly that intent. Retire it if a later confirmed head supersedes it. |
| Local replace started | Installed bytes differ from known prior and match intended result under exclusive writer ownership | Confirm the installed content and record recovery evidence. Never infer the precise visibility time. |
| Local replace started | Same bytes before and after, unreadable target, or evidence of another writer | Record uncertainty about execution. Do not mint another case or overwrite a newer head. Reconcile content separately. |
| Local confirmation persisted | Export or pointer failed | Rebuild that projection. Keep delivery success. |
| External dispatch started | Receipt missing after timeout or process death | Look for an authoritative receipt or verified push evidence first. Hold blind retries. Permit idempotent retry only with a publisher guarantee for the same key. |
| External confirmation persisted | Duplicate response or receipt import | Return the recorded result. Conflicting payloads stop that import. |
| Unknown earlier delivery | A later scheduled issue is eligible | Fence the earlier attempt from writing over it. Allow the new issue under the publishing floor once exclusive ownership is proven. Preserve the gap for investigation. |

The scheduler must detect and stop an orphaned publisher before allowing
another process to take over. A lease expiring cannot prove the child stopped.
The database protects internal state. External ordering also requires the
existing job supervision and a publisher that respects the destination floor.
When proof is absent, expose the issue, request, last evidence, possible
actions and affected views. Operator resolution appends evidence and a reason.
Never require direct edits to queue JSON or SQLite rows.

## Evidence views

Serve each view from one committed snapshot and include its event position.
Keep eligibility and row selection in a shared, tested library. A consumer
chooses a named view explicitly.

| View | Source and inclusion | Consumers |
|---|---|---|
| Exact replay | Selected archived document of the requested issue, original bytes preserved. Give a separate explicit way to address an earlier revision. | Historical prediction, audit and reproduction |
| Local analytical history | Distinct forecast rows across locally emitted revisions. Preserve current legacy semantics normalization, equality fields and newest-copy rule. | Local verification, local interval report and analytical charts |
| Station gate | One complete corroborated revision per issue at the cutoff. Exclude surrogate issues, unconfirmed revisions, conflicts and unknown station provenance. Preserve the original build or a null legacy build. | Promotion and the live divergence verdict |
| Confirmed public | Validated publisher payloads only. Preserve the existing per-issue publication ordering, invalid-record fallback, supported variables, units and rounding. | Public interval verification and public delivery diagnostics |
| Audit | All attempts, outcomes, corrections, exclusions, imported evidence and gaps | Attribution, repair, retention and support |

Parity is measured per view. The local and public counts may legitimately
differ. Shadows, rejected candidates and unknown receipts must never earn
production credit. A legacy issue whose station provenance is provable but
whose build is unknown may retain its existing pooled eligibility. It cannot
earn current-build credit.

## Legacy migration

1. Inventory files using the actual configured project and runtime roots.
   Record stable relative names, sizes, contents' digests, formats, source
   build if recorded, missing members and read errors. Include output,
   active pointer, publication floor, receipts, station staging, archives,
   history, surrogate index, repair entries and notes. Preserve original
   timestamps for the legacy reader. They have no role in new event ordering.
2. Rehearse from a quiescent copy. Use the matching version of the existing
   [cutover procedure](../../docs/launchd/runtime-cutover.md) for any pending repairs.
   Never let a newer importer silently complete or drop old work. Preserve
   the originals, capture original outcomes and isolate ambiguous records.
3. Normalize issue instants, validate documents and classify equivalent
   aliases, conflicting bytes, rows without archives, archives without rows,
   exact repeats, unknown builds and surrogate exclusions. Keep legacy
   row-only evidence in a dedicated read adapter. Never synthesize missing
   JSON from rows or credit a rebuilding process with serving them.
4. Import under a unique source set, member digest and record locator.
   Checkpoint bounded batches. A repeated import of the same snapshot is a
   no-op. A changed source requires a new inventory and an explicit delta.
   Keep import sequence and known historical order distinct. Never invent
   an original sequence for an unordered legacy group.
5. Reconcile counts **and** per-issue fingerprints for each view, active
   references, attribution results, quality cohorts and public receipts.
   Every source member must be linked, duplicated, intentionally excluded
   or quarantined with a recorded reason. Unresolved differences affecting
   serving, eligibility or retention block the switch.
6. During shadow capture the old writer alone is authoritative. At handoff,
   pause all writers, settle in-flight publisher processes and capture the
   final delta from a consistent copy. Recheck heads, floor, counts and
   digests, take a restore-tested backup and fence the old root before
   enabling the new writer. See [cutover](qualification.md#switching-writers).

## Lab catalog and artifact lifetime

Use separate keys for dataset generation, evaluation run, reusable work,
immutable score payload, decision, release content and approval event.
Store exact historical manifests and receipts alongside indexed fields.
Carry each selection's own evidence link. Import legacy approvals in their
existing ordering and retain their clock rules.

* Write bulk artifacts to private staging. Close, flush, validate schema,
  sort, counts and digest, then install under an immutable name. Commit
  the catalog reference only after installation. A crash before registration
  leaves an orphan. A missing referenced file makes its manifest unusable.
* Keep leases for readers and staging writers. Retention starts at active
  and rollback plans, approvals needed for reconstruction, recent emitted
  and public references, outstanding transfers, unresolved imports,
  evaluation receipts, calibration inputs, pinned experiments and backups.
  Follow references to manifests, scores and data. An unreadable root
  suspends deletion in its scope.
* Plan pruning from a recorded snapshot. Before removal recheck new
  references, reader leases and generation under the owning writer's lock.
  Mark candidates, quarantine, wait through the declared recovery interval,
  then delete and record the outcome. Never reclaim by age alone or while a
  consumer's acknowledgement is missing.
* Test restoration from backup plus retained exports. Check that restored
  event positions cannot be mistaken for a continuation of a later history.
  Establish a new transfer epoch when necessary and reconcile using the
  [exchange protocol](split.md#returning-evidence).
