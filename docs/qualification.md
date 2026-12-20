# Option B qualification and release review

**B0 freezes the deployed evidence. B1 measures changes between committed
revisions.** A successful comparison on generated data says nothing about
whether the current reader can safely replace an older writer on a live
installation. Keep the two results separate. See
[ADR 0008](adr/0008-qualify-before-replacing-writers.md) for the B0/B1
qualification boundary,
[ADR 0009](adr/0009-option-b-rehearsal-stores-and-scoped-elections.md) for the
B2–B9 isolated rehearsal schema and scoped election rules, and
[CLI reference](reference/cli.md#offline-qualification-tools)
for arguments, scope and failure modes.

## B0 record for 19 December 2026

The station maintainer owns the snapshot, source inventory, eventual
migration and rollback decision. The same maintainer can act as scientific
reviewer and release owner. Record the reviewer and an explicit decision
for any change of winner, output, evidence or availability before enabling
a writer. No operator approval or installation change is implied here.

| Role | Pinned revision | What was exercised |
|---|---|---|
| Deployed checkout, private tag `b0-deployed-20261219` | `bf1547e5b4544d44466df3659333a3ef2945612f` | Restored private data and archived local output using the corresponding source |
| Development reader, private tag `b0-reader-20261219` | `564354e0476b3d932f142ac77b0aa9cf9cf3d596` | Latest main at worktree creation. B1 self-comparisons and production of current-format fixture histories |
| Negative control | `0675f68` | Prior main with a different serving identity |
| Future store target | Unassigned | No migration, import, schema bump or dual writer in B0 or B1 |

The tags live in an ignored private bare archive. The full IDs above can
be used in a development clone with those objects. The branch, the
deployed revision and a historical row's writer are three different
identities. A checkout hash cannot establish the original writer of a
legacy row.

### What was preserved

The retained private snapshot covers 4,795 files totaling 9,765,964,036 bytes.
Capture ran from 18:57:01 to 18:57:48 UTC. Local history runs from
16 July 23:57 to 19 December 17:45 UTC in 2026. There were 2,519 stored
issue documents, 39 approval events, 42 files under scores including
staged material and receipts, 1,353 observability records and six publisher
files. No history repair directory or configured public receipt archive
was present. Treat a
staged score as uncommitted until verified. A missing directory cannot
prove that no past repairs were attempted.

| Evidence | Writer and readers | Supported interpretation in this phase |
|---|---|---|
| Two upstream SQLite sources | Station collector and provider collector feed dataset building and prediction | One consistent backup per database with a quick check. No global instant across the pair. Retain source time bounds and the separate station receiver sidecars. |
| Truth, matrices, ensemble data and manifest | Dataset build and ingestion feed scoring and serving | Preserve live and synthetic generations separately. Check manifest membership, per-file bytes, both truth semantics, coverage and cutoffs. Never fill missing truth. |
| Scores, receipts, ledgers and statistical state | Backtest, maintenance, reporting and retention | Preserve partitions, approvals, per-slice evidence, quality records, operational runs and cursors. Compare live rows in B1. A missing legacy receipt remains unknown. |
| Local schema 6 forecast, legacy 14-column history, issue archive and surrogate index | Installed prediction path writes local output. Verification, election and reports consume it. | Deployed restore only. These rows lack revision, serving build and document digest. Preserve duplicates. Do not invent provenance, collapse the input or count repeated rows as additional verification cases. |
| Current history, corrections and attribution | Current history writer, station reader and attribution report | Exercise current revision, build and document digest on generated data. Repeated content can reuse an earlier revision. Unsupported intermediate formats need separate examples and a migration decision. |
| Approval events, release objects and active pointer | Backtest authorizes selections. The serving CLI records what actually became visible. | Check selected release references independently of the pointer. The restore drill covers the multi-ID pointer format with at least one release. A legacy single-ID pointer needs its own drill. |
| Publication floor, held forecast, station staging and public receipts | External Open Sun publisher and receipt importer feed public verification | Preserve the floor and staged files. B1 reads mock receipt version 1 with public payload version 2. No delivery can be inferred from a local output or an upload attempt. |

The installed daily maintenance job was scheduled at 06:30 local time,
ensemble ingestion every six hours, prediction at minute 45 and served
verification at minute 20. The hourly wrapper calls prediction and then
the external publisher. Weekly maintenance was disabled. No separate
grounded neighbour job was identified. These are observations of installed
job files, not proof that each scheduled job completed. Manual `predict`,
`publish`, `maintain`, `backtest`, recovery, ingestion, receipt import
and pruning can also write. Recheck the launchers, schedule overrides,
collectors, manual writers and consumers before a switch. Reports and
the dashboard read derived views. Keep existing
[retention rules](reference/outputs.md) intact, including score protection
by references, and keep the private baseline out of pruning.

### Rehearsal and capacity

* The deployed checkout and both comparison revisions shared a dependency
  lock. The drill used CPython 3.13.15 on macOS arm64, ten logical CPUs,
  system zone data 2026f.1.0, Polars 1.42.1, PyArrow 26.0.0, NumPy 2.5.1,
  SciPy 1.18.0, LightGBM 4.7.0 and scoringrules 0.11.0. The local scheduler
  uses Pacific time. The maintenance, prediction and verification definitions
  set `POLARS_MAX_THREADS=2`. The replay fixes its numerical thread controls
  at one and runs in UTC.
* The local target was a regular file on the configured external volume.
  The destination had 667,735,588,864 free bytes before capture. The largest
  single score file was 965,655,875 bytes. A staged score alone used
  879,574,114 bytes. Both upstream WAL files measured zero bytes in a
  separate observation. A point measurement gives no upper bound on growth.
  Reserve additional space for active generations, WAL growth, staging,
  backups and simultaneous readers. Do not use the only rollback copy as
  scratch space.
* The repeatable restore verified all member hashes and both SQLite copies.
  It checked the active references and returned the archived forecast
  byte-for-byte, matched 75,128 hourly history rows and produced 10,941
  hourly temperature scores in a seven-day equal-weight holdout. It took
  75.88 seconds in that run. This is a narrow archive and evaluation drill.
  It does not establish a fresh refit of the deployed winners, public
  verification, launcher recovery or the duration of an all-product rebuild.
* An ignored operator supplement records launcher hashes, selected launcher
  copies, receiver sidecars and the installation inventory separately from
  the data snapshot. The snapshot stores a config digest. Retain the exact
  settings privately through the operator's existing config backup. A changed
  config fails the restore. The tools do not install jobs or copy secrets
  into the repository.

## B1 comparison procedure

From a development worktree with the locked development environment, use
fresh destinations for each run. B1 needs no station paths. Keep these
results under the ignored `.qualification/` directory. A clean documentation
build clears the project's `.cache/` directory.

```sh
mkdir -p -m 700 .qualification
uv run --frozen python scripts/qualify_baseline.py --reference 564354e --candidate 564354e --output .qualification/self-a
uv run --frozen python scripts/qualify_baseline.py --reference 564354e --candidate 564354e --output .qualification/self-b
uv run --frozen python scripts/qualify_baseline.py --reference 564354e --candidate HEAD --output .qualification/candidate
```

1. Read each `comparison.json`. Check the resolved commits, interpreter,
   package versions, worker and fixture hashes, lock, input hashes and
   nonzero row counts. Compare all four self-run facts digests across
   the two reports before interpreting a candidate.
2. Inspect the first differing path per section. Open each side's
   `facts.json`, raw files and logs to locate the case. Treat missing
   rows, extra rows, different order, types, timestamps, changes in a
   digest, or changed approval and release IDs as differences. The only
   path mapping is the active output path, checked against each run's
   own absolute target before reducing it to `forecast.json`.
3. Keep build changes visible even where predictions agree. Explain each
   change in terms of the actual import closure or an independently
   reviewed behaviour change. Add a fixture before accepting that change.
   Never update the reference solely to make the comparison pass.

The generated case uses 15 days of SQLite-shaped station and provider
inputs, a fixed clock, empty starting state and five hourly temperature
methods. The fixture represents the **live source kind** using invented
observations. It never pools live and backfilled rows. It exercises
dataset generation, backtest, approval, automatic routing, local
publication, identical retry, hold-last-good, mock public delivery and
a separate A → B → A → C same-issue correction sequence.

Two independent self-comparisons on the pinned reader produced the same
facts digest across all four replays, 1,380 scores, 97 local rows and
97 station rows per replay. Comparing `0675f68` to `564354e` changed
the build, local and station build fields and attribution. The forecast
bytes stayed equal. This is the kind of change that output-only testing
would miss. The focused tests also plant changes in bytes, method,
bands, chronology, predictions and provenance.

## Before extending the scope

* Keep the [cutover runbook](launchd/runtime-cutover.md) authoritative.
  Check job ownership, the required mount, missing-mount behaviour, exact
  executable and settings, logs and publisher state again on the day.
  Confirm actual WAL growth under load and time to the next scheduled
  publication. A verified private copy on the same volume still needs
  independent disaster recovery protection.
* Before accepting legacy import, inventory intermediate writers and
  prove how every record is accounted for. Include the 760 duplicated
  slots, UTC aliases, unknown surrogate status, conflicting archives,
  partial directories and corrupt repair entries. Keep unresolved rows
  available for inspection.
* Add differential fixtures before changing each further path. Cover
  late truth and DST, precipitation and daily/minutely decisions, pins
  and outages, incumbent retention, cache reuse and skipped elections,
  queued repairs, rejected publishes, missing receipts, scheduler
  contention and interruptions. Exercise the real publisher separately
  on an offline target. The current double models the temperature view.
* Keep staging, logs and private copies out of public artifacts. Preserve
  the last verified baseline until a replacement has passed the same
  drill. Removing the development worktree also removes its ignored
  evidence. Move any evidence that needs longer retention first.

## Release review

**Keep the existing writer active.** These adapters support isolated review.
They do not install a scheduler, start a publisher, change a release pointer
or authorize a cutover. A passing
[offline rehearsal](reference/cli.md#rehearse-recovery-and-policy-replay)
still reports `release` as `hold`.

### What to inspect in order

1. **B2.** Use [the offline operator](reference/cli.md#operate-isolated-option-b-stores)
   to create separate Runtime and Lab databases. Run `inventory` against the
   unmodified B0 copy. Record the source digest, member and row counts, distinct
   slots, station count and findings. Repeat with the same inputs and check
   the seal and journal position. A seal accounts for the scan. It grants no
   eligibility. Resolve unknown surrogate indexes, quarantined members,
   conflicting archives and pending repairs before trusting any migration.
2. **B3.** Compare `delivery_views.views(store, shadow=True)` to the installed
   local and station histories after each issue. Verify public receipts against
   their own documents. Investigate omissions and holds separately. A local
   write is insufficient evidence of a public push.
3. **B4.** Use a fresh root and a separate binding for managed rehearsals.
   Retain request IDs across retries. Check the head before recovering a
   failed rename. Stop on uncertain remote outcomes and obtain independent
   evidence before reconciliation. Use `refuse-dispatch` only for proven
   non-delivery. For a fenced local attempt inspect the candidate digest
   and run `resolve-local` in its original root. Rebuild projections without
   dispatching. Fencing a journal generation cannot stop a legacy file writer.
4. **B5.** Keep immutable artifacts and receipts with their Lab catalog.
   Import approvals twice and compare the selected plan before, at and after
   each visibility boundary. Check the Runtime activation and Lab transfer
   acknowledgement independently. Compare the returned evidence cursor to
   the Runtime position. A backup of SQLite alone omits referenced files.
5. **B6.** Use the decision position from an isolated backtest with
   `decision --position SEQ --config FILE`. This replays the scoped election
   from the retained dataset, score receipts, station cohorts, and approval
   prefix (without reading persisted `seq_mcs` checkpoints; see
   [ADR 0009](adr/0009-option-b-rehearsal-stores-and-scoped-elections.md)) and
   prints `{"verified": SEQ, "approval": SEQ | null}`. Render the same event
   twice with `report --lab-journal` and inspect the Lab's separate checkpoint
   stream via `audit`.
6. **B7.** Use `issue_current` (single-pass managed issuance) or
   `prepare_current` and `replay_policy` to check the activated selections and
   calibration receipts at issue time. Compare attribution and interval bytes
   as well as point values. A missing receipt or calibration integrity fault on
   an activated plan fails closed and blocks serving. A store without a
   compatible plan uses no loose scores.
7. **B8.** Run `backtest --lab-journal LAB --runtime-journal RUNTIME` cold,
   interrupted and warm against identical inputs. Check product outcomes,
   work receipts, fit counts, ordered rows and manifest membership. Keep all
   partitions reachable from retained manifests. Interrupt installation after
   the prepared handoff, run the same command with `--resume-handoff` and
   check that decision and checkpoint positions stay fixed. Do not enable deletion
   based on a partial scan.
8. **B9.** Keep the complete self-comparison beside the recovery output.
   Inspect `result.json` for the restored stores and the simulated Runtime
   arrival clock, then `qualification.json` for the scientific replay. Confirm
   both stores reopen, both views rebuild, an acknowledged transfer stays
   acknowledged and the publisher double sees just one call. Restore the
   backup to a different root with the old installation unavailable. All
   retained partitions, scores, receipts, calibration and datasets must
   open from the restored root.
   Retain the comparison separately for its original configuration, raw
   provider and station fixtures and expected results.

### Fold reuse measurements

Three [single-threaded fixture trials](reference/cli.md#measure-fold-reuse)
used 15 daily issues with 36 hourly leads per issue and five temperature
methods. All ordered score values matched independent full fits. The
uncached control performed 15 fits in each case. The interruption occurred
after the first durable fold and its fit count includes both attempts.

| Workload | Fits | Reused folds | Median elapsed seconds | Median uncached seconds | Bytes hashed for artifacts per trial |
|---|---:|---:|---:|---:|---:|
| First 14 days | 15 | 0 | 0.059 | 0.022 | 225,967 |
| Identical inputs | 0 | 3 | 0.021 | 0.024 | 161,405 |
| Append final day | 5 | 2 | 0.043 | 0.021 | 182,645 |
| Correct early truth | 15 | 0 | 0.058 | 0.019 | 230,902 |
| Interrupt and resume | 15 | 1 | 0.068 | 0.021 | 247,597 |

The process reached 203,046,912 bytes of peak RSS. The timed work on
`d85f89b` includes reopening the partitions to produce the ordered table.
The coverage suite was running concurrently. Appending one day saved ten
fits but took about twice as long as the independent fit on this small
case. The twofold speedup target remains open. Measure production-sized
windows and daily and minute workloads before enabling reuse by default.

### Publication memory

The [generated score experiment](reference/cli.md#measure-score-publication-memory)
used 30 three-day rolling folds, 111,792 input rows and 1,036,800 hourly
score rows. Each trial ran in a separate process with one numerical thread.
Case and score digests matched across all four exports after excluding the
evaluation ID and creation time. Peak resident memory on this machine was
measured from process start through registration.

| Work | Streamed partitions | Full table control |
|---|---:|---:|
| Fit 30 folds | 475.5 MiB | 693.9 MiB |
| Reuse 30 folds | 248.3 MiB | 566.0 MiB |

The control concatenates all verified folds before conversion and uses the
same writer. These readings include input construction. They exclude the
subsequent verification pass, election and checkpoint advance. Downstream
statistics can still load an entire product. The hourly trial does not
establish a memory bound for station workloads or minutely scoring.

### Evidence and outstanding decisions

The generated hourly case reproduced 1,380 scores, reused three complete
folds and reproduced the local document byte for byte on the candidate.
Against main at `564354e`, the same case changed code and evaluation
identities, release IDs, serving build and document digests. Point values
and score measurements agreed. Physical schemas agreed when paired by
product. The recorded score filenames contain evaluation identifiers and
therefore differ. Keep the comparison failing until a reviewer
has adjudicated the identity changes. Never exclude them from the comparator.
The separate approval exercise covered 508 release records and 117 historical
cutoffs. These observations cover one frozen source set and one generated case.

Before a production decision, require:

* **Remaining pre-cutover scale work** (tracked under `release: hold` in
  [ADR 0009](adr/0009-option-b-rehearsal-stores-and-scoped-elections.md)):
  replace full-stream O(N) `project()` rebuilds and dual JSON storage in the
  schemaless rehearsal log, replace per-activation full score Parquet copies in
  Runtime calibration with compact residual snapshots, implement superseded
  Lab score/partition pruning with reader leases (unbounded Lab retention is
  currently rehearsal-only), and measure fold reuse on production-sized hourly,
  daily, and minutely windows (hardening already eliminated double model fitting
  in managed issuance, switched Lab checkpoint scoring to compact readers,
  streamed fold case hashing, and added per-fold minutely content keys).
* **Operational and scientific sign-off:** reconciliation of all supported
  formats, the remaining consumer and scheduler migrations, an independent
  backup of both stores and their artifacts, and a timed rollback to a verified
  previous installation. Proposed observation windows are seven consecutive
  shadow days including maintenance, a further maintenance cycle after handoff,
  representative 30-day scientific replay including outages and clock changes,
  then seven days and two maintenance cycles after the final switch. Record
  exclusions, actual fit counts, resource use and the maintainer's decision.
  Keep the legacy paths and the current schedule until these checks pass. Defer
  the process split until the monolith has qualified.
