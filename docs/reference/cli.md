# CLI reference

Complete reference for every command and flag. For a guided first run see
[Getting started](../getting-started.md); for the reasoning behind the pipeline
order see [Advanced usage](../advanced-usage.md).

```
grounded-weather-forecast [--config CONFIG] [--version] <command> [options]
```

The entry point is `grounded_weather_forecast.cli:main`. Once a command has
parsed and its configuration has loaded successfully, its outcome is appended
to the **run ledger** (`data/runs.parquet`, pruned to 90 days / 50k rows), so
`report` can tell you what actually ran. Help, `--version`, parse failures, and
configuration failures occur before ledgering. `read-daily-report` explicitly
returns before the recorder and never appends an invocation. The optional `error_detail` stores
a single-line failure message capped at 400 characters, separately from the
exception class in `error`. Older ledgers read with null detail. Handled truth-QC
failures record the message for both standalone invocations and maintenance stages.
When present, exception class and detail appear together in QC refresh warnings.
Maintenance stages link to the parent invocation through `parent_run_id`. The
parent keeps its maintenance options; the QC child records its own `{"days": N}`
options. `failure_kind` belongs to the originating stage and is not inherited by
unrelated child stages.

The additive nullable `failure_details_json` field holds component diagnostics
(`stage`, `exit_code`, `failure_kind`, `detail`), with each detail normalized and
capped at 400 characters. A backtest records evaluation and promotion failures
together in its existing journal row. Real product failures take precedence over
promotion-only errors and pending outcomes; they stop routine maintenance even
when promotion also fails. Older rows load with a null field. This does not
change the daily-report v1 JSON contract or existing summary counters.
Pruning also records informational `retention_verification` components with exit
code 0 and `retention_clear` or `retention_suspended`. These do not set the
invocation's failure kind or increase failed-run counters. Reports/dashboard show
the latest completed check and its timestamp; legacy rows without this explicit
metadata mean not recorded, never verified clean.
The standalone wrapper supplies an invocation-local private outcome file to its
backtest child. It checks the recorded classification against the process exit;
missing or invalid metadata cannot exempt an evaluation failure. The file is
removed after the stage and does not replace the durable run journal. If its
scratch directory cannot be created, the backtest runs without it and the exit
code alone classifies the stage, so a full scratch volume never blocks the
child that reclaims it. Either way the wrapper marks the child as managed
(`_GWF_MANAGED_BACKTEST`), so it keeps its progress snapshot and its per-fold
storage probe; a backtest started by an older wrapper is managed when the
outcome path alone is set.

---

## Offline qualification tools

These source-checkout scripts use the locked development environment.
Run them from an isolated development worktree. Only the capture and restore
tools need private inputs. Keep all destinations private and outside live
output paths. Use a private directory such as `.qualification/` in the
development worktree. The scripts refuse output under that checkout's
`docs/`, `site/` and `.cache/`. A clean Zensical build clears the last
two directories. The examples use shell variables for operator-supplied paths.
See the [qualification record](../qualification.md) for the tested formats,
evidence and limits.

### Capture a station baseline

```sh
uv run --frozen python scripts/qualification_snapshot.py --project "$STATION_PROJECT" --runtime "$RUNTIME_ROOT" --output "$PRIVATE_DIR/snapshot"
```

All three flags are required. `--project` identifies a station Git checkout
with `config.toml` and a regular local `forecast.json`. Relative settings
resolve against that checkout. `--runtime` identifies the runtime root
containing `publish/`. `--output` must be new, with an existing parent
outside the installation, runtime, configured stores and database directories.
The tool requires free space for twice its estimated input bytes (including any
active SQLite `-wal` sidecars). Budget additional space for WAL and concurrent
growth.

The tool reads both configured databases through SQLite's read-only online
backup interface and checks each copy. It pins a WAL read transaction for
the copy, which can delay checkpoint cleanup. Each backup has a 120-second
deadline. If it expires, use a fresh output directory during a quieter
window. Capture requires the Git checkout root, tracked CLI and lock files
(including required `project/uv.lock`) and a clean source tree. It records the checkout revision,
config digest, file sizes, original file times where applicable, SHA-256
digests, missing optional paths and capture times. It copies the following
members when present.

* Top-level JSON and Parquet files from the data and artifact roots, including
  the required manifest, standard history and active pointer. A custom history
  location requires separate review.
* Scores, served forecasts, history repairs, releases, artifact history,
  per-serve observability records, e-process and state directories,
  plus the configured public archive.
* Local forecast, project metadata, lock, publisher floor, per-target states,
  held forecast and staged station files.

Links within the selected tree and non-regular file members are rejected.
Lock files, logs, reports, configuration contents, other directories and
external job definitions are outside this copy. Preserve settings, sidecars,
launchers and any additional non-reproducible inputs separately. Verify the
source revision and clean application code before capture. SQLite backups
are individually consistent. Checkout revision, file membership and metadata are checked
around copying, with no global lock on writers. Exit 0 publishes
`inventory.json` last. On a detected change, missing required input or
capture failure, exit 3 leaves any partial directory for inspection.
Retry in a new directory.

### Verify a disposable restore

```sh
uv run --frozen python -I -B scripts/qualification_restore.py --snapshot "$PRIVATE_DIR/snapshot" --config-stdin --report "$PRIVATE_DIR/rehearsal.json" < "$PRIVATE_CONFIG"
```

All flags are required. Run an isolated interpreter with bytecode writes
disabled. `--snapshot` must contain a trusted completed inventory.
With `--config-stdin`, redirect the original private configuration into
standard input. Its exact bytes must match the captured digest. An empty
stream or interactive terminal fails before any members are copied.
`--report` must be a new file
outside the snapshot with an existing private parent. The recorded commit
must be available locally with the same dependency lock as the checkout
running this tool.

The tool copies only allowlisted manifest members (`station.sqlite`,
`forecasts.sqlite`, and paths under `data/`, `artifacts/`, `publish/`,
`project/`, and `public/`) to a temporary sibling, verifies each digest and
size, runs `PRAGMA integrity_check` on both SQLite databases, extracts the
recorded sources into a separate sibling tree, and redirects the application
paths to the copy. It disables public archive access, checks the current
multi-release pointer and release references, directly reads restored
`station.sqlite` observations and `forecasts.sqlite` forecasts and builds an
as-of snapshot at the archived issue time, replays the archived issue, matches
seven days of history and evaluates hourly temperature with equal weights. An
empty observation/forecast table, failed snapshot build, missing or differing
archive for the recorded issue, empty match or empty score frame fails, so a
passing report always records `"exact_replay": true`. Exit 0 writes a JSON report with counts, inventory hash, revision,
issue time and elapsed seconds. A handled failure returns 3. Inspect other
nonzero exits as incomplete. The temporary copy is removed on normal exit.
After interruption check the private parent for leftover rehearsal data.
There is no production restore or launcher activation command here.

### Compare two revisions

```sh
uv run --frozen python scripts/qualify_baseline.py --reference 564354e --candidate HEAD --output "$PRIVATE_DIR/comparison"
```

`--reference` is a required local Git commit or ref. `--candidate` defaults
to `HEAD`. Both resolve to committed source trees. Commit any proposed
application changes before comparing. The invoking checkout supplies the
comparison worker and fixture helpers. `--output` is a required new directory
with an existing parent. Use only trusted revisions. The worker uses
separate source trees, home and temporary directories, isolated Python
processes and one shared locked interpreter environment. An audit hook
blocks ordinary Python connection, DNS, subprocess and shell calls.
This is an offline test harness for trusted code, without OS-level isolation.

The reference creates the inputs once. Both sides must leave the same SQLite
and config hashes behind. The worker fixes visible clocks, seeds, the score
token, numerical thread counts and publisher response. Each step has a
180-second timeout. Workers retain the raw inputs, archived source, logs,
outputs and ordered `facts.json` records. Each frame includes its ordered
column names and types. The `physical_schemas` field also records each
history file and score partition's ordered Parquet schema before the
reader normalizes types or combines files. The archived control uses the published issue.
Automatic and forced `--no-history` predictions use a fresh minute, record
actual hourly calls and methods, and must leave history and archives alone.
A complete changed sequence or an extra score receipt reports a mismatch.
Missing steps and missing receipt identities are incomplete. `comparison.json` records versions,
resource measurements, provenance, counts, result and the first differing
path in each affected section. Timing, peak RSS, run ledger, diagnostics
and temporary roots are outside the equality check. No numerical tolerance
is applied.

| Exit | Interpretation |
|---|---|
| 0 | Both runs completed with required evidence and matching compared fields |
| 1 | A difference was measured. Inspect both sides, including identities. |
| 2 | Invalid command arguments. Applies to all four qualification scripts. |
| 3 | Incomplete, unsafe destination, missing evidence, changed input or worker failure. An early setup error can prevent a report. |
| 4 | The requested lock differs or a revision predates the attribution interface. Use a compatible environment or a dedicated historical drill. |

### Rehearse recovery and policy replay

```sh
uv run --frozen python scripts/qualify_baseline.py --reference HEAD --candidate HEAD --output .qualification/self
uv run --frozen python scripts/qualify_recovery.py --pair .qualification/self --output .qualification/drill
```

Use an existing private parent directory. Both flags are required.
`--pair` must be a trusted successful self-comparison using this build and
the standard generated hourly temperature fixture. The command verifies
the identities and generated inputs. `--output` must be a new directory
outside the pair and the documentation build directories.

The command creates two empty candidate databases, imports the approval
and evaluation, transfers the plan, simulates publication with an offline
receipt and ingests the results. It backs up both databases, dataset,
scores, calibration and receipts.
It records Runtime calibration and activation under the generated issue clock
and labels that simulated deployment in `result.json` as `simulated_at`.
This exercises replay at a known instant. It does not establish when a live
installation first received the plan. The drill checks the reconstructed
views, ordered schemas, active plan, retained objects and acknowledgements.
The scientific replay reads restored artifacts and uses the original pair
only for the fixed upstream databases, configuration and expected results.
It then recalculates the issue in a separate copy, compares exact output,
applies the statistical update twice and checks fresh and cached folds.
The initial restore result is in `result.json`. Only `qualification.json`
records completion of the full exercise. A failed scientific replay writes
`qualification.failed.json` instead, with `"policy_replay": "failed"` and
the error.

Exit 0 means the exercise passed. Exit 2 indicates invalid arguments.
Handled failures exit 3 and leave partial evidence for inspection.
The release decision remains `hold` on success. No live tasks, external
publisher, service switch, pruning or release operation is invoked.
See the [operator checklist](../qualification.md#release-review).

## Measure fold reuse

```text
uv run --frozen python scripts/qualify_reuse.py --pair .qualification/self --output .qualification/measure
```

Use a trusted B1 self-comparison for this build and a fresh output directory
outside the pair. Both flags are required. The script works on the generated
hourly temperature matrix in an empty workspace. It fits three independent
trials for cold, unchanged, appended day, early truth correction and
interrupted workloads. Each case also runs an uncached reference. It compares
ordered scores except for the newly allocated evaluation ID and creation time.
It checks real fit counts, including fits before the simulated interruption.

On success the script writes `reuse.json` and returns 0. Inspect elapsed
seconds, trial and reference fits by method, verified folds, bytes hashed by
artifact checks, estimated matrix size, process peak RSS and Polars thread
count. Peak memory is cumulative for the process. Bytes hashed exclude
filesystem caching and other reads. These are fixture measurements. Use
fixed thread settings and record machine load for any performance claim.
Usage errors return 2 and incomplete trials return 1.

## Measure score publication memory

```text
nice -n 15 uv run --frozen python scripts/qualify_score_memory.py --folds 30 [--max-streamed-ratio RATIO]
```

`--folds` is a positive integer, default 30. Optional `--max-streamed-ratio`
sets a positive ceiling on `streamed_to_materialized_reuse_ratio`; exceeding
it exits 1. Each three-day test fold has
72 hourly issues, 48 leads, two variables and five methods. The default
produces 1,036,800 long score rows. Start with `--folds 2` for a small
check. The script creates generated inputs and disposable Lab stores in
the system temporary directory. No station database or network is needed.

The script runs each trial in a fresh process with one numerical thread.
It measures the managed publisher and a control that materializes the
entire product before the same conversion, writer and registration steps.
Each runs once with cold folds and again with all folds reused. The JSON
on stdout includes cumulative process peak resident memory in bytes before
publication, before registration and after registration. This includes imports
and input creation. Elapsed seconds cover evaluation and
publication. After recording the peak, the script verifies row counts, the
metadata-stripped Arrow schema digest, and ordered case and score digests,
excluding the allocated evaluation ID and creation time. A mismatch fails the
run. Exit 0 indicates matching trials, 2 an argument error and 1 an incomplete
experiment or ratio breach.

The measurements cover this generated workload only. They exclude selection,
statistical updates and the later digest verification. A reused fold can
still be read from disk. Time comparisons depend on cache state and machine load.

## Operate isolated Option B stores

The offline operator uses an explicit private root. Use a disposable
installation, a trusted B0 copy and a separate, private backup parent.
No command starts scheduled work or pushes data. Only `resume-local` can
recreate a local forecast document, inside a restored private installation.

```text
uv run --frozen python scripts/option_b.py --root .qualification/trial init --station example
uv run --frozen python scripts/option_b.py --root .qualification/trial audit
uv run --frozen python scripts/option_b.py --root .qualification/trial backup --output .qualification/saved
uv run --frozen python scripts/option_b.py --root .qualification/saved restore --output .qualification/new
```

* Put `--root` before the action. `init --station NAME` creates a private
  directory and the Lab and managed Runtime bindings `lab.json` and
  `runtime.json`. Use these with the isolated backtest and prediction flags.
  Keep shadow capture in a different installation.
* `shadow-init --station NAME` creates a new independent Runtime store
  and `shadow.json` for `--shadow-journal`. Use a separate root for this
  command. No managed binding is issued.
* `shadow-receipt --receipt FILE --remote REMOTE --branch BRANCH` validates
  a previously captured push receipt for that destination. It imports
  only the evidence into the shadow store. No push runs.
* `shadow-compare --history FILE --public DIR --remote REMOTE --branch BRANCH [--through SEQ] [--allow-empty-public]`
  compares the local and station views with a frozen history and its
  adjacent issue archive. Supply one independently obtained exact public
  payload per issue as JSON files in DIR. An empty DIR fails unless
  `--allow-empty-public` is explicitly passed to confirm no pushes are
  expected. The histories and payloads must cover the same
  observation period. Optional `--through SEQ` bounds the journal position.
  A missing observation, unconfirmed event or differing view fails the
  comparison. Success reports the position and counts for each view.
* `inventory --source DIR` records the member inventory of a frozen B0
  directory. Check the returned counts and findings before using the data.
  The seal records the source digest. Keep the legacy directory separately.
* `audit` verifies integrity, lineage, retained objects, calibration,
  activation and evidence cursors. It checks the projection when a local
  emission exists. `rebuild` recreates the private projections from
  committed local events and checks the cursor. A conflicting visible
  document blocks rebuild. Inspect such conflicts before restarting.
* `backup --output NEW` takes separate SQLite backups, copies all referenced
  objects and calibration files, then verifies the source and copy agree.
  Stop writers for the exercise. A changing source can invalidate the
  snapshot. Only a successful set contains the final `snapshot.json`.
  Store configuration, raw upstream inputs, legacy copies, deployment
  credentials and source separately. Keep these outside a public tree.
* `restore --output NEW` takes the backup directory as `--root`. It verifies
  the set, copies to a fresh root, advances both writer generations,
  reconstructs projections and issues fresh bindings. This does not stop
  the original installation. Keep it isolated. Old pending intents remain
  evidence and cannot authorize dispatch in the new generation.
* `pending` lists the database ID, unresolved attempts, request IDs,
  positions and writer generations. It shows prior and candidate digests for
  local attempts and the destination and source digest for a dispatch.
* In the original installation stop the prior writer and inspect the visible
  bytes. A same-generation retry can recover a distinct candidate. To settle
  an interrupted or fenced attempt in place, run
  `resolve-local --position SEQ --reason TEXT` using the current binding.
  Use the exact position from `pending`. The operator adopts a uniquely
  identified installed candidate or records an unknown outcome if the old
  head remains visible. It leaves unexpected bytes unresolved and never
  rewrites the forecast. Run `rebuild` after confirmation.
* After isolating a restored root and stopping all previous writers,
  `retire-local --position SEQ --reason TEXT` can record the reason for
  retiring an unresolved local attempt from the old generation. Its outcome
  stays unknown. This action cannot confirm a delivery or resolve a push.
* To rehearse restarting managed writes use `resume-local` on a restored
  root with a confirmed local head. This reinstalls the exact bytes as
  `forecast.json` and rebuilds projections. It will not overwrite a
  conflicting file, skip unresolved local attempts or rewind a newer head.
  Repeating it issues no new forecast or public receipt. The ordinary
  restore leaves the document absent for inspection.
* `dataset --fingerprint ID --output NEW` materializes a registered
  generation in a fresh directory with its manifest written last.
  Use the dataset ID recorded in the decision. Output directories must
  be absent and have existing parents.
* `decision --position SEQ --config FILE` reruns the scoped isolated backtest
  election from the retained input generation, score receipts, original
  station cohorts and approval prefix (using fresh in-memory state when
  `seq_mcs` is configured rather than reading persisted checkpoints; see
  [ADR 0009](../adr/0009-option-b-rehearsal-stores-and-scoped-elections.md)).
  Use the original configuration and software. A changed policy, missing dataset
  or differing decision fails. On success it prints
  `{"verified": SEQ, "approval": SEQ | null}` and writes no approvals or
  checkpoints.
* `replay --issue ISO_TIME` writes the exact confirmed document bytes to
  stdout for a timezone-aware issue. Optional `--revision N` selects a
  one-based revision. Use `--source DIR` instead of a revision to read an
  unambiguous archived issue from an already sealed B0 inventory.
* `reconcile --request-id ID --receipt FILE [--remote REMOTE] [--branch BRANCH]`
  records a verified JSON receipt for an existing uncertain dispatch to the
  explicitly supplied `--remote`/`--branch` (or the receipt's destination when
  omitted). Obtain independent evidence of the remote outcome first. The
  command cannot determine that outcome or retry a push.
* `refuse-dispatch --position SEQ --evidence FILE` closes a dispatch only
  when an independent authority confirms that nothing was sent. Use a JSON
  object with `outcome` set to `not_sent`, the exact `database_id`, integer
  `dispatch` position, `request`, `remote`, `branch` and `source_sha256` from
  `pending`, and two nonempty strings. Name the independent source in
  `authority` and provide the supporting record in `evidence`. The operator
  verifies the binding and records the supplied evidence in the journal.
  It cannot verify the external claim. A timeout or missing receipt alone
  is insufficient. Leave uncertain attempts pending. A matching public
  receipt requires reconciliation instead. A refusal never retries the
  attempt. Use a fresh request ID for a later emission.

Successful actions return 0 and print JSON except for raw document replay.
Usage errors return 2, lock or SQLite contention returns 75, and other
operation failures return 1. Retain partial output for investigation and use
fresh destinations on the next attempt.

## Stage a launch bundle

```text
uv run python docs/launchd/stage_launch_bundle.py REVISION BUNDLE_ROOT OUTPUT PYTHON PLIST...
```

`REVISION` names the Git commit to stage. Run the tool from a checkout at that
commit with its staging and supervisor source intact. `BUNDLE_ROOT` is a
directory on the internal disk. `OUTPUT` is a new directory below the input agents'
configured runtime root, with an existing parent. `PYTHON` is an absolute
path to Python 3.13 or newer on the internal disk. Use that same interpreter
to run the tool, either directly or as the base of its virtual environment.
Pass one or more existing
runtime-backed launcher plists as separate `PLIST` arguments. The tool writes
a revision-pinned bundle and private plist copies. It leaves the live
LaunchAgents and their schedules in place. See the
[cutover runbook](../launchd/runtime-cutover.md#stage-a-launch-bundle).

## Global options

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--config CONFIG` | path | `config.toml` | path to the TOML configuration |
| `--version` | flag | — | print the version and exit |
| `-h`, `--help` | flag | — | help for the program or a subcommand |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | command-level failure — missing or unusable inputs, no evaluable scores despite adequate history, no scores to report, a backfill error, directory-guard release failure during score recovery or an uncommitted score write, or reuse of a directory whose guard release failed; `prune-scores` finishes retention before returning 1 for a recovery release failure |
| `2` | configuration error, or an unknown command |
| `3` | evaluation pending: validated, applicable inputs cannot yet reach the first test origin, or usable training awaits future test truth at the snapshot cutoff; also returned for partial product completion while any applicable requested product is pending |
| `75` | pipeline, dataset-publication, score-directory, or automatic-recovery lock contention (EX_TEMPFAIL — retry later) |

If `max_step` under `[qc]` is given as a number, the error is
`[qc.max_step] must be a table`. Map settings can name the key and section
separately, as in `'bounds' in [qc] must be a table`. For a malformed interval
override, put the corrected entries under `[dashboard.interval_expectations]`.
When adding that header, move any other interval overrides into it. The error
prints a copyable assignment when the malformed table has a single unbranched
path to a valid key and a Boolean, every intermediate key prefix is incomplete,
and the target key is clear of conflicting values and table paths. The error
checks all complete paths, including deeper prefixes, and reports conflicts
when a value shares a key with another value or table path. Preserve the values
of nonconflicting Boolean overrides when repairing a conflict. If multiple empty
tables form the same key, remove the listed paths and any enclosing tables that
become empty. Keep sibling overrides. Add a Boolean at that key only if you
intended to set it. The error identifies the table occupying the quoted key.
Move intended child overrides to their own quoted assignments before replacing
the table path. The error identifies non-Boolean children of the named tables
so you can choose Boolean values for the overrides you intend to keep. Tables
with distinct overrides can share a prefix. For a single unbranched path to a
value or empty table, the first complete prefix can be a shorter override key.
Before assigning a Boolean at that shorter key, resolve any listed empty aliases
and other table paths there. The error names the key when listing those paths.
For a lone empty table, including a single unbranched path to a nested empty
table, delete it and any wrappers it leaves empty if you intended no override.
To set an override, use the complete quoted key for the intended series and
choose a Boolean after resolving any paths at that key. See
[interval expectations](configuration.md#dashboardinterval_expectations) for the
quoting and repair rules.

Note that `truth-qc` returns `0` even when it finds no evaluable checks. A cold
start is not a fault, and an operator's cron should not page on one.

### Concurrency

`build-dataset`, `backtest`, `report`, `alignment`, `backfill`, `truth-qc`, and
`prune-scores` serialize on an exclusive lock at `<dataset dir>/pipeline.lock`.
A second interactive mutator waits up to 60 s, then exits `75`. `maintain`
instead waits indefinitely and holds that lock once across its entire four-step
transaction. `recover` deduplicates itself on `auto-restore.lock`, waits for the
pipeline lock, and rechecks whether work is still necessary before running.

Dataset publication has a separate short `<dataset dir>/dataset.lock`.
`build-dataset` stages every live parquet and the manifest, acquires that lock,
replaces all parquets, then replaces the manifest last. `predict` and `publish`
copy and validate all live files under that lock, waiting up to 60 s before
exiting `75`. Selection and fitting use the pinned in-memory snapshot after
releasing the lock, so serving sees one complete dataset publication. They do not wait
behind an hour-long backtest or report. `ingest-ensembles` and
`ingest-neighbors` keep their own store-level locks and run freely alongside
the chain. `verify-served` likewise runs outside the pipeline lock. It shares
the served-quality ledger's sidecar lock with `report` and exits `75` if that
lock stays busy for five seconds.

---

## `read-daily-report`

Read the existing project forecast and health evidence as one JSON document on
stdout. This is a separate reader, not `predict`, `report`, `qc`, or maintenance.
It does not collect, fit, publish, regenerate, repair, install, acquire file locks,
write telemetry/evidence, or change data, schedules, or services. It never
substitutes an external forecast. Use the already installed environment and
disable Python bytecode writes; do not run `uv run` in a read-only automation.

From the repository root, the exact caller is:

```bash
GWF_RUNTIME_ROOT=/absolute/runtime/root \
.venv/bin/python -B -m grounded_weather_forecast.cli --config config.toml read-daily-report \
  --start 2026-10-22T07:00:00-07:00 \
  --as-of 2026-10-22T07:20:00-07:00 --hours 12 --forecast forecast.json
```

Set `GWF_RUNTIME_ROOT` to the root the scheduled jobs use, or omit it on a host
that has not moved to a runtime root. After that move, a caller without it (and
without `--published-station`) falls back to the Application Support copy,
which the publisher no longer updates.

| Flag | Contract |
|---|---|
| `--start` | Required scheduled report start, ISO 8601 with explicit UTC offset; must be on an absolute hour. The caller resolves 07:00 in `America/Los_Angeles` for the scheduled date, using its IANA timezone rules. Never derive start from delayed execution time. |
| `--as-of` | Required execution cutoff with explicit offset, at or after `start`. Even execution after 19:00 preserves the scheduled window; stale/missing data remains explicit. Future-issued forecasts and future-recorded evidence are excluded. This reads current files and cannot reconstruct past overwritten artifacts. |
| `--hours` | Default 12; any other value is rejected. Twelve elapsed UTC hours with an exclusive end. At 07:00 Pacific this is `[07:00, 19:00)` on both DST transition dates. Offsets change from `-07:00` to `-08:00` in winter. |
| `--forecast` | Existing schema-6 forecast path, default `forecast.json`, relative to caller working directory. Unknown source versions are rejected. |
| `--published-station` | Optional fallback JSON path. With `GWF_RUNTIME_ROOT`, the default is `publish/staged/current.json` under that absolute root. Otherwise the reader uses the existing Application Support path. Only `metadata.observed_at` is read and labeled `published_station_snapshot`. |

Exit `0` means a structured read completed, including partial/unknown data. Exit
`2` means invalid configuration, time range or final JSON serialization and returns a schema-1 JSON error;
argparse syntax errors use its normal stderr/exit 2. Missing or corrupt artifacts
do not prevent other components from reporting. Reject unknown output versions.

The machine-readable [schema-1 envelope](daily-report-v1.schema.json) and
[selection/freshness rules](../methods/daily-report.md) define the contract.
An accepted invocation always returns:

| Field | Meaning |
|---|---|
| `schema_version`, `as_of` | Integer `1` and the normalized UTC cutoff. |
| `window` | UTC `start`, exclusive `end`, `hours=12`, configured IANA `timezone`, offset-bearing `local_start`/`local_end`, `end_exclusive=true`. |
| `forecast` | Component status/limitations; when readable, original forecast status/reason, source schema, issue/observation dates, dataset fingerprint, release IDs, units, freshness, coverage, and twelve hourly rows. |
| `forecast.hourly[]` | UTC/local valid time, lead bucket, canonical values, methods, per-variable release IDs, truth semantics, selection reasons, and separate missing/null/invalid-variable arrays. Missing/duplicate hours have null values; duplicates are never arbitrarily selected. Numeric nulls remain null; no rain/temperature aggregate is invented. |
| `operational_health` | Independent `station`, `providers`, `runs`, `pipeline` components. Provider rows expose attempts, successes/failures, rate, latest outcome/completion and freshness over `(as_of - 24h)` through `as_of`. No raw provider payloads or error messages. Provider rates use the configured coordinate tolerance. Runs expose the latest completed relevant outcome at/before the cutoff with per-command freshness, including expected pending evaluation; old outcomes remain visible as stale. `open_runs` lists started runs with no recorded end, each `running` or `abandoned`; any abandoned run adds the `abandoned_runs` limitation. |
| `prediction_quality` | Independent `backtest`, `realized_live`, `truth_qc`, `drift` components. Scores match the forecast slice and its recorded selection provenance. Backtest rows use the selection's evaluation dataset, code and configuration. Realized rows prefer the exact release, then explicitly attributed compatible older evidence. Includes MAE in that variable's declared unit, `n`, evaluation/record dates and freshness. Backtest on live-origin inputs is still a backtest, never a realized live score. |
| `prediction_quality.backtest.products[]` | Product evaluation IDs, freshness, latest scored issue, and promotion provenance. `carried_forward` is true when any scored selection reused its prior approved evidence. `carried_forward_known` is false when legacy selections leave that conclusion unknown. |
| `limitations` | Machine-readable limitation codes. No claim of a global transaction across independently maintained sources. |

Component `status` describes availability (`ok`, `partial`, `unknown`,
`available`, `insufficient`, `stale`, `historical`), not a single prediction-health
grade. Examine original `forecast_status`, provider `latest_status`, run
`status`, freshness, and quality sample counts separately. Unknown components
have `status` and `limitations`; their unavailable payload fields are absent.
`freshness` has `status` (`fresh`, `stale`, `unknown`), `at`, `age_minutes`,
`max_age_minutes`; future timestamps are unknown. Historical alarms are labeled
and never converted into current operational failures. Current legacy drift
artifacts lack dataset/time attribution, so current drift is explicitly unknown.
Date-only truth-QC uses the same conservative interval and failed-refresh assessment
as the dashboard, retaining a null exact refresh instant. Optional null flags do
not erase usable evidence. Malformed optional verdicts retain valid freshness and
alerts with a limitation.

The reader never opens a source database with SQLite. It validates rollback-mode
bytes and associated-file signatures, deserializes only into memory and enables
query-only/memory-temporary mode. WAL, journal-dependent or unverifiable sources
are refused. Station reads prefer a fresh collection receipt. With a stale
receipt, a strictly newer published observation at or before `--as-of` can
supply station freshness. The report exposes the receipt check time as
`receipt_checked_at` on the station component even when the published
observation is selected. It also reports `published_station_path`. Provider
data becomes unknown.
No source sidecars or
temporary disk snapshots are created. The default fallback resolves lazily, and an
explicit `--published-station` avoids home lookup.

Realized slices add nullable `evidence_match` (`exact_release` or
`compatible_release`), `evidence_release_id`, `evidence_dataset_fingerprint` and
`latest_scored_issue_at` (UTC, or null for legacy/unusable recency metadata, no matching evidence, and errored realized slices).
The existing `release_id` describes the forecast. A fallback adds
`older_compatible_release_evidence`; it selects one existing cohort without pooling.
Exact rows take precedence even when stale or insufficient. Missing modern
source/feature/code/configuration/semantic compatibility prevents fallback.
Realized ledger code identifies its recorder and does not have to equal the
selection's evaluation code. Backtest code matching remains exact. Fallback
requires strictly earlier immutable content publication; equal, later or invalid
publication clocks cannot establish older evidence.

Evidence date and recording time establish priority. When every remaining tied
row has a valid timezone-aware scored-issue clock at or before its recording time,
the latest `latest_scored_issue_at` wins, then the forecast dataset is preferred.
The clock describes forecasts actually matched to truth and scored; dataset IDs,
file times and sample counts never substitute for it. Missing, naive, malformed or
future clocks disable that tie-break for the whole tied group. Legacy rows retain
dataset preference and ambiguity handling. Identical duplicates coalesce. Remaining distinct ties
produce `ambiguous_quality_evidence`, including exact rows, without enabling
fallback or pooling. Method-bearing slices missing release attribution remain
unknown; only method-free missing-hour placeholders are omitted.

Run health filters command/record-kind eligibility before validating fields.
`superseded_invalid_run_rows` is informational when every damaged row is provably
older than a valid result; it does not make current health partial. Newer, equally
timed or unorderable damaged evidence leaves its command unknown with
`invalid_run_rows`. Independent commands remain available. Otherwise valid rows
without an ending time are incomplete and skipped. Exact start/end ties use the last persisted ledger row, shared with truth-QC and pruning assessment. A non-null timezone with no UTC offset is rejected rather than interpreted as local time. `no_completed_runs_as_of`
means no usable completed run exists at the cutoff, not merely within 24 hours.

Compatible fallback inspects descending date/recording groups and stops after the
first group with compatible evidence, checking all its tied candidates. Older
irrelevant releases are not read or added as retry dependencies. Eligibility is cached per release/slice within an attempt; older time groups are traversed incrementally. Each distinct
release is parsed once per stable attempt. Every component has its
own initial read and one retry, including components first affected during another
component's retry. Repeated changes leave only exhausted affected components unknown
while unrelated evidence remains available.

Source reads use independent stable snapshots. Repeated changes yield the same
envelope with only affected components unknown and
`concurrent_replacement_after_retry`. Station database failure permits the labelled
published snapshot fallback; if that fails, station health remains unknown and
reports the attempted fallback path.

Keep the existing 07:00 America/Los_Angeles automation on its verified reader
until this interface is merged/available and validated in its actual checkout.
Do not add a scheduler. Maintenance may still run at 07:00: independent file
snapshots, precise cutoffs and unknown evidence support overlapping work.

---

## Pipeline order

Commands are independent, but they consume each other's outputs. A cold start
runs roughly:

```mermaid
flowchart LR
    A[qc] --> B[build-dataset]
    I[ingest-ensembles] --> B
    N[ingest-neighbors] --> B
    K[backfill] --> B
    B --> C[alignment]
    C --> D[backtest]
    D --> E[report]
    B --> F[truth-qc]
    F --> E
    E --> G[publish]
    E --> H[prune-scores]
```

Steady state is four crons — see [Scheduling](../scheduling.md).

---

## Memory profiling with Memray

From a source checkout, install the opt-in profiling dependencies once:

```bash
uv sync --locked --group profiling
```

Wrap any forecast CLI command without changing its application code:

```bash
uv run --locked --group profiling python scripts/profile_memory.py -- maintain
uv run --locked --group profiling python scripts/profile_memory.py \
  --trace-python-allocators -- --config config.toml backtest --source live
```

Arguments before `--` belong to the profiling wrapper; everything after it
is passed unchanged to `grounded_weather_forecast.cli`. The wrapper preserves
the application's working directory, stdout, stderr, and exit status. Profiling
messages and report-generation output go to stderr. If the application succeeds
but report generation fails, the wrapper exits `1` and retains the capture.
Captures may still be incomplete after a hard kill or an out-of-memory crash.

Each invocation creates a unique UTC-timestamped directory under
`artifacts/memory/`, containing `capture.bin` and `peak.html`. The report shows
allocation call paths contributing to peak tracked heap usage, rather than
cumulative allocation volume or exact process RSS. Native C/C++ stack frames
are enabled by default; symbol availability in macOS wheels can limit their
detail. Individual small Python objects require `--trace-python-allocators`.

| Wrapper flag | Default | Meaning |
|---|---|---|
| `--output-dir PATH` | `artifacts/memory` | parent directory for unique per-run directories; relative paths use the current working directory |
| `--trace-python-allocators` | off | trace individual small Python allocations; increases runtime overhead and capture size |
| `--no-native` | off | omit native stack frames while continuing to track native allocations |
| `--no-report` | off | save only `capture.bin`; generate reports later |

The profiling dependency group supports Memray's macOS/Linux environments and
is not part of the application's runtime dependencies. Include `--group profiling`
on each `uv run` so environment synchronization keeps Memray available.
Existing schedules remain opt-in; see [Scheduling](../scheduling.md#profiling-a-scheduled-run).

For later analysis, generate reports on the same machine as the capture,
especially when native stacks are enabled. Replace `RUN_DIRECTORY` with the
timestamped directory printed by the wrapper:

```bash
uv run --locked --group profiling memray summary RUN_DIRECTORY/capture.bin
uv run --locked --group profiling memray flamegraph --temporal --no-web \
  -o RUN_DIRECTORY/temporal.html RUN_DIRECTORY/capture.bin
```

Temporal reports let you focus on the memory peak within a selected time range.
The `--leaks` reporter option means allocations not freed when tracking ended;
it does not by itself prove that the application leaked memory. The generated
files are ignored by Git; no captures are automatically deleted, so prune
unneeded runs periodically. See the [Memray documentation](https://bloomberg.github.io/memray/)
for report interpretation and profiling limitations.

### Selection memory benchmark

From a source checkout, compare complete `select_methods` runs against the
original PR #46 implementation:

```bash
uv run python scripts/benchmark_selection_memory.py \
  --baseline a4ec76d --runs 3 --evaluations 12 --cases 4000
```

| Benchmark flag | Default | Meaning |
|---|---|---|
| `--baseline REF` | `a4ec76d` | local Git revision whose `src` tree is extracted for comparison |
| `--runs N` | `3` | fresh processes per variant and scenario; minimum three |
| `--evaluations N` | `12` | positive count of evaluation files per scenario |
| `--cases N` | `4000` | positive cases per method in each large evaluation; the sole compatible evaluation in the mostly-incompatible scenario has 80 |

Fixtures and release artifacts stay in a temporary directory. Each worker
uses the same Python environment and its designated source tree. JSON lines
report median process peak RSS, min/max spread, runtime, and individual
samples. The runner verifies that selection payload hashes agree across all
variants and repetitions. No memory threshold is enforced in CI. See the
[dated results](../research/selection-memory-2026-10-07.md) for scope and measurements.

### Backtest memory benchmark

Compare score construction and persistence using an immutable pre-streaming
source snapshot and the current source tree:

```bash
uv run python scripts/benchmark_backtest_memory.py \
  --baseline ee93d83 --runs 3 --rows 500000 2000000
```

| Flag | Default | Meaning |
|---|---|---|
| `--baseline REF` | `ee93d83` | local Git revision whose `src` tree is extracted for comparison |
| `--runs N` | `3` | fresh processes per variant and row count; minimum three |
| `--rows N [N ...]` | `500000 2000000` | distinct positive output row counts |
| `--output PATH` | unique ignored path | new JSONL destination; follows the output handling below |

The fixed workload alternates point scores with 19-level quantile scores and
repeats an 8,449-byte feature-description JSON value. Inputs are generated in
16,384-row chunks with fixed clocks and identities. Workers verify source
origins; the runner checks immutable source and runner hashes and exact logical
score-value hashes, including row order, schema and nulls. Parquet bytes may
differ because row groups and encodings differ. No live dataset is modified.

Samples report elapsed time, file size and peak RSS. On macOS they additionally
record `vmmap` peak physical footprint and current compressed memory, before
verification readers allocate buffers. With the default row counts, acceptance
requires at least 50% lower median peak physical footprint at two million rows
and no more than 128 MiB growth when the candidate output grows fourfold.
Failed acceptance returns exit 1 after publishing measurements. Other platforms
report RSS but leave physical-footprint acceptance unassessed. These thresholds
apply to score construction/writing, not model-fitting memory, and are not CI
performance gates.

### Benchmark output safety and recovery

The fitting, score-reader and backtest-memory runners share output handling. With no `--output`,
each uses a unique UTC timestamp-and-UUID JSONL under the repository's ignored
`reports/benchmarks/`, with a `fit-diagnostics-`, `score-readers-` or
`backtest-memory-` prefix.
Explicit relative paths use the caller's working directory; absolute paths are
used as given. Validated runs also write a `.summary.json` and print both paths.

Before Git, fixture generation, or workers, both runners reject existing files,
directories, or symlinks at registered destinations and create/probe the parent
with an actual temporary write and flush. Invalid or unwritable output paths
exit `2`. Primary destinations include samples and summary only; mismatch
`.payloads.json` diagnostics are written exclusively to recovery paths. An
existing primary payload sidecar does not block a run. There is no overwrite
option.

Before Git or workers start, each runner exclusively opens a unique
`*-journal-*.jsonl` under the repository's ignored `reports/benchmarks/` and
immediately prints its absolute path. Every completed sample is appended and
flushed outside measured worker timings. Acknowledged checkpoints survive
process termination, including SIGKILL or OOM-kill of the runner. There is no
`fsync`, so power-loss durability is not guaranteed. A journal may end in a
partial line if a write is interrupted; complete preceding lines remain usable.
Journals are retained after success and failure, contain raw potentially
unvalidated samples, and never have summaries. Journal preparation failures exit
`2` before measuring; checkpoint failures stop the run and trigger recovery.

The launchers explicitly resolve sibling tooling, supporting Python `-P`, `-I`,
and `PYTHONSAFEPATH=1` from another working directory. Workers retain inherited
environment settings and select their immutable source before package imports.

Publication opens every required output exclusively before writing, so late
collisions cannot overwrite evidence. Publication failures exit `1` and retain
destination files, which may be empty or incomplete. They are not rolled back
or automatically deleted. The runner attempts one rescue to unique ignored
`*-recovery-...` paths and reports those paths. If rescue also fails, both errors
and the available sample JSONL are printed to stderr.

Worker or validation failures preserve their original exception and traceback
after one best-effort rescue of collected samples. Secondary serialization,
recovery, reporting, closure, or interruption failures cannot replace that
exception. The retained journal remains available if rescue fails. Unvalidated runs omit the summary; score payload mismatches
also save diagnostic payloads. A recovery artifact does not make the run
successful. Choose new destinations when rerunning and inspect retained files
before removing them manually. Parent probing cannot guarantee later writes
will succeed.

Historical research memos describe their recorded runner versions, including
the output defaults at that time. Current reproduction commands use the safe
scratch defaults above; saving fresh results requires a new explicit path.
The dated documents, samples, summaries, and hashes remain historical evidence.

### Score-reader benchmark

Run `uv run python scripts/benchmark_score_readers.py` from a source checkout.
`--baseline REF` defaults to `6a4933f`; `--runs N` defaults to three fresh
processes per variant/workload/policy and must be at least three.
`--evaluations N` defaults to 12, and `--cases N` to 4,000; both must be positive.
`--output PATH` follows [shared output handling](#benchmark-output-safety-and-recovery).
Workloads cover selection with many evaluations or mostly incompatible evidence,
dashboard collection, and report rendering. Fixtures and immutable source trees
remain temporary, and payload hashes must agree. `full_load_calls` counts eager
score loads, excluding projected scans and batches. See the
[dated measurements](../research/score-readers-2026-10-11.md).

### Fitting diagnostics benchmark

Run `uv run python scripts/benchmark_fit_diagnostics.py` from a source checkout.
`--baseline REF` defaults to merged PR #54 (`2ccd7e0`); `--runs N` defaults to
three fresh processes per variant/workload/size; `--output PATH` follows
[shared output handling](#benchmark-output-safety-and-recovery).
Configurations and immutable source snapshots remain
in temporary directories. Fixed thread settings match the score-reader benchmark.

The workloads measure isolated diagnostic collection and real successful/pending
hourly fitting with 100,000 and one million raw rows. They exclude matrix I/O and
full forecast assembly, assert the fitting fixtures actually contain promoted
selections, and check equivalent point/method/release/quantile outputs.
Workers reject missing source trees, cached foreign imports, and unverifiable
module origins before accepting timings. Samples include verified source roots
and imported module paths, checked before variant selection and after warm-up.
See the [verified dated measurements](../research/fit-diagnostics-2026-10-13.md).

---

## `qc`

> summarize station truth quality control

No flags. Reads the station database and prints the observation span, a
per-channel QC summary (samples, nulls, and counts for each of `OUT_OF_BOUNDS`,
`SPIKE`, `FLATLINE`), and hourly/daily non-null truth counts.

**Run this first.** If your column mapping is wrong, this is where it shows up —
as a channel that is 100% null or 100% flagged — and every later command would
otherwise fail confusingly.

*Writes nothing.* See [Methods: truth and QC](../methods/truth-qc.md).

---

## `build-dataset`

> materialize truth tables and supervised matrices as parquet

No flags. The core ingest. Reads both SQLite files, applies QC, builds truth at
all three resolutions, reads the forecast archive into canonical long frames,
constructs as-of snapshots, and writes the supervised matrices.

**Writes** into `[dataset] dir` (default `data/`):

| File | Contents |
|---|---|
| `truth_minute.parquet`, `truth_hourly.parquet`, `truth_daily.parquet` | the aggregation ladder |
| `forecasts_long.parquet`, `daily_long.parquet`, `minutely_long.parquet` | canonical long frames |
| `hourly_matrix_live.parquet` | the supervised live hourly matrix |
| `daily_matrix_live.parquet` | the supervised live daily matrix |
| `manifest.json` | per-file SHA-256 and the **dataset fingerprint** |

The build is byte-reproducible: stable sorts precede every pivot, so the same
inputs give the same fingerprint. That fingerprint is what gates artifact
staleness and what serving checks before trusting a release.

Prints the fingerprint, source list, snapshot count, and per-file row counts with
a 16-character hash.

Before it writes, it reclaims abandoned score stages in `[dataset] dir/scores`
and prints each one it deletes, as `backtest` does at launch. The dataset and
the scores share a volume: on a full one this write is the first to fail, and a
scheduled run then skips the backtest that would otherwise reclaim, so every
later run would fail the same way. Reclamation takes the directory guard and
each stage's lease without blocking, so a live writer's stage is never touched.
It never fails the command. A stage it could not delete or lease prints
`skipped <stage>: …` with the reason (an `Operation not permitted`, say). If
releasing the directory guard fails, the stages deleted before that are still
printed, followed by `score stage reclamation incomplete: …` on stderr; any
other reclamation error prints `score stage reclamation skipped: …` on stderr.

`build-dataset` never fetches archived forecasts; only `backfill` adds them, to
`forecasts_long_synthetic.parquet`. When that archive exists, `build-dataset`
then rebuilds `hourly_matrix_synthetic.parquet`, `daily_matrix_synthetic.parquet`
and `manifest_synthetic.json` from it, and prints
`synthetic matrix: <rows> rows -> <path>`. The synthetic matrices join station
truth, so without this a change to truth (the station elevation, the pressure
reduction, QC) reached them only at the next backfill. The rebuild uses the live
build's own station read: the same quarantined labels, issue-time observation
features and `truth_snapshot_at`. The archive is only read. The matrices are
built from one row per forecast (source, fetch time, valid time), the last
stored row winning, as `backfill` builds them, since provider QC counts rows
toward its `min_sources`. The new manifest records the archive's existing row
count and digest, duplicates included, and if the archive changes before the
rebuild publishes, the rebuild stops without changing anything. The two
provenances still never share a matrix: every row must be synthetic before any
duplicate is dropped, since the key leaves out `source_kind` and a live row
could otherwise replace a synthetic one unseen. An archive holding a live row
is refused with the first warning below, and so is a `backfill` merge with one.
Without an archive it writes no synthetic files.

Synthetic files are published all together or not at all. Only regular files
are replaced: under the dataset lock, every entry to be replaced is checked
before anything else, and one that exists but is not a regular file, such as
a named pipe or a symbolic link, dangling or not, stops the swap with nothing
replaced and a warning that the previous synthetic files are unchanged. Then a
placeholder `manifest_synthetic.json` that vouches for no file goes in
first, then each matrix, then the manifest that commits them, so until the
commit synthetic evaluation refuses the matrices (see [`backtest`](#backtest)).
Each replaced file is first hard-linked beside itself as
`.<name>.<token>.keep`. A failure in between, an interruption included, rolls
back before it propagates. A second copy of the placeholder goes back over the
manifest first, since the committing rename may already have happened, then the
previous files, and the previous manifest only once every file is back. A
rename or removal can report a failure after it has taken effect, so each step
of the rollback counts by the file then in place, not by its error, against the
identity each copy had when it was linked. The previous manifest goes back
last: if its rename reports a failure and the manifest in place cannot be
identified, it is looked at again, and if that fails too, the warning says
readers see the previous files or a refusal. Before replacing anything, the
swap reads the manifest in place without blocking on it; one whose bytes do not
decode as JSON, however deeply nested, is no placeholder. If it is the
placeholder of an earlier publication that never committed, putting everything
back restores that refusal. A failure from then on is reported by what its
rollback established: `the files are still as an earlier publication that
never committed left them` when everything went back, or when only the
manifest could not be verified, since both manifests it can be are
placeholders; `<files> could not be put back` when something did not go back.
Either way synthetic evaluation still refuses the files. A failure before it,
while reading station truth or the archive, staging a file or checking the
entries, says only that the previous synthetic files are unchanged, which
holds whether or not they are such a refusal. If even
the placeholder cannot go back, the rollback touches nothing and identifies the
manifest in place by device and inode, which a rename keeps. Each forward step
leaves a consistent state, so that manifest says what readers see: the previous
files, a refusal, or the complete new set, in which case the publication
stands. Once the committing rename has returned, the new files stand. An
ordinary error releasing the dataset lock never replaces the swap's own
failure; it is added to the message as
`; releasing the dataset lock also failed: <error>`. An interruption while
releasing it takes precedence (see below). A rebuild
failure is a warning on stderr and the command still exits 0: the live dataset
is already published, and a scheduled backtest needs only it. In the warnings,
readers means synthetic evaluation, which checks the manifest. The dashboard's
data-trust and readiness panels read the hourly synthetic matrix directly and
show whatever is in place. The warnings are:

- `synthetic matrices not refreshed: <error>; the previous synthetic files are unchanged`:
  the rebuild failed before it replaced anything, on an unreadable archive or
  a manifest that is not a regular file for example. If an earlier publication
  never committed, its placeholder is still in place, and synthetic evaluation
  still refuses the synthetic matrices.
- `synthetic matrices not refreshed: <error>; the previous files are back in place`:
  a replacement failed and the previous generation is restored, or nothing had
  been replaced yet.
- `synthetic matrices not refreshed: <error>; the files are still as an earlier publication that never committed left them, so readers refuse them until the next publication`:
  the rollback finished, but what it restored, or never replaced, is the
  placeholder an earlier failed publication left, or the manifest in place
  could not be identified but both manifests it can be are placeholders.
  Synthetic evaluation still
  refuses the synthetic matrices until the next `build-dataset` or `backfill`
  publishes.
- `synthetic matrices not refreshed: <error>; <files> could not be put back, so readers refuse these files until the next publication; their previous copies are kept: <paths>`:
  the placeholder manifest stays, so synthetic evaluation refuses the synthetic
  matrices until the next `build-dataset` or `backfill` publishes. Each listed
  copy holds the previous bytes of a file that could not be put back. A copy
  whose presence cannot be checked is kept as well and listed apart, here and
  in the warnings below, as `; these copies could not be verified and may
  remain: <paths>`.
- `synthetic matrices not refreshed: <error>; the previous files are back, but their manifest could not be verified, so readers see either them or a refusal; their previous copies are kept: <paths>`:
  every file is back, but the previous manifest's rename reported a failure
  and neither look could identify the manifest in place, so it is either the
  previous manifest or the placeholder. A copy is listed as kept only while it
  is still there, which means the rename did not take effect. The next `build-dataset`
  or `backfill` publishes a known generation.
- `synthetic publication outcome unknown: <error>; the placeholder manifest could not go back and the manifest in place could not be identified, so whether readers see the previous files, a refusal or the complete new set is unknown; their previous copies are kept: <paths>`:
  the rollback touched nothing, so readers see one consistent generation or a
  refusal, never a mix, but the command cannot tell which. The next
  `build-dataset` or `backfill` publishes a known generation.
- `synthetic matrices published, but <error>`: the new files are published and
  evaluation accepts them. `<error>` is `releasing the dataset lock failed: …`,
  or `<cause>; the placeholder manifest could not go back, so the new files stand`
  when the committing rename took effect and then reported a failure.
- `synthetic matrices published; could not remove <paths>`: the publication
  succeeded but left staged files or copies behind, which are safe to delete.

An interruption still stops the command once the rollback ends; a note on it
names any file that could not be put back, says that the files are still as
an earlier publication that never committed left them, or that the previous
manifest could not be verified. Once the
publication has committed, an interruption, even during cleanup, carries the
note `the new files were published before this interruption`. A failure to
release the lock never swallows an interruption. An interruption while
releasing the lock after an ordinary failure stops the command too, and
carries that failure as the note `the swap had already failed: <error>`.

---

## Standalone launchd wrappers

The wrappers resolve the forecast project from their working directory, validate
its project identity, and parse `config.toml` once per wrapper invocation. The CLI
children perform full scientific configuration validation. Install `launchd_paths.py`
beside both wrappers with a matching runtime package. Missing runtime helpers produce
a logged configuration error instead of an import traceback.

`UV` takes precedence over executable discovery on `PATH`. An explicitly invalid
`UV` exits 2; it never silently selects another launcher. Symlink launcher paths
are preserved for macOS permission grants. Bad arguments and unavailable forecast
paths exit 2 with START/END logging; `--help` exits 0. Resolved project and forecast
output paths are logged after validation. Maintenance initializes the support
directory before taking its job lock; directory creation, lock opening and lock
acquisition setup errors exit 2. Duplicate-job contention still skips successfully;
later stage and stamp-update errors exit 1.

`hourly-predict-publish.py --station-project PATH` overrides the default sibling
`ambientweather2sqlite` checkout. This is a wrapper flag, not a core CLI flag.
Prediction runs before collector discovery. The station child runs with the
collector as both working directory and project, without `--db`, so existing
collector configuration owns the live station database independently of
`station.db_path` used for forecast evaluation. Collector/path/database errors,
permissions, and timeouts are station-stage failures: publish with existing staged
documents when available, otherwise refuse publication. Successful staged fallback
is logged explicitly.

## `backtest`

For the local launchd deployment, `docs/launchd/daily-maintenance.py` runs each
maintenance stage in a fresh child process so a completed backtest releases
its native allocator memory before report generation. The prediction wrapper
uses the same process boundary. Both wrappers limit Polars to two threads and
record `/usr/bin/time -l` peak memory and child exit status. A maintenance job
lock prevents duplicate wrappers and concurrent automatic restore attempts.
Backtest exit 3 leaves evaluation pending while daily maintenance and CLI
`maintain` continue diagnostics. They return 0 if all remaining required work
passes. The daily wrapper preserves `last-maintenance` whenever any applicable
live or scheduled synthetic evaluation is pending. All other nonzero child exits
remain failures; a later real failure overrides pending metadata. The wrapper
logs complete stage commands and skips pruning after any report failure,
including a report command with arguments.

Validated, nonempty applicable inputs receive `failure_kind="no_folds"` and
exit 3 for either insufficient issue-time history or expected future test truth.
The first origin needs an issue span greater than `initial_train_days`, plus
usable training data. `awaiting_truth` requires usable training and all otherwise
eligible test targets still future at the dataset snapshot cutoff. Already-due
missing observations, invalid schema, empty matrices, and missing usable training
remain failures. Any positive score output completes that product.

The cutoff comes from the selected inputs' hash-validated manifest: `manifest.json`
for live matrices, `manifest_synthetic.json` for new synthetic builds. Outcomes do
not change merely because wall time passes. Legacy matrices remain scoreable;
without trustworthy metadata, only the short-history exemption is available.
A placeholder `manifest_synthetic.json` left by an unfinished publication (see
[`build-dataset`](#build-dataset)) is refused like a mismatched one: the product
fails with `invalid evaluation snapshot <path>: the publication started at <time> has not committed`
and writes no scores.
Rebuild the dataset/backfill to establish truth maturity. No file modification
time is used as a scientific clock.

Every independent applicable product is attempted. Real failures take precedence
over pending outcomes. Unsupported individual products are skipped before loading
files; unknown selections and entirely inapplicable requests exit 2 explicitly.
Only completed live products may receive new selections from that run, under the
existing gates. Compatible excluded incumbents and their evaluation contexts are
carried forward. Valid pending evaluations still write empty score files.

`pending_evaluations_24h` counts pending backtest invocations or embedded backtest
stages, including the current stage before report. A completed parent does not
count the same evaluation twice. Failed stages contribute one provisional failure
per pipeline until its parent is recorded. Legacy parent-only rows remain readable;
older pipeline-health rows have an unknown (null) pending count. Exceptions always
count as failures, even when pending evaluations also exist.

The daily wrapper reads `[maintenance].synthetic_backtest` from the active
configuration: `auto` (default), `required`, or `off`. On UTC Sundays, `auto`
runs synthetic evaluation when both hourly and daily matrices exist and skips
when both entries are absent in an accessible dataset directory. Broken links,
unavailable storage, partial inputs, and unreadable inputs fail. `required` also fails
when both are absent; `off` skips. Corrupt files fail in the backtest child.
Scheduling-only settings are validated after acquiring the job lock and before
checking the success stamp. Restore ignores synthetic scheduling settings,
rebuilds the dataset and alignment before its backtest, remains live-only, and
never updates the maintenance stamp. Unlike
routine maintenance, standalone `--restore` returns 3 after diagnostics if live
evaluation is pending. CLI `recover` stops at that pending result and returns 3;
neither claims restoration completed.


> rolling-origin backtest over the supervised matrices

| Flag | Choices / type | Default | Meaning |
|---|---|---|---|
| `--methods` | CSV or `all` | `all` | method ids to run; `all` means every registered method. A requested variable whose gate references (`[promotion.references]`, or the defaults) are not all listed prints `warning: promotion cannot elect <product>.<variable> from this run: --methods lacks its gate references …` on stderr, on every run including a skip |
| `--hourly-variables` | CSV | `temp_c,humidity_pct,dew_point_c,wind_speed_ms,wind_gust_ms,pressure_sea_hpa,precip_mm,pop` | hourly variables to score |
| `--daily-variables` | CSV | `temp_max_c,temp_min_c,pop,precip_sum_mm` | daily variables to score |
| `--products` | CSV of `hourly`,`daily`,`minutely` | `hourly,daily,minutely` | which products to backtest |
| `--window` | `expanding` \| `rolling` | `expanding` | training window mode |
| `--source` | `live` \| `synthetic` | `live` | which provenance the matrices must carry |
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | hourly truth semantics |
| `--skip-if-truth-unchanged` | flag | off | skip a live backtest with unchanged scoring inputs, verified scores and required receipts, and compatible approvals |
| `--lab-journal` | path | off | isolated Lab binding JSON for Option B rehearsal; requires `--runtime-journal` ([rehearsal semantics](#rehearsing-managed-local-output)) |
| `--runtime-journal` | path | off | isolated Runtime binding JSON for Option B rehearsal; requires `--lab-journal` ([rehearsal semantics](#rehearsing-managed-local-output)) |
| `--resume-handoff` | flag | off | retry only the latest prepared Lab-to-Runtime handoff without rescoring or advancing statistics ([rehearsal semantics](#rehearsing-managed-local-output)) |

Notes that matter:

- **`minutely` is live-only.** It scores the nine nowcast path constructions, and
  the synthetic archive has no sub-24h leads to score them on.
- **`--source` is a wall, not a filter.** Live and synthetic rows are never
  pooled; mixing raises `MixedProvenanceError`. See
  [Methods: verification §7](../methods/verification.md#7-the-provenance-wall).
- **`--semantics auto`** reads the majority recommendation from
  `artifacts/alignment.json`, falling back to `inst` when no study exists.
  Variables without dual semantics (gust, precip, PoP, daily extremes) always use
  `inst`.
- **`--window`** — `expanding` asks *what do you know?*, `rolling` (180 days)
  asks *what have you learned lately?* Both are reported; they answer different
  questions.
- **`--skip-if-truth-unchanged`** (live only) compares the request, resolved
  truth semantics, code, config, verified truth files, and the historical
  predictors, features and fold anchors that can affect scores. Forecast
  arrivals beyond available truth can leave these inputs unchanged.
    - `artifacts/backtest_skip.json` records a completed flagged run when every
      evaluated product has a compatible approval in scope. Its score files
      are identified by evaluation ID and SHA-256. Live hourly and daily scores
      also require a publication receipt that matches the score's token, product,
      and evaluation ID. Minutely scores have no receipt.
    - A verified match prints `backtest skipped: …` and exits 0. The record
      also notes the election identity (`evaluation.election_identity`: the
      selection code plus `[promotion]` and the `[predict.methods]` pins) its
      scores last elected under. When
      that has changed, the match first prints `promotion policy or selection
      code changed …; electing them again` and promotes from the retained
      scores, on the dataset fingerprint stamped in them, so a `[promotion]`
      edit applies without another fit. The election reads only the score
      files the skip verified, at the signatures verification saw, and only
      their evaluation IDs. Another file in `scores/`, even one sharing an
      evaluation ID (another window, or one without a receipt), is not
      considered. Under `seq_mcs` it bets on fresh, unsaved wealth over
      exactly those rows, not on the stored `eprocess/` wealth that later
      boards advanced. The run prints `retained scores cannot be elected
      again: …` and evaluates afresh in three cases:
      - a verified file changes before it is read;
      - a read fails on a file whose signature changed (a read error on an
        unchanged file is a failure, not a change);
      - the files hold no compatible evidence at all, or evidence the
        catalog rejects for conflicting context metadata.

      Before evaluating afresh, it verifies the retained files again while
      the skip record still holds their digests. A proven-corrupt file is
      quarantined then, before the fit, rather than crashing the fresh run's
      promotion. A file that cannot be read fails the run with the record
      kept for the retry. A read error at the re-election's first read, the
      dataset fingerprint stamped in each file, is classified the same way;
      a file that verifies unchanged but still cannot be read is a failure.
    - Every promotion, a re-election or a fresh one, records what the current
      policy decided nothing for, in the skip record:
      - a slice no method wins (a reference present with no predictions,
        say);
      - a slice whose gate references the evaluation never scored there,
        such as a `[promotion.references]` entry outside the run's
        `--methods`. This is judged per lead bucket and names the references
        the slice's newest evaluation lacks.

      Each label also says what serves the slice instead: `previous approval
      serves` when a compatible approval covers it, otherwise `degraded
      fallback serves`. A slice of a `[predict.methods]` pinned variable is
      left out, since its pin serves. Buckets in the same state share one
      label, such as `hourly.temp_c 12-24h, 24-48h (gate references not
      scored: equal_weight; degraded fallback serves)`. Each run, skips
      included, then prints `warning: the current promotion policy decided
      nothing for …` on stderr with these labels, until a policy decides
      them. The record keeps the slices and their causes, not the labels:
      what serves each slice is judged when the warning prints, against the
      approvals in force then, so a skip after another backtest approved a
      slice names that approval. That judgment is the one `predict` makes:
      one read of the approval ledger, against the current dataset, so an
      approval serving now rejects (a legacy one after the dataset moved on)
      is not named as serving. Each slice keeps the dataset it was elected
      on as provenance. If the approvals cannot be read then, or the ledger
      read reports an unreadable release or listing, the label says `what
      serves it could not be read` and the run goes on. A
      fresh fit of the same inputs would elect nothing either, so this is a
      warning, not a refit.
    - A record without the election field elects once. A miss clears the record and evaluates. Legacy records also trigger
      evaluation, as do missing or invalid receipts. An I/O error reading the
      score or receipt returns a failure and retains the skip record for retry.
      Persistent permission errors and receipt paths that are already nonregular
      when checked require operator repair. Restore access to the affected score
      or receipt and repair any invalid receipt path before retrying. A receipt
      replaced while being read counts as a miss.
    - Proven corrupt retained files and their receipts move into
      `data/scores/quarantine/corrupt-*/`. A legacy score with no saved checksum
      and an ambiguous decoder failure moves with its receipt into
      `data/scores/quarantine/unreadable-legacy-*/`. The backtest then rescores.
      If the saved checksum matches but decoding fails, verification keeps that
      score and receipt in place, checks the remaining scores, then returns
      `retained_scores_unreadable` (exit 1) and retains the skip record. Follow the
      [operator recovery steps](#recovering-from-a-damaged-score-file) if the
      failure persists. If quarantine cannot acquire the score-directory lock,
      backtest returns exit 75 and retains the skip record. The daily wrapper
      passes this flag. Unflagged backtests and `recover` always evaluate.
    - A flagged live run resumes any recorded quarantine attempt before it
      checks the skip record. Pending records are in
      `data/scores/quarantine/.pending/` under the configured dataset. On local
      filesystems that support directory sync, quarantine syncs the record before
      moving files and syncs the moves before removing the record. When directory
      sync is unsupported, the record provides process-interruption recovery.
      POSIX filesystems that reject directory sync produce a warning. A marker
      sync failure or a storage error still stops quarantine.
      Recovery of a pending record requires a real quarantine directory. A
      symlinked quarantine directory with no pending records permits ordinary
      score verification. Recovery syncs possible destinations from earlier moves
      before syncing `scores/`. Recovery verifies the marker's regular-file
      identity when reading, syncing, and retiring it. If a pending record
      cannot be read or changes during replay, recovery checks and syncs the
      real attempt directories before continuing. It skips
      files and symlinks whose names resemble an archive. Archive inspection,
      open, or sync failure during that check stops recovery before it syncs
      `scores/`. During replay, an attempt-specific error permits independent
      attempts to continue once any move to its archive has been synced. Failure
      to sync a shared directory or marker, or to open or sync an archive that
      received a move, stops recovery even if both renames succeeded. Any
      unresolved attempts return `quarantine_recovery_failed` (exit 1) with the
      affected locations. Marker inspection, read, and deletion failures each
      name the operation and include the filesystem error number when available.
      A deletion failure is reported even when the recheck confirms the marker
      changed. If the identity check also fails, the diagnostic includes both
      filesystem errors. If neither tracked file remains, recovery warns when it
      retires the marker. Failure to clean up an empty retired archive produces
      a separate warning.
    - Version 2 quarantine records save a SHA-256 for each tracked file. A
      metadata repair such as clearing an immutable flag can unblock a pending
      move when the hash, device, inode, size, and modification time still match.
      Version 1 records require manual review if the change time of a file still
      in the active directory differs from the recorded value.
    - At the start of quarantine, a nonregular receipt, a receipt that changes
      while being read, or a receipt that cannot be read because of permissions
      stays in place. Publishing the pending record logs a warning that the
      attempt leaves the receipt untracked. A storage read error still stops
      quarantine. If a tracked regular receipt
      changes type during an attempt, recovery reports a conflict. If a score
      disappears before its move, quarantine preserves the tracked receipt in
      the attempt's archive.
    - Historical repair examines archived scores independently and pairs a
      regular orphan receipt with a unique readable publication-token match.
      An undecodable footer in another archive cannot block that match.
      A failed orphan receipt inspection produces one warning per affected path
      per invocation.
      If listing or inspecting potential archive directories fails, repair
      warns with the affected path and the number of regular orphan receipts
      deferred. Those receipts remain in place for a later run.
      On filesystems with directory sync, repair syncs the archived receipt
      and its directory before removing the active copy. Publication uses a hard
      link or an atomic rename that refuses to replace an existing receipt. If
      neither operation is available, repair warns and keeps the active copy.
      A retry can finish from an identical archived copy. Receipts owned by
      pending attempts stay in place. Historical repair can remove abandoned
      receipt stages in a matched archive. Run [`prune-scores`](#prune-scores)
      for a per-path listing and to sweep all archives, including those whose
      active receipts are already gone. Historical discovery, repair, and cleanup
      failures generate warnings. After a lock failure, historical maintenance
      is deferred with a warning if a recheck finds no pending markers. If the
      recheck fails, the diagnostic preserves the lock failure and the recheck
      error. A score-lock timeout in this case returns exit 75.

**Writes** `data/scores/scores_{product}_{kind}_{window}_{evaluation_id}.parquet`.
An unsuccessful live hourly or daily receipt write fails that product and
prevents reuse of the run. The already published Parquet remains available to
readers that can use scores on an exact dataset match.
On live sources it promotes only completed products. Compatible approved choices
survive pending, failed, unrequested, or completed slices without a qualifying
replacement. Score files store null for `NaN` abstentions and infinite point
predictions, with `prediction_overflow` set for either infinity. One marked
prediction excludes the method from automatic promotion, reference fallback, and
renewal on the affected slice or pooled D3–10 evidence. An overflowing reference
can still supply finite paired losses when the full reference set satisfies the
comparison floors. `reference_overflow` applies when restoring the flagged
cases would satisfy the missing floors and available comparisons do not
already reject the challenger. MCS runs on observed losses when the challenger
and every configured reference share at least eight valid times, even if a
reference needs flagged cases to meet its own floors. A rejection on that matrix
keeps its usual gate label. MCS and sequential MCS can try pooled D3–10 evidence
when the fine bucket has no eligible method, a missing comparison matrix, a thin
MCS matrix, or a `reference_overflow` verdict. Pooling can also help when every
reference is present and at least one still falls below its sample or coverage
floor after counting flagged cases. If the pool returns `missing_reference`, the
fine-bucket verdict stands when one exists. The pool can still supply a healthy
fallback when the fine bucket has no eligible method. On `reference_overflow`,
promotion keeps the compatible incumbent and its original evidence if the
incumbent meets serving eligibility in that decision scope. Explicit config pins
continue to serve and are unscored when their latest evidence overflowed. Older
score files without the flag remain
readable without a rewrite. The CLI prints a promoted release ID only when it
creates that immutable release. `approved model release` denotes the first approval of
content left by an interrupted run, and `reapproved model release` denotes content
with an earlier valid approval becoming current again. Unchanged decisions print
retained/unchanged.
Approval events are committed after content publication under one ledger lock;
A → B → A changes approval, while A → A records nothing new.

Current-time `predict` and `publish` read approved releases and never elect
methods, apply promotion-time live gates, or create release files. Elections and
live-gate method changes belong to live backtests. The explicit
library `select_methods` mapping API remains a promotion compatibility adapter;
`promote_methods` returns `PromotionResult(selections, release_id, created,
approval_id, approval_changed, disposition, gate_verdicts, provenance)`. `disposition` is
`none`, `first`, `reapproval`, or `unchanged`; `gate_verdicts` contains typed
measurements independent of content identity. `provenance` captures the diagnostic
batch's immutable dataset/configuration/code identity. Telemetry is written after
the approval lock is released and remains best effort even if publication fails.
`created` means immutable content was created;
`approval_changed` means a new approval event committed. `approval_id` is nullable
for legacy implicit approvals. `load_approved_selections` is the read-only serving
interface. The library prediction marker distinguishes actually loaded approvals
from arbitrary caller-supplied selection maps.

A data-only rebuild can retain approvals when code, configuration, product
sources, exact feature set, and truth semantics still match. Each persisted
selection records its original `dataset_fingerprint`; evaluation contexts also
retain the original dataset, evaluation timestamp, and available training cutoff.
The release's top-level dataset identifies its creation dataset; forecast JSON
identifies the dataset actually used for this issuance. Historical replay keeps
its strict dataset and promotion-time rules. Legacy releases remain readable
using their recorded identity without fabricating missing context. Context-free
legacy approvals are accepted only on their recorded dataset, with matching code,
configuration and truth semantics. New `approval_required` release markers are
outside content identity: managed content without a committed event is ignored.
Legacy `promoted_at` provides an implicit approval; managed events provide ordered
`approval_id`, `release_id`, timezone-aware `approved_at`, nullable `visible_at`, and locked `sequence`
fields in `releases/approvals/`. Serving, incumbent lookup and historical replay
share timestamp validation and reject malformed, naive, and overflowing clocks.
Current managed approvals sort by committed sequence without wall-clock eligibility
checks. A corrected clock cannot restore an older decision. Historical readers
require publication, approval and visibility clocks within the cutoff. New events
set `visible_at` to the maximum of actual commit time, stored content publication
time, and preceding managed visibility floors. Older events derive the same floors
in sequence order without modifying artifacts. Actual clock readings remain in
`approved_at`; a valid reapproval can precede the stored publication clock.
Implicit legacy approvals retain publication-time eligibility behind managed events.
One immutable snapshot is shared throughout promotion and each dashboard render.
Explicit reader `as_of`/report `now` queries use historical visibility; operational
retention always protects current approval state. First versus repeated approval
is determined from committed history, independently of historical eligibility.
`active_release.json` still records the locally served document.

For isolated journal rehearsals, `lab_catalog.generation` retains one object
set per dataset fingerprint. A repeated build with identical files keeps the
first restorable manifest and records the new metadata in `dataset-captures`.
Lab registration requires a live score file and its matching publication
receipt. Keep synthetic scores in the separate synthetic workflow.
When a run unwinds on cancellation it records a terminal outcome. After a
process death, fence the former writer with `Journal.advance()` before
calling `lab_catalog.reconcile_interrupted_runs` on the new binding.

Use `lab_catalog.transfer` to validate the selected Lab approval and record
its arrival on Runtime. A historical Runtime snapshot cannot choose it until
both the approval's visibility time and the local receipt time have passed.
Future cutoffs are clamped to the current clock. Pass `simulated_at` only
for isolated offline rehearsals with a controlled clock. Simulated arrivals
are marked in the activation record.

Dashboard lineage and retention fallback use this same approval order. Active or
recently served legacy references can separately protect scores even when their
clock cannot authorize serving; unreadable referenced artifacts suspend pruning
with an explicit reason. New release objects default to `approval_required=True`;
missing fields in stored JSON retain legacy interpretation.

Churn rows retain content publication time in `from/to_promoted_at`. Nullable
`from/to_approved_at`, `from/to_approval_sequence`, approval IDs, and
`clock_schema_version=2` identify approval transitions. Old rows are normalized in
memory using their event IDs and available immutable content; unrecoverable clocks
stay unknown. Historical artifacts are not rewritten. Dashboard grouping and detail
selection use transition identity, with managed sequence ordering, so repeated
A → B transitions remain distinct and report reruns remain idempotent.

Each selection adds nullable `training_cutoff`. Contexts sharing an evaluation ID
merge compatible selected-variable semantics after validating identity; unused
historical contexts are removed first. Known context-free legacy evaluation IDs
remain in the reference list. Newly evaluated selections require context.
A per-selection `legacy_context_missing` marker is inferred only through the
accepted context-free legacy path. Marked slices stay restricted to their exact
dataset and never borrow another variable's context. The old literal `"unknown"`
evaluation placeholder loads as absent provenance. Raw context APIs always validate
conflicts; a typed validated-context set permits one merge during promotion.
Conflicts return 1 with `failure_kind="promotion_evidence_conflict"`, evaluation ID,
field or variable, and both values. Missing required context or an invalid point
score board in selected live evidence returns 1 with `promotion_evidence_invalid`.
Invalid board diagnostics identify the evaluation, slice, and validation error.
Each slice is validated before elections and before pooled daily gates. Both
failures preserve completed scores and current approvals. Routine maintenance
continues truth-QC and report when evaluation succeeds, returns failure, and
preserves the success stamp. Recovery stops at the failed backtest. Summaries are
recomputed from the selected slices' available cutoffs; a legacy aggregate cutoff
is not assigned to individual slices whose cutoff is unknown.

Build manifests add `truth_snapshot_at`, captured before the observation read.
`created_at` remains publication time. Synthetic truth and causal features share
one observation snapshot, and virtual synthetic issue times may be later than
either clock. Only a trustworthy truth cutoff can establish `awaiting_truth`.
Legacy manifests with only `created_at`, absent cutoffs, and malformed maturity
clocks permit positive scoring and valid short-history pending outcomes, but
cannot exempt mature zero-score output. Malformed manifests, hash mismatches,
corrupt matrices, and required schema errors remain failures. A sensor without
usable training does not veto another eligible slice awaiting future truth;
all-unusable training and overdue missing truth remain failures.

All products write compact score batches incrementally, with at most 65,536 rows
per batch/row group. The writer closes a temporary file before atomic publication;
a handled failure or interruption preserves an existing destination and attempts
to remove the temporary file. Disposal makes one zero-wait directory-guard
attempt. Contention or cleanup errors can leave a payload and/or lease companion
even after a handled failure or successful publication. These leftovers, like
those from abrupt termination, are eligible for a later backtest or `prune-scores`
recovery pass. Recovery is best effort and may defer work when coordination is busy.
Each writer leases its own private stage at
`.score-stage-v1.<score filename>.<16 lowercase hex>.tmp`, with a `.lease`
companion held through producer closure and atomic publication. Independent
files can be written concurrently in the same directory. Concurrent writers to
the same destination retain atomic last-replacement-wins semantics.

The persistent `.score-stage-v1.lock` coordinates only allocation, publication
and removal; it is never held during fitting, prediction or bulk writing.
Nested calls in the same process/thread share this short guard, including through
directory aliases. Each coordination acquisition waits at most **60 seconds**;
allocation and publication have independent budgets, so their combined waits
can approach **120 seconds**, excluding computation and other locks. Contention
that times out allocation or publication produces a score-specific diagnostic and exit code
**75** (`EXIT_CONTENTION`) from `backtest`, `maintain` or `recover`, releases
the pipeline lock and suppresses promotion. This is not a total command timeout.
A failed follow-up coordination probe after a product error returns 1 with
`failure_kind="score_coordination_probe"` and both primary and probe diagnostics.
Unknown ownership stops remaining score writers and suppresses all promotion;
this diagnostic is never treated as a product-local failure or pending evaluation.

Directory-guard release failure during startup recovery or an uncommitted write
returns **1** from these commands, with
`failure_kind="score_coordination_release"` and the diagnostic in the run journal's
`error_detail`. Startup recovery reports completed cleanup and partial counts/bytes,
then stops before invoking product writers. Writer failures close owned producers;
both paths release the pipeline lock and suppress promotion. Ordinary housekeeping
failure after publication remains a warning and does not turn a committed write
into failure. Any guard-release failure marks the directory by process/device/inode
identity until process exit. Later acquisitions in that process, including from
another thread or directory alias, immediately raise the saved release diagnostic
instead of waiting 60 seconds or returning 75. A fresh process has no such marker;
it still contends normally with any OS lock that remains held. Fork children reset
both the failure registry and its mutex. If the final product commits and only its
guard release fails, the warning alone does not fail backtest or suppress promotion.
Warnings
retain secondary exception notes and distinguish release attempts, retry outcomes
and the lease's final reported ownership state (`still held`, `reported released`
or `not held on entry`), together with whether companion removal completed.
Cleanup never waits behind another writer. Readers remain lock-free.
SIGTERM behavior is unchanged; SIGTERM, SIGKILL and OOM leftovers use next-run
recovery. Product-owned matrices and score generators are released before
the next product and before promotion. New score rows store NaN and infinities
in point predictions as null. The truth row still contributes to the coverage
denominator. The batch limit is internal.
Library callers of `run_backtest`/`run_minutely_backtest` still receive a complete
DataFrame; model fitting and fold plans retain their existing working sets.

---


### Approval publication compatibility

`promotion_publication_failed` covers expected release/event I/O, JSON and clock
validation errors; `promotion_snapshot_stale` rejects an election made before a
newer reservation appeared. Both preserve product diagnostics. Successful
evaluations permit maintenance truth-QC/report to continue with failure status;
real evaluation errors still stop maintenance, and no failure advances the stamp.
Readers ignore unknown additive event keys. Pre-#79 binaries need a reader
compatibility backport before rollback because their event constructor rejects
`visible_at`. Existing artifacts are never rewritten. Historical visibility floors
are deliberately conservative and uncapped; inspect the earliest elevated event
when a historical query excludes later approvals. Correcting the host clock fixes
current sequence-based serving, but does not rewrite historical visibility.

## `maintain`

> run the scheduled live maintenance transaction under one pipeline lock

| Flag | Choices / type | Default | Meaning |
|---|---|---|---|
| `--methods` | CSV or `all` | `all` | method ids passed to the live backtest |
| `--hourly-variables` | CSV | same as `backtest` | hourly variables passed to the live backtest |
| `--daily-variables` | CSV | same as `backtest` | daily variables passed to the live backtest |
| `--products` | CSV of `hourly`,`daily`,`minutely` | `hourly,daily,minutely` | products passed to the live backtest |
| `--window` | `expanding` \| `rolling` | `expanding` | training window passed to the live backtest |
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | hourly truth semantics passed to the live backtest |
| `--skip-if-truth-unchanged` | flag | off | passed to the live backtest (see `backtest`) |
| `--truth-qc-days` | int > 0 | `30` | neighbour history passed to truth-QC before report |

The source is always `live`. The command waits for `pipeline.lock`, then runs
`build-dataset` → `backtest --source live` → `truth-qc` → `report` while holding
that one lock. Build or backtest failure stops the pipeline. A handled truth-QC
failure is recorded before report starts and permits report to finish; report
failure retains its partial-output behavior. Maintenance returns the first
nonzero stage result, even if report succeeds. Unexpected exceptions still
propagate and stop the pipeline.

When truth-QC succeeds, report uses its refreshed artifact. A failed refresh
leaves the previous `truth_qc.json` unchanged, so report may use an older verdict
or have no verdict yet. Check the run ledger for the truth-QC stage result; a
completed report or refreshed dashboard does not mean maintenance succeeded.
The cross-check panel shows retained verdict freshness and the latest failed
refresh: amber after failure, beyond 48 hours, or when refresh time is unknown;
a latched drift verdict stays red. Successful refreshes clear older failures.

---

## `verify-attribution`

```bash
uv run grounded-weather-forecast --config config.toml verify-attribution \
  --forecast /path/to/runtime/publish/last-good-forecast.json
```

Checks, slice by slice, that a served forecast carries the approvals it
should. A document's top-level `release_ids` is the union over its points, so
one attributed point makes it non-empty while whole products serve without
their approval. This command reads only; it writes nothing, not even its own
row in `runs.parquet`.

- **Expected slices.** The newest approved release under
  `[artifacts].dir/releases`: the release the approval event with the highest
  sequence names. Each of its slices that serving can emit counts: hourly
  buckets starting below 96 h, daily buckets starting below lead day 10, and
  minutely slices whose approved method is a `minutely_*` construction (any
  other minutely approval leaves the anchored hourly path in place).
  Compatibility is not filtered: a slice whose approval the running build
  cannot honour shows up as served without it.
- **Served values.** Every non-null value in the document, assigned to its
  slice by the lead buckets serving uses: hourly by `lead_hours`, daily by
  `lead_days` (`D1` covers lead days 0 and 1), minutely by `minutes_ahead`
  (five buckets, `0-5m` to `45-60m`).
- **Per slice.** Values that carry exactly the approval's release ID are
  attributed. In an expected slice, a value without one is accounted for
  only when it is one of these overrides **and** its point's
  `replaced_release_ids` names that release (see
  [Forecast JSON](forecast-json.md)); a replaced release on any other method
  is a problem. Serving records it when one of these overrides stands in for
  an approved value:
  - a rainfall reconciliation (`hourly_rainfall_sum`,
    `rainfall_accumulation_floor`, `hourly_rainfall_probability_floor`,
    `observed_daily_occurrence`, `minutely_rainfall_floor`,
    `hourly_rainfall_fallback`), which drops the release it replaced;
  - the rainfall safeguard (`rainfall fallback: …`);
  - a row fallback (`degraded fallback: … gave no value for this row`);
  - in a minutely slice, `anchored_hourly_blend` or `minutely_interp`, where
    serving left the approved construction unapplied: the hourly path was
    already anchored, or no observation was fresh enough. The reason says
    which (`approved minutely plan … not applied: …`).

  The same override without that release is also what serves a slice whose
  approval was lost, or whose minutely plan never loaded, so it is a
  problem. A value a `[predict.methods]` pin chose (`pinned in config`, or a
  row fallback, cold start or skipped plan of a pinned method, whose reason
  names it as `<method> (pinned)` or `pinned minutely plan <method>`) is
  accounted for without one, but only when the config pins that product and
  variable to that same method and serving honours the pin; a value another
  pin chose fails as `pinned <method>, config pins <method>`. A value a
  rainfall safeguard or reconciliation then replaced keeps the selection it
  overrode in its reason after `; original selection: <method>: <reason>`;
  a pin found there is checked the same way and counted under the
  override's name. A reconciliation recorded before the method was kept
  (`; original selection: pinned in config`) cannot say which pin chose it,
  and fails. Slices outside the approval are
  listed with the methods that served them, and fail only when they carry a
  release ID.
- **Problems.** An approval ledger entry that cannot be read or is invalid;
  a newest approval event whose release is missing, unreadable, or not the
  release serving would use; a newest release with selections that do not
  parse, or none that do. Each would leave the check comparing against an
  older or partial approval. Also: no approved release; an expected slice
  with no served value (a null value does not count); a value carrying any
  other release ID; or an unattributed value in an expected slice that the
  rule above does not account for, such as the whole-slice fallback `no
  backtest evidence for this slice`.
- **History.** `[predict] history_path` must hold the document for its
  issue as one numbered revision whose rows are exactly the document's (as
  `predict` would append it), every one recorded with this checkout's
  `evaluation.serving_identity()` as `serving_build`. Rows of several
  revisions that together match do not count, nor do rows written before
  revisions were numbered, which cannot say which document or build wrote
  them (`recorded only in rows written before revisions were numbered`).
  Other revisions of the issue, by any build, may sit beside it. The issue's
  archive in `served_forecasts/` must also hold this document (`no archive
  for …`, `the archive for … holds a different document`): history rows do
  not keep `replaced_release_ids`, so only the archive shows the override
  provenance was stored. And it must hold the very text that revision
  recorded: each new revision records the SHA-256 of its archived document
  as `document_sha256`. A reissue with the same rows appends no revision
  but may replace the archive with different text, a replaced release say,
  which another build's revision would otherwise vouch for (`the archive
  for … holds a document that no revision by … recorded`). A revision
  written before the digest was recorded proves nothing (`revision N of …
  records no document digest`). The digest and the comparison come from
  one read of the archive, so a publish in between cannot pair one
  document's digest with another's text. A `--now` replay or an exact reissue
  appends no rows, and rows written before builds were recorded carry
  none, so run it on a fresh issue's `predict`.

It prints one line per slice (approved or not, served and attributed counts,
then overrides and unexplained values), the history line, and the problems on
stderr. It exits 0 when there are none and 1 otherwise, including when the
forecast, the approvals or the history cannot be read, and when a point of
the forecast holds a value of the wrong shape (`values: null`, say).

`uv run python scripts/check_precip_cutover.py --config config.toml --out DIR
[hourly] [daily]` is the cutover's precipitation fit check
([runbook](../launchd/runtime-cutover.md)). It reads the live hourly and
daily matrices once, under the dataset lock, and only when every live
dataset file matches the one `manifest.json` whose fingerprint names the
dataset; a mismatch, or a dataset without a manifest, stops it before any
scoring. It then backtests the rain amount of each product with every
registered method, once with the damped blend's residual α fit and once
fitted to the served expression, writes both score sets into `DIR`, which
it creates and which must not exist yet, and elects every slice under `mcs`
with the configured references. Every score row must carry the current
dataset fingerprint, config fingerprint and code identity; a product whose
backtest returns no rows has none to check (missing hourly slices stop the
run below). The receipt's identities also name the election identity
(`[promotion]`, the `[predict.methods]` pins and the selection code), which
the config fingerprint leaves out by design, both as the experiment elects
(under `mcs`) and as deployed (`deployed_election`, under the configured
rule, which production selection reads). Before the verdict, it takes the
dataset lock again and checks every live file against the manifest, as at
the start, checks that the `--config` path as given still names the file
it named at the start, whose checkout's dataset it verified (a symlink
moved to another checkout is a reason, even when both configs read alike),
reads the config again through both the path as given and that file (its
config fingerprint and both election identities must be unchanged), then
checks where the path leads once more, so a switch just before the reads
is seen too; only a switch after that last check, before the receipt is
written, is not: do not switch the config while the check runs. It also
reads the script's own bytes: a dataset
rebuilt or half-published during the fits, a manifest or config that cannot
be read, a config whose scoring or election settings changed, or a script
replaced or removed during them stops the run with that reason, as does a
receipt that cannot be written. Only then, still holding the lock so
nothing can publish in between, does it write
`DIR/elect_fits_identities.json`, last and atomically: those identities,
the SHA-256 of the script's bytes that ran (the script digests its own file
and runs exactly those bytes; the served-expression fit is the script's own
code, which the code identity leaves out), the products, and the SHA-256 of
each score file it wrote. `--scores DIR` instead
re-elects the files an earlier run wrote, writing nothing there: each file
is read once and parsed from the bytes checked against the receipt. Exactly
one of `--out` and `--scores` is required; with no product named it checks
both. It exits 0 (`PROCEED`) only when every served hourly rain slice (each
hourly bucket starting below 96 h: `0-1h` to `48-96h`) is elected by both
fits on shared cases, the served-expression fit moves at least one of them
to a method with a higher shared-case MAE, and the scores are bound to the
current identities. It exits 1 (`STOP`) for an unverified live dataset; a
slice missing from either fit, elected by neither, or without shared cases;
no moved election; score rows of another dataset, config or code; a live
dataset that changed or cannot be verified at the end, a config or a
script that changed during the run, or a receipt that cannot be written; a
receipt
of other identities, another version of the script, or another format; a
score file whose bytes differ from its receipt's digest; or saved scores the
receipt or directory does not cover. It exits 2 (`UNCHECKED`) when the rule
passes on saved scores without a receipt, which nothing binds to this
script's fit; that is not a cutover result. Daily slices are printed and
never decide.

---

## `verify-served`

```bash
uv run grounded-weather-forecast --config config.toml verify-served
```

Scores `[predict] history_path` against QC-filtered station observations and
appends qualified cohorts to `artifacts/history/served_quality.parquet`. This
command runs independently of the pipeline lock, backtest score files, and
model approval updates, so a long or interrupted maintenance run need not
delay realized-quality evaluation. It uses the quality ledger's own lock and
atomic replacement. It does not change schedules or start automatically.

Each successful station read can also refresh `station_collection.json` under
`[artifacts].dir`. The operator daily report uses this receipt when it cannot
read a WAL-mode station database directly. It ages the receipt's latest
observation against `--as-of` with the 120-minute observation limit, so a
receipt that stops being refreshed turns stale. The report names the check time
(`receipt_checked_at`) and distinguishes collection age from station age at
forecast issue. The dashboard's Station observations panel applies the same
120-minute limit to collection age, which allows for this command's hourly
schedule, and requires the observation used at issue to be under 30 minutes old.
The backtest section lists each served product's evaluation IDs, age, carried
selections, and latest scored forecast when recorded.

Each cohort retains its served release, dataset, method, variable, truth
semantics, product and lead bucket. At least five matched forecasts are
required for a ledger row. It records distinct valid times and days for all
point matches and separately for usable interval pairs. New cohorts without
usable bands have zero interval counts and null coverage, miss rates, and
median width. Legacy interval fields are null.

The command writes `served_intervals.md` under `[reports].dir`. Local forecast
history and confirmed Open Sun coverage appear in separate tracks. Each track
pools the last 30 days of issues and breaks coverage out by lead and release.
Fewer than seven observed local days gets a `thin` marker and no confidence
interval. The public track scores explicit ordered p05/p95 bounds for hourly
temperature in Fahrenheit and humidity in percent. An empty public track
reports pending evidence. A warm run scans file metadata across the archive and
fully decodes new or changed files and the selected publications in the scoring
window. A cold rebuild also decodes historical records. If a window record is
unreadable or invalid, verification tries the next publication for that issue
and removes the failed record from the cache until it can verify it again.
If the index cannot be updated, the command prints
`public forecast index not updated` and still completes. See [served interval calibration](../methods/verification.md#served-interval-calibration).
Standalone verification
initially leaves `backtest_mae` and `mae_gap` null. A later `report` can complete
the comparison when its start time falls on the same UTC day and its recorder
code and config fingerprints match the first sample. The first write
determines the cohort's live metrics and forecast count. Reruns print the
number of forecasts verified and the number of new cohorts added. Later dates
can record newly matured forecasts.
Invocation status is recorded in the runs ledger.

Exit **0** covers completed verification and pending results. A pending result
names the configured path when served history is missing, or explains that
fewer than five forecasts matched per cohort. Neither changes the ledger.
Exit **75** means the ledger sidecar lock stayed busy. Exit **1** reports invalid
inputs or other read and write failures. An unreadable existing quality ledger
is preserved and reported.

### Recovering an unreadable served-quality ledger

Use the path reported by `report`, under the configured artifacts directory.
First rule out a temporary I/O or access problem. If the file is damaged,
pause any concurrent `report` or
`verify-served` writers and move the damaged Parquet to a dated recovery path.
Restore a readable backup to the original path if one is available. Otherwise
leave the original path absent so that the next successful `verify-served`
creates a fresh ledger. Resume the writers after checking the ledger is readable.
Keep the damaged copy for investigation. Old daily snapshots and comparison
attribution cannot be recreated from a fresh verification run.

## `import-public-forecasts`

```bash
uv run grounded-weather-forecast --config config.toml import-public-forecasts \
  --public-repo ./open-sun-archive --push-log /path/to/predict.log \
  --since 2026-12-12T00:00:00Z --until 2026-12-15T00:00:00Z --dry-run
```

Import from a local Open Sun Git repository whose `origin` URL matches
`[reports.publication].remote`. The repository must already have the commit
objects from the historical push log. Open Sun can replace the data branch
with an unparented commit, so its current tip alone may omit those objects.

`--since` is inclusive and `--until` is exclusive, by forecast issue time.
Use timezone-aware timestamps and a window of at most 30 days. The command
verifies logged commits, branch, issue, and status against the exact
`forecast.json` Git blob and reports accepted, duplicate, missing, and rejected
entries. `--dry-run` writes no archive entries. Repeating an import leaves
existing commit records intact. Missing or rejected entries produce exit 1.
Recognizable push lines with unreadable or invalid issue times count as rejected
because their window cannot be determined. For pushes in the requested window,
undecodable status, commit, or branch fields also count as rejected. The
importer skips pushes with known issue times outside the window before checking
the remaining fields. Undecodable bytes in unrelated lines or after the branch
field are ignored. A carriage return ends a log line, as a newline does, so a
push line written after progress output is still read.

## Morning temperature evaluator

```bash
uv run python scripts/evaluate_morning_temperature.py --config config.toml \
  --publish-log /path/to/open-sun-publisher.log --end 2026-12-15 --days 30 --out study.json
```

Supply `--publish-log` once per current or archived **Open Sun publisher** log.
The evaluator selects valid issue times from successful `published … (ready) as …`
or `published … (degraded) as …` entries and joins them to the local served
archive. If none of the supplied logs contains a recognized successful push with
a valid timestamp, it exits 2 and writes no report.

`--config` defaults to `config.toml`. `--end` is an exclusive date in the
station timezone and defaults to the current local date. `--days` is a positive
count of mornings and defaults to 30. An earlier, equally long window selects
the provider baseline. `--out` writes the report to a file. Omit it for JSON on
stdout. See [morning temperature evaluation](../methods/verification.md#morning-temperature-evaluation)
for the study rules.

## `report`

Use `report --lab-journal BINDING` for a read-only decision report on
an isolated Lab. BINDING is a private JSON file from `lab.binding("lab")`
with absolute path, station, database ID and writer generation. This mode
prints the last committed decision summary (position, cutoff, approval, and
per-slice choices) to stdout.
It bypasses configuration loading, re-election, the invocation ledger,
statistical updates and the legacy report files. The recorded truth semantics
apply; passing an explicit `--semantics` other than `auto` returns 2. An absent
decision, stale binding, SQLite error or unreadable file returns 1; lock
contention returns 75.
Without the flag the existing report command is unchanged.

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | hourly truth semantics for approval lookup (must remain `auto` with `--lab-journal`) |
| `--lab-journal` | path | off | print the last committed decision from an isolated Lab binding without mutating state |

The Lab records the evidence cutoff separately from the approval time.
`lab_decisions.promote` rejects a future cutoff. Operational approvals
take their time from the clock at commit. Offline rehearsals can explicitly
pass `simulated_at` to record a simulated time. To recompute an election
with `lab_decisions.replay_decision`, restore the original dependency lock,
including the recorded Polars version, along with the retained dataset
and score objects. See [Lab checkpoints and scoped elections](../methods/model-selection.md#lab-checkpoints-and-scoped-elections).

> render leaderboards and correlation reports from scores

`--semantics {auto,inst,mean}` selects the hourly truth semantics for the current
approval lookup, using the same per-variable resolver as `predict`. The default
is `auto`. `maintain` and `recover` forward their requested semantics to the
report stage. The live Markdown and dashboard identify the chosen setting.

Each live score file retains its own self-verification section. For the
dashboard ledger, `report` verifies served history once and uses one UTC start
time for all products. A cohort with a release ID uses that release's recorded
live evaluation and exact scored slice. A cohort without a release ID uses the
latest live evaluation for its product and dataset with matching recorder code
and config fingerprints. A missing exact score leaves the comparison pending.
`report` records the backtest evaluation identity alongside the comparison,
preserves the first live metrics, and warns once if it cannot update the ledger.
Dashboard H3 uses comparisons with recorded evaluation provenance.

When a live score file is unreadable, disappears after listing, contains an
invalid score board, or fails comparison ingestion, `report` leaves new
backtest comparisons for that product pending for the run. H3 shows the
affected product, score filename, and reason. Realized quality, unaffected
comparisons, and available leaderboards can still be written. A successful
same-day retry can complete the pending rows. Empty boards and readable legacy
boards without an evaluation ID can still produce reports. Those legacy boards
provide no comparison evidence. An unreadable file and a readable board with
invalid score contents have distinct diagnostics. Both return exit 1 after
partial output. A comparison-only failure warns and allows exit 0.

A recalibration A/B failure names the score file on stderr and in dashboard H4,
omits that file's
A/B section and verdicts, and returns exit 1 after writing the available
leaderboards, promotion comparisons, e-process updates, served comparisons,
and dashboard.

Scorable rows accept finite point predictions or nulls. A null prediction
counts as missing for point metrics. The per-slice leaderboard counts flagged
overflows separately in `n_overflow`, including methods with zero usable answers
and no MAE. The aggregate leaderboard lists methods with recorded overflow after
ranked methods, and the dashboard and quality ledger carry the counts. The report
fills missing ledger counts from matching retained score files with recorded flags.
It records `n=0` for overflow-only slices with a board row. When a retained
score file proves that a slice had null truth semantics, the report uses the
instantaneous default to repair matching ledger rows' recent metrics and
remove duplicate placeholders. Repair requires matching evaluation and
provenance and preserves the original recording time and full-window metrics
of a canonical row.
Best-MAE benchmarks and H1 exclude flagged methods. H1 labels points affected
by unknown overflow counts as unverified and shows a marker when a series has
only one value. Its amber trend uses verified points and requires the latest
point for that series to be verified. The quality delta
compares verified slices shared by the two newest live evaluations with
recorded MAE for the selected product. A slice's best MAE there comes only from
methods scored on at least 80% of that slice's largest case count. Methods with recorded overflow cannot
win automatic promotion on that evidence. A stored `NaN` or
infinity in `y_pred` makes the file an invalid score board.
In the quality history section, `dataset/` in a score path refers to
`[dataset].dir` in the active configuration.

The per-slice gate results include the score board's `gate_method_id`. Live boards
also show the `approved_method_id` and `approved_evaluation_id` from the current
compatible approval snapshot. The report captures this snapshot at startup and
shares it with the dashboard. The dashboard captures its freshness and
generation time when it collects the rendered data. **Approved-method backtest
gaps** compares the approved method's MAE with the clean minimum for the same
board and fine bucket.
The report lists gaps above `[promotion].report_gap_threshold`, including positive
gaps over a zero minimum. Missing or overflowed approved scores leave the gap blank.
An approval lookup failure emits one warning on stderr, marks the gap section
unavailable in live Markdown, and appears in dashboard Zone D. The command
writes the available boards, ledgers, and dashboard before returning exit 1.

Gate rows retain `decision_gate` and expose `board_minimum_ineligible` plus
`evidence_scope` (`slice` or `pooled_D3-10`). `gate` preserves the causal
statistical rejection; eligibility is inferred only without a statistical gate.
Retention and winner-bias correction use the canonical decision and exclude
reference fallbacks and pooled selections. Rule-comparison `mcs_gate`/`seq_gate`
show those decisions, with matching `_scope` and `_board_minimum_ineligible`
columns. Sparse board minima cannot change a rejected challenger's fallback.
For every readable scores file, the command builds the
leaderboard, applies BH and e-BH multiplicity control, updates the e-process
store, computes promotion gate results and winner's-curse corrections,
scores served forecasts against realized truth, and detects drift.
It completes missing backtest comparisons on matching same-day served-quality
rows. If that ledger is unreadable or cannot be updated, `report` warns,
preserves the existing ledger, and continues generating its other outputs.

**Writes** into `[reports] dir` (default `reports/`) and `[artifacts] dir`:

| Output | Contents |
|---|---|
| `reports/leaderboard_{product}_{source}_{window}_{hash}.md` | per-slice leaderboards |
| `reports/drift.md`, `artifacts/drift.json` | provider drift alarms |
| `reports/correlation_{variable}.md` | provider error correlation and $k_{\text{eff}}$ |
| `reports/pipeline_health.md`, `reports/selection_churn.md` | operations |
| `reports/dashboard.html` | the nine-zone offline console |
| `artifacts/eprocess/`, `artifacts/history/` | evidence ledgers |

`reports/dashboard.html` is fully self-contained — CSS, vendored Chart.js, and the
data payload are inlined — so it opens from `file://` with no server. See
[Operator dashboard](../dashboard.md).

Dashboard trend lines mark a series with one finite value. A single-label
reference guide keeps its horizontal tick on hover and uses a dashed line when
there are multiple labels. F2 stacks selection reasons in a bar for one served
date and in an area chart for multiple dates. H1 and H6 rank up to eight series
within the last 60 evaluation dates and prioritize current problems. Both
assess each variable's latest live attempt. A partial run leaves omitted
variables' prior assessments in effect until they expire. H6 assesses coverage
by product, variable, and method. It counts all interval series in the 60-date
window and all current off-target series, even when they fall outside the chart.
A reported interval, including a non-finite result, establishes a 72-hour
expectation. The first inferred gap within that window starts one fixed 72-hour
grace period for chart gaps. A usable run that omits a method preserves its
deadline and removes it from inferred attribution until a recorded return.
By default, the first recorded miss starts a separate 72-hour notice if the
method reported an interval at most 30 days earlier. Missing results during
the notice can update its date. A new interval report or a pause of more than
72 hours between recorded attempts allows a new notice within the same 30-day
lookback. H6 shows **Coverage unconfirmed** when the report is more than 72
hours old. A subset run preserves notices for omitted methods until they
expire or coverage returns. Set an override in
[`[dashboard.interval_expectations]`](configuration.md#dashboardinterval_expectations)
to renew a series' notice after each miss or disable missing-interval notices.
When the quality ledger contains live series, H6 lists overrides that match no
retained live series. An unmatched override sets H6 to `info` unless coverage
warrants amber. **Interval overrides without a dated evaluation** lists keys
seen only in undated live rows. A dated live attempt clears the note for its
series. The note has no effect on panel status. H6 shows **Evaluation failed**
for a fresh total failure when it has interval evidence from the
preceding 72 hours and no active method notice covers that evaluation. A
required method in the most recent usable evaluation within 72 hours also
counts as interval evidence. On amber,
the off-target reason appears first. **Earlier gaps** lists breaks on the
rendered chart, including breaks superseded by the latest displayed notice.
A break from an evaluation listed under **Evaluation failed** stays on the
chart and is omitted from **Earlier gaps** while that failure is displayed.
The incomplete-evaluation legend suffix requires a plotted break for that
evaluation. Both panels name current issues
outside the chart and date stale evidence within the 60-date window. H1 needs
two verified points with matching configuration, truth semantics, backtest
window, and bucket coverage. Assessment
keeps the final evaluation per scope and date. The chart shows the latest point
per series and date across scopes. A lost bucket leaves a gap until recovery or
two consecutive evaluation dates confirm a revised set. A recorded failure
restarts confirmation even if a later run on the same date omits that bucket.
H6 can turn amber once the window
contains two dates with usable coverage. The lines bridge ordinary missing dates
and break at incomplete dates and verification boundaries.

PIT and PoP reliability failures appear as amber warnings in their respective
dashboard panels. Successful leaderboards, winners, and other calibration
diagnostics remain available; a calibration-only failure does not mark live
score evidence unusable.

Missing score files, including deletion between listing and loading, are skipped
as absence. Corrupt, mixed-provenance, and permission/I/O read failures are named
on stderr and in dashboard warnings; readable files still produce their reports.
After writing available outputs, `report` returns **1** if a genuine read fault
occurred or no score file loaded successfully; otherwise it returns **0**. A
readable empty score frame counts as successfully loaded. Failures outside score
loading retain their existing behavior. A failed report prevents maintenance
from pruning against an incomplete catalog.

### Recovering from a damaged score file

Use the basename and error on stderr or in the dashboard to identify the fault.
For a matching-checksum decoder failure, first check whether restoring a
compatible reader makes the scores readable. If the score is unusable, wait
until the pipeline is idle and move the score and any associated `.receipt.json`
out of `<dataset dir>/scores` into a recovery location. Keep both files for
diagnosis. Clearing `artifacts/backtest_skip.json` alone leaves the unreadable
score in the catalog used by promotion and report.

For `quarantine_recovery_failed`, start with the marker path under
`<dataset dir>/scores/quarantine/.pending/` in the diagnostic. Check the active
and archive locations named by the marker. Restore directory access or clear
the permission or file flag blocking the recorded move. If an unreadable marker
triggered an archive scan, restore access to any archive named in the diagnostic
before retrying. A version 1 marker that
reports a changed `ctime` requires manual review because it predates
the saved hashes. Preserve the marker, score, receipt, and any archived copies
while investigating that case, an unreadable marker, or a conflict with a
replacement file. Once you have resolved the file placement, move an unusable
marker out of `.pending/` while the pipeline is idle so the next run can verify
the active scores. Finish pending version 2 markers with the new runner before
rolling back to a runner that reads only version 1.

Rerun the original live backtest request with `--skip-if-truth-unchanged`,
including its window and semantics. For synthetic data, rerun
`backtest --source synthetic` with the original request. Then run `report` to
regenerate compatible evidence and confirm the read fault is gone. Keep release
and evidence-history artifacts intact.

`prune-scores` manages retention; it does not repair corrupt scores. It protects
the newest files and skips evaluations that were never cataloged, so repeated
maintenance is not a substitute for this manual recovery. Automatic score
quarantine is part of flagged live backtests.

With `[promotion] rule = "mcs"` or `"legacy"`, report and dashboard share completed
score summaries, loading each score file once and releasing its full frame
before the next file. Report tables retain BH/e-BH enrichment; the dashboard
retains the raw leaderboard. With `"seq_mcs"`, the dashboard independently
collects scores after all report wealth updates are persisted, retaining two
full loads per file so every evaluation uses the final wealth state.

---

## `alignment`

> study truth semantics per provider; write alignment artifact

No flags. Measures, per provider and variable, whether that provider's hourly
values track instantaneous truth or interval-mean truth, and writes an $n$-weighted
majority recommendation.

**Writes** `artifacts/alignment.json` and `reports/alignment.md`.

Run this before relying on `--semantics auto`.
[ADR 0003](../adr/0003-empirical-truth-semantics-calibration.md) explains why the
convention is measured rather than assumed; the stakes are roughly 1 °C of
manufactured bias.

---

## `backfill`

> fetch archived forecasts into the synthetic supervised matrix

The cold-start escape hatch: you cannot ask a provider what it predicted last
Tuesday, but a few open-data archives publish their own history.

| Flag | Choices / type | Default | Meaning |
|---|---|---|---|
| `--provider` | `open_meteo` \| `dynamical` \| `open_meteo_ensemble` | `open_meteo` | which archive to read |
| `--models` | CSV | the provider's config list | models to fetch; a model named twice, here or in the config, is fetched once |
| `--start` | `YYYY-MM-DD` | the provider's config `start_date` | first valid date (`open_meteo`) or first initialization date (`dynamical`) |
| `--end` | `YYYY-MM-DD` | yesterday | last valid / initialization date |
| `--chunk-days` | int | `90` | days per request (`open_meteo` only) |

Providers differ in what they can give you:

- **`open_meteo`** — the Previous Runs API. Instantaneous leads are exact 24-hour
  multiples. Rain uses interval-start leads of 23, 47, ... hours while keeping
  the same synthetic availability times; this does not evaluate the 0–6 h
  anchoring range.
- **`dynamical`** — dynamical.org Zarr archives at native model steps, so
  **sub-24h leads**. Requires the `backfill` optional extra
  (`uv sync --extra backfill`).
- **`open_meteo_ensemble`** — archived ensemble mean and spread into the `ens__`
  feature store. Backfilled vintages carry `mean` and `sd` only; percentiles stay
  null rather than being synthesized from a normal assumption. The command
  checks shared column types in the existing store before downloading.
  Incompatible types and interrupted HTTP responses return exit 1 and preserve
  the existing ensemble store.

The `open_meteo` and `dynamical` providers merge the new rows into
`forecasts_long_synthetic.parquet` and publish it with both synthetic matrices
and `manifest_synthetic.json`, all together as [`build-dataset`](#build-dataset)
does. Their labels carry the same truth quarantine as the live build's. A
publication that fails prints `backfill not published: <error>; …`, with the
same endings as the `build-dataset` warnings, and exits 1. That includes a
failure before anything is replaced, while reading the archive or the station
database, staging a file or checking the entries to be replaced, which ends in
`the previous synthetic files are unchanged`. After a publication that failed
partway, a retry that fails once it has started replacing files ends in what
its rollback established: `the files are still as an earlier publication that
never committed left them, …` when everything went back, or `<files> could
not be put back, …` when something did not. One that fails before that ends in
`the previous synthetic files are unchanged`. In each of these cases synthetic
evaluation still refuses those files. A failure whose outcome cannot be
checked prints `synthetic publication outcome unknown: …` instead, also with
exit 1. A publication that
stands despite a late error prints the `synthetic matrices published, but …`
warning and exits 0.

Everything written here is tagged `synthetic` and can never be pooled with live
data. Read [Limitations §3](../limitations.md#3-what-the-synthetic-backfill-can-and-cannot-tell-you)
before drawing conclusions from a synthetic leaderboard.

---

## `truth-qc`

> cross-check station truth against lapse-adjusted Synoptic neighbors and fit the radiation-shield error model

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--days` | int > 0 | `30` | neighbour history window in days |

Selects neighbours by `radius_km` and `elevation_band_m`, lapse-adjusts their
temperatures to the station elevation, runs SNHT or Pettitt change-point tests on
the difference series, attributes any break, and fits the
$S/(1+u)$ radiation-shield error model.

**Writes** `artifacts/truth_qc.json` (schema version 3) and `reports/truth_qc.md`.
New artifacts include UTC ISO `generated_at`. The dashboard uses it for the
48-hour freshness warning, with a conservative date-only fallback for older
`drift_verdict.as_of_date` records. Undated or invalid refresh times show amber;
filesystem mtime does not establish freshness. These warnings do not alter
quarantine or the drift latch. The same assessment supplies one central amber
alert combining stale, unknown-age, and failed-refresh warnings. Verdict chips
retain the drift verdict’s color; age and refresh-time chips use their own conditions.
A failed attempt does not make a fresh age amber. Handled neighbour-fetch
failures, including interrupted HTTP responses, return exit 1 and preserve the
previous artifact.

The drift verdict is **latched**: three consecutive days above threshold are
required before quarantine. Rejects `--days <= 0`; returns `0` with no evaluable
checks. Nothing here ever corrects truth — see
[Methods: truth and QC](../methods/truth-qc.md).

---

## `ingest-ensembles`

> poll the Open-Meteo Ensemble API and append per-model spread statistics to the ensembles parquet store

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--models` | CSV | `[ensembles] models` | ensemble models to poll |

**Writes** `data/ensembles.parquet` — mean, sd, and percentiles per (model, valid
time, variable), plus `pexc` for `precip_mm` (the fraction of members at or above
`[dataset].pop_threshold_mm`), joined as-of into `ens__*` **feature** columns by
the next `build-dataset`. Run it *before* building matrices. A store written
without a stored threshold contributes spread and other hourly statistics.
The matrix exposes `pexc` only when its stored `pexc_threshold_mm` matches
the active threshold.

When `precip_mm` is among `[ensembles].variables` it also **writes**
`data/ensembles_daily.parquet`: each member's local-day precipitation total,
reduced to its mean and `pexc` per (model, local date). Only days the payload
covers with exactly aligned hour intervals are kept. The active daily matrix
uses rows tagged with the configured timezone and nulls `pexc` when the stored
threshold differs. These become the daily matrix's
`ens__{model}__precip_sum_mm__{mean,pexc}` columns. Both stores fill forward
only, because Open-Meteo keeps members for the latest run alone.

Incompatible shared column types in either store return exit 1 with an error
naming that store. That store's existing parquet is preserved. An interrupted
HTTP response returns exit 1 before either store is written.

Like `build-dataset`, it first reclaims abandoned score stages in
`[dataset] dir/scores`, without blocking and without failing on a reclamation
error.

These are features, not sources: adding 51 members as 51 sources would inflate
apparent diversity without adding information.

---

## `ingest-neighbors`

> fetch the [neighbors] stations' recent reports from api.weather.gov into the neighbour-observation store (features only, never truth)

No flags. With `[neighbors].stations` empty it prints a notice and exits `0`.

**Writes** `data/neighbor_obs_v2.parquet` with temperature, dew point,
humidity, wind, gust and pressure in canonical units. Each distinct
revision records its response page's receipt time. `build-dataset` joins
the revisions available at each issue into `nbr__{station}__{variable}` and
`nbr__{station}__age_min` features. Keep the original `neighbor_obs.parquet`
as a legacy archive. Visibility begins at the later of receipt and observation
time. [ADR 0006](../adr/0006-neighbour-observations-are-features-not-truth.md)

It follows the API's pagination cursor (the endpoint caps a page at 500
reports). A failed page ends that station's poll and reports the station and
page number. Successful pages keep their individual receipt times and are
saved along with results from the other stations. Exit `0` when at least one
station completed, usable partial rows were saved, or none is configured.
Exit `1` when every station failed with no usable rows or the poll lock or
store operation failed.

The API keeps about seven days, so the first run captures that week and the
history grows forward from there. Schedule it every 30 minutes
(`docs/launchd/com.grounded-weather-forecast.ingest-neighbors.plist`).

`uv run python scripts/evaluate_surrogate.py --config config.toml` reads the
live hourly matrix and replays a sustained outage with the station, with the
stand-in, and with station features blinded. All variants train on the same
resolved cases before the outage. Offsets stay fixed throughout the outage.
`--start` accepts a timezone-aware ISO timestamp and defaults to 21 days
after the first station–neighbour overlap. The console and optional `--out`
JSON show paired MAE, sample counts, forecast coverage, and fill coverage.
The script is evaluation-only. Exit `2` when overlap cannot support a fill.

---

## Runtime shadow observations

`predict` and `publish` accept an optional `--shadow-journal BINDING`.
Use only a separate test store. Run [the offline operator](#operate-isolated-option-b-stores)
with `shadow-init --station NAME` or create an empty Runtime journal explicitly
with `Journal.create(path, "runtime", station)` from
`grounded_weather_forecast.journal`. Write a private JSON object containing
`purpose` set to `shadow`, the absolute database `path`, `station`,
`database_id` and integer writer `generation` from the returned object.
Never reuse this store for a production writer.

After a normal automatic prediction to a file, or after publication, the
observer reads the installed bytes. Holds and mismatches remain distinct.
Stdout, forced forecasts, as-of prediction and `--no-history` skip capture.
Capture runs after the writer records activation and history. Publication
also records the attempt first. Import and observation failures warn and
leave the underlying outcome unchanged. A later successful run of the
same job supersedes a prior interrupted run even when the binding changes
or is omitted. The flag makes no external calls and confers no production
evidence credit.
Use `delivery_views.views(store, shadow=True)` to compare the local and
station histories and independently imported public receipts.

Exact byte versions remain available for replay after metadata-only
changes. Identical forecast rows keep their original scoring revision and
build. Comparisons ignore row order and equivalent UTC timestamp spellings
while checking duplicate counts. Public evidence uses the earliest valid
publication per issue, breaking ties by commit. Select a `destination` pair
of remote and branch for a journal with multiple destinations, or request
`local_only=True` to omit public scoring. All valid receipts through the
selected journal position protect referenced releases, including receipts
outside the selected destination or publication time window.

## Rehearsing managed local output

For an isolated evaluation use `backtest --lab-journal LAB --runtime-journal RUNTIME`.
Supply both binding files. Use purpose `lab` for Lab and `managed` for Runtime.
The Runtime parent must own the configured `data/` and `artifacts/`. Use an
already published, frozen live dataset and a separate empty Lab. Never point
these bindings at a running installation. The standard product, method,
variable, window and semantics arguments apply. Synthetic inputs and
`--skip-if-truth-unchanged` are rejected. Reuse requires verified partitions.

The command retains the dataset, scores each requested product, records
independent outcomes, verifies station evidence and elects from completed
products. It advances statistical state and transfers the approved plan and
calibration files locally. It prints JSON with product and journal positions.
It writes no legacy ledger, public output or scheduled job. Usage errors
return 2, including non-isolated roots, unknown methods or variables, and a
wholly inapplicable scope. File and SQLite contention return 75. An estimator
failure is recorded per product so independent products can finish. Shared
integrity or storage failures abort the cycle. Failures return 1. Exit 3 is
returned whenever any requested applicable product remains pending (short
history or test targets awaiting truth at the dataset cutoff) and no product
failed.

Each product uses the pinned generation. A manifest change stops publication
or election. Fold receipts bind the ordered partitions and the long score
writer consumes them incrementally. Statistical comparisons still load the
scores for one product. All required calibration pairs, including carried
choices, must be registered and verified before the election commits.

If installation or acknowledgement failed after the handoff was prepared,
run `backtest --lab-journal LAB --runtime-journal RUNTIME --resume-handoff`.
This retries only the latest prepared plan for this Runtime, with the same
decision and dataset. A cycle stopped between its election and the handoff
record can also be resumed, but only for the Runtime whose evidence that
cycle read and only while no handoff exists for it. Otherwise run the next
cycle. It skips scoring, election and statistical updates.
The command also repairs missing or damaged installed files from verified
Lab objects when the receipt matches, retaining the old directory with a
`.damaged-` suffix. A differing receipt, redirected directory or unknown
conflicting installation requires inspection. Files and directories are
synced before the Runtime records installation. Success prints the activation
position and returns 0.

Use `report --lab-journal LAB`
for a read-only decision. A managed prediction uses activated choices and
checks calibration member digests before delivery.

For a disposable installation only, pass both `--managed-journal BINDING`
and `--request-id ID` to `predict` or `publish`. Use the shadow binding
format above with purpose `managed` and a new, separate Runtime database.
Configure `data/`, `artifacts/`, `data/predict_history.parquet` and
`--out forecast.json` as regular, non-symlinked paths that resolve inside
the Runtime parent directory (avoid unresolved symlinks such as `/tmp/...`
on macOS; pass resolved paths). Keep the first output absent.
An existing file without a confirmed journal head blocks the first write.
Start with no history, surrogate index, served archives or active release
pointer. You can copy the dataset matrices, manifests and truth files into
the isolated root. Copying a complete legacy data directory can bring in
unowned projections and block delivery. A private projection cursor records
the owning database before the first derived file is written. Rebuilding
uses the local stream regardless of the number of public destinations.
Exclude all other writers from this root. The flags cannot fence old
binaries that ignore the journal. No operational switch is authorized.

Managed issuance uses a minute-rounded cutoff. An approval must be visible
in Lab and received in Runtime by that cutoff. Each policy record distinguishes
the selected activation, the activations supplying its per-release choices and
the latest journal head used to fence an installation. An activation that
arrives later in the same minute can guard the write without supplying the
forecast. A changed head supersedes an uninstalled candidate. A new request
also supersedes an earlier intent of this generation that never started
installing, because no bytes were written. A changed activation supersedes a
started attempt whose prior bytes are still visible and whose candidate is
absent. Any other started or uncertain attempt blocks new requests until
`resolve-local` settles it. Use a new request ID for the next calculation.
Managed documents record `evaluation.managed_serving_identity()` as their
`serving_build`. That identity is the production serving closure plus the
policy inputs, so rehearsal code never rotates the production serving build.

Calibration discovery and offline policy replay are detached. A fresh managed
issuance updates the same online expert state and fitted-model observability
as ordinary serving, under the Runtime writer lock. Retrying a prepared request
reuses its saved document and skips this work. A failed fit or unavailable
training input for an approved choice is reported separately from missing
approvals and nonfinite predictions.

Use one unique ID per intended emission. Reuse it only to recover that
request. Retries use its frozen candidate, so never recycle an ID for new
inputs. Only automatic current file output is supported. Forced, historical,
stdout, shadow and no-history modes are excluded. Both commands own the
same target and apply the same hold. A degraded candidate leaves a compatible,
fresh ready forecast in place, including when predict precedes publish. The rehearsal path schedules no recovery and invokes no
external publisher. It exits 0 for confirmed or held output, 75 for a
file-lock timeout and 1 for errors including uncertain delivery.
Projection failures log a warning after confirmation. Retry with
`delivery.rebuild(store)` under the same generation. Never resend a push
after a timeout. Supply confirmed evidence to `delivery.reconcile`.
Use `delivery.refuse_dispatch(store, position, evidence)` only with an
independent record that the exact attempt never sent a push. The record
must identify the database, dispatch position, request, remote, branch
and source digest and name the authority and its evidence. A refusal closes
the request for that destination. A later push requires a new request.

After a staging failure, retry the original ID. A retry can reinstall the
exact frozen bytes while the generation, prior output and journal head
still agree. If distinct candidate bytes already arrived, it records the
confirmation without installing again. Identical prior and candidate bytes
leave an uncertain result. Fencing via `Journal.advance()` invalidates previous
bindings. After stopping the old writer, use the current binding in the
original root and inspect the pending position. Calling
`delivery.resolve_local(store, position, reason)` adopts a started install
only if distinct candidate bytes and the expected head agree. Where the
confirmed head is still visible it retires the attempt with outcome unknown.
Unexpected bytes keep the attempt unresolved. Rebuild after resolution.
This operation cannot dispatch an emission from a fenced request.

## `predict`

> emit the current blended forecast as JSON

Automatic `selection_reasons` distinguish reference fallbacks, pooled evidence
and an ineligible board minimum. These explanations retain both a rejection and
its scope/exclusion context. Incumbent retention and live guards may supply their
own verdict, but cannot use an eligibility annotation to override statistical
rejection. See `report` for winner metadata.


| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--out` | path or `-` | `-` (stdout) | output destination |
| `--shadow-capture` | path | off | export the exact serving inputs into an exclusive private issuance capsule |
| `--method` | method id or `auto` | `auto` | force one method for every slice, or use the leaderboard |
| `--no-history` | flag | off | do not append to the self-verification history |
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | hourly truth semantics used when fitting |
| `--recovery-methods` | comma-separated methods or `all` | `all` | methods passed to detached recovery backtest |
| `--recovery-window` | `expanding` \| `rolling` | `expanding` | window passed to detached recovery backtest |
| `--now` | ISO datetime (UTC) | now | issue as of this instant instead of now |
| `--shadow-journal` | path | off | observe automatic file output in an isolated shadow Runtime journal ([shadow semantics](#runtime-shadow-observations)) |
| `--managed-journal` | path | off | rehearse managed issuance against an isolated Runtime journal; requires `--request-id` ([rehearsal semantics](#rehearsing-managed-local-output)) |
| `--request-id` | string | off | unique idempotency key for `--managed-journal` ([rehearsal semantics](#rehearsing-managed-local-output)) |

Emits a schema v6 `Forecast` document — see
[Forecast JSON](forecast-json.md) for the field-by-field reference.

Live backtest promotion uses each configured safety class for guarded live
replacement, including minutely references. Completed products' carried choices
are checked even without a new winner; excluded products are left unchanged. A failed live gate keeps serving
its current method when no reference passes the quality guard and records
a typed `blocked` diagnostic rather than changing its approval reason.
Measurements persist best effort in `artifacts/history/live_gate.parquet` and
appear in CLI output and the dashboard. The ledger has a 730-day horizon and
100,000-row limit, with recording time, slice/method, evaluation/release identity,
verdict/detail, live and backtest MAE, sample count and provenance. Failed telemetry
recording cannot change an approval decision. Config pins bypass retention
and live replacement; their statistics belong to the pinned method or are
absent when it has no compatible evidence. Minutely history attributes a
release only when its selected method actually produced the value.
Hourly and daily release IDs are emitted only for finite normalized values;
null or nonfinite predictions cannot make an automatic forecast ready.

Automatic rainfall falls back to the provider mean when its lead bucket has
fewer than five distinct wet training days. Rain amounts use
`orographic_equal_weight` when the station has an effective
[`[precipitation.orographic_prior]`](configuration.md#precipitationorographic_prior).
An explicit request for that method requires an effective prior. Minute coverage is filled from the
hourly path where necessary; hourly and daily amounts and probabilities receive
containment checks, including station-measured rain today. Adjusted fields carry
their own provenance and discard inherited model quantiles and release IDs.
Open-Meteo's hourly rain fields are aligned from interval-end timestamps to
hour starts; its minute rates preserve the reported quarter-hour amounts.
`--method` bypasses the rain evidence guard and hourly/daily reconciliation for
controlled experiments; native minute interpolation and coverage fallback still
apply. See [Rainfall coherence](../methods/precipitation.md#6-coherence).

**`--now` is the reproducibility flag.** It reissues a forecast from an archived
document when one exists. Timestamp spellings with different UTC offsets can
refer to the same issue. Replay checks the archived forecast's point data,
timestamps, history conversion, and JSON serialization, including with
`--no-history`. A replay never appends to the history: the archived document
was recorded when it was served, so `predict` prints `replayed the archived
forecast for …; … unchanged` instead. A damaged, unreadable, or non-regular archive makes `predict`
print its path to stderr and exit 1 before writing forecast output, changing
the active-release pointer, or appending history.
Conflicting documents for the same instant are reported with both paths.
When no archive exists, a reconstruction can use residual dressing or
recalibration only from a verified score publication by the requested issuance,
with truth that was already available by that cutoff.

Serving recalibration decodes valid rows with matching quantile levels on demand.
It tries the bucket first and fits across buckets from the same evaluation if
needed. Malformed rows are excluded individually. The forecast retains its
native quantiles when fewer than 50 usable rows match. If fitting or applying
recalibration fails after processing begins, the variable keeps its original
quantiles and source labels. An I/O or Polars error in recalibration pool
collection, preparation, or fitting disables recalibration for the affected
product for the rest of the forecast. A `ValueError` during pool collection also
disables it. A `ValueError` while fitting or applying the transform affects only
the current variable. Dressing also commits bands and labels only after all groups
for the variable succeed. An I/O, value, or Polars error during dressing pool
collection disables dressing for the product. After collection, these errors
leave the current variable's original bands available to recalibration and allow
dressing to continue for later variables. The offline A/B validates its input
strictly.

**`--no-history`** suppresses the append to `predict_history.parquet`. Use it for
ad-hoc or experimental runs, because self-verification scores whatever is in that
file — polluting it with `--method` experiments makes the live-versus-backtest
gap meaningless.

The history is appended after the document is written and, with `--out PATH`,
recorded as the active release. If that append or its archive write fails
(`ForecastArchiveError`, an I/O or Polars error, a malformed or undecodable
`predict_history.surrogate-issues.json`, or a queued entry it cannot read),
`predict` queues the exact document text, with the serving build that
produced it, in `history_repairs/` beside the history, prints
`warning: history deferred: …; repair queued` on stderr, records it as the
run's `error_detail` in `runs.parquet`, and still exits 0. Any other error in
the history step also exits 0, as `history deferred: <error>; repair not
queued`: the document is already out. The hourly wrapper publishes only after
a zero exit, so the public forecast stays current. It ships the document
through Open Sun's publisher, which appends no history, so the queue is what
completes it.

The queue keeps the order documents were served in:

- A document is queued only while the history lock is held, at the tail,
  after every entry already listed, so no other writer records the issue
  between the failure and the queueing; its place follows the newest entry
  even when the clock has stepped back. When the lock cannot be taken, or
  the queue cannot be listed, nothing is queued, since its place would be a
  guess: the warning ends `repair not queued: the history lock could not be
  taken` or `repair not queued: the repair queue could not be listed: …`.
- A document identical to its issue's newest queued entry is a retry and
  keeps that entry (`repair already queued`) only while that entry is still
  to run and the archive still holds what it expects to replace: the
  document itself, or what it held when queued, judged as the drain judges
  it (below). An archive rewritten since the entry's `archive_stamp`, or an
  entry without a stamp for the archive as it is now beside an archive
  whose time can be read (also when the archive already holds the
  document), queues the document again with a fresh stamp: matched on the
  digest alone, a retry after an older build served its document again
  byte for byte kept the entry, the drain dropped it as served again, and
  readers had the document the archive lacked; and an entry queued before
  stamps never gained one, so the copy it held stayed held. When the
  archive cannot be read, or the entry has a stamp for it but its time
  cannot be read, the same document is queued again with that entry's
  `archive_before` and `archive_stamp`, marked `baseline_unread: true`
  (another one while it is still unread adds nothing): it is a retry made
  before anything else was served, or a newer serving after an older build
  served the issue, and nothing tells which. Queued with no stamp instead,
  it completed after an older build served the baseline again, which had
  dropped the stamped entry, and archived it after readers had the older
  build's document. A copy queued when only the time could not be read
  also records `time_unread: true`: the bytes it read were its baseline,
  so a different document found later came after it, and it is dropped as
  the entry it copies is (`… a document served outside the queue replaced
  its archive …`); only its baseline, found rewritten, leaves the order
  unknown. Held instead, it waited for an operator after an older build
  served a different document. Its reading speaks for its own serving
  only: a serving while the archive cannot be read at all, after such a
  copy, is queued apart as an unread copy of its own. Taken for the copy's
  retry, it was dropped with it, though it may have come after the
  different document, and readers kept it while stations had the other. When it runs, an archive that holds
  that baseline or the document, or what the queue's last write ahead of
  it left, completes it as usual; any other archive holds its issue back
  (`… was served again while the archive of …, or its time, could not be
  read, so whether it came before or after the archive's document (…)
  cannot be told …`):
  the message gives two JSON objects to merge into the entry's file: the
  first, `{"archive_before": "<digest>", "archive_stamp": null}`, if it was
  served last, and the second, `{"outcome": "dropped"}`, to keep the
  archive. The stamp goes too: after a byte-identical rewrite the digest
  can already be the entry's own `archive_before`, and its stamp, still
  showing the rewrite, held the issue again. Any entry of the issue behind
  it, every one considered, still to run and queued with the archive read
  as it is now, settles it when nothing served the issue since that entry
  was queued (no archive at all, or the archive's modification time is the
  one it recorded): that entry was served after both and archives the
  issue, so the copy records its rows without writing the archive
  (`outcome: recorded`, `recorded the queued history of … without
  archiving it: <entry>, served after it with nothing served since,
  archives the issue`), keeping its revision. Otherwise the hold names the
  newest such entry and why it does not settle the copy (`… read the
  archive as it is now, but the archive was written again since …`, or it
  recorded no time). Held regardless, the copy stopped that entry, and
  stations went on scoring the older build's document; dropped, a
  different later document lost the copy's revision; settled on the
  digest alone, the older build serving its document again byte for byte
  went unseen; settled on the first such entry alone, a stale one hid a
  later one's evidence; completed, the copy's archive stayed in place, for
  stations to score, when writing the settling entry's archive then
  failed. Queued with no
  baseline it replaced a document an older build served after it, and
  taken for a retry it was lost when served after one. Any other document, including
  one served again after a newer one of its issue, after its own entry
  finished but could not be removed, or after an outside writer overtook
  its entry, gets a new entry, so the last one served is the last one
  completed; a second entry for the same document adds no revision.
- Every append (the next hourly `predict`, or a `publish`) first completes
  the queue, issue by issue, in order: each entry records its rows under its
  own build and archives its exact text. An issue's entries leave together,
  once every one of them has run; if any fails, the whole issue waits for
  the next append, and a new document for that issue queues behind it.
- Each entry remembers the issue's archive when it was queued: the digest
  of its canonical file or, without one, of the legacy-named file a repair
  would copy to the canonical name, so that copy is no change. An entry is
  dropped instead of completed when the archive has since changed to
  something neither it nor the queue's last write ahead of it left there:
  a writer that ignores the queue (an older build, during a rollback)
  served the issue after it, and that document must not be replaced. Only
  a write counts: a completed entry records `archive_written`, the
  `<digest>@<modification time in ns>` of the file it installed (the
  nanoseconds a canonical signed integer), with `write_evidence` bound to
  that exact stamp (`2:<digest>@<ns>`), or `unchanged` when the archive
  already held its document (with no `write_evidence`); a dropped or
  recorded one wrote nothing (and clears any pending write note). The next
  entry, in this drain or a later one, takes the archive as the queue left
  it only while it still has that digest and time: counted as a write, an
  entry completed because the archive already held its document let the
  next skip its own stamp and replace a document an older build had served
  again. Before installing, a repair notes in its entry's `archive_written`
  and `write_evidence` (durably, as the entry was queued) that stamp of the
  staged file it is about to install, whose time the install keeps. One
  interrupted after its install (flushing, or recording its outcome)
  records that write when it runs again and finds its document archived,
  only when its pending `write_evidence` matches that exact stamp:
  recording none, it made the next entry take the queue's own write for
  another build's, and drop the newest document; accepting an unversioned
  pending note promoted an earlier build's note into this build's write
  evidence. One whose install failed,
  or whose installed file an older build then rewrote byte for byte, finds
  another time there, so the next entry is dropped as after another build
  serving: taken as proof that the queue installed the archive, the note
  let the next entry replace that publication. A file whose staged time
  cannot be read, or that cannot be noted, is not installed, and the entry
  waits. A note that is not exactly `<digest>@<integer ns>` (or lacks
  matching `write_evidence`) counts as no note: any suffix was once taken
  for a time, and a malformed note dropped the next entry. A write an
  earlier build recorded, without matching `write_evidence` (none at all, a
  digest alone, `<digest>@<ns>`, a bare integer version, or a token bound
  to a different stamp after an earlier build overwrote `archive_written`),
  proves none: #249 recorded another build's file as its own after an
  install that failed, in the very format of this build's evidence, and
  the next entry replaced that build's document after an upgrade; draining
  under #249 first can leave that record behind, and binding
  `write_evidence` to the exact stamp stops a rollback to #249 from
  preserving a v2 marker across an overwritten `archive_written`. Where
  such a record is the only reason to replace the archive (the next
  entry's own baseline does not allow it), or the only reason the archive
  holds the next entry's baseline rewritten since its stamp, the next entry
  waits (`… whose write an earlier build recorded …`, with `… rewritten
  since it was queued against those bytes …` in the second case): an
  earlier build that drained `A`, `B`, then `A` again rewrote `A` itself,
  and dropping the entry behind it as served again lost the only queued
  copy of the newest forecast. So
  does one behind an entry that completed recording no write (including a
  pending entry that noted only a digest, as #249 noted, or an unversioned
  note, and then completed as `unchanged`), whose document the archive
  holds where the next entry expected another, or, when that no-op
  followed another document in the archive, holds the next entry's
  baseline rewritten since its stamp (`… which recorded no write
  it made: a repair interrupted before it could record its write, by a
  build that did not note writes with their time, looks like another build
  serving that document …`). A no-op that followed no other document wrote
  nothing (every queue build writes the archive only when its text
  differs), so a rewrite then is another build's, and the next entry is
  dropped as served again. Both give the JSON to merge to complete it or
  keep the archive, unless an entry behind it settles it as it settles an
  unread copy (below). Only the last completed entry ahead counts, and a
  dropped entry ahead clears earlier write evidence (an operator's drop
  keeps the archive as another build's, and the drain drops only where that
  evidence explains nothing in the archive): each completed entry found or left its
  document in the archive, so a write of another document since retires a
  no-op's evidence, a malformed `archive_written` never inherits an earlier
  write of the same document, and the archive holding the no-op's document
  again shows another build serving it.
  Carried past such a write, a no-op held an entry an older build's
  republication should drop, offering to complete it over that
  publication. A write the queue recorded ahead decides by its time: held,
  an entry an older build's byte-for-byte republication should drop waited
  for an operator, and an entry behind it that showed nothing was served
  since waited unarchived. Telling a byte-for-byte republication from the
  queue's own file takes a changed modification time: a filesystem with
  coarse times, or a writer that keeps the previous time, can make another
  build's file look like the queue's. Each entry also records `archive_stamp`,
  `<baseline>@<modification time in ns>` of the canonical archive file
  when one existed: this build writes an archive only when its text
  differs, but bf1547e, the build a rollback returns to, rewrites it at
  every serving, even with the same bytes. So an entry whose archive still
  holds its baseline, rewritten since, is dropped too (`… served the issue
  again after it was queued: its archive holds the same bytes, rewritten
  since`). A stamp counts only for the baseline it names, so setting
  `archive_before` by hand leaves no evidence rather than stale evidence;
  archives keep their times through the rollback snapshot, whose restore
  gives each the time it recorded. The time comes from the same open file
  as bytes that must match the digest; when it cannot be read, an entry
  stamped for that baseline waits (`… cannot read the time of the archive
  of …`) instead of being dropped, since a failed lookup is no rewrite, and
  a document queued then keeps the baseline without a stamp, unless it is
  a retry (above). Cases that still cannot be told apart: an entry queued
  while the archive was unreadable always completes; a writer that leaves
  an unchanged archive untouched (no build that ignores the queue does)
  serving the baseline again looks like no change, as does the baseline of
  an entry queued without a stamp; and an earlier build's record of the
  write ahead cannot tell its own rewrite from another build's, so the
  entry behind it waits for an operator (above). Each entry records its outcome
  (`outcome`: `completed`, `dropped`, or `recorded` for a settled copy)
  durably before the next runs, after
  flushing the history, the issue's archive and both directories (with
  `F_FULLFSYNC` on macOS, whose `fsync` leaves data in the drive's cache;
  `fsync` elsewhere, or where the file system refuses it). A completed
  repair needs every one of them, opened directly; a dropped or recorded
  one passes over only missing files. So, on storage that honours those flushes, a
  power loss cannot keep the outcome and lose the repair. A flush that
  fails keeps the entry to run again. Any other `outcome` value makes the
  entry unusable, holding its issue. An entry with an outcome never runs
  again: when an issue's entries ran but could not all be
  removed, the next drain only removes them, and leaves the archive and the
  revisions alone. A digest alone cannot say how far a queue got (a valid
  A, B, A sequence starts with A archived), and inferring it let a retry
  rewrite a later archive or record a dropped document. An entry whose
  outcome cannot be recorded stops its issue and runs again next time, as
  the newest document applied. Entries record `records_outcome: true` when
  queued. Two or more entries of an issue without it, and without an
  outcome, were queued by an earlier build; their issue waits (`… entries
  were queued by an earlier build, before entries were marked
  "records_outcome" …`), since nothing in an entry tells which build:
  - a build that writes `outcome` on each entry it ran and stops at the
    first it cannot record, but predates the marker (#240), ran at most the
    first of these, completing or dropping it, and running it again decides
    it again from the archive as it is now, which is what it found then
    unless something was served since: set `records_outcome: true` on
    each;
  - a build that records no outcome (#239 and earlier) may have run them
    all and failed only to remove them: drain them with that build until
    the queue is empty before upgrading, or set `outcome` on each that ran
    and `records_outcome: true` on each that did not. A
  single such entry runs again harmlessly: its rows are already a revision,
  and it rewrites the document already archived. The rollback procedure keeps older builds
  off the active history files, which avoids both. Round 11 (513dfb5)
  remembered only the canonical file, so it queued an issue archived only
  under a legacy name as `absent`; while the canonical file is still absent
  nothing has served the issue since, and such an entry is first rewritten,
  durably, to remember the legacy file before a repair copies and removes
  it, once the archive reader has validated that file (a corrupt one holds
  the issue back). An entry that cannot be rewritten waits. Entries now
  record `archive_scope: "issue"`; one without it, queued as `absent`,
  whose issue has a canonical file it did not expect cannot tell a round-11
  retry's copy of the legacy file from another build's document, so it is
  neither completed nor dropped: it waits with `AmbiguousRepairError: …`,
  which names the archive's current digest. Merge the first JSON object it
  gives (`{"archive_before": "<digest>", "archive_stamp": null}`) into the
  entry's file to complete it, or the second (`{"outcome": "dropped"}`) to
  keep the archive.
- A repair counts as complete only once the issue's archive reads back as
  its document: beside a corrupt legacy-named file it waits, with the
  reader's error, until the file is fixed or moved aside.
- An entry whose payload is not a valid forecast is held back with the error
  `malformed repair entry: …`; it blocks only its own issue, whose new
  documents queue behind it, and the dashboard names it. Move it aside to
  release the issue.

Each outcome prints a line (`completed the queued history of …` or `dropped
the queued history of …`), and an issue that waits says why (`held back the
queued history of …: <error>`, or `…: unusable entry <file>: <error>`),
every time; an entry with no issue at all prints `cannot use history repair
entry …`. The cause is also recorded on the issue's oldest entry, as
`last_error` and `last_tried_at`, rewriting the entry as durably as it was
queued; so is a finished issue's entry that cannot be removed (`finished,
but its queue entry could not be removed: …`), which the next drain only
removes (`removed the finished queue entries of …`).
When the entry cannot be rewritten (a read-only queue directory), the note
goes beside the queue, in `history_repairs.notes.json`, under the entry's
file name, and the dashboard shows the newer of the two; a later entry of
the same issue starts without one, and each drain drops the notes whose
entries are gone. A note keyed by issue, as the file was first written, no
longer shows: until the next attempt that fails to rewrite the entry notes
it again, the dashboard shows the entry's own `last_error`, or the error
from when it was queued. The next drain drops it. Retiring notes is best effort and never defers an append.
When neither can be written, the run says so (`could not record why …
waits: …`).
If the document cannot be queued, the
warning ends `repair not queued: …` and the dashboard raises a red
`serving-history` alert; pending entries raise an amber one, which names the
oldest entry, its queue-time error, the first issue with a recorded cause
and why it was last held back, and any unusable entries.

A malformed `predict_history.surrogate-issues.json` is left as found. Move it
aside: the next append rebuilds the index from the archives and the history
rows, and completes the queued documents.
Failures before the document is written still exit 1.

Degraded status and handled prediction errors, including unavailable forecast
data and unsupported methods, print to **stderr**. With `--out -`, stdout
contains only the forecast JSON on success. `status: "degraded"` means no finite
hourly/daily value retains a promoted release compatible with current code,
configuration, sources, features,
and truth semantics, including when automatic
rain safeguards remove the last served attribution.
Rainfall reasons apply only when they actually remove release attribution from
finite served fields; otherwise cold-start and identity-change diagnoses remain
visible, including the implementation-change reason used by automatic restore.
A blend with no scoreable training truth clears all release and guard-loss
attribution. Native rainfall filling a null field later does not change that
cold-start diagnosis. When live evidence identities match but a promoted
selection cannot be fitted from scoreable training history, the reason names
the affected product, variable, semantics, and observed cause. Missing/empty
matrices require building; missing forecast columns require archived forecasts;
absent finite truth requires waiting for valid truth and incorporating it.
Pending truth on already-issued training rows can become eligible as live issuance
advances without rebuilding. Finite truth available only on later-issued rows is
diagnosed separately. Repeating a fixed historical `--now` cannot admit either
kind of future evidence; rebuilding alone cannot bypass the cutoff. The message describes some unavailable fits, not
every cause of degradation. Other compatible-evidence cases say no promoted
release produced a finite hourly/daily forecast, without asserting that promotion
never occurred. Null points omit quantiles and their source; a source is emitted only
with usable quantiles. See the
[FAQ](../faq.md#why-does-my-forecast-say-degraded).

**Writes** the document, appends to `data/predict_history.parquet` unless
suppressed, and writes an observability snapshot to `artifacts/observability/`.

### Shadow input capture

`--shadow-capture DIR` exports the exact serving feature/provider snapshot,
temperature training rows, all-observation hourly temperature truth, source
document, and genuine available archive completion clocks into a private,
exclusive issuance capsule. It is off by default. It performs no additional
collection or fit and does not enroll or publish a shadow. Capture errors are
reported as warnings while the forecast continues. `--now` captures are marked
historical; cached archived documents are returned normally with a capture-unavailable
warning and cannot manufacture original input capsules.
Prospective records require already-served interval-mean temperature and hourly inputs;
freezing a future enrollment requires no serving snapshot.
Incompatible captures abstain with a warning; enabling capture never changes
production semantics, fitting or method selection. The capsule's
`production_code_identity` is the serving build (`evaluation.serving_identity()`),
which covers serving, selection and evidence code, and a frozen enrollment
accepts only captures from its own build, so a serving-only change no longer
passes as the enrolled production.
No truth columns enter the exported future input matrix. Collection timestamps,
database read/export times and absent receipt/commit ledgers remain distinct.

The optional hourly wrapper flags `--shadow-root DIR --shadow-protocol FILE`
must be supplied together. They enable input export and, only after successful
publication, use the exact chosen source to finalize a shadow receipt. A held
forecast keeps its original issuance. Already recorded held issuances are not
counted again. A failed receipt does not undo publication; the wrapper reports
that the forecast was published and returns a failure for the shadow step.

### Standalone temperature shadow

The v3 runner requires a fresh enrollment; v1/v2 prospective artifacts are
preserved but cannot be upgraded or pooled into v3 evidence. Candidate
mathematics, practical thresholds and the proposal dates are unchanged. Replay is
still the default and is excluded from prospective analysis.

`freeze --protocol PROPOSAL --out ENROLLMENT` copies a reviewed future six-week
protocol and locks the protocol, runner, evidence helper, candidate and package
identities, Python patch version, numerical-library/backend/platform identity,
two-thread numerical controls and dependency-lock digest. Runtime drift is refused;
evaluate in the retained environment. An elapsed start is rejected and requires an explicitly reviewed new
window; freezing creates no job. The implementation/runtime lock is computed
before staging, and the synchronized protocol/lock pair is published atomically.
A failed pre-publication attempt leaves no accepted enrollment directory.

The OS family and architecture are part of that numerical identity; the kernel
release is not, so an unrelated kernel security update alone does not invalidate
enrollment. Any numerical-library/backend or effective-thread drift still refuses.

`record --input CAPSULE --out STORE --protocol ENROLLMENT/protocol.json
--mode replay|prospective` computes fixed predictions from supplied files.
Prospective records require contemporaneous v3 serving capsules, already-served
interval-mean temperature, the frozen window and an original successful-push
receipt. Capture never changes production semantics or method selection.
Capsules are private immutable directories of regular files; manifest keys must
be plain filenames and all consumed input hashes are checked before use.
Symlink/directory aliases, traversal and Windows drive/stream names are rejected.
Raw completion clocks and absent station-receipt assumptions remain explicit.

`finalize --input CAPSULE --out STORE --protocol ENROLLMENT/protocol.json
--publication-receipt RECEIPT_JSON --source SOURCE --mode prospective` consumes
publisher 2.3+ `run_with_receipt()` receipt schema 1. It seals the exact forecast
bytes and full commit acknowledged by that publisher's explicit-commit push.
It performs no Git fetch, collection or publication. The publisher's source
SHA-256 must match the captured production document; issuance, data, unique grid,
hoisted mean semantics, two-decimal Fahrenheit rounding and per-row temperature
method/release/reason attribution are verified. Public schema remains 2.
A missing original receipt cannot be reconstructed from a later branch tip.
Malformed receipt objects, nested fields, replay records and input schemas are refused with exit 2
and a field-specific `shadow refused` diagnostic. Operational I/O or coordination
failures return 1 as `shadow runtime failure`; argument errors remain exit 2.

The wrapper writes each returned receipt exclusively to a synchronized private
`receipts/ISSUANCE/SHA256.json` spool before starting the child; failures retain it.
Finalization validates source/publication projections and all consumed matrix
schemas, including forecast columns, before writing capsule publication files.
Input schema refusals do not run a fit or poison a corrected retry. Unexpected
computation failures remain failures rather than being relabeled as input damage.
Required enrollment files that are absent produce a named exit-2 refusal;
permission errors and other operational I/O failures remain exit 1. Known column,
numeric-type and source-provenance requirements are checked explicitly before
transformations. Unexpected transformation and contract exceptions are not
translated into schema refusals.
Training and issue matrices each require one valid `source_kind`, and their kinds
must match; live training cannot be paired with synthetic issue rows or vice versa.
`evidence.lock.json` is published last after synchronizing the
complete evidence. It binds declared input hashes, protocol, implementation and
runtime, with `evidence_sealed_at`. A later record may recover only from a complete
seal made within issuance +30 minutes and before outcomes. A transport receipt
alone cannot authorize late recovery. `recorded_at` is the actual finalization
time. Completed record directories include `record.lock.json`, binding the record
to its seal. Conflicting artifacts are preserved and refused.

Held pushes verify their new receipt against the original source/issuance,
destination, grid and projection, then reuse verified original evidence without
replacing it or refitting a completed record. Evaluation still reconstructs every
prospective record. Unchanged publication needs verified original evidence; no
branch tip can reconstruct a missing receipt. Incidental unmanifested regular
files do not enter evidence digests; aliases and unsafe children remain refused.

Outside the window, the wrapper skips shadow work and publishes normally. A
capture-capability preflight failure selects ordinary prediction/publication,
then reports shadow failure. Publisher 2.3+ is required for shadow receipts; older
publishers remain usable for ordinary publishing. Child shadow failures map to
wrapper exit 1 after publication. The child retains its diagnostic and has a
300-second timeout. Install compatible source and wrappers deliberately;
merging does not deploy them.

`preflight --protocol FILE` needs no `--out` and performs no writes. Its JSON has
`kind="temperature_shadow_preflight"`, integer `schema_version=1`, and `status`:
`ready` or `outside_window` at exit 0, `refused` at exit 2, or `runtime_failure`
at exit 1. Handled failures include a nonempty `detail` and retain their stderr
diagnostic. Argument/usage errors remain argparse exit 2 without this envelope.
Inside the window it checks capture capability and the v3 enrollment/implementation/runtime lock
before capture. Outside the window it skips those checks and returns the skip status.
The wrapper retains a cheap outside-window check for older checkouts, invokes
this named command in the selected runtime with a 30-second timeout, and logs
elapsed time. Preflight is repeated each hour without a persistent cache.
Elapsed time is logged on timeout and process-start failures too. On POSIX,
install `shadow_supervisor.py` beside the wrappers and `launchd_paths.py`.
The standard-library supervisor owns the uv/Python worker group and watches a
private pipe whose only writer is the wrapper. EOF detects wrapper death,
including SIGKILL; workers cannot inherit the writer. A separate status channel
keeps supervision metadata out of worker stdout/stderr. Deadlines remain 30/300
seconds, followed by two seconds of SIGTERM grace and three seconds to force
termination/reap, plus one second of wrapper wait margin. Exceptional rescue has
a separate three-second maximum. The final second of forced cleanup and rescue
is reserved for collection/resumption rather than permission-error retries;
failed shutdown does not restart either budget. Guardian liveness EOF starts one
separate three-second force-only rescue even if normal cleanup has expired, with
the final second reserved for collection. Internal protocol 5 admits the launcher only
after guardian ownership is acknowledged. Before forking, the guardian reports
`bootstrap_ready` and waits for `reserve`; cancellation and deadlines are checked
before both fork authorization and command admission. A helper that never received
fork authorization is safely collected without worker-group cleanup. Timeout before
admission remains `TimeoutExpired`; unavailable native exit evidence does not
replace it. Unknown ownership after authorization is reported explicitly.
The guardian moves outside the worker
group before readiness, retaining its PID as that group's ID, and reaps the
launcher and reports its actual exit separately from its own process exit.
It ignores INT/TERM, retains ownership after reporting the launcher, and initiates
fallback group cleanup only on supervisor-liveness EOF. The supervisor alone owns
normal deadlines, signals and outcome selection. Structured guardian readiness,
exit and errno events share one incremental parser; missing exit evidence is an
operational failure after admission. Cleanup flags reflect the state after every
stop attempt; group disappearance must be confirmed after SIGKILL.
`waitid(WNOWAIT)` reserves the guardian until group
cleanup and terminal release acknowledgment (or wrapper EOF). Clean empty groups
need no two-second wait or force signal; surviving descendants still receive the
full graceful/forced cleanup. Native exec restores the standard ignored-signal
defaults. Mode-specific helper descriptors are required arguments; omission is
an argparse exit-2 error without a traceback. The status
pipe is continuously drained and capped at 64 KiB, with primary error/path context
prioritized in explicitly truncated oversized diagnostics. Reserve 8 KiB of each
channel for lifecycle events; guardian and launcher diagnostic quotas are 48 KiB
and 8 KiB respectively. Diagnostic overflow cannot discard an exit event.
Expected bootstrap/exec OS failures use structured errno/path diagnostics once.
Exec-error reporting tolerates a closed reader without dying from SIGPIPE;
unexpected programming errors retain traceback evidence. An observed launcher
exit wins over simultaneous cancellation; once cancellation or timeout is selected,
a subsequent cleanup exit (including zero) cannot override it. Repeated wrapper cancellation is deferred through
bounded cleanup; the CLI ignores subsequent SIGTERM while unwinding evidence
contexts and restores prior handlers outside command execution.
Timeout/cancellation cleanup also applies to descendants whose launcher exits.
Emergency rescue stops/verifies the owned supervisor before signaling a reserved
worker identity. Wrapper-death cleanup assumes a surviving supervisor; guardian
fallback covers supervisor-only death when the guardian survives. Loss of the
identity owner or persistent kernel denial reports inability to certify cleanup
instead of signaling historical PIDs or claiming successful collection.
Forced termination can still leave staging files.
Existing non-POSIX direct-child behavior is retained.
Nonzero child exits are classified as runner refusals only when exit 2 accompanies the tagged,
versioned `refused` envelope. Unknown exits, including launcher/lockfile,
missing-script and usage exit 2, remain generic child failures with their stderr
diagnostic. Existing untagged successful readiness objects remain accepted.
Tagged refusals use JSON `detail` once; secondary stderr remains separately
labelled instead of being appended to the refusal, with supplementary stderr
capped at 8 KiB and an explicit truncation marker. Multiline primary details are
filtered as a complete line sequence after newline normalization, never as a
substring of unrelated stderr. A latched status error does not bypass graceful
shutdown. Captured stderr and nested cleanup notes are attached once to failures.
Distinct terminal runtime details remain visible beside a primary protocol error.
Selectors are reused within event loops, and partial captured output remains bytes
until a final result or diagnostic needs decoding; monitoring remains 50 ms.
Missing, unreadable or syntax-broken supervisor
helpers fail shadow preflight while ordinary publication and maintenance continue.
Status-reader resource exhaustion has the same ordinary-publication fallback;
partially initialized readers, descriptors and supervisors are cleaned up.
Required-artifact paths beneath a regular file are named exit-2 input refusals;
permission and operational I/O errors remain exit 1. Emergency cleanup independently
attempts resumption after a stop request, including unconfirmed stops and broken
control writes. A failed reader/sender shutdown preserves its descriptors instead
of closing them beneath a still-running thread.

Finalization reads capsule state after acquiring the `.sealing` OS-managed lock.
Before a new seal or fit it acquires the actual records publication guard and
private staging directory, then reuses that transaction to publish the record.
Malformed evidence can leave empty private output parents/native sidecars, but no
accepted record. Missing required proposals/enrollment files return named exit-2
refusals, including `freeze`; operational permission/I/O failures return 1.
Operator proposal files and replay `--protocol` paths may follow explicit aliases;
prospective sealed enrollment files remain nonaliased. Dangling/looped ancestors
are contextual refusals, without banning trusted directory prefixes.
Directory publication uses the same ownership policy through `.NAME.publishing`.
Both guards require native FileLock 3.31.0+ ownership, disable soft-lock fallback,
and create sidecars with mode `0600`. Unsupported native locking is an operational
failure. Finalization first requires an existing nonaliased capsule and never
creates a missing input path. Prospective capture and finalization reject POSIX
capsule roots/issuance directories granting group/world access; they do not chmod
existing evidence. Legacy replay retains its existing permissions contract.
Process exit releases both guards; leftover regular sidecars do not block retry.
Concurrent ownership fails immediately as an operational error. Existing complete
records must verify their manifests before reuse; conflicting artifacts remain
preserved. Required post-rename synchronization failures report the complete
output path for inspection, while ordinary staging cleanup cannot reverse success.
An unlock failure during another failure adds a visible cleanup diagnostic while
preserving the primary exception/exit, including cancellation. An unlock failure
after otherwise successful publication remains exit 1 and identifies the preserved
output. Immutable outputs are never removed as recovery.
The reported completed output is the actual published or verified issuance,
never inferred from an existing records-root directory.

`finalize --publication-receipt` requires `--mode prospective`; replay rejects
the combination before guard creation or evidence writes. Finalization validates
the records root and issuance destination before sealing or fitting and checks
them again at publication. Missing output parents are created with mode `0700`.
Existing evidence permissions are never silently changed. On macOS, system
prefixes `/tmp` and `/var` are canonicalized without resolving selected evidence
aliases. Direct system-prefix output/replay paths work; prospective capsules
directly under shared `/tmp` still fail the private-root permission requirement.

Each computed record prepares its filtered training, supervised slice and forecast
matrix once in orchestration and reuses the matrix for attribution. Frozen
candidate-internal calculations remain unchanged. Completed held records do not
refit. Snapshot mode is explicit; internal helpers share the same byte snapshot
and validated publication digest without rereading or rehashing files.
`VerifiedEvidence` carries the validated receipt, source/publication projection,
complete seal, checked issue and optional prepared matrices through one owner.
A first seal decodes and checks correspondence once. Recovery and evaluation
verify their own snapshots afresh; held pushes check original and later receipts
without refitting completed records. Missing required enrollment files produce
named exit-2 refusals consistently, including evaluation; permission and other
operational I/O failures remain exit 1.

After `window_end +98 hours`, review the QC hourly-mean truth, then seal it:

```sh
uv run --no-sync python scripts/temperature_shadow.py freeze-truth \
  --truth REVIEWED_QC_TRUTH --protocol ENROLLMENT/protocol.json --out SEALED_TRUTH
```

The exclusive private directory contains the exact Parquet bytes and a lock with
protocol/enrollment identity, target, SHA-256, coverage and sealing time. Labels
must be numeric finite-or-null interval means at unique timezone-aware exact
hours, normalized to UTC microseconds; sub-hour nanosecond residues are refused. Sealing records the operator-reviewed input; it does not independently
certify QC or prehash future observations at enrollment.

`evaluate --input STORE --capsules CAPSULE_ROOT --truth-lock SEALED_TRUTH
--out NEW_DIRECTORY --protocol ENROLLMENT/protocol.json --mode prospective`
rejects execution before maturity. It validates the frozen implementation and
canonical issuance directories, verifies every retained capsule/receipt digest,
and reconstructs each prediction record from the original inputs and recording
clock before admitting any row. Attribution, grid and identity fields must match;
floating predictions use `rtol=1e-10`, `atol=1e-10`. Duplicate issuances and
inconsistent evidence fail before publishing output. An optional `--truth FILE`
must byte-match the sealed copy. Replay evaluation retains raw `--truth` support and rejects `--capsules` or
`--truth-lock`, rather than silently ignoring them.
Legacy replay records need no v3 manifest. Their raw truth still permits
microsecond timestamps away from exact hours and nonfinite numeric labels, which
remain unavailable to scoring; prospective reviewed-truth sealing stays stricter.

Scoring retains identical-case counts, pairwise attrition, daily losses and the
predeclared calendar-block uncertainty. Truth, truth-lock, protocol and selected record files are read into byte
snapshots. Declared capsule files are also read and hashed once per invocation;
one capsule snapshot is reused for validation and reconstruction, then released
before the next capsule. Parsed source values are retained unchanged when deriving
the public projection. New publication/seal bytes extend the current owner's
snapshot. Validation, scoring and audit hashes use these same bytes. Replay output
never claims an unused truth-lock digest. Results are staged privately and
published only after validation and scoring succeed. Interrupted staging may
leave an unused temporary directory, but its guard does not prevent recovery.
There is no automatic promotion. These private same-user artifacts detect
inconsistency; they are not authenticated against an operator rewriting every
file. See the [rollout review](../shadow-rollout.md) before activation.

## `publish`

> generate an automatic forecast and safely manage the published document

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--out` | path | *required* | published forecast JSON document |
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | hourly truth semantics used when fitting |
| `--recovery-methods` | comma-separated methods or `all` | `all` | methods passed to detached recovery backtest; a value naming no method, such as an empty string, is a usage error (exit 2) before anything is published (rejected with `--managed-journal`) |
| `--recovery-window` | `expanding` \| `rolling` | `expanding` | window passed to detached recovery backtest (rejected with `--managed-journal`) |
| `--shadow-journal` | path | off | observe published file output in an isolated shadow Runtime journal ([shadow semantics](#runtime-shadow-observations)) |
| `--managed-journal` | path | off | rehearse managed publication against an isolated Runtime journal; requires `--request-id` ([rehearsal semantics](#rehearsing-managed-local-output)) |
| `--request-id` | string | off | unique idempotency key for `--managed-journal` ([rehearsal semantics](#rehearsing-managed-local-output)) |

The command always uses automatic method selection. A ready candidate atomically
replaces `--out` and that exact forecast is appended to serving history. If a
candidate is degraded and `--out` already contains a matching ready forecast
issued within six hours (same schema, location, and timezone), the existing
bytes remain unchanged and the rejected candidate is not archived. Symlinked
output paths retain the symlink and atomically replace its resolved target.
On a cold start with no ready document, the degraded candidate is published and
archived so downstream consumers still receive a valid forecast document.

Every attempt writes `artifacts/latest_publish_attempt.json`, including the
candidate status, reason, hold decision, and served document, plus
`history_error` (the history failure, or null), `history_repairs_pending`
(documents still waiting in the history repair queue, null when it cannot be
listed) and `history_repair_notes` (what completing the queue said).
`publish` completes queued history repairs before appending its own
document, as `predict` does, and prints the queue's lines on stderr. When
the document is out and only its history failed, `publish` prints
`warning: history deferred: …` and exits 0, recording the warning as the
run's `error_detail`, as `predict` does. A history failure other than a
deferral, one before anything could be queued, reads `<error>; repair not
queued`; a `repair not queued` history error in the receipt keeps the
dashboard's red `serving-history` alert until a later `publish` replaces
the receipt. A
failure to record the attempt or schedule recovery still exits 1. This makes a
degraded candidate visible to alerts even while the last ready output is held.
Every degraded candidate derives a recovery signature from its reason and the
configuration, election (`[promotion]` and `[predict.methods]` pins), code, and
recovery-profile identities, so fixing a pin during the cooldown retries. `publish` starts a detached
`recover` unless that unchanged signature was attempted during the previous six
hours. A changed signature is immediately eligible. Recovery state and logs are
written to `artifacts/auto-restore.json` and
`artifacts/auto-restore.log`. Publication and hold-last-good return `0`, also
when only the published document's history failed (the warning above); forecast
generation, output, publication-metadata, or recovery-process launch failures
return nonzero. If history append fails after output replacement, the output
stays visible and recovery scheduling is still attempted.

---

## Served-history snapshot

`uv run python scripts/history_snapshot.py where --project PROJECT`, `…
save --history HISTORY --snapshot SNAP`, `… restore --history HISTORY
--snapshot SNAP --away AWAY` and `… recover --plan PLAN` save the served
history as one set before a rollback and put it back to roll forward
([runbook](../launchd/runtime-cutover.md#keep-history-across-a-rollback)).
The set is everything beside `HISTORY` that the history needs: the history
itself, its `.surrogate-issues.json` index, `served_forecasts/`,
`history_repairs/` and `history_repairs.notes.json`; any of them may be
absent, and none may be a link.

- `where` prints the history the jobs of `PROJECT` write, absolute: the
  `[predict] history_path` of `PROJECT/config.toml`, a relative one taken
  from `PROJECT`, the directory the jobs run in.
- `--history` must be absolute: a relative one, resolved from another
  checkout, named another runtime, whose save recorded every member absent.
  `SNAP` and `AWAY` may be relative; they are made absolute first, and may
  not be a member or lie inside one, nor overlap each other, compared as
  the file system compares them: an existing ancestor that is the other
  path itself, however spelt, or, for parts not created yet, names equal
  but for case or Unicode normalization (macOS volumes ignore both).
- `save` refuses while a job holds the history lock, a member that is a
  link or holds one (the older writer writes through a link into the
  snapshot's files too), and a `SNAP` that exists, which it leaves as it
  is (it may be a completed save). It records the set's
  exact inventory in `INVENTORY.json`: every path's type, every file's size
  and SHA-256, each archive's modification time in nanoseconds (the repair
  queue reads a later time as another build serving the issue), and each
  missing member as absent; only a missing member
  counts as absent, and any other error reading one stops the save. It
  copies the members that exist, checks the copy against the inventory
  (times aside: restore gives them back), flushes every file and directory the inventory records, deepest first,
  then `SNAP` and its parent (`F_FULLFSYNC` on macOS; any failure stops the
  save), and writes `COMPLETE`, holding the inventory's SHA-256, last,
  flushed with its directory. A save that fails after creating `SNAP`
  leaves no `COMPLETE` there, also when the marker's own flush fails (it is
  removed; if even that fails, the message says to delete `SNAP`), and
  says to delete that directory and save again.
- Times are compared only where the inventory or plan records them, and
  every path, type, size and digest always is: a snapshot or recovery
  plan from a build that recorded no times (9a2f6f3) restores and
  recovers, without archive times to give back. Compared everywhere, both
  failed their checks after an upgrade, and the recovery could not finish.
  Such a snapshot's queued repairs did record times: when a pending
  entry's `archive_stamp` names the bytes its archive holds at another time
  (in the snapshot or as staged — a copy that did not keep times, `cp -R`
  say, or staging onto a coarse volume), `restore` stops before the swap,
  exit 1, listing each archive with the entry's time, the snapshot's and
  the staged copy's, under a heading for where they differ, each with its
  own remedy: the snapshot at another time that staging rounded back to the
  stamp, the snapshot at another time that staging kept, or the snapshot
  at the recorded time that staging changed (a mixed batch once named
  every archive "rounded back", under one remedy that said to retime
  sources already at the recorded time). An entry whose document is the
  archived bytes is not counted: the next drain completes it without a
  write, leaving the archive's bytes and time, whatever that time is. Restored with a
  changed time, the next drain took the new time for another build serving
  the issue and dropped the pending forecast; giving the archive the
  stamp's time would hide a republication that did happen. The snapshot
  and the staged copy are both checked, once staged, just before the swap:
  checked in the snapshot alone, a time changed while staging (a copy
  rounding it, or the snapshot retimed meanwhile) was installed; checked in
  the staged copy alone, a snapshot holding a later serving, rounded back
  to the stamp by a coarse copy, was. Restore the original, or a copy made
  with nanosecond times (`cp -pR`, `ditto`; `rsync -t` rounds them to the
  second on macOS, and `cp -R` drops them) onto a volume that keeps them;
  an archive whose snapshot time is already the recorded one needs only
  that volume. If no other build served those issues after the repairs
  were queued, give each archive in the snapshot its recorded time (the
  message gives the command) and restore again. If one did, `--accept-archive-times`
  restores the staged times as they are and leaves the usual repair
  decisions in effect — the next drain takes each such archive as served
  again, dropping a stamped entry and holding an unread retry of it for an
  operator — **except** when a snapshot archive held another time while
  staging rounded it back to the stamp, which `--accept-archive-times`
  still refuses because installing it would replace that later serving
  instead of dropping the repair.
- `restore` refuses a snapshot without a `COMPLETE` that names its
  inventory, or whose content differs from it in any way (a missing,
  extra, changed or retyped path, at its top level too, where only
  `INVENTORY.json`, `COMPLETE` and the saved members belong; an archive's
  time aside), and an `AWAY`
  that exists or is on another volume than the history, before touching a
  live file. It then takes the history lock, stages the saved members in
  a `.restore-*` directory beside the live ones, gives each staged archive
  the time the inventory records, and checks them against the inventory,
  times included, so a snapshot copied without its times (to another
  volume, or by another tool) restores with them; a restore that kept a
  changed time had reported success, and the next drain dropped the
  pending forecast as served again. It renames every live member into
  `AWAY`, then each staged member into place, never onto an existing path,
  and checks the restored set, times included. A member recorded absent stays absent. `SIGINT`, `SIGTERM` and
  `SIGHUP` wait until the swap and its check end. Any failure or exception
  in them, the check's included, undoes every rename, newest first. When
  an undo fails, it stops there and writes the moves that remain, with
  the live set's inventory from before the swap, to `AWAY/RECOVERY.json`
  (printed instead when that fails), and prints the `recover` command.
- `recover --plan PLAN` takes the history lock and makes the plan's moves
  in order from the first not yet recorded, each only onto a vacant path,
  recording each in the plan; a move whose source is gone and whose
  target exists was made before it could be recorded. It stops at the
  first move that fails, or whose source and target both exist or neither
  does, making no later move. Once all are made, it checks the live set
  against the plan's inventory, then removes the `.restore-*` directory,
  the plan and the empty `AWAY`.

Exit status: 0 when done (`saved …`, `restored …` or `recovered …`, with
the absent members; a signal held during the swap is noted on stderr); 1
when it stopped with the live set as it was (`stopped: …` on stderr): fix
the cause and run it again; 3 when the live set is split (`RECOVERY NEEDED:
…`): with the jobs still stopped, fix the cause and run the `recover`
command it prints, again until it exits 0, then run the restore again.

## `recover`

> restore live evidence after an automatically published degraded forecast

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--semantics` | `auto` \| `inst` \| `mean` | `auto` | truth semantics for readiness recheck and backtest |
| `--methods` | comma-separated methods or `all` | `all` | recovery backtest methods |
| `--window` | `expanding` \| `rolling` | `expanding` | recovery backtest window |

Concurrent requests deduplicate on `artifacts/auto-restore.lock`.
After acquiring it, `recover` waits for `pipeline.lock`, re-runs automatic
selection, and exits successfully if serving is already ready. Otherwise it
runs `build-dataset` → `backtest --source live` → `report`, stopping at the first
nonzero result. The recheck avoids repeating expensive work after another
maintenance or recovery process has already restored readiness.

---

## `prune-scores`

> delete superseded scores files

| Flag | Default | Meaning |
|---|---|---|
| `--dry-run` | off | list what would be deleted without deleting anything |

Retention: the **newest three files per group** (product × kind × window) are
always kept, as are evaluations referenced by the active release and releases
within the last **7 days**. If an upgraded installation has a genuinely absent active
pointer, the newest current approval under canonical sequence ordering is protected
in addition to recent served-document references. An explicit empty/degraded pointer
keeps its existing meaning and does not trigger the newest-approval fallback.
Explicit active/recent-served legacy references preserve known evaluation IDs.
Uncertain legacy clocks suspend deletion rather than granting approval. This
retention-only protection never authorizes serving or replay. Unverifiable references
stop published-score pruning conservatively with a specific reason, including an
unreadable output named by an output-path-only pointer. Any unreadable
or non-object release JSON file suspends published-score deletion, even if it is
not active: its age and evidence references cannot be verified. The diagnostic
names the affected paths; invalid references name the release ID. This applies
under `--dry-run` too. These protection skips retain the existing exit code **0**;
abandoned-temporary recovery still runs and its failures retain their existing
exit behavior. Repair the affected release files before retrying. Catalog rows survive
deletion, so the history ledgers stay intact — only the bulky per-case scores are
removed. Published files the evaluations catalog has never seen are skipped,
never deleted.

Pruning also sweeps abandoned historical receipt stages in real score quarantine
archives. It checks stage identity under the score write lock. Both preview and
apply list these stages by their paths relative to `scores/`. The reported size
estimates reclaimed bytes from receipt stages with a single link at the time of
the check. Removing a stage linked to a published receipt still counts as one
removed entry. If the lock is busy, the stage sweep is deferred and published-score
retention continues.

Each completed pruning check records clear/suspended verification through the
existing structured run diagnostics, also under `--dry-run`. Reports/dashboard
display that recorded result with its timestamp instead of rescanning the full
served-document archive. A later clear check replaces an earlier suspension;
a failed or unverified attempt does not erase the last recorded check. The check
time/age and latest attempt are displayed separately; later failures remain amber.
Legacy diagnostics cannot establish a clean check. Completed verification survives
catchable audit interruptions and later deletion/output exceptions in the same invocation or stage journal row,
without changing the original exception or pruning exits. Pruning itself always verifies
freshly before deciding deletions. Direct dashboard checks of loaded artifacts and
the active pointer remain live. Valid legacy filename identities are compatibility
information for retention, not serving approval or unreadable-file alarms.

Protection diagnostics show at most 20 issue samples plus counts and the full
JSONL audit reference. Every affected path remains in
`<artifacts dir>/history/pruning_verifications/<check-id>.jsonl`; journal rows
carry the unique check ID and nullable audit/count/error metadata. Audit write
failure is explicit and cannot permit score deletion. Audits use the
[documented layout and 90-day/reference retention](outputs.md).
Dry runs may write diagnostic telemetry/audits but never delete audits, abandoned
audit staging files, or scores. A clear dry run can supersede an earlier protection
suspension, but cannot clear an outstanding pruning execution failure. Recovery
requires a successful clear non-dry-run prune. Nullable `dry_run` check metadata
takes precedence over valid recorded arguments; absent or malformed legacy mode
is unknown and cannot establish execution recovery.

Checks are identified and bounded progress is recorded before audit I/O. Audit
publication flushes and synchronizes the staged file, links it exclusively, then
synchronizes its directory. Hard-link or synchronization failures leave an explicit
unavailable or unconfirmed audit and preserve samples and score protection without changing exits.
A nonblocking audit-directory lock coordinates publication and cleanup; its
contention is informational, not command exit 75. Catchable interruptions retain
an incomplete-publication diagnostic; SIGKILL and power loss cannot guarantee a
journal entry. There is no alternative publisher for filesystems without hard links. A successful exclusive link records an
`audit_candidate_path` immediately under the same check ID. It identifies a complete
but **unconfirmed** audit until synchronization and lock release succeed; only then
is `audit_path` confirmed. Failures after linking retain the candidate, never adopt
an existing collision target, and do not permit score deletion. Confirmed and
unconfirmed references use the same relative artifact labels in CLI, reports and
dashboard. Retained run references protect both; a valid older check ID can protect
its exact matching complete audit without asserting confirmation or rewriting history.
Cleanup handles file-local revalidation/deletion failures independently, while
uncertain run references still stop all audit/staging cleanup. Within 20 cleanup
notes, an overall abort summary takes precedence and omitted issues are counted.
Dry runs perform the same reference verification but delete nothing.
Every cleanup records one informational summary, including clean/no-op cleanup.
Nullable `dry_run`, `deleted_audit_count`, and `deleted_staging_count` metadata
report the actual mode and successfully completed unlinks. Dry-run deletion counts
are zero. Nullable `eligible_audit_count` and `eligible_staging_count` separately
count unreferenced files passing final signature revalidation; a completed dry run
prints “Would delete” for these counts. An aborted check reports only verified
eligibility so far. Eligibility does not assert that an unlink succeeded.
Missing legacy counts/mode remain unknown. The nullable `cleanup_completed` flag
records whether cleanup finished; default results do not invent an execution, and
recorded legacy evidence without a known outcome is `audit_cleanup_unverified`.
The shared `CleanupOutcome` property drives wording, classification, and emitted
completion flags. Contradictory abort/completion inputs are rejected. Known partial
deletion counts remain independent of unknown final status. A later lock-release failure
preserves completed counts and does not imply earlier deletions were undone.
These diagnostics change neither the command exit nor failure counters.

Library callers should pass literal text to `RetentionVerification(details=...)`;
its `.details` view round-trips without changing genuine path/category-like prose.
Use `from_legacy_details(...)` explicitly for labelled legacy strings. Formatted
labels remain available through `.formatted_details`. The typed adapter accepts
the constructor's positional metadata, nullable sequences and typed issues; only
explicitly supplied labelled text receives prefix normalization.

Nonempty cleanup `raw_failures` without explicit issues replaces failure-derived
entries, including during `dataclasses.replace`; shorter input removes the old
tail while preserving each failure's recorded role. Empty metadata preserves
canonical entries. With explicit issues, compact failures require a unique,
order-preserving association; unmatched issues retain no failure metadata.
`aligned_failures` supplies and exposes exact positions, including null slots,
for duplicate or otherwise ambiguous issues. Its length must match the issues,
and nonempty compact and aligned input cannot be combined. Explicit empty issues
still clear evidence. Changing a completed cleanup to aborted requires both
`aborted=True` and `completed=False`.

`AuditCleanupFailure.failure_role` is nullable: `abort_cause`, `file_local`, or
unknown. Capture sites assign known roles; list position, overall outcome,
operation names and raw prose do not establish them. Explicit legacy issue
categories can supply recorded role evidence. Unclassified raw failures use a
fixed neutral cleanup explanation. `issue(aborted=...)` remains an explicit
compatibility adapter and rejects conflicts with a known role. An abort-cause
entry requires `aborted=True`; changing a result to completed while retaining
that evidence is rejected until it is explicitly corrected or replaced.
Filtering out the cause never transfers its role to the next file failure.

Cleanup/check identity and its diagnostic batch remain bound across result copies.
Nullable `progress_id` identifies the logical check independently of a copied
check's current ID. Later authoritative verification and cleanup batches replace
their respective predecessors, with one summary per logical check and stage in
standalone or embedded journaling. Independent checks remain separate. Legacy
check IDs supply the fallback identity; unidentified batches retain exact
deduplication. Identified batches retain repeated issue occurrences, including
identical samples; idempotence applies to batch delivery, not to evidence within
one batch. Progress-only verifications emit summaries and remain distinct at
equal timestamps. Older summary-less progress rows recover a consistent stored
identity; conflicting or malformed identities cannot establish a clear check.
Strict construction validates identities. Progress capture independently contains
ordinary diagnostic failures; merging and serialization run inside the recorder's
protected boundary, never in the calling `finally` arguments. Malformed fields
retain bounded JSON-safe evidence with a `metadata_invalid` marker and no trusted
ownership. An `invalid_diagnostic_metadata` fallback preserves a core row if
optional processing fails. Storage remains best effort. Neither path masks the
command return or original exception/cancellation. Repeated untrusted delivery is
safely deduplicated without hashing unchecked values or equating bounded previews. A summary starts an authoritative batch;
a later summary for the same stage/owner replaces the preceding batch even within
one concatenated input. Sample multiplicity and the relative order of surviving
items remain intact, including interleaved check owners. Without a summary,
legacy samples form one batch per owner per input; repeated values do not imply
another delivery.

Replacement ownership depends on a recognized retention stage and valid identity,
independently of other payload fields. A valid final snapshot therefore replaces
damaged progress for that stage/owner; malformed ownership cannot replace it.
Serialization validates each field once against cached declared annotations,
normalizes supported string/integer subclasses (including enums), and distinguishes
booleans from integers.
The cache follows each concrete diagnostic class. Primitive extension fields are
supported; unsupported annotations damage only their fields, preserving base
stage/identity evidence. Checks use actual primitive classes rather than a
spoofable `__class__`; strict domain identities and retention states reject invalid
inputs with `ValueError`.

`CommandOutcome.normalize` establishes trusted values before any pipeline policy,
hint transport, or recorder projection. Real integer subclasses/enums are
normalized. Internally returned exits must be integers 0–255. Negative child
signals are converted only at an explicit subprocess boundary through
`CommandOutcome.from_subprocess`; internal negatives, booleans, floats, strings
and out-of-range integers become exit 1 with
`invalid_command_outcome` and bounded original-value evidence. Such outcomes stop
dependent stages even when a stage normally permits continuation. Valid exits with
invalid optional classifications retain the exit and record null classification
plus damage; every pending/promotion exemption uses normalized values. Repeated
normalization does not duplicate damage.

Standalone wrappers remain compatible with the previous runtime: if
`CommandOutcome.from_subprocess` is absent, child return codes use that runtime's
existing `normalize` API. This fallback applies only to the child-result boundary
and preserves ordinary publishing and maintenance without requiring a source update.
This guarantee covers ordinary operation only. Shadow requires compatible source,
wrappers, the named preflight interface and a matching frozen enrollment. With a
runner that lacks the named action, the wrapper publishes normally, reports the
unclassified preflight failure and returns 1 when shadow was requested.

Backtest outcome hints are optional transport. Ordinary validation, encoding and
filesystem failures cannot prevent the recorder attempt or change the return
value. Invalid optional outcome classifications are null in hints and recorded
as null with bounded damage evidence, and grant no maintenance continuation
exemption. Cancellation still propagates and uses the existing null-exit/error
journal convention.
Invocation and embedded-stage exceptions are captured explicitly, including hint
cancellation; the recorder never infers them from a caller's handled exception.
Success inside an outer `except` records its numeric exit and no unrelated error.

Malformed or conflicting check groups are quarantined separately, preserving
unrelated valid checks. Reports add `verification_unknown`: the last valid check
stays visible, but unresolved damage is amber. A valid clear check must be recorded
strictly after the damaged run's ending clock to resolve that uncertainty. Equal
clocks and suspended checks do not resolve it. A later clear dry run can resolve
verification damage. Execution recovery is independent: a successful apply run
with an independently valid selected clear check clears an execution failure even
when another group in its row is damaged. That damage still leaves the panel amber
until a strictly later clear check. Valid equal-clock checks retain persisted-order
precedence. Malformed entries, absent/non-string stages and contradictory retention
stage metadata create uncertainty; valid unrelated components are ignored.
Known `retention_audit_cleanup` damage remains separate even when it shares a
verification identity. A cleanup item claiming a verification verdict remains
contradictory evidence and is quarantined.
Cleanup has an independent assessment. Reports add `cleanup_evidence_unknown`,
`cleanup_recorded_at`, `cleanup_outcome`, and a fixed safe `cleanup_warning`.
Malformed cleanup metadata raises a separate amber warning without changing
verification, execution recovery, failed-run counts, or exits. The last valid
summary remains visible; absent legacy evidence means `not_recorded`.
A valid cleanup summary with a clock strictly after the damaged run ends clears
cleanup uncertainty, including dry runs and summaries reporting incomplete cleanup.
Equal clocks cannot clear it. Known cleanup outcomes remain informational, and
missing legacy recording clocks are displayed as unavailable rather than invented.

Detail-only samples from historical writers remain literal evidence, including
duplicates. Only the exact fallback strings `published-score protection verified`
and `published-score deletion suspended: protection could not be verified` may
represent verdict-only rows. Available summary/omission counts distinguish those
verdicts from samples with identical text; inconsistent or ambiguous evidence
remains uncertain. Neither clear nor suspended verdict-only rows create samples. A sample-free
legacy suspension without a recorded count remains suspended with an unavailable
count. Additive nullable `issue_count_known` diagnostic metadata preserves this
state: false means unknown, shown as null in the report's `issue_count` and
`omitted_count` and an em dash in the dashboard. Integer library compatibility views still return recovered
sample counts. Explicit counts and actual sample multiplicity remain validated.
Ownerless legacy checks retain raw clock grouping, including distinct missing and
explicit clocks and different offset strings for the same instant. Parsed clocks
still control validation and sorting; historical artifacts are not rewritten.

JSON omits `progress_id` only when both identities are valid and equal; renamed or
progress-only samples keep it. Empty `audit_cleanup_diagnostics=()` retains its old omitted-batch
meaning; incompatible nonempty batches are rejected. No historical rows change.

Publication explanations use the recorded link checkpoint and nullable `operation`
metadata. A staging-file synchronization failure before linking means no audit
was published; failures after linking keep the candidate explicitly unconfirmed.
Historical `audit_lock_contended` and `audit_link_failed` reasons also establish
failure before linking, unless a linked candidate is recorded. Legacy sync failures
without a known phase receive neutral wording. Cleanup abort wording refers to
recorded progress rather than suggesting deletions before acquisition. Raw error
prose never supplies these explanations; nullable `error_type` retains the original
exception class separately in internal diagnostics.

The latest attempt may be `contended` (exit 75) or `unknown` (unresolved malformed
run evidence). Contention creates no protection-failure warning and clears none;
known suspensions and outstanding failures remain visible. A successful explicitly
clear non-dry-run verification supersedes execution failures. Multiple completed checks in one journal row
remain independently readable; the newest recorded check wins. Public path labels
are derived from stored paths, never by replacing directory names in prose.
Public explanations come only from allowlisted category/reason templates; raw exception prose never supplies public text. Unknown codes and unstructured legacy details receive a neutral explanation and diagnostic reference. Original detail and full paths remain in diagnostic evidence. Audit-publication causes are separate from protection causes. Audit availability and up to 20 compatibility notes are
shown separately from the 20 issue samples. Structured notices have omitted-note counts; legacy strings display their full aggregate count without revealing raw text. Audit labels
use the same formatter in CLI, report, and dashboard output.

Cleanup notes also use fixed safe explanations: an abort never prints raw
filesystem exception prose. Detailed internal diagnostics retain the original
cause and exact path when known. Cleanup remains informational, including lock
contention; ordinary I/O timeouts are not classified as lock contention. Audit
publication reports the failed operation (link, synchronization, cleanup or I/O)
separately from its known cause, so access-denied or missing-path messages do not
hide hard-link failures. A busy audit directory means no audit was published for
that check; no retry is scheduled. Missing releases, releases without eligible
approvals and invalid evaluation evidence have distinct explanations.

Report explanation summaries coalesce repeated fixed messages while retaining
individual affected paths and issue counts. Compatibility notices are informational,
including legacy unstructured notes; they do not change protection health. The
same bounded typed sample projection and artifact formatter serve all renderers.

Only private `.score-stage-v1.scores_*.parquet.<16 lowercase hex>.tmp`
payloads and their `.lease` companions participate in automatic recovery.
Recovery discovers candidate names outside the guard, then coordinates one
candidate at a time, revalidating it and probing a fresh lease without waiting.
It releases the guard between candidates, reports active stages and reclaims
inactive ones. A busy directory guard defers the remaining candidates; a
directory-guard release failure stops the temporary-recovery pass because ownership
is uncertain. `prune-scores` retains the partial temporary counts and release
diagnostic, then continues published-score pruning under its existing retention
rules and returns **1**, including under `--dry-run`. The run journal records
`failure_kind="score_coordination_release"` and the diagnostic in `error_detail`.
This failure survives the early return when the active release cannot be verified.
Backtest startup instead fails before starting writers. Both commands print partial
progress on stdout and the fatal release diagnostic once on stderr.
Directory acquisition I/O errors produce one directory-level diagnostic and stop
the pass. If disappearance of the scores directory is observed before acquisition,
recovery stops without recreating it. Removal after the existence check can race
with parent-directory creation by `score_write_lock`, `locked_path` or FileLock;
this is not a strict noncreation guarantee. Candidates whose payload and companion
have both vanished are skipped without creating a companion, including during dry runs.
Payload-only allocation
remnants and lease-only post-publication remnants are safe to reclaim under this
protocol. Only regular, non-symlink files are eligible. Recovery is independent
of the catalog and active release, because these payloads were never published.
Legacy `.scores_*.parquet.<token>.tmp` and other atomic-store temporary files
remain untouched: an older or uncooperative writer may still own them. Remove
legacy leftovers manually only after verifying their writers have stopped.

`--dry-run` lists eligible payloads without explicitly deleting payloads or lease
companions; lock metadata and normal command telemetry may still be created.
Temporary-file paths, counts and freed bytes describe payloads only and are
reported separately from completed evaluations. Lease housekeeping does not add
to these counts. Expected per-file I/O failures are reported and processing
continues with other candidates. Successful deletions remain counted even if
lock release fails; guard contention or release failure stops the remaining pass.
Payload disappearance alone is harmless; a subsequent lease-release or companion
cleanup error follows the ordinary standalone-error policy and remains visible.
Unexpected programming errors in discovery, validation, deletion, lease release
or standalone companion removal propagate
and fail the command, with completed payload counts and bytes attached as an
exception note (eligible counts in a dry run). Ordinary secondary companion-cleanup
errors annotate a pending failure, including cancellation or process exit; newly
raised cancellation/process-exit exceptions propagate with the original context.
Diagnostics identify directory-guard release, payload
removal, lease release and companion removal failures separately. A committed
publication remains successful after ordinary housekeeping errors, with a warning.

Always run `--dry-run` first. Deleting an evaluation still referenced by a live
release would leave serving unable to justify what it is doing.

Publication protection fails closed on corrupt/non-object releases, malformed or
unreadable approval events, denied directory listings, corrupt active pointers,
unreadable served archives and uncertain legacy publication clocks. Every
published score is retained and `skipped` names the exact source. Only genuine
pointer absence enables newest-current-approval fallback. Future managed clocks
remain valid under current sequence ordering; future legacy clocks cannot
establish retention age. Published-score suspension keeps its existing exit code;
score coordination release errors still return 1. Dashboard artifact warnings
expose damaged verification inputs. Repair the named source and rerun a dry run;
do not delete approval history to silence a warning.

### Standalone daily-wrapper calendar freshness

`daily-maintenance.py --scheduled-at HH:MM` defaults to `02:15` in the scheduler
host's local calendar and does not change an installed job. Skip only when the
last successful run started between the most recent slot and now. Late wake-up
or manual starts cannot suppress the next day's slot. Ambiguous slots use their
earlier occurrence; nonexistent slots advance to the first valid local minute.
Future stamps do not suppress work. Successful stamps preserve symlinks and modes;
failed, pending and restore runs leave them unchanged. Stage faults return 1 and
name the logical stamp path; configuration/argument faults return 2.

Authoritative command exits are integers 0–255; recognized negative subprocess
signals become `128 + signal`. Invalid exits return 1 with
`invalid_command_outcome`, retain original exit/classification in bounded damage
evidence and never receive pipeline continuation exemptions. Annotation failures
are isolated per extension field, with inherited primitive wire fields retained.
Verification and cleanup share lineage grouping, not recovery policy; each has
its own dashboard status color and uncertainty boundary.
