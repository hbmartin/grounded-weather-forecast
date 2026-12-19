# Weather job storage and cutover

The launch agents accept two local environment settings. Set
`GWF_REQUIRED_MOUNT` to the actual mounted volume and `GWF_RUNTIME_ROOT` to an
existing directory beneath it. Configure the same absolute SQLite destination as
`database_path` in the station collector's TOML and `[station].db_path` in
`config.toml`. For the Lake Arrowhead host the mount is `/Volumes/Pro2T`, the
runtime root is `/Volumes/Pro2T/weather/runtime`, and the database is
`station/aw2sqlite.db` under that root.

## Stage a launch bundle

Keep the launcher and its helpers in a revision-named bundle on the system disk.
The launch agents select a complete bundle with absolute paths. The runtime
lease and log checks still use the configured external volume. Set
`GWF_REQUIRED_MOUNT` and `GWF_RUNTIME_ROOT` in each runtime-backed source
plist, and populate the root with `scratch`, `cache/uv`, `logs`, `publish/staged`,
`station`, and `backups`. Keep datasets, artifacts, reports, forecast archives,
and the provider cache on the configured volume.

Run the staging tool from a checkout of the requested Git revision. The tool
checks that its own source and the supervisor match that revision. Use an
internal-disk Python 3.13 or newer and a private staging directory below the
configured runtime root. Run the tool using that selected interpreter or a
virtual environment based on it. The current agents can keep running.

```bash
uv run --python "$INTERNAL_PYTHON" python docs/launchd/stage_launch_bundle.py \
  "$DEPLOY_REVISION" "$INTERNAL_BUNDLE_ROOT" "$RUNTIME_ROOT/backups/$DEPLOY_REVISION" \
  "$INTERNAL_PYTHON" /absolute/path/to/configured-agents/*.plist
plutil -lint "$RUNTIME_ROOT/backups/$DEPLOY_REVISION/"*.plist
```

Pass only the runtime-backed agents using this launcher. The staging tool
preserves labels and schedules, removes launchd stdout and stderr paths, and
pins the launcher and standalone wrapper to the same bundle. It sets the
launchd working directory to `/` so launchd can start the launcher when the
data volume is unavailable. The supervisor enters each configured project
after checking the runtime. Keep each old bundle and its exact plist set
together for rollback. A bundle manifest mismatch stops the job before uv runs.

## Job logs

Use `GWF_JOB_LOG_VIA_UV=1` for native uv jobs, including the stock prediction
and maintenance agents. The launcher starts `runtime_exec.py` in the project's
existing uv environment. The helper opens the required job log under the
configured runtime root before invoking the job.

`GWF_JOB_LOG_VIA_UV=1` works only when the job's command is the uv executable
itself; the launcher refuses anything else with exit 64. The `poll`,
`ingest-ensembles` and `ingest-neighbors` templates start `/bin/sh -lc ...`, so
replace that command with direct uv arguments before routing them through the
launcher:

- `poll`: `__LAUNCHER__ collector __COLLECTOR_REPO__ __UV__ --directory
  __COLLECTOR_REPO__ tool run --from "omni-weather-forecast-apis[cli]"
  omni-weather --config ./config.toml --lat __LAT__ --lon __LON__ --sqlite
  __FORECASTS_SQLITE__`
- `ingest-ensembles`: `__LAUNCHER__ ensembles __REPO__ __UV__ --directory
  __REPO__ run --project __REPO__ grounded-weather-forecast --config __REPO__/config.toml
  ingest-ensembles`
- `ingest-neighbors`: `__LAUNCHER__ neighbors __REPO__ __UV__ --directory
  __REPO__ run --project __REPO__ grounded-weather-forecast --config __REPO__/config.toml
  ingest-neighbors`. Its job log is `logs/neighbors.log` under the runtime root.

Standalone prediction and maintenance wrappers require
`GWF_JOB_LOG_VIA_UV=off`. A different mode is refused at staging and startup.
Supply a direct `uv run` command with the absolute wrapper path as
the script immediately after `python`, `python3` or `python3.N`. The launcher
accepts the global `--directory` option before `run`. It accepts `--directory`,
`--project`, and `--python` with values and `--locked`, `--frozen`, `--offline`,
`--no-sync`, and `--quiet`/`-q` as switches in the run options.
An optional `--` ends the options. Symlinked standalone installs are resolved
before checking their sibling helpers. For direct commands that can open their
runtime logs without uv, omit the setting or use `0`.

The launcher gives the configured Python interpreter five seconds to report
that it supports Python 3.13 or newer. An unusable interpreter exits 75 with
one system diagnostic. The supervisor then starts the actual bootstrap once and waits up to
60 seconds for confirmation that the required runtime log has opened. Invalid
arguments exit 64. Missing volume, invalid bundle, refused log, uv startup
failure, and startup timeout exit 75 with one macOS system diagnostic. The
startup deadline ends at log open. At that point application startup errors
and job output go to the runtime log, and the job can continue past 60 seconds.

### Finding a failed start

List the diagnostics with `/usr/bin/log show --last 1d --style compact
--predicate 'process == "logger" AND eventMessage BEGINSWITH "ERROR mode="'`.
Use the full command path in zsh. Check `launchctl print gui/$(id -u)/LABEL`
for the agent's state, PID, and last exit code. A running agent can still be
within its startup window. Check the runtime log for errors after it opens.
Missing log and missing diagnostic on an exited agent can indicate launchd
could not execute the launcher or its system-disk interpreter.

## Rehearse

1. Back up the original plists, job helper code, configs, and active release
   pointer onto the configured volume. Preserve the publishing floor, held
   forecast and complete station staging set in `publish`. Protect config and
   plist copies that may contain credentials.
2. Use SQLite's backup API to copy the running station database. Check
   `PRAGMA quick_check`, the observation count and the newest timestamp on the
   copy. Preserve the receiver identity sidecar and metadata beside the new
   database. SQLite recreates its WAL and SHM files.
3. Validate copied plists with `plutil -lint`. In an isolated on-volume workspace,
   pin the final deployment commit and use its source and config to build a
   dataset, run alignment and predict, so the exact revision is exercised even
   for an operations-only change.
   - Approvals carry over only while they stay compatible with the candidate's
     evidence identity, config fingerprint and dataset signatures. The
     evidence identity, `evaluation.code_identity()`, covers the backtest,
     blender, input-preparation and truth code (`EVIDENCE_ROOTS`). It does not
     cover selection, serving, reporting or dashboard code, whose own
     identities only re-elect or attribute.
   - Print the candidate's identity with
     `uv run python -c "from grounded_weather_forecast.evaluation import code_identity; print(code_identity())"`
     and compare it with the `code_version` that each selection of the live
     approval records.
   - If they differ, backtest all live products in the workspace and predict
     again.
   - Re-run the precipitation fit election on the workspace's rebuilt dataset.
     The damped precipitation blend keeps its residual α fit on a replay
     scored with the pre-cutover providers
     ([combination](../methods/combination.md)), so the decision is checked
     on the cutover dataset. Run the versioned check from the workspace
     checkout, writing its scores to a scratch directory under the runtime
     root that does not exist yet (the check creates it):
     `nice -n 10 env POLARS_MAX_THREADS=4 uv run python scripts/check_precip_cutover.py --config <workspace>/config.toml --out <runtime>/scratch/<dir>`.
     It reads the matrices only when they match the workspace dataset's
     manifest, then backtests `precip_mm` and `precip_sum_mm` with every
     registered method, once as built and once with the damped blend fitted
     to the served expression, writes both score sets and, last, a receipt
     binding them to the identities they ran under, the script's own digest
     and each file's digest, and elects every slice under `mcs` with the
     configured references. It prints the dataset, config and code
     identities and the script digest, and per slice each fit's elected
     method and gate reason (fallbacks included) and their MAE on the cases
     both fits scored. `--scores <dir>` re-elects from the files a run
     wrote, without backtesting, and stops when a score row, the receipt or
     a file's bytes disagree with the current run. Either way it checks
     every live dataset file against the manifest again before the verdict,
     and holds the dataset lock while it writes the receipt; it stops if
     the dataset was rebuilt, half-published or cannot be verified, or if
     the config's scoring or election settings or the script changed during
     the run: do not rebuild the dataset or edit the config while it runs.
     The receipt names the election identities too, under `mcs` and under
     the deployed rule; a `--config` path that names another file at the
     end stops the run, and the config is read again through the path and
     its first target. Do not switch the config link while it runs. The receipt names the script bytes that
     ran, so run it from the pinned workspace checkout. The 2026-12-17 scores in
     `runtime/scratch/r7-rain/` were scored on dataset `441d550d10bcbc32`,
     so re-electing them stops (exit 1) and cannot stand for this step.
     - **Proceed** (exit 0) only if every served hourly rain slice (`0-1h`
       through `48-96h`, each bucket starting below 96 h) is elected by both
       fits on shared cases, and the served-expression fit moves at least
       one of them to a method with a higher shared-case MAE. That is the
       agreed veto, so the residual fit stays. A slice missing from either
       fit, one a fit elects nothing for, or one without shared cases stops
       the check (exit 1). Daily slices are printed but never decide: they
       score raw daily amounts, while readers receive amounts reconciled with
       the hourly path, so the decision rests on the hourly elections.
     - **Stop and report** if no hourly slice does, if either fit elects
       nothing or shares no cases for a slice, or if the identities change
       between the fits. The script exits 1 and names the reason.
   - The top-level `release_ids` is the union over every emitted point, so a
     single surviving hourly approval makes it non-empty while whole products
     serve unattributed. Check attribution per slice instead, on a `predict`
     of a fresh issue (not a `--now` replay, which appends nothing). Its
     output must report `appended N rows` with N above zero. Then run
     `uv run grounded-weather-forecast --config config.toml verify-attribution --forecast <ready forecast>`
     in the workspace; it must exit 0. It expects every slice of the newest
     approval that serving can emit (hourly below 96 h, daily below lead day
     10, minutely `minutely_*` constructions), joins served values to it
     through the canonical lead buckets, and names every override, inside
     approved slices too. It also requires the issue's history to hold the
     document as one numbered revision, every row carrying the workspace
     checkout's `serving_identity()`, and the issue's archive to hold the
     document; print that identity with
     `uv run python -c "from grounded_weather_forecast.evaluation import serving_identity; print(serving_identity())"`
     rather than quoting one. See [`verify-attribution`](../reference/cli.md#verify-attribution)
     for the overrides it accepts. If it reports an approved slice missing or
     served without its approval, backtest again; do not switch on a partial
     set.
   - Check that the ready forecast has hourly temperature and humidity
     intervals. Exercise an hourly write error, including a history archive
     that cannot be read, through the hourly wrapper itself: `predict` must
     warn `history deferred: …; repair queued` and exit 0, the wrapper must
     still publish, `history_repairs/` must hold the shipped document, and
     the next scheduled `predict` must print `completed the queued history
     of …`, leaving the queue empty and the issue's archive equal to the
     shipped file. Exercise the missing-mount and required-log refusals
     before installing the agents.
4. Rehearse the rollback `ProgramArguments` and `GWF_JOB_LOG_VIA_UV` pairs with
   the migrated runtime settings. For an original `/bin/sh` command, use shell
   redirection if the launcher can write its runtime log. If only uv can write
   there, rehearse an equivalent direct-uv command with `GWF_JOB_LOG_VIA_UV=1`.
   Rehearse the history restore too, on a copy of a history that has
   `revision` values and a revised issue: save it with the jobs stopped, run
   the older `predict` against it, then restore it as in
   [Keep history across a rollback](#keep-history-across-a-rollback), and
   confirm that `revision` and `serving_build` come back and that the
   revised issue's station rows return under the build that served it.

## Switch and verify

Pause maintenance and prediction so they cannot use inconsistent paths.
Stop the collector, take a final consistent backup, and put the checked copy
at the configured station path. Keep the old database as a recovery copy.
Install the helper code and new job definitions and boot the collector first.
Check that three new observations are stored in the new database before
restarting prediction, maintenance, and the remaining jobs. Install the
independent `verify-served` template at minute 20. Give the `read-daily-report`
caller the same `GWF_RUNTIME_ROOT`, or pass `--published-station`; otherwise its
station fallback stays on the Application Support copy, which is no longer
updated. Confirm a published forecast
using a fresh observation, compatible hourly score evidence and intervals,
standalone served verification, and a readable operator report. Render the
public page with stale station input and confirm forecast freshness remains
visible while the station warning is private.

If the mount is unavailable, leave the writers stopped until it remounts.
If a job fails qualification, restore each rehearsed command and logging
setting together and restore the approved release. Keep the configured mount
and runtime root applied to the restored jobs. Preserve the migrated station
database, including readings after
cutover, and keep both station readers on that destination. Use the saved
configuration and publication state to recover the previous forecast without
rewinding the public issue time. Before the restored jobs append, save the
history as in [Keep history across a rollback](#keep-history-across-a-rollback).

## Diagnose backtest storage failures

Managed backtests, the ones the maintenance wrapper runs under
`GWF_RUNTIME_ROOT`, probe the configured scratch and score directories by
writing, syncing, renaming and removing a disposable file in each directory.
The wrapper marks its child as managed with `_GWF_MANAGED_BACKTEST` whether or
not it could stage the child's outcome file. A project from #210 on reads that
marker, so the probes below also run when a full scratch volume left the child
without one. A project that reads only the outcome path is `main` from the
per-fold probe (#191) up to the marker (#210), and was never deployed: #198
only moved reclamation ahead of the probe. Such a project runs unmanaged under
this wrapper when scratch staging fails, which turns off its per-fold probes.
With `GWF_RUNTIME_ROOT` set it still probes storage at startup and again
before promotion after a live backtest, and the score writer's own probe is
the final check before a score file is replaced. The deployed project
predates #191 and has no per-fold probe.
Its wrapper, and the older installed one, stop the stage when scratch staging
fails and never launch the child, so neither pairing runs unmanaged.
At launch the backtest first creates and lists the score directory without
writing, then reclaims abandoned score stages, then probes: on a volume too
full for the probe's own file, the reclaimed stages are the space it needs.
The probe runs at launch and again at the start of every fold of a managed
`--source live` run. Storage that goes away mid-run therefore stops the
backtest at the next fold boundary, provided the fault is one these probes
detect in the scratch or score directory. On 2026-12-14 it only surfaced at the
end of the hourly product, after 6.4 hours. A fault on another path, such as a
matrix or truth file, surfaces where that read fails, with that path in the
message. The progress snapshot is best-effort and may lag the failure; the
score writer's own probe before it replaces a file is the final check. Before the first
product, the backtest refuses to start with less free space than twice the
largest score file, because a run stages each score file beside its
destination while the previous evaluation stays on disk. That check runs after
abandoned score stages are reclaimed, whose bytes count as free, and after a
verified `--skip-if-truth-unchanged` has returned, since a skipped run writes
nothing. Each product reads its matrix and any required truth
before fitting. The score writer repeats the directory probe before replacing a
score file.

The maintenance log prints the failed operation and absolute path. An
isolated input failure leaves that product's previous verified approval in
place while the other requested products can still be evaluated. A failed
shared storage probe stops promotion. Use the maintenance log and the
[runtime backtest snapshot](../reference/outputs.md#scheduled-backtest-progress)
to correlate failures with the product and fold. A run killed before it could
record its end keeps its `started` row in `data/runs.parquet` until a later run
of the same work (the same command and work-selecting arguments) succeeds; a
retry that fails, raises or is cancelled leaves it open. When a maintenance chain fails, the job log lists
every such run (`open run: <command> started <time> (running|abandoned)`).
That listing and `read-daily-report` are authoritative. The dashboard's
*runs abandoned* alert is only as fresh as the last `report`, which a stopped
chain never reached. When the ledger itself cannot be written, the job log
carries `run ledger not updated ...` with the reason, and the file is left
untouched. A ledger that cannot be parsed is archived as a hard link,
`runs.unreadable-<UTC microseconds>.parquet`, and then replaced atomically by a
new ledger that starts with this row (`run ledger recorded with a warning ...`).
`runs.parquet` is never missing: if the replacement fails, the old ledger stays
in place and the reason names the archive. For a macOS access error,
use a disposable LaunchAgent with the same launcher and interpreter to probe
both directories and read the affected inputs. Compare its result with the
job log and system diagnostics at the time of the failure.

## Replace an existing runtime bundle

1. Exercise the new bundle and its rollback in an isolated runtime with a
   separate publication target. Check the code, dataset, and configuration
   identities against the approved release. Launcher-only changes leave the
   forecast evidence identity intact. If any serving evidence identity changes,
   qualify the new release using the [rehearsal steps](#rehearse).
2. Wait for the current forecast to publish and check that the agents being
   switched are idle. Allow enough time before the next scheduled issue to
   restore the old agents. Back up their exact plists under the runtime root
   with private permissions. Preserve the station collector schedule, station
   database, approved release, and publication state during a launcher-only switch.
3. Boot out each affected idle label, replace its plist with the tested staged
   version, and bootstrap it again. Use the same label and launch domain. If a
   bootstrap fails or the next publication or independent verification fails,
   restore the previous plist set as a unit and rebootstrap those agents.
   For a forecast release change, reserve at least 30 minutes before the
   next issue. Save the current checkout, dataset manifest and referenced
   files, release approvals, active pointer, and the served history as one
   set with the plists: `predict_history.parquet`,
   `predict_history.surrogate-issues.json`, `served_forecasts/`,
   `history_repairs/` and `history_repairs.notes.json` (the bf1547e
   runtime has neither the queue nor the notes file), saved and restored
   together with `scripts/history_snapshot.py` as in
   [Keep history across a rollback](#keep-history-across-a-rollback),
   which records and restores an absence too. Rehearse installing and restoring
   that set before the switch. Keep the station
   collector running throughout a replacement on the existing runtime.
4. Verify that the next scheduled forecast advances the public issue time and
   has ordered lower and upper temperature and humidity intervals on every
   hourly row. Confirm independent verification and the corresponding runtime
   logs. Keep the previous bundle until the new agents have passed these checks.
   Restore the previous launcher and plist set without rolling back the station
   database, publication floor, or release when the switch is launcher-only.

## Keep history across a rollback

A writer older than any history column rewrites the whole
`predict_history.parquet` with its own columns on its first append. That
drops `document_sha256`, which `verify-attribution` needs to vouch for an
archive (a writer from before it leaves every revision `records no
document digest`), and, from older writers, `revision`, which selects the
archived document of a revised issue, and, before `serving_build` existed,
every row's serving build. The history,
its surrogate-issue index, its archives and its repair queue are one set:
copied while a publish runs, the history can predate the archives, and an
issue whose archive no longer matches its rows drops out of station
verification. An older writer also ignores the repair queue. Each queued
entry remembers the issue's archive, so the queue drops an entry instead of
replacing a document the older writer served after it, also when the
older writer serves the very document the entry found there again, since
bf1547e rewrites the archive at every serving and the entry records its
modification time. The queue's own writes are recorded the same way, by
the time of the file it installs, noted before the install, so the older
writer serving again exactly the document the queue last wrote shows too,
also after an install that failed or was interrupted. That takes a
changed modification time: on a filesystem with coarse times, or with a
writer that keeps the previous time, the older writer's file can look like
the queue's, and the queue replaces it. It cannot tell when the entry was
queued with an unreadable archive. A write an earlier build of the queue
recorded proves nothing (#249 could record the older writer's file as its
own), so an entry for which that record is the only reason to replace the
archive waits for an operator, also after the queue was drained under
that build.
An entry that ran records its outcome and never runs again, so a later
drain only removes it. Two or more entries of an issue queued before
entries were marked `records_outcome` wait for an operator, so drain the
queue empty under the previous build before upgrading from any build that
does not mark them; see [`predict`](../reference/cli.md#predict) to release
entries left behind. Keeping the older
writer on its own copy, as below, avoids both.

1. Before an older writer runs, stop every job that writes the history (the
   hourly predict and publish wrapper, maintenance, and any manual `predict`
   or `publish`) and wait until none is running. From this build's
   checkout, with `PROJECT` the project directory the jobs run in (their
   `--project`) and `SNAP` a new timestamped directory under the runtime
   root, outside the history's directory, find the history and save the
   set:

   ```sh
   HISTORY=$(uv run python scripts/history_snapshot.py where --project "$PROJECT")
   echo "$HISTORY"
   uv run python scripts/history_snapshot.py save --history "$HISTORY" --snapshot "$SNAP"
   ```

   `where` resolves the configured `[predict] history_path` as the jobs do,
   a relative one from `PROJECT`, and prints it absolute: check it names
   the live history before going on. Keep `HISTORY` for every step below;
   `--history` must be absolute, since a relative path resolved from
   another checkout names another runtime. `save` records the set's exact
   inventory (every path's type, every file's size and SHA-256, and each
   archive's modification time, which `restore` gives back, since the
   repair queue reads a later one as another build serving; a member that
   does not exist as absent: the queue directory is created on
   first use, and the notes file only when a note has nowhere else to go),
   copies the members that exist, checks and flushes the copy, and writes
   `COMPLETE` last. It refuses while a job holds the history lock, a
   member that is a link (the older writer would write through it into the
   snapshot's files too: replace the link with what it names first), a
   snapshot inside the set (names compared as the file system compares
   them, so a case variant counts), and a `SNAP` that exists, which it
   leaves as it is: never delete a `SNAP` that holds `COMPLETE`, which may
   be the only completed save. A save that fails after creating `SNAP`
   exits 1, leaves no `COMPLETE` there, and says so: delete that directory
   and save again.

   Record each issue's station rows by revision and build, from the
   project directory:

   ```sh
   uv run python - "$HISTORY" > station-rows-before.csv <<'PY'
   import sys
   from pathlib import Path
   from grounded_weather_forecast.serve.history import load_history, station_history
   path = Path(sys.argv[1])
   kept = station_history(load_history(path), path)
   rows = kept.group_by("issued_at", "revision", "serving_build").len()
   print(rows.sort("issued_at", "revision").write_csv(), end="")
   PY
   ```

2. Run the older writer.
3. To roll forward, stop the same jobs again. From this build's checkout,
   with `HISTORY` and `SNAP` as in step 1 and `AWAY` a new timestamped
   directory on the same volume, outside the history's directory and
   `SNAP`, restore the set:

   ```sh
   uv run python scripts/history_snapshot.py restore --history "$HISTORY" \
     --snapshot "$SNAP" --away "$AWAY"
   ```

   It refuses a snapshot without `COMPLETE`, or whose content differs from
   its inventory in any way (a missing, extra, changed or retyped path, at
   its top level too), before touching a live file. A snapshot saved by
   9a2f6f3 records no archive times; if a queued repair in it recorded
   another time for the bytes its archive holds, in the snapshot or as
   staged (the snapshot was copied without nanosecond times, or the staging
   copy changed them), it stops before the swap, exit 1, and lists each
   archive under where its time differs, with that case's remedy (a
   repair of the very document archived is not counted: it completes
   without a write at any time): restore the original or a copy made with nanosecond times
   (`cp -pR` or `ditto`, not `rsync`, which rounds them on macOS) onto a
   volume that keeps them, or, knowing whether the older writer served
   those issues after the repairs were queued, give the archive in the
   snapshot its recorded time or pass `--accept-archive-times`, which
   leaves the usual repair decisions to the next drain (and still refuses
   an archive whose snapshot time differed from the stamp while staging
   rounded it back to the stamp).
   It stages the copy
   beside the live files and checks it against the inventory again,
   renames every member the rollback period left into `AWAY`, then the
   staged members into place, and checks the restored set. A member
   recorded absent stays absent, so a queue or notes file the rollback
   period created does not carry into the restored runtime. Keep `AWAY`:
   the issues the older writer served stay in it and out of verification.
   Interrupts (`SIGINT`, `SIGTERM`, `SIGHUP`) wait until the swap and its
   check end. It exits:

   - 0 when the set is restored and checked;
   - 1 when it stopped with the live set as it was: before the swap, or
     with every rename of the swap undone after a failure, its check's
     included. Fix the cause and run the same command again;
   - 3, printing `RECOVERY NEEDED`, when an undo failed too and the live
     set is split. It stops undoing at that failure, so a later undo cannot
     land on a path it still holds, and writes the moves that remain to
     `AWAY/RECOVERY.json`. With the jobs still stopped, fix the cause and
     run the command it prints:

     ```sh
     uv run python scripts/history_snapshot.py recover --plan "$AWAY/RECOVERY.json"
     ```

     It makes the moves in order, each only onto a vacant path (`mv` onto
     an existing directory moves into it), records each in the plan, and
     stops at the first that fails, moving nothing after it (exit 3, with
     the move it stopped at); run it again to resume there. Once every
     move is made and the live set matches the plan's record of it before
     the restore, it removes the `.restore-*` directory, which then holds
     only copies of the snapshot, the plan and the empty `AWAY`, and exits
     0: run the restore again. Do not make the moves by hand. When even the
     plan cannot be written, it is printed instead: save it as a file
     outside the history's directory and pass that to `--plan`.

   Never copy saved files over the live directory by hand: an archive the
   older writer left under another spelling of its issue stays beside the
   restored one, the two disagree, and every station row of that issue is
   lost to the archive conflict.
4. Before restarting the jobs, confirm that `revision`, `serving_build` and
   `document_sha256` are back, and run the station-rows command of step 1 again into
   `station-rows-after.csv`:
   `diff station-rows-before.csv station-rows-after.csv` must print nothing,
   so every issue, revised ones included, replays under the build that
   served it.

## Recover an interrupted prediction

Scheduled and manual publication attempts launched with the same runtime share
`publish/predict-job.lock`. An overlapping attempt exits 75 before it generates
or publishes output. The OS releases the lock when its holder exits. Leave the
lock file in place.

1. Inspect the specific forecast agent with `launchctl print gui/$(id -u)/LABEL`
   and inspect the process tree with `ps -axo pid,ppid,pgid,stat,command`. Record
   the active supervisor PID and the process-group ID of its job child. Check
   the prediction log to distinguish a stuck start from work in progress.
2. For a confirmed stuck attempt, ask launchd to send TERM with
   `launchctl kill SIGTERM gui/$(id -u)/LABEL`. The supervisor forwards shutdown
   to its job group and reaps the child. Poll the label and process table until
   the old invocation and its job group have exited. If either still exists or
   ownership is unclear, leave recovery pending.
3. Start the same label with `launchctl kickstart gui/$(id -u)/LABEL` once it is
   idle. Check the new PID and the eventual publication. Use this same launcher
   or the guarded wrapper for a manual retry, so it acquires the shared lock.
   If the lock still reports contention, leave the active attempt in control.

## Temperature study

Run from the forecast project with `uv run python
scripts/evaluate_morning_temperature.py --publish-log PATH --out PATH`.
Repeat `--publish-log` for archived and current Open Sun publisher logs.
Use the successful push entries, which start with `published` and contain a
`ready` or `degraded` status and a Git commit. Write the output under the
configured volume. Choose an exclusive local `--end` date.
The default study window is 30 days, with an earlier window of the same length
used to select the provider baseline. Results show match counts, day-weighted
errors, and paired morning bootstrap intervals. Assess hourly and minute
groups separately and treat cohorts below ten mornings as preliminary.
