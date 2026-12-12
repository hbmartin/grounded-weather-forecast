# Weather job storage and cutover

The launch agents accept two local environment settings. Set
`GWF_REQUIRED_MOUNT` to the actual mounted volume and `GWF_RUNTIME_ROOT` to an
existing directory beneath it. Configure the same absolute SQLite destination as
`database_path` in the station collector's TOML and `[station].db_path` in
`config.toml`. For the Lake Arrowhead host the mount is `/Volumes/Pro2T`, the
runtime root is `/Volumes/Pro2T/weather/runtime`, and the database is
`station/aw2sqlite.db` under that root.

Install the launcher, the standalone wrappers, `runtime_exec.py` and
`launchd_paths.py` in one folder on the system disk, so launchd can reach the
mount check. Populate the runtime root
with `scratch`, `cache/uv`, `logs`, `publish/staged`, `station`, and `backups`.
Route the station, provider collector, ensemble ingest, maintenance, prediction,
and verification jobs through the launcher with their respective modes. Set the
two environment keys in each agent and preserve its schedule. The launcher passes
scratch and cache paths to children. Keep the configured dataset, artifacts,
reports, forecast archive, and provider cache on the same volume. The mount check
stops an agent with exit 75 if the volume is missing.

## Job logs

Use `GWF_JOB_LOG_VIA_UV=1` for native uv jobs, including the stock prediction
and maintenance agents. The launcher starts `runtime_exec.py` in the project's
existing uv environment. The helper opens the required job log under the
configured runtime root before invoking the job.

`GWF_JOB_LOG_VIA_UV=1` works only when the job's command is the uv executable
itself; the launcher refuses anything else with exit 64. The `poll` and
`ingest-ensembles` templates start `/bin/sh -lc ...`, so replace that command
with direct uv arguments before routing them through the launcher:

- `poll`: `__LAUNCHER__ collector __COLLECTOR_REPO__ __UV__ --directory
  __COLLECTOR_REPO__ tool run --from "omni-weather-forecast-apis[cli]"
  omni-weather --config ./config.toml --lat __LAT__ --lon __LON__ --sqlite
  __FORECASTS_SQLITE__`
- `ingest-ensembles`: `__LAUNCHER__ ensembles __REPO__ __UV__ --directory
  __REPO__ run --project __REPO__ grounded-weather-forecast --config __REPO__/config.toml
  ingest-ensembles`

Use `GWF_JOB_LOG_VIA_UV=off` for the installed standalone prediction and
maintenance wrappers. The job command must be uv. Its arguments must name the
mode's wrapper (`hourly-predict-publish.py` for `predict`,
`daily-maintenance.py` for `maintain`) by absolute path, right after `python`,
`python3` or `python3.N`. Python imports `runtime_exec.py` and
`launchd_paths.py` from the wrapper's folder after resolving links, so the
launcher checks for them there. The wrappers open their own runtime log before
starting any work. For jobs that rely on shell redirection, leave the setting
unset and verify the launcher can write to the runtime log directory.

Remove `StandardOutPath` and `StandardErrorPath` from the runtime-backed
agents, so that nothing is written outside the runtime root. Job log files live
under the configured runtime root. Every refusal before the job log opens
sends one macOS system diagnostic with the mode and reason. Invalid arguments
exit 64. A missing volume, log or required logging helper exits 75. With `1`
or `off`, the launcher first runs the job's own uv command with
`python -c pass`. uv's refusals, such as a stale lock or a missing environment,
are then reported the same way with exit 75. On manual invocations the same
reason is also printed on stderr.

### Finding a failed start

List the diagnostics with `/usr/bin/log show --last 1d --style compact
--predicate 'process == "logger" AND eventMessage BEGINSWITH "ERROR mode="'`.
Give the full path, because zsh has its own `log` builtin. If the runtime log
has no new START record and there is no diagnostic, the job failed after the
uv check but before its log opened, for example on a Python error in a
wrapper. `launchctl print gui/$(id -u)/LABEL` shows the agent's
`last exit code`. Run its `ProgramArguments` by hand to see the message.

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
   dataset, run alignment, backtest all live products and predict. Because
   the evidence identity includes reporting and dashboard Python code,
   qualify the exact deployed commit even for an operations-only change.
   Check that the ready forecast has
   hourly temperature and humidity intervals. Exercise an hourly write error
   and the missing-mount and required-log refusals before installing the agents.
4. Rehearse the rollback `ProgramArguments` and `GWF_JOB_LOG_VIA_UV` pairs with
   the migrated runtime settings. For an original `/bin/sh` command, use shell
   redirection if the launcher can write its runtime log. If only uv can write
   there, rehearse an equivalent direct-uv command with `GWF_JOB_LOG_VIA_UV=1`.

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
rewinding the public issue time.

## Temperature study

Run from the forecast project with `uv run python
scripts/evaluate_morning_temperature.py --publish-log PATH --out PATH`.
Repeat `--publish-log` for archived and current publication logs. Write the
output under the configured volume. Choose an exclusive local `--end` date.
The default study window is 30 days, with an earlier window of the same length
used to select the provider baseline. Results show match counts, day-weighted
errors, and paired morning bootstrap intervals. Assess hourly and minute
groups separately and treat cohorts below ten mornings as preliminary.
