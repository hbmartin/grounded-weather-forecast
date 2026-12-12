# Weather job storage and cutover

The launch agents accept two local environment settings. Set
`GWF_REQUIRED_MOUNT` to the actual mounted volume and `GWF_RUNTIME_ROOT` to an
existing directory beneath it. Configure the same absolute SQLite destination as
`database_path` in the station collector's TOML and `[station].db_path` in
`config.toml`. For the Lake Arrowhead host the mount is `/Volumes/Pro2T`, the
runtime root is `/Volumes/Pro2T/weather/runtime`, and the database is
`station/aw2sqlite.db` under that root.

Install the launcher and helper code on the system disk so launchd can reach the
mount check. Populate the runtime root with `scratch`, `cache/uv`, `logs`,
`publish/staged`, `station`, and `backups`. Route the station, provider collector,
ensemble ingest, maintenance, prediction, and verification jobs through the
launcher with their respective modes. Set the two environment keys in each
agent and preserve its arguments and schedule. Set `GWF_JOB_LOG_VIA_UV=1`,
install `runtime_exec.py` beside the launcher, and remove the former
`StandardOutPath` and `StandardErrorPath`. The helper opens the job log under
the configured root after uv starts, for hosts where launchd and its shell
lack access to external-volume writes. The selected project must already
have a uv environment. Direct invocations use the launcher's logging after
it validates the mount. It passes scratch and cache
paths to children. Keep the configured dataset, artifacts, reports, forecast
archive, and provider cache on the same volume. The mount check stops an agent
with exit 75 if the volume is missing.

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
   use the prospective source code and config to build a dataset, run alignment,
   backtest all live products and predict. Check that the ready forecast has
   hourly temperature and humidity intervals. Exercise an hourly write error
   and the missing-mount exit before installing the agents.

## Switch and verify

Pause maintenance and prediction so they cannot use inconsistent paths.
Stop the collector, take a final consistent backup, and put the checked copy
at the configured station path. Keep the old database as a recovery copy.
Install the helper code and new job definitions and boot the collector first.
Check that three new observations are stored in the new database before
restarting prediction, maintenance, and the remaining jobs. Install the
independent `verify-served` template at minute 20. Confirm a published forecast
using a fresh observation, compatible hourly score evidence and intervals,
standalone served verification, and a readable operator report. Render the
public page with stale station input and confirm forecast freshness remains
visible while the station warning is private.

If the mount is unavailable, leave the writers stopped until it remounts.
If a job fails qualification, restore the original job commands and approved
release. Keep the mount and runtime environment settings applied to the restored
jobs. Preserve the migrated station database, including readings after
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
