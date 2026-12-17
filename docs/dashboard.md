# Operator dashboard

`grounded-weather-forecast report` writes `reports/dashboard.html` on every
run — a **fully offline, self-contained** operator console. All CSS, the
vendored Chart.js library, and the data payload are inlined, so the file
renders from `file://` with no network access. There is no server and no
daemon: the dashboard is a read-only projection of the artifacts the
pipeline already writes to disk, regenerated each `report` run, exactly like
the markdown reports beside it.

The page answers six operator questions, split across nine zones:

| Question | Zones |
|---|---|
| Is fresh, trustworthy data flowing in? | **A** liveness · **B** data trust |
| Can the system even learn yet? | **C** learning readiness |
| Are the models valid, and which is winning and why? | **D** evaluation · **E** model internals |
| Is what we actually served any good, and why that number? | **F** serving · **G** explainability |
| Is the system getting better or worse over time? | **H** quality over time |
| Is the machinery around the models healthy? | **I** operations |

Every panel carries its own explanatory prose (what it shows, why an
operator cares, and where its thresholds come from) in a collapsible
*about this panel* block, so the reference below stays brief.

## Score collection

*Implemented in: `dashboard/context.py`, `dashboard/score_summary.py`*

Each score file is decoded once in a sequential collection pass using compact
column types. The collector derives its leaderboard, winners, ten-bin PIT
histogram, PoP reliability bins, provenance, and fold metadata, then releases
the full frame before opening the next file. Zone builders consume the retained
summaries without score-file I/O. A standalone dashboard needs one full load per
file. Under `mcs` and `legacy`, `report` passes its completed score summaries to
the dashboard, sharing the raw leaderboard and corrected winners while keeping
BH/e-BH enrichment in the report. Its combined report/dashboard pass therefore
loads each file once. Under `seq_mcs`, the dashboard independently reads scores
after report finishes persisting wealth, so every evaluation uses the final
wealth state; the combined command retains two full loads per file.

`write_dashboard` and `collect_context` accept an optional `score_summaries`
mapping. `None` collects score files normally. A supplied mapping is the complete
score snapshot, including `{}` for an empty archive: score-file I/O is bypassed
while all other artifacts are still collected. Only completed summaries cross
this interface; full score frames and mutable wealth stores do not.
The optional `score_read_failures` tuple carries score-file basenames for genuine
read faults: corruption, mixed provenance, or permission/I/O errors. These are
merged and deduplicated into unreadable-score and unreadable-artifact warnings,
even with an empty supplied mapping or if a faulty file is subsequently removed.
Successfully summarized files are not reopened.

Missing files, including deletion between listing and reading, are absence and
do not mark live scores unusable. Genuine read faults during collection appear
in unreadable-artifact reporting. When statistical derivation fails,
readable provenance and fold metadata remain available while the leaderboard
is marked unusable. PIT and PoP reliability are guarded independently: a failure
in either produces an amber warning only in that panel, retaining the leaderboard,
winners, and successful diagnostics. Calibration-only failures do not mark live
scores unusable. Deleting files after summarization does not interrupt rendering.

## Zone reference

**A — Liveness & freshness.** The latest served document's status
(`ready`/`degraded` with the exact `status_reason`), station observation lag
against the 30-minute serve staleness cap, and per-provider fetch ages
against `[forecasts].max_forecast_age_hours`. A provider that ages past the
cap silently drops out of snapshots — it is drawn grey, not omitted.

**B — Ingestion & data trust.** Station QC flag counts per channel
(out-of-bounds / spike / flatline; flagged samples are nulled, never
corrected), a daily truth-coverage calendar against
`[dataset].min_hour_coverage`, per-provider forecast null shares, and the
live/synthetic provenance wall asserted as a badge. The panel verdict reads
both the *current* flatline state and the overall flagged share (amber past
5%, red past 25%), so a channel that is wholly out-of-bounds cannot render
green on the strength of having no stuck sensor. The truth cross-check retains
its available verdict and chart while separately showing refresh time, age,
and a failed refresh. It is amber after a failed QC attempt, beyond 48 hours,
or when freshness is unknown; latched drift stays red. New QC artifacts include
UTC `generated_at`; older verdict dates are labeled date-only and use a
conservative age bound. File mtime never makes an old verdict look fresh, and
these operational warnings do not change fitting quarantine. Verdict, refresh time,
age, and failed-attempt chips use independent statuses; unknown refresh time
is amber, while a quiet verdict stays green. The same derived assessment feeds
one central amber alert combining freshness/failure warnings. Failure chips and
alerts include the exception class and bounded run-ledger detail together when
available. Direct panel and alert-input callers compute the same assessment
when derived data was omitted. An unsupplied assessment on raw alert inputs is
informational; it does not establish that the verdict is absent.

**C — Learning readiness.** Archive issue-time span versus the
`initial_train_days` first-origin threshold, which the span must exceed
(the progress bar measures archive age; usable training and test truth are also required), snapshots
collected per day, synthetic-backfill coverage, and the truth-semantics
alignment study with defaulted (not-yet-data-backed) variables flagged.

**D — Evaluation.** Per-slice leaderboards with `n` first and bias cells
color-classed against the per-variable consumer tolerances, slice winners
after the promotion gate (`[promotion].rule` at its alpha), the baseline
floor sanity check, the provider error-correlation matrix with the derived
effective ensemble size *k_eff*, and the calibration views the CLI computes
but never surfaces: CRPS/pinball/interval-coverage columns, a PIT histogram
rebuilt from the persisted quantile grids, and the PoP reliability diagram.

**E — Model internals.** The glass box, read from the observability
snapshots each `predict` run writes to `[artifacts].dir/observability/`:
grounding coefficients per provider × lead bucket (IDENTITY fallbacks
greyed), online-expert weights (a trajectory line once two or more
snapshots span the window — the provider-backend-swap detector), GBM feature
importances (with a loud red state when lightgbm is missing and the method
silently absent from the registry), the fitted anchoring decay timescale and
its weight curve, and best_provider's per-bucket source rankings.

**F — Serving & self-verification.** Served-vs-realized selection loss per
slice (MAE, or Brier for PoP, as the live gate measures it) with the
`loss_gap` against the backtest's promise (red past
`[promotion].live_gap_factor`), served slices per day stacked by selection
reason, and the release lineage table — dataset fingerprint → evaluations →
release → served documents — with stale fingerprints flagged. The degraded
share is judged on the trailing day (amber past 10%, red past 50%) with the
lifetime share shown beside it: a lifetime figure alone is diluted by every
healthy row ever served, so a currently-degraded system would read green once
enough history accumulated. When a live score file exists but cannot be read
or scored, the verification panel says so in red rather than reporting the
young-archive "not enough realized forecasts" message. When no scored cohort
has a comparable promise (each served a method, truth target or release
without one), the panel is `info` and says so, not green. An MAE slice's
promise is its recorded MAE, as the live gate reads it, never the recorded
loss in its place. A station database that cannot be read (a malformed SQLite
file, one that exists but will not open, or one behind a directory that
denies access) is listed among the unreadable inputs, and the dashboard is
still written. The other inputs are named the same way: only one that is
missing is left out.
Selection reasons use a stacked bar for one served date and a stacked area
chart for multiple dates.

**G — Explainability.** Pick any point/variable of the latest served
document and see the method that produced it, its selection reason, release
ids, quantiles, and anchor observation. Hourly and daily provider inputs are
drawn from the newest provider snapshot visible at the served issue and matched
to the exact served point. Minutely rows are selectable, but the dataset
contract does not expose their raw provider-input matrix.
The same document is replayable byte-for-byte with `predict --now <issue>`.

**H — Quality over time.** Trend views over the evidence ledgers under
`[artifacts].dir/history/` that every nightly `report` maintains, so
movement survives fingerprint resets instead of living only in tonight's
report: recent-window backtest MAE per variable, selection churn between
consecutive promoted releases, served MAE against its backtest promise, A/B
verdict shares over time (quantile-recalibration wins and promotion-gate
agreement), e-process wealth trajectories against the promotion threshold,
and recent-window interval coverage against its nominal target. H1 assesses
the latest recorded live attempt for each variable. H6 charts and assesses
coverage by product, variable, and method, weighting lead buckets by sample
count. A partial run keeps omitted variables' evidence in effect for up to
72 hours from their latest attempt. After a reported interval, H6 can infer a
missing interval for up to 72 hours. Its first inferred gap starts one fixed
72-hour grace period for chart gaps. A usable run that omits a method preserves
its deadline and limits attribution of later failures until the method returns.
By default, a recorded miss opens a fixed 72-hour notice when the last interval
report is at most 30 days old. H6 calls it **Coverage unconfirmed** when that
report is more than 72 hours old. A subset run leaves a known outage in effect
until it recovers or expires. Use
[`[dashboard.interval_expectations]`](reference/configuration.md#dashboardinterval_expectations)
to renew the notice after every miss or disable missing-interval notices for a
series. When the quality ledger contains live series, **Unmatched interval
overrides** lists keys absent from those series and sets H6 to `info` unless
coverage warrants amber. **Interval overrides without a dated evaluation** lists
keys seen only in undated live rows. The note clears for a series when any dated
live attempt appears and has no effect on panel status. H6 names a wholly
failed variable evaluation up to 72 hours old when no active method
notice covers it and the preceding 72 hours include a monitored interval
report or a required method in the variable's last usable evaluation. On amber,
**Current off target** comes first. **Earlier gaps** lists breaks on a rendered
chart, including breaks superseded by the latest displayed notice. H6 skips
breaks from the exact evaluation already named under **Evaluation failed**
in that list. H6 counts all interval series in the 60-date window and
plots up to eight. Both panels name current problems outside the chart and date
stale evidence within the last 60 evaluation dates.
H1 needs verified MAE from two evaluations with matching scope and buckets.
It keeps history from each scope for assessment and plots the latest point
per series and date.
A lost bucket leaves a gap until it recovers or two matching evaluation dates
confirm an unrecorded change. A recorded failure restarts confirmation even
when a later run that day omits the bucket. H6 needs two usable coverage dates in the
assessment window before an off-target series turns the panel amber. The
charts bridge ordinary missing dates and break at incomplete evaluations and
between verified and unverified evidence.

**I — Operations.** The pipeline's edges, where the two historical
week-long silent failures lived (a dead station logger; a predict job
failing argparse): end-to-end freshness ages for the newest station
observation, collector run, served-history row, and published document — a
non-empty alarm string here is a live fault, the one exception to "empty
ledgers are young, not broken" — plus per-provider collector health with
the lead-contraction note (the plan-downgrade detector), stage runtimes
from the runs ledger, the collector → long-frame → matrix build funnel, the
scores-file evidence footprint that `prune-scores` manages, and every
config-fingerprint/code-identity transition (secrets redacted).

## Alerts and their thresholds

The alert strip at the top is computed at generation time by
`reports/alerts.py`. Every threshold names an existing config knob or module
constant — the alerting invents no policy. Alerts are only as fresh as the
last `report`: a maintenance chain that stops before `report` leaves the
previous strip in place. `read-daily-report` and the maintenance job log,
which lists open runs whenever the chain fails, are authoritative.

| Alert | Threshold source |
|---|---|
| ingestion stalled / anchor lost | `serve/predict.py::OBS_STALENESS` (30 min); `[forecasts].max_forecast_age_hours` |
| provider dropped / aged out | `[forecasts].max_forecast_age_hours`; `manifest.sources` |
| serving refused | `NoForecastDataError` via the runs ledger |
| runs abandoned | `run_health.py::open_runs`: a `started` ledger row with no end and no later finished run of the same command, older than 6 h (24 h for `backfill`, `backtest`, `maintain`, `recover`, `report`) |
| serving degraded | `Forecast.status_reason` (`no_evidence_reason`) |
| truth thinning | `[dataset].min_hour_coverage` / `min_day_coverage` |
| truth coverage unusable | coverage columns present but wholly null/NaN (red) |
| stuck sensor | `QC_FLATLINE` bit; `[qc].flatline_minutes` |
| provider drifting | `artifacts/drift.json`: `residual` is red; `consensus`, `common_mode` and `residual_suspect` are amber ([peer evidence](methods/truth-qc.md#7-pipeline-level-alarms)). A station-drift verdict only demotes temperature and dew point, and only when validly dated |
| grounding bias | `reports/leaderboard.py::CONSUMER_TOLERANCES` |
| baseline implausible | structural heuristic (labeled as such — no knob) |
| backend swap | leading-expert flip held 0.5d+ within the 3-day drift window |
| serving diverged | the live gate's verdict on the current approvals (`serve/selection.py::live_gate_review`), not a forecast of the next promotion, which elects first: `[promotion].live_gap_factor`, `min_live_n`, 14-day station-anchored evidence on station truth pooled over each approval's eligible releases, then the current serving build, in the selection loss (Brier for PoP). A slice is judged only with `min_live_n` eligible cases and a finite backtest promise (MAE, or Brier for PoP); one with live cases and no promise is named as not evaluable by its missing metric. Not evaluable with no compatible approval, or none judged (the message counts slices below the floor and slices without a promise); approvals below that floor are listed with their counts. Pinned slices are never gated and are listed; when every approval is pinned, no evidence is read |
| config unservable | `serve/selection.py::servable_config_problems`: a `[predict.methods]` pin or `[promotion.references]` method that cannot be served or scored |
| artifacts stale | manifest vs release fingerprints |
| silent-empty states | manifest sources/snapshots/rows; `LOCATION_TOLERANCE` |

Families that cannot be evaluated yet return a single *not evaluable yet*
info chip instead of silence or a false alarm.

Evidence that is *present but degenerate* is treated as a failure, never as
health. Every numeric guard goes through `contracts.finite_number`, because
`isinstance(x, (int, float))` admits `NaN` and every `NaN` comparison is
`False` — so a raw check silently renders a dead provider, an empty coverage
column, or a corrupt archive location as passing. `k_eff` likewise reports
*not evaluable* rather than clamping a `NaN` mean to `1.0`, which would
claim "no independence" — the most alarming possible reading — from an
absence of evidence.

The converse also holds: evidence that is *present but noisy* must not read
as a failure. The backend-swap detector compares the leading expert across
consecutive trajectory samples, and at the 10-minute `predict` cadence a
3-day window holds several hundred of them — so a near-tie between two
experts crosses back and forth on arithmetic alone. A new leader has to hold
half a day before the flip counts as a regime change, and an alert that did
fire reports how many flips held, so genuine flapping stays distinguishable
from a single swap.

## What a young deployment looks like

On day one most of the dashboard is **supposed** to be grey or amber:
zero live folds is correct behaviour (zone C says how far away the first
fold is), no releases means zone F reports "no promotion has ever occurred",
and zone E stays in "not yet" states until a `predict` run persists its
first observability snapshots. The real red flags on a young deployment are
the silent-empty states — zero sources, zero snapshots, zero-row files, or
an archive/station location mismatch — because those look like health when
nothing is actually flowing.

## New on-disk signals

- `[dataset].dir/runs.parquet` — rolling ledger of every command whose
  configuration loads successfully: command, args, start/end, duration, exit
  code or exception name, dataset/config fingerprints, code version. Parser
  and configuration-loading failures cannot be recorded because that
  configuration supplies the ledger destination. Telemetry writes never fail
  a command (5-second lock timeout, errors swallowed). The file is rewritten
  in full under that lock, so it is pruned on every append to the last 90 days
  and 50,000 rows — without a bound it would grow forever at the 10-minute
  `predict` cadence in [Scheduling](scheduling.md).
- `[artifacts].dir/observability/` — per-(method, product, variable)
  latest-state snapshots (`ArtifactStore` layout) plus
  `history.parquet`, an ewa/boa-only weight trajectory pruned to
  `[backtest].rolling_window_days`. Write-only: serving output is identical
  whether snapshots land or not. The dataset fingerprint changes on every
  `build-dataset`, so snapshot trees no longer referenced by `latest.json`
  are deleted after each successful write. Every state read reaches a slot
  through a `latest.json` pointer, so an unreferenced tree is unreachable
  rather than merely old. Reclamation runs inside the same lock as the write
  that triggers it, so it cannot delete a tree a concurrent `predict` is
  still writing into.

## Updating the vendored Chart.js

The chart library is pinned and committed at
`src/grounded_weather_forecast/dashboard/assets/chart.umd.min.js`
(Chart.js 4.4.9, MIT). To upgrade: download the new
`dist/chart.umd.js` from the official release, replace the file (keep the
license header), update the version asserted in
`tests/dashboard/test_assets_packaging.py`, and re-run the suite. Lizard is
configured to skip `*/dashboard/assets/*` in CI — keep that exclusion in
step with the path.
