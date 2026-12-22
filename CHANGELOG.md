# Changelog

Notable changes to grounded-weather-forecast. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `verify-attribution --forecast PATH` checks a served forecast slice by
  slice against the newest approval, the release of the highest approval
  event. It expects each slice serving can emit (hourly below 96 h, daily
  below lead day 10, minutely `minutely_*` constructions) and joins values
  to it through the canonical lead buckets. In an approved slice it accepts
  an unattributed value only when it is an override serving names (rainfall
  reconciliation or safeguard, row fallback, a minutely construction left
  unapplied) and names the slice's release in the point's new optional
  `replaced_release_ids`, or when the config's pin for that product and
  variable chose it, by the same method, read through a safeguard's
  `; original selection: <method>: <reason>`: the same overrides also
  serve a slice whose approval was lost, or whose minutely plan never
  loaded. Serving records that field, omitted when empty, and a skipped
  minutely plan says why in `selection_reasons`. The check requires the
  document in history as exactly one numbered revision served by this
  build's `serving_identity()` (rows of several revisions, or rows written
  before revisions were numbered, do not count), and the issue's archive to
  hold the document, the only record of its `replaced_release_ids`, as the
  very text that revision recorded: history rows gain `document_sha256`,
  the digest of the archived text, so a reissue that adds no rows cannot
  borrow another build's revision. The digest and the comparison come from
  one read of the archive. It
  fails when an approval ledger entry cannot be read, when the newest
  event's release is missing or is not the one serving would use, or when
  its selections do not all parse. It reads only (no `runs.parquet` row),
  exits 1 with `cannot check` on a malformed point, and exits 1 on any
  problem.
- `launch-grounded` accepts a `neighbors` mode for a runtime-root
  `ingest-neighbors` agent, logging to `logs/neighbors.log`.
- Research note: [assessment of the comprehensive review](docs/research/review-assessment-2026-12-16.md).
- `verify-served` scores the published 90% bands. Each served cohort records
  how often observations fell inside, below and above the band, its median
  width, and the distinct valid times and local days behind the forecast
  count. The command writes `reports/served_intervals.md`, pooling 30 days of
  issues across releases with a calendar-day block-bootstrap interval on
  coverage, and a breakdown by release and lead bucket.
- With `[reports.publication]`, `verify-served` also scores the 90% bands
  readers received from Open Sun. Exact payloads come from publisher receipts
  and from `import-public-forecasts`, which verifies logged pushes against Git.
  A private metadata index keeps warm verification runs to decoding selected
  30-day window payloads and new or changed records. Verification tries the
  next publication when the first record for an issue cannot be verified.
  The importer isolates malformed push entries and skips pushes with known
  issue times outside the requested window.

### Changed

- The `mcs` promotion gate tests the candidate against each reference in its own
  two-method confidence set, instead of all references in one set, where their
  disagreement with each other could hide a clear winner. On the 2026-12-21
  live scores this promotes 8 more hourly slices and 3 more daily ones. Gate
  labels are unchanged.
- Sea-level pressure is reduced with the trailing 24-hour mean temperature
  instead of the instantaneous reading, which added a false daily wave of
  3–4 hPa to the station's pressure. A flagged temperature sample no longer
  removes the pressure beside it. This changes pressure truth, so rebuild the
  dataset and rerun the backtests before serving.
- `config.example.toml` uses the station's confirmed elevation, 1,646 m, and
  grounded promotion references for humidity, temperature and the daily low.
- The report's quality delta takes each slice's best MAE only from methods
  scored on at least 80% of the slice's largest case count. A method that first
  fitted partway through a run once set the previous best from a few dozen
  cases and showed a false 10% regression.
- The maintenance wrapper marks its backtest child as managed
  (`_GWF_MANAGED_BACKTEST`). When a full scratch volume leaves the child
  without an outcome file, it still writes its progress snapshot and probes
  storage at every fold, instead of running every fold after storage went
  away. The wrapper reads that name from the project only if the project has
  it, so a new wrapper staged with an older project still runs the backtest.
- `build-dataset` and `ingest-ensembles` reclaim abandoned score stages before
  they write. A full shared volume used to fail the build first, so the
  scheduled run skipped the backtest that reclaims and failed again every day.
  They print every stage left behind and why, and the stages deleted before a
  failed guard release. The score directory is listed with `os.scandir`, so a
  directory that denies listing reports `temporary discovery failed: …
  Permission denied`. `Path.glob` swallowed that error, so such a directory
  looked empty and reclamation printed nothing. The existence check is a
  `stat`, not `Path.exists`, which on Python 3.14 read a directory behind a
  parent that denies traversal as missing.
- The cutover runbook ties fresh approvals to the evidence identity and
  approval compatibility, not to reporting or dashboard code, which the
  evidence identity does not cover. It also says which projects keep the
  per-fold probes when the wrapper cannot stage an outcome file:
  outcome-path-only projects run from #191, which added the probe, up to
  #210, and still probe at startup and before promotion; the score writer's
  probe is the final check before a file is replaced. Its rehearsal runs
  `verify-attribution` on a fresh issue's forecast, since one surviving
  approval makes the top-level `release_ids` non-empty. A `jq` summary it
  first used keyed daily points by `lead_days` and minutely by one merged
  bucket, missed absent slices, counted any release ID and null values, and
  failed reconciled values inside approved slices.
- A retry that raised or was cancelled (a null exit code) no longer
  supersedes the abandoned run it retried; only a success or a backtest with
  no fold yet does.
- `atomic_write_parquet` and `atomic_write_text` remove the staged file only
  when the replace fails. A cleanup error after a successful rename used to
  report a written file, such as a re-created run ledger, as unwritten.
- Drift peer evidence ties its persistence check to the change Page-Hinkley
  scores. That change must begin in the residual event, or within a quarter
  of the event's length before it, and the event must sit away from the
  pair's settled level just before the change, not its long-run median.
  A spike that recovered before the event no longer corroborates it, and a
  change back to an older level at the event now does.
- Pair differences are centred per lead bin within each lead bucket, so a
  10-minute bin on a bucket edge no longer pools 0–1 h and 1–3 h leads.
- A latched station-drift verdict demotes only alarms verified on or after
  its `break_date`; an alarm verified entirely before the break stays red.
- A one-step pair difference counts as rounding at any magnitude
  (20.1 − 20.0 is 0.10000000000000142).
- A residual event's length includes one issue step, so twelve event issues
  at one cadence have a twelve-issue baseline.
- A `[predict.methods]` minutely pin now serves. Minutely read its approvals
  directly, so a pin was ignored with or without one; it now goes through
  `method_for` like hourly and daily, and serves with no release attribution.
- A live-gate replacement is compared with the failing method cohort by
  cohort. One failing loss, pooled first, was the bar in both cohorts, so a
  candidate better in each cohort could be blocked, and one the running build
  serves worse could be chosen when the pooled evidence failed.
- The automatic-recovery signature includes the election identity, so fixing
  a pin or `[promotion]` during the six-hour cooldown retries at once.
- A skip's re-election promotes only from the evaluation IDs its record
  verified. It used to elect the newest evaluation sharing the identity,
  which could be another window or a file without a receipt.
- A skip's re-election reads only the score files it verified, at the
  signatures it saw: a same-ID file without a receipt voided the evaluation,
  and a stray file in `scores/` crashed the scan. A file that changes before
  it is read, or that holds no evidence, sends the run to a fresh evaluation.
- Under `seq_mcs`, that re-election bets on fresh wealth over exactly its
  rows. The stored wealth, advanced by later boards, had a cursor past every
  retained row, so the retained scores could only fall back to a reference.
- The scratch store for that re-election is built in `serve/selection.py`.
  Built in `reports/eprocess.py`, whose source keys the persisted store, it
  would have reset every product's wealth. A test pins that module's digest.
- Every promotion records what the current policy decided nothing for. That
  is a slice no method wins, or a slice whose gate references the evaluation
  never scored, such as a `[promotion.references]` entry outside
  `--methods`. Missing references are judged per lead bucket: judged per
  variable, one electable bucket hid another's missing reference. Each
  label says what serves those slices instead: the compatible approval, or
  without one the degraded fallback; a pinned variable's slices are left
  out, since the pin serves. The warning used to say the previous approval
  kept serving, wrong on a first promotion and under a pin. The slices and
  their causes are kept in the skip record, and every run, skips included,
  warns about them on stderr until a policy decides them. What serves each
  is judged when the warning prints: a skip used to repeat the labels its
  election rendered, naming the degraded fallback after another backtest
  had approved those slices. Such a
  re-election used to pass silently while the old approvals kept serving. A
  first fix sent it to a fresh fit, but the same inputs elect nothing
  either, so the re-election now proceeds and warns. Verified files whose
  evaluation the catalog rejects for conflicting context metadata are
  evaluated afresh; they used to pass as an empty election and record the
  new election identity. A read error on a verified file that changed while
  being read is a change, not a crash.
  `backtest` warns on every run when `--methods` lacks a requested variable's
  gate references.
- A re-election whose verified files changed verifies them again before the
  fresh fit, while the skip record still holds their digests. A truncated
  file is quarantined then. It used to send the run into hours of fitting
  with the record deleted, and promotion's scan then reopened the file and
  crashed. The re-election's first read, each file's dataset fingerprint, is
  classified the same way; it used to treat a read error as a legacy file
  with no fingerprint, clearing the record before any check.
- An archive write retires the issue's legacy-spelling aliases when they hold
  the same document. A reissue used to replace only the canonical file, so
  the aliases disagreed with it and the issue became an archive conflict.
  The aliases go before the new document is written, so a failed unlink
  leaves archives that agree, and the next append finishes the job; writing
  first left a disagreement that no later append would resolve. A canonical
  name missing its document is given the alias's own text, from the read
  that validated it: a second read could fail on its own, and reserializing
  the parsed alias dropped fields it carried or failed on a legacy value the
  parser coerces. Archives with identical text are one document, so an
  alias whose removal failed after seeding agrees with the canonical file
  even when its coordinate parses unequal to itself (`"NaN"`). An archive
  that cannot be listed or read, the canonical file included, stops the
  write (`ForecastArchiveUnreadableError`) and a retry finishes it; taking
  an unreadable alias for none wrote the new document beside it, a conflict
  once the alias read again, and an unreadable canonical file was replaced
  unread. The unchanged-document shortcut reads only a regular file, so a
  link in its place is replaced rather than followed.
- `append_history` leaves the issue's archive holding the document it was
  given, even when it adds no rows. After A, B, then A again at one instant,
  the archive kept B, so the live gate scored B's rows. A `status_reason`
  change now reaches the archive, and a retry repairs a failed archive write.
- `append_history` compares a document only with rows of the same issue. On
  the live 2.78M-row history, one append's peak memory falls from about
  2 GiB to 0.8 GiB.
- `predict --now` never appends the archived document it replays, and
  `append_history` adds nothing when every row of a document is already
  recorded. Before, each replay added the old forecast again, stamped with
  the running build, as current-build evidence.
- The live gate judges a replacement on both cohorts it judges the winner
  on: a candidate the current serving build already fails is not chosen.
- The live gate counts every release cohort before pooling. The report's
  five-row cohort floor had dropped most day-long releases, so six releases
  of four failing cases never demoted.
- Under `seq_mcs`, the dashboard bets an obsolete score board's rows on a
  detached copy of the product's wealth. They used to advance the wealth the
  current board was then judged with.
- The minute truth path the backtest and its skip read is defined in
  `backtest/inputs.py`, inside the evidence closure. Document assembly
  (request time, truth semantics, approvals and snapshot) moved from the CLI
  to `serve/assemble.py`, inside the serving identity.

- The MCS block floor counts the blocks the sampler draws as well as clock
  windows: a slice needs eight of each (`reports/mcs.py::too_few_blocks`). A
  configured `[promotion] mcs_block_length` is capped at half the series, like
  the default. Sparse slices that passed on clock windows the bootstrap never
  saw now fall back with `mcs_thin_matrix`. The winner's-curse correction, the
  retention guard and overflow attribution use the same rule, so a restored
  matrix that is still thin is no longer labelled `reference_overflow`.
- `[predict.methods]` pins leave the config fingerprint and join the election
  identity. A pin edit no longer voids every approval the release holds; it
  re-elects through the unchanged-truth skip path instead.
- A backtest skipped for unchanged truth validates the configuration first. An
  unservable pin or reference fails it as `promotion_config_unservable`, which
  is now a promotion-only failure, so scheduled maintenance continues to
  `report` and the red `config unservable` alert publishes.
- Pin validation:
  - a minutely pin must name a minutely path method or reference, so
    `minutely_interp` is accepted and a blender such as `equal_weight` is
    refused;
  - `orographic_equal_weight`, as a pin or a gate reference, needs
    `[precipitation.orographic_prior]`.
- The dashboard's `serving diverged` alert is the live gate's own verdict on
  the current approvals (`serve/selection.py::live_gate_review`): the same
  14-day station-anchored evidence, each approval's eligible releases (so
  another truth target's cohorts never count), short cohorts and the current
  serving build. It used to pool every served cohort in the history, under a
  five-row floor, against a promise blended from every board. An approved
  probability slice without a recorded Brier is not evaluable, and pins are
  listed as never gated. The served-vs-realized panel compares each cohort
  with the promise its own release recorded, instead of n-weighting every
  live board on disk, archived evaluations included.
- The `serving diverged` alert reads station truth, as promotion's gate does.
  The dataset's saved truth tables gave 10 failures where station truth gave
  13 on one cutoff. The served-vs-realized panel keeps the saved tables.
- A slice with a valid `[predict.methods]` pin is never live-gated, whatever
  method its approval holds. An `inverse_mse` approval under an `equal_weight`
  pin was gated in promotion and shown red on the dashboard while the pin
  served.
- The `serving diverged` alert says when it has nothing to judge: no
  compatible approval, or none with `min_live_n` pooled eligible cases. It
  lists approvals still below that floor with their counts. It used to stay
  silent whenever any cohort existed, eligible or not.
- The served-vs-realized panel resolves a release's truth target from its
  evaluation context when the selection does not record it, instead of
  treating it as matching any target, and shows each row's release and truth
  target.
- The `serving diverged` alert counts a slice as judged only when it has
  `min_live_n` eligible cases and a finite backtest promise. Six hourly PoP
  slices without a Brier counted as judged, and a mature temperature approval
  without an MAE kept the alert silent. Every slice with live cases and no
  promise is now named by its missing metric.
- Promotion reads no live-gate evidence when every slice in scope is pinned.
  A pin over the approval's own method stayed in the gate's input, so a
  product-scoped promotion failed when the station database was unavailable.
  The dashboard's gate review likewise reads evidence only when an unpinned
  approval remains; it used to report an evidence fault before listing the
  pins.
- The dashboard is written when the station database is malformed. QC
  collection did not catch `sqlite3.Error`, so the previous dashboard stayed
  in place; the database is now listed among the unreadable inputs, as is
  one that exists but will not open (reported as `OSError`), which used to
  go unnamed. An input behind a directory that denies access is named too:
  before Python 3.14 the `Path.exists` check behind each name raised
  `PermissionError`, so the dashboard was not written, and from 3.14 it calls
  such an input missing. Only a missing entry is left unnamed now, and the
  served-history and observability readers treat only a missing file as
  empty.
- The served-vs-realized panel is `info`, not green, when no scored cohort has
  a comparable promise.
- The served-vs-realized panel reads an MAE slice's promise as the live gate
  does: its recorded MAE. It used to prefer the recorded loss, so an
  approval with `mae: null` and a finite loss compared there while the gate
  could not judge it.
- History rows record their document's `revision` for the issue, and live
  evidence counts only the archived revision's rows, each once, under the
  build that served it. A revision that repeated a row of the issue's
  earlier document used to count it twice, since both copies matched the
  archive. Keeping one copy instead stamped it with the revision's build, so
  restoring the earlier document charged its rows to that build. An issue
  whose revisions the archive matches none of is left out of that read: a
  history read before a publish, beside the archive written after it,
  credited the older build with the new document's shared rows. Rows from
  before revisions still count when they hold the whole archived document,
  since a reissue of such a document appends no revision.
- `verify-served`, the operator report and the dashboard count each
  identical history row once. Every revision is appended whole, so a row a
  revision left unchanged appeared once per revision and was scored, and
  counted in the degraded share, that many times. Distinct predictions for
  one issue still count separately. The live history holds one issue
  (2026-08-05 16:37 UTC) appended twice, 760 rows each; it now counts once.
- The dashboard names `predict/served_forecasts` when the directory cannot
  be listed; `Path.glob` swallowed the error and left the panel empty.
- The cutover runbook saves `predict_history.parquet` and
  `served_forecasts/` with the restore set, and restores them after a
  rollback: an older writer rewrites the history file without `revision`.

- The backtest scores hourly leads below 96 h only, the horizon the hourly
  product serves (`[backtest] max_scored_lead_hours`, default 96). The
  `96-168h`, `168-240h` and `240h+` buckets drew fits on every fold and
  selected nothing that is served. Training rows, fold origins and the daily
  aggregates are unchanged. Serving now stops strictly below 96 h, so every
  served lead falls in a scored bucket. D+4's rainfall is an exact sum only
  when every hour of that local day starts before lead 96. With a whole-hour
  UTC offset and no DST change in between, that holds for an issue after
  23:00 local, such as the
  scheduled 23:45 one, while at 23:00 exactly D+4 has 23 hours and gets a
  lower bound. The scheduled 23:45 issue on the Wednesday before the
  November change leaves the 25-hour Sunday a lower bound (24 of its hours).
  In a zone with a fractional offset, such as Asia/Kolkata, local midnight is
  never an hourly start, so every future day is a lower bound.
- A day's rain counts only hours that lie wholly inside it. In Kolkata the
  18:00–19:00 UTC hour spans local midnight, and its rain used to raise the
  earlier date's floor though it could all fall after midnight; it now raises
  neither. A local day that is not a whole number of hours long (Lord Howe's
  24.5-hour 2026-04-05) is a lower bound: it was summed exactly from 24 hours,
  leaving its last half-hour out. The precipitation docs now say what every
  sum and floor assumes: the day's hourly intervals are unique and do not
  overlap, which holds in all live data but is not checked. Alignment to
  whole UTC hours is separate: it decides which local midnights the hours
  can tile, so a fractional-offset day is a lower bound under it (intervals
  aligned to the offset would tile it), and a Lord Howe change day under any
  one-hour intervals. A day whose hourly starts repeat now gets no hourly
  sum or floor, though today still floors at its observed rain plus the
  native minute rain before the first hourly start: the completeness check
  compared sets of starts, so a repeat passed and both rows were summed. Its
  probability is floored at the largest contained native minute or hourly
  probability, so conflicting probabilities at one start floor it at the
  larger; the floor never lowers the daily value, and measurable rain
  already observed today sets it to 100%.
- Evidence identity covers only the code that writes scores. `code_identity()`
  digests the static import closure of the backtest engines, blenders and
  dataset build, instead of every package file, so serving, report, dashboard
  and operations commits no longer degrade serving, force a 6–8 h re-backtest,
  or reset live-gate evidence. `config_fingerprint` leaves out `[promotion]`
  and the output directories. E-process wealth still resets when its betting
  rule changes. Existing evidence is invalidated once.
  ([ADR 0007](docs/adr/0007-evidence-identity-is-the-evaluation-import-closure.md))
  The code left outside now has identities of its own:
  - The input preparation that picks each product's matrix, minute truth grid
    and request moved from the CLI into `backtest/inputs.py`, inside the
    closure, so a change there rotates evidence and a CLI edit does not.
  - A `[promotion]` or selection-code change rotates an election identity
    recorded with the retained scores. A scheduled backtest that skips
    elects those scores again, on the dataset they were scored on, so the new
    rule applies without another fit. Before, it kept the old approval.
  - `report` advances e-process wealth only from a board under the current
    evidence identity; older boards are still compared and reported.
  - Served history rows and shadow captures record the serving build. Once
    the current build has `min_live_n` cases, the live gate can demote on
    them alone, so a serving regression is not diluted by the previous
    build's healthy cases. A frozen shadow enrollment rejects captures from
    another serving build.
- PoP is selected on Brier score instead of MAE. Every ranking, DM/MCS/e-process
  test, winner's-curse correction and the live gate use squared error for
  probability targets (`loss` board column, `metrics/selection_loss.py`).
  `analog_ensemble`'s PoP point is the analogs' wet fraction instead of a
  0/1 median, and quantile-point heads (`gbm_quantile`, `idr*`, `emos`,
  `conformal_*`) are no longer offered for PoP.
- Dependence-aware gates: DM uses at least 24 (hourly), 60 (minutely) or 2
  (daily) HAC lags at every lead, and the MCS, winner's-curse and retention
  bootstraps default to 24/60/3-step blocks instead of n^(1/3).
- Fitting and score-reader benchmarks checkpoint completed samples in retained,
  flushed scratch journals before final publication. Recovery failures preserve
  the original exception, safe-path Python launchers resolve sibling tooling,
  and unused primary payload destinations no longer block score comparisons.
  Journals do not promise power-loss durability. Runner metadata is collected
  once and hashes are revalidated; both benchmarks share thread settings and
  applicable test parametrizations no longer produce permanent skips.

- Fitting and score-reader benchmarks share unique ignored outputs, writable-parent
  preflight, and exclusive publication. Failures retain destination files and
  rescue available samples; validated summaries and mismatch payloads are saved
  when applicable. Publication tests no longer require historical Git objects.

- Fitting benchmarks default to unique ignored scratch files and refuse existing
  sample or summary destinations, including late collisions. Diagnostic truth
  facts accumulate within a product snapshot; pending promoted fits must be
  resolved before completed failures can be read.

- Promoted-fit failures survive later attempts within a product snapshot. QC
  alerts distinguish missing assessments from absent verdicts and display both
  exception class and detail. Benchmark workers verify imported source origins,
  and their default output is anchored to the repository.

- Truth-QC chips now describe independent conditions and share freshness with
  central alerts. Run ledgers retain bounded handled-failure details. Unavailable
  fits report authoritative fitting branches and distinguish pending truth from
  later-issued evidence, with advice for fixed historical issuance. Diagnostic
  truth scans run only for failed promoted targets, with no extra matrix reads.

- Truth-QC artifacts carry an optional UTC refresh timestamp. Retained dashboard
  verdicts warn after a failed refresh, beyond 48 hours, or when freshness is
  unknown; latched drift remains red. Date-only legacy artifacts remain readable.
- Unavailable promoted fits are diagnosed by product/variable/semantics and
  observed training cause. Causally excluded truth can become eligible without
  rebuilding; mixed fit outcomes no longer imply all training is unavailable.

- Served hourly/daily release attribution requires a finite emitted value.
  Cold-start blends clear rain-guard attribution-loss bookkeeping, preserving
  the evidence diagnosis even when native minute rain later fills a null field.
  Null points omit uncertainty maps; quantile sources require usable emitted
  quantiles. Compatible promoted selections without scoreable training history
  now report their fitting failure rather than a failed promotion gate.
- CLI `maintain` runs truth-QC before report, so genuine score-read faults cannot
  skip truth-QC. Handled truth-QC failures permit report and remain recorded;
  maintenance returns the first nonzero stage result. Build/backtest failures
  still stop the pipeline. Corrupt scores require manual preservation and
  evidence regeneration, not pruning.
- Rainfall fallback allocates only the matching hour's unused accumulation;
  native minute evidence alone can raise parent floors. Unchanged daily totals
  retain their uncertainty and release attribution, and degraded reasons name
  rainfall safeguards only when they actually remove attribution. Cold-start and
  identity-change diagnoses remain visible. Synthetic and ensemble rain are aligned when
  consumed, preserving existing raw archives; rebuild matrices and refresh
  live backtest/report evidence before rollout.
- Report treats missing scores as absence, completes readable outputs after
  genuine score-read faults, and forwards fault warnings to the dashboard before
  returning nonzero. Summary reuse and sequential final-wealth readback remain.
- Rainfall rows rejected by the wet-day safeguard skip uncertainty diagnostics
  that would be discarded. Observed rainfall computes only the consumed daily
  total while retaining causal counter history.

- **Served hourly horizon extended 48h → 96h** (`HOURLY_HORIZON_HOURS`), so
  the published document carries hourly rows for today plus the next three
  station-local days. Leads 48–96h serve from the existing `48-96h` bucket's
  promoted methods; the open-sun publisher and schema accept the new buckets
  as of publisher 1.2.0/1.3.0.

### Added

- **GBM containment, part two**: `gbm` gains a `blend_mean` feature (the
  equal-weight consensus) with a `+1` monotone constraint — the booster can
  correct the blend but not invert it — which required moving its objective
  from `regression_l1` to `huber` (LightGBM forbids monotone constraints
  under leaf-renewing objectives). New `gbm_quantile` variant trains one
  pinball booster per level of the 19-level grid and serves native
  quantiles, so the leaderboard scores its CRPS/pinball/coverage directly.
- **`pava_isotonic` now delegates to scipy's compiled `isotonic_regression`**
  (values are identical; it was 59% of backtest wall-clock at 26,571 calls
  per `idr_bucket` fit) and the idr predict path batches rows per bucket and
  grid position (~10× faster `idr_bucket`).
- **Incumbent retention (winner-curse guard)**: selection keeps the previous
  release's method when a new argmin winner is within one bootstrap SE of it
  on the current board — near-ties stop churning the served method and stop
  re-realizing the argmin's optimism. Retained selections carry the
  current-board evidence, a `retained` flag in the release payload, and the
  live demotion gate keeps the last word; config pins override entirely.
- **NBM benchmark row**: new `provider_nbm` single-source passthrough method
  (abstains where the provider has no data), so the operational baseline
  gets an explicit leaderboard row; `report` prints an n-weighted
  blend-vs-NBM benchmark line and records the scalars in the verdicts
  ledger.
- **Pipeline mutex**: `build-dataset`, `backtest`, `report`, `alignment`,
  `backfill`, `truth-qc`, and `prune-scores` serialize on
  `<dataset dir>/pipeline.lock`; contention exits `75` (EX_TEMPFAIL) after
  60 s. `predict` stays lock-free and instead retries its scores-directory
  scan once when a file vanishes mid-read, so a concurrent prune can neither
  crash serving nor feed it a half-pruned evidence set. Scores files are now
  written atomically.

- Forecast document **schema 5**: per-variable `truth_semantics`,
  `selection_reasons`, and a `quantiles_source` map; point-only winners are
  dressed with live residual quantiles at serve time, and blocked promotions
  are exposed in the release ledger.
- Sequential e-process promotion gate (`[promotion] rule = "seq_mcs"`) with
  configurable MCS bootstrap replicates/block length, BH-FDR q-values and
  e-BH columns beside every DM p-value, and per-variable reference overrides.
- Quantile-recalibration A/B layer with per-product routing.
- Minutely backtest product: anchored path constructions scored on
  sub-hourly buckets, with serving consulting the promoted construction per
  bucket (config tau as the no-evidence fallback).
- Winner's-curse-corrected reporting: bootstrap bias and AKM hybrid columns
  on every argmin-selected winner.
- Evidence-history ledgers under `artifacts/history/`, dashboard zones
  **H** (quality over time) and **I** (operations), and
  `reports/pipeline_health.md`.
- `prune-scores` command (preview with `--dry-run`): deletes superseded
  backtest scores files while protecting the newest three per slice,
  anything promoted in the last 7 days, and files the evaluations catalog
  has never seen.
- Keyless NWS METAR neighbor stations for `truth-qc`, SNHT/PHA sensor-drift
  attribution with common-mode collapse, and the `[truth_qc].gate_fitting`
  truth quarantine (default off).
- New registered blenders: `damped_grounded_equal_weight`,
  `analog_ensemble`, `cluster_equal_weight`, `raft_grounded`,
  `seamless_regression`, `inverse_covariance`, `csgd_emos`, `idr_bucket`,
  `idr_bucket_dcp`, `pop_platt`, `pop_beta`, `precip_sparse_shrink`,
  `daily_marginal_emos`, `daily_path_extreme`.
- `[forecasts].exclude` per-variable source exclusion, per-source lead
  caps, and ensemble-mean backfill.
- Precipitation cross-source QC floors and a baseline-relative truth alarm.

### Changed

- Online-experts loss switched from squared to absolute error; per-bucket
  fitting gained empirical-Bayes shrinkage; GBM gained a min-training-rows
  promotability floor.
- Re-run `backtest` after upgrading: score files written before
  feature-schema identity are ignored by selection.

### Fixed

- `build-dataset` rebuilds the synthetic matrices from the stored backfill
  archive on the live build's own station read: its quarantined labels,
  issue-time observation features and snapshot clock. It fetches nothing and
  leaves the archive as it is; the new manifest records the archive's existing
  rows and digest. The matrices are still built from one row per forecast, so
  a duplicated archive row cannot count as another source in provider QC.
  Every row must be synthetic before duplicates are dropped, so a live row can
  never hide behind a synthetic one, or replace it. The matrices join station truth, so a truth change such as
  the station elevation reached them only at the next `backfill`: after the
  1,646 m deploy their station pressure still averaged about 985 hPa against
  1,013–1,016 hPa from their forecast sources. Every failure, from an
  unreadable archive to a cleanup that leaves a file behind, is a warning on
  stderr. The command still exits 0, since the live dataset is already written.
- Synthetic matrices are published all together or not at all, by
  `build-dataset` and `backfill` alike. A placeholder `manifest_synthetic.json`
  goes in before the first replacement and synthetic evaluation refuses it, so
  matrices left without their manifest are no longer scored as legacy data. A
  failure partway, or an interruption, puts the placeholder back first (the
  committing rename may already have happened) and then the previous files,
  under the same lock. A file that cannot be put back keeps a `.keep` copy of
  its previous bytes, and the placeholder stays until the next publication. If
  even the placeholder cannot go back, the swap reports the state it finds
  (the previous files, a refusal, or a publication that stands), or says the
  outcome is unknown. A rename or removal that reports a failure after taking
  effect counts by the file in place, so a spare placeholder that went in lets
  the rollback finish instead of leaving the outcome unknown. A retry over a
  publication that failed partway, failing once it has started replacing
  files, says synthetic evaluation still refuses the files, not that the
  previous ones are back. Only regular files are replaced: every entry is
  checked before its copy is linked, so one that is not a regular file, such
  as a named pipe or a symbolic link, stops the swap with nothing replaced.
  A named pipe used to hold the dataset lock that live serving waits on, and
  on macOS a dangling symbolic link passed for a missing manifest, so the
  swap replaced it and a rollback removed it, letting evaluation take the old
  matrices for legacy ones. The manifest in place is read without blocking on
  it, and one too deeply nested to decode is no placeholder instead of
  stopping `build-dataset` before `maintain`'s backtest. The previous manifest
  goes back last and is judged by the identity its copy had when linked: a
  rename that reports a failure is checked again, and if the manifest in place
  still cannot be identified, the warning says readers see the previous files
  or a refusal. A copy is listed as kept only while it is still there; one
  that cannot be checked is kept too and listed as one that may remain. A failure to
  release the lock after the commit is reported as published; before it, an
  ordinary release failure is a note on the swap's own error. An interruption
  always propagates, and one while releasing the lock carries an ordinary swap
  failure as a note.
  `backfill` exits 1 with `backfill not published: …` when its publication
  fails, including before anything is replaced.
- `backfill` labels its synthetic matrices with the truth quarantine, as the
  live build does. Every provider fetches a model named twice, in `--models` or
  in its config list, only once instead of storing each of its rows twice. A
  first synthetic archive keeps one row per forecast, as every later merge
  already did.
- `publish` refuses a `--recovery-methods` value naming no method (empty,
  blank or only commas) as a usage error, exit 2, before anything is
  published. It used to report a detached recovery as scheduled and exit 0,
  but that recovery's backtest refuses an empty list, so it failed on every
  retry and the forecast stayed degraded. Omitting the flag still means
  `all`.
- `predict` no longer exits 1 when the history append or its archive write
  fails after the document was written and activated. The hourly wrapper
  publishes only after a zero exit, so the previous public forecast kept
  serving. It now warns `history deferred: …`, records that in the run
  ledger, and exits 0. The wrapper ships the document through Open Sun's
  publisher, which appends no history, so the document waits in a new
  repair queue, `history_repairs/`, with its exact text and the serving
  build that produced it. Every append (the next hourly `predict`, or a
  `publish`) completes queued documents first, in serving order, under
  their own builds. A document is queued only under the history lock, at
  the tail: a failed queue listing released the lock first, letting another
  writer record the issue in between. A document identical to its issue's
  newest entry is a retry and keeps it; any other document, including one
  served again after a newer document of its issue, gets a new entry, where
  the first fix reused the old entry's place and served A, B, A as B. An
  issue's entries leave together, once all have run. Each entry remembers
  the issue's archive when queued and is dropped when a writer that ignores
  the queue (an older build, during a rollback) changed it since, which a
  revision floor missed after a failed history read, behind another entry,
  and for a reissue that adds no rows. An entry that is not a valid
  forecast (`values: null`) holds back only its issue, where it raised from
  every append, and an issue that waits says why on every append, an
  unusable entry included, and records the cause on its oldest entry
  (`last_error`, `last_tried_at`) for the alert, rewriting the entry as
  durably as it was queued (the note's first version did not sync the only
  copy of the document). A completed entry that cannot be removed records
  that too, and the alert shows the first recorded cause with its issue,
  which an unreadable oldest entry hid. A queue that cannot be
  listed queues nothing (`repair not queued`), where a document placed by
  the clock alone could land ahead of an older one after the clock stepped
  back. An issue archived only under a legacy name is fingerprinted by
  that file, so a retry that copied it to the canonical name no longer
  dropped its own document; an entry round 11 (513dfb5) queued as `absent`
  beside such a file is rebased on it, durably, before the copy, where
  this build dropped it as superseded; the file is validated by the
  archive reader first. Entries now record `archive_scope`, and a round-11
  entry whose canonical file changed since (a round-11 retry's copy and
  another build's document look alike) waits for an operator
  (`AmbiguousRepairError`) instead of being dropped. A repair completes
  only once its archive reads back, where one beside a corrupt legacy file
  reported completion. A note the queue directory refuses goes to
  `history_repairs.notes.json`, keyed by entry and retired with it, which
  the dashboard reads. Each entry records its outcome (`completed` or
  `dropped`) durably before the next runs and never runs again, so entries
  that ran but could not all be removed are only removed by the next
  drain: a round-11 pair waited for good when a retry counted only the
  documents ahead, and inferring progress from every queued document let a
  retry rewrite a later archive and record a dropped document after newer
  revisions. Retiring notes is best effort throughout. The history, the
  archive and their directories are flushed before an outcome is recorded
  (`F_FULLFSYNC` on macOS), each opened directly; an identical document
  keeps a queued entry only while that entry is still to run and the
  archive holds what it expects to replace; only the last completed entry
  ahead counts as a queue writer; an unknown `outcome` makes an entry
  unusable; and two or more entries of an issue queued before entries were
  marked `records_outcome` wait for an operator, with how to release them.
  A document served again while its archive cannot be read is queued with
  the pending entry's known baseline, marked `baseline_unread`, and waits
  for an operator when the archive then holds something else, since it
  may have been served before or after an older build's document, unless
  an entry behind it, queued with the archive read as it is now and with
  its recorded archive time unchanged, settles it (every such entry is
  considered): the copy then records its rows without archiving
  (`outcome: recorded`), keeping its revision, and that entry archives the
  issue, so a failure writing that entry's archive leaves the archive as
  it was. Entries record `archive_stamp` (the canonical archive's
  modification time, for its baseline, read from the same open file as
  its bytes): bf1547e rewrites the archive at every serving, so an entry
  whose archive holds its baseline but was rewritten since is dropped as
  served again, and a retry of its document is queued again with a fresh
  stamp, as is a retry of an entry queued without one; an archive whose
  time cannot be read makes a stamped entry wait, and a retry then is
  queued as an unread copy keeping the entry's baseline and stamp. A
  retry also adds a missing stamp when the archive already holds its
  document. Completed entries record `archive_written`, the digest and
  time of the file they installed, or `unchanged`: only a write lets the
  next entry take the archive as the queue left it, in the same drain or
  a later one, and only while its time is unchanged. A repair notes that
  stamp, its time read from the staged file, before installing it, so one
  interrupted after its install still records it, and one whose install
  failed claims no file another build wrote; without a timed note (or
  with one that is not `<digest>@<integer ns>`), the next entry waits for
  an operator, unless an entry behind it shows nothing was served since,
  and a write the queue recorded ahead of it still shows a republication
  by its time. Only the last completed entry ahead counts (a `dropped`
  entry ahead clears prior write evidence, and a malformed record never
  inherits a prior write), so a write of another document retires a no-op's
  evidence. Writes this build records carry `write_evidence` bound to the
  exact stamp (`2:<digest>@<integer ns>`), checked on both pending notes
  and completed outcomes; an earlier build's record (or one overwritten by
  an earlier build) proves no write, and holds the next entry where it is
  the only reason to replace the archive (checked only after the entry's
  own baseline), or the only reason its own stamp moved: an entry behind an
  earlier build's `A`, `B`, then `A` again was dropped as served again,
  losing the newest forecast; it now waits for an operator or a settling
  entry, as does one whose own stamp moved behind a no-op that followed
  another document. Telling a
  byte-for-byte republication apart takes a changed modification time. A
  retry read without its time
  (`time_unread`) gives way to a different document served after it, and
  a serving after it with the archive unreadable is queued apart. Hold
  messages give
  the JSON to merge into the entry, clearing its stamp with its baseline. The
  rollback runbook finds the jobs' history and saves and restores the
  served-history set with the new `scripts/history_snapshot.py` (`where`,
  `save`, `restore`, `recover`):
  - an exact inventory (types, sizes, SHA-256, archive modification times,
    which restore gives back and compares where recorded, so snapshots and
    recovery plans from 9a2f6f3 still work, absences; such a snapshot whose
    archives lost the times its queued repairs recorded, in the snapshot
    or as staged, stops the restore before the swap, unless given
    `--accept-archive-times`, which leaves the usual repair decisions in
    effect and still refuses a snapshot archive whose staged time was
    rounded back to the stamp; each archive is listed under where its time
    differs, with that case's remedy, and a repair of the very document
    archived, which completes without a write at any time, is not counted)
    and a `COMPLETE`
    marker written last, after every file and directory the inventory
    records is flushed, and removed when its own publication fails; an
    existing snapshot is refused and left as it is;
  - an absolute `--history`; links in the set, and a snapshot or `AWAY`
    inside it, compared as the file system compares names, are refused;
  - a restore refuses an incomplete or altered snapshot (top level
    included) before touching live files, verifies a staged copy, swaps by
    rename (never onto an existing path) with signals held, undoes every
    rename on any failure, its final check's included, and when an undo
    fails writes the remaining moves to a plan and exits 3; `recover`
    makes them one at a time, each only onto a vacant path, stopping at
    the first failure and resuming there.

  The README links the runbook by its absolute documentation URL, which
  the PyPI metadata gate (`pyroma --strict`) requires. `latest_publish_attempt.json`
  records `history_error`, `history_repairs_pending` and
  `history_repair_notes`, and the dashboard
  raises a `serving-history` alert: amber while documents wait, or the last
  serving run warned; red when one could not even be queued. A malformed
  `predict_history.surrogate-issues.json`, invalid UTF-8 included, now
  defers history the same way (`HistoryMetadataError`) and is left as found
  for repair, where its decoder error escaped and stopped the wrapper. Any
  other error in `predict`'s history step also exits 0, warning `repair not
  queued`, since the document is already out.
- `publish` exits 0 with `history deferred: …` as its run's `error_detail`
  when the document is out and only its history failed, where it exited 1
  and the `serving-history` alert, which reads exit-0 runs and the queue,
  missed it. The alert also turns red from `latest_publish_attempt.json`
  when its `history_error` says `repair not queued`, as any history failure
  before queueing now does. `publish` prints what completing the queue said.
- The precipitation cutover check is versioned as
  `scripts/check_precip_cutover.py`. It reads the live matrices under the
  dataset lock, matched to one manifest (none stops it), requires every
  score row to carry the current identities, creates its `--out`, and
  writes its receipt last and atomically, binding the identities, its own
  digest, and each score file's digest. Before the verdict it checks every
  live file against the manifest again and writes the receipt while
  holding the dataset lock, and reads its own source: a dataset rebuilt,
  half-published or unverifiable, or a script replaced during the run
  stops it, with the reason rather than a traceback, where the first
  version said PROCEED for the superseded dataset. The script digests its
  own file and runs exactly those bytes, so the receipt names the code
  that ran. The receipt binds the election identity too, under `mcs` and
  under the deployed rule, the config is read again at the end through the
  path given and the file it named (a scoring, election or rule change, or
  a config path that names another file at the end, stops the run), and a
  receipt that cannot be written is a STOP reason. A
  product whose backtest returns no rows has no identity to check. It can
  re-elect saved scores (`--scores`), parsing exactly the bytes it checked:
  exit 2, `UNCHECKED`, when they carry no receipt.
  It requires every served hourly rain slice (`0-1h` to `48-96h`) under both
  fits, where the runtime-scratch script iterated only the slices the fits
  emitted and passed a run holding 48-96 h alone.
- Archive writes keep the text's own line endings, so a seeded CRLF alias
  keeps its bytes on Windows. They are written by the history module
  itself: the first fix added an option to `storage`, which is in the
  evidence identity's import closure, so it rotated `code_identity()`
  (`0.4.0+cac8bcfe79b3` to `0.4.0+1e94398a4a49`) and voided approvals for
  an archive-only change. It is back to `0.4.0+cac8bcfe79b3`. The canonical
  archive is read once, before any alias is removed, and that one read
  decides the seed, the alias comparison and the write.
- Station evidence admits only an archive the reader can replay. A legacy
  alias seeded into the canonical name, with its removal failed, held a
  document `load_archived_forecast` rejects, yet its rows counted until the
  retry.
- A station read that straddles a publish is read again. A history loaded
  before a publish, beside the archive it wrote, credited the older
  document's build with the newer one's unchanged rows on the issue's first
  numbered revision. The history file is examined again after the archives
  are read, and the read repeats, up to three times.
- Verification gives unrecorded truth semantics the scoring default before
  collapsing repeated rows, so a row from a history without that column and
  its copy in a later revision count once. Collapsing compares full rows
  only among rows sharing an issue, product, variable and time, and the
  dashboard's verification scores the history its context already read
  rather than reading and collapsing it again.
- Undecided-slice warnings judge what serves each slice as `predict` does:
  one ledger read against the current dataset. An unreadable release now
  reads `what serves it could not be read`, not `degraded fallback serves`,
  and a legacy approval that serving rejected after the dataset moved on is
  no longer named as serving.
- The rollback runbook copies and restores the history, its index,
  `served_forecasts/` and `history_repairs/` as one set with the writers
  stopped, replaces the archive directory whole rather than copying over
  it, and checks that every issue's station rows return under their builds.

- A station-drift verdict no longer demotes wind, gust or rain alarms. The
  neighbour cross-check judges station temperature, so it now puts truth in
  doubt only for `temp_c`, `temp_max_c`, `temp_min_c`, `dew_point_c` and
  `pressure_sea_hpa` (reduced to sea level with station temperature: +2 K
  moves it about −1.1 hPa). On the 2026-12-16 matrix, a latched verdict
  would have moved 176 red rows to 15, with 161 of the demotions outside
  temperature; it now leaves 69 of 171, demoting dew point (54 rows) and
  pressure (48).
- Drift peer evidence no longer pages an unchanged provider when a peer stops
  supplying one lead: pair differences are centred per 10-minute lead bin
  (leads are fractional) before the bucket mean.
- Peer evidence must belong to the residual alarm it supports. A pair counts
  only for a change across the alarm's event window: its issues inside the
  event and in the event's own length just before it, with at least 12 on
  each side. The baseline is bounded in time, so a forecast gap or a slower
  early collection cadence cannot stretch it back months. The event's own
  rows must carry the change: their median must sit three standard errors
  of the difference of medians, and at least 0.25 pair scales, from the
  pair's earlier level. Only the judged source is screened; the sources it
  is compared with keep their window separations. A split that recovered
  earlier, even inside the baseline, or one the pair never forecast into,
  cannot page a later station-only alarm red. When a split covered most of
  the history, a persistence check on the whole history mistook its recovery
  for a split, and a pair with no rows in the event fell back to older ones.
  A provider that broke before the alarm and stayed broken joins the alarm's
  amber headline. Each tested window is centred on its own median before
  clipping, so a pair that was already far apart and moves further during
  the alarm still counts. On 2026-12-16, weatherapi temperature stays red
  only at 24–48 h, the one bucket whose alarm starts with its break; its six
  other buckets fold into the "10/11 sources" common-mode headline.
  visual_crossing temperature at 96–168 h pages red: it moved 0.8–1.6 pair
  scales against every peer over 86 days. Each pair is prepared once per
  bucket, and the drift report runs in 17–30 s instead of 50.
- A pair difference that never moves more than the variable's resolution
  (0.1 for temperature, dew point, pressure, wind and rain, 1 % humidity,
  0.01 PoP) is rounding, not separation, and no pair is scaled below it. In a
  dry rain bucket, whose forecasts have an IQR of 0, six 0.01 mm steps scored
  a separation of 1.65.
- A source no longer stands out with no other source to compare against, and
  a step after an identical baseline now counts as separation instead of
  being skipped as a constant series.
- An undated, malformed or future-dated truth-QC verdict can no longer
  downgrade a red drift alarm. The verdict's refresh time is validated as the
  health check validates it.
- A station-only shift no longer pages a provider red. Inside a common-mode
  wall, or under a fresh latched station-drift verdict, a residual alarm stays
  red only when the source also stands out from its peers in the same lead
  bucket on forecasts alone. Page–Hinkley runs on pairwise forecast
  differences, and the source must separate from every peer by at least 3×
  as much as the other sources did. Otherwise it folds into the amber `common_mode` headline, or drops
  to the new amber `residual_suspect` tier. The previous standout rule
  compared peak excursions across buckets, so a source with four times its
  peers' issues paged red after a truth-only shift.
- The consensus drift tier needs four finite forecasts in a row, not only four
  provider columns. A lone forecast was its own median: when its peers went
  missing, an unchanged source alarmed, and a source issued more often than
  its peers was skipped as degenerate.
- The MCS needs eight bootstrap blocks before it may separate methods
  (`reports/mcs.py::MIN_BLOCKS`), counted in clock time because slice valid
  times have gaps. With as few as two blocks the moving-block bootstrap falsely
  separated two equal-skill methods 28–42% of the time at α = 0.1, against
  11–22% at eight or more. A thinner slice holds its reference
  (`mcs_thin_matrix`, which far daily buckets may still pool), leaves the
  winner's-curse correction null, and does not retain an incumbent. An hourly
  slice now needs eight days of valid times; a pooled far daily slice 24 dates.
- Diebold–Mariano keeps its per-product lag floor out of the
  Harvey–Leybourne–Newbold correction. The floor (24 hourly, 60 minutely, 2
  daily) was passed as the forecast horizon, which shrank every short-series
  statistic toward zero (p ≈ 1 for 25 or fewer hourly cases). It now widens
  only the HAC bandwidth, and a series shorter than twice the bandwidth gets a
  null p-value instead of a number that only looks like evidence.
- Winner's-curse corrections on a PoP slice are in Brier and say so. New
  `curse_metric`, `loss_debiased`, `loss_hybrid` and `loss_hybrid_upper`
  columns carry them; the `mae_*` columns are filled for MAE slices only, and
  the verdicts ledger records Brier slices as `winner_bias_brier_mean` apart
  from the MAE `winner_bias_mean`. A PoP winner's selection reason reads
  "lowest backtest Brier".
- The `serving diverged` alert and the served-vs-realized dashboard panel judge
  a PoP slice by Brier, as the live gate does. `compare_to_backtest` adds
  `metric`, `live_loss`, `backtest_loss` and `loss_gap`, and live-gate verdicts
  record `metric`, `live_loss` and `backtest_loss` beside the MAE columns.
- A `[predict.methods]` pin that serving cannot run (an unregistered method, an
  unserved target, or a method the target does not support) stops promotion
  with `UnservableConfigError` before an approval is committed. Serving ignores
  such a pin with a warning, and `report` raises a red `config unservable`
  alert. Promotion used to approve it, and every `predict` then refused it.
  A `[promotion.references]` method the engine never scores for its variable,
  such as `grounded_median_equal_weight` for rain amounts, is refused the same
  way: it left every fresh evaluation of the slice unusable. Replace it with
  `grounded_equal_weight`, which serves the same amounts.
- Docs no longer say a host runs `mcs`: it is the code default and the
  recommended rule, and each host's `config.toml` decides. Dated errata give the
  working `[precipitation.orographic_prior]` form,
  `effective_at = 2026-12-01T00:00:00-08:00`, in the comprehensive review and
  its assessment.
- The climatology-damped precipitation reference serves a zero consensus as
  0.0 mm. Its damping mixed the positive amount climatology into a dry
  ratio-grounded consensus, so any fitted α below 1 turned it back into rain
  (0.26 mm hourly in a low-skill reproduction). A row with no provider still
  falls back to climatology. The α fit is unchanged for every target. Under
  `mcs`, the planned cutover rule, fitting the served expression instead moved
  four elections in a replay (hourly 12–24, 24–48 and 48–96 h, and raw daily
  D2). At 48–96 h it chose a method with higher MAE on that replay (0.2052 →
  0.2154 mm), so amounts keep the residual fit. The margin is narrow: the
  damped fallback had the lower MAE on wet forecast rows (92 distinct hours
  on 10 dates), and dropping 2026-12-04 alone reverses the ranking. The
  replay used the pre-cutover providers. Without WeatherAPI and Weatherbit, a
  fixed-method refit of all four methods at issue keeps the order:
  `equal_weight` 0.2012, the served-expression damped blend 0.2129, the
  residual damped blend 0.2559 and the `grounded_equal_weight` reference
  0.2565 mm. (The first refit left that reference out.) The served-expression
  fit's 48–96 h damped choice was an `mcs_not_separated` fallback to the best
  reference, not an elected winner. The cutover rehearsal re-runs the
  election under both fits on the rebuilt dataset, with an explicit proceed
  and stop rule. Under `seq_mcs`, which the host still runs, with fresh
  wealth, 48–96 h moved the other way (the residual fit elected the damped
  fallback at 0.2594 mm, the served-expression fit `equal_weight` at 0.2052
  mm). (A retrospective replay that reconciled D2 with each fit's elected
  hourly path, holding the `mcs` elections fixed, favoured the
  served-expression fit: 4.5819 mm against 4.6651 mm over 745 retained
  issue/date forecasts on 34 target dates. The backtest predicts only hours
  with finite hourly precipitation truth, so refits supplied 423 missing
  starts and matched all 2,385 overlapping recorded predictions per fit and
  method; the scored hours alone gave 4.5502 against 4.6389 mm. Without
  2026-12-01 the residual fit leads, 2.9443 against 3.1824 mm, and under the
  fresh-wealth `seq_mcs` elections it leads by far, 3.2216 against 5.0025
  mm.)
- `grounded_median_equal_weight` is no longer offered for precipitation
  amounts. Ratio grounding ignores its median intercept, so it duplicated
  `grounded_equal_weight` bit for bit.
- `[backtest] max_scored_lead_hours` below 96 is refused. Serving selects per
  lead bucket up to 96 h, so a lower cap would approve a method for leads it
  was never scored on.
- A ledger write no longer replaces rows it could not read. A ledger that
  cannot be read is left untouched and the row is reported as not recorded;
  one that cannot be parsed is archived as `runs.unreadable-<UTC>.parquet`
  before a new one is started. The ledger is read without an `exists()`
  check, which on Python 3.14 reported an I/O error as a missing file and let
  the write replace the ledger with one row. A failed replacement now says
  the old ledger was left in place instead of claiming a new one was started.
- `recover` and `backfill` get the 24 h abandonment limit, since both rerun
  a backtest; at 6 h a healthy recover was reported abandoned. A killed run
  stops being listed once a later run of the same work succeeds (exit 0, or
  3 with no folds yet), instead of alarming until the 90-day retention
  dropped it; a failed retry leaves it listed. `maintain` stages record the
  arguments their standalone commands do, so either supersedes the other.
  The alert threshold text is built from the constants.
- The backtest's free-space check runs after abandoned score stages are
  reclaimed and after a verified skip, so a disk filled by a killed run's
  stage no longer blocks the run that would reclaim it, and a skip that
  writes nothing is never refused. The reclaim also runs before the
  write-access probe, which needs space for its own file.
- A failed maintenance chain lists open runs in its job log, because the
  dashboard alert is only as fresh as a `report` the chain never reached. An
  unreadable ledger prints `open runs unavailable`, never `open runs: none`.
- A restore (`daily-maintenance.py --restore`) rebuilds the dataset and
  alignment before its backtest, so it evaluates the matrix the current code
  and configuration describe. If either rebuild fails, it skips the backtest
  and `prune-scores` and fails instead of scoring the old matrix under the new
  configuration. A scheduled run skips its backtests after a failed
  `build-dataset` too. When the backtest's scratch outcome directory cannot
  be created, the backtest still runs without it, so a full scratch volume no
  longer blocks the run that reclaims it. Installed wrappers pick this up at
  the next bundle cutover.
- The run ledger no longer loses runs silently. Each invocation writes a
  `started` row that its terminal row replaces, so a run killed before it can
  record an end stays visible: `read-daily-report` lists it under `open_runs`,
  and the dashboard raises *runs abandoned* once it is too old to be running.
  A busy ledger lock is retried with backoff, and a row that still cannot be
  written is reported on stderr instead of dropped. The Dec 14 backtest
  failure left no row at all. Only a later successful run of the same work
  clears an open run: a lock-contention exit, a failed retry or a synthetic
  backtest no longer hides a live one. Matching finishes are aggregated
  before the join, so a failure storm no longer builds a starts × finishes
  product. An unparseable ledger is archived under a unique
  name that never overwrites an earlier archive, and `runs.parquet` is
  replaced atomically, so it is never missing.
- Managed backtests re-probe shared storage at every fold and refuse to start
  with less free space than twice the largest score file. Storage lost mid-run
  now stops the run within one fold; on Dec 14 it surfaced after 6.4 h.
- Precipitation amounts no longer gain rain from grounding. Every
  `AffineGrounding` corrects `precip_mm` and `precip_sum_mm` by a ratio of
  totals through the origin, shrunk toward 1 by wet days, so a dry consensus
  stays 0.0 mm. It had been served as 4.4 mm, with about 9.7 mm on dry D8–D9.
  Additive amount groundings (EWMA, harmonic, `conformal_ewma`,
  `affine_equal_weight`) are no longer offered for precipitation amounts.
- Drift consensus alarms ignore QC-rejected values instead of turning a
  source's whole (issue, bucket) cell into NaN, which had silenced the fast
  tier for any partly rejected provider (weatherapi from 2026-11-14).
- A source whose Page–Hinkley excursion is at least 3× its alarmed peers'
  median stays pageable instead of being folded into a common-mode headline,
  including when it has a single alarmed peer (two of three sources alarming).
- A promoted `minutely_persistence` plan serves even when the hourly winner is
  an anchored blender; persistence does not read the hourly path.
- Conformal calibration repair (proper chronological split state).
- Backfilled ensemble vintages can no longer shadow the live-polled era.
- `release_id` schema inference crash in served-forecast history append.

## [0.4.0] - 2026-07-23

The operator dashboard: `report` now writes `reports/dashboard.html`, a
fully offline self-contained console (seven zones at release) with a
threshold-alert strip whose every limit is an existing config knob or
module constant.

### Added

- `[dataset].dir/runs.parquet`: rolling command ledger (pruned to 90 days /
  50,000 rows); telemetry never breaks a command.
- `[artifacts].dir/observability/`: write-only snapshots of fitted blender
  internals on every `predict`; serving output is bit-identical with or
  without them.
- `reports/alerts.py`, public `OBS_STALENESS` / `LOCATION_TOLERANCE`
  constants, optional `timeout` on `storage.locked_path`,
  `ArtifactStore.load_manifest`.
- `truth_daily.parquet` now emits `rain_coverage`.

### Changed

- Forecast document schema 3: hourly and daily points carry a
  `release_ids` map so each variable is attributable to the exact promotion
  that selected its method. Schema-1/2 documents remain readable.

### Fixed

- Ensemble features are resolved identically in training and serving
  (`predict` now applies the same `[ensembles]` model/variable filter as
  `build-dataset`).
- The minutely nowcast no longer steps between anchoring regimes; the
  regime of the row owning lead zero governs the whole range.

### Upgrade

No manual migration. `grounded-weather-forecast report` writes
`reports/dashboard.html`; on a young deployment most panels are
deliberately grey or amber — zero live folds and no promoted releases are
correct behaviour, and the page says so.

## [0.3.0] - 2026-07-18

All twelve milestones of the improvement program (full rationale:
`research/improvement-methods-2026-07.md`): metric-consistent scoring and
honest DM tests, the upstream NOAA NBM source plugin, Open-Meteo ensemble
spread as feature columns, solar-geometry and cyclical context features,
adaptive EWMA + harmonic grounding, the dynamical.org sub-24 h backfill,
the fitted-anchor rework, calibrated distributions (EMOS/IDR with
CRPS/PIT scoring), online conformal intervals, the Model-Confidence-Set
promotion gate with live-verification feedback, true online expert state
with two-tier drift detection, and the neighbor/physics truth-QC layer.
New method ids: `grounded_median_equal_weight`, `inverse_mae`,
`trimmed_mean`, `grounded_trimmed_mean`, `ewma_grounded_equal_weight`,
`ewma_inverse_mae`, `harmonic_grounded_equal_weight`.

### Migration

1. Upgrade and verify: `grounded-weather-forecast --version` → 0.3.0.
2. **Numbers from 0.2.0 are not comparable.** Bounds are now clamped
   inside scoring, each method is scored on its own cases (`n` differs per
   method), and DM p-values are honestly larger after per-valid-time
   collapse. Regenerate rather than mixing eras.
3. **Rebuild the dataset — and expect one serving-degradation window.**
   The hourly matrix gained feature columns, so the dataset fingerprint
   changes and `predict` falls back to degraded equal weight until fresh
   evidence exists against the new matrix:

   ```bash
   grounded-weather-forecast ingest-ensembles
   grounded-weather-forecast build-dataset
   grounded-weather-forecast backtest --source live
   grounded-weather-forecast report
   ```

4. Optional new config section `[ensembles]` + an `ingest-ensembles` cron
   (Open-Meteo retains only the latest run's members).
5. Upstream `omni-weather-forecast-apis` gained a keyless `nbm` plugin —
   both an input and the operational benchmark to beat.
6. Python API rename: `InverseMseWeights` → `InverseErrorWeights`
   (registry ids unchanged).

## [0.2.0] - 2026-07-18

Leaderboard fix and version bump (commit 779bc1e).

## [0.1.0] - 2026-07-13

Initial release: grounding/blending/anchoring pipeline over the two SQLite
inputs, rolling-origin backtest, leaderboard reports, JSON serving.
