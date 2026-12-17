# Evidence identity is the evaluation import closure

## Status

Accepted (2026-12-16).

## Context

Every score row, release and live-gate record carries a `code_version`. Serving
accepts an approved choice only if its `code_version` matches the running code,
and the live gate pools served errors only across matching versions.

Until this decision, `code_identity()` hashed every Python file in the package.
Of the 200 commits from 2026-09-16 to 2026-12-16, 161 changed one of those
files. Most of them changed the dashboard, reports, the CLI or operations code,
which cannot change a score. Each one still:

- made the serving forecast degraded until a 6–8 h backtest finished;
- reset the live gate's evidence. Live demotions of PoP winners on Dec 6–11
  vanished at the next deploy, and the demoted method served again.

`config_fingerprint` had the same problem on the configuration side. It hashed
`repr(config)`, which includes the promotion rule and the output directories.
Neither of these changes what a score row contains.

## Decision

1. **Code identity is a static import closure.**
   - `code_identity()` hashes the first-party modules reachable from
     `EVIDENCE_ROOTS`: the backtest engines, the input preparation that picks
     their matrix, truth file, truth grid and request (`backtest/inputs.py`,
     including `minute_truth_path`, which the CLI and the skip both read), the score
     frame, the blender registry, and the dataset build that computes truth.
   - The build is included because approvals carry forward across datasets.
     The dataset fingerprint does change with a truth formula: the manifest
     hashes every file's contents as well as its row count. But an approval
     stays valid on a new dataset whose source and feature signatures match,
     so only the code identity keeps old evidence from standing.
   - The walk reads every `import` statement at any depth, including
     function-local and `TYPE_CHECKING` imports. The package never imports
     first-party modules by string.
   - It stops at `EVIDENCE_BOUNDARY`: plumbing that never sets a number
     (storage probes, score publication leases, receipts, progress, outcome
     codes, run records).
2. **Serving, selection, reports and the dashboard are outside the closure.**
   - They read evidence without changing it.
   - A serving change that makes served values drift from the backtest
     promise is the live gate's job (`live_gap_factor`), not the identity's.
     Each served document and history row records its serving build
     (`serving_identity()`, the closure of the evidence roots,
     `serve.selection`, `serve.assemble`, `serve.predict` and `serve.publish`).
     `serve.assemble` holds the glue the CLI used to own: the request time,
     the truth semantics, and the approved selections with their dataset
     snapshot. The gate can
     also judge the current build alone:
     once that build has `min_live_n` cases, it can demote a method that
     the pooled evidence still keeps. It can never rescue one.
3. **E-process wealth adds its own rule.**
   - The store is keyed by `code_identity("…reports.eprocess")`.
   - A changed bettor is a different null hypothesis, so wealth still resets
     when the betting code changes.
   - Only a score board under the current evidence identity (code and config)
     advances the store. `report` still compares older boards, on a detached
     copy that is never saved, so obsolete evidence cannot seed a reset store.
   - A scoped election (a skip's re-election from its verified scores) bets
     on an empty scratch store, never saved. The stored wealth banks every
     live board, so its cursor would skip the scoped rows and its wealth
     would carry evaluations the scope excludes. The scratch store is built
     in `serve/selection.py::_scratch_store`, not in `reports/eprocess.py`:
     the persisted store is keyed on that module's source, so a helper added
     there resets every product's wealth.
     `tests/test_source_closure.py` pins the module's digest, and checks
     that the CLI, history, score scan and selection stay outside the
     store's closure.
4. **The config fingerprint drops the selection and output settings.**
   - `Config.promotion`, `reports_dir`, `artifacts_dir` and the
     `[predict.methods]` pins (`PredictConfig.methods`) are `repr=False`,
     following `interval_expectations` and `publication_archive`. A pin edit
     therefore no longer voids every approval: serving honours a compatible
     pin at once, and an incompatible one is ignored with a warning while the
     approvals keep serving.
   - The election identity (`election_identity(config)`) covers them
     instead: the closure of the evidence roots and `serve.selection`, plus
     `repr(config.promotion)` and the sorted pins.
   - A promotion-rule or selection-code change takes effect at the next live
     backtest. One that evaluates promotes as before. One that skips
     (`--skip-if-truth-unchanged`) first elects the verified retained scores
     again, on the dataset they were scored on, when the election identity
     recorded with them differs. `report` only reads approvals.

## Consequences

- **Fewer rotations.** Under the closure measured at this decision, 70 of the
  161 package-changing commits in that window would have rotated the identity,
  57% fewer than before. `config.py` is the largest remaining source (28
  commits): it defines resolved defaults and constants the dataset code
  imports directly.
- **Serving changes land immediately.** A change to `serve/predict.py`, such as
  a minutely construction, takes effect under the current approvals rather
  than after a re-backtest. Its effect then shows up in `verify-served` and
  the live gate.
- **One-time reset.** Every stored `code_version` and `config_fingerprint`
  changes once. The deploy that ships this needs one full backtest and report,
  as any code change did before.
- **Boundaries need upkeep.** A module added to the boundary must truly never
  set a number. A new first-party import inside the closure is picked up
  automatically.
- **Any byte rotates it.** `source_closure.py::source_digest` hashes each
  closure module's exact bytes, prefixed by the package `__version__`. A
  comment, docstring or formatting edit in a closure module rotates the
  identity as surely as a formula change, and costs the same full re-backtest
  and live-gate reset. Such edits should ride with a change that needs a
  rebuild anyway.
