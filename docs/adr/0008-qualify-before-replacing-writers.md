# Qualify the existing writers before replacing them

## Status

The B0 inventory and B1 offline comparison are implemented for the scope
in the [qualification record](../qualification.md). The B2–B9 isolated
rehearsal adapters are documented in
[ADR 0009](0009-option-b-rehearsal-stores-and-scoped-elections.md) and remain
opt-in under `release: hold`. This decision gives no permission to switch a
production writer or install a job.

## Context

The deployed service and the development branch can both serve schema 6
while writing different history formats. An old row might have no recorded
revision, serving build or document digest. A reader can match some of these
rows against an archive. It cannot infer how many deliveries occurred.
The identity of code reachable from the serving path can change even if
a particular forecast stays byte-identical. See [ADR 0007](0007-evidence-identity-is-the-evaluation-import-closure.md).

Comparing only a final forecast would miss changes in what a later backtest,
election or verification sees. A comparison that uses today's station data
on both sides at different times also cannot tell a code change from a
late observation. Keep an independent copy of the deployed state and exercise
two committed source trees on one frozen input set before changing these paths.

## Decision for B0 and B1

* Keep qualification in source-checkout tools and tests. This avoids changing
  the import closures that determine evidence, selection and serving identity.
* Use separate directories and interpreters with one compatible dependency
  lock. Preserve real identities. Fix the visible evaluation clock and
  generated receipt token in the fixture. Compare each view separately,
  including the local output, publication receipt and station evidence.
* Keep private archives and operator settings off CI. Build the public test
  inputs locally. Use an offline publisher double with the application's
  receipt reader. Never run a production wrapper as a comparison worker.
* Accept the specific revisions and formats exercised in the qualification
  record. A missing observation, attribution field, or receipt is never
  evidence of a successful publication. Unsupported reconstruction and
  incomplete execution must stay distinguishable from a measured difference.

## Proposed migration decisions

| Question | Direction | Alternative and consequence | Reversal point |
|---|---|---|---|
| Who writes state? | Keep one installation in B. Give Runtime and Lab separate SQLite stores, one writer authority per store. Keep bulk generations immutable in Parquet. | A common writable database would couple deployments and allow cross-owner writes. Separate stores require durable handoffs and acknowledgements. | Keep the existing writers authoritative during shadow imports. Discard only reproducible shadow state. |
| What is an issue? | Preserve corrections at one issue time. Track document bytes, row revisions, attempts and deliveries independently. | A single mutable row loses corrections. Counting deliveries as samples changes verification. | Retain source files and ordering evidence for a fresh import. Never deduce an unrecorded delivery. |
| When may output appear? | Require a durable intent before a managed emission. Keep last good output if intent fails. A failed derived export can be repaired after visibility. | Writing the file first can strand visible output without a record. Committing first adds an availability dependency requiring operator approval. | Before activation keep the existing file writer. After visibility preserve all receipts and reconcile outstanding attempts before reverting. |
| Which versions interoperate? | Version each store. Accept one current writer and enumerated readers. Keep rollback roots separate. | Allowing old writers on a new root risks silent data loss. Reader support needs fixtures for each generation. | Restore a compatible binary and snapshot together. Account for new events since the snapshot first. |
| Who decides? | Keep scores, policy replay, approval events and emissions distinct. Preserve the current promotion rule and [per-slice approvals](0005-promoted-model-releases-are-the-serving-boundary.md). | Changing objectives during a storage migration makes a changed winner ambiguous. | Keep the previous approved plan and its evidence available to replay. |
| What runs hourly? | Retain as-of refitting in Runtime with its own input refresh. Exchange versioned policy and calibration data with Lab. | Frozen weights simplify deployment but change the calculation. Refitting retains dependencies and a local training window. | Stay on the single installation until an offline Lab drill passes. |
| How is C distributed? | One repository, separately installed versioned wheels, local file handoffs with explicit acknowledgement. | A service boundary adds network and operational failure modes on one machine. File exchange needs retention and restart rules. | Keep B deployable until version skew, rollback and loss of acknowledgements have been qualified. |

## Consequences

No production persistent schema switch is accepted by this decision; the
isolated rehearsal store schema is governed by
[ADR 0009](0009-option-b-rehearsal-stores-and-scoped-elections.md). A B1
mismatch requires an explanation and an independent regression case before
anyone classifies it as an intentional change. The [existing operational
runbook](../launchd/runtime-cutover.md) remains in force. Until a writer
switch there is no live rollback step for B0 or B1. Stop using the tools
and retain the private evidence under the operator's retention policy.
