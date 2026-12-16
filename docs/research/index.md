# Research notes

Dated working memos, kept as written. They record what was measured and what was
being considered **at the time**, and they are deliberately not revised as the
system changes.

!!! warning "These are snapshots, not maintained pages"
    A claim in a memo was true when its author wrote it. Where a memo and the rest
    of the documentation disagree, **the documentation is current and the memo is
    history**. For the state of the system today, see
    [Methods](../methods/index.md) and [Limitations](../limitations.md).

    Several of these memos propose work that has since shipped, and several
    propose work that was subsequently declined — see
    [Bibliography §2](../methods/bibliography.md#2-declined).

| Memo | Date | What it is |
|---|---|---|
| [Evaluation review](evaluation-2026-07-26.md) | 2026-07-26 | Measured-state review: what the first live week actually showed, code status against the July roadmap, a methods-literature survey mapped to measured gaps, and a sequenced recommendation. Its central finding — *the binding constraint is operational, not methodological* — still holds. |
| [Improvement methods](improvement-methods-2026-07.md) | 2026-07 | Literature-driven improvement plan: adaptive diurnal bias correction (EWMA hour-of-day, Kalman, SAMOS) and fixing data starvation (Ensemble API, NBM, sub-24h backfill, neighbour truth, radar minutely precipitation). Much of the first half has shipped — see [Grounding](../methods/grounding.md). |
| [Week 2 provider diagnostic](week2-provider-diagnostic-2026-08-04.md) | 2026-08-04 | Data-driven diagnostic: horizon census, `temp_c` and `humidity_pct` error by lead bin, findings and the actions taken. |
| [Selection memory benchmark](selection-memory-2026-10-07.md) | 2026-10-07 | Fresh-process selection measurements against PR #46's original implementation, with fixture sizes, RSS spread, and runtime. |
| [Score-reader benchmark](score-readers-2026-10-10.md) | 2026-10-10 | Final source against reviewed head `6a4933f`: both selection fixtures, populated dashboard and full report, three decoder policies, immutable inputs, raw samples, and payload checks. |
| [Score fallback and report reuse](score-readers-2026-10-11.md) | 2026-10-11 | Correctness and report-summary reuse against `4019cc6`: 24 → 12 full load calls under `mcs`, equivalent report tables/charts, local calibration warnings, and retained final-wealth readback under `seq_mcs`. |
| [Fitting diagnostics benchmark](fit-diagnostics-2026-10-12.md) | 2026-10-12 | Isolated diagnostic collection and real fitting against merged PR #54: three fresh processes, shared thread settings, equivalent point/method/release/quantile outputs, and no diagnostic scans on successful fits. |
| [Verified fitting diagnostics benchmark](fit-diagnostics-2026-10-13.md) | 2026-10-13 | Repeats the original comparison with verified module origins before timing, three fresh processes per workload/size/variant, equivalent forecast payloads, and current promoted-failure retention. |
| [Orographic precipitation prior](orographic-prior-2026-11-30.md) | 2026-11-30 | Four years of a Crestline CoCoRaHS gauge against Open-Meteo historical forecasts at the gauge: a 1.24 ratio of totals (90% CI 1.16–1.34), the prior behind `orographic_equal_weight`. |
| [Comprehensive project review](comprehensive-review-2026-12-15.md) | 2026-12-15 | End-to-end technical audit of live data, reports, models, statistical gates, uncertainty quantification, data/QC pipelines, and operational architecture, with a prioritized four-phase roadmap. |
| [Review assessment](review-assessment-2026-12-16.md) | 2026-12-16 | Claim-by-claim check of the comprehensive review against code and live data: what reproduces, which mechanisms and remedies are wrong, what it missed, and the 18 resulting actions. |
| [Cross-cutting summary](summary.md) | — | Synthesis across the three: trade-offs between method families, pushback specific to this project, and what to decide up front. |
