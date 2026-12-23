# Bibliography

The canonical reference list. [Theory §7](../theory.md#7-selected-reading) holds a
short orienting subset; everything is here, matched to the module that implements
it.

Three sections, kept deliberately separate:

1. **[Implemented](#1-implemented)** — papers whose method is in the codebase.
2. **[Declined](#2-declined)** — papers considered and *not* implemented, with the
   recorded reason. A reading list is not a claim of coverage, and knowing what a
   system chose not to do is often more informative than knowing what it did.
3. **[Operational analogues](#3-operational-analogues)** — institutional systems
   that informed the design but are not papers.

---

## 1. Implemented

### Forecast combination

| Reference | Implemented in |
|---|---|
| [Open-Meteo Forecast API parameter definitions](https://open-meteo.com/en/docs). Hourly rain and PoP describe the preceding hour; 15-minute precipitation is a preceding-interval sum. | `dataset/providers.py::align_hourly_rain`; synthetic matrix and ensemble-feature assembly; `serve/rainfall.py` — align rain to interval starts, conserve native quarter-hour amounts, and allocate only the remaining hourly fallback budget; a shared parsed timeline preserves containment boundaries across minute replacement. |
| Bates, J. M. & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly* 20(4), 451–468. | `blenders/combine.py::InverseErrorWeights` |
| Stock, J. H. & Watson, M. W. (2004). Combination forecasts of output growth in a seven-country data set. *Journal of Forecasting* 23(6), 405–430. | Framing — the combination puzzle; `equal_weight` as benchmark |
| Timmermann, A. (2006). Forecast combinations. *Handbook of Economic Forecasting* 1, 135–196. | Motivation for `inverse_*`; `invcov` is registered as its counterfactual |
| Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365–411. | `blenders/invcov.py::ledoit_wolf_covariance` |
| Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. & Liu, T.-Y. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems* 30. | `blenders/gbm.py` — `gbm`, `gbm_quantile`, `gbm_residual` |
| Sop Nkuiate, H., Evans, G., Ferro, C. A. T., Kwasniok, F., Bain, C. & Siegert, S. (2026). Value of adding AI weather model ensembles to a multi-model probabilistic blend. arXiv:2610.42130. | `blenders/ensemble_sources.py::EnsembleAugmentedGrounded` |

### Statistical post-processing

| Reference | Implemented in |
|---|---|
| Vannitsem, S. et al. (2021). Statistical postprocessing for weather forecasts: review, challenges, and avenues. *BAMS* 102(3), E681–E699. | Framing for the grounding stage |
| Cui, B., Toth, Z., Zhu, Y. & Hou, D. (2012). Bias correction for global ensemble forecast. *Weather and Forecasting* 27(2), 396–410. | `blenders/ewma_grounding.py` — the decaying-average update |
| Lang, M. N., Lerch, S., Mayr, G. J., Simon, T., Stauffer, R. & Zeileis, A. (2020). Remember the past: a comparison of time-adaptive training schemes for non-homogeneous regression. *Nonlinear Processes in Geophysics* 27, 23–34. | `blenders/ewma_grounding.py` — the 10- and 40-day daily-update memories |
| Gneiting, T., Raftery, A. E., Westveld, A. H. & Goldman, T. (2005). Calibrated probabilistic forecasting using ensemble model output statistics and minimum CRPS estimation. *MWR* 133(5), 1098–1118. | `blenders/emos.py::Emos` |
| Scheuerer, M. & Hamill, T. M. (2015). Statistical postprocessing of ensemble precipitation forecasts by fitting censored, shifted gamma distributions. *MWR* 143(11), 4578–4596. | `blenders/csgd.py::CsgdEmos` |
| Hamill, T. M. & Scheuerer, M. (2018). Probabilistic precipitation forecast postprocessing using quantile mapping and rank-weighted best-member dressing. *MWR* 146(12), 4079–4098. | `blenders/exceedance.py` — PoP as the ensemble's exceedance fraction, then calibrated |
| Reges, H. W., Doesken, N., Turner, J., Newman, N., Bergantino, A. & Schwalbe, Z. (2016). CoCoRaHS: The evolution and accomplishments of a volunteer rain gauge network. *BAMS* 97(10), 1831–1846. | `scripts/orographic_prior.py` — the gauge network behind the Crestline orographic prior |
| Henzi, A., Ziegel, J. F. & Gneiting, T. (2021). Isotonic distributional regression. *JRSS-B* 83(5), 963–993. | `blenders/idr.py` (incl. the subagging scheme) |
| Delle Monache, L. et al. (2011). Kalman filter and analog schemes to postprocess numerical weather predictions. *MWR* 139(11); and (2013) Probabilistic weather prediction with an analog ensemble. *MWR* 141(10). | `blenders/analog.py::AnalogEnsemble` |
| Schuhen, N., Thorarinsdottir, T. L. & Lenkoski, A. (2020). Rapid adjustment and post-processing of temperature forecast trajectories. | `blenders/raft.py::RaftGrounded` |
| Dabernig, M. & Atencia, A. (2024). Seamless multimodel postprocessing. | `blenders/seamless.py::SeamlessRegression` |
| Peduto, et al. (2026). Observation-driven correction of NWP for marine winds. *JGR: Machine Learning and Computation*, doi:10.1029/2025JH001174; arXiv:2512.03606. | `serve/surrogate.py` — a calibrated neighbour observation standing in for the station's issue-time reading ([ADR 0006](../adr/0006-neighbour-observations-are-features-not-truth.md)) |
| [ADR 0006: Neighbour observations are features, never truth](../adr/0006-neighbour-observations-are-features-not-truth.md) | `dataset/neighbor_obs.py::_frontier` — a report revision enters the issue-time feature history once both its receipt and observation time have passed. |
| Monhart, S. et al. (2018). Skill of subseasonal forecasts in Europe: effect of bias correction and downscaling using surface observations. | `blenders/damped.py::DampedBlend` |
| Meng, X. & Taylor, J. W. (2022). Comparing probabilistic forecasts of the daily minimum and maximum temperature. | `blenders/daily_heads.py::DailyMarginalEmos` |
| Schefzik, R. Ensemble copula coupling. | `blenders/daily_heads.py::DailyPathExtreme` (collapsed to the scalar extreme) |
| Alduchov, O. A. & Eskridge, R. E. (1996). Improved Magnus form approximation of saturation vapor pressure. *J. Applied Meteorology* 35(4), 601–609. | `units.py` — dew point constants |
| Stull, R. (2017). *Practical Meteorology: An Algebra-based Survey of Atmospheric Science*, [§9.0, sea-level pressure reduction](https://geo.libretexts.org/Bookshelves/Meteorology_and_Climate_Science/Practical_Meteorology_%28Stull%29/09%3A_Weather_Reports_and_Map_Analysis/9.00%3A_Sea-level_Pressure_Reduction). University of British Columbia. | `dataset/truth.py::_reduction_temperature` — averaging the station temperature to cancel its daily cycle. Stull averages the current reading and the one 12 h earlier; the trailing 24 h mean is this project's choice, measured in [truth and QC §2](truth-qc.md#2-the-aggregation-ladder) |
| CIMO Expert Team on Standardization (2012). *Pressure reduction formula*, [CIMO/ET-Stand-1/Doc. 10](https://old.wmo.int/extranet/pages/prog/www/IMOP/meetings/SI/ET-Stand-1/Doc-10_Pressure-red.pdf). World Meteorological Organization. | `units.py::sea_level_pressure_hpa`, `sea_level_pressure_expr` — the constant-lapse form at 0.0065 K/m. The paper surveys national methods and notes that WMO had recommended one only for low-level stations |
| Teutschbein, C. & Seibert, J. (2012). Bias correction of regional climate model simulations for hydrological climate-change impact studies: review and evaluation of different methods. *Journal of Hydrology* 456–457, 12–29. | `blenders/grounding.py::fit_ratio` (linear scaling of precipitation: a multiplicative correction that keeps dry days dry) |

### Probability calibration

| Reference | Implemented in |
|---|---|
| [National Weather Service: forecast terms](https://www.weather.gov/ppg/forecast_terms). Measurable precipitation is at least 0.01 inch over the forecast period. | `dataset/truth.py`; `serve/rainfall.py` uses the configured 0.254 mm threshold for observed daily occurrence. The five-day evidence guard, containment reconciliation, and causal attribution-loss reporting (finite emitted values and fitted blends in `serve/predict.py`) are project operational rules, not an NWS calibration method. Unavailable promoted fits are diagnosed by product/variable/semantics and observed training cause in `serve/diagnostics.py`, separately from rainfall loss; pending truth and later-issued rows receive distinct causal diagnoses; polling helps only as issuance advances. Null points omit uncertainty maps. QC freshness (`reports/truth_qc.py`, shared 2,880-minute threshold) is an operational panel/alert policy and does not change drift tests or quarantine. |
| Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. | `blenders/pop_calibration.py` — `pop_platt` |
| Kull, M., Silva Filho, T. & Flach, P. (2017). Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers. *AISTATS*. | `blenders/pop_calibration.py` — `pop_beta` |
| Gupta, C. & Ramdas, A. Calibeating / online calibration. | `pop_platt` framing |

### Online learning

| Reference | Implemented in |
|---|---|
| Vovk, V.; Littlestone, N. & Warmuth, M. K. (1994). The weighted majority algorithm. | `blenders/experts.py` — `ewa` |
| Wintenberger, O. (2017). Optimal learning with Bernstein online aggregation. *Machine Learning* 106, 119–141. | `blenders/experts.py` — `boa` |
| Herbster, M. & Warmuth, M. K. (1998). Tracking the best expert. *Machine Learning* 32, 151–178. | `blenders/experts.py::_step` — fixed share |
| Blum, A. Empirical support for Winnow and weighted-majority; the sleeping-experts reduction. | `blenders/experts.py` — awake-set handling |

### Uncertainty quantification

| Reference | Implemented in |
|---|---|
| Angelopoulos, A., Candès, E. & Tibshirani, R. (2023). Conformal PID control for time series prediction. *NeurIPS*. | `blenders/conformal.py::_CellState.update` / `effective_radius` |
| Chernozhukov, V., Wüthrich, K. & Zhu, Y. (2021). Distributional conformal prediction. *PNAS* 118(48). | `blenders/idr.py::dcp_adjusted_levels`, `IdrBucketDcp` |
| Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. *ICML*. | `reports/recalibration.py::fit_pit_levels`. The offline A/B chooses an evaluation with `newest_evaluation`. |
| Romano, Y., Patterson, E. & Candès, E. (2019). Conformalized quantile regression. *NeurIPS*. | `reports/recalibration.py::fit_cqr_margins` — **a variant**. `serve/recalibration.py` pools compatible grids and disables recalibration for the product on I/O or Polars errors during collection, preparation, or fitting, and on `ValueError` during collection. See [calibration §6](calibration.md#6-post-hoc-quantile-recalibration). |

### Verification, testing, and selection

| Reference | Implemented in |
|---|---|
| Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477), 359–378. | `metrics/probabilistic.py`; `dashboard/score_summary.py::pit_values` summarizes the largest usable group of identical decoded level vectors. See [calibration §6](calibration.md#6-post-hoc-quantile-recalibration). `metrics/selection_loss.py` uses it as the strictly proper selection loss for probabilities. |
| Gneiting, T., Balabdaoui, F. & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *JRSS-B* 69(2), 243–268. | `reports/verification.py::interval_metrics` (served-band coverage, one-sided misses, width); `reports/served_intervals.py` |
| Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy. *JBES* 13(3), 253–263. | `metrics/dm.py::diebold_mariano` |
| Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708. | `metrics/dm.py::_bartlett_hac_variance`; the per-product lag floor in `reports/leaderboard.py::_DM_LAG_FLOOR` |
| Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1), 1–3. | `metrics/selection_loss.py` (squared-error selection loss for PoP); `metrics/probabilistic.py` |
| Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *IJF* 13(2), 281–291. | `metrics/dm.py::_hln_factor` |
| Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *IJF* 16(4), 437–450. | `backtest/splits.py`; planner/producer outcome diagnostics in `backtest/outcomes.py`, `backtest/engine.py`, and `backtest/minutely.py` preserve this protocol. Observation-read snapshot clocks, eligible-slice pending classification, compatible approval retention in `serve/selection.py`, and typed evaluation/promotion failure aggregation are operational policies; scientific fold plans and promotion constants are unchanged. |
| Hansen, P. R., Lunde, A. & Nason, J. M. (2011). The model confidence set. *Econometrica* 79(2), 453–497. | `reports/mcs.py::model_confidence_set`. `reports/mcs.py::separated_from_references` applies it to the candidate and one reference at a time, and `reports/leaderboard.py::_mcs_gate` gates on it. `_pooled_daily_gate` applies the gate to pooled point losses when the fine bucket lacks enough evidence. `_slice_choice` preserves the fine-bucket verdict when the pool still lacks a reference. See [model selection §5](model-selection.md#5-promotion-gates). |
| Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. *Technometrics* 24(4), 295–300. | `reports/mcs.py::separated_from_references` — the intersection-union argument for testing every reference at the full level |
| Künsch, H. R. (1989); Politis, D. N. & Romano, J. P. (1992). Moving/circular block bootstrap. | `reports/mcs.py::_block_indices`; `scripts/temperature_shadow.py::interval` and `metrics/resampling.py::calendar_block_interval` use random-start calendar circular blocks, with missing dates retained. |
| Ville, J. (1939). *Étude critique de la notion de collectif.* | `reports/eprocess.py`; `leaderboard._seq_gate`; `product_eprocess_store` centralizes read-only loading while callers retain rule policy. |
| Waudby-Smith, I. & Ramdas, A. Estimating means of bounded random variables by betting. *JRSS-B*. | `reports/eprocess.py::EProcessStore.update_pair`, `EProcessStore.preview_pair`. The Lab uses the same betting rule in [checkpoints and scoped elections](model-selection.md#lab-checkpoints-and-scoped-elections). |
| Cutkosky, A. & Orabona, F. — online Newton step lineage for the bet sizing. | `reports/eprocess.py` — `_ONS_RATE` |
| Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B* 57(1), 289–300. | `reports/leaderboard.py::_benjamini_hochberg` |
| Wang, R. & Ramdas, A. (2022). False discovery rate control with e-values. *JRSS-B* ([arXiv:2009.02824](https://arxiv.org/abs/2009.02824)). | `reports/leaderboard.py::ebh_adjusted` |
| Andrews, I., Kitagawa, T. & McCloskey, A. (2024). Inference on winners. *QJE* 139(1). | `reports/winner_curse.py` — the hybrid estimator |
| Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap.* | `reports/winner_curse.py::_slice_correction` and `scripts/evaluate_morning_temperature.py::_metrics` (paired morning MAE differences) |
| Fang, Z. & Santos, A. — first-order validity of the bootstrap at directional-differentiability failures. | `reports/winner_curse.py` — cited as the near-tie caveat |
| Sequential model confidence sets ([arXiv:2404.18678](https://arxiv.org/abs/2404.18678)). | `reports/eprocess.py` framing |
| Anytime-valid inference read at fixed calendar times ([arXiv:2502.08539](https://arxiv.org/abs/2502.08539)). | `reports/leaderboard.py::ebh_adjusted` |
| Météo-France expert aggregation ([arXiv:2506.15217](https://arxiv.org/pdf/2506.15217)). | Closest published analogue to the expert layer |

Shadow optimization uses the [SciPy SLSQP implementation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)
(Kraft, 1988, DFVLR-FB 88-28), in `scripts/shadow_candidate_v1.py::fit_simplex`.
The predeclared twelve-comparison interval adjustment follows the
[Bonferroni inequality](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm),
in `scripts/temperature_shadow.py::interval`; it does not turn approximate
bootstrap intervals into exact finite-sample coverage. Calendar blocks follow
the moving/circular-block references above. All tuning constants remain local
experimental choices. V3 evidence/runtime sealing uses the Python annotation,
aware-time and filesystem references in the operational analogues section; it adds operational
consistency checks, not a new statistical estimator.

### Homogenization and station QC

| Reference | Implemented in |
|---|---|
| Alexandersson, H. (1986). A homogeneity test applied to precipitation data. *J. Climatology* 6(6), 661–675. | `dataset/drift_stats.py::snht` |
| Khaliq, M. N. & Ouarda, T. B. M. J. (2007). On the critical values of the standard normal homogeneity test. *Int. J. Climatology* 27(5), 681–687. | `drift_stats._SNHT_CRITICAL_95` — scale check at $n = 30$ |
| Pettitt, A. N. (1979). A non-parametric approach to the change-point problem. *Applied Statistics* 28(2), 126–135. | `dataset/drift_stats.py::pettitt` |
| Craddock, J. M. (1979). Methods of comparing annual rainfall records for climatic purposes. *Weather* 34, 332–346. | `dataset/drift_stats.py::craddock_cusum` |
| Menne, M. J. & Williams, C. N. (2009). Homogenization of temperature series via pairwise comparisons. *J. Climate* 22(7), 1700–1717. | `dataset/drift_stats.py::attribute_break` |
| Page, E. S. (1954); Hinkley, D. V. (1971). Cumulative-sum change detection. | `reports/drift.py::page_hinkley` |
| Hinkley, D. V. (1970). Inference about the change-point in a sequence of random variables. *Biometrika* 57(1), 1–17. | `reports/drift.py::_change_point` — event start for peer evidence |
| Hampel, F. R., Ronchetti, E. M., Rousseeuw, P. J. & Stahel, W. A. (1986). *Robust Statistics: The Approach Based on Influence Functions*. Wiley. | `reports/drift.py::_left_usual_level` — the median's standard error, $\sqrt{\pi/2}$ times the mean's at the normal |
| Nakamura, R. & Mahrt, L. (2005). Air temperature measurement errors in naturally ventilated radiation shields. *JAOT* 22(7), 1046–1058. | `dataset/truth_qc.py::solar_load`, `fit_shield_error` |
| NOAA GMD solar position algorithm. | `solar.py` |

---

## 2. Declined

Papers considered and deliberately not implemented. The reason matters as much as
the decision.

| Reference | Why not |
|---|---|
| Raftery, A. E., Gneiting, T., Balabdaoui, F. & Polakowski, M. (2005). Using Bayesian model averaging to calibrate forecast ensembles. *MWR* 133(5). | Adjacent and reasonable; no BMA blender exists. EMOS and IDR occupy the same niche with less machinery. Not ruled out — simply not built. |
| Athanasopoulos, G., Hyndman, R. J., Kourentzes, N. & Petropoulos, F. (2017). Forecasting with temporal hierarchies. *EJOR* 262(1); Wickramasuriya, S. L., Athanasopoulos, G. & Hyndman, R. J. (2019). Optimal forecast reconciliation (MinT). *JASA* 114(526). | Reconciliation constrains **linear** aggregates. The daily targets here are max, min, max gust, max PoP — nonlinear, with no summing matrix, outside MinT by construction. Nonlinearly-constrained reconciliation exists as a 2025 preprint, carries no error-reduction guarantee, and max/min kinks are its worst case. |
| Denton, F. T. (1971); Chow, G. C. & Lin, A. (1971). Temporal disaggregation. | A coarse forecast contains no fine-scale shape information; disaggregation can only impose an assumed shape. The live observation *does* carry minute-scale information, and that is what anchoring uses. [ADR 0002](../adr/0002-anchored-nowcast-instead-of-temporal-disaggregation.md). |
| Kalman, R. E. (1960), and state-space post-processing generally. | Anchoring extracts the useful "correct toward the observation" step without the covariance tuning, and — decisively — without losing the ability to A/B test the pieces separately. |
| Kochendorfer, J. et al. (2018). WMO-SPICE gauge catch efficiency transfer functions. *HESS* 22(2). | Coefficients require careful transcription and the archive has essentially no precipitation to validate against. Deferred, not rejected. |
| Prewhitening for autocorrelated change-point series. | Rejected in favour of a persistence guard: drifts persist, regimes revert. Prewhitening would also remove part of the slow trend a failing sensor produces — the signal. |

---

## 3. Operational analogues

Institutional systems cited in the source as design references. These are not
papers and are kept separate so the bibliography above stays a literature claim.

| System | Informs |
|---|---|
| [Python zoneinfo](https://docs.python.org/3/library/zoneinfo.html) and [SQLite in-memory deserialization](https://www.sqlite.org/c3ref/deserialize.html) | `daily_read.py` — offset-aware UTC arithmetic with IANA local labels, query-only memory snapshots of validated rollback-mode sources, and explicit partial evidence; WAL/journal dependencies are refused. This is a reporting policy, not a new statistical method; see [daily read contract](daily-report.md). |
| [Polars categorical data guide](https://docs.pola.rs/user-guide/expressions/categorical-data-and-enums/) and [PyArrow ParquetWriter](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetWriter.html) | `backtest/scores.py` — compact score batches, 65,536-row groups, Zstandard level 3 and compatible Parquet encoding. Private lease/per-candidate recovery bookkeeping, structured partial-progress exceptions and phase-specific cleanup diagnostics live in `backtest/score_storage.py`, `storage.py`, `reports/operations.py::prune_scores_files` and `cli.py` (see [bounded score persistence](verification.md#bounded-score-persistence)). Pruning finishes retention then reports release failure with exit 1; process transport preserves original exception metadata in `.cause`. These operational changes introduce no statistical method. |
| [Filelock 3.31 Unix release implementation](https://github.com/tox-dev/filelock/blob/3.31.0/src/filelock/_unix.py), [Python fork callbacks](https://docs.python.org/3/library/os.html#os.register_at_fork) and [exception chaining](https://docs.python.org/3/library/exceptions.html#exception-context) | `backtest/score_storage.py` — process/device/inode failure markers protected by a mutex, reset after fork; traceback-free diagnostic snapshots prevent retained results from extending lock lifetime. Failed unlock can retain OS ownership, so later coordination fails immediately. Already committed publications remain successful with warnings. `serve/approvals.py`, `serve/selection.py` and `serve/evidence.py` separately serialize changed approval events after immutable content publication and retain attributed slice cutoffs; sequence defines supersession while timestamps constrain historical visibility. Gate measurements are separate bounded telemetry, and retained legacy evidence references do not authorize serving. These are operational provenance policies, documented in [ADR 0005](../adr/0005-promoted-model-releases-are-the-serving-boundary.md), with no new statistical method. |
| [Python aware/naive datetime rules](https://docs.python.org/3/library/datetime.html#determining-if-an-object-is-aware-or-naive), [JSON Lines](https://jsonlines.org/), [Python hard-link publication](https://docs.python.org/3/library/os.html#os.link), and [filesystem synchronization](https://docs.python.org/3/library/os.html#os.fsync) | `clocks.py`, `run_health.py`, `health_policy.py`, `retention_status.py`, `retention_audit.py`, `artifact_labels.py`, and `verification_text.py` — require a defined UTC offset, preserve uncertainty in run chronology, and publish synchronized full-path audits independently of bounded safe public samples. Structured allowlisted explanations, shared normalized samples, operation/cause separation, and typed informational cleanup avoid using raw exception text as public prose; unconfirmed linked audits retain separate references through catchable failures, and bounded cleanup preserves global abort summaries while isolating file-local errors. Canonical immutable issues prevent repeated evidence normalization; operation checkpoints distinguish unavailable from unconfirmed publication, and exact completed unlink counts preserve partial cleanup outcomes. Canonical cleanup entries keep each diagnostic’s operation/cause attached, nullable execution state avoids inventing legacy success, and verified-eligible preview counts remain separate from completed deletions. The 20-sample limit, 90-day/reference audit and coordinated staging retention, dry-run/execution separation, and last-ledger-row tie policy are project operational choices described in [verification](verification.md#published-score-protection-verification), not statistical methods. |
| [Python atomic replacement](https://docs.python.org/3/library/os.html#os.replace) and [hard links](https://docs.python.org/3/library/os.html#os.link) | `dataset/file_swap.py::FileSwap` publishes the synthetic matrices and their manifest all together or not at all. A placeholder manifest that vouches for no file goes in first, each replaced file keeps a hard-linked copy of its previous bytes until its outcome is known, and a failure rolls back under the same lock: a second copy of the placeholder first, since the committing rename may already have happened, then the files, and the manifest only once every file is back. If the placeholder cannot go back, the rollback touches nothing and identifies the manifest in place by device and inode, which a rename keeps, so it reports the state readers see. Each put-back counts by the file then in place, since a rename or removal can report a failure after taking effect, against the identity its copy had when linked; the previous manifest, put back last, is looked at again when that fails, and if it still cannot be identified the failure says readers see the previous files or a refusal. Only regular files are replaced: every entry is checked with `lstat` before its copy is linked, since `os.link` follows a symbolic link on some platforms, and anything else, a dangling symbolic link included, stops the swap with nothing replaced. A copy whose presence cannot be checked is kept and reported as one that may remain. The manifest in place is read before any replacement, without blocking on it (`dataset/matrix.py::is_placeholder` through `storage.py::read_regular_bytes`), and bytes that do not decode as JSON are no placeholder. Restoring the placeholder of an earlier publication that never committed is reported as a refusal, not a restored generation. An ordinary lock-release error never replaces the swap's own failure and becomes a note on it; an interruption while releasing takes precedence over an ordinary failure, which becomes a note on the interruption. `dataset/evaluation_snapshot.py::evaluation_snapshot` refuses the placeholder. An operational consistency policy, not a statistical method. |
| [Python context variables](https://docs.python.org/3/library/contextvars.html), [dataclass replacement](https://docs.python.org/3/library/dataclasses.html#dataclasses.replace), [runtime annotation introspection](https://docs.python.org/3/library/typing.html#typing.get_type_hints), and [Polars duplicate removal](https://docs.pola.rs/api/python/stable/reference/dataframe/api/polars.DataFrame.unique.html) | `status.py`, `retention_status.py`, `retention_audit.py`, `run_health.py`, `reports/operations.py`, and `cli.py` — scoped typed progress preserves completed protection checks through exceptions; literal raw evidence and explicit typed legacy ingestion prevent prefix loss, and bound cleanup records preserve source/check consistency across copies. Stable progress identity makes later verification and cleanup batches replace their own prior snapshots without erasing independent checks or duplicate occurrences. A shared resolver and non-raising boundary assessment support progress-only legacy rows and conditional identity compression; independent malformed-group quarantine, strictly later clear recovery, independently assessed apply recovery, protected core-row fallback and order-preserving summary replacement preserve trustworthy checks, journal rows and duplicate samples. Replacement ownership is separate from payload validity; known cleanup damage stays outside verification quarantine. Exact historical fallback markers and count-guided detail-only sample recovery preserve old wire formats; unknown total/omitted counts stay unavailable. Cached annotation-driven primitive validation and contained outcome-hint failures preserve the recorder boundary. Raw legacy clock grouping and nullable count-knowledge metadata preserve verdict-only compatibility; safe untrusted-delivery deduplication does not hash raw values or compare bounded previews; recorded failure roles preserve abort provenance and reject inconsistent completed copies. Compact failure replacement, unique order-preserving sparse associations and nullable aligned evidence are compatibility policies; per-path diagnostics and separate attempt/check views implement [published-score protection verification](verification.md#published-score-protection-verification). `reports/verification.py`, `reports/evidence.py`, and `daily_read.py` record scored-issue recency, validate run chronology, and reduce realized clock windows before deduplication; duplicate-heavy backtests deduplicate before window reductions. These are operational evidence policies, not new statistical methods; [daily reporting](daily-report.md) specifies tie precedence and legacy null clocks. |
| [Python runtime annotations](https://docs.python.org/3/library/typing.html#typing.get_type_hints), [class identity](https://docs.python.org/3/library/functions.html#type), and [exception handling](https://docs.python.org/3/reference/compound_stmts.html#the-try-statement) | `diagnostic_values.py`, `status.py::CommandOutcome.normalize`, `cli.py`, and `cleanup_status.py` — actual primitive classes and cached concrete schemas avoid spoofed type assumptions; invalid authoritative exits fail closed, while optional field damage retains base evidence and core journal rows. Explicit invocation exception capture avoids ambient caller errors. Independent cleanup evidence assessment and strictly later summary recovery are operational presentation policies, separate from verification and execution recovery; see [protection verification](verification.md#published-score-protection-verification). No statistical method changes. |
| **NOAA National Blend of Models (NBM)** | The whole architecture: bias-correct, weight by lead time, anchor to observations at short lead. `blenders/combine.py`, `cluster.py`, `ewma_grounding.py` |
| **NCEP decaying-average bias correction** (operational since 2006) | `blenders/ewma_grounding.py` |
| **LAMP** (Localized Aviation MOS Program) | `blenders/anchoring.py` |
| **INCA** persist-then-ramp nowcasting | `blenders/anchoring.py` |
| **SAMOS** (standardized anomaly MOS) | `blenders/harmonic_grounding.py` |
| **EasyUQ / EUPPBench** | `blenders/idr.py` |
| **CrowdQC+** (m4 module) | `dataset/neighbors.py` |
| **PRISM** elevation-layer logic | `dataset/neighbors.py` |
| **MADIS / GHCN / ECMWF station blacklisting** | `dataset/truth_qc.py`; `dataset/matrix.py::read_station_truth` applies the quarantine to every matrix a build labels, synthetic ones included |
| **ForecastAdvisor / ForecastWatch** | The consumer analogue this system strictly dominates for one location — it scores per hour, to 10 days, with proper scoring rules, against your actual backyard. |
| [Backtest quality history](verification.md#backtest-quality-history) and [approved model releases](../adr/0005-promoted-model-releases-are-the-serving-boundary.md) | `reports/evidence.py::record_quality`, `_with_unscored_quality_rows`, `_complete_quality_overflow`, `_legacy_quality_slices`, `_repair_quality_semantics`, and `quality_delta_line` retain live score attempts, repair counts and recent metrics on proven replay, and report verified MAE. `backtest/scores.py::with_default_score_semantics` supplies the legacy instantaneous default. `dashboard/zones/quality_history.py::_backtest_trend_points`, `_trend_evaluation_windows`, `_mark_missing_buckets`, `_backtest_worsening`, and `_backtest_trend_panel` track comparable MAE and confirm bucket changes. `_latest_quality_evaluations`, `_quality_evaluation_points`, `_recent_coverage_points`, and `_recent_coverage_panel` assess fresh coverage by product, variable, and method. `_coverage_attempts`, `_coverage_evaluations`, and `_replay_coverage_attempts` replay evaluation history. `_inferred_coverage_gaps` bounds chart gaps. `_record_coverage_attempt` limits the age of default interval evidence to 30 days. `_current_coverage_notices` selects one active notice per series. `_unattributed_coverage_failure` checks recent interval evidence and active notices for the failed evaluation. `_interval_override_notes` reports absent override identities and identities seen only in undated live attempts. `_coverage_gap_dates`, `_coverage_intro`, and `_coverage_chart` prioritize current issues and suppress repeated failure text while preserving chart breaks. `_stale_dates` bounds stale notes to the chart dates. `_recent_quality_window` reduces the chart to one point per series and date, and `_top_quality_series` prioritizes current issues. `dashboard/charts.py::line_chart` with `_line_data` distinguishes incomplete dates from ordinary gaps, marks a single finite value, and keeps the reference tick the same length on hover. `reports/approval_report.py::approved_board_scores` applies the project’s [approved-method gap policy](model-selection.md#5-promotion-gates) to the compatible approval on the same live board. |
| **[Polars StringView storage](https://pola.rs/posts/polars-string-type/)** | Column projection and shared-payload memory behavior in `backtest/scores.py`, `serve/score_scan.py`, `dashboard/score_summary.py`, `reports/leaderboard.py`, and `reports/mcs.py`; report/dashboard share completed summaries and release full frames before the next file. An implementation reference rather than a statistical accuracy claim. |

The daily read contract uses SQLite's documented
[in-memory deserialization](https://www.sqlite.org/c3ref/deserialize.html) for
validated rollback snapshots and refuses WAL/journal dependencies. It does not use
immutable live reads or write sidecars/private disk snapshots. See
[daily reporting](daily-report.md) for evidence compatibility and isolation policy.

The [served-quality comparisons](verification.md#8-self-verification) in
`reports/served_comparison.py` and `reports/evidence.py` use a shared UTC
report cutoff, immutable release references, and separately attributed
backtest metadata. Comparisons pause per product when a live score input fails.
Released comparisons resolve the dataset from the selection, its recorded
evaluation, or the release, in that order. The [release provenance contract](../adr/0005-promoted-model-releases-are-the-serving-boundary.md)
and [Python aware datetime rules](https://docs.python.org/3/library/datetime.html#determining-if-an-object-is-aware-or-naive)
underlie these operational policies.

The shadow evidence helpers implement operational consistency policies: atomic
enrollment publication, process-owned publication guards, schema validation before
sealing, and reuse of declared byte snapshots in validation and reconstruction.
The [FileLock native/soft locking distinction](https://py-filelock.readthedocs.io/en/3.31.0/)
and [Python exception notes](https://docs.python.org/3/library/exceptions.html#BaseException.add_note)
underlie `scripts/shadow_evidence.py` native-only guards and preservation of
primary failures. `PreparedInputs` in `scripts/temperature_shadow.py` reuses
validated matrix projections without changing the fixed candidate mathematics.
`VerifiedEvidence` reuses validated publication/seal projections within one
snapshot. The [Python subprocess process-group and descriptor contracts](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen),
[signal handlers](https://docs.python.org/3.13/library/signal.html), and
[Apple launchd process-group cleanup policy](https://github.com/apple-oss-distributions/launchd/blob/d448a1c8f70a61202f8705f94337f686b87c30c4/man/launchd.plist.5)
underlie `docs/launchd/shadow_supervisor.py`: a wrapper-only liveness pipe,
independent worker group and bounded graceful/forced shutdown. These are
operational ownership mechanisms, not statistical methods.
The [Python `waitid` and `WNOWAIT` contracts](https://docs.python.org/3.13/library/os.html#os.waitid)
support retaining child identity until acknowledged cleanup; the
[standard-library threading primitives](https://docs.python.org/3.13/library/threading.html)
support independently draining supervision status. Internal protocol 5 uses a
guardian outside its reserved worker group, a blocked launcher, and explicit
pre-fork authorization and admission/release acknowledgments. Bounded shared
framing and per-producer diagnostic quotas preserve lifecycle events. Structured
OS error fields reconstruct errno/path once, and closed-reader exec diagnostics
retain the native launcher `_exit` boundary. The [POSIX process-group operations](https://docs.python.org/3.13/library/os.html#os.setpgid)
and [`Popen` signal restoration](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen)
map to `bootstrap`, `Guardian`, `OwnedLauncher`, `GroupShutdown`, and
`execute_admitted` in the same supervisor helper. Normal shutdown belongs to the
supervisor; guardian fallback requires liveness EOF and has one independent
three-second force-only rescue budget, with the final second reserved for reaping.
The rescue never renews normal TERM grace or its own deadline. The guardian reports and reaps the launcher before cleanup release, so its
own retained identity cannot make an empty worker group appear alive. Incremental
frames, selector reuse and deferred output decoding are operational mechanisms.
These references
describe implementation mechanisms, not an authentication or forecast-skill claim.
`status.py::CommandOutcome.from_subprocess` interprets negative child signals;
generic internal outcome normalization rejects negative exits. These changes add
no statistical method or empirical skill claim.

The [inactive temperature shadow](shadow-temperature.md) includes a self-contained
fixed experiment definition, implemented in `scripts/shadow_candidate_v1.py` and
`scripts/temperature_shadow.py`. Its calendar half-life, shrinkage, optimization
penalty and review margins are local experimental choices. The module records
the original fixed implementation digest; it registers no production method and
makes no claim of measured production skill.
