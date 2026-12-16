# December forecast release validation

_December 15, 2026 (Pacific time). This snapshot covers completed checks for
PRs #172–184. The full all-method comparison was still running._

The launcher stopped before starting work when its required log could not open.
Open Sun verification recovered and scored the exact intervals readers
received. The representative replay produced identical forecast values and
quantiles across the two revisions. [Changes under evaluation][changes]

## Controlled replay

The baseline was `d07479b`, the December 12 operational checkpoint was
`86b6d5a`, and the candidate was `bf1547e`. The baseline and candidate
used frozen station and provider inputs captured on December 16 between
02:35:12 and 02:35:24 UTC. The paired replay used dataset fingerprint
`206afc6c410d0971`, the same truth semantics, the same dependency lockfile,
and a two-thread Polars budget.

The expanding-window replay requested `equal_weight`,
`grounded_equal_weight`, `damped_grounded_equal_weight`, `pop_beta`, and
`emos` where applicable for hourly and daily forecasts. Hourly variables were
temperature, humidity, precipitation amount, and probability of precipitation.
Daily variables were the temperature extremes, precipitation amount, and
probability of precipitation. The minutely replay included every registered
nowcast method. See the [backtest options](../reference/cli.md#backtest).

| Product | Matched score rows | Unmatched rows | Point differences | Quantile differences |
| --- | ---: | ---: | ---: | ---: |
| Hourly | 4,620,795 | 0 | 0 | 0 |
| Daily | 117,045 | 0 | 0 | 0 |
| Minutely | 2,626,416 | 0 | 0 | 0 |
| Total | **7,364,256** | **0** | **0** | **0** |

The comparison matched rows on product, variable, method, truth semantics,
fold origin, issue time, valid time, and lead. Both revisions issued a ready
forecast for 03:01 UTC. All 1,168 point values and every quantile grid matched.
Both forecasts published to disposable Open Sun remotes, and the published
hourly and daily values and intervals matched exactly.

Both Python 3.13 and 3.14 passed 4,678 tests, with 22 skips each. Coverage was
94.51% and 94.36%, respectively.

## Launcher and publication fault checks

| Scenario | Baseline | December 12 checkpoint | Candidate |
| --- | --- | --- | --- |
| Available mount and log | Began work | Began work | Began work |
| Required mount missing | Exit 75 before work | Exit 75 before work | Exit 75 before work |
| Required log could not open | Began work and exited 0 | Exit 75 before work | Exit 75 before work |

A rejected push to the disposable Open Sun remote preserved the previous Git
ref, forecast bytes, and publication state. Retrying advanced the ref and
published 96 ordered hourly bands for temperature and humidity. Repeating the
successful request preserved the commit.

The morning-temperature evaluator returned exit 2 with a diagnostic when the
log contained zero successful pushes. The December 12 evaluator returned exit 0
and wrote an empty result for the same input. Given complete inputs, both
versions agreed on aggregate point metrics to displayed precision in the
30- and 60-day studies.

## Confirmed Open Sun intervals

The native importer verified all 712 logged commits against their Git blobs
for the 30 days ending December 16 at 02:35:24 UTC. The logs contained 711
ready publications and one degraded publication. Repeat imports found the
existing records. Cold, warm, and deliberately rebuilt verification indexes
produced byte-identical calibration reports. [Example verified Open Sun
publication][publication]

| Variable | Lead | Pairs | Local days | Inside the 90% band | Below | Above | Median width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Temperature | All | 10,457 | 10 | 79.4% | 20.2% | 0.3% | 9.35 °F |
| Temperature | 24–48 h | 2,416 | 10 | 69.8% | 30.2% | 0.0% | 9.20 °F |
| Temperature | 48–96 h | 5,840 | 10 | 77.4% | 22.3% | 0.2% | 9.36 °F |
| Humidity | All | 11,356 | 10 | 88.0% | 10.0% | 2.0% | 20.45 percentage points |
| Humidity | 24–48 h | 3,315 | 10 | 89.4% | 7.5% | 3.1% | 21.29 percentage points |
| Humidity | 48–96 h | 5,840 | 10 | 85.9% | 12.7% | 1.4% | 19.92 percentage points |

The 24–48 h temperature band had a 90% calendar-block confidence interval of
59.8%–84.7% for coverage. Most misses were below the lower bound. These figures
pool historical public releases. The latest release in the snapshot had one
scored local day, below the seven-day reporting threshold.
[Served interval calibration method](../methods/verification.md#served-interval-calibration)

## Qualification status

The completed evidence supports better launcher fault containment, verifiable
public intervals, and forecast parity in the representative replay. Full
live and synthetic score comparisons and any runtime improvement remain
pending. Publisher rehearsals used disposable Git remotes.

[changes]: https://github.com/hbmartin/grounded-weather-forecast/compare/d07479bed3145f7268f29f77de89f9e65c65...bf1547e5b4544d44466df3659333a3ef2945612f
[publication]: https://github.com/hbmartin/open-sun/commit/750e79458450a1125b287ada222b957e1aa7f9ca
