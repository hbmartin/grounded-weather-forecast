# Neighbour observations are features, never truth

## Status

Accepted (2026-11-30). The serving stand-in ships disabled.

## Context

The station's receiver hung from 2026-10-31 to 2026-11-30. With no station
reading, every `obs__` feature was null. Anchoring went inert, the promoted
`persistence` slices served null, and short-lead skill fell to the providers'.
Three nearby reporters (CWOP E9934 1.1 km away at 1615 m, CWOP F0025, RAWS HHPC1)
kept reporting through api.weather.gov the whole time. The API keeps only about
seven days, so their history has to be collected forward.

Two invariants constrain what can be done with them. Truth is never imputed:
every score and every promotion is judged against the station alone. And
`obs__` is the station's issue-time reading, which anchoring, persistence and
several fitted methods assume.

## Decision

1. **A forward-only store** (`ingest-neighbors`, `data/neighbor_obs_v2.parquet`)
   keeps report revisions with the receipt time of each page. Fields that
   arrive on a later poll appear from that receipt forward once their
   observation timestamp is reached. A later page failure preserves earlier
   pages and their receipt times. The original store remains a legacy archive
   because its poll-start clocks cannot establish page receipt.
2. **Features, not observations.** Every configured station contributes
   `nbr__{station}__{variable}` and `nbr__{station}__age_min` columns to the
   hourly matrix, even when it has no data, so the feature signature does not
   change when a neighbour goes quiet. They never fill `obs__` in any
   persisted matrix and never become truth.
3. **An optional serve-time stand-in** (`[neighbors].serve_surrogate`, off by
   default). When the station has no usable reading at all, serving fills the
   predict rows' `obs__` from the most consistent fresh neighbour, corrected by
   the station-minus-neighbour offset learned where both reported. The fill
   exists only in the copy handed to the hourly and minutely products:
   - the shadow capture and the training rows keep the station's nulls;
   - the document says so in `observation_source` (`"neighbor:E9934"`) while
     `observation_at` stays `null`;
   - the history rows carry the label. A separate issue index preserves the
     exclusion across rollback writes. Live-gate verification uses the index
     and the archived document to establish provenance. Archive lookup
     compares issue instants in UTC, accepts equivalent legacy timestamp
     spellings, and excludes conflicting documents.

## Consequences

- Outages no longer have to null the short-lead products, once the stand-in is
  enabled. Until then the features still let `gbm` and later methods learn
  from neighbours, without any change to serving.
- Enabling the flag changes `repr(config)`, which invalidates releases like any
  config change. Turn it on together with another deploy, and only after
  `scripts/evaluate_surrogate.py` shows a 0–6 h gain on two to three weeks of
  overlap.
- A stand-in that is wrong in a way the calibration cannot see, such as a
  neighbour on the other side of an inversion, biases the anchored products
  for the outage's duration. The MAD-based choice and the label make that
  visible, but do not prevent it.

## Alternatives rejected

- **Filling `obs__` in the matrix.** Training would learn from substituted
  readings and the backtest would score a different system from the one
  serving runs when the station is up.
- **Using neighbours as truth during outages.** That breaks the invariant that
  every score is against the station, and an offset error would propagate into
  promotion.
