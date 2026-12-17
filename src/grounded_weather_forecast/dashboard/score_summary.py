"""Small dashboard score summaries; full frames live only during collection."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import polars as pl

from grounded_weather_forecast.config import Config
from grounded_weather_forecast.metrics.probabilistic import (
    pit_from_quantiles,
    reliability_bins,
)
from grounded_weather_forecast.reports.eprocess import (
    EProcessStore,
    evidence_matches,
    product_eprocess_store,
)
from grounded_weather_forecast.reports.leaderboard import (
    leaderboard,
    slice_winners,
    union_references,
)
from grounded_weather_forecast.reports.score_quantiles import (
    InvalidScoreQuantilesError,
    decode_score_grid,
    decode_score_levels,
)
from grounded_weather_forecast.reports.winner_curse import winner_curse_adjusted


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    source_kinds: frozenset[str]
    fold_origins: frozenset[object]
    board: pl.DataFrame | None = None
    winners: pl.DataFrame | None = None
    pit_counts: tuple[int, ...] = ()
    pit_rows: int = 0
    reliability: tuple[tuple[float, float, int], ...] = ()
    unusable: bool = False
    pit_unusable: bool = False
    reliability_unusable: bool = False


def _eprocess_store(
    config: Config, stem: str, cache: dict[str, EProcessStore], scores: pl.DataFrame
) -> EProcessStore | None:
    """Read-only wealth for the seq_mcs rule; ``report`` is the only writer.

    One store per product is shared across that product's boards, as in
    ``report``. A board scored under another evidence identity (an obsolete
    file kept beside the current one) bets on a detached copy, so it cannot
    advance the wealth a current board is then judged with.
    """
    if config.promotion.rule != "seq_mcs" or "_live" not in stem:
        return None
    product = stem.split("_")[1] if "_" in stem else stem
    store = product_eprocess_store(config, product, cache)
    return store if evidence_matches(config, scores) else store.detached()


def pit_values(scores: pl.DataFrame) -> np.ndarray:
    needed = {"quantiles_json", "quantile_levels_json", "y_true"}
    if not needed <= set(scores.columns):
        return np.empty(0)
    usable = scores.select(sorted(needed)).filter(
        pl.col("quantiles_json").is_not_null() & pl.col("y_true").is_finite()
    )
    groups: dict[tuple[float, ...], list[pl.DataFrame]] = {}
    malformed = False
    for (level_payload,), group in usable.partition_by(
        "quantile_levels_json", as_dict=True
    ).items():
        try:
            levels = decode_score_levels(level_payload)
        except (InvalidScoreQuantilesError,):  # noqa: B013 -- keep other level groups
            malformed = True
            continue
        if levels:
            groups.setdefault(levels, []).append(group)

    best_levels: tuple[float, ...] = ()
    best_rows: list[tuple[list[float], float]] = []
    for levels, fragments in groups.items():
        if sum(fragment.height for fragment in fragments) <= len(best_rows):
            continue
        rows: list[tuple[list[float], float]] = []
        for fragment in fragments:
            for payload, truth in fragment.select(
                "quantiles_json", "y_true"
            ).iter_rows():
                try:
                    grid = decode_score_grid(payload, len(levels))
                except (InvalidScoreQuantilesError,):  # noqa: B013 -- keep healthy PIT rows
                    malformed = True
                    continue
                if all(map(isfinite, grid)):
                    rows.append((grid, truth))
        if len(rows) > len(best_rows):
            best_levels, best_rows = levels, rows
    if not best_rows:
        if malformed:
            raise InvalidScoreQuantilesError(
                "no usable PIT rows in malformed score data"
            )
        return np.empty(0)
    quantiles, truths = zip(*best_rows, strict=True)
    return pit_from_quantiles(np.asarray(truths), np.asarray(quantiles), best_levels)


def reliability_summary(scores: pl.DataFrame) -> tuple[tuple[float, float, int], ...]:
    if not {"variable", "y_pred", "y_true"} <= set(scores.columns):
        return ()
    pop = scores.filter(
        (pl.col("variable") == "pop")
        & pl.col("y_pred").is_not_null()
        & pl.col("y_true").is_not_null()
    )
    if pop.height < 20:
        return ()
    bins = reliability_bins(
        pop["y_pred"].to_numpy().astype(np.float64),
        pop["y_true"].to_numpy().astype(np.float64),
    ).filter(pl.col("count") > 0)
    return tuple(
        (float(row["forecast_mean"]), float(row["observed_freq"]), int(row["count"]))
        for row in bins.iter_rows(named=True)
        if row["forecast_mean"] is not None and row["observed_freq"] is not None
    )


def summarize_scores(
    config: Config,
    stem: str,
    scores: pl.DataFrame,
    stores: dict[str, EProcessStore],
    *,
    board: pl.DataFrame | None = None,
    winners: pl.DataFrame | None = None,
) -> ScoreSummary:
    """Summarize one frame, reusing supplied board/winners without deriving them."""
    kinds = (
        frozenset(str(value) for value in scores["source_kind"].unique())
        if "source_kind" in scores.columns and not scores.is_empty()
        else frozenset()
    )
    folds = (
        frozenset(scores["fold_origin"].unique())
        if "fold_origin" in scores.columns and not scores.is_empty()
        else frozenset()
    )
    if scores.is_empty():
        return ScoreSummary(source_kinds=kinds, fold_origins=folds)
    try:
        if board is None:
            board = leaderboard(
                scores,
                references=union_references(config.promotion),
                strict_quantiles=False,
            )
        if winners is None:
            winners = winner_curse_adjusted(
                slice_winners(
                    board,
                    scores=scores,
                    rule=config.promotion.rule,
                    alpha=config.promotion.alpha,
                    promotion=config.promotion,
                    eprocess_store=_eprocess_store(config, stem, stores, scores),
                ),
                scores,
                promotion=config.promotion,
            )
    except (OSError, ValueError, pl.exceptions.PolarsError):
        # Readable metadata remains useful even when statistical scoring fails.
        return ScoreSummary(source_kinds=kinds, fold_origins=folds, unusable=True)
    pit_unusable = False
    counts: tuple[int, ...] = ()
    pit_rows = 0
    try:
        pit = pit_values(scores)
        counts = (
            tuple(
                int(value) for value in np.histogram(pit, bins=10, range=(0.0, 1.0))[0]
            )
            if pit.size
            else ()
        )
        pit_rows = int(pit.size)
    except (OSError, ValueError, RecursionError, pl.exceptions.PolarsError):
        pit_unusable = True
    reliability_unusable = False
    reliability: tuple[tuple[float, float, int], ...] = ()
    try:
        reliability = reliability_summary(scores)
    except (OSError, ValueError, pl.exceptions.PolarsError):
        reliability_unusable = True
    return ScoreSummary(
        source_kinds=kinds,
        fold_origins=folds,
        board=board,
        winners=winners,
        pit_counts=counts,
        pit_rows=pit_rows,
        reliability=reliability,
        pit_unusable=pit_unusable,
        reliability_unusable=reliability_unusable,
    )
