"""The one loss every selection path ranks and tests on, per target kind.

A probability point is judged by squared error, whose mean is the Brier
score: it is strictly proper for a binary outcome, so the expected loss is
minimized only by the true probability. Absolute error is not proper there:
its optimum is the median outcome, which pushes a probability head toward
0 or 1. Every other target keeps absolute error, matching the MAE the
leaderboard reports.
"""

from typing import Final

import polars as pl

from grounded_weather_forecast.contracts import is_probability

BRIER: Final = "brier"
MAE: Final = "mae"


def selection_metric(variable: str) -> str:
    """The board column a slice is ranked by: ``brier`` or ``mae``."""
    return BRIER if is_probability(variable) else MAE


def point_loss(
    variable: str, prediction: str = "y_pred", truth: str = "y_true"
) -> pl.Expr:
    """Per-case loss for ``variable``: squared error for probabilities."""
    error = pl.col(prediction) - pl.col(truth)
    return error.pow(2) if is_probability(variable) else error.abs()


def metric_label(variable: str) -> str:
    """Human label for messages: ``Brier`` or ``MAE``."""
    return "Brier" if is_probability(variable) else "MAE"
