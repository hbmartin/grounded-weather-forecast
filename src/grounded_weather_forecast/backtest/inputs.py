"""Score-affecting preparation of backtest inputs, inside the evidence closure.

The CLI reads files and reports problems. Everything that decides which
matrix, truth grid, truth columns and request reach the engines lives here,
so a change to it rotates the evidence identity (ADR 0007) while ordinary CLI
edits do not.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from grounded_weather_forecast.backtest.engine import BacktestRequest
from grounded_weather_forecast.backtest.minutely import (
    MINUTELY_SCORE_VARIABLES,
    MinutelyRequest,
)
from grounded_weather_forecast.backtest.splits import WindowMode
from grounded_weather_forecast.contracts import TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.matrix import (
    DatasetPaths,
    matrix_path,
    truth_column_for,
)
from grounded_weather_forecast.dataset.truth import truth_minute_grid


def minute_truth_path(dataset_dir: Path) -> Path:
    """The minute truth the minutely backtest scores against.

    Defined here, inside the evidence closure, so changing which truth the
    minutely scores read rotates the evidence identity (ADR 0007).
    """
    return DatasetPaths.in_dir(dataset_dir).truth_minute


@dataclass(frozen=True, slots=True)
class UnusableInputs:
    """Why a product has nothing the engines may score."""

    reason: str


@dataclass(frozen=True, slots=True)
class MinutelyInputs:
    matrix: pl.DataFrame
    grid: pl.DataFrame
    request: MinutelyRequest


def backtest_matrix_path(dataset_dir: Path, product: str, source: str) -> Path:
    """The matrix a product is scored on: minutely paths run on the hourly one."""
    if product == "minutely":
        return matrix_path(dataset_dir, "hourly", "live")
    return matrix_path(dataset_dir, product, source)


def has_finite_truth(frame: pl.DataFrame, columns: Sequence[str]) -> bool:
    return any(
        column in frame.columns and frame[column].is_finite().any()
        for column in columns
    )


def valid_product_matrix(matrix: pl.DataFrame, *, daily: bool) -> bool:
    required = {"issue_time", "source_kind", "lead_bucket"}
    required.update(
        ("forecast_date", "lead_days") if daily else ("valid_time", "lead_hours")
    )
    if matrix.is_empty() or not required <= set(matrix.columns):
        return False
    lead = matrix["lead_days" if daily else "lead_hours"]
    forecasts = [
        column for column in matrix.columns if column.startswith(("fx__", "fxd__"))
    ]
    return (
        all(matrix[column].null_count() == 0 for column in required)
        and isinstance(matrix.schema["issue_time"], pl.Datetime)
        and lead.dtype.is_numeric()
        and lead.is_finite().all()
        and bool(forecasts)
        and all(matrix.schema[column].is_numeric() for column in forecasts)
    )


def minutely_inputs(
    matrix: pl.DataFrame, truth: pl.DataFrame, *, window: WindowMode
) -> MinutelyInputs | UnusableInputs:
    """The hourly live matrix and the minute truth grid the paths are scored on."""
    grid = truth_minute_grid(truth, MINUTELY_SCORE_VARIABLES)
    if (
        not valid_product_matrix(matrix, daily=False)
        or matrix["source_kind"].unique().to_list() != ["live"]
        or grid.is_empty()
        or not has_finite_truth(grid, MINUTELY_SCORE_VARIABLES)
    ):
        return UnusableInputs("no evaluable inputs or truth")
    return MinutelyInputs(matrix, grid, MinutelyRequest(window=window))


def product_semantics(
    variables: Sequence[VariableSpec],
    semantics: Mapping[str, TruthSemantics],
    *,
    daily: bool,
) -> dict[str, TruthSemantics]:
    """The truth target per variable: daily truth is always instantaneous."""
    if daily:
        return dict.fromkeys(
            (variable.name for variable in variables), TruthSemantics.INSTANTANEOUS
        )
    return {variable.name: semantics[variable.name] for variable in variables}


def matrix_inputs(
    matrix: pl.DataFrame,
    variables: Sequence[VariableSpec],
    methods: tuple[str, ...],
    semantics: Mapping[str, TruthSemantics],
    *,
    source: str,
    window: WindowMode,
    daily: bool,
) -> BacktestRequest | UnusableInputs:
    """The request one hourly or daily product is scored with.

    ``semantics`` applies to hourly variables only (``product_semantics``).
    """
    if not valid_product_matrix(matrix, daily=daily):
        return UnusableInputs("matrix is empty or has invalid forecast schema")
    if (kinds := matrix["source_kind"].unique().to_list()) != [source]:
        return UnusableInputs(f"matrix carries {kinds}, expected [{source}]")
    resolved = product_semantics(variables, semantics, daily=daily)
    truth_columns = tuple(
        truth_column_for(variable, resolved[variable.name]) for variable in variables
    )
    if any(column not in matrix.columns for column in truth_columns):
        return UnusableInputs("missing truth columns")
    if not has_finite_truth(matrix, truth_columns):
        return UnusableInputs("no finite truth available")
    return BacktestRequest(
        variables=tuple(variables),
        methods=methods,
        window=window,
        daily=daily,
        semantics=resolved,
    )
