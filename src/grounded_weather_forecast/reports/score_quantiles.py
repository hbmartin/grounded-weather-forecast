"""Decode the quantile arrays stored alongside report scores."""

import json
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from grounded_weather_forecast.contracts import FloatArray


class InvalidScoreQuantilesError(ValueError):
    """Score rows contain a malformed or inconsistent quantile grid."""


def _decode_array(payload: object, name: str) -> list[object]:
    if not isinstance(payload, str):
        raise InvalidScoreQuantilesError(f"{name} must contain a JSON array")
    try:
        values = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise InvalidScoreQuantilesError(f"invalid JSON in {name}: {exc}") from exc
    if not isinstance(values, list):
        raise InvalidScoreQuantilesError(f"{name} must contain a JSON array")
    return values


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InvalidScoreQuantilesError(f"{name} entries must be numeric")
    try:
        return float(value)
    except (OverflowError,) as exc:  # noqa: B013 -- unrepresentable JSON number
        raise InvalidScoreQuantilesError(
            f"{name} contains a number outside float range"
        ) from exc


def decode_score_levels(payload: object) -> tuple[float, ...]:
    """Decode one score row's quantile levels."""
    name = "quantile_levels_json"
    levels = tuple(_number(value, name) for value in _decode_array(payload, name))
    if not all(0 < level < 1 for level in levels) or not all(
        low < high for low, high in pairwise(levels)
    ):
        raise InvalidScoreQuantilesError(
            "quantile levels must be strictly increasing within (0, 1)"
        )
    return levels


def decode_score_grid(payload: object, size: int) -> list[float]:
    """Decode one score row's grid for a level vector of the given size."""
    name = "quantiles_json"
    values = _decode_array(payload, name)
    if len(values) != size:
        raise InvalidScoreQuantilesError(
            f"quantile grid has {len(values)} values for {size} levels"
        )
    return [np.nan if value is None else _number(value, name) for value in values]


def decode_score_quantiles(
    level_payloads: Sequence[object], grid_payloads: Sequence[object]
) -> tuple[tuple[float, ...], FloatArray]:
    """Return one common level vector and its aligned per-row grids."""
    levels = decode_score_levels(level_payloads[0])
    for payload in level_payloads:
        if payload != level_payloads[0] and decode_score_levels(payload) != levels:
            raise InvalidScoreQuantilesError(
                "score slice uses inconsistent quantile levels"
            )
    return levels, np.asarray(
        [decode_score_grid(payload, len(levels)) for payload in grid_payloads]
    )
