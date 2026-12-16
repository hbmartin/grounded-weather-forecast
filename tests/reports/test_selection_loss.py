from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from grounded_weather_forecast.blenders.analog import AnalogEnsemble
from grounded_weather_forecast.blenders.registry import supports_product
from grounded_weather_forecast.contracts import (
    Product,
    TargetKind,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.metrics.selection_loss import (
    point_loss,
    selection_metric,
)
from grounded_weather_forecast.reports.leaderboard import (
    _dm_columns,
    leaderboard,
    slice_winners,
)
from grounded_weather_forecast.reports.mcs import (
    block_length_for,
    collapsed_loss_matrix,
)
from grounded_weather_forecast.serve.evidence import GateVerdict
from grounded_weather_forecast.serve.selection import Selection, apply_live_gate
from grounded_weather_forecast.timeutil import utc

START = utc(2026, 11, 1)
# Three wet hours in ten: a calibrated 0.3 beats a sharp 0 on Brier
# (0.21 vs 0.30) while losing on MAE (0.42 vs 0.30).
OUTCOMES = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] * 3


def pop_scores(predictions: dict[str, float], variable: str = "pop") -> pl.DataFrame:
    rows = [
        {
            "product": "hourly",
            "variable": variable,
            "lead_bucket": "1-3h",
            "method_id": method,
            "issue_time": START + timedelta(hours=index),
            "valid_time": START + timedelta(hours=index + 2),
            "lead_hours": 2.0,
            "y_pred": value,
            "y_true": outcome,
        }
        for method, value in predictions.items()
        for index, outcome in enumerate(OUTCOMES)
    ]
    return pl.DataFrame(rows)


def test_probability_targets_rank_on_brier():
    assert selection_metric("pop") == "brier"
    assert selection_metric("temp_c") == "mae"
    frame = pl.DataFrame({"y_pred": [0.3], "y_true": [1.0]})
    assert frame.select(point_loss("pop")).item() == pytest.approx(0.49)
    assert frame.select(point_loss("temp_c")).item() == pytest.approx(0.7)


def test_board_ranks_a_calibrated_probability_above_a_sharp_one():
    board = leaderboard(pop_scores({"calibrated": 0.3, "sharp": 0.0}))
    rows = {row["method_id"]: row for row in board.iter_rows(named=True)}
    assert rows["calibrated"]["mae"] > rows["sharp"]["mae"]
    assert rows["calibrated"]["loss"] == pytest.approx(rows["calibrated"]["brier"])
    assert rows["calibrated"]["loss"] < rows["sharp"]["loss"]
    assert board["method_id"][0] == "calibrated"


def test_continuous_board_loss_is_mae():
    board = leaderboard(pop_scores({"a": 0.3, "b": 0.0}, variable="temp_c"))
    assert board["loss"].to_list() == board["mae"].to_list()
    assert board["method_id"][0] == "b"


def test_winner_rows_carry_the_selection_loss():
    board = leaderboard(pop_scores({"calibrated": 0.3, "sharp": 0.0}))
    winners = slice_winners(board, rule="legacy")
    assert "loss" in winners.columns


def test_dm_skill_on_a_probability_is_a_brier_skill_score():
    scores = pop_scores({"calibrated": 0.3, "reference": 0.0})
    method = scores.filter(pl.col("method_id") == "calibrated")
    skill, _ = _dm_columns(scores, method, "reference", 2.0, "hourly", variable="pop")
    assert skill == pytest.approx(1.0 - 0.21 / 0.30)


def test_mcs_matrix_uses_squared_error_for_a_probability():
    built = collapsed_loss_matrix(pop_scores({"calibrated": 0.3, "sharp": 0.0}))
    assert built is not None
    losses, methods = built
    means = dict(zip(methods, losses.mean(axis=0), strict=True))
    assert means["calibrated"] == pytest.approx(0.21)
    assert means["sharp"] == pytest.approx(0.30)


@pytest.mark.parametrize(
    ("product", "n_times", "configured", "expected"),
    [
        ("hourly", 400, None, 24),
        ("minutely", 400, 0, 60),
        ("daily", 40, None, 3),
        ("hourly", 30, None, 15),
        ("hourly", 400, 6, 6),
        (None, 1000, None, 10),
    ],
)
def test_block_length_follows_the_product(product, n_times, configured, expected):
    assert block_length_for(product, n_times, configured) == expected


def pop_selection(loss: float | None) -> dict[tuple[str, str, str], Selection]:
    return {
        ("hourly", "pop", "1-3h"): Selection(
            "pop_platt", "promoted", n=200, mae=0.2, release_id="r1", loss=loss
        )
    }


def pop_live(live_mae: float, live_rmse: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "product": ["hourly"],
            "variable": ["pop"],
            "lead_bucket": ["1-3h"],
            "method_id": ["pop_platt"],
            "release_id": ["r1"],
            "n": [60],
            "live_mae": [live_mae],
            "live_rmse": [live_rmse],
        }
    )


def test_live_gate_holds_a_probability_to_its_brier_promise():
    diagnostics: list[GateVerdict] = []
    apply_live_gate(
        pop_selection(loss=0.05),
        pop_live(live_mae=0.2, live_rmse=0.4),
        factor=1.5,
        min_n=24,
        diagnostics=diagnostics,
    )
    (verdict,) = diagnostics
    assert "live Brier 0.160 vs backtest 0.050" in verdict.detail
    # The ledger's MAE columns stay MAE.
    assert verdict.live_mae == pytest.approx(0.2)
    assert verdict.backtest_mae == pytest.approx(0.2)
    # The measurement the gate made is recorded beside them, in Brier.
    assert verdict.metric == "brier"
    assert verdict.live_loss == pytest.approx(0.16)
    assert verdict.backtest_loss == pytest.approx(0.05)


def test_live_gate_leaves_a_probability_without_a_recorded_brier():
    diagnostics: list[GateVerdict] = []
    apply_live_gate(
        pop_selection(loss=None),
        pop_live(live_mae=0.9, live_rmse=0.9),
        factor=1.5,
        min_n=24,
        diagnostics=diagnostics,
    )
    assert diagnostics == []


@pytest.mark.parametrize(
    "method_id",
    ["gbm_quantile", "idr_bucket", "idr_bucket_dcp", "conformal_gew", "emos"],
)
def test_quantile_point_heads_never_serve_a_probability(method_id):
    assert not supports_product(method_id, Product.HOURLY, hourly_variable("pop"))
    assert not supports_product(method_id, Product.DAILY, daily_variable("pop"))


def test_probability_heads_still_serve_other_targets():
    temperature = hourly_variable("temp_c")
    assert supports_product("gbm_quantile", Product.HOURLY, temperature)
    assert supports_product("conformal_gew", Product.HOURLY, temperature)
    assert supports_product("analog_ensemble", Product.HOURLY, hourly_variable("pop"))


def test_analog_point_is_the_wet_fraction_for_a_probability():
    analog = AnalogEnsemble()
    outcomes = np.array([1.0, 0.0, 0.0, 1.0, 0.0])
    analog._kind = TargetKind.PROBABILITY
    assert analog._summarize(outcomes) == pytest.approx(0.4)
    analog._kind = TargetKind.CONTINUOUS
    assert analog._summarize(outcomes) == 0.0
