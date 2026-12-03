"""The surrogate evaluation script builds causal, evaluation-only variants."""

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_surrogate.py"
TZ = "America/Los_Angeles"
START = datetime(2026, 11, 20, tzinfo=UTC)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("evaluate_surrogate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_surrogate"] = module
    spec.loader.exec_module(module)
    return module


def matrix(days=40, offset_after_start=0.5):
    """Two issues a day at 12:00/12:30 PST; the neighbour reads the station
    minus 0.5 °C until START and minus ``offset_after_start`` from then on."""
    first = START - timedelta(days=30)
    issues = [
        first + timedelta(days=day, hours=20, minutes=minutes)
        for day in range(days)
        for minutes in (0, 30)
    ]
    rng = np.random.default_rng(1)
    station = 10.0 + rng.normal(0.0, 2.0, len(issues))
    offset = np.where(np.asarray(issues) >= START, offset_after_start, 0.5)
    return pl.DataFrame(
        {
            "issue_time": issues,
            "lead_hours": [1.0] * len(issues),
            "obs__temp_c": station,
            "nbr__E9934__temp_c": station - offset,
            "nbr__E9934__age_min": [30.0] * len(issues),
        }
    ).with_columns(pl.col("issue_time").dt.cast_time_unit("us"))


def test_variants_touch_only_evaluated_issues(script):
    frame = matrix()
    surrogate, blind, filled = script.surrogate_variants(frame, ("E9934",), TZ, START)
    before = pl.col("issue_time") < START
    assert surrogate.filter(before).equals(frame.filter(before))
    assert (
        blind.filter(~before)["obs__temp_c"].null_count()
        == blind.filter(~before).height
    )
    assert filled
    assert min(filled) >= START
    after = surrogate.filter(~before).sort("issue_time")
    expected = frame.filter(~before).sort("issue_time")["obs__temp_c"]
    np.testing.assert_allclose(after["obs__temp_c"], expected, atol=1e-9)


def test_offsets_never_use_the_evaluated_day(script):
    """A shift starting at START is invisible to that day's calibration."""
    frame = matrix(offset_after_start=3.0)
    surrogate, _blind, filled = script.surrogate_variants(frame, ("E9934",), TZ, START)
    first_day = surrogate.filter(
        (pl.col("issue_time") >= START)
        & (pl.col("issue_time") < START + timedelta(days=1))
    )
    truth = frame.filter(pl.col("issue_time").is_in(first_day["issue_time"].implode()))
    # calibrated on the old 0.5 offset, so it misses the new 3.0 by 2.5
    np.testing.assert_allclose(
        truth["obs__temp_c"] - first_day["obs__temp_c"], 2.5, atol=1e-9
    )
    assert filled


def test_single_fold_trains_before_the_evaluation(script):
    from dataclasses import dataclass

    from grounded_weather_forecast.config import BacktestConfig

    @dataclass(frozen=True)
    class Holder:
        backtest: BacktestConfig

    original = Holder(BacktestConfig(90, 7, 180))
    config = script._single_fold(original, matrix(), START)
    assert config.backtest.initial_train_days == 30
    assert config.backtest.step_days >= 10


def test_a_matrix_without_neighbour_columns_is_reported_not_crashed(script):
    frame = matrix().drop("nbr__E9934__temp_c", "nbr__E9934__age_min")
    with pytest.raises(ValueError, match="no nbr__ columns"):
        script._first_overlap(frame, ("E9934",))
