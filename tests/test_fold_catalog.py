from pathlib import Path

import polars as pl
import pytest
from backtest.test_minutely import minutely_case
from conftest import synthetic_hourly_matrix, write_config
from polars.testing import assert_frame_equal
from test_lab_catalog import lab

from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.backtest.minutely import (
    MinutelyRequest,
    run_minutely_backtest,
)
from grounded_weather_forecast.contracts import hourly_variable, daily_variable
from grounded_weather_forecast import fold_catalog
from grounded_weather_forecast.fold_catalog import evaluate
from grounded_weather_forecast.journal import JournalError
from grounded_weather_forecast.backtest.splits import select_origin


def stable(frame):
    return frame.drop("evaluation_id", "evaluation_created_at")


def test_daily_reuse_never_invokes_fitting(lab, tmp_path, monkeypatch):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    matrix = (
        synthetic_hourly_matrix(days=13, max_lead=1)
        .rename(
            {
                "fx__alpha__temp_c": "fxd__alpha__temp_max_c",
                "fx__beta__temp_c": "fxd__beta__temp_max_c",
                "t__temp_c__inst": "t__temp_max_c",
            }
        )
        .with_columns(
            pl.col("valid_time").dt.date().alias("forecast_date"),
            pl.lit(1).alias("lead_days"),
        )
    )
    request = BacktestRequest(
        (daily_variable("temp_max_c"),), ("equal_weight",), daily=True
    )
    expected = run_backtest(matrix, request, config)
    first = evaluate(lab, matrix, request, config)
    assert_frame_equal(stable(first.scores), stable(expected))

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected repeat fit")

    monkeypatch.setattr(fold_catalog, "_compute", forbidden)
    assert_frame_equal(
        stable(evaluate(lab, matrix, request, config).scores), stable(expected)
    )


def test_resume_reuses_only_verified_complete_folds(lab, tmp_path):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    matrix = synthetic_hourly_matrix(days=13)
    request = BacktestRequest(
        (hourly_variable("temp_c"),), ("equal_weight", "best_provider")
    )

    def stop(i):
        assert i == 1
        raise InterruptedError

    with pytest.raises(InterruptedError):
        evaluate(lab, matrix, request, config, after_fold=stop)
    assert lab.head("manifests") is None
    assert len(fold_catalog.retained_partitions(lab)) == 1
    resumed = evaluate(lab, matrix, request, config)
    assert resumed.reused == 1
    with pytest.raises(ValueError, match="unique fold origin"):
        select_origin([], resumed.scores["fold_origin"][0])
    comparison = run_backtest(matrix, request, config)
    assert_frame_equal(stable(resumed.scores), stable(comparison))
    fresh = evaluate(lab, matrix, request, config)
    assert fresh.reused == len(lab.head("manifests").data()["work"])
    assert fresh.evaluation.evaluation_id != resumed.evaluation.evaluation_id
    assert_frame_equal(stable(fresh.scores), stable(comparison))
    changed = matrix.with_columns(
        (pl.col("fx__alpha__temp_c") + 0.25).alias("fx__alpha__temp_c")
    )
    assert evaluate(lab, changed, request, config).reused == 0
    assert len(fold_catalog.retained_partitions(lab)) >= fresh.reused
    artifact = next(lab.scan(stream="partitions")).data()["artifact"]
    Path(artifact["path"]).write_bytes(b"broken")
    with pytest.raises(JournalError):
        fold_catalog.retained_partitions(lab)
    with pytest.raises(JournalError):
        evaluate(lab, matrix, request, config)


def test_minute_clock_and_truth_invalidation(lab, tmp_path):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=5\nstep_days=3\n"
    )
    matrix, truth = minutely_case(days=10)
    request = MinutelyRequest(variables=("temp_c",), minute_step=10)
    result = evaluate(lab, matrix, request, config, truth=truth)
    assert_frame_equal(
        stable(result.scores),
        stable(run_minutely_backtest(matrix, truth, request, config)),
    )
    assert evaluate(lab, matrix, request, config, truth=truth).reused > 0
    assert (
        evaluate(
            lab, matrix, request, config, truth=truth.with_columns(pl.col("temp_c") + 1)
        ).reused
        == 0
    )
