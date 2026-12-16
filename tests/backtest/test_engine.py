import json
from dataclasses import replace
from datetime import timedelta

import polars as pl
import pytest
from conftest import synthetic_hourly_matrix, write_config

from grounded_weather_forecast.backtest.engine import (
    BacktestRequest,
    run_backtest,
    variables_from_names,
)
from grounded_weather_forecast.backtest.scores import (
    SCORES_SCHEMA,
    empty_scores,
    load_scores,
    scores_path,
    write_scores,
)
from grounded_weather_forecast.backtest.splits import (
    holdout_fold,
    hourly_truth_known_at,
)
from grounded_weather_forecast.config import OrographicPrior
from grounded_weather_forecast.contracts import (
    HOURLY_VARIABLES,
    MixedProvenanceError,
    hourly_variable,
)


@pytest.fixture
def config(tmp_path):
    return write_config(
        tmp_path,
        extra_toml="\n[backtest]\ninitial_train_days = 10\nstep_days = 5\n",
    )


@pytest.fixture
def matrix():
    return synthetic_hourly_matrix(days=25, biases={"alpha": 2.0})


class TestRunBacktest:
    def test_exact_holdout_train_and_test_boundaries(self, matrix):
        issues = matrix["issue_time"]
        known = hourly_truth_known_at(matrix)
        start = issues.min() + timedelta(hours=12)
        fold = holdout_fold(issues, known, start)
        assert fold is not None
        assert fold.origin == start
        assert (issues.gather(fold.train_rows) < start).all()
        assert (known.gather(fold.train_rows) <= start).all()
        assert issues.gather(fold.test_rows).min() == start

    def test_folds_use_only_an_effective_orographic_prior(self, config, matrix):
        effective = matrix["issue_time"].min() + timedelta(days=15)
        config = replace(config, orographic_prior=OrographicPrior(1.24, effective))
        rain = matrix.with_columns(
            pl.lit(0.0).alias("t__precip_mm"), pl.lit(2.0).alias("fx__alpha__precip_mm")
        )
        request = BacktestRequest(
            variables=(hourly_variable("precip_mm"),),
            methods=("orographic_equal_weight",),
        )
        scores = run_backtest(rain, request, config)
        before = scores.filter(pl.col("fold_origin") < effective)
        after = scores.filter(pl.col("fold_origin") >= effective)
        assert (
            before.height > 0
            and (before["y_pred"].is_nan() | before["y_pred"].is_null()).all()
        )
        assert after.height > 0 and after["y_pred"].is_finite().all()

    def test_scores_frame(self, config, matrix):
        request = BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=("equal_weight", "climatology"),
        )
        scores = run_backtest(matrix, request, config)
        assert scores.schema == SCORES_SCHEMA
        assert set(scores["method_id"].unique()) == {"equal_weight", "climatology"}
        assert scores["y_pred"].null_count() == 0
        assert scores["source_kind"].unique().to_list() == ["live"]
        assert scores["evaluation_id"].null_count() == 0
        assert scores["dataset_fingerprint"].unique().to_list() == ["unknown"]
        assert scores["source_set_json"].unique().to_list() == ['["alpha", "beta"]']
        feature_set = json.loads(scores["feature_set_json"][0])
        assert "lead_bucket" in feature_set
        assert not any(column.startswith(("fx__", "t__")) for column in feature_set)
        assert scores["semantics"].unique().to_list() == ["inst"]
        assert (scores["lead_hours"] > 0).all()
        # test rows strictly after each fold origin
        assert (scores["issue_time"] > scores["fold_origin"]).all()

    def test_ensemble_features_are_part_of_evaluation_identity(self, config, matrix):
        request = BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=("equal_weight",),
        )
        scores = run_backtest(
            matrix.with_columns(pl.lit(1.5).alias("ens__temp_c__spread")),
            request,
            config,
        )

        assert "ens__temp_c__spread" in json.loads(scores["feature_set_json"][0])

    def test_empty_matrix(self, config):
        request = BacktestRequest(
            variables=(hourly_variable("temp_c"),), methods=("equal_weight",)
        )
        empty = pl.DataFrame(
            schema={
                "issue_time": pl.Datetime("us", "UTC"),
                "source_kind": pl.String(),
            }
        )
        scores = run_backtest(empty, request, config)
        assert scores.is_empty()
        assert scores.schema == empty_scores().schema

    def test_missing_variable_skipped(self, config, matrix):
        request = BacktestRequest(
            variables=(hourly_variable("wind_speed_ms"),),
            methods=("equal_weight",),
        )
        scores = run_backtest(matrix, request, config)
        assert scores.is_empty()


class TestScoresIO:
    def test_round_trip_and_provenance(self, tmp_path, config, matrix):
        request = BacktestRequest(
            variables=(hourly_variable("temp_c"),), methods=("equal_weight",)
        )
        scores = run_backtest(matrix, request, config)
        path = scores_path(tmp_path, "hourly", "live")
        write_scores(scores, path)
        loaded = load_scores(path)
        assert loaded.height == scores.height

        mixed = pl.concat(
            [scores, scores.with_columns(pl.lit("synthetic").alias("source_kind"))]
        )
        mixed_path = scores_path(tmp_path, "hourly", "mixed")
        write_scores(mixed, mixed_path)
        with pytest.raises(MixedProvenanceError):
            load_scores(mixed_path)
        assert load_scores(mixed_path, allow_mixed=True).height == mixed.height

    def test_score_paths_preserve_window_and_evaluation(self, tmp_path):
        first = scores_path(tmp_path, "hourly", "live", "expanding", "run-a")
        second = scores_path(tmp_path, "hourly", "live", "rolling", "run-b")
        assert first != second
        assert "expanding_run-a" in first.stem


class TestVariableLookup:
    def test_lookup(self):
        specs = variables_from_names(["temp_c", "pop"], HOURLY_VARIABLES)
        assert [s.name for s in specs] == ["temp_c", "pop"]

    def test_unknown(self):
        with pytest.raises(ValueError, match="unknown variables"):
            variables_from_names(["nope"], HOURLY_VARIABLES)


class TestScoredHorizon:
    """Hourly scores stop at the served horizon; shorter leads are unchanged."""

    def test_cap_drops_only_leads_at_or_beyond_it(self, tmp_path):
        matrix = synthetic_hourly_matrix(days=25, max_lead=120, seed=3)
        request = BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=("equal_weight", "grounded_equal_weight", "anchored_inverse_mse"),
        )
        scores = {}
        for cap in (96, 1000):
            (tmp_path / str(cap)).mkdir()
            config = write_config(
                tmp_path / str(cap),
                extra_toml=(
                    "\n[backtest]\ninitial_train_days = 10\nstep_days = 5\n"
                    f"max_scored_lead_hours = {cap}\n"
                ),
            )
            scores[cap] = run_backtest(matrix, request, config)
        assert scores[96]["lead_hours"].max() < 96
        assert scores[1000]["lead_hours"].max() >= 96
        keys = ["method_id", "fold_origin", "issue_time", "valid_time"]
        shorter = scores[1000].filter(pl.col("lead_hours") < 96).sort(keys)
        assert shorter.height == scores[96].height
        assert shorter.select(*keys, "y_pred", "y_true").equals(
            scores[96].sort(keys).select(*keys, "y_pred", "y_true")
        )

    def test_default_cap_is_the_served_horizon(self, tmp_path):
        from grounded_weather_forecast.leads import HOURLY_HORIZON_HOURS

        assert write_config(tmp_path).backtest.max_scored_lead_hours == 96
        assert HOURLY_HORIZON_HOURS == 96

    @pytest.mark.parametrize("cap", [0, 48, 72, 95])
    def test_cap_below_the_served_horizon_is_refused(self, tmp_path, cap):
        """A 72 h cap would elect the 48-96h bucket from leads 48-71 alone."""
        from grounded_weather_forecast.config import ConfigError

        with pytest.raises(ConfigError, match="max_scored_lead_hours"):
            write_config(
                tmp_path,
                extra_toml=f"\n[backtest]\nmax_scored_lead_hours = {cap}\n",
            )
