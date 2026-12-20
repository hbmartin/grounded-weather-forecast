import json
import logging
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import synthetic_hourly_matrix, utc, write_config

import grounded_weather_forecast.serve.selection as selection_module
from grounded_weather_forecast.reports import verification
from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.backtest.scores import (
    SCORES_SCHEMA,
    empty_scores,
    load_scores,
    scores_path,
    write_scores,
)
from grounded_weather_forecast.config import config_fingerprint
from grounded_weather_forecast.contracts import TruthSemantics, hourly_variable
from grounded_weather_forecast.evaluation import ModelRelease, election_identity
from grounded_weather_forecast.reports.alerts import _config_alerts
from grounded_weather_forecast.reports.eprocess import (
    EProcessStore,
    product_eprocess_store,
)
from grounded_weather_forecast.reports.leaderboard import (
    leaderboard,
    pooled_daily_scores,
    slice_winners,
)
from grounded_weather_forecast.reports.mcs import MIN_BLOCKS
from grounded_weather_forecast.serve import score_scan
from grounded_weather_forecast.serve.evidence import (
    UnservableConfigError,
)
from grounded_weather_forecast.serve.evidence import (
    evaluation_contexts as _evaluation_contexts,
)
from grounded_weather_forecast.serve.provenance import (
    selection_dataset_fingerprint,
    selection_provenance,
)
from grounded_weather_forecast.serve.selection import (
    DEGRADED_METHOD,
    FALLBACK_METHOD,
    RAIN_AMOUNT_METHOD,
    Selection,
    _eligible_release_ids,
    degraded_method_for,
    fallback_chain,
    method_for,
    select_methods,
    selection_report,
)
from grounded_weather_forecast.serve.score_scan import (
    ScoreScanResult,
    VerifiedScoresChangedError,
)
from grounded_weather_forecast.storage import regular_signature


def undecided(config, promoted):
    """The labels a run prints for ``promoted``, rendered now."""
    return selection_module.undecided_labels(config, promoted.undecided, None)


def scored_config(tmp_path, extra=""):
    config = write_config(
        tmp_path,
        extra_toml="\n[backtest]\ninitial_train_days = 10\nstep_days = 5\n" + extra,
    )
    matrix = synthetic_hourly_matrix(days=25, biases={"alpha": 3.0})
    scores = run_backtest(
        matrix,
        BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=(
                "equal_weight",
                "grounded_equal_weight",
                "best_provider",
                "damped_grounded_equal_weight",
            ),
        ),
        config,
    )
    write_scores(scores, scores_path(config.dataset.dir / "scores", "hourly", "live"))
    return config


def test_new_nonfinite_scores_do_not_block_promotion(tmp_path, monkeypatch):
    from grounded_weather_forecast.blenders.baselines import EqualWeight

    predict = EqualWeight.predict
    injected = False

    def overflow(blender, matrix):
        nonlocal injected
        result = predict(blender, matrix)
        if not injected:
            injected = True
            points = result.point.copy()
            points[:3] = [np.nan, np.inf, -np.inf]
            return replace(result, point=points)
        return result

    monkeypatch.setattr(EqualWeight, "predict", overflow)
    config = scored_config(tmp_path)
    directory = config.dataset.dir / "scores"
    scores = load_scores(scores_path(directory, "hourly", "live"))
    assert scores["y_pred"].null_count() == 3
    assert scores["prediction_overflow"].sum() == 2
    assert scores["y_true"].is_finite().all()
    result = selection_module.promote_methods(config, directory)
    assert result.approval_changed
    assert {key[2] for key in result.selections} == set(scores["lead_bucket"].unique())


def test_dataset_fingerprint_fallbacks_do_not_broaden_serving_approval():
    key = "hourly.temp_c.1-3h"
    selection = {
        "method_id": "equal_weight",
        "reason": "qualified",
        "evaluation_id": "evaluation-1",
    }
    recorded = {
        "evaluation_id": "evaluation-1",
        "dataset_fingerprint": "evaluation-dataset",
        "config_fingerprint": "config",
        "source_kind": "live",
        "source_set_json": '["nws"]',
        "feature_set_json": "[]",
        "code_version": "fixture-code",
        "semantics": {"temp_c": "inst"},
    }
    release = {
        "release_id": "release",
        "dataset_fingerprint": "release-dataset",
        "config_fingerprint": "config",
        "evaluation_contexts": [recorded],
        "selections": {key: selection},
    }
    assert selection_dataset_fingerprint({}, {}) is None
    assert selection_dataset_fingerprint(release, selection) == "evaluation-dataset"
    assert (
        selection_provenance(release, key).dataset_fingerprint == "evaluation-dataset"
    )
    assert selection_provenance(release, key).valid_context
    serving = selection_module._selections_from_release(release)
    assert serving is not None
    selected = serving[("hourly", "temp_c", "1-3h")]
    assert selected.dataset_fingerprint == "release-dataset"
    assert not selection_module._approved_context_matches(
        recorded, selected, ("hourly", "temp_c", "1-3h"), "config", "fixture-code"
    )
    assert (
        selection_dataset_fingerprint(
            release
            | {
                "evaluation_contexts": [
                    recorded,
                    recorded | {"dataset_fingerprint": "other"},
                ]
            },
            selection,
        )
        == "release-dataset"
    )
    selection["dataset_fingerprint"] = "explicit-dataset"
    assert selection_dataset_fingerprint(release, selection) == "explicit-dataset"
    assert not selection_provenance(release, key).valid_context


@pytest.mark.parametrize("malformed", [False, 0, 123, {}, []])
def test_explicit_non_string_dataset_never_authorizes_serving_or_attribution(malformed):
    key = "hourly.temp_c.1-3h"
    selection = {
        "method_id": "equal_weight",
        "reason": "qualified",
        "evaluation_id": "evaluation-1",
        "dataset_fingerprint": malformed,
        "code_version": "fixture-code",
        "truth_semantics": "inst",
    }
    release = {
        "release_id": "release",
        "dataset_fingerprint": "release-dataset",
        "config_fingerprint": "config",
        "evaluation_contexts": [
            {
                "evaluation_id": "evaluation-1",
                "config_fingerprint": "config",
                "source_kind": "live",
                "source_set_json": '["nws"]',
                "feature_set_json": "[]",
                "code_version": "fixture-code",
                "semantics": {"temp_c": "inst"},
            }
        ],
        "selections": {key: selection},
    }
    assert selection_dataset_fingerprint(release, selection) is None
    assert selection_module._selections_from_release(release) == {}
    assert not selection_provenance(release, key).valid_context
    selection["dataset_fingerprint"] = None
    assert selection_dataset_fingerprint(release, selection) == "release-dataset"
    assert selection_provenance(release, key).valid_context
    assert selection_module._selections_from_release(release) != {}


class TestEvaluationContexts:
    @pytest.mark.parametrize("frames", [[], [empty_scores()], [empty_scores()] * 2])
    def test_empty_inputs(self, frames):
        assert _evaluation_contexts(frames) == ()

    def test_merges_compact_metadata_in_first_encounter_order(self):
        large_features = json.dumps(["x" * 8192])

        def frame(evaluation, variable, semantics="inst", code="first"):
            return pl.DataFrame(
                {
                    "evaluation_id": [evaluation] * 5,
                    "source_kind": ["live"] * 5,
                    "source_set_json": ['["nws"]'] * 5,
                    "feature_set_json": [large_features] * 5,
                    "variable": [variable] * 5,
                    "semantics": [semantics] * 5,
                    "window": ["expanding"] * 5,
                    "code_version": [code] * 5,
                    "config_fingerprint": ["config"] * 5,
                    "y_pred": [1.0] * 5,
                }
            )

        mixed = pl.concat([frame("b", "temp_c"), frame("a", "wind_speed_ms", "mean")])
        contexts = _evaluation_contexts(
            [
                mixed,
                frame("b", "humidity_pct"),
                frame("b", "temp_c"),
                mixed.clear(),
            ]
        )
        common = {
            "source_kind": "live",
            "source_set_json": '["nws"]',
            "feature_set_json": large_features,
            "window": "expanding",
            "code_version": "first",
            "config_fingerprint": "config",
        }

        assert list(contexts[1]["semantics"]) == ["temp_c", "humidity_pct"]
        assert contexts == (
            {"evaluation_id": "a", **common, "semantics": {"wind_speed_ms": "mean"}},
            {
                "evaluation_id": "b",
                **common,
                "semantics": {"temp_c": "inst", "humidity_pct": "inst"},
            },
        )

    def test_release_preserves_contexts_cutoff_and_identity(
        self, tmp_path, monkeypatch
    ):
        config = write_config(tmp_path)
        scores = near_tie_scores(
            utc(2026, 8, 1), "evaluation-fixed", "inverse_mse"
        ).with_columns(
            (
                pl.col("y_true")
                + pl.when(pl.col("method_id") == "inverse_mse").then(1.0).otherwise(3.0)
            ).alias("y_pred"),
            pl.lit('["nws"]').alias("source_set_json"),
        )
        directory = tmp_path / "scores"
        write_scores(scores, directory / "scores_fixture.parquet")
        monkeypatch.setattr(selection_module, "dataset_fingerprint", lambda _: "ds1")
        monkeypatch.setattr(selection_module, "config_fingerprint", lambda _: "cfg1")
        monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")
        before = datetime.now(tz=UTC)
        selected = select_methods(config, directory)
        after = datetime.now(tz=UTC)
        context = {
            "dataset_fingerprint": "ds1",
            "evaluation_created_at": utc(2026, 8, 1).isoformat(),
            "training_cutoff": utc(2026, 7, 12, 23).isoformat(),
            "evaluation_id": "evaluation-fixed",
            "source_kind": "live",
            "source_set_json": '["nws"]',
            "feature_set_json": "[]",
            "semantics": {"temp_c": "inst"},
            "window": "expanding",
            "code_version": "code1",
            "config_fingerprint": "cfg1",
        }
        payload = {
            "hourly.temp_c.24-48h": {
                "method_id": "inverse_mse",
                "reason": "lowest backtest MAE among promotable common-case methods",
                "evaluation_id": "evaluation-fixed",
                "dataset_fingerprint": "ds1",
                "code_version": "code1",
                "n": 288,
                "mae": 1.0,
                "loss": 1.0,
                "truth_semantics": "inst",
                "retained": False,
                "carried_forward": False,
                "training_cutoff": utc(2026, 7, 12, 23).isoformat(),
            }
        }
        expected = ModelRelease.create(
            dataset="ds1",
            configuration="cfg1",
            evaluation_ids=("evaluation-fixed",),
            evaluation_contexts=(context,),
            training_cutoff=utc(2026, 7, 12, 23),
            selections=payload,
        )
        actual = json.loads(
            (
                config.artifacts_dir / "releases" / f"{expected.release_id}.json"
            ).read_text()
        )
        assert {value.release_id for value in selected.values()} == {
            expected.release_id
        }
        assert actual["evaluation_contexts"] == [context]
        assert actual["selections"] == payload
        assert actual["training_cutoff"] == "2026-07-12T23:00:00+00:00"
        assert before <= datetime.fromisoformat(actual["promoted_at"]) <= after
        assert select_methods(config, directory) == selected

    def test_context_order_survives_release_serialization(self, tmp_path):
        from dataclasses import asdict

        from grounded_weather_forecast.serve.evidence import evaluation_contexts

        scores = near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse")
        contexts = evaluation_contexts([scores])
        expected_context = {
            "evaluation_id": "eval",
            "source_kind": "live",
            "source_set_json": "[]",
            "feature_set_json": "[]",
            "semantics": {"temp_c": "inst"},
            "window": "expanding",
            "code_version": "code1",
            "config_fingerprint": "cfg1",
        }
        expected_context.update(
            dataset_fingerprint="ds1", evaluation_created_at=utc(2026, 8, 1).isoformat()
        )
        assert list(contexts[0]) == list(expected_context)
        kwargs = dict(
            dataset="ds1",
            configuration="cfg1",
            evaluation_ids=("eval",),
            training_cutoff=None,
            selections={},
            promoted_at=utc(2026, 8, 1),
        )
        actual = ModelRelease.create(evaluation_contexts=contexts, **kwargs)
        expected = ModelRelease.create(
            evaluation_contexts=(expected_context,), **kwargs
        )
        path = actual.write(tmp_path)
        assert actual.release_id == expected.release_id
        assert path.read_text() == json.dumps(asdict(expected), indent=2)
        assert actual.write(tmp_path).read_bytes() == path.read_bytes()

    @pytest.mark.parametrize(
        "column,value", [("semantics", "mean"), ("feature_set_json", '["other"]')]
    )
    def test_conflicting_evaluation_is_excluded(self, column, value, caplog):
        scores = near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse")
        changed = scores.with_columns(pl.lit(value).alias(column))
        assert _evaluation_contexts([scores, changed]) == ()
        assert "Ignoring conflicting evaluation evidence: eval" in caplog.text
        assert _evaluation_contexts([pl.concat([scores, changed])]) == ()


class TestSelectMethods:
    @pytest.mark.parametrize(
        "gate",
        [
            "seq_e_below_threshold",
            "seq_no_matrix",
            "missing_reference",
            "mcs_not_separated",
        ],
    )
    def test_reference_fallback_reason_survives_release_serialization(
        self, tmp_path, monkeypatch, gate
    ):
        config = scored_config(tmp_path)
        original = selection_module.slice_winners

        def gated(*args, **kwargs):
            return original(*args, **kwargs).with_columns(
                pl.lit("eligibility").alias("gate"),
                pl.lit(gate).alias("decision_gate"),
                pl.lit(True).alias("board_minimum_ineligible"),
                pl.lit("pooled_D3-10").alias("evidence_scope"),
            )

        monkeypatch.setattr(selection_module, "slice_winners", gated)
        selections = select_methods(config, config.dataset.dir / "scores")
        assert selections
        expected = (
            f"reference fallback: {gate} (gated on pooled D3-10 evidence); "
            "board minimum excluded by eligibility requirements"
        )
        assert all(c.reason == expected for c in selections.values())
        releases = [
            json.loads(p.read_text())
            for p in (config.artifacts_dir / "releases").glob("*.json")
        ]
        assert releases
        assert all(r["selections"] for r in releases)
        assert all(
            choice["reason"] == expected
            for r in releases
            for choice in r["selections"].values()
        )

    @pytest.mark.parametrize(
        "gate,fragment",
        [
            (None, "lowest backtest MAE"),
            ("eligibility", "excluded by eligibility"),
            ("pooled_D3-10", "gated on pooled D3-10"),
        ],
    )
    def test_winner_reason_distinguishes_non_fallback_gates(self, gate, fragment):
        reason = selection_module._winner_reason({"gate": gate})
        assert fragment in reason
        assert "reference fallback" not in reason

    def test_winner_reason_names_the_selection_metric(self):
        reason = selection_module._winner_reason({"gate": None, "variable": "pop"})
        assert reason.startswith("lowest backtest Brier among")
        assert "MAE" not in reason

    def test_winner_per_slice(self, tmp_path):
        config = scored_config(tmp_path)
        selections = select_methods(config, config.dataset.dir / "scores")
        assert selections
        verdicts = set()
        for (product, variable, _bucket), chosen in selections.items():
            assert product == "hourly"
            assert variable == "temp_c"
            assert chosen.n > 0
            assert chosen.mae is not None
            # The sampler draws 24-row blocks: a slice with fewer than eight
            # of them is thin, however many clock days its rows touch.
            thin = chosen.n // 24 < MIN_BLOCKS
            verdicts.add(thin)
            if thin:
                assert chosen.reason == "reference fallback: mcs_thin_matrix"
            else:
                assert "lowest backtest MAE" in chosen.reason
        assert verdicts == {False, True}  # the fixture exercises both sides
        # grounding removes alpha's +3C bias, so it must win somewhere
        assert any(c.method_id == "grounded_equal_weight" for c in selections.values())
        assert all(c.evaluation_id for c in selections.values())
        assert all(c.release_id for c in selections.values())
        assert list((config.artifacts_dir / "releases").glob("*.json"))
        assert not (config.artifacts_dir / "active_release.json").exists()

    def test_config_pin_overrides(self, tmp_path):
        config = scored_config(
            tmp_path,
            extra='\n[predict.methods]\n"hourly.temp_c" = "best_provider"\n',
        )
        selections = select_methods(config, config.dataset.dir / "scores")
        assert {c.method_id for c in selections.values()} == {"best_provider"}
        assert all(c.reason == "pinned in config" for c in selections.values())

    def test_report_frame(self, tmp_path):
        config = scored_config(tmp_path)
        report = selection_report(select_methods(config, config.dataset.dir / "scores"))
        assert set(report.columns) >= {
            "product",
            "variable",
            "lead_bucket",
            "method_id",
            "reason",
        }

    def test_no_scores_is_empty(self, tmp_path):
        config = write_config(tmp_path)
        assert select_methods(config, tmp_path / "nothing") == {}

    def test_historical_issue_rejects_future_evaluation(self, tmp_path):
        config = scored_config(tmp_path)
        as_of = utc(2026, 1, 1) - timedelta(days=1)
        assert select_methods(config, config.dataset.dir / "scores", as_of=as_of) == {}

    def test_historical_issue_loads_release_that_already_existed(self, tmp_path):
        config = scored_config(tmp_path)
        promoted = select_methods(config, config.dataset.dir / "scores")
        pointer = config.artifacts_dir / "active_release.json"
        pointer.write_text('{"release_id": "do-not-move"}', encoding="utf-8")
        restored = select_methods(
            config,
            config.dataset.dir / "scores",
            as_of=datetime.now(tz=UTC) + timedelta(minutes=1),
        )
        assert restored
        assert {choice.release_id for choice in restored.values()} == {
            choice.release_id for choice in promoted.values()
        }
        assert json.loads(pointer.read_text(encoding="utf-8"))["release_id"] == (
            "do-not-move"
        )

    def test_new_targeted_evaluation_updates_only_its_slice(self, tmp_path):
        config = scored_config(tmp_path)
        scores_dir = config.dataset.dir / "scores"
        original = load_scores(next(scores_dir.glob("scores_*.parquet")))
        original_evaluation = str(original["evaluation_id"][0])
        target_bucket = str(original["lead_bucket"].unique().sort()[0])
        targeted = original.filter(pl.col("lead_bucket") == target_bucket).with_columns(
            pl.lit("targeted-evaluation").alias("evaluation_id"),
            (pl.col("evaluation_created_at") + pl.duration(hours=1)).alias(
                "evaluation_created_at"
            ),
        )
        write_scores(targeted, scores_dir / "scores_hourly_live_targeted.parquet")

        selections = select_methods(config, scores_dir)
        assert selections[("hourly", "temp_c", target_bucket)].evaluation_id == (
            "targeted-evaluation"
        )
        assert {
            selected.evaluation_id
            for key, selected in selections.items()
            if key[2] != target_bucket
        } == {original_evaluation}

    def test_challenger_only_evaluation_is_ignored_for_promotion(self, tmp_path):
        config = scored_config(tmp_path)
        scores_dir = config.dataset.dir / "scores"
        original = load_scores(next(scores_dir.glob("scores_*.parquet")))
        original_evaluation = str(original["evaluation_id"][0])
        challenger_only = original.filter(
            pl.col("method_id") == "grounded_equal_weight"
        ).with_columns(
            pl.lit("challenger-only").alias("evaluation_id"),
            (pl.col("evaluation_created_at") + pl.duration(hours=1)).alias(
                "evaluation_created_at"
            ),
        )
        write_scores(
            challenger_only, scores_dir / "scores_hourly_live_challenger.parquet"
        )

        selections = select_methods(config, scores_dir)
        assert {selected.evaluation_id for selected in selections.values()} == {
            original_evaluation
        }

    def test_no_complete_reference_evaluation_fails_closed(self, tmp_path):
        config = scored_config(tmp_path)
        scores_dir = config.dataset.dir / "scores"
        path = next(scores_dir.glob("scores_*.parquet"))
        challenger_only = load_scores(path).filter(
            pl.col("method_id") == "grounded_equal_weight"
        )
        path.unlink()
        write_scores(challenger_only, scores_dir / "scores_hourly_live_partial.parquet")
        assert select_methods(config, scores_dir) == {}

    def test_structurally_invalid_release_is_ignored(self, tmp_path):
        config = scored_config(tmp_path)
        releases = config.artifacts_dir / "releases"
        releases.mkdir(parents=True, exist_ok=True)
        (releases / "broken.json").write_text(
            '{"config_fingerprint": "present-but-incomplete"}',
            encoding="utf-8",
        )

        assert select_methods(config, config.dataset.dir / "scores")


class TestMethodFor:
    def test_falls_back_explicitly(self, tmp_path):
        config = write_config(tmp_path)
        chosen = method_for({}, "hourly", "temp_c", "0-1h", config)
        assert chosen.method_id == DEGRADED_METHOD == "grounded_equal_weight"
        assert "no backtest evidence" in chosen.reason
        assert chosen.release_id is None

    @pytest.mark.parametrize(
        ("product", "variable"), [("hourly", "pop"), ("daily", "pop")]
    )
    def test_pop_keeps_the_fit_free_fallback(self, tmp_path, product, variable):
        """The wet-evidence guard owns rain's degraded policy."""
        config = write_config(tmp_path)
        chosen = method_for({}, product, variable, "0-1h", config)
        assert chosen.method_id == FALLBACK_METHOD == "equal_weight"

    @pytest.mark.parametrize(
        ("product", "variable"), [("hourly", "precip_mm"), ("daily", "precip_sum_mm")]
    )
    def test_rain_amounts_fall_back_to_the_orographic_scale(
        self, tmp_path, product, variable
    ):
        plain = write_config(tmp_path)
        config = write_config(
            tmp_path,
            extra_toml="[precipitation.orographic_prior]\nscale = 1.24\neffective_at = 2026-12-01T08:00:00Z\n",
        )
        effective = datetime.fromisoformat("2026-12-01T08:00:00Z")
        before = effective - timedelta(seconds=1)
        assert (
            method_for(
                {}, product, variable, "0-1h", plain, issue_time=effective
            ).method_id
            == FALLBACK_METHOD
        )
        assert (
            method_for(
                {}, product, variable, "0-1h", config, issue_time=before
            ).method_id
            == FALLBACK_METHOD
        )
        chosen = method_for({}, product, variable, "0-1h", config, issue_time=effective)
        assert chosen.method_id == RAIN_AMOUNT_METHOD == "orographic_equal_weight"
        assert chosen.release_id is None

    def test_fallback_chain_ends_at_the_fit_free_mean(self):
        assert fallback_chain("pressure_sea_hpa") == (DEGRADED_METHOD, FALLBACK_METHOD)
        assert fallback_chain("precip_mm") == (FALLBACK_METHOD,)
        assert fallback_chain("precip_mm", rain_prior_available=True) == (
            RAIN_AMOUNT_METHOD,
            FALLBACK_METHOD,
        )
        assert fallback_chain("pop") == (FALLBACK_METHOD,)
        assert degraded_method_for("temp_max_c") == DEGRADED_METHOD

    def test_pin_wins_over_scores(self, tmp_path):
        config = write_config(
            tmp_path, extra_toml='\n[predict.methods]\n"hourly.temp_c" = "gbm"\n'
        )
        selections = {("hourly", "temp_c", "0-1h"): Selection("equal_weight", "x")}
        assert (
            method_for(selections, "hourly", "temp_c", "0-1h", config).method_id
            == "gbm"
        )

    def test_matching_pin_preserves_release_provenance(self, tmp_path):
        config = write_config(
            tmp_path, extra_toml='\n[predict.methods]\n"hourly.temp_c" = "gbm"\n'
        )
        promoted = Selection(
            "gbm",
            "promoted",
            n=100,
            mae=1.0,
            evaluation_id="eval-r",
            dataset_fingerprint="dataset-r",
            release_id="release-r",
            code_version="0.4.0+implementation",
            retained=True,
        )

        chosen = method_for(
            {("hourly", "temp_c", "0-1h"): promoted},
            "hourly",
            "temp_c",
            "0-1h",
            config,
        )

        assert chosen.pinned
        assert not chosen.retained
        assert chosen.release_id == "release-r"
        assert chosen.evaluation_id == "eval-r"
        assert chosen.code_version == "0.4.0+implementation"

    def test_unknown_bucket_falls_back(self, tmp_path):
        config = write_config(tmp_path)
        assert (
            method_for({}, "hourly", "temp_c", None, config).method_id
            == DEGRADED_METHOD
        )


class TestScoresProvenance:
    def test_reads_both_kinds_separately(self, tmp_path):
        config = scored_config(tmp_path)
        synthetic = synthetic_hourly_matrix(days=25, source_kind="synthetic")
        scores = run_backtest(
            synthetic,
            BacktestRequest(
                variables=(hourly_variable("temp_c"),), methods=("equal_weight",)
            ),
            config,
        )
        write_scores(
            scores, scores_path(config.dataset.dir / "scores", "hourly", "synthetic")
        )
        selections = select_methods(config, config.dataset.dir / "scores")
        # both files load without a MixedProvenanceError
        assert selections
        live_evaluation = pl.read_parquet(
            scores_path(config.dataset.dir / "scores", "hourly", "live")
        )["evaluation_id"][0]
        assert {choice.evaluation_id for choice in selections.values()} == {
            live_evaluation
        }
        assert isinstance(
            pl.read_parquet(
                scores_path(config.dataset.dir / "scores", "hourly", "synthetic")
            ),
            pl.DataFrame,
        )
        assert utc(2026, 1, 1)  # sanity: fixture epoch unchanged


def test_release_eligibility_uses_implementation_not_promotion_age(tmp_path):
    import json

    from grounded_weather_forecast.evaluation import config_fingerprint

    config = write_config(tmp_path)
    releases = config.artifacts_dir / "releases"
    releases.mkdir(parents=True)
    release_context = {
        "evaluation_id": "eval-v1",
        "source_kind": "live",
        "source_set_json": json.dumps(["nws", "ecmwf"]),
        "feature_set_json": json.dumps(["lead_bucket"]),
        "semantics": {"temp_c": "inst"},
        "window": "expanding",
        "code_version": "0.4.0+implementation-v1",
        "config_fingerprint": config_fingerprint(config),
    }
    release = {
        "release_id": "release-old-but-active",
        "promoted_at": "2020-01-01T00:00:00+00:00",
        "dataset_fingerprint": "old-dataset",
        "config_fingerprint": config_fingerprint(config),
        "evaluation_contexts": [release_context],
        "selections": {
            "hourly.temp_c.0-1h": {
                "method_id": "gbm",
                "evaluation_id": "eval-v1",
                "code_version": "0.4.0+implementation-v1",
            }
        },
    }
    (releases / "release-old-but-active.json").write_text(
        json.dumps(release), encoding="utf-8"
    )
    key = ("hourly", "temp_c", "0-1h")
    matching = {
        key: Selection(
            "gbm",
            "won",
            evaluation_id="eval-current",
            code_version="0.4.0+implementation-v1",
        )
    }
    changed = {
        key: Selection(
            "gbm",
            "won",
            evaluation_id="eval-current",
            code_version="0.4.0+implementation-v2",
        )
    }
    current_contexts = (
        release_context
        | {
            "evaluation_id": "eval-current",
            "source_set_json": json.dumps(["ecmwf", "nws"]),
        },
    )

    assert _eligible_release_ids(config, matching, current_contexts)[
        (*key, "gbm")
    ] == frozenset({"release-old-but-active"})
    assert not _eligible_release_ids(config, changed, current_contexts)[(*key, "gbm")]
    current_winner = {key: replace(matching[key], method_id="new-winner")}
    candidate_cohorts = _eligible_release_ids(
        config, current_winner, current_contexts, candidates={key: (matching[key],)}
    )
    assert candidate_cohorts[(*key, "new-winner")] == frozenset()
    assert candidate_cohorts[(*key, "gbm")] == frozenset({"release-old-but-active"})
    assert not _eligible_release_ids(
        config, current_winner, current_contexts, candidates={key: (changed[key],)}
    )[(*key, "gbm")]


def test_release_eligibility_rejects_incompatible_evaluation_context(tmp_path):
    import json

    from grounded_weather_forecast.evaluation import config_fingerprint

    config = write_config(tmp_path)
    releases = config.artifacts_dir / "releases"
    releases.mkdir(parents=True)
    release = {
        "release_id": "release-old-context",
        "promoted_at": "2020-01-01T00:00:00+00:00",
        "dataset_fingerprint": "old-dataset",
        "config_fingerprint": config_fingerprint(config),
        "evaluation_contexts": [
            {
                "evaluation_id": "eval-old",
                "source_kind": "live",
                "source_set_json": json.dumps(["nws", "ecmwf"]),
                "feature_set_json": json.dumps(["lead_bucket"]),
                "semantics": {"temp_c": "inst"},
                "code_version": "implementation",
            }
        ],
        "selections": {
            "hourly.temp_c.0-1h": {
                "method_id": "gbm",
                "evaluation_id": "eval-old",
                "code_version": "implementation",
            }
        },
    }
    (releases / "release-old-context.json").write_text(
        json.dumps(release), encoding="utf-8"
    )
    key = ("hourly", "temp_c", "0-1h")
    selected = {
        key: Selection(
            "gbm",
            "won",
            evaluation_id="eval-current",
            code_version="implementation",
        )
    }

    def eligible(
        *,
        sources=("nws", "ecmwf"),
        features=("lead_bucket",),
        semantic="inst",
        present=True,
    ):
        contexts = (
            {
                "evaluation_id": "eval-current",
                "source_kind": "live",
                "source_set_json": json.dumps(sources),
                "feature_set_json": json.dumps(features),
                "semantics": {"temp_c": semantic},
                "code_version": "implementation",
            },
        )
        return _eligible_release_ids(config, selected, contexts if present else ())[
            (*key, "gbm")
        ]

    assert eligible() == frozenset({"release-old-context"})
    assert not eligible(sources=("nws", "gfs"))
    assert not eligible(features=("lead_bucket", "ens__temp_c__spread"))
    assert not eligible(semantic="mean")
    assert not eligible(present=False)


def test_selection_and_historical_replay_bind_requested_truth_semantics(tmp_path):
    config = scored_config(tmp_path)
    scores_dir = config.dataset.dir / "scores"
    matrix = synthetic_hourly_matrix(days=25, biases={"alpha": 3.0})
    mean_scores = run_backtest(
        matrix,
        BacktestRequest(
            variables=(hourly_variable("temp_c"),),
            methods=(
                "equal_weight",
                "grounded_equal_weight",
                "best_provider",
                "damped_grounded_equal_weight",
            ),
            semantics=TruthSemantics.INTERVAL_MEAN,
        ),
        config,
    )
    write_scores(mean_scores, scores_dir / "scores_hourly_live_mean.parquet")

    instantaneous = select_methods(
        config,
        scores_dir,
        semantics={"temp_c": TruthSemantics.INSTANTANEOUS},
    )
    interval_mean = select_methods(
        config,
        scores_dir,
        semantics={"temp_c": TruthSemantics.INTERVAL_MEAN},
    )

    assert {choice.truth_semantics for choice in instantaneous.values()} == {"inst"}
    assert {choice.truth_semantics for choice in interval_mean.values()} == {"mean"}
    assert {choice.release_id for choice in instantaneous.values()} != {
        choice.release_id for choice in interval_mean.values()
    }
    restored = select_methods(
        config,
        scores_dir,
        as_of=datetime.now(tz=UTC) + timedelta(minutes=1),
        semantics={"temp_c": TruthSemantics.INSTANTANEOUS},
    )
    assert {choice.release_id for choice in restored.values()} == {
        choice.release_id for choice in instantaneous.values()
    }


def test_historical_release_requires_current_implementation(tmp_path):
    import json

    config = scored_config(tmp_path)
    promoted = select_methods(config, config.dataset.dir / "scores")
    release_id = next(iter({choice.release_id for choice in promoted.values()}))
    assert release_id is not None
    release_path = config.artifacts_dir / "releases" / f"{release_id}.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    for selection in release["selections"].values():
        selection["code_version"] = "0.4.0+retired-implementation"
    for context in release["evaluation_contexts"]:
        context["code_version"] = "0.4.0+retired-implementation"
    release_path.write_text(json.dumps(release), encoding="utf-8")

    restored = select_methods(
        config,
        config.dataset.dir / "scores",
        as_of=datetime.now(tz=UTC) + timedelta(minutes=1),
    )

    assert restored == {}


def test_selection_positional_fields_keep_their_original_meaning():
    chosen = Selection("gbm", "won", 100, 1.25, "eval", "dataset", "release")

    assert chosen.n == 100
    assert chosen.mae == 1.25
    assert chosen.evaluation_id == "eval"
    assert chosen.dataset_fingerprint == "dataset"
    assert chosen.release_id == "release"
    assert not chosen.pinned


class TestNoEvidenceReason:
    """Degradation must name its cause: cold start vs invalidated evidence."""

    def _live_scores_row(self, dataset_fp, config_fp):
        import json as _json

        from grounded_weather_forecast.backtest.scores import SCORES_SCHEMA
        from grounded_weather_forecast.timeutil import utc

        issue = utc(2026, 3, 22, 12)
        return pl.DataFrame(
            {
                "issue_time": [issue],
                "valid_time": [issue],
                "lead_hours": [24.0],
                "lead_bucket": ["24-48h"],
                "method_id": ["equal_weight"],
                "variable": ["temp_c"],
                "product": ["hourly"],
                "source_kind": ["live"],
                "evaluation_id": ["eval1"],
                "evaluation_created_at": [issue],
                "dataset_fingerprint": [dataset_fp],
                "source_set_json": [_json.dumps(["nws"])],
                "feature_set_json": [_json.dumps(["lead_bucket"])],
                "semantics": ["inst"],
                "code_version": ["test"],
                "config_fingerprint": [config_fp],
                "window": ["expanding"],
                "fold_origin": [issue],
                "y_pred": [1.0],
                "y_true": [1.0],
                "quantile_levels_json": ["[]"],
                "quantiles_json": [None],
                "prediction_overflow": [False],
            }
        ).cast(SCORES_SCHEMA)

    def test_cold_start(self, tmp_path):
        from grounded_weather_forecast.serve.selection import no_evidence_reason

        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        assert "cold start" in no_evidence_reason(config, scores_dir)

    def test_fingerprint_changed_after_rebuild(self, tmp_path):
        from grounded_weather_forecast.serve.selection import no_evidence_reason

        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        stale = self._live_scores_row(
            "oldfingerprint00", selection_module.config_fingerprint(config)
        ).with_columns(pl.lit(selection_module.code_identity()).alias("code_version"))
        stale.write_parquet(scores_dir / "scores_hourly_live_expanding.parquet")
        reason = no_evidence_reason(config, scores_dir)
        assert "fingerprint changed" in reason
        assert "re-run" in reason

    def test_config_changed(self, tmp_path):
        from grounded_weather_forecast.evaluation import dataset_fingerprint
        from grounded_weather_forecast.serve.selection import no_evidence_reason

        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        stale = self._live_scores_row(
            dataset_fingerprint(config), "oldconfig0000000"
        ).with_columns(pl.lit(selection_module.code_identity()).alias("code_version"))
        stale.write_parquet(scores_dir / "scores_hourly_live_expanding.parquet")
        assert "config changed" in no_evidence_reason(config, scores_dir)

    def test_implementation_changed(self, tmp_path):
        from grounded_weather_forecast.evaluation import (
            config_fingerprint,
            dataset_fingerprint,
        )
        from grounded_weather_forecast.serve.selection import no_evidence_reason

        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        stale = self._live_scores_row(
            dataset_fingerprint(config), config_fingerprint(config)
        )
        stale.write_parquet(scores_dir / "scores_hourly_live_expanding.parquet")
        assert "implementation changed" in no_evidence_reason(config, scores_dir)

    def test_synthetic_only_evidence(self, tmp_path):
        from grounded_weather_forecast.serve.selection import no_evidence_reason

        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        synthetic = self._live_scores_row("any", "any").with_columns(
            pl.lit("synthetic").alias("source_kind")
        )
        synthetic.write_parquet(
            scores_dir / "scores_hourly_synthetic_expanding.parquet"
        )
        assert "no live backtest evidence" in no_evidence_reason(config, scores_dir)


class TestForecastStatusReason:
    def test_round_trips_and_tolerates_absence(self):
        from grounded_weather_forecast.serve.schema import Forecast

        forecast = Forecast(
            schema_version=2,
            issued_at="2026-03-22T12:00:00+00:00",
            latitude=34.0,
            longitude=-117.0,
            dataset_fingerprint="fp",
            sources=[],
            observation_at=None,
            minutely=[],
            hourly=[],
            daily=[],
            status="degraded",
            status_reason="cold start: no backtest scores exist yet",
        )
        loaded = Forecast.from_json(forecast.to_json())
        assert loaded.status_reason == forecast.status_reason
        legacy = forecast.to_json().replace(
            '"status_reason": "cold start: no backtest scores exist yet",', ""
        )
        assert Forecast.from_json(legacy).status_reason is None


def daily_pool_scores(created, n_times=9):
    """Far daily buckets, each scored at the requested number of valid times.

    Nine dates a bucket pool to 27: nine 3-day bootstrap blocks, above the
    MCS floor of eight, while each fine bucket alone (three blocks) is thin.
    """
    rng = np.random.default_rng(31)
    methods = (
        "inverse_mse",
        "equal_weight",
        "best_provider",
        "damped_grounded_equal_weight",
    )
    rows = []
    for bucket_index, bucket in enumerate(("D3-4", "D5-7", "D8-10")):
        for step in range(n_times):
            valid = utc(2026, 7, 3) + timedelta(days=bucket_index * n_times + step)
            truth = 30.0 + rng.normal(0.0, 0.1)
            for method in methods:
                offset = 0.05 if method == "inverse_mse" else 5.0
                rows.append(
                    {
                        "method_id": method,
                        "variable": "temp_max_c",
                        "product": "daily",
                        "source_kind": "live",
                        "evaluation_id": "evalpool",
                        "evaluation_created_at": created,
                        "dataset_fingerprint": "ds1",
                        "source_set_json": "[]",
                        "feature_set_json": "[]",
                        "semantics": "inst",
                        "code_version": "code1",
                        "config_fingerprint": "cfg1",
                        "window": "expanding",
                        "fold_origin": created,
                        "issue_time": utc(2026, 7, 1),
                        "valid_time": valid,
                        "lead_hours": 24.0 * (4 + bucket_index * 3),
                        "lead_bucket": bucket,
                        "y_pred": truth + offset + rng.normal(0.0, 0.05),
                        "y_true": truth,
                        "quantile_levels_json": "[]",
                        "quantiles_json": None,
                        "prediction_overflow": False,
                    }
                )
    return pl.DataFrame(rows).cast(SCORES_SCHEMA)


class TestPooledDailySelection:
    @pytest.mark.parametrize("overflow_method", [None, "inverse_mse", "equal_weight"])
    def test_far_buckets_serve_through_the_pool(
        self, tmp_path, monkeypatch, overflow_method
    ):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        monkeypatch.setattr(
            selection_module, "dataset_fingerprint", lambda _config: "ds1"
        )
        monkeypatch.setattr(
            selection_module, "config_fingerprint", lambda _config: "cfg1"
        )
        monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")
        board = daily_pool_scores(utc(2026, 8, 1))
        overflowed_row = (
            (pl.col("method_id") == (overflow_method or ""))
            & (pl.col("lead_bucket") == "D8-10")
            & (pl.col("valid_time") == pl.col("valid_time").max())
        )
        board = board.with_columns(
            overflowed_row.alias("prediction_overflow"),
            pl.when(overflowed_row)
            .then(None)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        write_scores(board, scores_path(scores_dir, "daily", "live"))
        selections = select_methods(config, scores_dir)
        for bucket in ("D3-4", "D5-7", "D8-10"):
            chosen = selections[("daily", "temp_max_c", bucket)]
            if overflow_method == "inverse_mse":
                assert chosen.method_id in (
                    "equal_weight",
                    "best_provider",
                    "damped_grounded_equal_weight",
                )
                if bucket == "D8-10":
                    # The overflowed leader is unranked on its own board, so
                    # the slice leader is a reference: it needs no pooled gate.
                    assert "pooled D3-10" not in chosen.reason
                    assert chosen.n == 9
                    continue
            else:
                assert chosen.method_id == "inverse_mse"
            assert "pooled D3-10" in chosen.reason
            assert chosen.n == 27  # pooled evidence, not the fine bucket's 9

    @pytest.mark.parametrize("rule", ["mcs", "seq_mcs"])
    @pytest.mark.parametrize("with_healthy_fallback", [False, True])
    def test_far_bucket_pools_when_a_present_reference_stays_below_floors(
        self, tmp_path, monkeypatch, rule, with_healthy_fallback
    ):
        refs = (
            ["equal_weight", "best_provider"]
            if with_healthy_fallback
            else ["equal_weight"]
        )
        config = write_config(
            tmp_path,
            extra_toml=(
                f'\n[promotion]\nrule = "{rule}"\n'
                f"[promotion.references]\ntemp_max_c = {json.dumps(refs)}\n"
            ),
        )
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        method = pl.col("method_id")
        fine = pl.col("lead_bucket") == "D3-4"
        step = (pl.col("valid_time") - utc(2026, 7, 3)).dt.total_days()
        short = (method == "equal_weight") & fine & (step >= 6)
        scores = daily_pool_scores(utc(2026, 8, 1), n_times=12).with_columns(
            (short & (step == 6)).alias("prediction_overflow"),
            pl.when(short).then(None).otherwise(pl.col("y_pred")).alias("y_pred"),
        )
        directory = config.dataset.dir / "scores"
        write_scores(scores, scores_path(directory, "daily", "live"))
        chosen = selection_module.promote_methods(config, directory).selections[
            ("daily", "temp_max_c", "D3-4")
        ]
        assert chosen.method_id == "inverse_mse"
        assert "gated on pooled D3-10 evidence" in chosen.reason
        assert chosen.n == 36

        for unavailable in (
            scores.filter(~(fine & (method == "equal_weight"))),
            scores.filter(fine),
        ):
            winners = slice_winners(
                leaderboard(unavailable),
                unavailable,
                rule=rule,
                promotion=config.promotion,
            ).filter(fine)
            assert winners.select(
                "method_id", "decision_gate", "evidence_scope"
            ).rows() == (
                [("best_provider", "missing_reference", "slice")]
                if with_healthy_fallback
                else []
            )

    def test_thin_pooled_reference_keeps_prior_approvals(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)
        directory = config.dataset.dir / "scores"
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        prior_scores = daily_pool_scores(utc(2026, 8, 1))
        write_scores(
            prior_scores,
            scores_path(directory, "daily", "live", "expanding", "evalpool"),
        )
        prior = selection_module.promote_methods(config, directory)
        assert len(prior.selections) == 3
        assert {choice.method_id for choice in prior.selections.values()} == {
            "inverse_mse"
        }

        overflow = (pl.col("method_id") == "equal_weight") & (
            pl.col("lead_bucket") == "D8-10"
        )
        latest = prior_scores.with_columns(
            pl.lit("latest").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 2)).alias("evaluation_created_at"),
            overflow.alias("prediction_overflow"),
            pl.when(overflow).then(None).otherwise(pl.col("y_pred")).alias("y_pred"),
        )
        write_scores(
            latest, scores_path(directory, "daily", "live", "expanding", "latest")
        )
        report = slice_winners(leaderboard(latest), latest, rule="mcs")
        assert set(report["decision_gate"]) == {"reference_overflow"}
        assert set(report["evidence_scope"]) == {"pooled_D3-10"}
        current = selection_module.promote_methods(config, directory)
        assert current.approval_id == prior.approval_id
        assert current.selections == prior.selections

    @pytest.mark.parametrize("rule", ["mcs", "seq_mcs"])
    def test_missing_pooled_reference_keeps_fine_bucket_deferral(
        self, tmp_path, monkeypatch, rule
    ):
        config = write_config(tmp_path, extra_toml=f'\n[promotion]\nrule = "{rule}"\n')
        directory = config.dataset.dir / "scores"
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        key = ("daily", "temp_max_c", "D3-4")
        # 24 dates: a restored D3-4 matrix is eight 3-day blocks, enough to
        # attribute its shortfall to overflow rather than to a thin matrix.
        prior_scores = daily_pool_scores(utc(2026, 8, 1), n_times=24)
        write_scores(
            prior_scores,
            scores_path(directory, "daily", "live", "expanding", "evalpool"),
        )
        prior = selection_module.promote_methods(config, directory).selections[key]
        assert prior.method_id == "inverse_mse"

        fine = pl.col("lead_bucket") == "D3-4"
        reference = pl.col("method_id") == "equal_weight"
        step = (pl.col("valid_time") - utc(2026, 7, 3)).dt.total_days() % 12
        # Restoring flagged cases gives 24/24 in D3-4 but only 48/72 in the pool.
        overflow = reference & ((fine & (step >= 7)) | (~fine & (step < 6)))
        abstained = reference & ~fine & (step >= 6)
        latest = prior_scores.with_columns(
            pl.lit("latest").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 2)).alias("evaluation_created_at"),
            overflow.alias("prediction_overflow"),
            pl.when(overflow | abstained)
            .then(None)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        store = EProcessStore(tmp_path / "report-eprocess.json", "cfg1", "code1")
        report = slice_winners(
            leaderboard(latest), latest, rule=rule, eprocess_store=store
        ).filter(fine)
        assert report.select("decision_gate", "evidence_scope").rows() == [
            ("reference_overflow", "slice")
        ]
        write_scores(
            latest, scores_path(directory, "daily", "live", "expanding", "latest")
        )
        current = selection_module.promote_methods(config, directory).selections[key]
        # Sibling buckets can create a release while D3-4 keeps its original evidence.
        assert replace(current, release_id=prior.release_id) == prior

    @pytest.mark.parametrize(
        ("rule", "no_matrix", "decision_gate"),
        [
            ("mcs", False, "mcs_thin_matrix"),
            ("mcs", True, "mcs_no_matrix"),
            ("seq_mcs", True, "seq_no_matrix"),
        ],
    )
    def test_missing_pooled_reference_keeps_fine_matrix_verdict(
        self, tmp_path, rule, no_matrix, decision_gate
    ):
        fine = pl.col("lead_bucket") == "D3-4"
        method = pl.col("method_id")
        day = (pl.col("valid_time") - utc(2026, 7, 3)).dt.total_days()
        reference = method == "equal_weight"
        # The candidate and this reference share six fine-bucket cases. Mark
        # the reference's predictions as overflowed to remove the matrix.
        overflow = pl.lit(no_matrix) & reference & fine & (day >= 2)
        abstained = (fine & (method == "inverse_mse") & (day >= 8)) | (
            reference & (~fine | (day < 2))
        )
        scores = daily_pool_scores(utc(2026, 8, 1), n_times=10).with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(abstained | overflow)
            .then(None)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        store = EProcessStore(tmp_path / "eprocess.json", "cfg1", "code1")
        pooled = pooled_daily_scores(
            {"product": "daily", "variable": "temp_max_c", "lead_bucket": "D3-4"},
            scores,
        )
        assert slice_winners(
            leaderboard(pooled), pooled, rule=rule, eprocess_store=store
        )["decision_gate"].to_list() == ["missing_reference"]

        report = slice_winners(
            leaderboard(scores), scores, rule=rule, eprocess_store=store
        ).filter(fine)
        assert report.select("decision_gate", "evidence_scope").rows() == [
            (decision_gate, "slice")
        ]

    def test_missing_pooled_reference_can_supply_the_only_healthy_fallback(self):
        reference = pl.col("method_id") == "equal_weight"
        step = (pl.col("valid_time") - utc(2026, 7, 3)).dt.total_days() % 5
        scores = daily_pool_scores(utc(2026, 8, 1), n_times=5).with_columns(
            (reference & (step == 1)).alias("prediction_overflow"),
            pl.when(reference & (step > 0))
            .then(None)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        board = leaderboard(scores)
        assert board["n_valid_times"].max() == 5
        assert slice_winners(board, scores, rule="mcs").select(
            "lead_bucket", "method_id", "decision_gate", "evidence_scope"
        ).rows() == [
            (bucket, "best_provider", "missing_reference", "pooled_D3-10")
            for bucket in ("D3-4", "D5-7", "D8-10")
        ]


def near_tie_scores(
    created,
    evaluation_id,
    best_method,
    *,
    rival_offset=1.05,
    n_times=288,
    spacing=timedelta(hours=1),
    seed=11,
):
    """One hourly 24-48h slice: `best_method` edges `inverse_mse`-vs-`cluster`.

    A shared per-time draw plays the weather (it cancels in the paired
    difference the retention SE is built on) and a small per-method draw
    supplies the idiosyncratic noise that gives the difference a real
    sampling variance. All three default references are present and clearly
    worse, keeping the MCS gate decisive so the winner is a true argmin pick.
    288 hourly times span twelve day-long bootstrap blocks (the MCS floor is
    eight) and exceed the 50 a 24-lag DM bandwidth needs.
    """
    rng = np.random.default_rng(seed)
    pair = ("inverse_mse", "cluster_equal_weight")
    references = ("equal_weight", "best_provider", "damped_grounded_equal_weight")
    rows = []
    for step in range(n_times):
        valid = utc(2026, 7, 1) + step * spacing
        truth = 25.0 + rng.normal(0.0, 0.1)
        shared_noise = rng.normal(0.0, 0.3)
        for method in pair + references:
            if method in references:
                offset = 5.0
            elif method == best_method:
                offset = 1.0
            else:
                offset = rival_offset
            offset += rng.normal(0.0, 0.15)
            rows.append(
                {
                    "method_id": method,
                    "variable": "temp_c",
                    "product": "hourly",
                    "source_kind": "live",
                    "evaluation_id": evaluation_id,
                    "evaluation_created_at": created,
                    "dataset_fingerprint": "ds1",
                    "source_set_json": "[]",
                    "feature_set_json": "[]",
                    "semantics": "inst",
                    "code_version": "code1",
                    "config_fingerprint": "cfg1",
                    "window": "expanding",
                    "fold_origin": created,
                    "issue_time": utc(2026, 7, 1),
                    "valid_time": valid,
                    "lead_hours": 30.0,
                    "lead_bucket": "24-48h",
                    "y_pred": truth + offset + shared_noise,
                    "y_true": truth,
                    "quantile_levels_json": "[]",
                    "quantiles_json": None,
                    "prediction_overflow": False,
                }
            )
    return pl.DataFrame(rows).cast(SCORES_SCHEMA)


def _pin_promotion_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selection_module, "dataset_fingerprint", lambda _: "ds1")
    monkeypatch.setattr(selection_module, "config_fingerprint", lambda _: "cfg1")
    monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")


def _write_product_scores(
    scores_dir: Path, product: str, name: str, day: int, winner: str
) -> None:
    scores = near_tie_scores(
        utc(2026, 8, day), name, winner, rival_offset=2.0
    ).with_columns(pl.lit('["nws"]').alias("source_set_json"))
    if product == "daily":
        scores = scores.with_columns(
            pl.lit("daily").alias("product"),
            pl.lit("temp_max_c").alias("variable"),
            pl.lit("D1").alias("lead_bucket"),
        )
    write_scores(scores, scores_path(scores_dir, product, "live", "expanding", name))


@pytest.mark.parametrize("completed", ["hourly", "daily"])
def test_partial_promotion_carries_excluded_incumbent_and_context(
    tmp_path, monkeypatch, completed
):
    config = write_config(tmp_path)
    scores_dir = tmp_path / "scores"
    _pin_promotion_identity(monkeypatch)
    _write_product_scores(scores_dir, "hourly", "hour-old", 1, "inverse_mse")
    _write_product_scores(scores_dir, "daily", "day-old", 1, "inverse_mse")
    original = select_methods(config, scores_dir)
    daily_key = ("daily", "temp_max_c", "D1")
    assert daily_key in original
    _write_product_scores(scores_dir, "hourly", "hour-new", 2, "cluster_equal_weight")
    _write_product_scores(
        scores_dir, "daily", "day-excluded", 2, "cluster_equal_weight"
    )
    promoted = select_methods(config, scores_dir, products=frozenset({completed}))
    hourly_key = ("hourly", "temp_c", "24-48h")
    updated, carried = (
        (hourly_key, daily_key) if completed == "hourly" else (daily_key, hourly_key)
    )
    expected = (
        {"hourly": "hour-new", "daily": "day-old"}
        if completed == "hourly"
        else {"hourly": "hour-old", "daily": "day-excluded"}
    )
    assert promoted[carried].method_id == original[carried].method_id
    assert promoted[carried].mae == original[carried].mae
    release = (
        config.artifacts_dir / "releases" / f"{promoted[daily_key].release_id}.json"
    )
    raw = json.loads(release.read_text())
    assert set(raw["evaluation_ids"]) == set(expected.values())
    assert {context["evaluation_id"] for context in raw["evaluation_contexts"]} == set(
        expected.values()
    )
    assert raw["selections"][".".join(carried)]["carried_forward"] is True
    assert raw["selections"][".".join(updated)]["carried_forward"] is False
    historical = select_methods(
        config, scores_dir, as_of=datetime.now(UTC) + timedelta(seconds=1)
    )
    assert historical[daily_key].evaluation_id == expected["daily"]
    assert historical[hourly_key].evaluation_id == expected["hourly"]
    # An empty promotion scope returns existing selections without a new release.
    before = set(release.parent.glob("*.json"))
    assert select_methods(config, scores_dir, products=frozenset()) == historical
    assert set(release.parent.glob("*.json")) == before
    monkeypatch.setattr(selection_module, "code_identity", lambda: "changed-code")
    assert select_methods(config, scores_dir, products=frozenset()) == {}


def test_full_promotion_marks_unchanged_evidence_carried_forward(tmp_path, monkeypatch):
    # Re-electing a slice from its unchanged evaluation reuses the prior
    # approval's evidence, even when another product forces a new release.
    config = write_config(tmp_path)
    scores_dir = tmp_path / "scores"
    _pin_promotion_identity(monkeypatch)
    _write_product_scores(scores_dir, "hourly", "hour-old", 1, "inverse_mse")
    _write_product_scores(scores_dir, "daily", "day-old", 1, "inverse_mse")
    daily_key = ("daily", "temp_max_c", "D1")
    hourly_key = ("hourly", "temp_c", "24-48h")
    original = select_methods(config, scores_dir)
    _write_product_scores(scores_dir, "hourly", "hour-new", 2, "cluster_equal_weight")
    promoted = select_methods(config, scores_dir)
    assert promoted[daily_key].evaluation_id == "day-old"
    assert promoted[daily_key].method_id == original[daily_key].method_id
    assert promoted[hourly_key].evaluation_id == "hour-new"
    release = (
        config.artifacts_dir / "releases" / f"{promoted[daily_key].release_id}.json"
    )
    stored = json.loads(release.read_text())["selections"]
    assert stored[".".join(daily_key)]["carried_forward"] is True
    assert stored[".".join(hourly_key)]["carried_forward"] is False


class TestIncumbentRetention:
    KEY = ("hourly", "temp_c", "24-48h")

    def test_a_re_election_elects_only_the_named_evaluations(
        self, tmp_path, monkeypatch
    ):
        """A skip's re-election promoted the newest evaluation sharing the
        identity, not the scores the skip had verified (2026-12-16 review)."""
        self._pin_fingerprints(monkeypatch)

        def promote(directory, **options):
            directory.mkdir()
            config = write_config(directory)
            scores_dir = directory / "scores"
            write_scores(
                near_tie_scores(
                    utc(2026, 8, 1), "recorded", "inverse_mse", rival_offset=2.0
                ),
                scores_path(scores_dir, "hourly", "live", "expanding", "recorded"),
            )
            newer = near_tie_scores(
                utc(2026, 8, 2), "newer", "cluster_equal_weight", rival_offset=2.0
            ).with_columns(pl.lit("rolling").alias("window"))
            write_scores(
                newer, scores_path(scores_dir, "hourly", "live", "rolling", "newer")
            )
            chosen = selection_module.promote_methods(
                config, scores_dir, **options
            ).selections[self.KEY]
            return chosen.method_id, chosen.evaluation_id

        assert promote(tmp_path / "newest") == ("cluster_equal_weight", "newer")
        named = promote(tmp_path / "named", evaluations=frozenset({"recorded"}))
        assert named == ("inverse_mse", "recorded")

    def test_a_scoped_election_bets_on_no_banked_wealth(self, tmp_path, monkeypatch):
        """A scoped election bet on the product's persisted wealth, banked from
        every live board, whose cursor skipped its rows (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        scoped = frozenset({"recorded"})

        def promote(directory, *, banked, **options):
            directory.mkdir()
            config = write_config(
                directory, extra_toml='\n[promotion]\nrule = "seq_mcs"\n'
            )
            scores_dir = directory / "scores"
            frame = near_tie_scores(
                utc(2026, 8, 1), "recorded", "inverse_mse", rival_offset=2.0
            )
            write_scores(
                frame,
                scores_path(scores_dir, "hourly", "live", "expanding", "recorded"),
            )
            if banked:
                # Later boards left no evidence and a cursor past these rows.
                store = product_eprocess_store(config, "hourly", {})
                slice_winners(
                    leaderboard(frame), frame, rule="seq_mcs", eprocess_store=store
                )
                assert store.entries
                for entry in store.entries.values():
                    entry.log_e = 0.0
                    entry.cursor_valid_time = utc(2027, 1, 1).isoformat()
                store.save()
            chosen = selection_module.promote_methods(
                config, scores_dir, **options
            ).selections[self.KEY]
            return chosen.method_id, chosen.evaluation_id

        expected = ("inverse_mse", "recorded")
        assert promote(tmp_path / "fresh", banked=False, evaluations=scoped) == expected
        # The banked wealth governs an unscoped election...
        assert promote(tmp_path / "live", banked=True)[0] != "inverse_mse"
        # ...but not a scoped one, which bets once over exactly its rows.
        store = tmp_path / "scoped" / "artifacts" / "eprocess" / "hourly_live.json"
        assert promote(tmp_path / "scoped", banked=True, evaluations=scoped) == expected
        assert json.loads(store.read_text())["entries"]

    def test_a_file_scoped_election_reads_only_the_verified_files(
        self, tmp_path, monkeypatch
    ):
        """A same-ID fragment without a receipt, or a stray file, entered the
        re-election and voided or crashed it (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        recorded = scores_path(scores_dir, "hourly", "live", "expanding", "recorded")
        write_scores(
            near_tie_scores(
                utc(2026, 8, 1), "recorded", "inverse_mse", rival_offset=2.0
            ),
            recorded,
        )
        verified = {recorded: regular_signature(recorded)}
        unreceipted = near_tie_scores(
            utc(2026, 8, 1), "recorded", "cluster_equal_weight", rival_offset=2.0
        ).with_columns(pl.lit("rolling").alias("window"))
        write_scores(
            unreceipted,
            scores_path(scores_dir, "hourly", "live", "rolling", "recorded"),
        )
        (scores_dir / "scores_junk.parquet").write_bytes(b"not parquet")

        chosen = selection_module.promote_methods(
            config, scores_dir, evaluations=frozenset({"recorded"}), files=verified
        ).selections[self.KEY]
        assert (chosen.method_id, chosen.evaluation_id) == ("inverse_mse", "recorded")

    @pytest.mark.parametrize("change", ["rewritten", "removed", "no-evidence"])
    def test_verified_files_that_cannot_elect_raise(
        self, tmp_path, monkeypatch, change
    ):
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        recorded = scores_path(scores_dir, "hourly", "live", "expanding", "recorded")
        frame = near_tie_scores(
            utc(2026, 8, 1), "recorded", "inverse_mse", rival_offset=2.0
        )
        write_scores(frame, recorded)
        verified = {recorded: regular_signature(recorded)}
        match change:
            case "rewritten":
                write_scores(frame.head(frame.height - 1), recorded)
            case "removed":
                recorded.unlink()
            case "no-evidence":
                monkeypatch.setattr(
                    selection_module, "config_fingerprint", lambda _config: "other"
                )
        with pytest.raises(VerifiedScoresChangedError):
            selection_module.promote_methods(
                config, scores_dir, evaluations=frozenset({"recorded"}), files=verified
            )

    def test_a_variable_left_without_its_gate_references_is_reported(
        self, tmp_path, monkeypatch
    ):
        """Verified files whose variable lost its configured reference elected
        nothing for it, silently, while its old approval kept serving
        (2026-12-17 review). A refit of the same inputs cannot change that,
        so the election reports it instead of refusing."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        write_scores(frame.filter(pl.col("method_id") != "equal_weight"), recorded)
        promoted = selection_module.promote_methods(
            config,
            tmp_path / "scores",
            evaluations=frozenset({"recorded"}),
            files={recorded: regular_signature(recorded)},
        )
        assert undecided(config, promoted) == (
            "hourly.temp_c 24-48h (gate references not scored: equal_weight;"
            " degraded fallback serves)",
        )

    def test_verified_evidence_with_conflicting_metadata_raises(
        self, tmp_path, monkeypatch
    ):
        """A rejected evaluation kept its slices in the catalog, so the scan
        accepted files that elect and warn about nothing (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        write_scores(
            frame.with_columns(
                pl.when(pl.col("method_id") == "cluster_equal_weight")
                .then(pl.lit('["conflicting"]'))
                .otherwise(pl.col("feature_set_json"))
                .alias("feature_set_json")
            ),
            recorded,
        )
        with pytest.raises(VerifiedScoresChangedError, match="conflicting context"):
            selection_module.promote_methods(
                config,
                tmp_path / "scores",
                evaluations=frozenset({"recorded"}),
                files={recorded: regular_signature(recorded)},
            )

    @pytest.mark.parametrize("scoped", [True, False])
    def test_a_bucket_missing_its_reference_is_reported_beside_an_elected_one(
        self, tmp_path, monkeypatch, scoped
    ):
        """Judged per variable, an electable 24-48h bucket hid 12-24h's missing
        reference, which kept its old approval silently (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        shorter = frame.with_columns(pl.lit("12-24h").alias("lead_bucket")).filter(
            pl.col("method_id") != "equal_weight"
        )
        write_scores(pl.concat([frame, shorter]), recorded)
        promoted = selection_module.promote_methods(
            config,
            tmp_path / "scores",
            **(
                {
                    "evaluations": frozenset({"recorded"}),
                    "files": {recorded: regular_signature(recorded)},
                }
                if scoped
                else {}
            ),
        )
        assert ("hourly", "temp_c", "24-48h") in promoted.selections
        assert undecided(config, promoted) == (
            "hourly.temp_c 12-24h (gate references not scored: equal_weight;"
            " degraded fallback serves)",
        )

    @pytest.mark.parametrize("scoped", [True, False])
    def test_an_undecided_label_names_what_serves_the_slice(
        self, tmp_path, monkeypatch, scoped
    ):
        """Every label said the previous approval kept serving: a first
        promotion serves the degraded fallback there, and a pinned variable
        serves its pin (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        shorter = frame.with_columns(pl.lit("12-24h").alias("lead_bucket"))
        write_scores(pl.concat([frame, shorter]), recorded)
        first = selection_module.promote_methods(config, tmp_path / "scores")
        assert ("hourly", "temp_c", "12-24h") in first.selections
        write_scores(
            pl.concat([frame, shorter.filter(pl.col("method_id") != "equal_weight")]),
            recorded,
        )
        scope = (
            {
                "evaluations": frozenset({"recorded"}),
                "files": {recorded: regular_signature(recorded)},
            }
            if scoped
            else {}
        )
        promoted = selection_module.promote_methods(
            config, tmp_path / "scores", **scope
        )
        assert undecided(config, promoted) == (
            "hourly.temp_c 12-24h (gate references not scored: equal_weight;"
            " previous approval serves)",
        )
        pinned = write_config(
            tmp_path,
            extra_toml='\n[predict.methods]\n"hourly.temp_c" = "inverse_mse"\n',
        )
        assert (
            undecided(
                pinned,
                selection_module.promote_methods(pinned, tmp_path / "scores", **scope),
            )
            == ()
        )

    def test_undecided_labels_follow_approvals_made_since(self, tmp_path, monkeypatch):
        """A skip printed the labels its election rendered, so after another
        backtest approved the slices it still said the degraded fallback
        served them (2026-12-17 review). Rendered when printed, a label names
        what serves now."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        shorter = frame.with_columns(pl.lit("12-24h").alias("lead_bucket"))
        write_scores(
            pl.concat([frame, shorter.filter(pl.col("method_id") != "equal_weight")]),
            recorded,
        )
        stale = selection_module.promote_methods(config, tmp_path / "scores")
        assert undecided(config, stale) == (
            "hourly.temp_c 12-24h (gate references not scored: equal_weight;"
            " degraded fallback serves)",
        )
        write_scores(pl.concat([frame, shorter]), recorded)
        approved = selection_module.promote_methods(config, tmp_path / "scores")
        assert ("hourly", "temp_c", "12-24h") in approved.selections
        assert undecided(config, stale) == (
            "hourly.temp_c 12-24h (gate references not scored: equal_weight;"
            " previous approval serves)",
        )
        # Approvals that cannot be read still name the slice; the warning
        # never fails the run it warns about.

        def unreadable(*_args, **_kwargs):
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(selection_module, "_approved_choices", unreadable)
        assert undecided(config, stale) == (
            "hourly.temp_c 12-24h (gate references not scored: equal_weight;"
            " what serves it could not be read: OSError)",
        )

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0,
        reason="needs POSIX permissions enforced for this user",
    )
    def test_undecided_labels_say_what_current_serving_resolves(
        self, tmp_path, monkeypatch
    ):
        """An unreadable release read as no approval, so the label said the
        degraded fallback serves where what serves could not be read; and a
        legacy approval matched against the dataset its slice was elected on
        kept "previous approval serves" after the dataset advanced and
        serving rejected it (2026-12-17 review). One ledger read, against
        the current dataset, decides the label."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        shorter = frame.with_columns(pl.lit("12-24h").alias("lead_bucket"))
        write_scores(
            pl.concat([frame, shorter.filter(pl.col("method_id") != "equal_weight")]),
            recorded,
        )
        stale = selection_module.promote_methods(config, tmp_path / "scores")
        write_scores(pl.concat([frame, shorter]), recorded)
        selection_module.promote_methods(config, tmp_path / "scores")
        label = "hourly.temp_c 12-24h (gate references not scored: equal_weight; {})"
        assert undecided(config, stale) == (label.format("previous approval serves"),)

        releases = sorted((config.artifacts_dir / "releases").glob("*.json"))
        for release in releases:
            release.chmod(0)
        try:
            assert undecided(config, stale) == (
                label.format("what serves it could not be read: unreadable"),
            )
        finally:
            for release in releases:
                release.chmod(0o644)

        for release in releases:
            raw = json.loads(release.read_text())
            for selection in raw["selections"].values():
                selection["legacy_context_missing"] = True
            release.write_text(json.dumps(raw))
        key = ("hourly", "temp_c", "12-24h")
        assert key in selection_module.load_approved_selections(config)
        monkeypatch.setattr(
            selection_module, "dataset_fingerprint", lambda _config: "ds2"
        )
        assert key not in selection_module.load_approved_selections(config)
        assert undecided(config, stale) == (label.format("degraded fallback serves"),)

    def test_a_reference_with_no_predictions_leaves_its_slice_undecided(
        self, tmp_path, monkeypatch
    ):
        """A reference present in the scores but never predicting passed the
        method-id check and elected nothing, silently (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(
            tmp_path, extra_toml='\n[promotion.references]\ntemp_c = ["climatology"]\n'
        )
        recorded = self.recorded_scores(tmp_path)
        frame = pl.read_parquet(recorded)
        silent = frame.filter(pl.col("method_id") == "equal_weight").with_columns(
            pl.lit("climatology").alias("method_id"),
            pl.lit(None, dtype=pl.Float64).alias("y_pred"),
        )
        write_scores(pl.concat([frame, silent]), recorded)
        promoted = selection_module.promote_methods(
            config,
            tmp_path / "scores",
            evaluations=frozenset({"recorded"}),
            files={recorded: regular_signature(recorded)},
        )
        assert undecided(config, promoted) == (
            "hourly.temp_c 24-48h (no eligible winner; degraded fallback serves)",
        )

    @pytest.mark.parametrize("swapped", [True, False])
    def test_a_read_error_is_a_change_only_when_the_file_changed(
        self, tmp_path, monkeypatch, swapped
    ):
        """A file truncated after the first signature check raised polars'
        own error out of the scoped scan (2026-12-17 review)."""
        self._pin_fingerprints(monkeypatch)
        config = write_config(tmp_path)
        recorded = self.recorded_scores(tmp_path)
        verified = {recorded: regular_signature(recorded)}
        read = score_scan._catalog_file

        def catalog_after_a_swap(catalog, path, identity):
            if swapped:
                recorded.write_bytes(recorded.read_bytes()[:64])
                return read(catalog, path, identity)
            raise pl.exceptions.ComputeError("disk fault")

        monkeypatch.setattr(score_scan, "_catalog_file", catalog_after_a_swap)
        expected = VerifiedScoresChangedError if swapped else pl.exceptions.ComputeError
        with pytest.raises(expected):
            selection_module.promote_methods(
                config,
                tmp_path / "scores",
                evaluations=frozenset({"recorded"}),
                files=verified,
            )

    @staticmethod
    def recorded_scores(tmp_path):
        recorded = scores_path(
            tmp_path / "scores", "hourly", "live", "expanding", "recorded"
        )
        write_scores(
            near_tie_scores(
                utc(2026, 8, 1), "recorded", "inverse_mse", rival_offset=2.0
            ),
            recorded,
        )
        return recorded

    def _pin_fingerprints(self, monkeypatch):
        monkeypatch.setattr(
            selection_module, "dataset_fingerprint", lambda _config: "ds1"
        )
        monkeypatch.setattr(
            selection_module, "config_fingerprint", lambda _config: "cfg1"
        )
        monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")

    @pytest.mark.parametrize(
        ("rule", "rejection"),
        [("legacy", "dm_not_significant"), ("seq_mcs", "seq_e_below_threshold")],
    )
    @pytest.mark.parametrize("reference_short", [False, True])
    def test_healthy_rejection_wins_over_reference_overflow(
        self, tmp_path, monkeypatch, rule, rejection, reference_short
    ):
        config = write_config(tmp_path, extra_toml=f'\n[promotion]\nrule = "{rule}"\n')
        directory = config.dataset.dir / "scores"
        self._pin_fingerprints(monkeypatch)
        candidate = "inverse_mse"
        prior = near_tie_scores(utc(2026, 8, 1), "prior", candidate, rival_offset=2.0)
        write_scores(
            prior, scores_path(directory, "hourly", "live", "expanding", "prior")
        )
        assert (
            selection_module.promote_methods(config, directory)
            .selections[self.KEY]
            .method_id
            == candidate
        )

        step = (pl.col("valid_time") - utc(2026, 7, 1)).dt.total_hours()
        method = pl.col("method_id")
        truth = pl.col("y_true")
        frame = near_tie_scores(utc(2026, 8, 2), "latest", candidate, rival_offset=2.0)
        frame = frame.filter(step < (8 if reference_short else 10))
        overflow = (method == "equal_weight") & (step == 0)
        frame = frame.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow | ((method == candidate) & (step >= 8)))
            .then(None)
            .when(method == candidate)
            .then(truth + 1.0)
            .when((method == "best_provider") & (step < 8))
            .then(truth + 1.02 + (step % 2) * 0.4 - 0.2)
            .when(method == "best_provider")
            .then(truth + 2.0)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        store = EProcessStore(tmp_path / "wealth.json", "cfg1", "code1")
        board = leaderboard(frame)
        # Eight hourly rows cannot carry a 24-lag HAC bandwidth: no p-value.
        assert board.filter(method == candidate)["dm_p_vs_best_provider"].item() is None
        winners = slice_winners(board, frame, rule=rule, eprocess_store=store)
        assert winners.select("method_id", "decision_gate").rows() == [
            ("best_provider", rejection)
        ]
        assert not store.entries

        write_scores(
            frame, scores_path(directory, "hourly", "live", "expanding", "latest")
        )
        approved = selection_module.promote_methods(config, directory).selections[
            self.KEY
        ]
        assert (approved.method_id, approved.evaluation_id) == (
            "best_provider",
            "latest",
        )
        assert rejection in approved.reason

    @pytest.mark.parametrize("healthy_reference_survives", [True, False])
    def test_mcs_uses_a_complete_matrix_before_deferring_for_coverage(
        self, tmp_path, monkeypatch, healthy_reference_survives
    ):
        config = write_config(tmp_path, extra_toml='\n[promotion]\nrule = "mcs"\n')
        directory = config.dataset.dir / "scores"
        self._pin_fingerprints(monkeypatch)
        candidate = "inverse_mse"
        prior = near_tie_scores(utc(2026, 8, 1), "prior", candidate, rival_offset=3.0)
        write_scores(
            prior, scores_path(directory, "hourly", "live", "expanding", "prior")
        )
        incumbent = selection_module.promote_methods(config, directory)
        assert incumbent.selections[self.KEY].method_id == candidate

        # One step is a day of hourly rows, so the complete matrix spans
        # enough bootstrap blocks for the MCS to decide.
        step = (pl.col("valid_time") - utc(2026, 7, 1)).dt.total_days()
        method = pl.col("method_id")
        truth = pl.col("y_true")
        overflow = (method == "equal_weight") & (step >= 9)
        latest = prior.filter(step < 12).with_columns(
            pl.lit("latest").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 2)).alias("evaluation_created_at"),
            overflow.alias("prediction_overflow"),
            pl.when(overflow | ((method == candidate) & (step >= 10)))
            .then(None)
            .when(method == candidate)
            .then(truth + 0.25)
            .when((method == "best_provider") & (step < 9))
            .then(truth + (0.25 if healthy_reference_survives else 1.0))
            .when(method == "best_provider")
            .then(truth + 2.0)
            .otherwise(truth + 5.0)
            .alias("y_pred"),
        )
        gate = (
            "mcs_not_separated" if healthy_reference_survives else "reference_overflow"
        )
        assert slice_winners(leaderboard(latest), latest, rule="mcs").select(
            "method_id", "decision_gate"
        ).rows() == [("best_provider", gate)]
        write_scores(
            latest, scores_path(directory, "hourly", "live", "expanding", "latest")
        )
        current = selection_module.promote_methods(config, directory)
        if healthy_reference_survives:
            assert current.selections[self.KEY].method_id == "best_provider"
            assert gate in current.selections[self.KEY].reason
        else:
            assert current.approval_id == incumbent.approval_id
            assert current.selections[self.KEY] == incumbent.selections[self.KEY]

    def test_report_measures_the_retained_approval_on_the_live_board(
        self, tmp_path, monkeypatch
    ):
        from grounded_weather_forecast.cli import _cmd_report
        from grounded_weather_forecast.dashboard.context import collect_context
        from grounded_weather_forecast.dashboard.writer import write_dashboard
        from grounded_weather_forecast.reports import render
        from grounded_weather_forecast.reports.approval_report import (
            approved_board_scores,
            approved_gaps,
        )

        config = write_config(tmp_path, extra_toml='\n[promotion]\nrule = "legacy"\n')
        directory = config.dataset.dir / "scores"
        self._pin_fingerprints(monkeypatch)
        prior = near_tie_scores(
            utc(2026, 8, 1), "prior", "inverse_mse", rival_offset=2.0
        )
        write_scores(
            prior, scores_path(directory, "hourly", "live", "expanding", "prior")
        )
        (config.dataset.dir / "manifest.json").write_text('{"fingerprint":"ds1"}')
        previous = selection_module.promote_methods(config, directory)

        # Days of hourly rows: healthy comparisons stay decisive, and the
        # reference is short (coverage 0.7) only because it overflowed.
        step = (pl.col("valid_time") - utc(2026, 7, 1)).dt.total_days()
        method = pl.col("method_id")
        contender = method == "cluster_equal_weight"
        overflow = (method == "equal_weight") & (step < 3)
        latest = prior.filter(step < 10).with_columns(
            pl.lit("latest").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 2)).alias("evaluation_created_at"),
            overflow.alias("prediction_overflow"),
            pl.when(overflow | (contender & (step >= 8)))
            .then(None)
            .when(contender)
            .then(pl.col("y_true") + 0.2)
            .when(method == "inverse_mse")
            .then(pl.col("y_true") + 1.0)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        latest_path = scores_path(directory, "hourly", "live", "expanding", "latest")
        write_scores(latest, latest_path)
        current = selection_module.promote_methods(config, directory)
        assert current.approval_id == previous.approval_id
        assert current.selections[self.KEY].method_id == "inverse_mse"

        captured = {}
        write_markdown = render.write_markdown_report

        def capture(path, name, title, sections):
            if name == latest_path.stem.replace("scores_", "leaderboard_"):
                captured.update(sections)
            return write_markdown(path, name, title, sections)

        monkeypatch.setattr(render, "write_markdown_report", capture)
        assert _cmd_report(config) == 0
        row = captured["Per-slice gate results"].row(0, named=True)
        assert row["decision_gate"] == "reference_overflow"
        assert row["gate_method_id"] in {
            "best_provider",
            "damped_grounded_equal_weight",
        }
        assert (row["approved_method_id"], row["approved_evaluation_id"]) == (
            "inverse_mse",
            "prior",
        )
        assert row["approved_mae"] == pytest.approx(1.0)
        gaps = captured["Approved-method backtest gaps (above 15%)"]
        assert gaps["approved_gap_ratio"].item() == pytest.approx(4.0)

        for html in (
            (config.reports_dir / "dashboard.html").read_text(),
            write_dashboard(config).read_text(),
        ):
            assert "gate reference choices" in html
            assert "approved_method_id" in html
            assert "approved_gap_ratio" in html

        methods = collect_context(config).approved_methods
        board = leaderboard(latest)
        for unscored in (
            board.filter(method != "inverse_mse"),
            board.with_columns(
                pl.when(method == "inverse_mse")
                .then(1)
                .otherwise(pl.col("n_overflow"))
                .alias("n_overflow")
            ),
        ):
            approvals = approved_board_scores(unscored, methods)
            assert approvals["approved_method_id"].item() == "inverse_mse"
            assert approvals["approved_mae"].item() is None
            assert approved_gaps(approvals, 0.15).is_empty()

    def test_report_surfaces_approval_failures_with_partial_output(
        self, tmp_path, monkeypatch, capsys
    ):
        from grounded_weather_forecast.cli import _cmd_report
        from grounded_weather_forecast.dashboard.writer import write_dashboard

        config = write_config(tmp_path, extra_toml='\n[promotion]\nrule = "legacy"\n')
        self._pin_fingerprints(monkeypatch)
        directory = config.dataset.dir / "scores"
        prior = near_tie_scores(
            utc(2026, 8, 1), "prior", "inverse_mse", rival_offset=2.0
        )
        write_scores(
            prior, scores_path(directory, "hourly", "live", "expanding", "prior")
        )
        assert (
            selection_module.promote_methods(config, directory)
            .selections[self.KEY]
            .method_id
            == "inverse_mse"
        )
        manifest = config.dataset.dir / "manifest.json"
        manifest.write_text('{"fingerprint":"ds1"}')
        alignment = config.artifacts_dir / "alignment.json"
        latest = prior.with_columns(
            pl.lit("latest").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 2)).alias("evaluation_created_at"),
            pl.when(pl.col("method_id") == "inverse_mse")
            .then(pl.col("y_true") + 1.46)
            .when(pl.col("method_id") == "cluster_equal_weight")
            .then(pl.col("y_true") + 1.0)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        write_scores(
            latest, scores_path(directory, "hourly", "live", "expanding", "latest")
        )
        report_path = config.reports_dir / "leaderboard_hourly_live_expanding_latest.md"
        assert _cmd_report(config) == 0
        assert "| 0.460 | 0.460 |" in report_path.read_text()
        capsys.readouterr()

        for path, contents, label in (
            (manifest, '{"fingerprint":', "dataset/manifest.json"),
            (manifest, "[]", "dataset/manifest.json"),
            (alignment, "[]", "artifacts/alignment.json"),
        ):
            path.write_text(contents)
            assert _cmd_report(config) == 1
            warning = capsys.readouterr().err
            assert warning.count(f"Current approvals unavailable ({label})") == 1
            report = report_path.read_text()
            assert "Per-slice leaderboard" in report
            assert "Approved-method backtest gaps" in report
            assert f"Current approvals unavailable ({label})" in report
            assert "| 0.460 | 0.460 |" not in report
            assert (config.reports_dir / "pipeline_health.md").is_file()
            for html in (
                (config.reports_dir / "dashboard.html").read_text(),
                write_dashboard(config).read_text(),
            ):
                assert 'id="panel-d2-approval-fault"' in html
                assert label in html
                assert str(path) not in html
            manifest.write_text('{"fingerprint":"ds1"}')
            alignment.unlink(missing_ok=True)

    def test_report_can_resolve_an_explicit_mean_approval(
        self, tmp_path, monkeypatch, capsys
    ):
        from grounded_weather_forecast.cli import main
        from grounded_weather_forecast.dashboard.context import collect_context
        from grounded_weather_forecast.dashboard.writer import write_dashboard

        config = write_config(tmp_path, extra_toml='\n[promotion]\nrule = "legacy"\n')
        self._pin_fingerprints(monkeypatch)
        directory = config.dataset.dir / "scores"
        scores = near_tie_scores(
            utc(2026, 8, 1), "mean_eval", "inverse_mse", rival_offset=2.0
        ).with_columns(pl.lit("mean").alias("semantics"))
        write_scores(
            scores, scores_path(directory, "hourly", "live", "expanding", "mean_eval")
        )
        (config.dataset.dir / "manifest.json").write_text('{"fingerprint":"ds1"}')
        selections = selection_module.promote_methods(
            config, directory, semantics={"temp_c": TruthSemantics.INTERVAL_MEAN}
        ).selections
        assert selections[self.KEY].method_id == "inverse_mse"
        report_path = (
            config.reports_dir / "leaderboard_hourly_live_expanding_mean_eval.md"
        )
        argv = ["--config", str(tmp_path / "config.toml"), "report"]
        assert main(argv) == 0
        assert "| auto |" in report_path.read_text()
        assert collect_context(config).approved_methods.is_empty()
        assert "Current approvals unavailable" not in capsys.readouterr().err

        assert main([*argv, "--semantics", "mean"]) == 0
        report = report_path.read_text()
        assert "| mean |" in report
        assert "| inverse_mse | mean_eval |" in report
        for html in (
            (config.reports_dir / "dashboard.html").read_text(),
            write_dashboard(config, semantics_flag="mean").read_text(),
        ):
            assert "approval truth semantics" in html and "mean_eval" in html
        ctx = collect_context(config, semantics_flag="mean")
        assert ctx.approved_methods["truth_semantics"].to_list() == ["mean"]

    @pytest.mark.parametrize("rule", ["legacy", "mcs", "seq_mcs"])
    def test_reference_overflow_can_still_compare_all_references(
        self, tmp_path, monkeypatch, rule
    ):
        config = write_config(tmp_path, extra_toml=f'\n[promotion]\nrule = "{rule}"\n')
        directory = config.dataset.dir / "scores"
        self._pin_fingerprints(monkeypatch)
        for day, evaluation in ((1, "prior"), (2, "latest")):
            frame = near_tie_scores(
                utc(2026, 8, day), evaluation, "inverse_mse", rival_offset=2.0
            )
            extra = frame.filter(pl.col("valid_time") < utc(2026, 7, 1, 10))
            frame = pl.concat(
                [frame, extra.with_columns(pl.col("valid_time") + timedelta(hours=288))]
            )
            overflow = (
                pl.lit(evaluation == "latest")
                & (pl.col("method_id") == "equal_weight")
                & (pl.col("valid_time") == pl.col("valid_time").max())
            )
            frame = frame.with_columns(
                overflow.alias("prediction_overflow"),
                pl.when(overflow)
                .then(None)
                .otherwise(pl.col("y_pred"))
                .alias("y_pred"),
            )
            write_scores(
                frame, scores_path(directory, "hourly", "live", "expanding", evaluation)
            )
            choice = select_methods(config, directory)[self.KEY]
            assert (choice.method_id, choice.evaluation_id, choice.n) == (
                "inverse_mse",
                evaluation,
                298,
            )
        # A stronger reference must still be able to defeat the challenger, even
        # though it cannot be chosen as the fallback.
        strong_reference = (pl.col("method_id") == "equal_weight") & pl.col(
            "y_pred"
        ).is_not_null()
        frame = frame.with_columns(
            pl.lit("strong-reference").alias("evaluation_id"),
            pl.lit(utc(2026, 8, 3)).alias("evaluation_created_at"),
            pl.when(strong_reference)
            .then(pl.col("y_true") + 0.1)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        write_scores(
            frame,
            scores_path(directory, "hourly", "live", "expanding", "strong-reference"),
        )
        choice = select_methods(config, directory)[self.KEY]
        assert choice.method_id in ("best_provider", "damped_grounded_equal_weight")
        assert choice.evaluation_id == "strong-reference"
        assert choice.reason in (
            "reference fallback: dm_not_significant",
            "reference fallback: mcs_not_separated",
            "reference fallback: seq_e_below_threshold",
        )

    @pytest.mark.parametrize("rule", ["legacy", "mcs", "seq_mcs"])
    @pytest.mark.parametrize("has_prior", [True, False])
    def test_thin_overflow_reference_keeps_approved_incumbent(
        self, tmp_path, monkeypatch, rule, has_prior
    ):
        config = write_config(tmp_path, extra_toml=f'\n[promotion]\nrule = "{rule}"\n')
        directory = config.dataset.dir / "scores"
        self._pin_fingerprints(monkeypatch)
        if has_prior:
            original = near_tie_scores(
                utc(2026, 8, 1), "prior", "inverse_mse", rival_offset=2.0
            )
            write_scores(
                original, scores_path(directory, "hourly", "live", "expanding", "prior")
            )
            previous = selection_module.promote_methods(config, directory)
            assert previous.selections[self.KEY].method_id == "inverse_mse"

        frame = near_tie_scores(
            utc(2026, 8, 2), "latest", "inverse_mse", rival_offset=2.0
        )
        # Ten days of hourly rows, so healthy comparisons are decisive. The
        # reference overflows for three (coverage 0.7): short only because
        # of the overflow, which restores it to every case.
        frame = frame.filter(pl.col("valid_time") < utc(2026, 7, 11))
        first = pl.col("valid_time") < utc(2026, 7, 4)
        last = pl.col("valid_time") >= utc(2026, 7, 9)
        overflow = first & (pl.col("method_id") == "equal_weight")
        abstained = last & (pl.col("method_id") == "inverse_mse")
        frame = frame.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow | abstained)
            .then(None)
            .otherwise(pl.col("y_pred"))
            .alias("y_pred"),
        )
        write_scores(
            frame, scores_path(directory, "hourly", "live", "expanding", "latest")
        )
        store = EProcessStore(tmp_path / "test-wealth.json", "cfg1", "code1")
        winners = slice_winners(
            leaderboard(frame), frame, rule=rule, eprocess_store=store
        )
        assert winners["decision_gate"].to_list() == ["reference_overflow"]
        assert not store.entries
        missing = frame.filter(pl.col("method_id") != "equal_weight")
        assert slice_winners(leaderboard(missing), missing, rule=rule)[
            "decision_gate"
        ].to_list() == ["missing_reference"]
        current = selection_module.promote_methods(config, directory)
        if has_prior:
            assert current.approval_id == previous.approval_id
            assert current.selections[self.KEY] == previous.selections[self.KEY]
        else:
            choice = current.selections[self.KEY]
            assert choice.method_id in ("best_provider", "damped_grounded_equal_weight")
            assert choice.reason == "reference fallback: reference_overflow"

    @pytest.mark.parametrize("status", ["legacy", "abstention", "overflow"])
    def test_promotion_distinguishes_overflow_from_abstention(
        self, tmp_path, monkeypatch, status
    ):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        self._pin_fingerprints(monkeypatch)
        scores = near_tie_scores(
            utc(2026, 8, 1), "evalone", "inverse_mse", rival_offset=2.0
        )
        # Present for 231 of 288 hours: coverage just over the 0.8 floor.
        missed = (pl.col("method_id") == "inverse_mse") & (
            pl.col("valid_time") >= utc(2026, 7, 1) + timedelta(hours=231)
        )
        healthy = scores.with_columns(
            pl.lit("1-3h").alias("lead_bucket"), pl.lit(2.0).alias("lead_hours")
        )
        scores = scores.with_columns(
            (missed & pl.lit(status == "overflow")).alias("prediction_overflow"),
            pl.when(missed).then(None).otherwise(pl.col("y_pred")).alias("y_pred"),
        )
        path = scores_path(scores_dir, "hourly", "live", "expanding", "evalone")
        scores = pl.concat([scores, healthy])
        write_scores(
            scores.drop("prediction_overflow") if status == "legacy" else scores, path
        )
        if status == "legacy":
            assert "prediction_overflow" not in pl.read_parquet_schema(path)
            assert not load_scores(path)["prediction_overflow"].any()
        selections = select_methods(config, scores_dir)
        chosen = selections[self.KEY]
        if status == "overflow":
            assert chosen.method_id == "cluster_equal_weight"
            assert chosen.n == 288
        else:
            assert chosen.method_id == "inverse_mse"
            assert chosen.n == 231
        assert selections[("hourly", "temp_c", "1-3h")].method_id == "inverse_mse"

    @pytest.mark.parametrize("replacement", [False, True])
    def test_overflow_keeps_prior_approval_only_without_replacement(
        self, tmp_path, monkeypatch, replacement
    ):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        self._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(
                utc(2026, 8, 1), "evalone", "inverse_mse", rival_offset=2.0
            ),
            scores_path(scores_dir, "hourly", "live", "expanding", "evalone"),
        )
        prior = selection_module.promote_methods(config, scores_dir)
        assert prior.selections[self.KEY].method_id == "inverse_mse"
        scores = near_tie_scores(utc(2026, 8, 2), "evaltwo", "cluster_equal_weight")
        overflow = (pl.col("valid_time") == pl.col("valid_time").max()) & (
            (pl.col("method_id") == "inverse_mse") | pl.lit(not replacement)
        )
        scores = scores.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow).then(None).otherwise(pl.col("y_pred")).alias("y_pred"),
        )
        write_scores(
            scores, scores_path(scores_dir, "hourly", "live", "expanding", "evaltwo")
        )
        current = selection_module.promote_methods(config, scores_dir)
        if replacement:
            choice = current.selections[self.KEY]
            assert (
                current.approval_changed and choice.method_id == "cluster_equal_weight"
            )
            assert choice.evaluation_id == "evaltwo"
        else:
            assert not current.approval_changed
            assert current.approval_id == prior.approval_id
            persisted = selection_module.load_approved_selections(config)[self.KEY]
            assert (
                current.selections[self.KEY] == prior.selections[self.KEY] == persisted
            )

    def test_near_tie_keeps_the_incumbent(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        self._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "evalone", "inverse_mse"),
            scores_path(scores_dir, "hourly", "live", "expanding", "evalone"),
        )
        first = select_methods(config, scores_dir)
        assert first[self.KEY].method_id == "inverse_mse"
        assert not first[self.KEY].retained
        # A fresh evaluation where the rival edges ahead on the board but the
        # paired common-case difference stays inside one bootstrap SE — it
        # must not evict the serving incumbent.
        write_scores(
            near_tie_scores(
                utc(2026, 8, 2),
                "evaltwo",
                "cluster_equal_weight",
                # Leads the board by 0.005 over 288 rows, inside one SE.
                rival_offset=1.005,
                seed=4,
            ),
            scores_path(scores_dir, "hourly", "live", "expanding", "evaltwo"),
        )
        second = select_methods(config, scores_dir)
        chosen = second[self.KEY]
        assert chosen.method_id == "inverse_mse"
        assert chosen.retained
        assert "retained incumbent" in chosen.reason
        assert chosen.evaluation_id == "evaltwo"  # current evidence, not stale
        assert chosen.mae is not None
        release = config.artifacts_dir / "releases" / f"{chosen.release_id}.json"
        stored = json.loads(release.read_text())["selections"][".".join(self.KEY)]
        assert stored["retained"] is True
        assert stored["carried_forward"] is False

    def test_clear_winner_evicts_the_incumbent(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        self._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "evalone", "inverse_mse"),
            scores_path(scores_dir, "hourly", "live", "expanding", "evalone"),
        )
        select_methods(config, scores_dir)
        # The rival now wins by ~0.8 C — many SEs — so the argmin stands.
        write_scores(
            near_tie_scores(
                utc(2026, 8, 2),
                "evaltwo",
                "cluster_equal_weight",
                rival_offset=1.8,
            ),
            scores_path(scores_dir, "hourly", "live", "expanding", "evaltwo"),
        )
        second = select_methods(config, scores_dir)
        chosen = second[self.KEY]
        assert chosen.method_id == "cluster_equal_weight"
        assert not chosen.retained

    def test_retention_round_trips_through_the_release(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)
        scores_dir = tmp_path / "scores"
        scores_dir.mkdir()
        self._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "evalone", "inverse_mse"),
            scores_path(scores_dir, "hourly", "live", "expanding", "evalone"),
        )
        select_methods(config, scores_dir)
        write_scores(
            near_tie_scores(
                utc(2026, 8, 2),
                "evaltwo",
                "cluster_equal_weight",
                # Leads the board by 0.005 over 288 rows, inside one SE.
                rival_offset=1.005,
                seed=4,
            ),
            scores_path(scores_dir, "hourly", "live", "expanding", "evaltwo"),
        )
        second = select_methods(config, scores_dir)
        release_id = second[self.KEY].release_id
        raw = json.loads(
            (config.artifacts_dir / "releases" / f"{release_id}.json").read_text()
        )
        payload = raw["selections"]["hourly.temp_c.24-48h"]
        assert payload["retained"] is True
        assert payload["method_id"] == "inverse_mse"
        rehydrated = selection_module._selections_from_release(raw)
        assert rehydrated is not None
        assert rehydrated[self.KEY].retained is True
        # And a payload without the key defaults to False (older releases).
        del payload["retained"]
        older = selection_module._selections_from_release(raw)
        assert older is not None
        assert older[self.KEY].retained is False

    @pytest.mark.parametrize(
        "reference,configured",
        [
            ("equal_weight", "equal_weight"),
            ("equal_weight", "inverse_mse"),
            ("best_provider", "best_provider"),
            ("inverse_mse", "inverse_mse"),
        ],
    )
    def test_fallback_incumbent_is_never_retained(
        self, tmp_path, monkeypatch, reference, configured
    ):
        config = write_config(
            tmp_path,
            extra_toml=f'\n[promotion.references]\ntemp_c = ["{configured}"]\n',
        )
        self._pin_fingerprints(monkeypatch)
        frame = near_tie_scores(utc(2026, 8, 2), "evaltwo", "cluster_equal_weight")
        board = selection_module.leaderboard(frame)
        row = {
            "product": "hourly",
            "variable": "temp_c",
            "lead_bucket": "24-48h",
            "truth_semantics": "inst",
            "method_id": "cluster_equal_weight",
            "mae": 1.0,
            "gate": None,
        }
        kept = selection_module._retained_incumbent(
            config, row, board, frame, (reference, "inst"), "evaltwo"
        )
        assert kept is None

    def test_semantics_change_is_never_retained(self, tmp_path, monkeypatch):
        config = write_config(tmp_path)
        self._pin_fingerprints(monkeypatch)
        frame = near_tie_scores(utc(2026, 8, 2), "evaltwo", "cluster_equal_weight")
        board = selection_module.leaderboard(frame)
        row = {
            "product": "hourly",
            "variable": "temp_c",
            "lead_bucket": "24-48h",
            "truth_semantics": "inst",
            "method_id": "cluster_equal_weight",
            "mae": 1.0,
            "gate": None,
        }
        kept = selection_module._retained_incumbent(
            config, row, board, frame, ("inverse_mse", "mean"), "evaltwo"
        )
        assert kept is None

    @pytest.mark.parametrize("legacy_gate", ["dm_not_significant", "eligibility"])
    def test_gate_forced_winner_is_never_overridden(
        self, tmp_path, monkeypatch, legacy_gate
    ):
        config = write_config(tmp_path)
        self._pin_fingerprints(monkeypatch)
        frame = near_tie_scores(utc(2026, 8, 2), "evaltwo", "cluster_equal_weight")
        board = selection_module.leaderboard(frame)
        row = {
            "product": "hourly",
            "variable": "temp_c",
            "lead_bucket": "24-48h",
            "truth_semantics": "inst",
            "method_id": "equal_weight",
            "mae": 1.0,
            "gate": legacy_gate,
            "decision_gate": "dm_not_significant",
            "board_minimum_ineligible": True,
            "evidence_scope": "slice",
        }
        kept = selection_module._retained_incumbent(
            config, row, board, frame, ("inverse_mse", "inst"), "evaltwo"
        )
        assert kept is None


class TestPruneRaceResilience:
    """A lock-free predict must survive prune deleting files mid-scan."""

    def test_scan_retries_once_when_a_file_vanishes(self, tmp_path, monkeypatch):
        config = scored_config(tmp_path)
        from grounded_weather_forecast.serve import score_scan

        real = score_scan.scan_scores
        calls = {"count": 0}

        def flaky(path, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise FileNotFoundError(path)
            return real(path, **kwargs)

        monkeypatch.setattr(score_scan, "scan_scores", flaky)
        frames = selection_module._load_evidence(
            config, config.dataset.dir / "scores", None, None
        )
        assert frames.slices  # the clean second pass recovered the evidence
        assert calls["count"] >= 2

    def test_second_pass_tolerates_persistently_missing_files(
        self, tmp_path, monkeypatch
    ):
        config = scored_config(tmp_path)

        def always_missing(path, **kwargs):
            raise FileNotFoundError(path)

        from grounded_weather_forecast.serve import score_scan

        monkeypatch.setattr(score_scan, "scan_scores", always_missing)
        frames = selection_module._load_evidence(
            config, config.dataset.dir / "scores", None, None
        )
        assert frames.slices == {}

    def test_no_evidence_reason_survives_vanishing_files(self, tmp_path, monkeypatch):
        config = scored_config(tmp_path)

        def always_missing(path, **kwargs):
            raise FileNotFoundError(path)

        from grounded_weather_forecast.serve import score_scan

        monkeypatch.setattr(score_scan, "scan_scores", always_missing)
        reason = selection_module.no_evidence_reason(
            config, config.dataset.dir / "scores"
        )
        assert "no live backtest evidence" in reason


class TestPinCompatibility:
    @pytest.mark.parametrize(
        "product,variable,method,reason",
        [
            ("hourly", "pop", "gbm_quantile", "does not support hourly.pop"),
            ("hourly", "temp_c", "no_such_method", "is not a registered method"),
            ("weekly", "temp_c", "emos", "which is not served"),
        ],
    )
    def test_promotion_refuses_a_pin_serving_would_refuse(
        self, tmp_path, monkeypatch, product, variable, method, reason
    ):
        config = write_config(
            tmp_path,
            extra_toml=f'\n[predict.methods]\n"{product}.{variable}" = "{method}"\n',
        )
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse"),
            tmp_path / "scores" / "scores_fixture.parquet",
        )
        with pytest.raises(UnservableConfigError) as raised:
            selection_module.promote_methods(config, tmp_path / "scores")
        message = str(raised.value)
        assert f"[predict.methods] {product}.{variable}" in message
        assert method in message and reason in message
        assert raised.value.failure_kind == "promotion_config_unservable"
        # Refused before the approval commit: nothing was released.
        assert not list((config.artifacts_dir / "releases").glob("*.json"))

    def test_serving_ignores_an_incompatible_pin(self, tmp_path, caplog):
        config = write_config(
            tmp_path,
            extra_toml='\n[predict.methods]\n"hourly.pop" = "gbm_quantile"\n',
        )
        approved = Selection("inverse_mse", reason="lowest backtest Brier", n=30)
        with caplog.at_level(logging.WARNING, logger=selection_module.__name__):
            chosen = selection_module.method_for(
                {("hourly", "pop", "1-3h"): approved}, "hourly", "pop", "1-3h", config
            )
        assert chosen == approved
        assert not chosen.pinned
        assert "ignoring [predict.methods] hourly.pop" in caplog.text
        assert "'gbm_quantile' does not support hourly.pop" in caplog.text

    def test_promotion_refuses_a_reference_the_engine_never_scores(
        self, tmp_path, monkeypatch
    ):
        # R3 withheld the median twin for rain amounts; a reference left on it
        # would skip every fresh evaluation of the slice.
        config = write_config(
            tmp_path,
            extra_toml=(
                "\n[promotion.references]\n"
                'precip_mm = ["grounded_median_equal_weight", "equal_weight"]\n'
            ),
        )
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse"),
            tmp_path / "scores" / "scores_fixture.parquet",
        )
        with pytest.raises(UnservableConfigError) as raised:
            selection_module.promote_methods(config, tmp_path / "scores")
        assert "[promotion.references] precip_mm" in str(raised.value)
        assert "'grounded_median_equal_weight' does not support hourly.precip_mm" in (
            str(raised.value)
        )
        assert not list((config.artifacts_dir / "releases").glob("*.json"))

    def test_the_live_references_are_scorable(self, tmp_path):
        references = '["grounded_equal_weight", "damped_grounded_equal_weight"]'
        config = write_config(
            tmp_path,
            extra_toml="\n[promotion.references]\n"
            + "".join(
                f"{variable} = {references}\n"
                for variable in (
                    "pressure_sea_hpa",
                    "wind_speed_ms",
                    "wind_gust_ms",
                    "precip_mm",
                    "precip_sum_mm",
                )
            ),
        )
        assert selection_module.servable_config_problems(config) == {}

    def test_a_pin_edit_keeps_every_approval_serving(self, tmp_path, monkeypatch):
        """A pin used to rotate the config fingerprint and void every approval
        the release held (2026-12-16 review)."""
        monkeypatch.setattr(selection_module, "dataset_fingerprint", lambda _c: "ds1")
        monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")
        config = write_config(tmp_path)
        directory = tmp_path / "scores"
        write_scores(
            near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse").with_columns(
                pl.lit(config_fingerprint(config)).alias("config_fingerprint")
            ),
            directory / "scores_fixture.parquet",
        )
        selection_module.promote_methods(config, directory)
        before = selection_module._approved_choices(config, None)
        assert before
        pinned = replace(
            config,
            predict=replace(
                config.predict,
                methods=MappingProxyType({"hourly.pop": "gbm_quantile"}),
            ),
        )
        assert config_fingerprint(pinned) == config_fingerprint(config)
        assert election_identity(pinned) != election_identity(config)
        assert selection_module._approved_choices(pinned, None).keys() == before.keys()
        with pytest.raises(UnservableConfigError):
            selection_module.promote_methods(pinned, directory)
        (alert,) = _config_alerts(SimpleNamespace(config=pinned))
        assert alert.severity == "red"

    @pytest.mark.parametrize(
        ("pin", "problem"),
        [
            ('"minutely.temp_c" = "minutely_interp"', None),
            ('"minutely.wind_speed_ms" = "minutely_anchor_full"', None),
            ('"minutely.temp_c" = "equal_weight"', "is not a minutely path method"),
            ('"minutely.pop" = "minutely_interp"', "which is not served"),
        ],
    )
    def test_minutely_pins_are_checked_against_minutely_paths(
        self, tmp_path, pin, problem
    ):
        config = write_config(tmp_path, extra_toml=f"\n[predict.methods]\n{pin}\n")
        problems = selection_module.servable_config_problems(config)
        if problem is None:
            assert problems == {}
        else:
            ((_entry, reason),) = problems.items()
            assert problem in reason

    @pytest.mark.parametrize("prior", [False, True])
    @pytest.mark.parametrize(
        "entry",
        [
            '[predict.methods]\n"hourly.precip_mm" = "orographic_equal_weight"',
            "[promotion.references]\n"
            'precip_mm = ["orographic_equal_weight", "equal_weight"]',
        ],
    )
    def test_the_orographic_method_needs_its_prior(self, tmp_path, prior, entry):
        prior_toml = (
            "[precipitation.orographic_prior]\nscale = 1.24\n"
            "effective_at = 2026-12-01T08:00:00Z\n"
            if prior
            else ""
        )
        config = write_config(tmp_path, extra_toml=f"{prior_toml}\n{entry}\n")
        problems = selection_module.servable_config_problems(config)
        if prior:
            assert problems == {}
        else:
            ((_entry, reason),) = problems.items()
            assert "needs [precipitation.orographic_prior]" in reason

    def test_a_compatible_pin_is_kept(self, tmp_path):
        config = write_config(
            tmp_path,
            extra_toml='\n[predict.methods]\n"hourly.temp_c" = "emos"\n',
        )
        assert selection_module.servable_config_problems(config) == {}
        chosen = selection_module.method_for({}, "hourly", "temp_c", "1-3h", config)
        assert (chosen.method_id, chosen.pinned) == ("emos", True)


class TestPinnedEvidence:
    @pytest.mark.parametrize(
        "method,n,mae,evaluation,overflow",
        [
            ("best_provider", 288, 5.0, "eval", False),
            ("best_provider", 0, None, None, True),
            # Registered methods: a pin serving cannot run is refused.
            ("emos", 0, None, None, False),  # no scored rows
            ("analog_ensemble", 1, 2.0, "eval", False),  # one scored row
        ],
    )
    def test_pin_uses_own_statistics_and_skips_retention(
        self, tmp_path, monkeypatch, method, n, mae, evaluation, overflow
    ):
        config = write_config(
            tmp_path, extra_toml=f'\n[predict.methods]\n"hourly.temp_c" = "{method}"\n'
        )
        scores = near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse").with_columns(
            (
                pl.col("y_true")
                + pl.when(pl.col("method_id") == "best_provider")
                .then(5.0)
                .otherwise(1.0)
            ).alias("y_pred"),
        )
        sparse = scores.head(1).with_columns(
            pl.lit("analog_ensemble").alias("method_id"),
            (pl.col("y_true") + 2.0).alias("y_pred"),
        )
        flagged = (
            pl.lit(overflow)
            & (pl.col("method_id") == method)
            & (pl.col("valid_time") == pl.col("valid_time").max())
        )
        scores = pl.concat([scores, sparse]).with_columns(
            flagged.alias("prediction_overflow"),
            pl.when(flagged).then(None).otherwise(pl.col("y_pred")).alias("y_pred"),
        )
        write_scores(scores, tmp_path / "scores" / "scores_fixture.parquet")
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)

        def unexpected(*args, **kwargs):
            raise AssertionError("pins must skip retention")

        monkeypatch.setattr(selection_module, "_retained_incumbent", unexpected)
        selected = select_methods(config, tmp_path / "scores")[
            ("hourly", "temp_c", "24-48h")
        ]
        assert (
            selected.method_id,
            selected.n,
            selected.mae,
            selected.evaluation_id,
        ) == (method, n, mae, evaluation)
        assert selected.pinned and not selected.retained
        release = json.loads(
            (
                config.artifacts_dir / "releases" / f"{selected.release_id}.json"
            ).read_text()
        )
        persisted = release["selections"]["hourly.temp_c.24-48h"]
        assert (persisted["n"], persisted["mae"], persisted["retained"]) == (
            n,
            mae,
            False,
        )
        if evaluation is None:
            assert release["evaluation_ids"] == []
            assert release["evaluation_contexts"] == []
            assert release["training_cutoff"] is None


class TestReferenceReplacementIntegration:
    @pytest.mark.parametrize("product", ["hourly", "minutely"])
    def test_uses_product_reference_class_and_persists_replacement(
        self, tmp_path, monkeypatch, product
    ):
        config = write_config(
            tmp_path,
            extra_toml='\n[promotion.references]\ntemp_c = ["best_provider", "damped_grounded_equal_weight"]\n',
        )
        # A minutely bootstrap draws 60-row blocks: 480 rows are eight.
        n_times = 480 if product == "minutely" else 288
        scores = near_tie_scores(
            utc(2026, 8, 1), "eval", "inverse_mse", n_times=n_times
        )
        winner, reference, bucket = "inverse_mse", "best_provider", "24-48h"
        if product == "minutely":
            mapping = {
                "inverse_mse": "minutely_anchor_full",
                "cluster_equal_weight": "minutely_anchor_tau_1h",
                "best_provider": "minutely_interp",
                "equal_weight": "minutely_persistence",
                "damped_grounded_equal_weight": "extra",
            }
            scores = scores.with_columns(
                pl.col("method_id").replace(mapping),
                pl.lit("minutely").alias("product"),
                pl.lit("0-5m").alias("lead_bucket"),
                pl.lit(0.05).alias("lead_hours"),
            )
            winner, reference, bucket = (
                "minutely_anchor_full",
                "minutely_interp",
                "0-5m",
            )
        scores = scores.with_columns(
            (
                pl.col("y_true")
                + pl.when(pl.col("method_id") == winner).then(1.0).otherwise(5.0)
            ).alias("y_pred"),
            pl.lit('["nws"]').alias("source_set_json"),
        )
        write_scores(scores, tmp_path / "scores" / "scores_fixture.parquet")
        TestIncumbentRetention()._pin_fingerprints(monkeypatch)
        key = (product, "temp_c", bucket)
        first = select_methods(config, tmp_path / "scores")[key]
        assert first.method_id == winner
        live = pl.DataFrame(
            {
                "product": [product],
                "variable": ["temp_c"],
                "lead_bucket": [bucket],
                "method_id": [winner],
                "release_id": [first.release_id],
                "n": [30],
                "live_mae": [10.0],
            }
        )
        monkeypatch.setattr(
            selection_module,
            "live_evidence",
            lambda *_: selection_module.LiveEvidence(live, pl.DataFrame()),
        )
        replaced = select_methods(config, tmp_path / "scores")[key]
        assert replaced.method_id == reference
        assert replaced.mae == 5.0
        assert "demoted" in replaced.reason


@pytest.fixture
def approved_archive(tmp_path, monkeypatch):
    """Real content fingerprints, with small independent product matrices."""
    from grounded_weather_forecast.dataset.matrix import (
        _publish_dataset,
        matrix_feature_columns,
        matrix_sources,
    )

    config = write_config(tmp_path)
    config.dataset.dir.mkdir()
    monkeypatch.setattr(selection_module, "config_fingerprint", lambda _: "cfg1")
    monkeypatch.setattr(selection_module, "code_identity", lambda: "code1")
    hourly = synthetic_hourly_matrix(days=2, sources=("nws",), max_lead=1)
    daily = hourly.select(
        "issue_time",
        "source_kind",
        "lead_bucket",
        pl.col("valid_time").dt.date().alias("forecast_date"),
        pl.lit(1.0).alias("lead_days"),
        pl.col("fx__nws__temp_c").alias("fxd__nws__temp_max_c"),
        pl.col("t__temp_c__inst").alias("t__temp_max_c"),
    )
    frames = {"hourly": hourly, "daily": daily}

    def publish():
        return _publish_dataset(
            {
                f"{product}_matrix": (
                    config.dataset.dir / f"{product}_matrix_live.parquet",
                    frame,
                )
                for product, frame in frames.items()
            },
            config.dataset.dir / "manifest.json",
            sources=("nws",),
            snapshots=4,
            truth_snapshot_at=datetime.now(UTC),
        ).fingerprint

    def evaluate(product, evaluation, day=1):
        daily = product == "daily"
        scores = near_tie_scores(
            utc(2026, 8, day),
            evaluation,
            "inverse_mse",
            rival_offset=2.0,
            n_times=30 if daily else 288,
            spacing=timedelta(days=1) if daily else timedelta(hours=1),
        )
        if daily:
            scores = scores.with_columns(
                pl.lit("daily").alias("product"),
                pl.lit("temp_max_c").alias("variable"),
                pl.lit("D1").alias("lead_bucket"),
            )
        scores = scores.with_columns(
            pl.lit(selection_module.dataset_fingerprint(config)).alias(
                "dataset_fingerprint"
            ),
            pl.lit(json.dumps(list(matrix_sources(frames[product])))).alias(
                "source_set_json"
            ),
            pl.lit(json.dumps(list(matrix_feature_columns(frames[product])))).alias(
                "feature_set_json"
            ),
        )
        write_scores(
            scores,
            scores_path(
                config.dataset.dir / "scores", product, "live", "expanding", evaluation
            ),
        )

    publish()
    evaluate("hourly", "hour-original")
    evaluate("daily", "day-original")
    initial = selection_module.promote_methods(config, config.dataset.dir / "scores")
    assert initial.created
    return config, frames, publish, evaluate, initial


def test_approved_release_survives_real_fingerprint_rotation(approved_archive):
    config, frames, publish, evaluate, initial = approved_archive
    original_fingerprint = selection_module.dataset_fingerprint(config)
    original_contexts = json.loads(
        (config.artifacts_dir / "releases" / f"{initial.release_id}.json").read_text()
    )["evaluation_contexts"]
    frames["hourly"] = frames["hourly"].with_columns(pl.col("obs__temp_c") + 1.0)
    current_fingerprint = publish()
    assert original_fingerprint != current_fingerprint
    # Before backtesting, the existing approval survives a compatible rebuild.
    loaded = selection_module.load_approved_selections(config)
    daily_key = ("daily", "temp_max_c", "D1")
    assert loaded[daily_key] == initial.selections[daily_key]
    evaluate("hourly", "hour-current", 2)
    promoted = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert promoted.created
    assert promoted.selections[daily_key].evaluation_id == "day-original"
    assert promoted.selections[daily_key].dataset_fingerprint == original_fingerprint
    raw = json.loads(
        (config.artifacts_dir / "releases" / f"{promoted.release_id}.json").read_text()
    )
    assert raw["dataset_fingerprint"] == current_fingerprint
    assert next(
        c for c in raw["evaluation_contexts"] if c["evaluation_id"] == "day-original"
    ) == next(c for c in original_contexts if c["evaluation_id"] == "day-original")
    historical = selection_module.load_approved_selections(
        config, as_of=datetime.now(UTC) + timedelta(seconds=1)
    )
    assert historical[daily_key].dataset_fingerprint == original_fingerprint
    assert historical[daily_key].release_id == promoted.release_id


@pytest.mark.parametrize(
    ("command", "final_steps"),
    [("backtest", []), ("maintain", ["truth-qc", "report"]), ("recover", [])],
)
def test_invalid_daily_sibling_reports_promotion_failure(
    approved_archive, monkeypatch, capsys, command, final_steps
):
    from grounded_weather_forecast import cli, runs
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, evaluate, _ = approved_archive
    evaluation_id = "day-damaged"
    evaluate("daily", evaluation_id, 2)
    directory = config.dataset.dir / "scores"
    path = scores_path(directory, "daily", "live", "expanding", evaluation_id)
    scores = load_scores(path)
    earlier = scores.with_columns(
        pl.lit("D3-4").alias("lead_bucket"), pl.lit(72.0).alias("lead_hours")
    )
    damaged = scores.with_columns(
        pl.lit("D8-10").alias("lead_bucket"),
        pl.lit(192.0).alias("lead_hours"),
        pl.when(pl.int_range(pl.len()) == 0)
        .then(float("inf"))
        .otherwise(pl.col("y_pred"))
        .alias("y_pred"),
    )
    write_scores(pl.concat([earlier, damaged]), path)
    releases = config.artifacts_dir / "releases"
    approvals_before = {file: file.read_bytes() for file in releases.rglob("*.json")}
    score_before = path.read_bytes()
    steps = []

    def evaluate_product(_config, _args, product, _methods):
        if product == "daily":
            return ProductBacktestOutcome(product, "evaluated", scores.height)
        return ProductBacktestOutcome(
            product, "pending", pending_reason="awaiting_truth"
        )

    def elect(*_args, **_kwargs):
        pytest.fail("the election reached a gate before validating its damaged sibling")

    monkeypatch.setattr(selection_module, "slice_winners", elect)
    monkeypatch.setattr(cli, "load_config", lambda *_: config)
    monkeypatch.setattr(cli, "_evaluate_product", evaluate_product)
    monkeypatch.setattr(cli, "_cmd_build_dataset", lambda *_: 0)
    monkeypatch.setattr(cli, "_recovery_needed", lambda *_: True)
    monkeypatch.setattr(cli, "_cmd_truth_qc", lambda *_: steps.append("truth-qc") or 0)
    monkeypatch.setattr(
        cli, "_cmd_report", lambda *_, **_kwargs: steps.append("report") or 0
    )
    args = [command, "--methods", "equal_weight"]
    if command != "recover":
        args.extend(["--products", "daily"])
    assert cli.main(args) == 1
    stderr = capsys.readouterr().err
    assert "promotion failed" in stderr
    assert (
        f"invalid daily.temp_max_c.D8-10 score board in evaluation {evaluation_id}"
        in stderr
    )
    assert "y_pred must be finite or null" in stderr
    assert "recorded=" not in stderr and "proposed=" not in stderr
    assert steps == final_steps
    assert {
        file: file.read_bytes() for file in releases.rglob("*.json")
    } == approvals_before
    assert path.read_bytes() == score_before
    invocation = runs.load_runs(runs.runs_path(config)).filter(
        pl.col("record_kind") == "invocation"
    )
    assert invocation["failure_kind"].to_list() == ["promotion_evidence_invalid"]


@pytest.mark.parametrize(
    "change", ["sources", "features", "code", "config", "semantics"]
)
def test_approved_release_requires_product_identity(
    approved_archive, monkeypatch, change
):
    config, frames, publish, _, initial = approved_archive
    if change == "sources":
        frames["hourly"] = frames["hourly"].rename(
            {"fx__nws__temp_c": "fx__other__temp_c"}
        )
    elif change == "features":
        frames["hourly"] = frames["hourly"].with_columns(
            pl.lit(1.0).alias("obs__pressure_sea_hpa")
        )
    elif change == "code":
        monkeypatch.setattr(selection_module, "code_identity", lambda: "other-code")
    elif change == "config":
        monkeypatch.setattr(
            selection_module, "config_fingerprint", lambda _: "other-config"
        )
    publish()
    semantics = (
        {"temp_c": TruthSemantics.INTERVAL_MEAN} if change == "semantics" else None
    )
    loaded = selection_module.load_approved_selections(config, semantics=semantics)
    assert not any(key[0] == "hourly" for key in loaded)
    if change in {"sources", "features", "semantics"}:
        assert (
            loaded[("daily", "temp_max_c", "D1")]
            == initial.selections[("daily", "temp_max_c", "D1")]
        )
    else:
        assert loaded == {}


def test_approved_loader_never_elects_or_writes(approved_archive, monkeypatch):
    config, _, _, evaluate, initial = approved_archive
    evaluate("daily", "unapproved-newer", 3)
    before = {
        path: path.read_bytes()
        for path in (config.artifacts_dir / "releases").glob("*.json")
    }

    def forbidden(*_args, **_kwargs):
        pytest.fail("serving attempted promotion")

    monkeypatch.setattr(selection_module, "_load_evidence", forbidden)
    monkeypatch.setattr(selection_module, "apply_live_gate", forbidden)
    monkeypatch.setattr(ModelRelease, "write_once", forbidden)
    loaded = selection_module.load_approved_selections(config)
    assert loaded == initial.selections
    assert {path: path.read_bytes() for path in before} == before


def test_completed_product_without_candidate_keeps_incumbents(
    approved_archive, monkeypatch
):
    config, _, _, _, initial = approved_archive
    monkeypatch.setattr(
        selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
    )
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert not result.created
    assert result.selections == initial.selections
    assert len(list((config.artifacts_dir / "releases").glob("*.json"))) == 1


def test_release_creation_flag_is_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    release = ModelRelease.create(
        dataset="data",
        configuration="config",
        evaluation_ids=(),
        evaluation_contexts=(),
        training_cutoff=None,
        selections={},
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: release.write_once(tmp_path), range(8)))
    assert sum(created for _, created in results) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_legacy_release_keeps_recorded_single_dataset_identity(approved_archive):
    config, frames, publish, _, initial = approved_archive
    path = config.artifacts_dir / "releases" / f"{initial.release_id}.json"
    raw = json.loads(path.read_text())
    for choice in raw["selections"].values():
        choice.pop("dataset_fingerprint")
    for context in raw["evaluation_contexts"]:
        for name in ("dataset_fingerprint", "evaluation_created_at", "training_cutoff"):
            context.pop(name)
    path.write_text(json.dumps(raw))
    original = raw["dataset_fingerprint"]
    frames["hourly"] = frames["hourly"].with_columns(pl.col("obs__temp_c") + 2.0)
    assert publish() != original
    loaded = selection_module.load_approved_selections(config)
    assert loaded
    assert {choice.dataset_fingerprint for choice in loaded.values()} == {original}
    assert (
        selection_module.load_approved_selections(
            config, as_of=datetime.now(UTC) + timedelta(seconds=1)
        )
        == {}
    )


def test_retained_release_is_not_reported_as_new_promotion(
    approved_archive, monkeypatch, capsys
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, _, initial = approved_archive
    monkeypatch.setattr(
        cli,
        "_evaluate_product",
        lambda *_a: ProductBacktestOutcome("hourly", "evaluated", 1),
    )
    monkeypatch.setattr(
        selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
    )
    args = cli.build_parser().parse_args(
        ["backtest", "--products", "hourly", "--methods", "equal_weight"]
    )
    assert cli._cmd_backtest(config, args).exit_code == 0
    output = capsys.readouterr().out
    assert "retained approved selections" in output
    assert "promoted model release" not in output
    assert list((config.artifacts_dir / "releases").glob("*.json")) == [
        config.artifacts_dir / "releases" / f"{initial.release_id}.json"
    ]


@pytest.mark.parametrize("column", ["dataset_fingerprint", "evaluation_created_at"])
def test_partial_context_identity_does_not_invent_other_field(column):
    scores = near_tie_scores(utc(2026, 8, 1), "eval", "inverse_mse")
    missing = (
        "evaluation_created_at"
        if column == "dataset_fingerprint"
        else "dataset_fingerprint"
    )
    context = _evaluation_contexts([scores.drop(missing)])[0]
    assert missing not in context
    assert context[column] == (
        "ds1" if column == "dataset_fingerprint" else utc(2026, 8, 1).isoformat()
    )


@pytest.mark.parametrize("future_clock", ["publication", "approval"])
def test_current_loader_uses_sequence_and_historical_loader_rejects_future(
    approved_archive, monkeypatch, future_clock
):
    from grounded_weather_forecast.serve import approvals

    config, _, _, evaluate, initial = approved_archive
    evaluate("hourly", "new-evaluation", 2)
    second = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    first_path = config.artifacts_dir / "releases" / f"{initial.release_id}.json"
    second_path = config.artifacts_dir / "releases" / f"{second.release_id}.json"
    first_raw = json.loads(first_path.read_text())
    second_raw = json.loads(second_path.read_text())
    first_raw["promoted_at"] = "2026-08-20T13:00:00-07:00"
    second_raw["promoted_at"] = "2026-08-20T19:30:00+00:00"
    first_path.write_text(json.dumps(first_raw))
    second_path.write_text(json.dumps(second_raw))

    cutoff = utc(2026, 8, 21, 12)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cutoff

    monkeypatch.setattr(approvals, "datetime", Clock)
    for event_path in (config.artifacts_dir / "releases/approvals").glob("*.json"):
        event = json.loads(event_path.read_text())
        raw = first_raw if event["release_id"] == initial.release_id else second_raw
        event["approved_at"] = raw["promoted_at"]
        event.pop(
            "visible_at", None
        )  # Exercise older events without visibility metadata.
        event_path.write_text(json.dumps(event))
    loaded = selection_module.load_approved_selections(config)
    assert loaded[("hourly", "temp_c", "24-48h")].evaluation_id == "new-evaluation"
    future = (cutoff + timedelta(days=1)).isoformat()
    if future_clock == "publication":
        second_raw["promoted_at"] = future
        second_path.write_text(json.dumps(second_raw))
    else:
        for event_path in (config.artifacts_dir / "releases/approvals").glob("*.json"):
            event = json.loads(event_path.read_text())
            if event["release_id"] == second.release_id:
                event["approved_at"] = future
                event_path.write_text(json.dumps(event))
    loaded = selection_module.load_approved_selections(config)
    assert loaded[("hourly", "temp_c", "24-48h")].evaluation_id == "new-evaluation"
    loaded = selection_module.load_approved_selections(config, as_of=cutoff)
    assert loaded[("hourly", "temp_c", "24-48h")].evaluation_id == "hour-original"


def test_a_b_a_promotion_is_served_and_cli_reports_reapproval(
    approved_archive, monkeypatch, capsys
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, frames, _, _, initial = approved_archive
    directory = config.artifacts_dir / "releases"
    first_bytes = (directory / f"{initial.release_id}.json").read_bytes()
    gate = selection_module.apply_live_gate
    with monkeypatch.context() as patcher:
        patcher.setattr(
            selection_module,
            "apply_live_gate",
            lambda choices, *_a, **_k: {
                key: replace(value, method_id="best_provider", reason="gate fixture")
                for key, value in choices.items()
            },
        )
        second = selection_module.promote_methods(config, config.dataset.dir / "scores")
    assert second.created
    assert (
        selection_module.load_approved_selections(config, matrices=frames)
        == second.selections
    )
    monkeypatch.setattr(
        cli,
        "_evaluate_product",
        lambda _c, _a, product, _m: ProductBacktestOutcome(product, "evaluated", 1),
    )
    args = cli.build_parser().parse_args(["backtest", "--products", "hourly,daily"])
    assert cli._cmd_backtest(config, args).exit_code == 0
    assert "reapproved model release" in capsys.readouterr().out
    assert (
        selection_module.load_approved_selections(config, matrices=frames)
        == initial.selections
    )
    assert (
        selection_module._incumbent_methods(config)[("hourly", "temp_c", "24-48h")][0]
        == "inverse_mse"
    )
    assert (directory / f"{initial.release_id}.json").read_bytes() == first_bytes
    assert len(list((directory / "approvals").glob("*.json"))) == 3
    unchanged = selection_module.promote_methods(config, config.dataset.dir / "scores")
    assert not unchanged.created and not unchanged.approval_changed
    assert selection_module.apply_live_gate is gate


def _legacy_copy(config, initial, transform):
    raw = json.loads(
        (config.artifacts_dir / "releases" / f"{initial.release_id}.json").read_text()
    )
    transform(raw)
    release = ModelRelease.create(
        dataset=raw["dataset_fingerprint"],
        configuration=raw["config_fingerprint"],
        evaluation_ids=tuple(raw["evaluation_ids"]),
        evaluation_contexts=tuple(raw["evaluation_contexts"]),
        training_cutoff=datetime.fromisoformat(raw["training_cutoff"])
        if raw["training_cutoff"]
        else None,
        selections=raw["selections"],
    )
    from grounded_weather_forecast.serve.approvals import (
        publish_approval,
        read_approval_snapshot,
    )
    from grounded_weather_forecast.storage import locked_path

    directory = config.artifacts_dir / "releases"
    # An old-format document can receive a new explicit approval without rewriting it.
    replace(release, approval_required=False).write(directory)
    with locked_path(directory / ".approval-ledger"):
        snapshot = read_approval_snapshot(directory)
        records = snapshot.records()
        publish_approval(
            release, directory, records[0] if records else None, snapshot=snapshot
        )
    return release


def test_shared_context_merge_round_trips_without_older_releases(approved_archive):
    config, frames, _, _, initial = approved_archive

    def add_humidity(raw):
        raw["selections"]["hourly.humidity_pct.24-48h"] = dict(
            raw["selections"]["hourly.temp_c.24-48h"]
        )
        raw["selections"]["hourly.temp_c.24-48h"].update(
            method_id="best_provider", reason="older approval"
        )
        for context in raw["evaluation_contexts"]:
            if context["evaluation_id"] == "hour-original":
                context["semantics"]["humidity_pct"] = "inst"

    legacy = _legacy_copy(config, initial, add_humidity)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert result.created
    directory = config.artifacts_dir / "releases"
    raw = json.loads((directory / f"{result.release_id}.json").read_text())
    context = next(
        c for c in raw["evaluation_contexts"] if c["evaluation_id"] == "hour-original"
    )
    assert context["semantics"] == {"humidity_pct": "inst", "temp_c": "inst"}
    for old in directory.glob("*.json"):
        if old.stem != result.release_id:
            old.unlink()
    assert (
        selection_module.load_approved_selections(config, matrices=frames)
        == result.selections
    )
    assert legacy.release_id != result.release_id


def test_replaced_slice_does_not_leave_its_cutoff_in_combined_release(approved_archive):
    config, _, _, evaluate, initial = approved_archive

    def cutoffs(raw):
        raw["training_cutoff"] = utc(2026, 9, 30).isoformat()
        raw["selections"]["hourly.temp_c.24-48h"]["training_cutoff"] = raw[
            "training_cutoff"
        ]
        raw["selections"]["daily.temp_max_c.D1"]["training_cutoff"] = utc(
            2026, 7, 1
        ).isoformat()
        for context in raw["evaluation_contexts"]:
            context["training_cutoff"] = raw["training_cutoff"]

    _legacy_copy(config, initial, cutoffs)
    evaluate("hourly", "replacement", 2)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    raw = json.loads(
        (config.artifacts_dir / "releases" / f"{result.release_id}.json").read_text()
    )
    # The replacement's last hourly valid time: 288 hours from July 1.
    assert raw["training_cutoff"] == utc(2026, 7, 12, 23).isoformat()
    daily = next(
        c for c in raw["evaluation_contexts"] if c["evaluation_id"] == "day-original"
    )
    assert daily["training_cutoff"] == utc(2026, 7, 1).isoformat()


def test_context_free_legacy_matches_only_recorded_dataset(approved_archive):
    config, frames, publish, _, initial = approved_archive

    def remove_context(raw):
        raw["evaluation_contexts"] = []
        for choice in raw["selections"].values():
            choice.pop("training_cutoff")

    legacy = _legacy_copy(config, initial, remove_context)
    # Remove the modern release so the assertion cannot recover from its context.
    (config.artifacts_dir / "releases" / f"{initial.release_id}.json").unlink()
    loaded = selection_module.load_approved_selections(config, matrices=frames)
    assert loaded and {choice.release_id for choice in loaded.values()} == {
        legacy.release_id
    }
    assert all(choice.training_cutoff is None for choice in loaded.values())
    frames["hourly"] = frames["hourly"].with_columns(pl.col("obs__temp_c") + 1)
    publish()
    assert selection_module.load_approved_selections(config, matrices=frames) == {}


@pytest.mark.parametrize(
    "field", ["code_version", "dataset_fingerprint", "source_set_json", "semantics"]
)
def test_context_merge_rejects_conflicting_identity(field):
    from grounded_weather_forecast.serve.evidence import merge_contexts

    context = {
        "evaluation_id": "eval",
        "semantics": {"temp_c": "inst"},
        "code_version": "code",
        "dataset_fingerprint": "data",
        "source_set_json": '["nws"]',
    }
    other = context | {
        field: {"temp_c": "mean"} if field == "semantics" else "conflict"
    }
    with pytest.raises(ValueError, match="conflicting evaluation"):
        merge_contexts((context, other))


def test_legacy_aggregate_cutoff_is_not_assigned_to_unknown_slices():
    from grounded_weather_forecast.serve.evidence import EvidenceSummary

    key = ("hourly", "temp_c", "0-1h")
    summary = EvidenceSummary.from_payloads(
        (
            {
                "evaluation_id": "eval",
                "semantics": {"temp_c": "inst"},
                "training_cutoff": utc(2026, 9, 30).isoformat(),
            },
        ),
        {key: None},
        {key: "eval"},
    )
    assert summary.training_cutoff is None
    assert summary.contexts[0]["training_cutoff"] is None


@pytest.mark.parametrize("replacement", [True, False])
def test_carried_completed_choice_is_live_gated_without_new_winner(
    approved_archive, monkeypatch, replacement
):
    config, _, _, _, initial = approved_archive
    key = ("hourly", "temp_c", "24-48h")
    selected = initial.selections[key]
    monkeypatch.setattr(
        selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
    )
    monkeypatch.setattr(
        selection_module,
        "live_evidence",
        lambda *_a: selection_module.LiveEvidence(
            pl.DataFrame(
                {
                    "product": [key[0]],
                    "variable": [key[1]],
                    "lead_bucket": [key[2]],
                    "method_id": [selected.method_id],
                    "release_id": [selected.release_id],
                    "n": [30],
                    "live_mae": [20.0],
                }
            ),
            pl.DataFrame(),
        ),
    )
    if not replacement:
        monkeypatch.setattr(selection_module, "_reference_candidates", lambda *_a: ())
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert result.approval_changed == replacement
    if replacement:
        assert result.selections[key].method_id != selected.method_id
        assert result.selections[key].reason.startswith("demoted")
        release = config.artifacts_dir / "releases" / f"{result.release_id}.json"
        stored = json.loads(release.read_text())["selections"]
        assert stored[".".join(key)]["carried_forward"] is False
        assert stored["daily.temp_max_c.D1"]["carried_forward"] is True
    else:
        assert result.selections[key].method_id == selected.method_id
        assert result.selections[key].reason == selected.reason
        assert "replacement blocked" in result.gate_verdicts[0].detail
    assert (
        result.selections[("daily", "temp_max_c", "D1")].evaluation_id == "day-original"
    )


def test_excluded_carried_choices_are_not_gated(approved_archive, monkeypatch):
    config, _, _, _, initial = approved_archive

    def forbidden(*_a, **_k):
        pytest.fail("no completed product may be gated")

    monkeypatch.setattr(selection_module, "apply_live_gate", forbidden)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset()
    )
    assert result.selections == initial.selections
    assert not result.approval_changed


def test_carried_pin_remains_exempt_from_live_gate(approved_archive, monkeypatch):
    config, _, _, _, initial = approved_archive
    key = ("hourly", "temp_c", "24-48h")
    config = replace(
        config,
        predict=replace(
            config.predict, methods={"hourly.temp_c": initial.selections[key].method_id}
        ),
    )
    monkeypatch.setattr(
        selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
    )
    monkeypatch.setattr(
        selection_module,
        "_load_evidence",
        lambda *_a: selection_module.ScoreScanResult(),
    )
    monkeypatch.setattr(
        selection_module,
        "live_evidence",
        lambda *_a: selection_module.LiveEvidence(
            pl.DataFrame(
                {
                    "product": [key[0]],
                    "variable": [key[1]],
                    "lead_bucket": [key[2]],
                    "method_id": [initial.selections[key].method_id],
                    "release_id": [initial.release_id],
                    "n": [30],
                    "live_mae": [100.0],
                }
            ),
            pl.DataFrame(),
        ),
    )
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert result.selections[key].pinned
    assert result.selections[key].method_id == initial.selections[key].method_id
    assert not result.approval_changed


def test_unused_historical_conflict_does_not_poison_promotion(approved_archive):
    config, _, _, _, initial = approved_archive

    def conflict(raw):
        for context in raw["evaluation_contexts"]:
            if context["evaluation_id"] == "hour-original":
                context["window"] = "rolling"

    _legacy_copy(config, initial, conflict)
    directory = config.artifacts_dir / "releases"
    before = {path: path.read_bytes() for path in directory.rglob("*.json")}
    result = selection_module.promote_methods(config, config.dataset.dir / "scores")
    assert result.selections
    assert all(path.read_bytes() == content for path, content in before.items())


def test_approved_loader_does_not_construct_promotion_summary(
    approved_archive, monkeypatch
):
    config, frames, _, _, initial = approved_archive

    def forbidden(*_a, **_k):
        pytest.fail("prediction constructed promotion-only evidence")

    monkeypatch.setattr(selection_module, "EvidenceSummary", forbidden)
    assert (
        selection_module.load_approved_selections(config, matrices=frames)
        == initial.selections
    )


def test_simultaneous_identity_changes_diagnose_code_before_data(tmp_path):
    from grounded_weather_forecast.serve.selection import no_evidence_reason

    config = write_config(tmp_path)
    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    TestNoEvidenceReason()._live_scores_row("old-data", "old-config").write_parquet(
        scores_dir / "scores_hourly_live_expanding.parquet"
    )
    reason = no_evidence_reason(config, scores_dir)
    assert "implementation changed" in reason
    assert "dataset fingerprint changed" not in reason


def _conflicting_daily_approval(config, initial):
    def conflict(raw):
        raw["selections"] = {
            k: v for k, v in raw["selections"].items() if k.startswith("daily.")
        }
        raw["selections"]["daily.temp_max_c.D1"]["evaluation_id"] = "hour-original"
        raw["evaluation_ids"] = ["hour-original"]
        raw["evaluation_contexts"] = [
            c
            for c in raw["evaluation_contexts"]
            if c["evaluation_id"] == "day-original"
        ]
        raw["evaluation_contexts"][0]["evaluation_id"] = "hour-original"

    return _legacy_copy(config, initial, conflict)


def test_selected_context_conflict_returns_structured_failure_and_keeps_scores(
    approved_archive, monkeypatch
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, _, initial = approved_archive
    _conflicting_daily_approval(config, initial)
    directory = config.artifacts_dir / "releases"
    before = {p: p.read_bytes() for p in directory.rglob("*.json")}
    scores = {
        p: p.read_bytes() for p in (config.dataset.dir / "scores").glob("*.parquet")
    }
    monkeypatch.setattr(
        cli,
        "_evaluate_product",
        lambda *_a: ProductBacktestOutcome("hourly", "evaluated", 1),
    )
    args = cli.build_parser().parse_args(
        ["backtest", "--products", "hourly", "--methods", "equal_weight"]
    )
    for _ in range(2):
        result = cli._cmd_backtest(config, args)
        assert result.exit_code == 1
        assert result.failure_kind == "promotion_evidence_conflict"
        assert "hour-original" in result.error_detail
        assert "recorded=" in result.error_detail and "proposed=" in result.error_detail
    assert before == {p: p.read_bytes() for p in directory.rglob("*.json")}
    assert scores == {p: p.read_bytes() for p in scores}
    from grounded_weather_forecast import runs

    monkeypatch.setattr(cli, "load_config", lambda *_a: config)
    assert (
        cli.main(["backtest", "--products", "hourly", "--methods", "equal_weight"]) == 1
    )
    journal = runs.load_runs(runs.runs_path(config))
    assert journal["failure_kind"][-1] == "promotion_evidence_conflict"
    assert journal["exit_code"][-1] == 1


def test_conflict_maintenance_continues_diagnostics_and_is_not_pending(
    approved_archive, monkeypatch
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, _, initial = approved_archive
    _conflicting_daily_approval(config, initial)
    called = []
    monkeypatch.setattr(cli, "_cmd_build_dataset", lambda *_a: 0)
    monkeypatch.setattr(
        cli,
        "_evaluate_product",
        lambda *_a: ProductBacktestOutcome("hourly", "evaluated", 1),
    )
    monkeypatch.setattr(
        cli, "_cmd_truth_qc", lambda *_a: called.append("truth-qc") or 0
    )
    monkeypatch.setattr(
        cli, "_cmd_report", lambda *_a, **_kwargs: called.append("report") or 0
    )
    args = cli.build_parser().parse_args(["maintain"])
    result = cli._cmd_maintain(config, args)
    assert (
        result.exit_code == 1 and result.failure_kind == "promotion_evidence_conflict"
    )
    assert called == ["truth-qc", "report"]


@pytest.mark.parametrize(
    "products",
    [
        "hourly,daily,minutely",
        "hourly,minutely,daily",
        "daily,hourly,minutely",
        "daily,minutely,hourly",
        "minutely,hourly,daily",
        "minutely,daily,hourly",
    ],
)
def test_product_failure_survives_promotion_conflict_and_stops_maintenance(
    approved_archive, monkeypatch, products
):
    from grounded_weather_forecast import cli, runs
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, _, initial = approved_archive
    _conflicting_daily_approval(config, initial)
    called = []

    def evaluate(_config, _args, product, _methods):
        called.append(product)
        if product == "daily":
            return ProductBacktestOutcome(
                product, "failed", error_detail="daily evaluation fixture"
            )
        if product == "minutely":
            return ProductBacktestOutcome(
                product, "pending", pending_reason="awaiting_truth"
            )
        return ProductBacktestOutcome(product, "evaluated", 10)

    monkeypatch.setattr(cli, "_evaluate_product", evaluate)
    monkeypatch.setattr(cli, "load_config", lambda *_a: config)
    monkeypatch.setattr(cli, "_cmd_build_dataset", lambda *_a: 0)
    monkeypatch.setattr(
        cli, "_cmd_truth_qc", lambda *_a: called.append("truth-qc") or 0
    )
    monkeypatch.setattr(
        cli, "_cmd_report", lambda *_a, **_kwargs: called.append("report") or 0
    )
    directory = config.artifacts_dir / "releases"
    before = {p: p.read_bytes() for p in directory.rglob("*.json")}
    assert (
        cli.main(["maintain", "--products", products, "--methods", "equal_weight"]) == 1
    )
    assert called == products.split(",")
    journal = runs.load_runs(runs.runs_path(config))
    parents = journal.filter(pl.col("record_kind") == "invocation")
    assert parents["failure_kind"].to_list() == ["backtest_product_failed"]
    details = json.loads(parents["failure_details_json"][0])
    assert [(d["stage"], d["failure_kind"]) for d in details] == [
        ("daily", "backtest_product_failed"),
        ("promotion", "promotion_evidence_conflict"),
    ]
    assert details[0]["detail"] == "daily evaluation fixture"
    assert "hour-original" in details[1]["detail"]
    assert before == {p: p.read_bytes() for p in directory.rglob("*.json")}


@pytest.mark.parametrize(
    "products",
    ["hourly,daily,minutely", "daily,minutely,hourly", "minutely,hourly,daily"],
)
def test_completed_product_promotes_independently_of_failed_product(
    approved_archive, monkeypatch, products
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, evaluate, initial = approved_archive
    evaluate("hourly", "completed-hourly", 2)

    def run(_config, _args, product, _methods):
        return (
            ProductBacktestOutcome(product, "evaluated", 10)
            if product == "hourly"
            else ProductBacktestOutcome(
                product, "failed", error_detail=f"{product} fixture"
            )
        )

    monkeypatch.setattr(cli, "_evaluate_product", run)
    args = cli.build_parser().parse_args(
        ["backtest", "--products", products, "--methods", "equal_weight"]
    )
    result = cli._cmd_backtest(config, args)
    assert result.exit_code == 1 and result.failure_kind == "backtest_product_failed"
    loaded = selection_module.load_approved_selections(config)
    assert loaded[("hourly", "temp_c", "24-48h")].evaluation_id == "completed-hourly"
    daily = ("daily", "temp_max_c", "D1")
    assert loaded[daily].evaluation_id == initial.selections[daily].evaluation_id


def test_missing_new_context_is_an_explicit_error():
    from grounded_weather_forecast.serve.evidence import (
        EvidenceSummary,
        PromotionEvidenceError,
    )

    key = ("hourly", "temp_c", "0-1h")
    with pytest.raises(PromotionEvidenceError) as failure:
        EvidenceSummary.from_payloads((), {key: None}, {key: "missing"})
    assert failure.value.failure_kind == "promotion_evidence_invalid"
    summary = EvidenceSummary.from_payloads(
        (), {key: None}, {key: "legacy"}, legacy_missing=frozenset({key})
    )
    assert summary.evaluation_ids == ("legacy",) and summary.contexts == ()
    assert (
        EvidenceSummary.from_payloads((), {key: None}, {key: None}).evaluation_ids == ()
    )


def test_raw_context_apis_cannot_bypass_conflict_validation():
    from grounded_weather_forecast.serve.evidence import (
        EvidenceSummary,
        PromotionEvidenceError,
        ValidatedContexts,
    )

    raw = {
        "evaluation_id": "evaluation",
        "code_version": "one",
        "semantics": {"temp_c": "inst"},
    }
    conflicting = raw | {"code_version": "two"}
    for construct in (
        ValidatedContexts,
        lambda payloads: EvidenceSummary.from_payloads(payloads, {}, {}),
    ):
        with pytest.raises(PromotionEvidenceError, match="code_version"):
            construct((raw, conflicting))
    validated = ValidatedContexts((raw,))
    with pytest.raises(TypeError):
        validated.contexts["evaluation"]["code_version"] = "changed"


def test_context_free_carried_selection_keeps_reference_in_combined_release(
    approved_archive,
):
    config, frames, _, evaluate, initial = approved_archive

    def remove_context(raw):
        raw["evaluation_contexts"] = [
            c
            for c in raw["evaluation_contexts"]
            if c["evaluation_id"] != "day-original"
        ]

    _legacy_copy(config, initial, remove_context)
    for path in (config.dataset.dir / "scores").glob("scores_daily_*.parquet"):
        path.unlink()
    evaluate("hourly", "replacement", 2)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    directory = config.artifacts_dir / "releases"
    raw = json.loads((directory / f"{result.release_id}.json").read_text())
    assert "day-original" in raw["evaluation_ids"]
    assert all(c["evaluation_id"] != "day-original" for c in raw["evaluation_contexts"])
    for path in directory.glob("*.json"):
        if path.stem != result.release_id:
            path.unlink()
    assert (
        selection_module.load_approved_selections(config, matrices=frames)[
            ("daily", "temp_max_c", "D1")
        ].evaluation_id
        == "day-original"
    )


def test_one_approval_snapshot_is_read_per_promotion(approved_archive, monkeypatch):
    config, _, _, _, _ = approved_archive
    original = selection_module.read_approval_snapshot
    calls = []

    def read(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(selection_module, "read_approval_snapshot", read)
    selection_module.promote_methods(config, config.dataset.dir / "scores")
    assert len(calls) == 1


def test_legacy_missing_context_is_per_slice_and_round_trips_without_source_releases(
    approved_archive,
):
    config, frames, publish, evaluate, initial = approved_archive
    humidity = ("hourly", "humidity_pct", "24-48h")

    def humidity_without_context(raw):
        selected = raw["selections"]["hourly.temp_c.24-48h"]
        raw["selections"] = {".".join(humidity): selected}
        raw["evaluation_ids"] = ["hour-original"]
        raw["evaluation_contexts"] = []

    _legacy_copy(config, initial, humidity_without_context)
    evaluate("hourly", "hour-original", 2)
    path = scores_path(
        config.dataset.dir / "scores", "hourly", "live", "expanding", "hour-original"
    )
    scores = pl.read_parquet(path).with_columns(
        (
            pl.col("y_pred")
            + pl.when(pl.col("method_id") == "inverse_mse").then(2.0).otherwise(0.0)
        ).alias("y_pred")
    )
    scores.write_parquet(path)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    assert result.created
    directory = config.artifacts_dir / "releases"
    raw = json.loads((directory / f"{result.release_id}.json").read_text())
    assert raw["selections"][".".join(humidity)]["legacy_context_missing"]
    assert "legacy_context_missing" not in raw["selections"]["hourly.temp_c.24-48h"]
    assert (
        "humidity_pct"
        not in next(
            c
            for c in raw["evaluation_contexts"]
            if c["evaluation_id"] == "hour-original"
        )["semantics"]
    )
    for path in directory.glob("*.json"):
        if path.stem != result.release_id:
            path.unlink()
    loaded = selection_module.load_approved_selections(config, matrices=frames)
    assert loaded[humidity].evaluation_id == "hour-original"
    assert loaded[humidity].legacy_context_missing
    assert not loaded[("hourly", "temp_c", "24-48h")].legacy_context_missing
    frames["hourly"] = frames["hourly"].with_columns(
        pl.col("issue_time") + pl.duration(hours=1)
    )
    publish()
    loaded = selection_module.load_approved_selections(config, matrices=frames)
    assert (
        humidity not in loaded
    )  # No cross-dataset authorization from temperature's context.
    assert ("hourly", "temp_c", "24-48h") in loaded


def test_unknown_legacy_evaluation_is_missing_provenance(approved_archive):
    config, _, _, evaluate, initial = approved_archive

    def unknown_daily(raw):
        selected = raw["selections"]["daily.temp_max_c.D1"]
        selected["evaluation_id"] = "unknown"
        selected.pop("training_cutoff", None)
        raw["selections"] = {"daily.temp_max_c.D1": selected}
        raw["evaluation_ids"] = ["unknown"]
        raw["evaluation_contexts"] = []

    _legacy_copy(config, initial, unknown_daily)
    evaluate("hourly", "replacement", 2)
    result = selection_module.promote_methods(
        config, config.dataset.dir / "scores", products=frozenset({"hourly"})
    )
    choice = result.selections[("daily", "temp_max_c", "D1")]
    assert choice.evaluation_id is None and choice.training_cutoff is None
    raw = json.loads(
        (config.artifacts_dir / "releases" / f"{result.release_id}.json").read_text()
    )
    assert "unknown" not in raw["evaluation_ids"]
    assert raw["selections"]["daily.temp_max_c.D1"]["evaluation_id"] is None


def test_blocked_gate_measurements_do_not_rotate_approval(
    approved_archive, monkeypatch
):
    from grounded_weather_forecast.reports import evidence

    config, _, _, _, initial = approved_archive
    key = ("hourly", "temp_c", "24-48h")
    selected = initial.selections[key]
    monkeypatch.setattr(
        selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
    )
    monkeypatch.setattr(selection_module, "_reference_candidates", lambda *_a: ())
    directory = config.artifacts_dir / "releases"
    before = {p: p.read_bytes() for p in directory.rglob("*.json")}
    for live_mae, n in ((20.0, 30), (21.0, 31)):
        monkeypatch.setattr(
            selection_module,
            "live_evidence",
            lambda *_a, n=n, live_mae=live_mae: selection_module.LiveEvidence(
                pl.DataFrame(
                    {
                        "product": [key[0]],
                        "variable": [key[1]],
                        "lead_bucket": [key[2]],
                        "method_id": [selected.method_id],
                        "release_id": [initial.release_id],
                        "n": [n],
                        "live_mae": [live_mae],
                    }
                ),
                pl.DataFrame(),
            ),
        )
        result = selection_module.promote_methods(
            config, config.dataset.dir / "scores", products=frozenset({"hourly"})
        )
        assert not result.approval_changed and result.selections == initial.selections
        assert result.gate_verdicts[0].verdict == "blocked"
    assert before == {p: p.read_bytes() for p in directory.rglob("*.json")}
    ledger = evidence.read_ledger(
        evidence.ledger_path(config, evidence.LIVE_GATE_LEDGER),
        evidence.LIVE_GATE_SCHEMA,
    )
    assert ledger["live_mae"].to_list() == [20.0, 21.0]
    assert ledger["n"].to_list() == [30, 31]


@pytest.mark.parametrize(
    "failure", [None, "publish_approval", "from_validated_contexts"]
)
def test_gate_telemetry_uses_supplied_identity_after_unlock_even_on_publication_error(
    approved_archive, monkeypatch, failure
):
    from grounded_weather_forecast.reports import evidence
    from grounded_weather_forecast.storage import locked_path

    config, _, _, evaluate, _ = approved_archive
    evaluate("hourly", "replacement", 2)
    scanned = selection_module._load_evidence(
        config, config.dataset.dir / "scores", None, None
    )
    monkeypatch.setattr(selection_module, "_load_evidence", lambda *_a: scanned)

    def gate(choices, *_a, diagnostics, **_k):
        key, choice = next(iter(choices.items()))
        diagnostics.append(
            selection_module.GateVerdict(
                *key,
                choice.method_id,
                choice.evaluation_id,
                choice.release_id,
                "blocked",
                "fixture",
                10.0,
                1.0,
                30,
            )
        )
        return choices

    monkeypatch.setattr(selection_module, "apply_live_gate", gate)
    original = evidence.record_live_gate
    recorded = []

    def record(*args, **kwargs):
        with locked_path(
            config.artifacts_dir / "releases" / ".approval-ledger", timeout=0
        ):
            recorded.append(kwargs["provenance"])
        original(*args, **kwargs)

    monkeypatch.setattr(evidence, "record_live_gate", record)
    if failure:

        def fail(*_a, **_k):
            raise OSError("approval publication fixture")

        target = (
            selection_module
            if failure == "publish_approval"
            else selection_module.EvidenceSummary
        )
        monkeypatch.setattr(target, failure, fail)
        with pytest.raises(OSError, match="approval publication fixture"):
            selection_module.promote_methods(
                config, config.dataset.dir / "scores", dataset_id="supplied-snapshot"
            )
    else:
        selection_module.promote_methods(
            config, config.dataset.dir / "scores", dataset_id="supplied-snapshot"
        )
    assert len(recorded) == 1 and recorded[0].dataset_fingerprint == "supplied-snapshot"
    ledger = evidence.read_ledger(
        evidence.ledger_path(config, evidence.LIVE_GATE_LEDGER),
        evidence.LIVE_GATE_SCHEMA,
    )
    assert ledger["dataset_fingerprint"].to_list() == ["supplied-snapshot"]


def test_first_approval_of_orphan_is_not_logged_as_reapproval(
    approved_archive, monkeypatch, capsys
):
    from grounded_weather_forecast import cli
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome

    config, _, _, _, _ = approved_archive
    for path in (config.artifacts_dir / "releases" / "approvals").glob("*.json"):
        path.unlink()
    monkeypatch.setattr(
        cli,
        "_evaluate_product",
        lambda _c, _a, p, _m: ProductBacktestOutcome(p, "evaluated", 1),
    )
    args = cli.build_parser().parse_args(["backtest", "--products", "hourly,daily"])
    assert cli._cmd_backtest(config, args).exit_code == 0
    text = capsys.readouterr().out
    assert "approved model release:" in text and "reapproved" not in text


@pytest.mark.parametrize(
    "products",
    ["hourly,daily,minutely", "daily,minutely,hourly", "minutely,hourly,daily"],
)
@pytest.mark.parametrize("evaluation_failed", [False, True])
def test_publication_failure_preserves_product_outcomes_and_journal(
    approved_archive, monkeypatch, products, evaluation_failed
):
    from grounded_weather_forecast import cli, runs
    from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome
    from grounded_weather_forecast.serve.approvals import ApprovalPublicationError

    config, _, _, _, _ = approved_archive
    visited = []

    def evaluate(_config, _args, product, _methods):
        visited.append(product)
        if evaluation_failed and product == "daily":
            return ProductBacktestOutcome(
                product, "failed", error_detail="daily evaluation fixture"
            )
        return ProductBacktestOutcome(product, "evaluated", 1)

    def fail(*_args, **_kwargs):
        raise ApprovalPublicationError("release publication fixture")

    monkeypatch.setattr(cli, "_evaluate_product", evaluate)
    monkeypatch.setattr(selection_module, "promote_methods", fail)
    args = cli.build_parser().parse_args(
        ["backtest", "--products", products, "--methods", "equal_weight"]
    )
    result = cli._cmd_backtest(config, args)
    assert visited == products.split(",") and result.exit_code == 1
    assert result.failure_kind == (
        "backtest_product_failed"
        if evaluation_failed
        else "promotion_publication_failed"
    )
    assert {d.stage for d in result.diagnostics} == (
        {"daily", "promotion"} if evaluation_failed else {"promotion"}
    )
    cli._record_run(
        config,
        args,
        started_at=datetime.now(UTC),
        exit_code=result.exit_code,
        failure_kind=result.failure_kind,
        diagnostics=result.diagnostics,
    )
    journal = runs.read_runs(runs.runs_path(config)).row(-1, named=True)
    assert "release publication fixture" in journal["failure_details_json"]
    if evaluation_failed:
        assert "daily evaluation fixture" in journal["failure_details_json"]


def test_unknown_evaluation_context_cannot_enter_live_eligibility(tmp_path):
    config = write_config(tmp_path)
    directory = config.artifacts_dir / "releases"
    directory.mkdir(parents=True)
    context = {
        "evaluation_id": "unknown",
        "source_kind": "live",
        "source_set_json": '["nws"]',
        "feature_set_json": "[]",
        "semantics": {"temp_c": "inst"},
        "code_version": "code",
        "config_fingerprint": selection_module.config_fingerprint(config),
    }
    raw = {
        "release_id": "legacy",
        "promoted_at": "2020-01-01T00:00:00Z",
        "dataset_fingerprint": "data",
        "config_fingerprint": selection_module.config_fingerprint(config),
        "evaluation_contexts": [context],
        "selections": {
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "evaluation_id": "unknown",
                "code_version": "code",
            }
        },
    }
    (directory / "legacy.json").write_text(json.dumps(raw))
    key = ("hourly", "temp_c", "0-1h")
    selected = Selection(
        "equal_weight", "old", evaluation_id="eval", code_version="code"
    )
    eligible = _eligible_release_ids(
        config, {key: selected}, (context | {"evaluation_id": "eval"},)
    )
    assert not eligible[(*key, "equal_weight")]


class TestLiveGateReview:
    """The dashboard's serving-diverged alert is the live gate's own verdict
    (2026-12-17 review: it pooled every release, semantics and window)."""

    KEY = ("hourly", "temp_c", "24-48h")

    @staticmethod
    def cohorts(selected, *rows):
        """Live cohorts of (release_id, n, live_mae) for the selected method."""
        return pl.DataFrame(
            [
                {
                    "product": "hourly",
                    "variable": "temp_c",
                    "truth_semantics": "inst",
                    "lead_bucket": "24-48h",
                    "method_id": selected.method_id,
                    "release_id": release_id,
                    "n": n,
                    "live_mae": live_mae,
                    "live_rmse": live_mae,
                }
                for release_id, n, live_mae in rows
            ]
        )

    @staticmethod
    def scored(selected, now, *, failing, ages_days, rows_per_cohort):
        """``scored_history`` rows: one release cohort per age, all failing or not."""
        error = 20.0 if failing else 0.0
        return pl.DataFrame(
            [
                {
                    "product": "hourly",
                    "variable": "temp_c",
                    "truth_semantics": "inst",
                    "lead_bucket": "24-48h",
                    "method_id": selected.method_id,
                    "dataset_fingerprint": "dataset",
                    "release_id": selected.release_id,
                    "serving_build": "earlier-build",
                    "issued_at": now - timedelta(days=age, hours=case),
                    "valid_time": now - timedelta(days=age, hours=case - 30),
                    "valid_day": (now - timedelta(days=age)).date(),
                    "lead_hours": 30.0,
                    "y_pred": 20.0 + error,
                    "y_true": 20.0,
                    "q05": None,
                    "q95": None,
                }
                for age in ages_days
                for case in range(rows_per_cohort)
            ],
            schema=verification.SCORED_SCHEMA,
        )

    def test_a_scope_of_pinned_slices_reads_no_gate_evidence(
        self, approved_archive, monkeypatch
    ):
        """A same-method pin stayed in the gate's input, so a promotion with
        only pinned slices in scope read the station database and failed when
        it was unavailable (2026-12-17 review)."""
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        config = self.pinned(config, selected, "approved")

        def unavailable(*_args, **_kwargs):
            raise OSError("station database unavailable")

        monkeypatch.setattr(selection_module, "live_evidence", unavailable)
        monkeypatch.setattr(
            selection_module, "_load_evidence", lambda *_a, **_k: ScoreScanResult()
        )
        promoted = selection_module.promote_methods(
            config, config.dataset.dir / "scores", products=frozenset({"hourly"})
        )
        assert promoted.gate_verdicts == ()
        kept = promoted.selections[self.KEY]
        assert (kept.method_id, kept.pinned) == (selected.method_id, True)

    def test_a_mature_slice_without_a_promise_is_not_judged(
        self, approved_archive, monkeypatch
    ):
        """A mature approval with no backtest MAE counted as judged, so the
        alert said nothing though the gate skipped it (2026-12-17 review)."""
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        approved = selection_module._approved_choices

        def without_mae(*args, **kwargs):
            return {
                key: replace(choice, selection=replace(choice.selection, mae=None))
                if key == self.KEY
                else choice
                for key, choice in approved(*args, **kwargs).items()
            }

        monkeypatch.setattr(selection_module, "_approved_choices", without_mae)
        evidence = selection_module.LiveEvidence(
            self.cohorts(selected, (selected.release_id, 30, 20.0)), pl.DataFrame()
        )
        review = selection_module.live_gate_review(
            config, datetime.now(UTC), evidence=evidence
        )
        live_key = (*self.KEY, selected.method_id)
        assert review.failures == ()
        assert review.unpromised == (live_key,)
        assert live_key not in dict(review.pending)
        assert review.judged == 0

    def test_the_alert_fails_exactly_what_promotion_gates(
        self, approved_archive, monkeypatch
    ):
        from grounded_weather_forecast.reports.alerts import (
            AlertInputs,
            evaluate_alerts,
        )

        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        evidence = selection_module.LiveEvidence(
            self.cohorts(selected, (selected.release_id, 30, 20.0)), pl.DataFrame()
        )
        monkeypatch.setattr(
            selection_module, "live_evidence", lambda *_a, **_k: evidence
        )
        monkeypatch.setattr(
            selection_module, "slice_winners", lambda *_a, **_k: pl.DataFrame()
        )
        monkeypatch.setattr(selection_module, "_reference_candidates", lambda *_a: ())
        now = datetime.now(UTC)
        review = selection_module.live_gate_review(config, now)
        promoted = selection_module.promote_methods(
            config, config.dataset.dir / "scores", products=frozenset({"hourly"})
        )

        def verdicts(found):
            return [
                (v.product, v.variable, v.lead_bucket, v.method_id, v.detail)
                for v in found
            ]

        assert verdicts(review.failures) == verdicts(promoted.gate_verdicts)
        assert len(review.failures) == 1
        reds = [
            alert
            for alert in evaluate_alerts(
                AlertInputs(config=config, now=now, live_gate=review)
            )
            if alert.panel_id == "serving-diverged" and alert.severity == "red"
        ]
        (gated,) = promoted.gate_verdicts
        assert [alert.message for alert in reds] == [
            f"[hourly.temp_c 24-48h] {selection_module.gate_reason(gated)} — the "
            "serving path has diverged from what the backtest promised"
        ]
        assert "replacement blocked" not in reds[0].message

    def test_cohorts_of_other_releases_are_not_its_evidence(
        self, approved_archive, monkeypatch
    ):
        """A cohort from a release the gate does not pool for this approval,
        such as one evaluated against another truth target, cannot fail it."""
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        live = self.cohorts(
            selected,
            (selected.release_id, 30, float(selected.mae)),
            ("release-of-another-target", 300, 20.0),
        )
        review = selection_module.live_gate_review(
            config,
            datetime.now(UTC),
            evidence=selection_module.LiveEvidence(live, pl.DataFrame()),
        )
        assert review.failures == ()
        # Judged on its own release's 30 cases; the other release's 300 do
        # not count toward its floor.
        assert review.judged == 1
        assert (*self.KEY, selected.method_id) not in dict(review.pending)

    @pytest.mark.parametrize(
        ("ages_days", "rows_per_cohort", "fails"),
        [
            (range(1, 7), 4, True),  # six cohorts below the report's 5-row floor
            ((20,), 30, False),  # outside the gate's 14-day window
            ((2,), 30, True),
        ],
        ids=["short-cohorts", "twenty-days-old", "recent"],
    )
    def test_the_review_reads_the_gates_window_and_floor(
        self, approved_archive, monkeypatch, ages_days, rows_per_cohort, fails
    ):
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        now = datetime.now(UTC)
        scored = self.scored(
            selected,
            now,
            failing=True,
            ages_days=ages_days,
            rows_per_cohort=rows_per_cohort,
        )

        def windowed(*_args, issued_after, issued_before, **_kwargs):
            return scored.filter(
                (pl.col("issued_at") >= issued_after)
                & (pl.col("issued_at") < issued_before)
            )

        config.predict.history_path.parent.mkdir(parents=True, exist_ok=True)
        config.predict.history_path.touch()
        monkeypatch.setattr(verification, "scored_history", windowed)
        evidence = selection_module.live_evidence(
            config, now, truth=(None, pl.DataFrame(), None)
        )
        review = selection_module.live_gate_review(config, now, evidence=evidence)
        assert bool(review.failures) is fails

    @staticmethod
    def pinned(config, selected, pin):
        """``config`` pinning hourly temp_c to the approval's method or another."""
        if pin == "other":
            pin = next(
                method
                for method in ("equal_weight", "grounded_equal_weight")
                if method != selected.method_id
            )
        else:
            pin = selected.method_id
        return replace(
            config,
            predict=replace(config.predict, methods={"hourly.temp_c": pin}),
        )

    @pytest.mark.parametrize("pin", ["approved", "other"])
    def test_a_pin_is_listed_and_never_gated(self, approved_archive, monkeypatch, pin):
        """A valid pin over another method serves the pin, yet the approval
        under it was gated and shown red (2026-12-17 review)."""
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        config = self.pinned(config, selected, pin)
        live = self.cohorts(selected, (selected.release_id, 30, 20.0))
        review = selection_module.live_gate_review(
            config,
            datetime.now(UTC),
            evidence=selection_module.LiveEvidence(live, pl.DataFrame()),
        )
        assert review.failures == ()  # a pin is never gated
        assert review.pins == (("hourly", "temp_c"),)
        # Only the fixture's daily approval is left to gate.
        assert review.approved == 1
        assert all(key[:2] != self.KEY[:2] for key, _ in review.pending)

    def test_promotion_never_gates_an_approval_carried_under_a_pin(
        self, approved_archive, monkeypatch
    ):
        config, _, _, _, initial = approved_archive
        selected = initial.selections[self.KEY]
        config = self.pinned(config, selected, "other")
        evidence = selection_module.LiveEvidence(
            self.cohorts(selected, (selected.release_id, 30, 20.0)), pl.DataFrame()
        )
        monkeypatch.setattr(
            selection_module, "live_evidence", lambda *_a, **_k: evidence
        )
        # No new evidence: the approval is carried forward, not re-elected.
        monkeypatch.setattr(
            selection_module, "_load_evidence", lambda *_a, **_k: ScoreScanResult()
        )
        promoted = selection_module.promote_methods(
            config, config.dataset.dir / "scores", products=frozenset({"hourly"})
        )
        assert promoted.gate_verdicts == ()
        kept = promoted.selections[self.KEY]
        assert (kept.method_id, kept.evaluation_id) == (
            selected.method_id,
            selected.evaluation_id,
        )
