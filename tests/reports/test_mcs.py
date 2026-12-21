from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from conftest import write_config

import grounded_weather_forecast.serve.selection as selection_module
from grounded_weather_forecast.dataset import matrix
from grounded_weather_forecast.reports import verification
from grounded_weather_forecast.reports.eprocess import EProcessStore
from grounded_weather_forecast.reports.leaderboard import (
    _ReferenceAvailability,
    _seq_gate,
    leaderboard,
    slice_winners,
)
from grounded_weather_forecast.reports.mcs import (
    MIN_BLOCKS,
    CollapsedLosses,
    block_length_for,
    collapsed_loss_matrix,
    model_confidence_set,
    separated_from_references,
)
from grounded_weather_forecast.serve.selection import Selection, apply_live_gate
from grounded_weather_forecast.timeutil import utc


def losses_matrix(n=120, n_methods=10, best=None, seed=5):
    rng = np.random.default_rng(seed)
    losses = 1.0 + rng.normal(0.0, 0.3, size=(n, n_methods))
    if best is not None:
        losses[:, best] -= 0.5  # genuinely dominant
    return np.abs(losses)


class TestModelConfidenceSet:
    def test_equal_methods_mostly_survive(self):
        """Winner's-curse guard: near-equal methods stay indistinguishable."""
        ids = tuple(f"m{i}" for i in range(10))
        result = model_confidence_set(losses_matrix(), ids, alpha=0.1)
        assert len(result.survivors) >= 8

    def test_dominant_method_prunes_the_field(self):
        ids = tuple(f"m{i}" for i in range(10))
        result = model_confidence_set(losses_matrix(best=3), ids, alpha=0.1)
        assert "m3" in result.survivors
        assert len(result.survivors) < 5

    def test_thin_data_eliminates_nothing(self):
        ids = ("a", "b", "c")
        result = model_confidence_set(losses_matrix(n=5)[:, :3], ids)
        assert result.survivors == ids

    def test_deterministic_loss_difference_eliminates_worse_method(self):
        losses = np.column_stack((np.zeros(40), np.full(40, 2.0)))
        result = model_confidence_set(losses, ("challenger", "equal_weight"))
        assert result.survivors == ("challenger",)


def scores_frame(gap: float, n_times=200, seed=9):
    """Two methods with independent errors; ``gap`` shrinks the challenger's.

    Independent noise streams matter: a deterministic per-case edge would be
    genuinely significant at any size, which is not a "near tie".
    """
    start = utc(2026, 3, 1)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_times):
        valid = start + timedelta(hours=i)
        issue = valid - timedelta(hours=30)
        truth = 10.0
        challenger_noise = rng.normal(0.0, 1.0 - gap)
        reference_noise = rng.normal(0.0, 1.0)
        rows.append(("challenger", issue, valid, truth + challenger_noise, truth))
        rows.append(("equal_weight", issue, valid, truth + reference_noise, truth))
        rows.append(("best_provider", issue, valid, truth + reference_noise, truth))
        rows.append(
            (
                "damped_grounded_equal_weight",
                issue,
                valid,
                truth + reference_noise,
                truth,
            )
        )
    return pl.DataFrame(
        {
            "method_id": [r[0] for r in rows],
            "issue_time": [r[1] for r in rows],
            "valid_time": [r[2] for r in rows],
            "y_pred": [r[3] for r in rows],
            "y_true": [r[4] for r in rows],
            "product": ["hourly"] * len(rows),
            "variable": ["temp_c"] * len(rows),
            "lead_bucket": ["24-48h"] * len(rows),
            "lead_hours": [30.0] * len(rows),
        }
    )


class TestMcsPromotionGate:
    def test_clear_winner_promotes(self):
        scores = scores_frame(gap=0.5)
        board = leaderboard(scores)
        winners = slice_winners(board, scores=scores, rule="mcs", alpha=0.1)
        assert winners["method_id"][0] == "challenger"

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize("restores_eighth_time", [False, True])
    def test_a_restored_matrix_that_is_still_thin_is_not_overflow(
        self, pooled, restores_eighth_time
    ):
        """Eight hourly rows fill one day-block: restoring them cannot help."""
        scores = scores_frame(gap=0.5, n_times=10)
        step = (pl.col("valid_time") - pl.col("valid_time").min()).dt.total_hours()
        method = pl.col("method_id")
        overflow = (method == "equal_weight") & (
            step == (0 if restores_eighth_time else 9)
        )
        abstained = ((method == "challenger") & (step >= 8)) | (
            (method == "best_provider") & (step == 0) & pl.lit(not restores_eighth_time)
        )
        scores = scores.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow | abstained)
            .then(None)
            .when(method == "challenger")
            .then(pl.col("y_true") + 0.2)
            .otherwise(pl.col("y_true") + 2.0)
            .alias("y_pred"),
        )
        if pooled:
            scores = scores.with_columns(
                pl.lit("daily").alias("product"),
                pl.lit("temp_max_c").alias("variable"),
                (step % 3)
                .replace_strict({0: "D3-4", 1: "D5-7", 2: "D8-10"})
                .alias("lead_bucket"),
            )
        matrix, _ = collapsed_loss_matrix(scores)
        assert matrix.shape[0] == 7
        winners = slice_winners(leaderboard(scores), scores, rule="mcs")
        assert winners.height == (3 if pooled else 1)
        assert set(winners["decision_gate"]) == {"mcs_thin_matrix"}
        assert set(winners["evidence_scope"]) == {"pooled_D3-10" if pooled else "slice"}

    @pytest.mark.parametrize("restores", [False, True])
    def test_overflow_label_requires_a_restorable_matrix(self, restores):
        """191 observed hours are 7 day-blocks; the overflowed 192nd makes 8."""
        scores = scores_frame(gap=0.5, n_times=200)
        step = (pl.col("valid_time") - pl.col("valid_time").min()).dt.total_hours()
        method = pl.col("method_id")
        overflow = (method == "equal_weight") & (step == (0 if restores else 199))
        abstained = ((method == "challenger") & (step >= 192)) | (
            (method == "best_provider") & (step == 0) & pl.lit(not restores)
        )
        scores = scores.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow | abstained)
            .then(None)
            .when(method == "challenger")
            .then(pl.col("y_true") + 0.2)
            .otherwise(pl.col("y_true") + 2.0)
            .alias("y_pred"),
        )
        matrix, _ = collapsed_loss_matrix(scores)
        assert matrix.shape[0] == 191
        winners = slice_winners(leaderboard(scores), scores, rule="mcs")
        assert winners["decision_gate"].to_list() == [
            "reference_overflow" if restores else "mcs_thin_matrix"
        ]

    def test_missing_dm_column_is_an_ordinary_failure(self):
        scores = scores_frame(gap=0.5, n_times=10)
        overflow = (pl.col("method_id") == "equal_weight") & (
            pl.col("valid_time") == pl.col("valid_time").max()
        )
        scores = scores.with_columns(
            overflow.alias("prediction_overflow"),
            pl.when(overflow)
            .then(None)
            .when(pl.col("method_id") == "challenger")
            .then(pl.col("y_true") + 0.2)
            .otherwise(pl.col("y_true") + 2.0)
            .alias("y_pred"),
        )
        board = leaderboard(scores).drop("dm_p_vs_equal_weight")
        assert slice_winners(board, scores)["decision_gate"].to_list() == [
            "dm_not_significant"
        ]

    def test_sequential_unavailable_pairs_are_order_independent(self, tmp_path):
        scores = scores_frame(gap=0.5, n_times=16).filter(
            (
                (pl.col("method_id") == "challenger")
                & (pl.col("valid_time").dt.hour() < 8)
            )
            | (
                (pl.col("method_id") == "best_provider")
                & (pl.col("valid_time").dt.hour() >= 8)
            )
            | (
                (pl.col("method_id") == "equal_weight")
                & (pl.col("valid_time").dt.hour() < 8)
            )
        )
        overflow = (pl.col("method_id") == "equal_weight") & (
            pl.col("valid_time").dt.hour() == 7
        )
        availability = _ReferenceAvailability(
            scores.with_columns((~overflow).alias("observed")), frozenset()
        )
        scores = scores.filter(~overflow)
        references = (
            {"method_id": "best_provider", "mae": 2.0},
            {"method_id": "equal_weight", "n_overflow": 1},
        )
        store = EProcessStore(tmp_path / "wealth.json", "cfg1", "code1")
        for order in (references, references[::-1]):
            chosen, reason = _seq_gate(
                {"method_id": "challenger"}, order, scores, {}, 0.1, store, availability
            )
            assert chosen["method_id"] == "best_provider"
            assert reason == "seq_no_matrix"
            assert not store.entries

    def test_null_semantics_use_instantaneous_scores(self) -> None:
        scores = scores_frame(gap=0.5).with_columns(
            pl.lit(None, dtype=pl.String).alias("semantics")
        )
        board = leaderboard(scores)

        assert board["truth_semantics"].unique().to_list() == ["inst"]
        winners = slice_winners(board, scores=scores, rule="mcs", alpha=0.1)
        assert winners["method_id"][0] == "challenger"

    def test_a_clear_winner_on_too_few_clock_blocks_is_held(self):
        """150 hourly rows span 7 day-blocks: rows enough, blocks not."""
        scores = scores_frame(gap=0.5, n_times=150)
        winners = slice_winners(leaderboard(scores), scores=scores, rule="mcs")
        assert winners["method_id"][0] == "equal_weight"
        assert winners["gate"][0] == "mcs_thin_matrix"

    def test_references_that_disagree_do_not_mask_a_clear_winner(self):
        """Each day a different reference fails: the joint set kept them all."""
        day = (pl.col("valid_time") - pl.col("valid_time").min()).dt.total_days() % 3
        method = pl.col("method_id")
        bad_day = (
            ((method == "best_provider") & (day == 0))
            | ((method == "equal_weight") & (day == 1))
            | ((method == "damped_grounded_equal_weight") & (day == 2))
        )
        scores = scores_frame(gap=0.5, n_times=504).with_columns(
            pl.when(method == "challenger")
            .then(pl.col("y_true") + 1.0)
            .when(bad_day)
            .then(pl.col("y_true") + 4.2)
            .otherwise(pl.col("y_true") + 1.2)
            .alias("y_pred")
        )
        matrix, methods = collapsed_loss_matrix(scores)
        joint = model_confidence_set(matrix, methods, alpha=0.1, product="hourly")
        assert set(joint.survivors) == set(methods)  # the masking this repairs

        winners = slice_winners(leaderboard(scores), scores=scores, rule="mcs")
        assert winners["method_id"][0] == "challenger"
        assert winners["decision_gate"][0] is None

    def test_one_unbeaten_reference_blocks_promotion(self):
        """Beating two of three references is not enough."""
        method = pl.col("method_id")
        hour = (pl.col("valid_time") - pl.col("valid_time").min()).dt.total_hours()
        scores = scores_frame(gap=0.5).with_columns(
            pl.when(method == "challenger")
            .then(pl.col("y_true") + 1.0 + 0.5 * (hour % 2))
            .when(method == "damped_grounded_equal_weight")
            .then(pl.col("y_true") + 1.05 + 0.5 * ((hour // 24) % 2))
            .otherwise(pl.col("y_true") + 5.0)
            .alias("y_pred")
        )
        winners = slice_winners(leaderboard(scores), scores=scores, rule="mcs")
        assert winners["method_id"][0] == "damped_grounded_equal_weight"
        assert winners["gate"][0] == "mcs_not_separated"

    def test_near_tie_keeps_the_reference(self):
        # seed 2: the challenger leads on sample MAE (the winner's-curse
        # configuration) yet the MCS keeps both, so the reference serves
        scores = scores_frame(gap=0.0, seed=2)
        board = leaderboard(scores)
        ranked = board.sort("mae")
        assert ranked["method_id"][0] == "challenger"  # lucky on the sample
        winners = slice_winners(board, scores=scores, rule="mcs", alpha=0.1)
        assert winners["method_id"][0] == "equal_weight"

    def test_collapsed_matrix_shape(self):
        scores = scores_frame(gap=0.1, n_times=20)
        built = collapsed_loss_matrix(scores)
        assert built is not None
        matrix, methods = built
        assert matrix.shape == (20, 4)
        assert methods == (
            "best_provider",
            "challenger",
            "damped_grounded_equal_weight",
            "equal_weight",
        )

    def test_ineligible_sparse_method_does_not_shrink_common_cases(self):
        scores = scores_frame(gap=0.1, n_times=20)
        sparse = (
            scores.filter(pl.col("method_id") == "challenger")
            .head(1)
            .with_columns(pl.lit("sparse").alias("method_id"))
        )
        built = collapsed_loss_matrix(
            pl.concat([scores, sparse]),
            method_ids=("best_provider", "challenger", "equal_weight"),
        )
        assert built is not None
        matrix, methods = built
        assert matrix.shape == (20, 3)
        assert "sparse" not in methods


class TestLiveGate:
    def make_selection(self, mae=1.0):
        return {
            ("hourly", "temp_c", "24-48h"): Selection(
                method_id="gbm",
                reason="won",
                n=100,
                mae=mae,
                evaluation_id="eval-gbm",
                dataset_fingerprint="dataset-a",
                release_id="release-a",
            )
        }

    def fallback(self):
        return {
            ("hourly", "temp_c", "24-48h"): Selection(
                method_id="equal_weight",
                reason="reference",
                n=88,
                mae=1.2,
                evaluation_id="eval-reference",
                dataset_fingerprint="dataset-a",
                release_id="release-a",
            )
        }

    def live_frame(
        self,
        live_mae,
        n=50,
        *,
        bucket="24-48h",
        dataset="dataset-a",
        release="release-a",
    ):
        return pl.DataFrame(
            {
                "product": ["hourly"],
                "variable": ["temp_c"],
                "lead_bucket": [bucket],
                "method_id": ["gbm"],
                "dataset_fingerprint": [dataset],
                "release_id": [release],
                "n": [n],
                "live_mae": [live_mae],
                "live_rmse": [live_mae],
                "live_bias": [0.0],
            }
        )

    def test_short_release_cohorts_still_reach_the_gate(self, tmp_path, monkeypatch):
        """The report's five-row cohort floor ran before pooling, so six
        day-long releases of four failing cases each never demoted
        (2026-12-16 review)."""
        now = utc(2026, 12, 16, 12)
        scored = pl.DataFrame(
            [
                {
                    "product": "hourly",
                    "variable": "temp_c",
                    "truth_semantics": "inst",
                    "lead_bucket": "24-48h",
                    "method_id": "gbm",
                    "dataset_fingerprint": "dataset-a",
                    "release_id": f"release-{release}",
                    "serving_build": "earlier-build",
                    "issued_at": now - timedelta(days=release + 2),
                    "valid_time": now - timedelta(days=release + 1, hours=case),
                    "valid_day": (now - timedelta(days=release + 1)).date(),
                    "lead_hours": 30.0,
                    "y_pred": 22.0,
                    "y_true": 20.0,
                    "q05": None,
                    "q95": None,
                }
                for release in range(6)
                for case in range(4)
            ],
            schema=verification.SCORED_SCHEMA,
        )
        config = write_config(tmp_path)
        config.predict.history_path.parent.mkdir(parents=True, exist_ok=True)
        config.predict.history_path.touch()
        monkeypatch.setattr(matrix, "build_truth", lambda _config: (None, None, None))
        monkeypatch.setattr(verification, "scored_history", lambda *_a, **_k: scored)
        live = selection_module.live_evidence(config, now)
        assert live.pooled.height == 6
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            live.pooled,
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "equal_weight"
        # The report keeps its floor.
        assert verification.cohort_quality(scored).is_empty()

    @pytest.mark.parametrize(
        ("pooled_loss", "current_loss", "replaced"),
        [
            (1.2, 1.2, True),  # healthy in both cohorts
            (1.2, 1.9, False),  # the current build already fails it
            (1.9, 1.2, False),  # the pooled evidence fails it
        ],
    )
    def test_a_replacement_is_judged_on_both_cohorts(
        self, pooled_loss, current_loss, replaced
    ):
        """A winner demoted by the current build was replaced by a reference
        judged only on pooled evidence, which the current build was already
        failing as well (2026-12-16 review)."""

        def rows(method, loss, n, release):
            return self.live_frame(live_mae=loss, n=n, release=release).with_columns(
                pl.lit(method).alias("method_id")
            )

        pooled = pl.concat(
            [
                rows("gbm", 1.0, 300, "release-a"),
                rows("gbm", 2.0, 30, "release-b"),
                rows("equal_weight", pooled_loss, 300, "release-a"),
            ]
        )
        current = pl.concat(
            [
                rows("gbm", 2.0, 30, "release-b"),
                rows("equal_weight", current_loss, 30, "release-b"),
            ]
        )
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            pooled,
            current_build=current,
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )[("hourly", "temp_c", "24-48h")]
        assert gated.method_id == ("equal_weight" if replaced else "gbm")

    @pytest.mark.parametrize(
        ("winner", "candidate", "replaced"),
        [
            # Failing in both cohorts: each candidate loss beats the winner's
            # loss in its own cohort, though 1.70 exceeds the pooled 1.60.
            (((1.36, 300), (4.00, 30)), ((1.26, 300), (1.70, 30)), True),
            # Failing pooled, healthy (1.40) in the current build: a candidate
            # the running build serves worse (1.45) is not a replacement.
            (((1.62, 300), (1.40, 30)), ((1.285, 300), (1.45, 30)), False),
        ],
        ids=["fails-both", "healthy-current-build"],
    )
    def test_a_replacement_beats_the_winner_cohort_by_cohort(
        self, winner, candidate, replaced
    ):
        """One failing loss (pooled first) was the bar in every cohort, so a
        candidate better in each cohort was blocked and one worse in the
        current build was chosen (2026-12-17 review)."""

        def rows(method, cohorts):
            return [
                self.live_frame(live_mae=loss, n=n, release=release).with_columns(
                    pl.lit(method).alias("method_id")
                )
                for (loss, n), release in zip(
                    cohorts, ("release-a", "release-b"), strict=True
                )
            ]

        winner_rows, candidate_rows = (
            rows("gbm", winner),
            rows("equal_weight", candidate),
        )
        pooled = pl.concat([*winner_rows, *candidate_rows])
        current = pl.concat([winner_rows[1], candidate_rows[1]])
        skill = selection_module.pooled_live_skill(pooled, None)
        key = ("hourly", "temp_c", "24-48h")
        assert skill[(*key, "gbm")].loss == pytest.approx(1.60, abs=1e-9)
        assert skill[(*key, "equal_weight")].loss == pytest.approx(1.30, abs=1e-9)
        diagnostics = []
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            pooled,
            current_build=current,
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
            diagnostics=diagnostics,
        )[key]
        assert gated.method_id == ("equal_weight" if replaced else "gbm")
        assert [verdict.verdict for verdict in diagnostics] == [
            "replaced" if replaced else "blocked"
        ]

    def test_materially_worse_live_mae_demotes(self):
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            self.live_frame(live_mae=2.0),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        selected = gated[("hourly", "temp_c", "24-48h")]
        assert selected.method_id == "equal_weight"
        assert "demoted gbm" in selected.reason
        assert selected.n == 88
        assert selected.mae == 1.2
        assert selected.evaluation_id == "eval-reference"

    def test_the_current_serving_build_can_demote_alone(self):
        """2026-12-16 review: healthy observations served by the previous
        build diluted a serving-only regression below the gap factor."""
        key = ("hourly", "temp_c", "24-48h")
        pooled = pl.concat(
            [
                self.live_frame(live_mae=1.0, n=300),
                self.live_frame(live_mae=2.0, n=30, release="release-b"),
            ]
        )
        current = self.live_frame(live_mae=2.0, n=30, release="release-b")

        def gate(live, current_build):
            return apply_live_gate(
                self.make_selection(mae=1.0),
                live,
                current_build=current_build,
                factor=1.5,
                min_n=24,
                fallbacks=self.fallback(),
            )[key]

        assert gate(pooled, None).method_id == "gbm"
        demoted = gate(pooled, current)
        assert demoted.method_id == "equal_weight"
        assert demoted.reason.endswith("in the current serving build")
        thin = self.live_frame(live_mae=2.0, n=5, release="release-b")
        assert gate(pooled, thin).method_id == "gbm"
        # Demote-only: a healthy current build never keeps a pooled failure.
        healthy = self.live_frame(live_mae=1.0, n=30, release="release-b")
        failing = self.live_frame(live_mae=2.0, n=300)
        kept = gate(failing, healthy)
        assert kept.method_id == "equal_weight"
        assert not kept.reason.endswith("in the current serving build")

    def test_delivering_method_survives(self):
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            self.live_frame(live_mae=1.1),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_thin_live_evidence_is_ignored(self):
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            self.live_frame(live_mae=5.0, n=5),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    @pytest.mark.parametrize("bad_mae", [float("nan"), float("inf")])
    def test_non_finite_live_evidence_is_ignored(self, bad_mae):
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            self.live_frame(live_mae=bad_mae),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_empty_live_frame_is_noop(self):
        selections = self.make_selection()
        assert (
            apply_live_gate(selections, pl.DataFrame(), factor=1.5, min_n=24)
            == selections
        )

    def test_another_slice_cannot_demote(self):
        """Evidence about a different slice says nothing about this one."""
        gated = apply_live_gate(
            self.make_selection(),
            self.live_frame(5.0, bucket="1-3h"),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_an_ineligible_release_cannot_demote(self):
        """A release written under an incompatible config is not evidence.

        This is the safety the old dataset/release equality check was reaching
        for, expressed where it belongs: eligibility is decided from the
        ledger, not from an identity that rotates with data volume.
        """
        gated = apply_live_gate(
            self.make_selection(),
            self.live_frame(5.0, release="release-b"),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
            eligible_releases=frozenset({"release-a"}),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_evidence_survives_a_nightly_dataset_rotation(self):
        """Regression: leads >= 24h could never accumulate enough evidence.

        `maintain` rebuilds the dataset nightly, rotating both the dataset
        fingerprint and the release id, so a 24-48h forecast's truth always
        landed after its own cohort had been retired. Neither cohort here
        reaches min_n alone; only pooling crosses the threshold.
        """
        live = pl.concat(
            [
                self.live_frame(
                    2.0, n=12, dataset="dataset-yesterday", release="release-yesterday"
                ),
                self.live_frame(2.0, n=12, dataset="dataset-a", release="release-a"),
            ]
        )
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            live,
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
            eligible_releases=frozenset({"release-yesterday", "release-a"}),
        )
        selected = gated[("hourly", "temp_c", "24-48h")]
        assert selected.method_id == "equal_weight"
        assert "demoted gbm" in selected.reason

    def test_pooled_live_mae_is_n_weighted(self):
        """Pooling must weight cohorts by their row counts, not average them."""
        live = pl.concat(
            [
                self.live_frame(1.1, n=100, release="release-a"),
                self.live_frame(5.0, n=100, release="release-b"),
            ]
        )
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            live,
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
            eligible_releases=frozenset({"release-a", "release-b"}),
        )
        assert "live MAE 3.050" in gated[("hourly", "temp_c", "24-48h")].reason

    def test_legacy_live_rows_cannot_drive_automatic_demotion(self):
        legacy = self.live_frame(5.0).drop("dataset_fingerprint", "release_id")
        assert (
            apply_live_gate(self.make_selection(), legacy, factor=1.5, min_n=24)
            == self.make_selection()
        )

    def test_a_rotated_dataset_fingerprint_no_longer_blocks_the_gate(self):
        """The dataset fingerprint hashes row counts, so it is not identity."""
        gated = apply_live_gate(
            self.make_selection(mae=1.0),
            self.live_frame(5.0, dataset="dataset-b"),
            factor=1.5,
            min_n=24,
            fallbacks=self.fallback(),
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "equal_weight"


class TestPValuesMonotone:
    def test_elimination_p_values_recorded(self):
        ids = tuple(f"m{i}" for i in range(6))
        result = model_confidence_set(losses_matrix(n_methods=6, best=0), ids)
        eliminated = set(ids) - set(result.survivors)
        assert set(result.p_values) == eliminated
        assert all(0.0 <= p < 0.1 for p in result.p_values.values())


class TestSelectionFlagsDriveBehaviour:
    """Reason text is for humans; behaviour must read the flags."""

    def _selection(self, **overrides):
        base = {
            "method_id": "gbm",
            "reason": "lowest backtest MAE",
            "n": 40,
            "mae": 1.0,
            "dataset_fingerprint": "dataset-a",
        }
        return {("hourly", "temp_c", "24-48h"): Selection(**(base | overrides))}

    def _live(self):
        return pl.DataFrame(
            {
                "product": ["hourly"],
                "variable": ["temp_c"],
                "lead_bucket": ["24-48h"],
                "method_id": ["gbm"],
                "dataset_fingerprint": ["dataset-a"],
                "release_id": ["release-a"],
                "n": [50],
                "live_mae": [5.0],
                "live_rmse": [5.0],
                "live_bias": [0.0],
            }
        )

    def test_a_pinned_method_is_never_demoted(self):
        gated = apply_live_gate(
            self._selection(pinned=True, reason="pinned in config"),
            self._live(),
            factor=1.5,
            min_n=24,
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_rewording_the_reason_does_not_change_the_verdict(self):
        """The old code matched the literal string, so a reword silently
        turned a pinned method into a demotable one."""
        gated = apply_live_gate(
            self._selection(pinned=True, reason="pinned by operator config"),
            self._live(),
            factor=1.5,
            min_n=24,
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "gbm"

    def test_an_unpinned_method_with_pinned_sounding_text_is_still_gated(self):
        gated = apply_live_gate(
            self._selection(reason="pinned in config"),
            self._live(),
            factor=1.5,
            min_n=24,
            fallbacks={
                ("hourly", "temp_c", "24-48h"): Selection(
                    "equal_weight", "reference", n=40, mae=1.0
                )
            },
        )
        assert gated[("hourly", "temp_c", "24-48h")].method_id == "equal_weight"


class TestGuardedReplacement:
    KEY = ("hourly", "temp_c", "24-48h")

    def gate(self, candidates=(), reference_live=None, method="winner"):
        live = [
            {
                "product": self.KEY[0],
                "variable": self.KEY[1],
                "lead_bucket": self.KEY[2],
                "method_id": method,
                "release_id": "release",
                "n": 30,
                "live_mae": 3.0,
            }
        ]
        for name, (n, error) in (reference_live or {}).items():
            live.append(live[0] | {"method_id": name, "n": n, "live_mae": error})
        self.diagnostics = []
        return apply_live_gate(
            {self.KEY: Selection(method, "winner", n=30, mae=1.0)},
            pl.DataFrame(live),
            factor=1.5,
            min_n=24,
            candidates={self.KEY: candidates},
            diagnostics=self.diagnostics,
        )[self.KEY]

    @pytest.mark.parametrize(
        "error", [None, float("nan"), float("inf"), -1.0, 3.0, 4.0]
    )
    def test_unscored_or_worse_reference_blocks_replacement(self, error):
        result = self.gate((Selection("reference", "reference", mae=error),))
        assert result.method_id == "winner"
        assert result.mae == 1.0
        assert result.reason == "winner"
        assert "live gate failed" in self.diagnostics[0].detail
        assert "replacement blocked" in self.diagnostics[0].detail

    def test_missing_reference_is_recorded(self):
        assert self.gate().reason == "winner"
        assert "replacement blocked" in self.diagnostics[0].detail

    @pytest.mark.parametrize("live", [3.0, 1.6])
    def test_mature_bad_live_reference_is_vetoed(self, live):
        result = self.gate(
            (Selection("reference", "reference", mae=1.0),), {"reference": (24, live)}
        )
        assert result.method_id == "winner"

    def test_immature_reference_uses_backtest_proxy(self):
        result = self.gate(
            (Selection("reference", "reference", mae=1.0),), {"reference": (23, 8.0)}
        )
        assert result.method_id == "reference"

    def test_ranks_by_conservative_live_or_backtest_error(self):
        result = self.gate(
            (
                Selection("a", "reference", mae=1.5),
                Selection("b", "reference", mae=1.3),
            ),
            {"a": (30, 1.7)},
        )
        assert result.method_id == "b"

    def test_exact_tie_prefers_equal_weight_then_reference_order(self):
        a, b, equal = (
            Selection(name, "reference", mae=1.2) for name in ("a", "b", "equal_weight")
        )
        assert self.gate((a, b, equal)).method_id == "equal_weight"
        assert self.gate((b, a)).method_id == "b"

    def test_reference_method_can_be_replaced_by_another_reference(self):
        result = self.gate(
            (Selection("best_provider", "reference", mae=1.2),), method="equal_weight"
        )
        assert result.method_id == "best_provider"

    def test_same_method_is_not_a_replacement(self):
        assert (
            self.gate((Selection("winner", "reference", mae=1.0),)).method_id
            == "winner"
        )


def _collapsed(times):
    return CollapsedLosses(
        losses=np.zeros((len(times), 2)),
        method_ids=("a", "b"),
        valid_times=np.array(times, dtype="datetime64[us]"),
    )


class TestClockBlocks:
    """Blocks are counted in clock time, not rows (2026-12-16 review, C1)."""

    def test_contiguous_hourly_rows(self):
        start = datetime(2026, 3, 1)
        assert _collapsed([start + timedelta(hours=i) for i in range(150)]).thin(
            "hourly"
        )
        nine_days = _collapsed([start + timedelta(hours=i) for i in range(200)])
        assert nine_days.clock_blocks("hourly", None) == 9
        assert not nine_days.thin("hourly")

    def test_gaps_count_only_blocks_that_hold_rows(self):
        start = datetime(2026, 3, 1)
        # 200 rows, but crammed into the first and last of 20 days.
        times = [start + timedelta(minutes=30 * i) for i in range(100)]
        times += [start + timedelta(days=19, minutes=7 * i) for i in range(100)]
        collapsed = _collapsed(times)
        assert collapsed.clock_blocks("hourly", None) == 4
        assert collapsed.thin("hourly")

    def test_daily_blocks_are_three_days(self):
        start = datetime(2026, 3, 1)
        dates = [start + timedelta(days=i) for i in range(24)]
        assert _collapsed(dates).clock_blocks("daily", None) == 8
        assert _collapsed(dates[:21]).thin("daily")

    def test_a_configured_length_sets_the_block(self):
        start = datetime(2026, 3, 1)
        collapsed = _collapsed([start + timedelta(hours=i) for i in range(96)])
        assert collapsed.clock_blocks("hourly", 12) == 8
        assert collapsed.clock_blocks("hourly", None) == 4

    def test_sparse_rows_need_blocks_the_sampler_draws(self):
        """8 daily rows a block apart fill 8 clock windows, but the sampler
        draws 8 // 3 = 2 blocks of three rows (2026-12-16 review)."""
        start = datetime(2026, 3, 1)
        sparse = _collapsed([start + timedelta(days=3 * i) for i in range(8)])
        assert sparse.clock_blocks("daily", None) == 8
        assert sparse.thin("daily")

    def test_a_configured_length_is_capped_at_half_the_series(self):
        assert block_length_for("hourly", 30, 24) == 15
        assert block_length_for("hourly", 30, 12) == 12
        assert block_length_for("hourly", 300, 0) == 24

    def test_a_sparse_daily_slice_is_held_through_the_gate(self):
        scores = scores_frame(gap=0.9, n_times=8).with_columns(
            pl.lit("daily").alias("product"),
            pl.lit("temp_max_c").alias("variable"),
            pl.lit("D1").alias("lead_bucket"),
            (
                pl.col("valid_time").min()
                + (pl.col("valid_time") - pl.col("valid_time").min()) * 72
            ).alias("valid_time"),
        )
        winners = slice_winners(leaderboard(scores), scores=scores, rule="mcs")
        assert winners["decision_gate"].to_list() == ["mcs_thin_matrix"]


def _equal_skill(rng, n, phi):
    """Two equal-skill loss series sharing weather, AR(phi) in their own noise."""
    noise = rng.standard_normal((n, 2))
    if phi:
        for row in range(1, n):
            noise[row] = phi * noise[row - 1] + np.sqrt(1 - phi**2) * noise[row]
    return 1.0 + 0.5 * rng.standard_normal((n, 1)) + noise


def _false_separation(blocks, length, phi, reps=150):
    rng = np.random.default_rng(7 * blocks + length + int(10 * phi))
    false = 0
    for _ in range(reps):
        losses = _equal_skill(rng, blocks * length, phi)
        result = model_confidence_set(
            losses, ("a", "b"), alpha=0.1, n_bootstrap=200, block_length=length
        )
        false += len(result.survivors) < 2
    return false / reps


def test_the_block_floor_removes_the_worst_false_separation():
    """Two equal-skill methods at alpha 0.1, iid and AR(0.6) noise.

    The moving-block bootstrap is oversized at these lengths: about 0.15
    even with 8 blocks. With 2 blocks it was 0.28-0.42, which is the regime
    the floor now holds. The test pins both, so a change to either shows.
    """
    admitted, refused = [], []
    for phi in (0.0, 0.6):
        for length in (12, 24, 48):
            admitted.append(_false_separation(MIN_BLOCKS, length, phi))
            refused.append(_false_separation(2, length, phi))
    assert max(admitted) <= 0.25
    assert sum(admitted) / len(admitted) <= 0.2
    assert min(refused) > sum(admitted) / len(admitted)
    assert sum(refused) / len(refused) >= 0.28


def _built(losses, methods=("candidate", "near", "far", "farther")):
    start = np.datetime64("2026-03-01T00:00:00", "us")
    return CollapsedLosses(
        losses=losses,
        method_ids=methods,
        valid_times=start + np.arange(losses.shape[0]) * np.timedelta64(1, "h"),
    )


class TestSeparatedFromReferences:
    REFERENCES = ("near", "far", "farther")

    def test_no_references_separate_nothing(self):
        built = _built(losses_matrix(n=400, n_methods=4, best=0))
        assert not separated_from_references(built, "candidate", ())

    def test_a_worse_candidate_is_never_separated(self):
        built = _built(losses_matrix(n=400, n_methods=4, best=1))
        assert not separated_from_references(
            built, "candidate", self.REFERENCES, product="hourly"
        )

    def test_columns_are_read_by_method_not_by_position(self):
        losses = losses_matrix(n=400, n_methods=4, best=3)
        methods = ("far", "farther", "near", "candidate")
        assert separated_from_references(
            _built(losses, methods), "candidate", self.REFERENCES, product="hourly"
        )

    @pytest.mark.parametrize("phi", [0.0, 0.6])
    def test_beating_bad_references_does_not_excuse_an_equal_one(self, phi):
        """No multiplicity correction: the equal pair alone bounds the error.

        The bound is the pair test's own size, which the block floor test
        above pins at up to 0.25 for these lengths.
        """
        rng = np.random.default_rng(41 + int(10 * phi))
        reps = 100
        false = 0
        for _ in range(reps):
            equal = _equal_skill(rng, MIN_BLOCKS * 24, phi)
            worse = equal.mean(axis=1, keepdims=True) + 5.0
            built = _built(np.hstack((equal, worse, worse + 1.0)))
            false += separated_from_references(
                built,
                "candidate",
                self.REFERENCES,
                n_bootstrap=200,
                product="hourly",
            )
        assert false / reps <= 0.2
