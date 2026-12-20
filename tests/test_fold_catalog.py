import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest
from backtest.test_minutely import minutely_case
from conftest import synthetic_hourly_matrix, write_config
from polars.testing import assert_frame_equal
from test_lab_catalog import lab

from grounded_weather_forecast import fold_catalog, journal_pipeline
from grounded_weather_forecast import lab_catalog as catalog
from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.backtest.minutely import (
    MinutelyRequest,
    run_minutely_backtest,
)
from grounded_weather_forecast.backtest.splits import select_origin
from grounded_weather_forecast.contracts import (
    TruthSemantics,
    daily_variable,
    hourly_variable,
)
from grounded_weather_forecast.fold_catalog import evaluate
from grounded_weather_forecast.journal import Journal, JournalError
from grounded_weather_forecast.serve.dataset_snapshot import LiveDatasetSnapshot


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
    Path(catalog.Artifact(**artifact).local(lab).path).write_bytes(b"broken")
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


def test_complete_product_reopens_after_original_is_absent(lab, tmp_path, monkeypatch):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    matrix = synthetic_hourly_matrix(days=13)
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    catalog.dataset(lab, {"fingerprint": "unknown", "files": {"matrix": "fixture"}})
    truth = matrix.select(
        pl.col("valid_time").alias("valid_hour"), "t__temp_c__inst"
    ).unique("valid_hour")

    def forbidden(_self):
        pytest.fail("managed publication materialized the product")

    with monkeypatch.context() as stream:
        stream.setattr(fold_catalog.ProductRun, "scores", property(forbidden))
        result = fold_catalog.evaluate_product(
            lab, matrix, request, config, truth=truth
        )
    expected = result.scores
    assert len(lab.head("manifests").data()["partitions"]) > 1
    run = result.evaluation.evaluation_id
    assert lab.head("evaluations").data()["run"] == run
    with pytest.raises(JournalError, match="complete live"):
        fold_catalog.publish_product(
            lab,
            replace(result, manifest=result.manifest - 1),
            matrix,
            request,
            config=config,
            truth=truth,
        )
    folder = tmp_path / "restored"
    folder.mkdir()
    restored = catalog.backup_lab(lab, folder / "lab.sqlite")
    for obj in catalog.retained(lab).values():
        Path(obj.path).unlink()
    catalog.verify_backup(restored)
    assert_frame_equal(catalog.evaluation_scores(restored, run), expected)
    resumed = evaluate(restored, matrix, request, config)
    assert resumed.reused == len(fold_catalog.retained_partitions(restored))


def test_dropped_score_batch_blocks_manifest(lab, tmp_path, monkeypatch):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    original = fold_catalog.iter_backtest_scores

    def incomplete(*args, **kwargs):
        for frame in original(*args, **kwargs):
            yield frame.slice(1)

    monkeypatch.setattr(fold_catalog, "iter_backtest_scores", incomplete)
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    with pytest.raises(JournalError, match="coverage"):
        evaluate(lab, synthetic_hourly_matrix(days=12), request, config)
    assert lab.head("plans") and not lab.head("manifests")


def test_pinned_identity_rejects_dataset_swap_before_planning_and_at_commit(
    lab, tmp_path
):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    matrix = synthetic_hourly_matrix(days=13)
    with pytest.raises(fold_catalog.DatasetChangedError):
        evaluate(lab, matrix, request, config, pinned_dataset="generation-A")
    assert lab.head("plans") is None

    def swap(_index):
        (config.dataset.dir / "manifest.json").write_text(
            '{"fingerprint":"generation-B"}'
        )

    with pytest.raises(fold_catalog.DatasetChangedError):
        evaluate(
            lab, matrix, request, config, after_fold=swap, pinned_dataset="unknown"
        )
    assert lab.head("manifests") is None


def test_empty_fold_outcomes_require_maturity_evidence(lab, tmp_path, monkeypatch):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    with pytest.raises(fold_catalog.EmptyProductError) as short:
        evaluate(lab, synthetic_hourly_matrix(days=2), request, config)
    assert short.value.outcome.pending_reason == "insufficient_history"
    matrix = synthetic_hourly_matrix(days=13)
    monkeypatch.setattr(
        fold_catalog, "_compute", lambda *args: fold_catalog.empty_scores()
    )
    with pytest.raises(fold_catalog.EmptyProductError) as mature:
        evaluate(lab, matrix, request, config)
    assert mature.value.outcome.status == "failed"

    def waiting(*args):
        args[-1].awaiting_tests += 1
        return fold_catalog.empty_scores()

    monkeypatch.setattr(fold_catalog, "_compute", waiting)
    with pytest.raises(fold_catalog.EmptyProductError) as future:
        evaluate(lab, matrix, request, config)
    assert future.value.outcome.pending_reason == "awaiting_truth"
    assert lab.head("manifests") is None


def test_fold_scores_do_not_depend_on_the_maturity_clock(tmp_path):
    """Partitions are keyed by fold content, not by the evaluation snapshot.

    Reusing a cached empty fold is safe only because the snapshot clock feeds
    the diagnostics (awaiting versus overdue truth), never the scored rows: a
    fold that is empty for lack of truth stays empty until the matrix itself
    changes, which changes its work key (2026-12-20 review of #263). If this
    fails, the clock must join the key.
    """
    from grounded_weather_forecast.backtest.outcomes import (  # noqa: PLC0415
        BacktestDiagnostics,
    )

    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    matrix = synthetic_hourly_matrix(days=13)
    cutoff = matrix["valid_time"].max() - timedelta(days=4)
    withheld = matrix.with_columns(
        pl.when(pl.col("valid_time") > cutoff)
        .then(None)
        .otherwise(pl.col("t__temp_c__inst"))
        .alias("t__temp_c__inst")
    )
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    folds = fold_catalog._timeline(
        withheld, request, config, None, BacktestDiagnostics()
    )
    identity = ("evaluation_id", "evaluation_created_at")
    heights = []
    for fold in folds:
        early, late = (
            BacktestDiagnostics(snapshot_at=fold.origin + offset)
            for offset in (timedelta(0), timedelta(days=365))
        )
        first, second = (
            fold_catalog._compute(withheld, request, config, fold.origin, None, d)
            for d in (early, late)
        )
        assert_frame_equal(first.drop(identity), second.drop(identity))
        assert (early.awaiting_tests, late.overdue_tests) != (0, 0)
        heights.append(first.height)
    assert 0 in heights and any(heights)


def test_corrupt_manifest_and_polars_error_raise_integrity_errors_not_product_failure(
    lab, tmp_path, monkeypatch
):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    config.dataset.dir.mkdir(parents=True, exist_ok=True)
    matrix = synthetic_hourly_matrix(days=13)
    truth = matrix.select(
        pl.col("valid_time").alias("valid_hour"), "t__temp_c__inst"
    ).unique("valid_hour")
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    scope = journal_pipeline.Scope(
        (hourly_variable("temp_c"),), ("equal_weight",), "expanding"
    )
    semantics = {"temp_c": TruthSemantics.INSTANTANEOUS}
    manifest_path = config.dataset.dir / "manifest.json"

    for corrupt_body in ("{not-json", "[]"):
        manifest_path.write_text(corrupt_body)
        with pytest.raises(fold_catalog.DatasetChangedError, match="unreadable"):
            evaluate(lab, matrix, request, config)
        with pytest.raises(fold_catalog.DatasetChangedError, match="unreadable"):
            fold_catalog.require_dataset(config, "gen-1")
        snap = LiveDatasetSnapshot(
            "gen-1", matrix, pl.DataFrame(), pl.DataFrame(), truth_hourly=truth
        )
        with (
            catalog.run(lab, "backtest") as parent,
            pytest.raises(fold_catalog.DatasetChangedError, match="unreadable"),
        ):
            journal_pipeline._one_product(
                lab, parent, config, snap, "hourly", scope, semantics
            )

    for bad_manifest in (
        {"fingerprint": "gen-1"},
        {
            "fingerprint": "gen-1",
            "files": {"hourly_matrix": {"sha256_16": "0" * 16}},
        },
    ):
        manifest_path.write_text(json.dumps(bad_manifest))
        with pytest.raises(JournalError, match="dataset integrity check failed"):
            evaluate(lab, matrix, request, config, pinned_dataset="gen-1")
        snap = LiveDatasetSnapshot(
            "gen-1", matrix, pl.DataFrame(), pl.DataFrame(), truth_hourly=truth
        )
        with (
            catalog.run(lab, "backtest") as parent,
            pytest.raises(JournalError, match="dataset integrity check failed"),
        ):
            journal_pipeline._one_product(
                lab, parent, config, snap, "hourly", scope, semantics
            )
    assert lab.head("manifests") is None

    manifest_path.unlink()
    evaluate(lab, matrix, request, config)

    def broken_scan(*_args, **_kwargs):
        raise pl.exceptions.ComputeError("corrupt parquet page")

    monkeypatch.setattr(fold_catalog, "scan_score_file", broken_scan)
    with pytest.raises(JournalError, match="corrupt partition artifact"):
        evaluate(lab, matrix, request, config)
    snap_unknown = LiveDatasetSnapshot(
        "unknown", matrix, pl.DataFrame(), pl.DataFrame(), truth_hourly=truth
    )
    with (
        catalog.run(lab, "backtest") as parent,
        pytest.raises(JournalError, match="corrupt partition artifact"),
    ):
        journal_pipeline._one_product(
            lab, parent, config, snap_unknown, "hourly", scope, semantics
        )


def _write_minutely_generation(
    dataset_dir: Path, matrix: pl.DataFrame, truth: pl.DataFrame, fingerprint: str
) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    hourly_path = dataset_dir / "hourly_matrix_live.parquet"
    minute_path = dataset_dir / "truth_minute.parquet"
    matrix.write_parquet(hourly_path)
    truth.write_parquet(minute_path)
    manifest = {
        "fingerprint": fingerprint,
        "files": {
            "hourly_matrix": {
                "sha256_16": hashlib.sha256(hourly_path.read_bytes()).hexdigest()[:16]
            },
            "truth_minute": {
                "sha256_16": hashlib.sha256(minute_path.read_bytes()).hexdigest()[:16]
            },
        },
    }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest))


def test_cross_generation_minutely_fold_reuse_on_appended_timestamps(
    lab, tmp_path, monkeypatch
):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=5\nstep_days=3\n"
    )
    full_matrix, full_truth = minutely_case(days=13)
    cutoff = full_matrix["issue_time"].min() + timedelta(days=10)
    matrix_g1 = full_matrix.filter(pl.col("issue_time") < cutoff)
    truth_g1 = full_truth.filter(pl.col("valid_time") < cutoff)
    request = MinutelyRequest(variables=("temp_c",), minute_step=10)

    _write_minutely_generation(config.dataset.dir, matrix_g1, truth_g1, "gen-1")
    first = evaluate(lab, matrix_g1, request, config, truth=truth_g1)
    first_origins = sorted(first.scores["fold_origin"].unique().to_list())
    assert len(first_origins) >= 2

    # Appending future minutely timestamps alone reuses every earlier fold across generations.
    _write_minutely_generation(config.dataset.dir, matrix_g1, full_truth, "gen-1b")
    with monkeypatch.context() as patch:
        patch.setattr(
            fold_catalog,
            "_compute",
            lambda *_args, **_kwargs: pytest.fail("unexpected minutely refit"),
        )
        reused_all = evaluate(lab, matrix_g1, request, config, truth=full_truth)
    assert reused_all.reused == len(first_origins)
    assert reused_all.evaluation.dataset_fingerprint == "gen-1b"
    assert_frame_equal(
        stable(reused_all.scores),
        stable(first.scores).with_columns(
            pl.lit("gen-1b").alias("dataset_fingerprint")
        ),
    )

    # Appending both new snapshots and new minutely timestamps still reuses the unchanged earlier fold.
    _write_minutely_generation(config.dataset.dir, full_matrix, full_truth, "gen-2")
    original_compute = fold_catalog._compute
    computed_origins: list[object] = []

    def spy_compute(matrix, req, cfg, origin, truth, diagnostics):
        computed_origins.append(origin)
        return original_compute(matrix, req, cfg, origin, truth, diagnostics)

    monkeypatch.setattr(fold_catalog, "_compute", spy_compute)
    second = evaluate(lab, full_matrix, request, config, truth=full_truth)
    assert second.reused >= 1
    assert first_origins[0] not in computed_origins
    assert second.evaluation.dataset_fingerprint == "gen-2"
    assert_frame_equal(
        stable(second.scores),
        stable(run_minutely_backtest(full_matrix, full_truth, request, config)),
    )


def test_check_rejects_tampered_provenance_and_symlinked_partitions(lab, tmp_path):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=4\nstep_days=3\n"
    )
    matrix = synthetic_hourly_matrix(days=13)
    request = BacktestRequest((hourly_variable("temp_c"),), ("equal_weight",))
    result = evaluate(lab, matrix, request, config)
    origin = result.scores["fold_origin"][0]
    fold_frame = result.scores.filter(pl.col("fold_origin") == origin)
    fold_catalog._check(fold_frame, result.evaluation, origin)

    with pytest.raises(JournalError, match="changed fold provenance"):
        fold_catalog._check(
            fold_frame.with_columns(pl.lit("rolling").alias("window")),
            result.evaluation,
            origin,
        )
    with pytest.raises(JournalError, match="changed fold semantics"):
        fold_catalog._check(
            fold_frame.with_columns(pl.lit("mean").alias("semantics")),
            result.evaluation,
            origin,
        )
    with pytest.raises(JournalError, match="changed fold provenance"):
        fold_catalog._check(
            fold_frame.with_columns(pl.lit('["alpha"]').alias("source_set_json")),
            result.evaluation,
            origin,
        )
    with pytest.raises(JournalError, match="duplicate scored cases"):
        fold_catalog._check(
            pl.concat([fold_frame, fold_frame.head(1)]),
            result.evaluation,
            origin,
        )

    sym_root = tmp_path / "symlink_lab"
    sym_root.mkdir()
    sym_lab = Journal.create(sym_root / "lab.sqlite", "lab", "fixture")
    target = tmp_path / "elsewhere_partitions"
    target.mkdir()
    (sym_root / "partitions").symlink_to(target, target_is_directory=True)
    with pytest.raises(JournalError, match="redirected partitions directory"):
        evaluate(sym_lab, matrix, request, config)
