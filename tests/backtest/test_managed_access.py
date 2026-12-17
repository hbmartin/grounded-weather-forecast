import errno
import json
import os
import shutil
from pathlib import Path

import polars as pl
import pytest
from conftest import write_config

from grounded_weather_forecast import cli
from grounded_weather_forecast.backtest import access, progress, score_storage
from grounded_weather_forecast.backtest.outcomes import ProductBacktestOutcome
from grounded_weather_forecast.backtest.score_receipt import read_published_truth
from grounded_weather_forecast.serve import selection
from grounded_weather_forecast.status import COMMAND_OUTCOME_PATH, MANAGED_BACKTEST


def test_probe_reports_rename_failure_and_cleans_up(tmp_path, monkeypatch):
    def denied(_source, _target):
        raise PermissionError(errno.EPERM, "rename denied")

    monkeypatch.setattr(Path, "replace", denied)
    with pytest.raises(PermissionError) as error:
        access.probe_directory(tmp_path)

    assert "rename access probe" in error.value.__notes__[0]
    assert str(tmp_path) in error.value.__notes__[0]
    assert not list(tmp_path.iterdir())


def test_read_truth_keeps_missing_compatible_but_reports_manifest_permission(
    tmp_path, monkeypatch
):
    assert read_published_truth(tmp_path, "hourly", strict_access=True).is_empty()

    def denied(_path, *_args, **_kwargs):
        raise PermissionError(errno.EPERM, "read denied")

    monkeypatch.setattr(Path, "read_text", denied)
    assert read_published_truth(tmp_path, "hourly").is_empty()
    with pytest.raises(PermissionError) as error:
        read_published_truth(tmp_path, "hourly", strict_access=True)
    assert str(tmp_path / "manifest.json") in error.value.__notes__[0]


def test_progress_snapshot_and_single_diagnostic(tmp_path, monkeypatch, capsys):
    path = tmp_path / "backtest-progress/current.json"
    writer = progress.BacktestProgress(path, tmp_path)
    writer.start_product("hourly")
    writer.planned(5)
    writer.start_fold(1)
    writer.finish_fold()
    writer.start_fold(2)
    writer.start_method("temp_c", "equal_weight")
    status = json.loads(path.read_text())
    assert status["run_id"] == writer.run_id
    assert status["pid"] == os.getpid()
    assert status["updated_at"].endswith("+00:00")
    assert status["elapsed_seconds"] >= 0
    assert (
        status["state"],
        status["product"],
        status["fold"],
        status["folds"],
        status["completed_folds"],
        status["variable"],
        status["method"],
    ) == ("running", "hourly", 2, 5, 1, "temp_c", "equal_weight")

    def denied(_payload, _path):
        raise PermissionError(errno.EPERM, "status write denied")

    monkeypatch.setattr(progress, "atomic_write_text", denied)
    writer.finish_fold()
    writer.update("completed")
    captured = capsys.readouterr()
    assert captured.err.count("backtest progress unavailable") == 1
    assert "BACKTEST_PROGRESS completed" in captured.out
    assert json.loads(path.read_text()) == status


@pytest.mark.parametrize("shared_failure", [False, True])
def test_managed_failures_have_paths_and_only_shared_loss_blocks_promotion(
    tmp_path, monkeypatch, capsys, shared_failure
):
    config = write_config(tmp_path)
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv(COMMAND_OUTCOME_PATH, str(runtime / "scratch/outcome.json"))
    promoted = []
    called = []
    final = config.dataset.dir / "scores/retained.parquet"
    final.parent.mkdir(parents=True)
    final.write_text("previous score")
    read_parquet = pl.read_parquet

    def read(source, *args, **kwargs):
        if isinstance(source, Path) and source.name == "hourly_matrix_live.parquet":
            raise PermissionError(errno.EPERM, "matrix read denied")
        return read_parquet(source, *args, **kwargs)

    def denied(_directory):
        raise PermissionError(errno.EPERM, "shared rename denied")

    def run_product(config, args, product, methods):
        called.append(product)
        if product == "hourly":
            if not shared_failure:
                return original(config, args, product, methods)
            with score_storage.score_parquet_destination(final) as candidate:
                candidate.write_bytes(b"candidate")
        return ProductBacktestOutcome(product, "evaluated", 1)

    def promote(_config, _scores, *, products, **_options):
        promoted.append(products)
        return selection.PromotionResult({})

    original = cli._run_matrix_backtest
    monkeypatch.setattr(pl, "read_parquet", read)
    monkeypatch.setattr(cli, "_run_matrix_backtest", run_product)
    monkeypatch.setattr(score_storage, "probe_directory", denied)
    monkeypatch.setattr(selection, "promote_methods", promote)
    code = cli.main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "backtest",
            "--methods",
            "equal_weight",
            "--products",
            "hourly,daily",
        ]
    )
    assert code == 1
    result = json.loads((runtime / "scratch/outcome.json").read_text())
    assert result["exit_code"] == 1
    progress_status = json.loads(
        (runtime / "backtest-progress/current.json").read_text()
    )
    assert progress_status["state"] == "failed"
    error = capsys.readouterr().err
    if shared_failure:
        assert called == ["hourly"]
        assert promoted == []
        assert result["failure_kind"] == "backtest_storage"
        assert f"recheck score publication directory: {final.parent}" in error
    else:
        assert called == ["hourly", "daily"]
        assert promoted == [frozenset({"daily"})]
        assert result["failure_kind"] == "backtest_product_failed"
        assert (
            f"read backtest input: {config.dataset.dir}/hourly_matrix_live.parquet"
            in error
        )
    assert final.read_text() == "previous score"


def test_storage_lost_mid_run_fails_at_the_next_fold(tmp_path, monkeypatch, capsys):
    """2026-12-14: access went away mid-run and surfaced only after 6.4 h."""
    write_config(tmp_path)
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv(COMMAND_OUTCOME_PATH, str(runtime / "scratch/outcome.json"))
    folds = []

    def denied(_directory):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def run_product(_config, args, product, _methods):
        args._progress.start_product(product)
        args._progress.planned(3)
        for index in (1, 2, 3):
            args._progress.start_fold(index)
            folds.append((product, index))
            monkeypatch.setattr(access, "probe_directory", denied)
        return ProductBacktestOutcome(product, "evaluated", 1)

    monkeypatch.setattr(cli, "_run_matrix_backtest", run_product)
    code = cli.main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "backtest",
            "--methods",
            "equal_weight",
            "--products",
            "hourly,daily",
        ]
    )
    assert code == 1
    assert folds == [("hourly", 1)]
    result = json.loads((runtime / "scratch/outcome.json").read_text())
    assert result["failure_kind"] == "backtest_storage"
    assert "Operation not permitted" in capsys.readouterr().err


def test_a_managed_run_without_an_outcome_file_keeps_its_fold_probes(
    tmp_path, monkeypatch
):
    """The wrapper's full-scratch fallback ran every fold after storage went
    away: only the outcome path switched managed mode on (2026-12-17
    review)."""
    write_config(tmp_path)
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    monkeypatch.delenv(COMMAND_OUTCOME_PATH, raising=False)
    monkeypatch.setenv(MANAGED_BACKTEST, "1")
    folds = []

    def denied(_directory):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def run_product(_config, args, product, _methods):
        args._progress.start_product(product)
        args._progress.planned(3)
        for index in (1, 2, 3):
            args._progress.start_fold(index)
            folds.append((product, index))
            monkeypatch.setattr(access, "probe_directory", denied)
        return ProductBacktestOutcome(product, "evaluated", 1)

    monkeypatch.setattr(cli, "_run_matrix_backtest", run_product)
    code = cli.main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "backtest",
            "--methods",
            "equal_weight",
            "--products",
            "hourly",
        ]
    )
    assert code == 1
    assert folds == [("hourly", 1)]
    snapshot = json.loads((runtime / "backtest-progress/current.json").read_text())
    assert snapshot["state"] == "failed"
    assert not (runtime / "scratch/outcome.json").exists()


def test_preflight_refuses_a_disk_that_cannot_hold_another_evaluation(
    tmp_path, monkeypatch
):
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "scores_hourly_live_expanding_0000000000000000.parquet").write_bytes(
        b"x" * 1000
    )
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        cli.shutil, "disk_usage", lambda _path: usage._replace(free=1999)
    )
    with pytest.raises(access.BacktestStorageError) as error:
        cli._check_score_capacity(scores)
    assert "1999 bytes free, 2000 needed" in str(error.value)
    # The access probes never measure space.
    cli._prepare_score_directory(scores)
    cli._check_backtest_storage(scores)
    monkeypatch.setattr(
        cli.shutil, "disk_usage", lambda _path: usage._replace(free=2000)
    )
    cli._check_score_capacity(scores)


def test_abandoned_stages_are_reclaimed_before_space_is_measured(
    tmp_path, monkeypatch, capsys
):
    """A killed run's stage is the space the next run needs."""
    config = write_config(tmp_path)
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    scores = config.dataset.dir / "scores"
    scores.mkdir(parents=True)
    final = scores / "scores_hourly_live_expanding_0000000000000000.parquet"
    final.write_bytes(b"x" * 1000)
    namespace = score_storage.SCORE_STAGE_NAMESPACE
    stage = scores / f".{namespace}.{final.name}.{'0' * 16}.tmp"
    stage.write_bytes(b"x" * 1000)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        cli.shutil,
        "disk_usage",
        lambda _path: usage._replace(free=1999 if stage.exists() else 2999),
    )
    evaluated = []

    def run_product(_config, _args, product, _methods):
        evaluated.append(product)
        return ProductBacktestOutcome(product, "evaluated", 1)

    monkeypatch.setattr(cli, "_run_matrix_backtest", run_product)
    monkeypatch.setattr(
        selection,
        "promote_methods",
        lambda *_args, **_options: selection.PromotionResult({}),
    )
    code = cli.main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "backtest",
            "--methods",
            "equal_weight",
            "--products",
            "hourly",
        ]
    )
    assert not stage.exists()
    assert evaluated == ["hourly"]
    assert code == 0, capsys.readouterr().err


def test_a_full_volume_reclaims_stages_before_the_write_probe(
    tmp_path, monkeypatch, capsys
):
    """ENOSPC on the probe must not keep the cleanup from freeing the space."""
    config = write_config(tmp_path)
    runtime = tmp_path / "runtime"
    (runtime / "scratch").mkdir(parents=True)
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(runtime))
    scores = config.dataset.dir / "scores"
    scores.mkdir(parents=True)
    final = scores / "scores_hourly_live_expanding_0000000000000000.parquet"
    namespace = score_storage.SCORE_STAGE_NAMESPACE
    stage = scores / f".{namespace}.{final.name}.{'0' * 16}.tmp"
    stage.write_bytes(b"x" * 1000)
    probed_with_stage = []
    real_probe = access.probe_directory

    def full_until_reclaimed(directory):
        probed_with_stage.append(stage.exists())
        if stage.exists():
            raise OSError(errno.ENOSPC, "No space left on device")
        real_probe(directory)

    monkeypatch.setattr(access, "probe_directory", full_until_reclaimed)
    monkeypatch.setattr(
        cli,
        "_run_matrix_backtest",
        lambda _config, _args, product, _methods: ProductBacktestOutcome(
            product, "evaluated", 1
        ),
    )
    monkeypatch.setattr(
        selection,
        "promote_methods",
        lambda *_args, **_options: selection.PromotionResult({}),
    )
    code = cli.main(
        [
            "--config",
            str(tmp_path / "config.toml"),
            "backtest",
            "--methods",
            "equal_weight",
            "--products",
            "hourly",
        ]
    )
    assert not stage.exists()
    assert probed_with_stage
    assert not any(probed_with_stage)
    assert code == 0
