import fcntl
import importlib.util
import json
import os
import signal
import shutil
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shlex import quote
from typing import NamedTuple
from unittest.mock import patch

import pytest

from grounded_weather_forecast.status import EXIT_NO_FOLDS

REAL_UV = shutil.which("uv")
SCRIPT = Path(__file__).parents[1] / "docs/launchd/daily-maintenance.py"


@pytest.mark.parametrize("flag", ["--shadow-root", "--shadow-protocol"])
def test_shadow_options_require_explicit_pair(monkeypatch, tmp_path, flag):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    monkeypatch.setattr(
        module, "run_predict", lambda *_a: pytest.fail("must not predict")
    )
    assert module.main([flag, str(tmp_path / "shadow")]) == 2


def test_predict_exports_inputs_only_when_explicitly_requested(monkeypatch, tmp_path):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    paths = module.RuntimePaths(tmp_path, "uv")
    commands = []

    def child(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", child)
    assert module.run_predict(paths) == 0
    assert "--shadow-capture" not in commands[-1]
    assert module.run_predict(paths, tmp_path / "capsules") == 0
    assert commands[-1][-2:] == ["--shadow-capture", str(tmp_path / "capsules")]


def test_held_shadow_issue_still_requires_validation(monkeypatch, tmp_path):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    source = tmp_path / "held.json"
    source.write_text('{"issued_at":"2026-10-01T12:00:00+00:00"}')
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    record = tmp_path / "shadow/records/20261001T120000Z/record.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "issued_at": "2026-10-01T12:00:00+00:00",
                "mode": "replay",
            }
        )
    )
    commands = []

    def child(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(module, "run_shadow_child", child)
    assert (
        module.finalize_shadow(
            module.RuntimePaths(tmp_path, "uv"),
            source,
            tmp_path / "shadow",
            protocol,
            publication_receipt=None,
        )
        == 1
    )
    command = commands[0]
    assert command[command.index("--input") + 1].endswith("20261001T120000Z")


def test_successful_publication_passes_exact_source_to_shadow(monkeypatch, tmp_path):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    source = tmp_path / "source.json"
    source.write_text('{"issued_at":"2026-10-01T12:00:00+00:00"}')
    commands = []

    def child(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module, "run_shadow_child", child)
    root = tmp_path / "shadow"
    protocol = tmp_path / "protocol.json"
    assert (
        module.finalize_shadow(
            module.RuntimePaths(tmp_path, "uv"),
            source,
            root,
            protocol,
            publication_receipt=None,
        )
        == 0
    )
    command = commands[-1]
    assert command[command.index("--input") + 1] == str(
        root / "capsules/20261001T120000Z"
    )
    assert command[command.index("--source") + 1] == str(source)
    assert command[-2:] == ["--mode", "prospective"]


def test_failed_publication_never_finalizes_shadow(monkeypatch, tmp_path):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    monkeypatch.setattr(module, "resolve_publishing", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "render_station", lambda *_a: 0)
    monkeypatch.setattr(module, "staged_dir", lambda: tmp_path)
    monkeypatch.setattr(
        module, "finalize_shadow", lambda *_a, **_k: pytest.fail("publication failed")
    )
    fake = types.SimpleNamespace(choose_source=lambda path: path, run=lambda **_k: 1)
    monkeypatch.setitem(sys.modules, "publish_forecast", fake)
    assert (
        module.publish(
            module.RuntimePaths(tmp_path, "uv"),
            shadow=(tmp_path / "shadow", tmp_path / "protocol.json"),
        )
        == 1
    )


def test_publish_finalizes_the_source_chosen_by_hold_policy(monkeypatch, tmp_path):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    chosen = tmp_path / "held.json"
    monkeypatch.setattr(module, "resolve_publishing", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "render_station", lambda *_a: 0)
    monkeypatch.setattr(module, "staged_dir", lambda: tmp_path)
    seen = []
    fake = types.SimpleNamespace(
        choose_source=lambda _path: chosen,
        run_with_receipt=lambda **kwargs: (
            seen.append(kwargs["source"])
            or types.SimpleNamespace(exit_code=0, receipt=None)
        ),
        DEFAULT_REMOTE="fixture",
        DEFAULT_BRANCH="data",
    )
    monkeypatch.setitem(sys.modules, "publish_forecast", fake)
    monkeypatch.setattr(
        module,
        "finalize_shadow",
        lambda _paths, source, *_a, **_k: seen.append(source) or 0,
    )
    assert (
        module.publish(
            module.RuntimePaths(tmp_path, "uv"),
            shadow=(tmp_path / "shadow", tmp_path / "protocol"),
        )
        == 0
    )
    assert seen == [chosen, chosen]


def test_old_publisher_keeps_publication_but_declines_shadow(
    monkeypatch, tmp_path, capsys
):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    monkeypatch.setattr(module, "resolve_publishing", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "render_station", lambda *_a: 0)
    monkeypatch.setattr(module, "staged_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "publish_forecast",
        types.SimpleNamespace(
            choose_source=lambda path: path,
            run=lambda **_kw: calls.append("published") or 0,
        ),
    )
    monkeypatch.setattr(
        module,
        "finalize_shadow",
        lambda *_a, **_k: pytest.fail("unsupported publisher"),
    )
    assert (
        module.publish(
            module.RuntimePaths(tmp_path, "uv"),
            shadow=(tmp_path / "shadow", tmp_path / "protocol"),
        )
        == 1
    )
    assert calls == ["published"]
    assert "run_with_receipt API" in capsys.readouterr().out


@pytest.mark.parametrize("child_code", [0, 1, 2])
def test_wrapper_spools_exact_receipt_durably(monkeypatch, tmp_path, child_code):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    source = tmp_path / "source.json"
    source.write_text('{"issued_at":"2026-10-01T12:00:00+00:00"}')
    receipt = {"commit": "a" * 40, "forecast_base64": "synthetic"}
    files = []

    def child(command, **kwargs):
        assert kwargs["timeout"] == 300
        transport = Path(command[command.index("--publication-receipt") + 1])
        assert json.loads(transport.read_text()) == receipt
        assert "--remote" not in command
        assert "--branch" not in command
        files.append(transport)
        return subprocess.CompletedProcess(command, child_code)

    monkeypatch.setattr(module, "run_shadow_child", child)
    assert module.finalize_shadow(
        module.RuntimePaths(tmp_path, "uv"),
        source,
        tmp_path / "shadow",
        tmp_path / "protocol",
        publication_receipt=receipt,
    ) == bool(child_code)
    assert files and files[0].is_file()
    assert json.loads(files[0].read_text()) == receipt


@pytest.mark.parametrize(
    ("outcome", "exit_code", "archive_fails", "shadow_enabled"),
    [
        ("pushed", 0, False, True),
        ("pushed", 0, True, False),
        ("unchanged", 0, False, False),
        ("failed", 3, False, False),
    ],
)
def test_public_archive_tracks_only_successful_pushes(
    monkeypatch, tmp_path, capsys, outcome, exit_code, archive_fails, shadow_enabled
):
    from grounded_weather_forecast.serve import publications

    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    monkeypatch.setattr(module, "resolve_publishing", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "render_station", lambda *_a: 0)
    monkeypatch.setattr(module, "staged_dir", lambda: tmp_path)
    receipt = {"commit": "a" * 40}
    calls = []

    def publish_once(**kwargs):
        calls.append(("publish", kwargs["source"]))
        return types.SimpleNamespace(
            outcome=outcome,
            exit_code=exit_code,
            receipt=types.SimpleNamespace(to_dict=lambda: receipt)
            if outcome == "pushed"
            else None,
        )

    def archive(settings, evidence):
        assert settings.archive_dir == tmp_path / "receipt archive"
        assert evidence is receipt
        calls.append(("archive", evidence))
        if archive_fails:
            raise PermissionError("fixture archive denied")

    monkeypatch.setattr(publications, "archive_publisher_receipt", archive)
    monkeypatch.setitem(
        sys.modules,
        "publish_forecast",
        types.SimpleNamespace(
            choose_source=lambda _path: tmp_path / "held.json",
            run_with_receipt=publish_once,
        ),
    )
    monkeypatch.setattr(
        module,
        "finalize_shadow",
        lambda *_a, **kw: calls.append(("shadow", kw["publication_receipt"])) or 0,
    )
    paths = module.RuntimePaths(
        tmp_path,
        "uv",
        raw_config={
            "reports": {
                "publication": {
                    "archive_dir": str(tmp_path / "receipt archive"),
                    "remote": "fixture",
                    "branch": "data",
                }
            }
        },
    )
    shadow = (tmp_path / "shadow", tmp_path / "protocol") if shadow_enabled else None
    assert module.publish(paths, shadow=shadow) == exit_code
    expected = [("publish", tmp_path / "held.json")]
    if outcome == "pushed":
        expected.append(("archive", receipt))
    if shadow_enabled:
        expected.append(("shadow", receipt))
    assert calls == expected
    assert ("fixture archive denied" in capsys.readouterr().out) == archive_fails


@pytest.fixture(autouse=True)
def project_layout(monkeypatch, tmp_path):
    monkeypatch.delenv("UV", raising=False)
    project = tmp_path / "weather projects" / "forecast checkout"
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "grounded-weather-forecast"\n'
    )
    (project / "config.toml").write_text(
        '[station]\ndb_path = "station data/observations.db"\n'
    )
    (project / "data").mkdir()
    for product in ("hourly", "daily"):
        (project / "data" / f"{product}_matrix_synthetic.parquet").touch()
    database = project / "station data/observations.db"
    database.parent.mkdir()
    database.touch()
    station = project.parent / "ambientweather2sqlite"
    station.mkdir()
    (station / "pyproject.toml").write_text(
        '[project]\nname = "ambientweather2sqlite"\n'
    )
    binary = tmp_path / "custom bin" / "uv"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\nexit 99\n")
    binary.chmod(0o755)
    monkeypatch.setenv(
        "PATH", f"{binary.parent}{os.pathsep}{os.environ.get('PATH', '')}"
    )
    monkeypatch.chdir(project)
    return project


def run_maintenance(
    monkeypatch,
    tmp_path,
    *,
    failure=None,
    failure_code=-9,
    restore=False,
    steps=None,
    old_stamp=False,
    failures=None,
    sunday=False,
    failure_kind=None,
    failed_products=(),
    prepare=None,
):
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True, exist_ok=True)
    commands = []
    environments = []
    if old_stamp:
        stamp = directory / "last-maintenance"
        stamp.touch()
        os.utime(stamp, (1, 1))

    def run(command, **_kwargs):
        commands.append(command)
        environments.append(_kwargs.get("env"))
        argv = tuple(command[command.index("--config") + 2 :])
        step = argv[0]
        code = (failures or {}).get(argv, failure_code if step == failure else 0)
        if step == "backtest" and (
            path := (_kwargs.get("env") or {}).get("_GWF_COMMAND_OUTCOME_PATH")
        ):
            Path(path).write_text(
                json.dumps(
                    {
                        "exit_code": code,
                        "failure_kind": failure_kind,
                        "failed_products": failed_products,
                    }
                )
            )
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(os, "chdir", lambda _: None)
    monkeypatch.setattr(subprocess, "run", run)
    with patch.dict(os.environ):
        module = load_script(SCRIPT)

        class Clock(datetime):
            @staticmethod
            def now(_timezone):
                return datetime(2026, 10, 18 if sunday else 19, tzinfo=UTC)

        monkeypatch.setattr(module, "datetime", Clock)
        if steps is not None:
            monkeypatch.setattr(module, "maintenance_steps", lambda **_: steps)
        if prepare is not None:
            prepare(module, environments)
        code = module.main(["--restore"] if restore else [])
    return code, commands, directory


def test_a_full_scratch_still_runs_the_backtest_that_reclaims_it(
    monkeypatch, tmp_path, capsys
):
    seen = {}

    def full_scratch(module, environments):
        def refuse(**_kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(module, "TemporaryDirectory", refuse)
        seen["environments"] = environments

    code, commands, _directory = run_maintenance(
        monkeypatch, tmp_path, steps=[["backtest"]], prepare=full_scratch
    )
    assert code == 0
    backtests = [
        env
        for command, env in zip(commands, seen["environments"], strict=True)
        if "backtest" in command
    ]
    assert len(backtests) == 1
    assert "_GWF_COMMAND_OUTCOME_PATH" not in (backtests[0] or {})
    # Still managed: the child keeps its progress and per-fold storage probes
    # (2026-12-17 review).
    assert (backtests[0] or {}).get("_GWF_MANAGED_BACKTEST") == "1"
    assert "running the stage without an outcome file" in capsys.readouterr().err


@pytest.mark.parametrize("package", ["current", "older"])
def test_a_managed_backtest_is_signalled_beside_its_outcome_file(
    monkeypatch, tmp_path, package
):
    """Staging can pair this wrapper with a project older than the managed
    signal; importing the name then failed before the child ran (2026-12-17
    review)."""
    if package == "older":
        from grounded_weather_forecast import status  # noqa: PLC0415

        monkeypatch.delattr(status, "MANAGED_BACKTEST")
    seen = {}

    def record(_module, environments):
        seen["environments"] = environments

    code, commands, _directory = run_maintenance(
        monkeypatch, tmp_path, steps=[["backtest"]], prepare=record
    )
    assert code == 0
    (backtest,) = [
        env
        for command, env in zip(commands, seen["environments"], strict=True)
        if "backtest" in command
    ]
    assert backtest["_GWF_MANAGED_BACKTEST"] == "1"
    assert backtest["_GWF_COMMAND_OUTCOME_PATH"]


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(path.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


def test_maintenance_uses_fresh_measured_children_and_stamps_success(
    monkeypatch, tmp_path
):
    code, commands, directory = run_maintenance(monkeypatch, tmp_path)
    assert code == 0
    assert commands
    assert all(command[:2] == ["/usr/bin/time", "-l"] for command in commands)
    assert all("grounded-weather-forecast" in command for command in commands)
    assert (directory / "last-maintenance").exists()


def test_killed_report_is_failure_without_stamp_or_pruning(
    monkeypatch, tmp_path, capsys
):
    code, commands, directory = run_maintenance(monkeypatch, tmp_path, failure="report")
    assert code == 1
    assert "report exited 137" in capsys.readouterr().out
    assert not (directory / "last-maintenance").exists()
    assert not any("prune-scores" in command for command in commands)


def test_restore_rebuilds_and_refreshes_evidence_without_advancing_the_stamp(
    monkeypatch, tmp_path
):
    """A restore evaluates the dataset the current code and config describe."""
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    stamp = directory / "last-maintenance"
    stamp.touch()
    before = stamp.stat().st_mtime_ns
    code, commands, _ = run_maintenance(monkeypatch, tmp_path, restore=True)
    assert code == 0
    assert any("backtest" in command for command in commands)
    names = [command[command.index("--config") + 2] for command in commands]
    assert names[: names.index("backtest")] == ["build-dataset", "alignment"]
    assert "ingest-ensembles" not in names
    assert stamp.stat().st_mtime_ns == before


@pytest.mark.parametrize("restore", [False, True])
def test_duplicate_job_skips_every_stage(monkeypatch, tmp_path, restore):
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    with (directory / "maintenance-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, commands, _ = run_maintenance(monkeypatch, tmp_path, restore=restore)
    assert code == 0
    assert commands == []
    assert not (directory / "last-maintenance").exists()


@pytest.mark.parametrize("name", ["daily-maintenance.py", "hourly-predict-publish.py"])
def test_import_has_no_execution_side_effects(monkeypatch, name):
    before = dict(os.environ)

    def unexpected(*_args, **_kwargs):
        pytest.fail("import executed a scheduled job")

    monkeypatch.setattr(os, "chdir", unexpected)
    monkeypatch.setattr(subprocess, "run", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    load_script(SCRIPT.with_name(name))
    assert dict(os.environ) == before


@pytest.mark.parametrize("failure", [None, "report", "build-dataset"])
def test_maintenance_releases_lock_and_restores_test_environment(
    monkeypatch, tmp_path, failure
):
    before = dict(os.environ)
    _, _, directory = run_maintenance(monkeypatch, tmp_path, failure=failure)
    assert dict(os.environ) == before
    with (directory / "maintenance-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_healthy_hourly_check_cannot_block_daily_job(monkeypatch, tmp_path):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    forecast = tmp_path / "forecast.json"
    forecast.write_text(json.dumps({"status": "ready"}))
    paths = hourly.RuntimePaths(tmp_path, "uv")
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    monkeypatch.setattr(hourly, "HERE", directory)
    entered = threading.Event()
    release = threading.Event()
    real_read = Path.read_text
    failures = []

    def paused_read(path, *args, **kwargs):
        data = real_read(path, *args, **kwargs)
        if path == forecast:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("daily job did not complete")
        return data

    def check():
        try:
            hourly.maybe_spawn_restore(paths)
        except Exception as error:
            failures.append(error)

    monkeypatch.setattr(Path, "read_text", paused_read)
    for _ in range(20):
        entered.clear()
        release.clear()
        worker = threading.Thread(target=check)
        worker.start()
        try:
            assert entered.wait(10)
            code, commands, _ = run_maintenance(monkeypatch, tmp_path)
            assert code == 0
            assert commands
            (directory / "last-maintenance").unlink()
            release.set()
            worker.join(10)
            assert not worker.is_alive()
            assert failures == []
        finally:
            release.set()
            worker.join(10)


def test_actual_restore_spawns_detached_child_without_lock_probe(monkeypatch, tmp_path):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    forecast = tmp_path / "forecast.json"
    forecast.write_text(
        json.dumps({"status": "degraded", "status_reason": "implementation changed"})
    )
    paths = hourly.RuntimePaths(tmp_path, "uv")
    monkeypatch.setattr(hourly, "HERE", tmp_path)
    monkeypatch.setattr(hourly, "RESTORE_LOG", tmp_path / "restore.log")
    monkeypatch.setenv("UV_TEST_PARENT", "parent-only")
    monkeypatch.setenv("VIRTUAL_ENV", "parent-venv")
    calls = []

    class Child:
        pid = 123

    def spawn(command, **kwargs):
        calls.append((command, kwargs))
        return Child()

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with (tmp_path / "maintenance-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hourly.maybe_spawn_restore(paths)
    assert len(calls) == 1
    assert calls[0][0][-2:] == [str(SCRIPT), "--restore"]
    assert calls[0][1]["start_new_session"] is True
    assert "VIRTUAL_ENV" not in calls[0][1]["env"]
    assert not any(key.startswith("UV_") for key in calls[0][1]["env"])


def test_fresh_stamp_skips_stages_and_releases_lock(monkeypatch, tmp_path):
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    (directory / "last-maintenance").touch()
    code, commands, _ = run_maintenance(monkeypatch, tmp_path)
    assert code == 0
    assert commands == []
    with (directory / "maintenance-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_exception_releases_job_lock_and_logs_failed_exit(
    monkeypatch, tmp_path, capsys
):
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    module = load_script(SCRIPT)

    def crash(_step, _paths):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(os, "chdir", lambda _: None)
    monkeypatch.setattr(module, "run_stage", crash)
    before = dict(os.environ)
    with (
        patch.dict(os.environ),
        pytest.raises(RuntimeError, match="unexpected failure"),
    ):
        module.main([])
    assert dict(os.environ) == before
    assert "exit=1" in capsys.readouterr().out
    assert not (directory / "last-maintenance").exists()
    with (directory / "maintenance-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_hourly_failed_predict_stops_restore_and_publish(monkeypatch, capsys):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    before = dict(os.environ)
    monkeypatch.setattr(os, "chdir", lambda _: None)
    monkeypatch.setattr(module, "run_predict", lambda _paths: 1)

    def unexpected(_paths):
        pytest.fail("failed prediction continued to restore or publish")

    monkeypatch.setattr(module, "maybe_spawn_restore", unexpected)
    monkeypatch.setattr(module, "publish", unexpected)
    with (
        patch.dict(os.environ),
        patch.object(module.sys, "path", module.sys.path.copy()),
    ):
        assert module.main([]) == 1
    assert dict(os.environ) == before
    assert "exit=1" in capsys.readouterr().out


def test_backtest_exit_one_fails_without_success_stamp(monkeypatch, tmp_path, capsys):
    code, commands, directory = run_maintenance(
        monkeypatch, tmp_path, failure="backtest", failure_code=1
    )
    assert code == 1
    assert not (directory / "last-maintenance").exists()
    assert not any("prune-scores" in command for command in commands)
    output = capsys.readouterr().out
    assert "maintenance failed stages: backtest --source live" in output
    assert "exit=1" in output


@pytest.mark.parametrize(
    "failure_kind",
    [
        "promotion_config_unservable",
        "promotion_evidence_conflict",
        "promotion_evidence_invalid",
        "promotion_publication_failed",
        "promotion_snapshot_stale",
    ],
)
def test_promotion_only_wrapper_failure_continues_diagnostics_without_stamp(
    monkeypatch, tmp_path, failure_kind
):
    code, commands, directory = run_maintenance(
        monkeypatch,
        tmp_path,
        failure="backtest",
        failure_code=1,
        failure_kind=failure_kind,
    )
    assert code == 1 and not (directory / "last-maintenance").exists()
    assert any("truth-qc" in command for command in commands)
    assert any("report" in command for command in commands)
    assert any("prune-scores" in command for command in commands)


def test_hourly_write_failure_refreshes_operator_reports_without_success_stamp(
    monkeypatch, tmp_path
):
    code, commands, directory = run_maintenance(
        monkeypatch,
        tmp_path,
        failure="backtest",
        failure_code=1,
        failure_kind="backtest_product_failed",
        failed_products=["hourly"],
    )
    assert code == 1
    assert not (directory / "last-maintenance").exists()
    assert any("report" in command for command in commands)


@pytest.mark.parametrize("source", ["live", "synthetic"])
@pytest.mark.parametrize("failure_code", [1, 2, 75, -9])
def test_backtest_failures_keep_previous_success_stamp(
    monkeypatch, tmp_path, capsys, source, failure_code
):
    code, _, directory = run_maintenance(
        monkeypatch,
        tmp_path,
        old_stamp=True,
        failures={("backtest", "--source", source): failure_code},
        steps=[
            ["backtest", "--source", "live"],
            ["backtest", "--source", "synthetic"],
            ["report"],
        ],
    )
    assert code == 1
    assert (directory / "last-maintenance").stat().st_mtime_ns == 1_000_000_000
    output = capsys.readouterr().out
    assert f"maintenance failed stages: backtest --source {source}" in output
    assert "END mode=maintain" in output
    assert "exit=1" in output


@pytest.mark.parametrize("sunday", [False, True])
def test_maintenance_stage_order_and_restore_scope(monkeypatch, sunday):
    module = load_script(SCRIPT)

    class Clock(datetime):
        @staticmethod
        def now(_timezone):
            return Clock(2026, 10, 19, tzinfo=UTC)

        def weekday(self):
            return 6 if sunday else 0

    monkeypatch.setattr(module, "datetime", Clock)
    expected = [
        ["ingest-ensembles"],
        ["build-dataset"],
        ["alignment"],
        ["backtest", "--source", "live", "--skip-if-truth-unchanged"],
        *([["backtest", "--source", "synthetic"]] if sunday else []),
        ["truth-qc"],
        ["report"],
        ["prune-scores"],
    ]
    assert module.maintenance_steps(restore=False) == expected
    assert module.maintenance_steps(restore=True) == [
        ["build-dataset"],
        ["alignment"],
        ["backtest", "--source", "live"],
        ["truth-qc"],
        ["report"],
        ["prune-scores"],
    ]


@pytest.mark.parametrize("source", ["live", "synthetic"])
@pytest.mark.parametrize("later_failure", [None, "report", "truth-qc"])
def test_pending_evaluation_preserves_stamp_and_continues(
    monkeypatch, tmp_path, source, later_failure, capsys
):
    failures = {("backtest", "--source", source): EXIT_NO_FOLDS}
    if later_failure:
        failures[(later_failure,)] = 1
    code, commands, directory = run_maintenance(
        monkeypatch,
        tmp_path,
        old_stamp=True,
        failures=failures,
        steps=[
            ["backtest", "--source", "live"],
            ["backtest", "--source", "synthetic"],
            ["truth-qc"],
            ["report"],
            ["prune-scores"],
        ],
    )
    assert code == int(later_failure is not None)
    assert (directory / "last-maintenance").stat().st_mtime_ns == 1_000_000_000
    assert any("report" in command for command in commands)
    assert any("prune-scores" in command for command in commands) == (
        later_failure != "report"
    )
    assert f"evaluation pending: backtest --source {source}" in capsys.readouterr().out


def test_failed_report_with_arguments_blocks_pruning(monkeypatch, tmp_path):
    code, commands, _ = run_maintenance(
        monkeypatch,
        tmp_path,
        failures={("report", "--example-option"): 1},
        steps=[["report", "--example-option"], ["prune-scores"]],
    )
    assert code == 1
    assert not any("prune-scores" in command for command in commands)


@pytest.mark.parametrize("stage", ["build-dataset", "alignment"])
def test_restore_never_scores_a_stale_dataset(monkeypatch, tmp_path, capsys, stage):
    """A failed rebuild leaves the old matrix; the backtest must not score it."""
    code, commands, _ = run_maintenance(
        monkeypatch, tmp_path, restore=True, failure=stage, failure_code=1
    )
    names = [command[command.index("--config") + 2] for command in commands]
    assert code == 1
    assert "backtest" not in names  # no scores written, nothing promoted
    assert {"truth-qc", "report"} <= set(names)
    assert "prune-scores" not in names  # scores and approvals stay as they were
    out = capsys.readouterr().out
    assert f"restore backtest skipped: {stage} failed" in out
    assert "prune-scores skipped: the backtest was skipped this run" in out
    assert "backtest --source live" in out.split("maintenance failed stages:")[1]


def test_a_scheduled_run_never_scores_after_a_failed_build(
    monkeypatch, tmp_path, capsys
):
    code, commands, _ = run_maintenance(
        monkeypatch, tmp_path, failure="build-dataset", failure_code=1, sunday=True
    )
    names = [command[command.index("--config") + 2] for command in commands]
    assert code == 1
    assert "backtest" not in names  # live and synthetic alike
    assert {"truth-qc", "report"} <= set(names)
    assert "prune-scores" not in names
    assert "scheduled backtest skipped: build-dataset failed" in capsys.readouterr().out


def test_a_scheduled_run_keeps_scoring_after_a_failed_alignment(monkeypatch, tmp_path):
    _, commands, _ = run_maintenance(
        monkeypatch, tmp_path, failure="alignment", failure_code=1
    )
    names = [command[command.index("--config") + 2] for command in commands]
    assert "backtest" in names


def test_pending_automatic_restore_stays_incomplete(monkeypatch, tmp_path):
    code, commands, directory = run_maintenance(
        monkeypatch,
        tmp_path,
        restore=True,
        old_stamp=True,
        failures={("backtest", "--source", "live"): EXIT_NO_FOLDS},
    )
    assert code == EXIT_NO_FOLDS
    assert (directory / "last-maintenance").stat().st_mtime_ns == 1_000_000_000
    assert any("report" in command for command in commands)
    assert not any("synthetic" in command for command in commands)


@pytest.mark.parametrize("mode", ["auto", "required", "off"])
@pytest.mark.parametrize("present", [(), ("hourly",), ("hourly", "daily")])
@pytest.mark.parametrize("sunday", [False, True])
def test_synthetic_scheduling_modes(
    monkeypatch, tmp_path, project_layout, mode, present, sunday, capsys
):
    dataset = project_layout / "custom dataset"
    dataset.mkdir()
    for product in present:
        (dataset / f"{product}_matrix_synthetic.parquet").touch()
    with (project_layout / "config.toml").open("a") as file:
        file.write(
            f'\n[dataset]\ndir = "custom dataset"\n[maintenance]\nsynthetic_backtest = "{mode}"\n'
        )
    code, commands, directory = run_maintenance(monkeypatch, tmp_path, sunday=sunday)
    expected_failure = (
        sunday
        and mode != "off"
        and len(present) != 2
        and (mode == "required" or len(present) == 1)
    )
    assert code == int(expected_failure)
    assert (directory / "last-maintenance").exists() == (not expected_failure)
    synthetic = [command for command in commands if "synthetic" in command]
    assert bool(synthetic) == (sunday and mode != "off" and len(present) == 2)
    if sunday and mode == "auto" and not present:
        assert "both matrices absent" in capsys.readouterr().out


def test_synthetic_permission_fault_is_not_an_optional_skip(monkeypatch, tmp_path):
    original = Path.stat

    def denied(path, *args, **kwargs):
        if path.name == "hourly_matrix_synthetic.parquet":
            raise PermissionError("fixture denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    code, commands, directory = run_maintenance(monkeypatch, tmp_path, sunday=True)
    assert code == 1
    assert not (directory / "last-maintenance").exists()
    assert not any("synthetic" in command for command in commands)
    assert any("report" in command for command in commands)


@pytest.mark.parametrize("fresh_stamp", [False, True])
def test_invalid_synthetic_setting_fails_configuration(
    monkeypatch, tmp_path, project_layout, fresh_stamp
):
    with (project_layout / "config.toml").open("a") as file:
        file.write('\n[maintenance]\nsynthetic_backtest = "sometimes"\n')
    stamp = (
        tmp_path
        / "Library/Application Support/grounded-weather-forecast/last-maintenance"
    )
    if fresh_stamp:
        stamp.parent.mkdir(parents=True)
        stamp.touch()
        before = stamp.stat().st_mtime_ns
    code, commands, directory = run_maintenance(monkeypatch, tmp_path)
    assert code == 2
    assert commands == []
    assert (directory / "last-maintenance").exists() == fresh_stamp
    if fresh_stamp:
        assert stamp.stat().st_mtime_ns == before


@pytest.mark.parametrize("source", ["live", "synthetic"])
def test_exit_and_crash_lines_include_source(monkeypatch, source, capsys):
    module = load_script(SCRIPT)
    paths = module.resolve_runtime()
    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: subprocess.CompletedProcess([], 1)
    )
    assert module.run_stage(["backtest", "--source", source], paths) == 1
    assert f"backtest --source {source} exited 1" in capsys.readouterr().out

    def fail(*_a, **_k):
        raise OSError("fixture crash")

    monkeypatch.setattr(subprocess, "run", fail)
    assert module.run_stage(["backtest", "--source", source], paths) == 70
    assert f"backtest --source {source} crashed" in capsys.readouterr().out


def test_publishing_uses_active_project_independently_of_forecast_database(
    project_layout,
):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    paths = hourly.resolve_publishing()
    assert paths.project == project_layout
    assert paths.station_project == project_layout.parent / "ambientweather2sqlite"
    assert not hasattr(paths, "station_db")
    assert Path(paths.uv).parent.name == "custom bin"


def test_station_project_override_ignores_forecast_database(tmp_path, project_layout):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    collector = tmp_path / "separate collector"
    collector.mkdir()
    (collector / "pyproject.toml").write_text(
        '[project]\nname = "ambientweather2sqlite"\n'
    )
    database = tmp_path / "separate observations.db"
    database.touch()
    (project_layout / "config.toml").write_text(
        f"[station]\ndb_path = {json.dumps(str(database))}\n"
    )
    paths = hourly.resolve_publishing(collector)
    assert paths.station_project == collector
    assert not hasattr(paths, "station_db")


def test_station_child_uses_collector_configuration(monkeypatch):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    paths = hourly.resolve_publishing()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("VIRTUAL_ENV", "forecast-environment")
    monkeypatch.setenv("UV_PROJECT", "forecast-project")
    assert hourly.render_station(paths) == 0
    command, kwargs = calls[0]
    assert command[command.index("--project") + 1] == str(paths.station_project)
    assert "--db" not in command
    assert command[command.index("--directory") + 1] == str(paths.station_project)
    assert "VIRTUAL_ENV" not in kwargs["env"]
    assert "UV_PROJECT" not in kwargs["env"]


@pytest.mark.parametrize("name", ["daily-maintenance.py", "hourly-predict-publish.py"])
@pytest.mark.parametrize(
    "fault", ["project", "config-missing", "config-malformed", "uv"]
)
def test_path_failures_run_no_children_and_preserve_stamp(
    monkeypatch, tmp_path, project_layout, capsys, name, fault
):
    module = load_script(SCRIPT.with_name(name))
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    stamp = directory / "last-maintenance"
    stamp.touch()
    os.utime(stamp, (1, 1))
    before = stamp.stat().st_mtime_ns
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    match fault:
        case "project":
            (project_layout / "pyproject.toml").write_text(
                '[project]\nname = "other"\n'
            )
        case "config-missing":
            (project_layout / "config.toml").unlink()
        case "config-malformed":
            (project_layout / "config.toml").write_text("[broken")
        case "uv":
            monkeypatch.setenv("PATH", "")

    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid paths started a child")

    monkeypatch.setattr(subprocess, "run", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    if name.startswith("hourly"):
        monkeypatch.setattr(module, "publish", unexpected)
    with patch.dict(os.environ):
        assert module.main([]) == 2
    assert stamp.stat().st_mtime_ns == before
    output = capsys.readouterr().out
    assert "configuration error:" in output
    assert "exit=2" in output


@pytest.mark.parametrize("optimized", [False, True])
def test_installed_copy_uses_launchd_working_directory(
    tmp_path, project_layout, optimized
):
    installed = tmp_path / "installed scripts"
    installed.mkdir()
    for name in ("launchd_paths.py", "hourly-predict-publish.py"):
        shutil.copyfile(SCRIPT.with_name(name), installed / name)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(  # noqa: S603 -- fixture script and interpreter
        [
            sys.executable,
            *(["-OO"] if optimized else []),
            str(installed / "hourly-predict-publish.py"),
        ],
        cwd=project_layout,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    # The fixture uv deliberately fails: configuration resolves without ever
    # running real weather commands, touching publication state, or using Git.
    assert result.returncode == 1
    assert f"PROJECT_CWD cwd={project_layout}" in result.stdout
    assert "configuration error:" not in result.stdout
    assert "exit=1" in result.stdout


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "collector",
        "unknown-user",
        "symlink-loop",
        "missing-db",
        "permission",
        "timeout",
    ],
)
def test_station_failure_follows_prediction_and_preserves_fallback(
    monkeypatch, tmp_path, project_layout, capsys, staged, fault
):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    stage = tmp_path / "staged"
    stage.mkdir()
    if staged:
        (stage / "latest.json").write_text('{"previous":true}')
    monkeypatch.setattr(hourly, "STAGED", stage)
    events = []
    monkeypatch.setattr(
        hourly, "run_predict", lambda paths: events.append("predict") or 0
    )
    monkeypatch.setattr(
        hourly, "maybe_spawn_restore", lambda paths: events.append("restore")
    )
    args = []
    if fault == "collector":
        (project_layout.parent / "ambientweather2sqlite/pyproject.toml").unlink()
    elif fault == "unknown-user":
        args = ["--station-project", "~nosuchweatheruser/x"]
    elif fault == "symlink-loop":
        link = tmp_path / "loop"
        link.symlink_to(link)
        args = ["--station-project", str(link)]

    def child(command, **kwargs):
        events.append("station")
        assert "--db" not in command
        if fault == "permission":
            raise PermissionError("database access denied")
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, 180)
        return subprocess.CompletedProcess(command, 2)

    monkeypatch.setattr(subprocess, "run", child)
    fake = types.SimpleNamespace(
        choose_source=lambda path: path, run=lambda **kw: events.append("publish") or 0
    )
    monkeypatch.setitem(sys.modules, "publish_forecast", fake)
    with patch.object(sys, "path", sys.path.copy()):
        assert hourly.main(args) == (0 if staged else 1)
    assert events[:2] == ["predict", "restore"]
    assert ("publish" in events) == staged
    assert ("station" in events) == (fault in {"missing-db", "permission", "timeout"})
    if staged:
        assert (stage / "latest.json").read_text() == '{"previous":true}'
    output = capsys.readouterr().out
    assert "station exited" in output
    assert f"exit={0 if staged else 1}" in output


@pytest.mark.parametrize("name", ["daily-maintenance.py", "hourly-predict-publish.py"])
def test_bad_arguments_and_help_have_lifecycle_logs(name, capsys):
    module = load_script(SCRIPT.with_name(name))
    for arguments, expected in [(["--typo"], 2), (["--help"], 0)]:
        assert module.main(arguments) == expected
        output = capsys.readouterr().out
        assert "START mode=" in output
        assert f"exit={expected}" in output


@pytest.mark.parametrize("name", ["daily-maintenance.py", "hourly-predict-publish.py"])
def test_startup_survives_stripped_docstrings_and_missing_cwd(
    monkeypatch, name, capsys
):
    module = load_script(SCRIPT.with_name(name))
    monkeypatch.setattr(module, "__doc__", None)

    def missing():
        raise FileNotFoundError("deleted working directory")

    monkeypatch.setattr(Path, "cwd", missing)
    assert module.main([]) == 2
    output = capsys.readouterr().out
    assert "START mode=" in output and "deleted working directory" in output
    assert "exit=2" in output


def test_uv_precedence_and_launcher_symlink(monkeypatch, project_layout, tmp_path):
    module = load_script(SCRIPT)
    launcher = tmp_path / "approved uv"
    launcher.symlink_to(Path(module.resolve_runtime().uv))
    monkeypatch.setenv("UV", str(launcher))
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    assert module.resolve_runtime().uv == str(launcher)


@pytest.mark.parametrize("value", ["", "/no/such/uv"])
def test_invalid_explicit_uv_does_not_fall_back(monkeypatch, value):
    module = load_script(SCRIPT)
    monkeypatch.setenv("UV", value)
    with pytest.raises(ValueError, match="uv|UV"):
        module.resolve_runtime()


def test_uv_permission_error_keeps_original_detail(monkeypatch):
    module = load_script(SCRIPT)
    executable = Path(module.resolve_runtime().uv)
    monkeypatch.setenv("UV", str(executable))
    original = Path.stat

    def denied(path, *args, **kwargs):
        if path == executable:
            raise PermissionError("fixture permission revoked")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(ValueError, match="fixture permission revoked"):
        module.resolve_runtime()


def test_wrapper_reads_configuration_once_and_restore_ignores_synthetic(
    monkeypatch, project_layout, tmp_path
):
    with (project_layout / "config.toml").open("a") as stream:
        stream.write('\n[maintenance]\nsynthetic_backtest="invalid"\n')
    code, commands, _ = run_maintenance(monkeypatch, tmp_path, restore=True)
    assert code == 0 and commands
    module = load_script(SCRIPT)
    original = Path.read_text
    reads = []

    def read(path, **kwargs):
        if path.name == "config.toml":
            reads.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    paths = module.resolve_runtime()
    with pytest.raises(ValueError, match="synthetic_backtest"):
        module.synthetic_mode(paths)
    assert reads == [project_layout / "config.toml"]


@pytest.mark.parametrize(
    "fault", ["missing-directory", "dangling", "directory", "permission"]
)
def test_optional_synthetic_inputs_require_available_storage(
    monkeypatch, tmp_path, fault
):
    module = load_script(SCRIPT)
    directory = tmp_path / "backfill"
    if fault != "missing-directory":
        directory.mkdir()
    if fault == "dangling":
        for product in ("hourly", "daily"):
            (directory / f"{product}_matrix_synthetic.parquet").symlink_to(
                tmp_path / "absent"
            )
    elif fault == "directory":
        (directory / "hourly_matrix_synthetic.parquet").mkdir()
    elif fault == "permission":

        def denied(*_args):
            raise PermissionError("cannot list dataset")

        monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(OSError):
        module.synthetic_enabled("auto", directory)


def test_daily_package_mismatch_logs_clean_configuration_failure(
    monkeypatch, tmp_path, capsys
):
    load_script(SCRIPT)
    monkeypatch.setitem(sys.modules, "grounded_weather_forecast.status", None)
    code, _, _ = run_maintenance(monkeypatch, tmp_path)
    assert code == 2
    output = capsys.readouterr().out
    assert "START mode=" in output and "exit=2" in output
    assert "grounded_weather_forecast.status" in output


@pytest.mark.parametrize("fault", ["log", "spawn", "value", "subprocess"])
def test_restore_launch_failure_still_publishes_and_returns_failure(
    monkeypatch, tmp_path, capsys, fault
):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    events = []
    monkeypatch.setattr(module, "run_predict", lambda _: events.append("predict") or 0)
    module.resolve_runtime().forecast.write_text(
        '{"status":"degraded","status_reason":"implementation changed"}'
    )
    if fault == "log":
        monkeypatch.setattr(module, "RESTORE_LOG", tmp_path / "missing" / "restore.log")
    else:
        monkeypatch.setattr(module, "RESTORE_LOG", tmp_path / "restore.log")

        def fail_spawn(*_a, **_k):
            error = {
                "spawn": OSError,
                "value": ValueError,
                "subprocess": subprocess.SubprocessError,
            }[fault]
            raise error("spawn unavailable")

        monkeypatch.setattr(subprocess, "Popen", fail_spawn)
    monkeypatch.setattr(module, "publish", lambda *_a: events.append("publish") or 0)
    assert module.main([]) == 1
    assert events == ["predict", "publish"]
    output = capsys.readouterr().out
    assert "auto-restore launch failed" in output
    assert "exit=1" in output
    assert "configuration error" not in output


def test_fresh_support_directory_is_initialized(monkeypatch, tmp_path):
    module = load_script(SCRIPT)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(module, "run_stage", lambda *_a: 0)
    monkeypatch.setattr(module, "maintenance_steps", lambda **_k: [["report"]])
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    assert not directory.exists()
    assert module.main([]) == 0
    assert (directory / "last-maintenance").exists()


def test_success_before_the_next_slot_does_not_skip_that_slot(monkeypatch, tmp_path):
    module = load_script(SCRIPT)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    initial = module.time.mktime((2026, 10, 30, 8, 0, 0, -1, -1, -1))
    clock = [initial]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module, "maintenance_steps", lambda **_k: [["report"]])
    calls = []

    def long_stage(*_args):
        calls.append(clock[0])
        clock[0] += 4.5 * 3600
        return 0

    monkeypatch.setattr(module, "run_stage", long_stage)
    assert module.main([]) == 0
    stamp = (
        tmp_path
        / "Library/Application Support/grounded-weather-forecast/last-maintenance"
    )
    assert stamp.stat().st_mtime == initial
    # A same-day catch-up remains suppressed.
    assert module.main([]) == 0
    assert len(calls) == 1
    clock[0] = module.latest_scheduled_slot(initial, (2, 15)) + 24 * 3600 - 1
    assert module.main([]) == 0
    assert len(calls) == 1
    clock[0] += 1
    assert module.main([]) == 0
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["utime", "replace"])
def test_success_stamp_failure_preserves_old_freshness(monkeypatch, tmp_path, fault):
    module = load_script(SCRIPT)
    stamp = tmp_path / "last-maintenance"
    stamp.touch()
    os.utime(stamp, (1, 1))
    before_names = {p.name for p in tmp_path.iterdir()}

    def denied(*_args, **_kwargs):
        raise PermissionError("stamp operation denied")

    monkeypatch.setattr(module.os, fault, denied)
    with pytest.raises(PermissionError, match="stamp operation denied"):
        module.stamp_success(stamp, 1_800_000_000.0)
    assert stamp.stat().st_mtime_ns == 1_000_000_000
    assert {p.name for p in tmp_path.iterdir()} == before_names


def test_success_stamp_cleanup_failure_does_not_undo_publication(monkeypatch, tmp_path):
    module = load_script(SCRIPT)
    stamp = tmp_path / "last-maintenance"

    def denied(*_args, **_kwargs):
        raise PermissionError("staging cleanup denied")

    monkeypatch.setattr(Path, "unlink", denied)
    module.stamp_success(stamp, 1_800_000_000.0)
    assert stamp.stat().st_mtime == 1_800_000_000.0


@pytest.mark.parametrize("fault", ["mkdir", "open", "flock"])
def test_support_lock_setup_faults_are_configuration_errors(
    monkeypatch, tmp_path, capsys, fault
):
    module = load_script(SCRIPT)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)

    def denied(*_a, **_k):
        raise PermissionError("support lock fixture")

    if fault == "mkdir":
        monkeypatch.setattr(Path, "mkdir", denied)
    elif fault == "open":
        opened = Path.open

        def deny_lock(path, *args, **kwargs):
            if path.name == "maintenance-job.lock":
                denied()
            return opened(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", deny_lock)
    else:
        monkeypatch.setattr(module.fcntl, "flock", denied)
    assert module.main([]) == 2
    output = capsys.readouterr().out
    assert "START mode=maintain" in output and "exit=2" in output
    assert "support lock fixture" in output


def test_stamp_runtime_failure_keeps_previous_stamp(monkeypatch, tmp_path, capsys):
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    stamp = directory / "last-maintenance"
    stamp.touch()
    os.utime(stamp, (1, 1))
    before = stamp.stat().st_mtime_ns

    def fail_utime(*_a, **_k):
        raise PermissionError("stamp permission denied")

    monkeypatch.setattr(os, "utime", fail_utime)
    code, commands, _ = run_maintenance(monkeypatch, tmp_path)
    assert code == 1
    assert stamp.stat().st_mtime_ns == before
    assert not list(directory.glob(".last-maintenance.*.tmp"))
    assert any("prune-scores" in command for command in commands)
    output = capsys.readouterr().out
    assert "maintenance failed: cannot publish maintenance stamp" in output
    assert "last-maintenance" in output and "stamp permission denied" in output
    assert "configuration error" not in output
    assert "exit=1" in output


def test_late_synthetic_import_failure_continues_diagnostics(
    monkeypatch, tmp_path, capsys
):
    module = load_script(SCRIPT)
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    steps = [
        ["backtest", "--source", "synthetic"],
        ["truth-qc"],
        ["report"],
        ["prune-scores"],
    ]
    monkeypatch.setattr(module, "maintenance_steps", lambda **_: steps)

    def fail_import(*_a):
        raise ImportError("synthetic runtime unavailable")

    monkeypatch.setattr(module, "synthetic_enabled", fail_import)
    seen = []
    monkeypatch.setattr(
        module, "run_stage", lambda step, _paths: seen.append(step) or 0
    )
    assert module.main([]) == 1
    assert seen == steps[1:]
    assert not (directory / "last-maintenance").exists()
    output = capsys.readouterr().out
    assert "backtest --source synthetic failed" in output
    assert "exit=1" in output


def test_a_stopped_chain_lists_open_runs_in_the_job_log(monkeypatch, tmp_path, capsys):
    """The dashboard alert is only as fresh as a report the chain never ran."""
    from datetime import UTC, datetime, timedelta

    from grounded_weather_forecast.runs import RunRecord, append_run

    module = load_script(SCRIPT)
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    started = datetime.now(UTC) - timedelta(hours=30)
    ledger = tmp_path / "weather projects/forecast checkout/data/runs.parquet"
    killed = RunRecord(
        run_id="killed",
        command="backtest",
        args_json="{}",
        started_at=started,
        ended_at=None,
        exit_code=None,
        error=None,
        dataset_fingerprint="d",
        config_fingerprint="c",
        code_version="test",
        record_kind="started",
    )
    assert append_run(killed, ledger) is None
    monkeypatch.setattr(module, "maintenance_steps", lambda **_: [["report"]])
    monkeypatch.setattr(module, "run_stage", lambda _step, _paths: 1)
    assert module.main([]) == 1
    output = capsys.readouterr().out
    assert f"open run: backtest started {started:%Y-%m-%d %H:%MZ} (abandoned)" in (
        output
    )


@pytest.mark.parametrize("damage", [None, "corrupt", "eio"])
def test_an_unreadable_ledger_is_unavailable_not_empty(
    monkeypatch, tmp_path, capsys, damage
):
    module = load_script(SCRIPT)
    directory = tmp_path / "Library/Application Support/grounded-weather-forecast"
    directory.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ledger = tmp_path / "weather projects/forecast checkout/data/runs.parquet"
    if damage is not None:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_bytes(b"not a parquet file")
    if damage == "eio":
        # Python 3.14's Path.exists() reports a stat EIO as a missing file.
        exists, read_bytes = Path.exists, Path.read_bytes

        def failing(self):
            if self == ledger:
                raise OSError(5, "Input/output error")
            return read_bytes(self)

        monkeypatch.setattr(
            Path, "exists", lambda self, **kw: self != ledger and exists(self, **kw)
        )
        monkeypatch.setattr(Path, "read_bytes", failing)
    monkeypatch.setattr(module, "maintenance_steps", lambda **_: [["report"]])
    monkeypatch.setattr(module, "run_stage", lambda _step, _paths: 1)
    assert module.main([]) == 1
    output = capsys.readouterr().out
    assert ("open runs unavailable:" in output) is (damage is not None)
    assert ("open runs: none" in output) is (damage is None)


def test_publication_oserror_is_runtime_failure(monkeypatch, capsys):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    monkeypatch.setattr(module, "run_predict", lambda _: 0)
    monkeypatch.setattr(module, "maybe_spawn_restore", lambda _: None)

    def fail_publish(*_a):
        raise OSError("publisher write denied")

    monkeypatch.setattr(module, "publish", fail_publish)
    assert module.main([]) == 1
    assert "runtime failure: publisher write denied" in capsys.readouterr().out


def test_shadow_receipt_timeout_reports_publication_already_succeeded(
    monkeypatch, tmp_path, capsys
):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    paths = module.resolve_runtime()
    source = tmp_path / "source.json"
    source.write_text('{"issued_at":"2026-11-02T08:00:00+00:00"}')

    def timeout(*_a, **kwargs):
        assert kwargs["timeout"] == 300
        raise subprocess.TimeoutExpired("fixture receipt", timeout=300)

    monkeypatch.setattr(module, "run_shadow_child", timeout)
    assert (
        module.finalize_shadow(
            paths,
            source,
            tmp_path / "shadow",
            tmp_path / "protocol.json",
            publication_receipt=None,
        )
        == 1
    )
    assert "forecast published; shadow receipt/record failed" in capsys.readouterr().out


@pytest.mark.parametrize("state", ["before", "after", "unsupported", "malformed"])
def test_shadow_preflight_preserves_ordinary_publication(
    monkeypatch, tmp_path, capsys, state
):
    module = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    now = datetime.now(UTC)
    start = now + timedelta(days=1) if state == "before" else now - timedelta(days=2)
    end = now - timedelta(days=1) if state == "after" else now + timedelta(days=2)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps({"window_start": start.isoformat(), "window_end": end.isoformat()})
    )
    if state == "malformed":
        protocol.write_text("[" * 2000 + "0" + "]" * 2000)
    events = []
    monkeypatch.setattr(
        module, "run_predict", lambda _paths: events.append("predict") or 0
    )
    monkeypatch.setattr(module, "maybe_spawn_restore", lambda _paths: None)
    monkeypatch.setattr(
        module, "publish", lambda _paths, _station: events.append("publish") or 0
    )
    monkeypatch.setattr(
        module,
        "run_shadow_child",
        lambda command, **_kw: subprocess.CompletedProcess(command, 2),
    )
    root = tmp_path / "shadow"
    assert module.main(
        ["--shadow-root", str(root), "--shadow-protocol", str(protocol)]
    ) == (1 if state in {"unsupported", "malformed"} else 0)
    assert events == ["predict", "publish"]
    assert not root.exists()
    output = capsys.readouterr().out
    assert (
        "shadow preflight runtime failure: selected runtime exited 2"
        if state == "unsupported"
        else "shadow preflight failed"
        if state == "malformed"
        else "outside enrollment window"
    ) in output


def test_future_stamp_never_suppresses_required_maintenance(monkeypatch, tmp_path):
    module = load_script(SCRIPT)
    stamp = (
        tmp_path
        / "Library/Application Support/grounded-weather-forecast/last-maintenance"
    )
    stamp.parent.mkdir(parents=True)
    stamp.touch()
    future = module.time.time() + 86400
    os.utime(stamp, (future, future))
    code, commands, _directory = run_maintenance(monkeypatch, tmp_path)
    assert code == 0
    assert commands


def _fake_runtime_exec(monkeypatch, redirect):
    helper = types.ModuleType("runtime_exec")
    helper.redirect_job_log = redirect
    monkeypatch.setitem(sys.modules, "runtime_exec", helper)


def test_runtime_log_redirect_is_skipped_without_runtime_root(monkeypatch):
    paths = load_script(SCRIPT.with_name("launchd_paths.py"))
    monkeypatch.delenv("GWF_RUNTIME_ROOT", raising=False)
    monkeypatch.setitem(sys.modules, "runtime_exec", None)
    assert paths.redirect_runtime_log("maintain") is None


def test_runtime_log_redirect_uses_helper(monkeypatch, tmp_path):
    paths = load_script(SCRIPT.with_name("launchd_paths.py"))
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(tmp_path))
    modes = []
    _fake_runtime_exec(monkeypatch, modes.append)
    assert paths.redirect_runtime_log("predict") is None
    assert modes == ["predict"]


@pytest.mark.parametrize("failure", ["missing", "unwritable"])
def test_runtime_log_redirect_failure_reports_once(monkeypatch, tmp_path, failure):
    paths = load_script(SCRIPT.with_name("launchd_paths.py"))
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(tmp_path))
    reports = []
    monkeypatch.setattr(
        paths, "report_startup_failure", lambda *args: reports.append(args)
    )
    if failure == "missing":
        monkeypatch.setitem(sys.modules, "runtime_exec", None)
    else:

        def unwritable(_mode):
            raise PermissionError("logs folder is read-only")

        _fake_runtime_exec(monkeypatch, unwritable)
    returned = paths.redirect_runtime_log("maintain")
    [(mode, reason)] = reports
    assert returned == reason
    assert mode == "maintain"
    assert "runtime_exec.py" in reason
    assert ("read-only" in reason) == (failure == "unwritable")


def test_mac_startup_failure_emits_one_system_diagnostic(monkeypatch, capsys):
    paths = load_script(SCRIPT.with_name("launchd_paths.py"))
    calls = []
    monkeypatch.setattr(paths.sys, "platform", "darwin")
    monkeypatch.setattr(
        paths.subprocess, "run", lambda command, **_kwargs: calls.append(command)
    )
    paths.report_startup_failure("predict", "cannot open required runtime log")
    message = "ERROR mode=predict: cannot open required runtime log"
    assert calls == [
        [
            "/usr/bin/logger",
            "-t",
            "grounded-weather-forecast",
            "-p",
            "user.err",
            message,
        ]
    ]
    assert capsys.readouterr().err == f"{message}\n"


@pytest.mark.parametrize(
    ("wrapper", "mode"),
    [("hourly-predict-publish.py", "predict"), ("daily-maintenance.py", "maintain")],
)
def test_installed_wrapper_stops_without_runtime_log_helper(
    tmp_path, project_layout, wrapper, mode
):
    installed = tmp_path / "installed scripts"
    installed.mkdir()
    for name in ("launchd_paths.py", wrapper):
        shutil.copyfile(SCRIPT.with_name(name), installed / name)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["GWF_RUNTIME_ROOT"] = str(tmp_path / "runtime")
    result = subprocess.run(  # noqa: S603 -- fixture script and interpreter
        [
            sys.executable,
            "-c",
            "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
            "import launchd_paths; "
            "launchd_paths.subprocess.run = lambda *_a, **_kw: None; "
            "runpy.run_path(sys.argv[2], run_name='__main__')",
            str(installed),
            str(installed / wrapper),
        ],
        cwd=project_layout,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 75
    assert len(result.stderr.splitlines()) == 1
    assert f"ERROR mode={mode}: required runtime job log unavailable" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(
    ("returned", "expected_exit"),
    [
        pytest.param("None", 1, id="redirected"),
        pytest.param("True", 1, id="boolean-success"),
        pytest.param("False", 75, id="boolean-refusal"),
        pytest.param("'no log'", 75, id="refused"),
    ],
)
def test_wrapper_honours_older_installed_helper(
    tmp_path, project_layout, returned, expected_exit
):
    """An older helper returns None after redirecting and a reason when it cannot."""
    installed = tmp_path / "installed scripts"
    installed.mkdir()
    wrapper = installed / "hourly-predict-publish.py"
    shutil.copyfile(SCRIPT.with_name(wrapper.name), wrapper)
    helper = SCRIPT.with_name("launchd_paths.py").read_text(encoding="utf-8")
    (installed / "launchd_paths.py").write_text(
        f"{helper}\n\ndef redirect_runtime_log(mode):\n    return {returned}\n",
        encoding="utf-8",
    )
    shutil.copyfile(SCRIPT.with_name("runtime_exec.py"), installed / "runtime_exec.py")
    (tmp_path / "runtime" / "publish").mkdir(parents=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["GWF_RUNTIME_ROOT"] = str(tmp_path / "runtime")
    result = subprocess.run(  # noqa: S603 -- fixture script and interpreter
        [sys.executable, str(wrapper)],
        cwd=project_layout,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    # The fixture uv fails, so a job that starts ends with exit 1.
    assert result.returncode == expected_exit, result.stderr
    started = f"PROJECT_CWD cwd={project_layout}" in result.stdout
    assert started == (expected_exit == 1)


@pytest.mark.parametrize("log_type", ["directory", "file-symlink", "logs-symlink"])
def test_uv_runtime_refuses_unusable_log_before_exec(monkeypatch, tmp_path, log_type):
    runtime_exec = load_script(SCRIPT.with_name("runtime_exec.py"))
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(tmp_path))
    log_dir = tmp_path / "logs"
    if log_type == "logs-symlink":
        log_dir.symlink_to(tmp_path, target_is_directory=True)
    else:
        log_dir.mkdir()
        target = log_dir / "publish.log"
        if log_type == "directory":
            target.mkdir()
        else:
            target.symlink_to(tmp_path / "outside.log")
    reports = []
    monkeypatch.setattr(
        runtime_exec, "report_startup_failure", lambda *args: reports.append(args)
    )
    monkeypatch.setattr(
        runtime_exec.os, "execv", lambda *_args: pytest.fail("must not start uv")
    )
    monkeypatch.setattr(sys, "argv", ["runtime_exec.py", "publish", "/not-invoked"])
    assert runtime_exec.main() == 75
    [(mode, reason)] = reports
    assert mode == "publish"
    assert reason.startswith("cannot open required runtime log:")
    assert not (tmp_path / "outside.log").exists()


class LauncherFixture(NamedTuple):
    run: Callable[..., subprocess.CompletedProcess[str]]
    uv: str
    runtime: Path
    launcher: Path
    system_log: Path
    uv_calls: Path


FAKE_UV = """#!/bin/sh
printf '%s\\n' "$*" >>"$FAKE_UV_CALLS"
if [ -n "${FAKE_UV_FAIL:-}" ]; then
  printf 'error: lockfile needs updating\\nhint: run uv lock\\n' >&2
  exit 2
fi
while [ "$#" -gt 0 ]; do
  case "$1" in
    python|*/python|python3|*/python3|python3.13)
      shift
      exec "$GWF_LAUNCH_PYTHON" "$@" ;;
  esac
  shift
done
exit 64
"""

STANDALONE_WRAPPERS = ("hourly-predict-publish.py", "daily-maintenance.py")
RUNTIME_HELPERS = ("runtime_exec.py", "launchd_paths.py")


def install_standalone_files(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_HELPERS:
        shutil.copyfile(SCRIPT.with_name(name), folder / name)
    for name in STANDALONE_WRAPPERS:
        (folder / name).write_text('print("child invoked")\n', encoding="utf-8")


def system_log_lines(fixture: LauncherFixture) -> list[str]:
    if not fixture.system_log.exists():
        return []
    return fixture.system_log.read_text(encoding="utf-8").splitlines()


def expected_system_log_count() -> int:
    """The launcher writes system diagnostics only on macOS."""
    return 1 if sys.platform == "darwin" else 0


@pytest.fixture
def runtime_launcher(tmp_path):
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("macOS launcher requires zsh")
    runtime = tmp_path / "runtime"
    for name in ("scratch", "cache/uv", "logs", "publish"):
        (runtime / name).mkdir(parents=True)
    system_log = tmp_path / "system.log"
    fake_logger = tmp_path / "fake-logger"
    fake_logger.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >>{quote(str(system_log))}\n',
        encoding="utf-8",
    )
    fake_logger.chmod(0o755)
    launcher = tmp_path / "launch-grounded"
    source = SCRIPT.with_name(launcher.name).read_text(encoding="utf-8")
    fake_mount = f"/bin/echo {quote(f'test on {tmp_path} (fixture)')}"
    launcher.write_text(
        source.replace("/sbin/mount", fake_mount).replace(
            "/usr/bin/logger", quote(str(fake_logger))
        ),
        encoding="utf-8",
    )
    install_standalone_files(tmp_path)
    source = SCRIPT.with_name("runtime_supervisor.py").read_text(encoding="utf-8")
    (tmp_path / "runtime_supervisor.py").write_text(
        source.replace('"/usr/bin/logger"', repr(str(fake_logger))).replace(
            "STOP_GRACE = 1.0", "STOP_GRACE = 0.05"
        ),
        encoding="utf-8",
    )
    uv = tmp_path / "uv"
    uv.write_text(FAKE_UV, encoding="utf-8")
    uv.chmod(0o755)
    uv_calls = tmp_path / "uv-calls.log"
    env = os.environ | {
        "GWF_REQUIRED_MOUNT": str(tmp_path),
        "GWF_RUNTIME_ROOT": str(runtime),
        "FAKE_UV_CALLS": str(uv_calls),
        "GWF_LAUNCH_PYTHON": sys.executable,
    }

    def run(
        mode, logging, *argv, launcher_path=launcher, project=tmp_path, extra_env=None
    ):
        return subprocess.run(  # noqa: S603 -- temporary launcher and fixture commands
            [zsh, str(launcher_path), mode, str(project), *argv],
            env=env | {"GWF_JOB_LOG_VIA_UV": logging} | (extra_env or {}),
            capture_output=True,
            check=False,
            text=True,
            timeout=12,
        )

    return LauncherFixture(run, str(uv), runtime, launcher, system_log, uv_calls)


def test_launcher_off_is_reserved_for_standalone_wrapper(runtime_launcher, tmp_path):
    standalone = str(tmp_path / "hourly-predict-publish.py")
    wrapped = runtime_launcher.run(
        "predict", "off", runtime_launcher.uv, "run", "--locked", "python", standalone
    )
    assert wrapped.returncode == 0, wrapped.stderr
    assert (
        "child invoked" in (runtime_launcher.runtime / "logs/predict.log").read_text()
    )
    calls = runtime_launcher.uv_calls.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1
    assert calls[0].startswith("run --locked python -B ")
    assert "--supervised predict" in calls[0]
    native = runtime_launcher.run(
        "publish",
        "off",
        runtime_launcher.uv,
        "run",
        "grounded-weather-forecast",
        "publish",
    )
    assert native.returncode == 64
    assert "standalone prediction or maintenance wrapper" in native.stderr
    assert "child invoked" not in native.stdout


def test_launcher_shell_rollback_requires_matching_logging_mode(runtime_launcher):
    command = ("/bin/sh", "-c", "printf 'restored collector ran\\n'")
    wrong_mode = runtime_launcher.run("collector", "1", *command)
    assert wrong_mode.returncode == 64
    assert not (runtime_launcher.runtime / "logs/collector.log").exists()
    restored = runtime_launcher.run("collector", "0", *command)
    assert restored.returncode == 0, restored.stderr
    log = runtime_launcher.runtime / "logs/collector.log"
    assert "restored collector ran" in log.read_text()


def test_launcher_accepts_the_neighbors_mode(runtime_launcher):
    command = ("/bin/sh", "-c", "printf 'neighbours ingested\\n'")
    result = runtime_launcher.run("neighbors", "0", *command)
    assert result.returncode == 0, result.stderr
    log = runtime_launcher.runtime / "logs/neighbors.log"
    assert "neighbours ingested" in log.read_text()


@pytest.mark.parametrize("logging", ["1", "off"])
def test_launcher_refuses_missing_logging_helper(runtime_launcher, tmp_path, logging):
    (tmp_path / "launchd_paths.py").unlink()
    standalone = str(tmp_path / "hourly-predict-publish.py")
    result = runtime_launcher.run(
        "predict", logging, runtime_launcher.uv, "run", "python", standalone
    )
    assert result.returncode == 75
    assert (
        "required runtime logging helper unavailable: launchd_paths.py" in result.stderr
    )
    assert "child invoked" not in result.stdout
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()


@pytest.mark.parametrize(
    ("mode", "logging", "argv", "extra_env", "reason"),
    [
        pytest.param(
            "predict",
            "off",
            ("UV", "run", "grounded-weather-forecast", "publish"),
            {},
            "standalone prediction or maintenance wrapper",
            id="off-without-wrapper",
        ),
        pytest.param(
            "bogus", "off", ("UV", "run"), {}, "unsupported mode", id="bad-mode"
        ),
        pytest.param(
            "predict",
            "off",
            ("UV", "run", "python", "/w/hourly-predict-publish.py"),
            {"GWF_RUNTIME_ROOT": "/nonexistent-runtime-root"},
            "runtime root must be below the required mount",
            id="root-outside-mount",
        ),
        pytest.param(
            "collector",
            "1",
            ("/bin/sh", "-c", "true"),
            {},
            "requires the uv executable",
            id="uv-mode-without-uv",
        ),
    ],
)
def test_launcher_reports_every_argument_refusal_once(
    runtime_launcher, mode, logging, argv, extra_env, reason
):
    argv = tuple(runtime_launcher.uv if part == "UV" else part for part in argv)
    result = runtime_launcher.run(mode, logging, *argv, extra_env=extra_env)
    assert result.returncode == 64
    assert reason in result.stderr
    lines = system_log_lines(runtime_launcher)
    assert len(lines) == expected_system_log_count()
    assert all(f"ERROR mode={mode}: " in line and reason in line for line in lines)


@pytest.mark.parametrize("logging", ["1", "off"])
def test_launcher_reports_real_uv_startup_failure(runtime_launcher, tmp_path, logging):
    command = ("grounded-weather-forecast", "publish")
    if logging == "off":
        command = ("python", str(tmp_path / "hourly-predict-publish.py"))
    result = runtime_launcher.run(
        "predict",
        logging,
        runtime_launcher.uv,
        "run",
        "--locked",
        *command,
        extra_env={"FAKE_UV_FAIL": "1"},
    )
    assert result.returncode == 75
    reason = "error: lockfile needs updating | hint: run uv lock"
    assert reason in result.stderr
    assert "child invoked" not in result.stdout
    lines = system_log_lines(runtime_launcher)
    assert len(lines) == expected_system_log_count()
    assert all(reason in line for line in lines)


def test_launcher_off_accepts_install_folder_reached_through_link(
    runtime_launcher, tmp_path
):
    real = tmp_path / "real install"
    install_standalone_files(real)
    shutil.copy2(runtime_launcher.launcher, real / "launch-grounded")
    shutil.copy2(tmp_path / "runtime_supervisor.py", real / "runtime_supervisor.py")
    link = tmp_path / "linked install"
    link.symlink_to(real, target_is_directory=True)
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(link / "hourly-predict-publish.py"),
        launcher_path=link / "launch-grounded",
    )
    assert result.returncode == 0, result.stderr
    assert (
        "child invoked" in (runtime_launcher.runtime / "logs/predict.log").read_text()
    )


@pytest.mark.parametrize("interpreter", ["python3", "python3.13", "/usr/bin/python3"])
def test_launcher_off_accepts_versioned_python(runtime_launcher, tmp_path, interpreter):
    standalone = str(tmp_path / "daily-maintenance.py")
    result = runtime_launcher.run(
        "maintain", "off", runtime_launcher.uv, "run", interpreter, standalone
    )
    assert result.returncode == 0, result.stderr
    assert (
        "child invoked" in (runtime_launcher.runtime / "logs/maintain.log").read_text()
    )


def test_launcher_off_checks_helpers_beside_the_wrapper(runtime_launcher, tmp_path):
    elsewhere = tmp_path / "wrappers elsewhere"
    install_standalone_files(elsewhere)
    standalone = str(elsewhere / "hourly-predict-publish.py")
    argv = (runtime_launcher.uv, "run", "python", standalone)
    assert runtime_launcher.run("predict", "off", *argv).returncode == 0
    (elsewhere / "runtime_exec.py").unlink()
    # The launcher's own folder still has the helper; the wrapper would not see it.
    refused = runtime_launcher.run("predict", "off", *argv)
    assert refused.returncode == 75
    assert f"unavailable: runtime_exec.py in {elsewhere}" in refused.stderr
    assert "child invoked" not in refused.stdout


def test_launcher_off_refuses_relative_or_missing_wrapper(runtime_launcher, tmp_path):
    relative = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        "hourly-predict-publish.py",
    )
    assert relative.returncode == 64
    assert "by absolute path" in relative.stderr
    missing = tmp_path / "helpers only"
    missing.mkdir()
    for helper in RUNTIME_HELPERS:
        (missing / helper).touch()
    absent = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(missing / "hourly-predict-publish.py"),
    )
    assert absent.returncode == 75
    assert f"unavailable: hourly-predict-publish.py in {missing}" in absent.stderr


def test_install_command_copies_every_sibling_helper():
    import ast  # noqa: PLC0415

    folder = SCRIPT.parent
    siblings = {path.stem for path in folder.glob("*.py")}
    imported = set()
    for name in (
        "daily-maintenance.py",
        "hourly-predict-publish.py",
        "launchd_paths.py",
        "runtime_exec.py",
    ):
        for node in ast.walk(ast.parse((folder / name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module in siblings:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names if a.name in siblings)
    supervisor = load_script(folder / "runtime_supervisor.py")
    assert imported >= {"launchd_paths", "runtime_exec", "shadow_supervisor"}
    assert {f"{module}.py" for module in imported} <= set(supervisor.BUNDLE_FILES)


def test_launcher_off_rejects_wrapper_tokens_after_another_executable(
    runtime_launcher, tmp_path
):
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "/usr/bin/true",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 64
    assert not runtime_launcher.uv_calls.exists()
    assert not (runtime_launcher.runtime / "logs/predict.log").exists()


def test_launch_logs_missing_mount_once(runtime_launcher, tmp_path):
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
        extra_env={"GWF_REQUIRED_MOUNT": str(tmp_path / "missing")},
    )
    assert result.returncode == 75
    assert "required volume is not mounted" in result.stderr
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()
    assert not runtime_launcher.uv_calls.exists()


def test_supervisor_cancellation_during_child_creation_is_cleaned_up(monkeypatch):
    supervisor = load_script(SCRIPT.with_name("runtime_supervisor.py"))
    handlers = {}
    stopped = []
    child = types.SimpleNamespace(stdout=None)
    monkeypatch.setattr(signal, "signal", handlers.__setitem__)

    def spawn(*_args, **_kwargs):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(
        supervisor, "startup_result", lambda *_: pytest.fail("startup was cancelled")
    )
    monkeypatch.setattr(
        supervisor, "stop_group", lambda process: stopped.append(process)
    )
    assert supervisor.supervise("predict", "/project", "/volume", ["/job"]) == (
        128 + signal.SIGTERM
    )
    assert stopped == [child]


def test_startup_timeout_stops_and_reaps_owned_group(runtime_launcher, tmp_path):
    pidfile = tmp_path / "pid"
    descendant = tmp_path / "descendant"
    launch_python = tmp_path / "waiting_job.py"
    launch_python.write_text(
        f"""import os, signal, subprocess, sys, time
from pathlib import Path

Path({str(pidfile)!r}).write_text(str(os.getpid()))
source = "import os, signal, time; from pathlib import Path; " \\
         "signal.signal(signal.SIGTERM, signal.SIG_IGN); " \\
         "Path(" + repr({str(descendant)!r}) + ").write_text(str(os.getpid())); " \\
         "time.sleep(8)"
with subprocess.Popen([sys.executable, "-c", source]) as child:
    time.sleep(8)
""",
        encoding="utf-8",
    )
    launcher_uv = Path(runtime_launcher.uv)
    launcher_uv.write_text(
        f"#!/bin/sh\nexec {quote(sys.executable)} {quote(str(launch_python))}\n",
        encoding="utf-8",
    )
    supervisor = tmp_path / "runtime_supervisor.py"
    supervisor.write_text(
        supervisor.read_text().replace(
            "STARTUP_TIMEOUT = 60.0", "STARTUP_TIMEOUT = 1.0"
        )
    )
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 75
    assert "startup timed out" in result.stderr
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)
    pid = int(descendant.read_text())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except (ProcessLookupError,):  # noqa: B013
            break
        time.sleep(0.02)
    else:
        pytest.fail("TERM-ignoring descendant survived startup cleanup")
    assert not (runtime_launcher.runtime / "logs/predict.log").exists()


def test_running_job_can_outlast_startup_deadline(runtime_launcher, tmp_path):
    wrapper = tmp_path / "hourly-predict-publish.py"
    wrapper.write_text("import time\ntime.sleep(1.2)\nprint('finished work')\n")
    supervisor = tmp_path / "runtime_supervisor.py"
    supervisor.write_text(
        supervisor.read_text().replace(
            "STARTUP_TIMEOUT = 60.0", "STARTUP_TIMEOUT = 0.8"
        )
    )
    result = runtime_launcher.run(
        "predict", "off", runtime_launcher.uv, "run", "python", str(wrapper)
    )
    assert result.returncode == 0, result.stderr
    assert (
        "finished work" in (runtime_launcher.runtime / "logs/predict.log").read_text()
    )
    assert not system_log_lines(runtime_launcher)


def test_invalid_log_prevents_any_job_work(runtime_launcher, tmp_path):
    target = runtime_launcher.runtime / "logs/predict.log"
    target.mkdir()
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 75
    assert "cannot open required runtime log" in result.stderr
    assert "child invoked" not in result.stdout
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()


def test_launcher_handles_real_uv_standalone_and_native_jobs(
    runtime_launcher, tmp_path
):
    uv = REAL_UV
    if not uv:
        pytest.skip("real uv integration test")
    project = Path(__file__).resolve().parents[1]
    args = ("--directory", str(project), "run", "--locked", "--project", str(project))
    env = {"UV_OFFLINE": "1", "UV_NO_SYNC": "1"}
    standalone = runtime_launcher.run(
        "predict",
        "off",
        uv,
        *args,
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
        project=project,
        extra_env=env,
    )
    assert standalone.returncode == 0, standalone.stderr
    assert (
        "child invoked" in (runtime_launcher.runtime / "logs/predict.log").read_text()
    )
    native = runtime_launcher.run(
        "verify",
        "1",
        uv,
        *args,
        "python",
        "-c",
        "print('native job ran')",
        project=project,
        extra_env=env,
    )
    assert native.returncode == 0, native.stderr
    assert (
        "native job ran" in (runtime_launcher.runtime / "logs/verify.log").read_text()
    )


def test_forecast_job_lock_excludes_a_concurrent_publish(runtime_launcher, tmp_path):
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from time import monotonic, sleep  # noqa: PLC0415

    started = tmp_path / "started"
    release = tmp_path / "release"
    wrapper = tmp_path / "hourly-predict-publish.py"
    wrapper.write_text(
        "from pathlib import Path\n"
        "from time import monotonic, sleep\n"
        f"Path({str(started)!r}).touch()\n"
        "deadline = monotonic() + 6\n"
        f"while not Path({str(release)!r}).exists() and monotonic() < deadline:\n"
        "    sleep(0.025)\n"
    )
    with ThreadPoolExecutor() as pool:
        active = pool.submit(
            runtime_launcher.run,
            "predict",
            "off",
            runtime_launcher.uv,
            "run",
            "python",
            str(wrapper),
        )
        try:
            deadline = monotonic() + 4
            while not started.exists() and monotonic() < deadline:
                sleep(0.025)
            assert started.exists()
            refused = runtime_launcher.run(
                "publish", "0", "/bin/sh", "-c", "printf 'duplicate publication\\n'"
            )
            assert refused.returncode == 75
            log = (runtime_launcher.runtime / "logs/publish.log").read_text()
            assert "already holds the runtime job lock" in log
            assert "duplicate publication" not in log
        finally:
            release.touch()
        assert active.result(timeout=7).returncode == 0
    later = runtime_launcher.run(
        "publish", "0", "/bin/sh", "-c", "printf 'subsequent publication\\n'"
    )
    assert later.returncode == 0
    assert (
        "subsequent publication"
        in (runtime_launcher.runtime / "logs/publish.log").read_text()
    )


def test_managed_launcher_rejects_mixed_bundle_before_uv(runtime_launcher, tmp_path):
    import hashlib  # noqa: PLC0415

    supervisor = load_script(SCRIPT.with_name("runtime_supervisor.py"))
    (tmp_path / "shadow_supervisor.py").touch()
    manifest = {
        "revision": tmp_path.name,
        "files": {
            name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
            for name in supervisor.BUNDLE_FILES
        },
    }
    (tmp_path / "bundle.json").write_text(json.dumps(manifest))
    (tmp_path / "launchd_paths.py").write_text(
        "def redirect_runtime_log(mode): return True\n"
    )
    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
        extra_env={"GWF_LAUNCH_BUNDLE": tmp_path.name},
    )
    assert result.returncode == 75
    assert "mixed launch bundle" in result.stderr
    assert "launchd_paths.py differs" in result.stderr
    assert not runtime_launcher.uv_calls.exists()
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()


def test_stage_bundle_installs_complete_revision_read_only(tmp_path, monkeypatch):
    import stat  # noqa: PLC0415

    staging = load_script(SCRIPT.with_name("stage_launch_bundle.py"))
    revision = "a" * 40
    bundle = tmp_path / "bundles" / revision
    monkeypatch.setattr(
        staging, "git", lambda _verb, ref: ref.partition(":")[2].encode()
    )
    staging.stage_bundle(revision, bundle)
    staging.stage_bundle(revision, bundle)
    manifest = json.loads((bundle / "bundle.json").read_text())
    assert manifest["revision"] == revision
    assert set(manifest["files"]) == set(staging.BUNDLE_FILES)
    assert stat.S_IMODE(bundle.stat().st_mode) == 0o500
    assert stat.S_IMODE((bundle / "launch-grounded").stat().st_mode) == 0o500
    assert stat.S_IMODE((bundle / "runtime_exec.py").stat().st_mode) == 0o400
    bundle.chmod(0o700)  # Let pytest clear the disposable fixture on the next run.


def test_bundled_shadow_helper_has_priority_over_application_support(
    monkeypatch, tmp_path
):
    hourly = load_script(SCRIPT.with_name("hourly-predict-publish.py"))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    support = tmp_path / "application-support"
    support.mkdir()
    for directory in (support, bundle):
        (directory / "shadow_supervisor.py").touch()
    monkeypatch.setattr(hourly, "wrapper_dir", lambda: bundle)
    monkeypatch.setattr(hourly, "HERE", support)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(hourly, "run_predict", lambda _paths: 1)

    assert hourly.main([]) == 1
    spec = importlib.machinery.PathFinder.find_spec("shadow_supervisor")
    assert spec is not None
    assert spec.origin == str(bundle / "shadow_supervisor.py")


@pytest.mark.parametrize("logging", ["", "0", "1"])
def test_launcher_refuses_wrong_logging_mode_before_running_standalone(
    runtime_launcher, tmp_path, logging
):
    result = runtime_launcher.run(
        "predict",
        logging,
        runtime_launcher.uv,
        "run",
        "--locked",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 64
    assert "standalone wrappers require GWF_JOB_LOG_VIA_UV=off" in result.stderr
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()
    assert not runtime_launcher.uv_calls.exists()
    assert not (runtime_launcher.runtime / "logs/predict.log").exists()


@pytest.mark.parametrize(
    "uv_options",
    [
        ("--offline", "run"),
        ("run", "--group", "dev"),
    ],
)
def test_launcher_refuses_misconfigured_wrapper_with_additional_uv_options(
    runtime_launcher, tmp_path, uv_options
):
    result = runtime_launcher.run(
        "predict",
        "1",
        runtime_launcher.uv,
        *uv_options,
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 64
    assert "standalone wrappers require GWF_JOB_LOG_VIA_UV=off" in result.stderr
    assert not runtime_launcher.uv_calls.exists()


@pytest.mark.parametrize("options", [("-u",), ("-IW", "ignore"), ("-IX", "dev")])
def test_launcher_refuses_direct_python_wrapper_with_interpreter_options(
    runtime_launcher, tmp_path, options
):
    result = runtime_launcher.run(
        "predict",
        "0",
        sys.executable,
        *options,
        str(tmp_path / "hourly-predict-publish.py"),
    )
    assert result.returncode == 64
    assert "standalone wrappers require GWF_JOB_LOG_VIA_UV=off" in result.stderr
    assert not (runtime_launcher.runtime / "logs/predict.log").exists()


@pytest.mark.parametrize("failure", ["non-python", "broken-interpreter", "old-version"])
def test_launcher_diagnoses_unusable_python_before_bootstrap(
    runtime_launcher, tmp_path, failure
):
    python = tmp_path.with_name(f"{tmp_path.name}-test-python")
    if failure == "old-version":
        python.write_text("#!/bin/sh\nprintf 'unsupported\\n'\n")
    elif failure == "broken-interpreter":
        python.write_text(f"#!{tmp_path / 'missing-interpreter'}\n")
    else:
        python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o700)

    result = runtime_launcher.run(
        "predict",
        "off",
        runtime_launcher.uv,
        "run",
        "python",
        str(tmp_path / "hourly-predict-publish.py"),
        extra_env={"GWF_LAUNCH_PYTHON": str(python)},
    )
    assert result.returncode == 75
    expected = (
        "Python 3.13 or newer"
        if failure == "old-version"
        else "cannot start launch Python"
    )
    assert expected in result.stderr
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()
    assert not runtime_launcher.uv_calls.exists()


def test_launch_python_reaps_a_probe_with_an_incomplete_line(
    runtime_launcher, tmp_path
):
    pidfile = tmp_path / "probe.pid"
    python = tmp_path.with_name(f"{tmp_path.name}-partial-python")
    python.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$$" >{quote(str(pidfile))}\n'
        "printf rea\nexec /bin/sleep 8\n",
        encoding="utf-8",
    )
    python.chmod(0o700)
    launcher = runtime_launcher.launcher
    launcher.write_text(
        launcher.read_text().replace("EPOCHREALTIME + 5.0", "EPOCHREALTIME + 0.3")
    )
    result = runtime_launcher.run(
        "predict",
        "1",
        runtime_launcher.uv,
        "run",
        "native-job",
        extra_env={"GWF_LAUNCH_PYTHON": str(python)},
    )
    assert result.returncode == 75
    assert "cannot start launch Python within 5 seconds" in result.stderr
    assert len(system_log_lines(runtime_launcher)) == expected_system_log_count()
    assert not runtime_launcher.uv_calls.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


@pytest.mark.parametrize(
    "entry", [("-Ic", "pass"), ("-Im", "example"), ("-IWignore", "-c", "pass")]
)
def test_launcher_preserves_native_grouped_module_and_command_options(entry):
    supervisor = load_script(SCRIPT.with_name("runtime_supervisor.py"))
    command = ["/path/uv", "run", "python", *entry, "/tmp/hourly-predict-publish.py"]
    assert supervisor.validate_logging_command("predict", "1", command) is None


@pytest.mark.parametrize("options", [[], ["-IW", "ignore"], ["-IXdev"]])
def test_stage_plist_rejects_standalone_logging_mismatch(tmp_path, options):
    import plistlib  # noqa: PLC0415

    staging = load_script(SCRIPT.with_name("stage_launch_bundle.py"))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    plist = tmp_path / "predict.plist"
    plist.write_bytes(
        plistlib.dumps(
            {
                "ProgramArguments": [
                    "/path/launch-grounded",
                    "predict",
                    "/path/project",
                    "/path/uv",
                    "run",
                    "python",
                    *options,
                    "/path/hourly-predict-publish.py",
                ],
                "EnvironmentVariables": {
                    "GWF_REQUIRED_MOUNT": str(tmp_path),
                    "GWF_RUNTIME_ROOT": str(runtime),
                },
            }
        )
    )
    with pytest.raises(
        ValueError, match="standalone wrappers require GWF_JOB_LOG_VIA_UV=off"
    ):
        staging.stage_plist(
            plist,
            Path("/example/bundles/revision"),
            Path(sys.executable),
            runtime / "staged",
        )


def test_staging_requires_the_requested_revision_and_pristine_helper_sources(
    monkeypatch,
):
    staging = load_script(SCRIPT.with_name("stage_launch_bundle.py"))
    revision = "a" * 40
    seen = []

    def git(verb, argument):
        seen.append((verb, argument))
        if verb == "rev-parse":
            return revision.encode()
        return SCRIPT.with_name(argument.rsplit("/", 1)[-1]).read_bytes()

    monkeypatch.setattr(staging, "git", git)
    with pytest.raises(ValueError, match="checkout of the requested revision"):
        staging.require_staging_revision("b" * 40)
    assert seen == [("rev-parse", "HEAD")]

    staging.require_staging_revision(revision)
    assert seen[-1] == ("show", f"{revision}:docs/launchd/runtime_supervisor.py")

    monkeypatch.setattr(
        staging,
        "git",
        lambda verb, _arg: revision.encode() if verb == "rev-parse" else b"different",
    )
    with pytest.raises(
        ValueError, match="staging source differs from the requested revision"
    ):
        staging.require_staging_revision(revision)


def test_staging_rejects_an_executable_that_is_not_python(tmp_path):
    staging = load_script(SCRIPT.with_name("stage_launch_bundle.py"))
    python = tmp_path / "test-python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o700)
    with pytest.raises(ValueError, match="run staging with the selected launch Python"):
        staging.check_launch_python(python)
    staging.check_launch_python(Path(sys.executable))
    staging.check_launch_python(Path(sys._base_executable))
