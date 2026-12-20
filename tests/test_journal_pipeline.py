import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from filelock import Timeout
from test_qualification import replay

from grounded_weather_forecast.journal import BusyError, Fact, Journal, JournalError
from grounded_weather_forecast import journal_pipeline as pipeline
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.config import load_config
from grounded_weather_forecast import lab_catalog, lab_decisions
from grounded_weather_forecast.policy_inputs import prepare_current


def test_isolated_command_handoff_and_receipt_drift(
    replay, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    source = replay / "candidate"
    for name in ("config.toml", "fx.sqlite", "station.db"):
        shutil.copyfile(source / name, name)
    shutil.copytree(
        source / "data",
        "data",
        ignore=shutil.ignore_patterns(
            "scores", "runs*", "served_forecasts", "predict_history*"
        ),
    )
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "fixture")
    lab = Journal.create(tmp_path / "lab.sqlite", "lab", "fixture")
    Path("lab.json").write_text(json.dumps(lab.binding("lab")))
    Path("runtime.json").write_text(json.dumps(runtime.binding("managed")))
    args = [
        "backtest",
        "--products",
        "hourly",
        "--hourly-variables",
        "temp_c",
        "--methods",
        "equal_weight,best_provider,climatology,damped_grounded_equal_weight,grounded_equal_weight",
        "--lab-journal",
        "lab.json",
    ]
    assert main(args) == 2
    args.extend(["--runtime-journal", "runtime.json"])
    assert main([*args, "--source", "synthetic"]) == 2
    for invalid in (
        ["--methods", "bad_method"],
        ["--hourly-variables", "bad_variable"],
        ["--products", "bogus"],
        ["--products", "daily", "--methods", "persistence"],
    ):
        assert main([*args, *invalid]) == 2
    assert lab.position() == 0
    for contention in (Timeout("fold.lock"), BusyError("contended")):

        def busy(*_args, error=contention, **_kwargs):
            raise error

        with monkeypatch.context() as stage:
            stage.setattr(pipeline, "evaluate_product", busy)
            assert main(args) == 75
    assert not lab.head("products")
    original = pipeline._members
    with monkeypatch.context() as stage:

        def carry(store, release):
            return original(
                store,
                {
                    **release,
                    "evaluation_ids": [*release["evaluation_ids"], "uncatalogued"],
                },
            )

        stage.setattr(pipeline, "_members", carry)
        assert main(args) == 1
        assert "missing calibration evaluation" in capsys.readouterr().err
    assert not lab.head("decisions")
    assert not lab.head("wealth/hourly")
    assert not runtime.head("activations")
    prior = lab.commit(
        [
            Fact.json(
                "wealth/hourly/legacy",
                "wealth/hourly",
                "checkpoint",
                {
                    "code": "old",
                    "config": "old",
                    "entries": {"unrelated": {}},
                    "resets": 2,
                },
            )
        ]
    )[0]
    capsys.readouterr()
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["products"] == {
        "hourly": "completed",
        "daily": "unrequested",
        "minutely": "unrequested",
    }
    assert result["activation"] and result["decision"]
    assert lab.head("wealth/hourly").data()["resets"] == 3
    assert lab.head("wealth/hourly").data()["prior"] == prior.seq
    assert lab.head("quality")
    assert lab.head("acks") and not Path("artifacts/releases").exists()
    assert not Path("data/runs.parquet").exists()
    assert main(["report", "--lab-journal", "lab.json"]) == 0
    assert "hourly" in capsys.readouterr().out
    positions = runtime.position(), lab.position()
    assert runtime.verify() == positions[0] and lab.verify() == positions[1]
    replayed = lab_decisions.replay_decision(
        lab, load_config(Path("config.toml")), result["decision"]
    )
    assert replayed == lab.head("decisions")
    assert lab.position() == positions[1]
    approval = lab_catalog.approved_plan(lab, datetime.now(UTC))
    receipt = next((Path("calibration") / approval.identity).glob("*.receipt.json"))
    receipt.write_bytes(b"changed")
    with pytest.raises(JournalError, match="calibration"):
        prepare_current(
            load_config(Path("config.toml")), runtime, datetime.now(UTC), "auto"
        )
    assert main([*args, "--resume-handoff"]) == 0
    assert json.loads(capsys.readouterr().out)["activation"] == result["activation"]
    assert receipt.read_bytes() != b"changed"
    damaged = next(Path("calibration").glob("*.damaged-*"))
    assert (damaged / receipt.name).read_bytes() == b"changed"
    assert (runtime.position(), lab.position()) == positions

    # A completed candidate may fail before its first durable Runtime receipt.
    other = Journal.create(tmp_path / "second.sqlite", "runtime", "fixture")
    original_sync = pipeline._sync

    def interrupt(path):
        if path.name == "calibration":
            raise OSError("interrupted sync")
        original_sync(path)

    with monkeypatch.context() as stage:
        stage.setattr(pipeline, "_sync", interrupt)
        with pytest.raises(OSError, match="interrupted sync"):
            pipeline.install_calibration(lab, other, approval)
    assert not other.head("calibration")
    pipeline.install_calibration(lab, other, approval)
    assert other.head("calibration")


def test_journal_uses_minute_grid_and_resolves_daily_truth():
    from conftest import synthetic_hourly_matrix
    from grounded_weather_forecast.contracts import TruthSemantics, daily_variable
    from grounded_weather_forecast.serve.dataset_snapshot import LiveDatasetSnapshot

    hourly = synthetic_hourly_matrix(days=8, max_lead=1)
    daily = hourly.rename(
        {
            "fx__alpha__temp_c": "fxd__alpha__temp_max_c",
            "fx__beta__temp_c": "fxd__beta__temp_max_c",
            "t__temp_c__inst": "t__temp_max_c",
        }
    ).with_columns(
        pl.col("valid_time").dt.date().alias("forecast_date"),
        pl.lit(1).alias("lead_days"),
    )
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    raw = pl.DataFrame(
        {
            "ts": [origin.replace(second=17), origin.replace(second=44)],
            "temp_c": [10.0, 14.0],
        }
    )
    data = LiveDatasetSnapshot("test", hourly, daily, raw)
    scope = pipeline.Scope(
        (daily_variable("temp_max_c"),), ("equal_weight",), "expanding"
    )
    semantics = {"temp_max_c": TruthSemantics.INTERVAL_MEAN}
    matrix, request, grid = pipeline._inputs(data, "minutely", scope, semantics)
    assert matrix is hourly and request.window == "expanding"
    assert grid.select("valid_time", "temp_c").rows() == [(origin, 12.0)]
    matrix, request, truth = pipeline._inputs(data, "daily", scope, semantics)
    assert matrix is daily and truth is data.truth_daily
    assert request.daily and request.semantics == {
        "temp_max_c": TruthSemantics.INSTANTANEOUS
    }
    with pytest.raises(JournalError, match="no evaluable"):
        pipeline._inputs(
            LiveDatasetSnapshot("test", hourly, daily, raw.clear()),
            "minutely",
            scope,
            semantics,
        )


def test_independent_product_failures_and_shared_integrity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from conftest import write_config
    from grounded_weather_forecast.contracts import hourly_variable

    config = write_config(tmp_path)
    lab = Journal.create(tmp_path / "products.sqlite", "lab", "fixture")
    data = pipeline.LiveDatasetSnapshot(
        "unknown", pl.DataFrame(), pl.DataFrame(), pl.DataFrame()
    )
    scope = pipeline.Scope((hourly_variable("temp_c"),), ("equal_weight",), "expanding")
    scopes = dict.fromkeys(("hourly", "daily"), scope)
    monkeypatch.setattr(
        pipeline, "_inputs", lambda _data, name, *_rest: (name, None, None)
    )

    def evaluate(_lab, name, *_args, pinned_dataset, **_kwargs):
        assert pinned_dataset == data.fingerprint
        if name == "hourly":
            raise RuntimeError("estimator failed")
        return SimpleNamespace(evaluation=SimpleNamespace(evaluation_id="daily-only"))

    monkeypatch.setattr(pipeline, "evaluate_product", evaluate)
    outcomes, runs = pipeline._evaluate(lab, "parent", config, data, scopes, {})
    assert outcomes == {
        "hourly": "failed",
        "daily": "completed",
        "minutely": "unrequested",
    }
    assert runs == ("daily-only",)
    assert (
        lab.get("parent/hourly/error").data()["reason"]
        == "RuntimeError: estimator failed"
    )

    def changed(*_args, **_kwargs):
        raise JournalError("changed partition")

    monkeypatch.setattr(pipeline, "evaluate_product", changed)
    with pytest.raises(JournalError, match="changed partition"):
        pipeline._evaluate(lab, "next", config, data, scopes, {})
    assert lab.get("next/daily") is None

    def change_generation(*_args, **_kwargs):
        config.dataset.dir.mkdir(exist_ok=True)
        (config.dataset.dir / "manifest.json").write_text('{"fingerprint":"B"}')
        return SimpleNamespace(
            evaluation=SimpleNamespace(evaluation_id="hourly-before-swap")
        )

    monkeypatch.setattr(pipeline, "evaluate_product", change_generation)
    with pytest.raises(JournalError, match="dataset changed"):
        pipeline._evaluate(lab, "changed", config, data, scopes, {})
    assert lab.get("changed/hourly").data()["generation"] == "unknown"
    assert lab.get("changed/daily") is None
