import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_qualification import replay

from grounded_weather_forecast.journal import Journal, JournalError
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
    capsys.readouterr()
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["products"] == {
        "hourly": "completed",
        "daily": "unrequested",
        "minutely": "unrequested",
    }
    assert result["activation"] and result["decision"]
    assert lab.head("wealth/hourly") and lab.head("quality")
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


def test_journal_uses_minute_grid_and_resolves_daily_truth():
    import polars as pl
    from conftest import synthetic_hourly_matrix
    from grounded_weather_forecast import journal_pipeline as pipeline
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
