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
