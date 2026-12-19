import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_qualification import replay

from grounded_weather_forecast.journal import JournalError
from grounded_weather_forecast.recovery_drill import rehearse


def test_recovery_and_hold(replay, tmp_path):
    output = tmp_path / "drill"
    result = rehearse(replay, output)
    assert result["drill"] == "passed"
    assert result["release"] == "hold"
    assert result == json.loads((output / "result.json").read_bytes())
    assert result["station_rows"] > 0
    assert (output / "restored/projection.json").exists()
    assert not (output / "restored/forecast.json").exists()
    with pytest.raises(FileExistsError):
        rehearse(replay, output)


def test_operator_rehearsal(replay, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/qualify_recovery.py"
    output = tmp_path / "full"
    subprocess.run(
        [sys.executable, str(script), "--pair", str(replay), "--output", str(output)],
        timeout=240,
        check=True,
    )
    result = json.loads((output / "qualification.json").read_bytes())
    assert result["policy_replay"] == "identical" and result["release"] == "hold"
    assert result["folds_reused"] > 0 and result["scores"] > 0


def test_reject_incomplete_comparison(tmp_path):
    (tmp_path / "comparison.json").write_text('{"result":"incomplete"}')
    with pytest.raises(JournalError, match="self-comparison"):
        rehearse(tmp_path, tmp_path.parent / "unused")
