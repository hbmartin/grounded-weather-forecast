import json
import subprocess
import sys
from datetime import datetime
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
    facts = json.loads((replay / "candidate/facts.json").read_bytes())
    assert result["simulated_at"] == facts["forecast"]["issued_at"]
    assert result == json.loads((output / "result.json").read_bytes())
    assert result["station_rows"] > 0
    assert (output / "restored/projection.json").exists()
    assert not (output / "restored/forecast.json").exists()
    from grounded_weather_forecast.journal_recovery import Stores
    from grounded_weather_forecast.recovery_drill import _verify

    restored = Stores.open(output / "restored")
    facts["schemas"]["local"][0][1] = "wrong-type"
    with pytest.raises(JournalError, match="local view differs"):
        _verify(
            restored.runtime,
            restored.lab,
            datetime.fromisoformat(result["simulated_at"]),
            facts,
        )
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


def test_reuse_experiment_validates_real_fit_counts(replay, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/qualify_reuse.py"
    output = tmp_path / "bench"
    subprocess.run(
        [sys.executable, str(script), "--pair", str(replay), "--output", str(output)],
        timeout=240,
        check=True,
        capture_output=True,
    )
    results = json.loads((output / "reuse.json").read_bytes())
    assert len(results["trials"]) == 3
    for trial in results["trials"]:
        cold, warm, append, corrected, resumed = trial
        assert cold["fits"] == cold["reference_fits"] and cold["hashed_bytes"] > 0
        assert warm["fits"] == {} and warm["reused_folds"] == 3
        assert append["reused_folds"] == 2 and sum(append["fits"].values()) == 5
        assert corrected["fits"] == corrected["reference_fits"]
        assert (
            resumed["fits"] == resumed["reference_fits"]
            and resumed["reused_folds"] == 1
        )
