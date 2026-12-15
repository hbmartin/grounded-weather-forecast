import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import write_config

SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate_morning_temperature.py"
HOUR = datetime(2026, 12, 13, 16, tzinfo=UTC)


@pytest.fixture
def study():
    spec = importlib.util.spec_from_file_location(
        "evaluate_morning_temperature", SCRIPT
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publication_logs_skip_non_object_archives(study, tmp_path):
    good = HOUR - timedelta(hours=1)
    bad = HOUR - timedelta(hours=2)
    logs = tmp_path / "publisher.log"
    logs.write_text(
        f"published {bad.isoformat()} (degraded) as abc123 to data: 500 bytes\n"
        f"published {good.isoformat()} (ready) as def456 to data: 500 bytes\n"
    )
    archive = tmp_path / "served_forecasts"
    archive.mkdir()
    for issue, document in (
        (bad, []),
        (good, {"issued_at": good.isoformat(), "observation_at": good.isoformat()}),
    ):
        name = issue.isoformat().replace(":", "-").replace("+", "_")
        (archive / f"{name}.json").write_text(json.dumps(document))
    assert study._issues(tmp_path / "history.parquet", [logs]).rows() == [(good, True)]


def test_cli_diagnoses_wrong_log_before_reading_truth(
    study, tmp_path, monkeypatch, capsys
):
    write_config(tmp_path)
    log = tmp_path / "local-publish.log"
    log.write_text("publish: updated -> forecast.json\n")
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--config",
            str(tmp_path / "config.toml"),
            "--publish-log",
            str(log),
            "--out",
            str(report),
        ],
    )
    monkeypatch.setattr(
        study,
        "build_truth",
        lambda _: pytest.fail("invalid log should fail before truth reads"),
    )
    with pytest.raises(SystemExit) as result:
        study.main()
    assert result.value.code == 2
    assert "no successful Open Sun pushes found" in capsys.readouterr().err
    assert not report.exists()


@pytest.mark.parametrize("in_window", [True, False])
def test_matching_uses_timestamp_leads_for_both_products(
    study, tmp_path, monkeypatch, in_window
):
    config = write_config(tmp_path)
    minute = HOUR + timedelta(minutes=3)
    hourly_issue = HOUR - timedelta(hours=2)
    minute_issue = minute - timedelta(minutes=5)
    history = pl.DataFrame(
        {
            "issued_at": [hourly_issue, minute_issue],
            "valid_time": [HOUR, minute],
            "variable": ["temp_c", "temp_c"],
            "product": ["hourly", "minutely"],
            "truth_semantics": ["mean", "inst"],
            "y_pred": [7.0, 8.0],
            "lead_hours": [0.2, 0.02],
        }
    )
    issues = pl.DataFrame(
        {"issued_at": [hourly_issue, minute_issue], "station_anchor": [True, False]}
    )
    minute_truth = pl.DataFrame(
        {"ts": [hourly_issue, minute_issue], "temp_c": [6.0, 9.0]}
    )
    hourly_truth = pl.DataFrame(
        {"valid_hour": [HOUR], "t__temp_c__inst": [7.0], "t__temp_c__mean": [7.5]}
    )
    monkeypatch.setattr(study, "load_history", lambda _: history)
    monkeypatch.setattr(study, "_issues", lambda *_: issues)
    monkeypatch.setattr(
        study, "build_truth", lambda _: (minute_truth, hourly_truth, None)
    )
    monkeypatch.setattr(
        study,
        "truth_minute_grid",
        lambda *_: pl.DataFrame({"valid_time": [minute], "temp_c": [8.5]}),
    )
    result = study._matches(config, [], date(2026, 12, 14 if in_window else 13), 1)
    expected = [("hourly", "1-3h"), ("minutely", "5-15m")] if in_window else []
    assert result.select("product", "lead").sort("product").rows() == expected


def test_seeded_bootstrap_is_invariant_to_input_order(study):
    rows = pl.DataFrame(
        {
            "day": [HOUR.date() + timedelta(days=index) for index in range(7)],
            "y_pred": [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0],
            "provider": [2.0] * 7,
            "observed": [0.0] * 7,
        }
    )
    comparisons = ("y_pred", "provider")
    expected = study._metrics(rows, comparisons, rows.height)
    low, high = expected["served_minus_provider_mae_c_95"]
    assert low < high
    for seed in range(8):
        shuffled = rows.sample(fraction=1.0, shuffle=True, seed=seed)
        assert study._metrics(shuffled, comparisons, rows.height) == expected
