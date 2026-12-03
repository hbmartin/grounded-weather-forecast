"""The surrogate evaluation script builds causal, evaluation-only variants."""

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import write_config

from grounded_weather_forecast.dataset.matrix import matrix_path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_surrogate.py"
TZ = "America/Los_Angeles"
START = datetime(2026, 11, 20, tzinfo=UTC)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("evaluate_surrogate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["evaluate_surrogate"] = module
    spec.loader.exec_module(module)
    return module


def matrix(days=40, offset_after_start=0.5):
    """Two issues a day at 12:00/12:30 PST; the neighbour reads the station
    minus 0.5 °C until START and minus ``offset_after_start`` from then on."""
    first = START - timedelta(days=30)
    issues = [
        first + timedelta(days=day, hours=20, minutes=minutes)
        for day in range(days)
        for minutes in (0, 30)
    ]
    rng = np.random.default_rng(1)
    station = 10.0 + rng.normal(0.0, 2.0, len(issues))
    offset = np.where(np.asarray(issues) >= START, offset_after_start, 0.5)
    return pl.DataFrame(
        {
            "issue_time": issues,
            "valid_time": [issue + timedelta(hours=1) for issue in issues],
            "lead_hours": [1.0] * len(issues),
            "obs__temp_c": station,
            "obs__temp_c__trend15m": [2.0] * len(issues),
            "nbr__E9934__temp_c": station - offset,
            "nbr__E9934__age_min": [30.0] * len(issues),
        }
    ).with_columns(pl.col("issue_time").dt.cast_time_unit("us"))


def test_variants_touch_only_evaluated_issues(script):
    frame = matrix()
    surrogate, blind, filled = script.surrogate_variants(frame, ("E9934",), TZ, START)
    before = pl.col("issue_time") < START
    assert surrogate.filter(before).equals(frame.filter(before))
    assert (
        blind.filter(~before)["obs__temp_c"].null_count()
        == blind.filter(~before).height
    )
    assert filled
    assert min(filled) >= START
    for variant in (surrogate, blind):
        assert variant.filter(~before)["obs__temp_c__trend15m"].is_null().all()
    after = surrogate.filter(~before).sort("issue_time")
    expected = frame.filter(~before).sort("issue_time")["obs__temp_c"]
    np.testing.assert_allclose(after["obs__temp_c"], expected, atol=1e-9)


def test_offsets_never_learn_from_the_outage(script):
    frame = matrix(days=61, offset_after_start=3.0)
    surrogate, _blind, filled = script.surrogate_variants(frame, ("E9934",), TZ, START)
    outage = surrogate.filter(pl.col("issue_time") >= START)
    truth = frame.filter(pl.col("issue_time").is_in(outage["issue_time"].implode()))
    # calibrated on the old 0.5 offset, so it misses the new 3.0 by 2.5
    np.testing.assert_allclose(
        truth["obs__temp_c"] - outage["obs__temp_c"], 2.5, atol=1e-9
    )
    assert filled


def test_paired_comparison_keeps_the_same_cases(script):
    keys = {
        "issue_time": [START, START + timedelta(hours=1)],
        "valid_time": [START + timedelta(hours=1), START + timedelta(hours=2)],
        "variable": ["temp_c", "temp_c"],
        "method_id": ["persistence", "persistence"],
        "lead_bucket": ["1-3h", "1-3h"],
    }
    baseline = pl.DataFrame(keys | {"abs_error": [1.0, 9.0]})
    stand_in = pl.DataFrame(keys | {"abs_error": [3.0, None]})
    row = script._paired(stand_in, baseline, "station").row(0, named=True)
    assert row["paired_n"] == 1
    assert row["eligible_n"] == 2
    assert row["surrogate_coverage"] == 0.5
    assert row["reference_coverage"] == 1.0
    assert row["mae_delta"] == 2.0
    row = script._paired(stand_in, baseline.clear(), "blind").row(0, named=True)
    assert row["paired_n"] == 0
    assert row["mae_delta"] is None


def test_a_matrix_without_neighbour_columns_is_reported_not_crashed(script):
    frame = matrix().drop("nbr__E9934__temp_c", "nbr__E9934__age_min")
    with pytest.raises(ValueError, match="no nbr__ columns"):
        script._first_overlap(frame, ("E9934",))


def test_cli_reports_coverage_for_the_whole_holdout(script, tmp_path, capsys):
    config = write_config(tmp_path, extra_toml='[neighbors]\nstations = ["E9934"]\n')
    config.dataset.dir.mkdir()
    out = tmp_path / "out.json"
    frame = matrix(days=44).with_columns(
        pl.lit("live").alias("source_kind"),
        pl.lit("1-3h").alias("lead_bucket"),
        pl.lit(12.0).alias("fx__nws__temp_c"),
        pl.col("obs__temp_c").alias("t__temp_c__inst"),
        pl.when(pl.col("issue_time") < START + timedelta(days=7))
        .then(pl.col("nbr__E9934__temp_c"))
        .alias("nbr__E9934__temp_c"),
    )
    frame.write_parquet(matrix_path(config.dataset.dir, "hourly", "live"))
    args = [
        "--config",
        str(tmp_path / "config.toml"),
        "--start",
        (START + timedelta(minutes=30)).isoformat(),
        "--out",
        str(out),
    ]
    assert script.main(args) == 0
    assert "coverage" in capsys.readouterr().out
    rows = json.loads(out.read_text(encoding="utf-8"))
    station = next(
        row
        for row in rows
        if row["method_id"] == "persistence" and row["reference"] == "station"
    )
    assert station["eligible_n"] == 28
    assert station["paired_n"] == 14
    assert station["surrogate_coverage"] == station["fill_coverage"] == 0.5
    blind = next(
        row
        for row in rows
        if row["method_id"] == "persistence" and row["reference"] == "blind"
    )
    assert blind["paired_n"] == 0
    assert blind["mae_delta"] is None
