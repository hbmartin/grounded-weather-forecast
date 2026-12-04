import hashlib
import json
from dataclasses import replace
from datetime import timedelta

import polars as pl
import pytest
from conftest import canonical_minute_frame, synthetic_hourly_matrix, write_config

from grounded_weather_forecast.backtest.skip import backtest_inputs
from grounded_weather_forecast.dataset.matrix import matrix_path


@pytest.mark.parametrize("with_decoy", [False, True])
def test_skip_inputs_hash_the_literal_matrix_and_minutely_truth(tmp_path, with_decoy):
    config = write_config(tmp_path)
    directory = config.dataset.dir
    directory.mkdir()
    matrix = synthetic_hourly_matrix(days=2)
    first_issue = matrix["issue_time"].min()
    minute = canonical_minute_frame(
        [
            first_issue + timedelta(minutes=1),
            first_issue + timedelta(days=1, minutes=1),
        ],
        temp_c=[5.0, 6.0],
    )
    files = {
        "truth_minute": minute,
        "truth_hourly": pl.DataFrame({"hourly": [1]}),
        "truth_daily": pl.DataFrame({"daily": [1]}),
        "hourly_matrix": matrix,
    }
    manifest = {}
    for name, frame in files.items():
        path = (
            matrix_path(directory, "hourly", "live")
            if name == "hourly_matrix"
            else directory / f"{name}.parquet"
        )
        frame.write_parquet(path)
        manifest[name] = {
            "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        }
    (directory / "manifest.json").write_text(json.dumps({"files": manifest}))
    targets = {"hourly": ("t__temp_c__inst",), "minutely": ("temp_c",)}
    expected = backtest_inputs(config, {}, "code", targets)
    assert expected is not None

    literal = tmp_path / "data[1]"
    directory.rename(literal)
    config = replace(config, dataset=replace(config.dataset, dir=literal))
    if with_decoy:
        decoy = tmp_path / "data1"
        decoy.mkdir()
        matrix.head(1).write_parquet(matrix_path(decoy, "hourly", "live"))
        minute.head(1).write_parquet(decoy / "truth_minute.parquet")
    actual = backtest_inputs(config, {}, "code", targets)
    assert actual is not None
    assert actual["matrices"] == expected["matrices"]
