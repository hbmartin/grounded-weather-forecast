"""Benchmark comparisons are invariant to Parquet encoding and row groups."""

import importlib
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_backtest_memory")


def test_value_digest_checks_values_nulls_order_and_schema(tmp_path, benchmark):
    frame = pl.DataFrame(
        {
            "category": ["a", "b", None, "a", "c"] * 5,
            "values": [1.0, None, 2.0, 3.0, 4.0] * 5,
            "json": ["[1.0]", None, "", "[2.0]", "[3.0]"] * 5,
        }
    )
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    frame.write_parquet(first, row_group_size=3)
    frame.write_parquet(second, row_group_size=11)
    expected = benchmark.value_digest(first, ["category"])
    assert benchmark.value_digest(second, ["category"]) == expected
    for changed in (
        frame.reverse(),
        frame.with_columns(pl.col("values").fill_null(0.0)),
        frame.with_columns(pl.col("values").cast(pl.Float32)),
        frame.with_columns(pl.lit("different").alias("category")),
        frame.with_columns(pl.col("json").fill_null("")),
    ):
        changed.write_parquet(second, row_group_size=11)
        assert benchmark.value_digest(second, ["category"]) != expected


def test_benchmark_readers_use_literal_fixture_path(tmp_path, benchmark):
    reader = importlib.import_module("benchmark_score_readers")
    dataset = tmp_path / "data[1]"
    intended = dataset / "many_evaluations" / "scores.parquet"
    decoy = tmp_path / "data1" / "many_evaluations" / intended.name
    intended.parent.mkdir(parents=True)
    decoy.parent.mkdir(parents=True)
    frame = pl.DataFrame(
        {
            "method_id": ["reference"],
            "variable": ["temp_c"],
            "y_pred": [17.0],
            "y_true": [17.0],
        }
    )
    frame.write_parquet(intended)
    pl.DataFrame({"wrong_schema": [99]}).write_parquet(decoy)
    plain = tmp_path / "plain.parquet"
    frame.write_parquet(plain)
    assert benchmark.value_digest(intended, ["method_id"]) == benchmark.value_digest(
        plain, ["method_id"]
    )
    reader.prepare_reporting(dataset)
    output = pl.read_parquet(dataset / "reporting" / intended.name, glob=False)
    assert output["y_pred"].to_list() == [17.0, 0.5]


def test_score_digest_distinguishes_overflow_from_legacy_missing_flag(
    tmp_path, benchmark
):
    legacy, current = tmp_path / "legacy.parquet", tmp_path / "current.parquet"
    frame = pl.DataFrame({"y_pred": [4.0, None]})
    frame.write_parquet(legacy)
    expected = benchmark.value_digest(legacy, [])

    frame.with_columns(pl.lit(False).alias("prediction_overflow")).write_parquet(
        current
    )
    assert benchmark.value_digest(current, []) == expected
    frame.with_columns(
        pl.col("y_pred").is_null().alias("prediction_overflow")
    ).write_parquet(current)
    assert benchmark.value_digest(current, []) != expected


@pytest.mark.parametrize("values", [[None] * 8, [None] * 4 + ["a", None, "b", ""]])
def test_null_only_dictionary_groups(tmp_path, benchmark, values):
    frame = pl.DataFrame({"category": pl.Series(values, dtype=pl.String)})
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    frame.write_parquet(first, row_group_size=4)
    frame.write_parquet(second, row_group_size=7)
    expected = benchmark.value_digest(first, ["category"])
    assert benchmark.value_digest(second, ["category"]) == expected
    frame.with_columns(pl.col("category").fill_null("")).write_parquet(second)
    assert benchmark.value_digest(second, ["category"]) != expected


@pytest.mark.parametrize(
    ("ratio", "growth", "passed"),
    [(0.5, 128, True), (0.51, 128, False), (0.5, 129, False)],
)
def test_acceptance_boundaries(benchmark, ratio, growth, passed):
    summary = []
    for rows in benchmark.ROW_COUNTS:
        summary.append(
            {
                "rows": rows,
                "variant": "baseline",
                "payload_sha256": "same",
                "peak_physical_footprint_mib_median": 1000,
            }
        )
        summary.append(
            {
                "rows": rows,
                "variant": "updated",
                "payload_sha256": "same",
                "peak_physical_footprint_mib_median": 1000 * ratio
                - (growth if rows == benchmark.ROW_COUNTS[0] else 0),
            }
        )
    gates = benchmark.acceptance(summary)
    assert gates["memory_acceptance"] is passed
    assert gates["exact_output_agreement"] is True


def test_missing_physical_metrics_do_not_claim_acceptance(benchmark):
    summary = [
        {"rows": rows, "variant": variant, "payload_sha256": "same"}
        for rows in benchmark.ROW_COUNTS
        for variant in ("baseline", "updated")
    ]
    assert isinstance(benchmark.acceptance(summary)["memory_acceptance"], str)
