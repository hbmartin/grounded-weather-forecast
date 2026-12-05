"""Serve-side quantile recalibration: provenance-guarded, never-fail."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from conftest import write_config

import grounded_weather_forecast.serve.recalibration as recalibration
import grounded_weather_forecast.serve.score_pool as score_pool_module
from grounded_weather_forecast.backtest.scores import SCORES_SCHEMA, write_scores
from grounded_weather_forecast.contracts import TruthSemantics, hourly_variable
from grounded_weather_forecast.reports import score_quantiles
from grounded_weather_forecast.serve.recalibration import (
    QuantileRecalibrator,
    recalibrate_variable,
)
from grounded_weather_forecast.serve.selection import Selection
from grounded_weather_forecast.timeutil import utc

TEMP = hourly_variable("temp_c")
LEVELS = (0.05, 0.1, 0.25, 0.75, 0.9, 0.95)
_Z = (-1.645, -1.282, -0.674, 0.674, 1.282, 1.645)


def make_scores(
    method_id="idr",
    n=60,
    bias=5.0,
    bucket="12-24h",
    evaluation_id="eval1",
    created=None,
    config_fingerprint="cfg1",
):
    """Native grids one unit wide around a point that runs ``bias`` cold."""
    created = created if created is not None else utc(2026, 8, 1)
    y_true = np.linspace(10.0, 30.0, n)
    y_pred = y_true - bias

    def constant(value):
        return [value] * n

    return pl.DataFrame(
        {
            "method_id": constant(method_id),
            "variable": constant("temp_c"),
            "product": constant("hourly"),
            "source_kind": constant("live"),
            "evaluation_id": constant(evaluation_id),
            "evaluation_created_at": constant(created),
            "dataset_fingerprint": constant("ds1"),
            "source_set_json": constant("[]"),
            "feature_set_json": constant("[]"),
            "semantics": constant("inst"),
            "code_version": constant("code1"),
            "config_fingerprint": constant(config_fingerprint),
            "window": constant("expanding"),
            "fold_origin": constant(created),
            "issue_time": constant(created),
            "valid_time": constant(created),
            "lead_hours": constant(18.0),
            "lead_bucket": constant(bucket),
            "y_pred": y_pred,
            "y_true": y_true,
            "quantile_levels_json": constant(json.dumps(list(LEVELS))),
            "prediction_overflow": constant(False),
            "quantiles_json": [
                json.dumps([float(point + z) for z in _Z]) for point in y_pred
            ],
        }
    ).cast(SCORES_SCHEMA)


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = write_config(tmp_path)
    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    monkeypatch.setattr(score_pool_module, "dataset_fingerprint", lambda _config: "ds1")
    monkeypatch.setattr(score_pool_module, "config_fingerprint", lambda _config: "cfg1")
    monkeypatch.setattr(score_pool_module, "code_identity", lambda: "code1")
    return config, scores_dir


def native_row(point=20.0):
    return {str(level): point + z for level, z in zip(LEVELS, _Z, strict=True)}


def recalibrate_one(
    config,
    scores_dir,
    mode="cqr",
    method_id="idr",
    bucket="12-24h",
    native=None,
    existing=None,
):
    recalibrator = QuantileRecalibrator(scores_dir, "hourly", config, mode)
    quantiles = [dict(native) if native is not None else native_row()]
    sources = recalibrate_variable(
        recalibrator,
        TEMP,
        TruthSemantics.INSTANTANEOUS,
        [Selection(method_id, reason="test")],
        [bucket],
        quantiles,
        existing,
    )
    return quantiles[0], sources[0]


@pytest.mark.parametrize("eligible", [(False, True), (False, False)])
def test_recalibration_skips_excluded_native_grids_and_keeps_eligible_results(
    env, monkeypatch, eligible
):
    config, directory = env
    write_scores(make_scores(), directory / "scores_hourly_live_a.parquet")
    expected, label = recalibrate_one(config, directory)
    calls = []
    real = QuantileRecalibrator.fitted_for

    def fitted(self, variable, semantics, method_ids, method_id, bucket, levels):
        calls.append((method_ids, method_id))
        return real(self, variable, semantics, method_ids, method_id, bucket, levels)

    monkeypatch.setattr(QuantileRecalibrator, "fitted_for", fitted)
    native = native_row()
    quantiles = [dict(native), dict(native)]
    sources = recalibrate_variable(
        QuantileRecalibrator(directory, "hourly", config, "cqr"),
        TEMP,
        TruthSemantics.INSTANTANEOUS,
        [Selection("excluded", "guarded"), Selection("idr", "promoted")],
        ["12-24h"] * 2,
        quantiles,
        None,
        eligible_rows=eligible,
    )
    assert quantiles[0] == native
    assert sources[0] is None
    assert calls == ([(frozenset({"idr"}), "idr")] if eligible[1] else [])
    assert quantiles[1] == (expected if eligible[1] else native)
    assert sources[1] == (label if eligible[1] else None)


def test_recalibration_rejects_mismatched_eligibility_mask(env):
    config, directory = env
    with pytest.raises(ValueError, match="eligible_rows"):
        recalibrate_variable(
            QuantileRecalibrator(directory, "hourly", config, "cqr"),
            TEMP,
            TruthSemantics.INSTANTANEOUS,
            [Selection("idr", "test")],
            ["12-24h"],
            [native_row()],
            None,
            eligible_rows=[],
        )


class TestTransformApplication:
    def test_cqr_shifts_the_band_onto_the_bias(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_a.parquet")
        native = native_row()
        transformed, label = recalibrate_one(config, scores_dir, native=native)
        assert label == "recalibrated_cqr_bucket"
        # pool truth ran +5 above the band; margins must lift the upper tail
        assert transformed["0.95"] > native["0.95"] + 3.0
        values = [transformed[str(level)] for level in LEVELS]
        assert values == sorted(values)

    def test_pit_mode_labels_and_stays_within_the_grid(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_a.parquet")
        native = native_row()
        transformed, label = recalibrate_one(
            config, scores_dir, mode="pit", native=native
        )
        assert label == "recalibrated_pit_bucket"
        assert max(transformed.values()) <= native["0.95"] + 1e-9

    @pytest.mark.parametrize("mode", ["pit", "cqr"])
    def test_thin_bucket_borrows_the_variable_pool(self, env, mode):
        config, scores_dir = env
        write_scores(
            pl.concat([make_scores(n=30), make_scores(n=60, bucket="24-48h")]),
            scores_dir / "scores_hourly_live_a.parquet",
        )
        _, label = recalibrate_one(config, scores_dir, mode=mode)
        assert label == f"recalibrated_{mode}_variable"


@pytest.mark.parametrize("mode", ["pit", "cqr"])
@pytest.mark.parametrize(
    "payload",
    ["{", "[NaN, 1, 2, 3, 4, 5]", "[[[too deep]]]"],
)
@pytest.mark.parametrize("donor_count", [20, 21])
def test_thin_bucket_uses_valid_rows_from_matching_donors(
    env, monkeypatch, mode, payload, donor_count
):
    config, directory = env
    if payload == "[[[too deep]]]":

        def loads(value):
            if value == payload:
                raise RecursionError("nested score payload")
            return json.loads(value)

        monkeypatch.setattr(score_quantiles, "json", SimpleNamespace(loads=loads))

    path = directory / "scores_hourly_live_a.parquet"
    target = make_scores(n=30, bias=0.6)
    donor = make_scores(n=donor_count, bias=0.9, bucket="24-48h").with_columns(
        pl.lit(json.dumps(LEVELS, separators=(",", ":"))).alias("quantile_levels_json")
    )
    clean_rows = donor.slice(1)
    damaged_row = donor.head(1).with_columns(pl.lit(payload).alias("quantiles_json"))
    other_grid = make_scores(n=75, bias=-10.0, bucket="6-12h").with_columns(
        pl.lit("[0.04,0.11,0.24,0.76,0.89,0.96]").alias("quantile_levels_json")
    )
    write_scores(pl.concat([target, clean_rows]), path)
    expected = recalibrate_one(config, directory, mode=mode)
    write_scores(pl.concat([target, damaged_row, clean_rows, other_grid]), path)

    assert recalibrate_one(config, directory, mode=mode) == expected
    if donor_count == 20:
        assert expected == (native_row(), None)
    else:
        assert expected[1] == f"recalibrated_{mode}_variable"
        assert expected[0] != native_row()


def test_recalibration_fit_cache_keeps_grids_separate(env):
    config, directory = env
    other_levels = (0.04, 0.11, 0.24, 0.76, 0.89, 0.96)
    write_scores(
        pl.concat(
            [
                make_scores(bias=5.0),
                make_scores(bias=10.0).with_columns(
                    pl.lit(json.dumps(other_levels)).alias("quantile_levels_json")
                ),
            ]
        ),
        directory / "scores_hourly_live_a.parquet",
    )
    calibrator = QuantileRecalibrator(directory, "hourly", config, "cqr")
    args = (TEMP, TruthSemantics.INSTANTANEOUS, frozenset({"idr"}), "idr", "12-24h")
    first = calibrator.fitted_for(*args, LEVELS)
    second = calibrator.fitted_for(*args, other_levels)
    assert first[0] == LEVELS
    assert second[0] == other_levels
    assert np.allclose(second[1] - first[1], 5.0)
    assert first[2] == second[2] == "bucket"


def test_supported_bucket_decodes_only_requested_method_bucket_and_grid(
    env, monkeypatch
):
    config, directory = env
    target = make_scores(n=50)
    unrelated = pl.concat(
        [
            make_scores(n=51, bucket="24-48h", bias=-5.0),
            make_scores(n=51, method_id="emos", bias=-5.0),
            make_scores(n=51, bias=-5.0).with_columns(
                pl.lit("[0.04,0.11,0.24,0.76,0.89,0.96]").alias("quantile_levels_json")
            ),
        ]
    )
    write_scores(
        pl.concat([target, unrelated]), directory / "scores_hourly_live_a.parquet"
    )
    decoder = recalibration.decode_score_grid
    decoded = []

    def decode(payload, size):
        decoded.append(payload)
        return decoder(payload, size)

    monkeypatch.setattr(recalibration, "decode_score_grid", decode)
    calibrator = QuantileRecalibrator(directory, "hourly", config, "cqr")
    args = (TEMP, TruthSemantics.INSTANTANEOUS, frozenset({"idr", "emos"}), "idr")
    fitted = calibrator.fitted_for(*args, "12-24h", LEVELS)
    assert fitted is not None and fitted[2] == "bucket"
    assert calibrator.fitted_for(*args, "12-24h", LEVELS) is fitted
    assert decoded == target["quantiles_json"].to_list()


def test_thin_buckets_reuse_variable_fit_and_thick_bucket_keeps_local_fit(
    env, monkeypatch
):
    config, directory = env
    rows = pl.concat(
        [
            make_scores(n=20),
            make_scores(n=20, bucket="6-12h", bias=-4.0),
            make_scores(n=60, bucket="24-48h", bias=2.0),
        ]
    )
    write_scores(rows, directory / "scores_hourly_live_a.parquet")
    decoder = recalibration.decode_score_grid
    decoded = 0

    def decode(payload, size):
        nonlocal decoded
        decoded += 1
        return decoder(payload, size)

    monkeypatch.setattr(recalibration, "decode_score_grid", decode)
    calibrator = QuantileRecalibrator(directory, "hourly", config, "cqr")
    args = (TEMP, TruthSemantics.INSTANTANEOUS, frozenset({"idr"}), "idr")
    first = calibrator.fitted_for(*args, "12-24h", LEVELS)
    second = calibrator.fitted_for(*args, "6-12h", LEVELS)
    assert first is not None and second is not None
    assert first[2] == second[2] == "variable"
    assert first[1] is second[1]
    assert decoded == 100
    thick = calibrator.fitted_for(*args, "24-48h", LEVELS)
    assert thick is not None and thick[2] == "bucket"
    assert decoded == 160


@pytest.mark.parametrize("exact_grid", ["malformed", "usable"])
def test_exact_grid_in_another_bucket_has_priority_only_when_usable(env, exact_grid):
    config, directory = env
    near = (LEVELS[0] + 1e-8, *LEVELS[1:])
    exact = make_scores(n=1, bucket="24-48h")
    if exact_grid == "malformed":
        exact = exact.with_columns(pl.lit("{").alias("quantiles_json"))
    close = make_scores(n=60).with_columns(
        pl.lit(json.dumps(near)).alias("quantile_levels_json")
    )
    write_scores(pl.concat([exact, close]), directory / "scores_hourly_live_a.parquet")
    calibrated, label = recalibrate_one(config, directory)
    if exact_grid == "usable":
        assert (calibrated, label) == (native_row(), None)
    else:
        assert label == "recalibrated_cqr_bucket"
        assert calibrated != native_row()


@pytest.mark.parametrize("grid_count", [1, 2, 3])
def test_recalibration_prefers_exact_levels_and_requires_unique_near_match(
    env, grid_count
):
    config, directory = env
    stored = [(LEVELS[0] + offset, *LEVELS[1:]) for offset in (1e-8, 2e-8, 0.0)]
    write_scores(
        pl.concat(
            [
                make_scores(bucket="24-48h" if index == 1 else "12-24h").with_columns(
                    pl.lit(json.dumps(levels)).alias("quantile_levels_json")
                )
                for index, levels in enumerate(stored[:grid_count])
            ]
        ),
        directory / "scores_hourly_live_a.parquet",
    )
    calibrated, label = recalibrate_one(config, directory)
    if grid_count == 2:
        assert (calibrated, label) == (native_row(), None)
    else:
        assert label == "recalibrated_cqr_bucket"
        assert calibrated != native_row()


class TestGuards:
    def test_dressed_rows_are_never_touched(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_a.parquet")
        native = native_row()
        transformed, label = recalibrate_one(
            config, scores_dir, native=native, existing=("dressed_bucket",)
        )
        assert label == "dressed_bucket"
        assert transformed == native

    def test_fingerprint_mismatch_is_a_noop(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(config_fingerprint="other"),
            scores_dir / "scores_hourly_live_a.parquet",
        )
        native = native_row()
        transformed, label = recalibrate_one(config, scores_dir, native=native)
        assert label is None
        assert transformed == native

    def test_corrupt_scores_disable_without_raising(self, env):
        config, scores_dir = env
        (scores_dir / "scores_hourly_live_a.parquet").write_text("not parquet")
        transformed, label = recalibrate_one(config, scores_dir)
        assert label is None

    def test_level_mismatch_is_skipped(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_a.parquet")
        native = {"0.25": 19.0, "0.75": 21.0}
        transformed, label = recalibrate_one(config, scores_dir, native=native)
        assert label is None
        assert transformed == native

    def test_point_only_rows_are_skipped(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_a.parquet")
        transformed, label = recalibrate_one(config, scores_dir, native={})
        assert label is None
        assert transformed == {}
