"""Quantile completion: point-only winners get residual bands, guarded by
the same provenance rules the promotion path enforces."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from conftest import write_config

import grounded_weather_forecast.serve.dressing as dressing_module
import grounded_weather_forecast.serve.recalibration as recalibration_module
import grounded_weather_forecast.serve.score_pool as score_pool_module
from grounded_weather_forecast.backtest import score_receipt
from grounded_weather_forecast.backtest.score_receipt import receipt_path, truth_prefix
from grounded_weather_forecast.backtest.scores import (
    COMPACT_SCORES_SCHEMA,
    SCORES_SCHEMA,
    write_score_batches,
    write_scores,
)
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    TruthSemantics,
    hourly_variable,
)
from grounded_weather_forecast.dataset.matrix import matrix_path
from grounded_weather_forecast.dataset.signatures import product_signatures
from grounded_weather_forecast.serve.dressing import (
    DRESSING_LEVELS,
    ResidualDresser,
    corrected_error_quantiles,
    dress_variable,
)
from grounded_weather_forecast.serve.recalibration import QuantileRecalibrator
from grounded_weather_forecast.serve.schema import Forecast, HourlyPoint
from grounded_weather_forecast.serve.score_pool import (
    CalibrationIntegrityError,
    PoolContext,
    fails_closed,
)
from grounded_weather_forecast.serve.selection import Selection
from grounded_weather_forecast.timeutil import utc

HUMIDITY = hourly_variable("humidity_pct")
POP = hourly_variable("pop")
HUMIDITY_TRUTH = "t__humidity_pct__inst"
SCORE_DAY = utc(2026, 8, 1)


def write_dated_scores(config, scores_dir, scores, truth, column):
    prefix = truth_prefix(
        truth, daily=False, column=column, through=SCORE_DAY.isoformat()
    )
    assert prefix is not None
    result = write_score_batches(
        [scores.cast(COMPACT_SCORES_SCHEMA)],
        scores_dir,
        "hourly",
        "live",
        "expanding",
        truth_prefixes={column: prefix},
    )
    receipt = receipt_path(result.path)
    payload = json.loads(receipt.read_text())
    payload["published_at"] = utc(2026, 8, 2).isoformat()
    receipt.write_text(json.dumps(payload))
    return PoolContext(
        "ds1", product_signatures(config).get("hourly"), truth, utc(2026, 8, 3), False
    ), result.path


def make_scores(
    method_id="equal_weight",
    n=40,
    bias=-5.0,
    bucket="168-240h",
    evaluation_id="eval1",
    created=None,
    source_kind="live",
    variable="humidity_pct",
    config_fingerprint="cfg1",
    dataset="ds1",
    source_set_json="[]",
    feature_set_json="[]",
):
    created = created if created is not None else utc(2026, 8, 1)
    y_true = np.linspace(40.0, 60.0, n)

    def constant(value):
        return [value] * n

    return pl.DataFrame(
        {
            "method_id": constant(method_id),
            "variable": constant(variable),
            "product": constant("hourly"),
            "source_kind": constant(source_kind),
            "evaluation_id": constant(evaluation_id),
            "evaluation_created_at": constant(created),
            "dataset_fingerprint": constant(dataset),
            "source_set_json": constant(source_set_json),
            "feature_set_json": constant(feature_set_json),
            "semantics": constant("inst"),
            "code_version": constant("code1"),
            "config_fingerprint": constant(config_fingerprint),
            "window": constant("expanding"),
            "fold_origin": constant(created),
            "issue_time": constant(created),
            "valid_time": constant(created),
            "lead_hours": constant(200.0),
            "lead_bucket": constant(bucket),
            "y_pred": (y_true - bias),
            "y_true": y_true,
            "quantile_levels_json": constant("[]"),
            "quantiles_json": constant(None),
            "prediction_overflow": constant(False),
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


def write_live_matrix(config):
    """A minimal live hourly matrix; returns its recorded-signature JSON pair."""
    config.dataset.dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "issue_time": [utc(2026, 8, 1)],
            "valid_time": [utc(2026, 8, 1)],
            "fx__a__humidity_pct": [50.0],
            "fx__b__humidity_pct": [52.0],
            "obs__humidity_pct": [51.0],
        }
    ).write_parquet(matrix_path(config.dataset.dir, "hourly", "live"))
    sources, features = product_signatures(config)["hourly"]
    return json.dumps(sorted(sources)), json.dumps(list(features))


def test_live_signature_reads_literal_matrix_path(tmp_path):
    config = write_config(tmp_path)
    literal = tmp_path / "data[1]"
    decoy = tmp_path / "data1"
    for directory, provider in ((literal, "literal"), (decoy, "decoy")):
        directory.mkdir()
        pl.DataFrame(
            {f"fx__{provider}__humidity_pct": [60.0], f"obs__{provider}": [60.0]}
        ).write_parquet(matrix_path(directory, "hourly", "live"))
    config = replace(config, dataset=replace(config.dataset, dir=literal))
    assert product_signatures(config)["hourly"] == (
        frozenset({"literal"}),
        ("obs__literal",),
    )


def dress_one(
    config,
    scores_dir,
    variable=HUMIDITY,
    method_id="equal_weight",
    bucket="168-240h",
    point_value=50.0,
    native=None,
    context=None,
):
    dresser = ResidualDresser(scores_dir, "hourly", config, context)
    point = np.array([point_value])
    quantiles = [dict(native) if native else {}]
    sources = dress_variable(
        dresser,
        variable,
        TruthSemantics.INSTANTANEOUS,
        [Selection(method_id, reason="test")],
        [bucket],
        point,
        quantiles,
    )
    return quantiles[0], sources[0]


@pytest.mark.parametrize("with_decoy", [False, True])
def test_dressing_score_pool_reads_brackets_literally(env, tmp_path, with_decoy):
    config, _ = env
    literal = tmp_path / "data[1]"
    config = replace(config, dataset=replace(config.dataset, dir=literal))
    filename = "scores_hourly_live_expanding_eval.parquet"
    write_scores(make_scores(bias=-5.0), literal / "scores" / filename)
    if with_decoy:
        write_scores(make_scores(bias=12.0), tmp_path / "data1" / "scores" / filename)

    quantiles, label = dress_one(config, literal / "scores")
    assert label == "dressed_bucket"
    assert list(quantiles.values()) == pytest.approx([45.0] * len(DRESSING_LEVELS))


@pytest.mark.parametrize("eligible", [(False, True), (False, False)])
def test_dressing_does_not_request_pools_for_excluded_rows(eligible):
    calls = []

    class Dresser:
        def errors_for(self, variable, semantics, method_ids, method_id, bucket):
            calls.append((method_ids, method_id))
            return np.arange(40.0)

    quantiles = [{}, {}]
    sources = dress_variable(
        Dresser(),
        HUMIDITY,
        TruthSemantics.INSTANTANEOUS,
        [Selection("excluded", "guarded"), Selection("eligible", "promoted")],
        ["1-3h", "24-48h"],
        np.array([50.0, 50.0]),
        quantiles,
        eligible_rows=eligible,
    )
    assert quantiles[0] == {}
    assert sources[0] is None
    assert calls == ([(frozenset({"eligible"}), "eligible")] if eligible[1] else [])
    assert bool(quantiles[1]) == eligible[1]


def test_dressing_rejects_mismatched_eligibility_mask(env):
    config, directory = env
    with pytest.raises(ValueError, match="eligible_rows"):
        dress_variable(
            ResidualDresser(directory, "hourly", config),
            HUMIDITY,
            TruthSemantics.INSTANTANEOUS,
            [Selection("equal_weight", "test")],
            ["1-3h"],
            np.array([50.0]),
            [{}],
            eligible_rows=[],
        )


class TestCorrectedErrorQuantiles:
    def test_conformal_rank_rule(self):
        errors = np.arange(1.0, 100.0)  # n = 99, ranks are transparent
        values = corrected_error_quantiles(errors)
        expected = {0.05: 5.0, 0.1: 10.0, 0.25: 25.0, 0.75: 75.0, 0.9: 90.0, 0.95: 95.0}
        for level, value in zip(DRESSING_LEVELS, values, strict=True):
            assert value == expected[level]

    def test_extreme_ranks_clip_to_sample(self):
        errors = np.arange(1.0, 25.0)  # n = 24, ceil(25 * 0.95) = 24
        values = corrected_error_quantiles(errors)
        assert values[-1] == 24.0
        assert values[0] == 1.0


class TestResidualDressing:
    def test_bias_lands_inside_the_band(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(bias=-5.0), scores_dir / "scores_hourly_live_e1.parquet"
        )
        quantiles, source = dress_one(config, scores_dir)
        assert source == "dressed_bucket"
        # error = y_true - y_pred is exactly -5, so the whole band sits below
        # the point: the asymmetry a symmetric radius would hide.
        assert quantiles["0.9"] == pytest.approx(45.0)
        assert quantiles["0.1"] == pytest.approx(45.0)

    def test_bucket_pool_falls_back_to_variable_global(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(bucket="24-48h"), scores_dir / "scores_hourly_live_e1.parquet"
        )
        quantiles, source = dress_one(config, scores_dir, bucket="168-240h")
        assert source == "dressed_variable"
        assert quantiles

    def test_bad_bucket_type_keeps_dressing_enabled_for_later_variables(self, env):
        config, scores_dir = env
        write_scores(
            make_scores().with_columns(pl.lit(24).alias("lead_bucket")),
            scores_dir / "scores_hourly_live_bad_bucket.parquet",
        )
        write_scores(
            make_scores(variable="temp_c"),
            scores_dir / "scores_hourly_live_healthy.parquet",
        )
        dresser = ResidualDresser(scores_dir, "hourly", config)
        arguments = (
            TruthSemantics.INSTANTANEOUS,
            frozenset({"equal_weight"}),
            "equal_weight",
            "168-240h",
        )
        with pytest.raises(
            pl.exceptions.ComputeError, match="cannot compare string with numeric type"
        ):
            dresser.errors_for(HUMIDITY, *arguments)
        residuals = dresser.errors_for(hourly_variable("temp_c"), *arguments)
        assert residuals is not None
        np.testing.assert_allclose(residuals, -5.0)

    def test_pool_floor(self, env):
        config, scores_dir = env
        write_scores(make_scores(n=23), scores_dir / "scores_hourly_live_e1.parquet")
        quantiles, source = dress_one(config, scores_dir)
        assert quantiles == {}
        assert source is None
        write_scores(make_scores(n=24), scores_dir / "scores_hourly_live_e2.parquet")
        quantiles, source = dress_one(config, scores_dir)
        assert source == "dressed_bucket"

    def test_native_quantiles_untouched(self, env):
        config, scores_dir = env
        write_scores(make_scores(), scores_dir / "scores_hourly_live_e1.parquet")
        native = {"0.5": 51.0}
        quantiles, source = dress_one(config, scores_dir, native=native)
        assert quantiles == native
        assert source is None

    def test_synthetic_rows_never_pool(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(source_kind="synthetic"),
            scores_dir / "scores_hourly_live_e1.parquet",
        )
        quantiles, source = dress_one(config, scores_dir)
        assert quantiles == {}
        assert source is None

    def test_stale_config_fingerprint_never_pools(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(config_fingerprint="other"),
            scores_dir / "scores_hourly_live_e1.parquet",
        )
        quantiles, source = dress_one(config, scores_dir)
        assert quantiles == {}

    def test_only_newest_evaluation_pools(self, env):
        config, scores_dir = env
        stale = make_scores(bias=-5.0, evaluation_id="eval1", created=utc(2026, 7, 1))
        fresh = make_scores(bias=2.0, evaluation_id="eval2", created=utc(2026, 8, 1))
        write_scores(
            pl.concat([stale, fresh]), scores_dir / "scores_hourly_live_e2.parquet"
        )
        quantiles, _source = dress_one(config, scores_dir)
        assert quantiles["0.9"] == pytest.approx(52.0)

    def test_rebuilt_dataset_with_same_matrix_shape_still_pools(self, env):
        """A daily rebuild rotates the dataset fingerprint; evidence scored on a
        matrix with the same sources and features keeps dressing the rows."""
        config, scores_dir = env
        sources_json, features_json = write_live_matrix(config)
        truth = pl.DataFrame({"valid_hour": [SCORE_DAY], HUMIDITY_TRUTH: [45.0]})
        context, _ = write_dated_scores(
            config,
            scores_dir,
            make_scores(
                dataset="ds0",
                source_set_json=sources_json,
                feature_set_json=features_json,
            ),
            truth,
            HUMIDITY_TRUTH,
        )
        appended = pl.DataFrame(
            {"valid_hour": [utc(2026, 8, 2)], HUMIDITY_TRUTH: [52.0]}
        )
        context = replace(context, truth=pl.concat([truth, appended]))
        quantiles, source = dress_one(config, scores_dir, context=context)
        assert source == "dressed_bucket"
        assert quantiles

    @pytest.mark.parametrize(
        "change", ["sources", "features", "corrected", "quarantined"]
    )
    def test_rebuilt_dataset_with_different_matrix_shape_never_pools(self, env, change):
        config, scores_dir = env
        sources_json, features_json = write_live_matrix(config)
        if change == "sources":
            sources_json = json.dumps(["a", "b", "c"])
        else:
            features_json = json.dumps(["issue_time"])
        truth = pl.DataFrame({"valid_hour": [SCORE_DAY], HUMIDITY_TRUTH: [45.0]})
        context, _ = write_dated_scores(
            config,
            scores_dir,
            make_scores(
                dataset="ds0",
                source_set_json=sources_json,
                feature_set_json=features_json,
            ),
            truth,
            HUMIDITY_TRUTH,
        )
        if change in {"corrected", "quarantined"}:
            val = 45.5 if change == "corrected" else None
            context = replace(
                context,
                truth=truth.with_columns(
                    pl.lit(val, dtype=pl.Float64).alias(HUMIDITY_TRUTH)
                ),
            )
        quantiles, source = dress_one(config, scores_dir, context=context)
        assert quantiles == {}
        assert source is None

    def test_mixed_legacy_file_uses_one_evaluation_across_lead_buckets(self, env):
        config, scores_dir = env
        old = make_scores(evaluation_id="old", bias=-5.0, created=utc(2026, 7, 1))
        new = make_scores(evaluation_id="new", bias=2.0, bucket="1-3h")
        write_scores(
            pl.concat([old, new]), scores_dir / "scores_hourly_live_mixed.parquet"
        )
        quantiles, source = dress_one(config, scores_dir)
        assert source == "dressed_variable"
        assert quantiles["0.9"] == pytest.approx(52.0)

    @pytest.mark.parametrize("receipt_kind", ["regular", "missing", "symlink"])
    def test_historical_scores_require_receipt_at_issuance(self, env, receipt_kind):
        config, scores_dir = env
        truth = pl.DataFrame({"valid_hour": [SCORE_DAY], HUMIDITY_TRUTH: [45.0]})
        context, path = write_dated_scores(
            config, scores_dir, make_scores(), truth, HUMIDITY_TRUTH
        )
        receipt = receipt_path(path)
        if receipt_kind == "missing":
            receipt.unlink()
        elif receipt_kind == "symlink":
            original = receipt.rename(receipt.with_suffix(".original"))
            receipt.symlink_to(original)
        cutoff = replace(context, historical=True, issuance=utc(2026, 8, 1, 12))
        assert dress_one(config, scores_dir, context=cutoff) == ({}, None)
        later = replace(context, historical=True)
        bands, _ = dress_one(config, scores_dir, context=later)
        assert bool(bands) is (receipt_kind == "regular")

    @pytest.mark.parametrize("scenario", ["once", "twice", "strict", "wrong-token"])
    def test_receipt_replacement_has_one_serving_retry(
        self, env, monkeypatch, scenario
    ):
        config, scores_dir = env
        truth = pl.DataFrame({"valid_hour": [SCORE_DAY], HUMIDITY_TRUTH: [45.0]})
        context, score = write_dated_scores(
            config, scores_dir, make_scores(), truth, HUMIDITY_TRUTH
        )
        receipt = receipt_path(score)
        payload = json.loads(receipt.read_text())
        read_checked = score_receipt.read_regular_bytes
        signatures = []

        def read(path, signature):
            assert path == receipt
            signatures.append(signature)
            if len(signatures) == 1 or scenario == "twice":
                staged = path.with_suffix(".replacement")
                extra = (
                    {"token": "different publication"}
                    if scenario == "wrong-token"
                    else {}
                )
                staged.write_text(json.dumps(dict(payload, **extra)))
                staged.replace(path)
            return read_checked(path, signature)

        monkeypatch.setattr(score_receipt, "read_regular_bytes", read)
        if scenario == "strict":
            assert score_receipt.read_receipt(score, strict_io=True) is None
            assert len(signatures) == 1
        else:
            bands, _ = dress_one(
                config, scores_dir, context=replace(context, historical=True)
            )
            assert len(signatures) == 2 and signatures[0] != signatures[1]
            assert bool(bands) is (scenario == "once")

    def test_calibration_consumers_share_pinned_truth_hashes(self, env, monkeypatch):
        config, scores_dir = env
        sources, features = write_live_matrix(config)
        truth = pl.DataFrame({"valid_hour": [SCORE_DAY], HUMIDITY_TRUTH: [45.0]})
        scores = make_scores(
            n=60, dataset="ds0", source_set_json=sources, feature_set_json=features
        ).with_columns(
            pl.lit("[0.1, 0.9]").alias("quantile_levels_json"),
            pl.lit("[40.0, 45.0]").alias("quantiles_json"),
        )
        context, _ = write_dated_scores(
            config, scores_dir, scores, truth, HUMIDITY_TRUTH
        )
        hashes = []

        def count_hash(frame, **kwargs):
            hashes.append(kwargs)
            return truth_prefix(frame, **kwargs)

        monkeypatch.setattr(score_pool_module, "truth_prefix", count_hash)

        def fitted(pool):
            recalibrator = QuantileRecalibrator(
                scores_dir, "hourly", config, "cqr", pool
            )
            return recalibrator.fitted_for(
                HUMIDITY,
                TruthSemantics.INSTANTANEOUS,
                frozenset({"equal_weight"}),
                "equal_weight",
                "168-240h",
                (0.1, 0.9),
            )

        historical = replace(context, historical=True)
        assert dress_one(config, scores_dir, context=historical)[1] == "dressed_bucket"
        assert fitted(historical) is not None
        assert hashes == [
            {"daily": False, "column": HUMIDITY_TRUTH, "through": SCORE_DAY.isoformat()}
        ]
        assert (
            fitted(replace(context, historical=True, issuance=utc(2026, 8, 1, 12)))
            is None
        )
        assert len(hashes) == 1
        corrected = truth.with_columns((pl.col(HUMIDITY_TRUTH) + 1))
        assert fitted(replace(context, truth=corrected)) is None
        assert len(hashes) == 2

    def test_each_method_reads_its_own_newest_evaluation(self, env):
        """A newer targeted run that omits a method does not hide that method's
        older compatible evidence."""
        config, scores_dir = env
        write_scores(
            make_scores(evaluation_id="old", created=utc(2026, 7, 1)),
            scores_dir / "scores_hourly_live_old.parquet",
        )
        write_scores(
            make_scores(
                method_id="other", evaluation_id="new", created=utc(2026, 8, 1)
            ),
            scores_dir / "scores_hourly_live_new.parquet",
        )
        quantiles, source = dress_one(config, scores_dir)
        assert source == "dressed_bucket"
        assert quantiles

    def test_probability_band_clamped_to_unit_interval(self, env):
        config, scores_dir = env
        write_scores(
            make_scores(variable="pop", bias=0.3),
            scores_dir / "scores_hourly_live_e1.parquet",
        )
        quantiles, _source = dress_one(
            config, scores_dir, variable=POP, point_value=0.9
        )
        assert quantiles["0.95"] == 1.0

    def test_corrupt_file_disables_quietly(self, env):
        config, scores_dir = env
        (scores_dir / "scores_hourly_live_bad.parquet").write_bytes(b"not parquet")
        quantiles, source = dress_one(config, scores_dir)
        assert quantiles == {}
        assert source is None

    def test_missing_scores_dir_dresses_nothing(self, env):
        config, scores_dir = env
        quantiles, source = dress_one(config, scores_dir / "absent", point_value=50.0)
        assert quantiles == {}
        assert source is None


class TestSchemaRoundTrip:
    def test_quantiles_source_survives_json(self):
        point = HourlyPoint(
            valid_time="2026-08-04T00:00:00+00:00",
            lead_hours=3.0,
            quantiles={"temp_c": {"0.1": 20.0, "0.9": 24.0}},
            quantiles_source={"temp_c": "dressed_bucket"},
        )
        document = Forecast(
            schema_version=5,
            issued_at="2026-08-04T00:00:00+00:00",
            latitude=34.0,
            longitude=-117.0,
            dataset_fingerprint="ds1",
            sources=["nws"],
            observation_at=None,
            minutely=[],
            hourly=[point],
            daily=[],
        )
        restored = Forecast.from_json(document.to_json())
        assert restored.hourly[0].quantiles_source == {"temp_c": "dressed_bucket"}

    def test_schema_v4_documents_still_load(self):
        legacy = {"valid_time": "2026-08-04T00:00:00+00:00", "lead_hours": 3.0}
        assert HourlyPoint(**legacy).quantiles_source == {}


def test_ordinary_serving_skips_provenance_scan_and_falls_back(env, monkeypatch):
    """Ordinary predict and publish neither scan source_kind across every live
    score file nor fail on a provenance fault: they fall back to bare points.
    Only managed and replayed calibration fail closed (2026-12-20 review)."""
    config, scores_dir = env
    mixed = pl.concat([make_scores(), make_scores(n=1, source_kind="synthetic")])
    write_scores(mixed, scores_dir / "scores_hourly_live_expanding_eval.parquet")
    scan = Mock(side_effect=AssertionError("scanned source_kind"))
    monkeypatch.setattr(score_pool_module, "_assert_single_file_provenance", scan)
    _, label = dress_one(config, scores_dir)
    assert label == "dressed_bucket"
    scan.assert_not_called()

    fault = Mock(side_effect=MixedProvenanceError("mixed"))
    monkeypatch.setattr(dressing_module, "collect_live_pool", fault)
    monkeypatch.setattr(recalibration_module, "collect_live_pool", fault)
    quantiles, label = dress_one(config, scores_dir)
    assert (quantiles, label) == ({}, None)
    methods = frozenset({"equal_weight"})
    recalibrator = QuantileRecalibrator(scores_dir, "hourly", config, "cqr")
    key = (HUMIDITY.name, "inst", methods)
    args = (key, HUMIDITY, TruthSemantics.INSTANTANEOUS, methods, "equal_weight")
    assert recalibrator._method_scores(*args) is None
    assert recalibrator._disabled

    strict = PoolContext("ds1", None, pl.DataFrame(), utc(2026, 8, 3), False)
    strict = replace(strict, sources={})
    with pytest.raises(MixedProvenanceError):
        dress_one(config, scores_dir, context=strict)
    strict_recalibrator = QuantileRecalibrator(
        scores_dir, "hourly", config, "cqr", strict
    )
    with pytest.raises(MixedProvenanceError):
        strict_recalibrator._method_scores(*args)


def test_fails_closed_only_for_managed_or_replayed_contexts():
    base = PoolContext("ds1", None, pl.DataFrame(), utc(2026, 8, 3), False)
    faults = (MixedProvenanceError("m"), CalibrationIntegrityError("c"))
    for fault in faults:
        assert not fails_closed(None, fault)
        assert not fails_closed(base, fault)
        assert fails_closed(replace(base, sources={}), fault)
        assert fails_closed(replace(base, frozen={}), fault)
    assert not fails_closed(replace(base, sources={}), ValueError("ordinary"))


@pytest.mark.parametrize("exc_type", [MixedProvenanceError, CalibrationIntegrityError])
def test_apply_calibration_honors_fails_closed_contract(monkeypatch, exc_type):
    import grounded_weather_forecast.serve.predict as predict_module

    base = PoolContext("ds1", None, pl.DataFrame(), utc(2026, 8, 3), False)
    chosen = [Selection("equal_weight", "approved", "r1", TruthSemantics.INSTANTANEOUS)]
    point = np.array([15.0], dtype=np.float64)

    class _Stub:
        def __init__(self, context: PoolContext | None) -> None:
            self.context = context

    monkeypatch.setattr(
        predict_module,
        "dress_variable",
        Mock(side_effect=exc_type("dress fault")),
    )
    monkeypatch.setattr(
        predict_module,
        "recalibrate_variable",
        Mock(side_effect=exc_type("recal fault")),
    )
    # Ordinary contexts (None or plain PoolContext) fall back cleanly.
    for ordinary in (None, base):
        assert (
            predict_module._apply_calibration(
                _Stub(ordinary),  # type: ignore[arg-type]
                _Stub(ordinary),  # type: ignore[arg-type]
                HUMIDITY,
                TruthSemantics.INSTANTANEOUS,
                chosen,
                ["1-3h"],
                point,
                [{}],
                (True,),
            )
            is None
        )
    # Managed/replayed contexts (sources or frozen) fail closed for both stages.
    for strict in (replace(base, sources={}), replace(base, frozen={})):
        with pytest.raises(exc_type, match="dress fault"):
            predict_module._apply_calibration(
                _Stub(strict),  # type: ignore[arg-type]
                None,
                HUMIDITY,
                TruthSemantics.INSTANTANEOUS,
                chosen,
                ["1-3h"],
                point,
                [{}],
                (True,),
            )
        with pytest.raises(exc_type, match="recal fault"):
            predict_module._apply_calibration(
                None,
                _Stub(strict),  # type: ignore[arg-type]
                HUMIDITY,
                TruthSemantics.INSTANTANEOUS,
                chosen,
                ["1-3h"],
                point,
                [{}],
                (True,),
            )
