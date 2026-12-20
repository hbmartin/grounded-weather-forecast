import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from serve.test_predict import NOW, build_fixture, scoreable_rain_training

from grounded_weather_forecast.backtest.score_receipt import (
    PUBLICATION_KEY,
    receipt_path,
)
from grounded_weather_forecast.backtest.scores import SCORES_SCHEMA
from grounded_weather_forecast.contracts import (
    MixedProvenanceError,
    TruthSemantics,
)
from grounded_weather_forecast.evaluation import (
    code_identity,
    config_fingerprint,
    dataset_fingerprint,
)
from grounded_weather_forecast.journal import Fact, Journal, JournalError
from grounded_weather_forecast.lab_catalog import Artifact
from grounded_weather_forecast.policy_inputs import (
    PreparedPolicy,
    freeze_calibration,
    issue_current,
    prepare_current,
)
from grounded_weather_forecast.serve import predict as engine
from grounded_weather_forecast.serve.dataset_snapshot import load_live_snapshot
from grounded_weather_forecast.serve.score_pool import (
    CalibrationIntegrityError,
    FrozenPool,
    PoolKey,
)
from grounded_weather_forecast.serve.selection import Selection


def test_frozen_policy_is_causal_and_side_effect_free(tmp_path, monkeypatch):
    config = build_fixture(tmp_path)
    dataset = load_live_snapshot(config)
    instant = TruthSemantics.INSTANTANEOUS
    inputs = engine.ReplayInputs(
        engine.build_snapshot(config, NOW),
        dataset,
        {},
        instant,
        NOW,
        NOW,
        {},
        "missing",
    )
    expected = engine.predict(
        config, {}, now=NOW, force_method="equal_weight", dataset_snapshot=dataset
    )
    forbidden = Mock(
        side_effect=AssertionError("production effect during policy replay")
    )
    for name in (
        "load_archived_forecast",
        "snapshot_observability",
        "_stateful_blender",
        "build_snapshot",
        "no_evidence_reason",
    ):
        monkeypatch.setattr(engine, name, forbidden)
    monkeypatch.setattr(pl, "read_parquet", forbidden)
    actual = engine.replay_policy(config, inputs, force_method="equal_weight")
    assert actual.to_json() == expected.to_json()
    assert actual.hourly and actual.daily and actual.minutely
    assert engine.replay_policy(config, inputs).status == "degraded"
    forbidden.assert_not_called()
    with pytest.raises(ValueError, match="future"):
        engine.replay_policy(
            config, replace(inputs, policy_available=NOW + timedelta(microseconds=1))
        )
    with pytest.raises(ValueError, match="provider"):
        engine.replay_policy(
            config,
            replace(
                inputs,
                snapshot=replace(
                    inputs.snapshot,
                    hourly=inputs.snapshot.hourly.with_columns(
                        pl.lit(NOW + timedelta(minutes=2)).alias("completed_at")
                    ),
                ),
            ),
        )


def test_managed_inputs_ignore_unactivated_releases(tmp_path, monkeypatch):
    config = build_fixture(tmp_path)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    from grounded_weather_forecast.serve import selection

    forbidden = Mock(side_effect=AssertionError("legacy approval read"))
    monkeypatch.setattr(selection, "read_approval_snapshot", forbidden)
    monkeypatch.setattr("grounded_weather_forecast.policy_inputs._freeze", forbidden)
    prepared = prepare_current(config, runtime, NOW, "auto")
    assert prepared.activation == 0 and not prepared.inputs.selections
    assert prepared.evidence()["dataset"] == prepared.inputs.training.fingerprint
    forbidden.assert_not_called()
    frame = pl.DataFrame({"method_id": ["equal_weight"]})
    key = ("hourly", "temp_c", "inst", frozenset(["equal_weight"]), ("method_id",))
    future = FrozenPool(
        prepared.inputs.training.fingerprint, NOW + timedelta(seconds=1), frame
    )
    with pytest.raises(ValueError, match="calibration"):
        engine.replay_policy(config, replace(prepared.inputs, pools={key: future}))
    pool = FrozenPool(prepared.inputs.training.fingerprint, NOW, frame)
    frame[0, 0] = "changed"
    with pytest.raises(ValueError, match="calibration"):
        engine.replay_policy(config, replace(prepared.inputs, pools={key: pool}))


def _promoted_inputs(config, method):
    from serve.test_predict import scoreable_rain_training
    from grounded_weather_forecast.serve.selection import Selection

    return engine.ReplayInputs(
        engine.build_snapshot(config, NOW),
        replace(load_live_snapshot(config), hourly=scoreable_rain_training()),
        {
            ("hourly", "temp_c", "0-1h"): Selection(
                method,
                "promoted",
                release_id="retained",
                truth_semantics="inst",
            )
        },
        TruthSemantics.INSTANTANEOUS,
        NOW,
        NOW,
        {},
        "no approval",
    )


@pytest.mark.parametrize("method", ["ewa", "boa"])
def test_managed_fit_maintains_experts_and_observability_without_replay_writes(
    tmp_path, monkeypatch, method
):
    from grounded_weather_forecast.blenders.experts import OnlineExperts

    config = build_fixture(tmp_path)
    inputs = _promoted_inputs(config, method)
    expected = engine.replay_policy(config, inputs)
    assert expected.status == "ready" and any(
        point.methods.get("temp_c") == method for point in expected.hourly
    )
    assert not (config.artifacts_dir / "state").exists()
    assert not (config.artifacts_dir / "observability").exists()
    assert engine.issue_policy(config, inputs).to_json() == expected.to_json()
    assert list((config.artifacts_dir / "state").rglob("*.json"))
    assert list((config.artifacts_dir / "observability").rglob("*.json"))
    spy = Mock(wraps=OnlineExperts.from_state)
    monkeypatch.setattr(OnlineExperts, "from_state", spy)
    assert engine.issue_policy(config, inputs).to_json() == expected.to_json()
    spy.assert_called_once()
    monkeypatch.setattr(
        engine, "snapshot_observability", Mock(side_effect=AssertionError)
    )
    assert engine.replay_policy(config, inputs).to_json() == expected.to_json()
    spy.assert_called_once()


def test_degraded_policy_reports_actual_fit_outcome_without_a_score_scan(
    tmp_path, monkeypatch
):
    from grounded_weather_forecast.serve import selection

    config = build_fixture(tmp_path)
    inputs = _promoted_inputs(config, "equal_weight")
    forbidden = Mock(side_effect=AssertionError("legacy scores"))
    monkeypatch.setattr(selection, "_live_identity_sets", forbidden)
    assert (
        engine.replay_policy(config, replace(inputs, selections={})).status_reason
        == "no approval"
    )
    missing = replace(inputs, training=replace(inputs.training, hourly=pl.DataFrame()))
    degraded = engine.replay_policy(config, missing)
    assert degraded.status == "degraded"
    assert "could not be fitted" in degraded.status_reason
    assert "hourly.temp_c" in degraded.status_reason
    unusable = replace(
        inputs,
        selections={
            ("hourly", "temp_c", "unused"): next(iter(inputs.selections.values()))
        },
    )
    assert "no finite" in engine.replay_policy(config, unusable).status_reason
    forbidden.assert_not_called()


def _activation(
    runtime,
    config,
    sequence,
    at,
    visible,
    *,
    compatible=True,
    receipt_time=None,
    delayed=False,
):
    import json
    from grounded_weather_forecast.journal import Fact
    from grounded_weather_forecast.evaluation import (
        code_identity,
        config_fingerprint,
        dataset_fingerprint,
    )

    identity = str(sequence) * 64
    release = {
        "release_id": f"release{sequence}",
        "approval_required": True,
        "promoted_at": visible.isoformat(),
        "config_fingerprint": config_fingerprint(config) if compatible else "old",
        "dataset_fingerprint": dataset_fingerprint(config),
        "code_version": code_identity(),
        "selections": {
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
    }
    (runtime.path.parent / "calibration" / identity).mkdir(parents=True)
    receipt = Fact.json("calibration/" + identity, "calibration", "installed", {})
    if not delayed:
        runtime.commit([receipt], at=receipt_time or at)
    data = {
        "origin": "lab",
        "sequence": sequence,
        "approval": f"{sequence:020d}-release{sequence}",
        "approved_at": visible.isoformat(),
        "visible_at": visible.isoformat(),
        "release": json.dumps(release),
    }
    event = runtime.commit(
        [Fact.json("activation/" + identity, "activations", "activated", data)], at=at
    )[0]
    if delayed:
        runtime.commit([receipt], at=receipt_time or at)
    return event


@pytest.mark.parametrize("newer", ["later", "incompatible"])
def test_record_visible_activation_separately_from_guard(tmp_path, newer):
    config = build_fixture(tmp_path)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    first = _activation(runtime, config, 1, NOW, NOW)
    later = NOW + timedelta(seconds=30) if newer == "later" else NOW
    second = _activation(runtime, config, 2, later, later, compatible=newer == "later")
    policy = prepare_current(config, runtime, NOW, "inst")
    assert policy.activation == first.seq
    assert policy.activation_head == second.seq
    assert policy.evidence()["release_activations"] == {"release1": first.seq}
    assert policy.inputs.policy_available == NOW


def test_lab_visibility_does_not_backdate_runtime_receipt(tmp_path):
    config = build_fixture(tmp_path)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    received = NOW + timedelta(minutes=15)
    activation = _activation(runtime, config, 1, received, NOW)
    before = prepare_current(config, runtime, NOW + timedelta(minutes=5), "inst")
    assert before.activation == 0 and before.activation_head == activation.seq
    assert not before.inputs.selections and not before.inputs.pools
    after = prepare_current(config, runtime, received, "inst")
    assert after.activation == activation.seq and after.inputs.selections
    assert after.inputs.policy_available == received


@pytest.mark.parametrize("delayed", [False, True])
def test_activation_cannot_borrow_future_calibration(tmp_path, delayed):
    from grounded_weather_forecast.journal import JournalError

    config = build_fixture(tmp_path)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    _activation(
        runtime,
        config,
        1,
        NOW,
        NOW,
        receipt_time=NOW if delayed else NOW + timedelta(seconds=1),
        delayed=delayed,
    )
    with pytest.raises(JournalError, match="unavailable at issue"):
        prepare_current(config, runtime, NOW, "inst")


_EMOS_LEVELS = tuple(round(0.05 * i, 2) for i in range(1, 20))
_EMOS_OFFSETS = tuple(-2.0 + 4.0 * i / 18.0 for i in range(19))


def _rich_training_dataset(config, *, days=25):
    """LiveDatasetSnapshot with sufficient hourly and daily rows for fitting and calibration."""
    hourly_parts = []
    for day in range(1, days + 1):
        shift = (day % 7) - 3.0
        base = scoreable_rain_training(daily=False, wet_days=2)
        shifted_valid = [
            NOW - timedelta(days=day, hours=2 + i) for i in range(base.height)
        ]
        base = base.with_columns(
            pl.Series("valid_time", shifted_valid),
            pl.Series("issue_time", [t - timedelta(hours=1) for t in shifted_valid]),
            pl.lit(15.0 + shift).alias("t__temp_c__inst"),
            pl.lit(15.0 + shift).alias("t__temp_c__mean"),
            pl.lit(16.0 + shift).alias("fx__nws__temp_c"),
            pl.lit(14.5 + shift).alias("fx__open_meteo__temp_c"),
        )
        hourly_parts.append(base)
    hourly = pl.concat(hourly_parts)
    daily = scoreable_rain_training(daily=True, wet_days=2).with_columns(
        pl.lit(22.0).alias("t__temp_max_c"),
        pl.lit(21.0).alias("fxd__nws__temp_max_c"),
        pl.lit(23.0).alias("fxd__open_meteo__temp_max_c"),
    )
    return replace(load_live_snapshot(config), hourly=hourly, daily=daily)


def _write_calibration_scores(
    cal_dir,
    config,
    *,
    product,
    variable,
    method_id,
    bucket,
    dataset_fp,
    evaluation_id,
    published_at,
    n=60,
    with_quantiles=False,
    mixed_source_kind=False,
):
    cal_dir.mkdir(parents=True, exist_ok=True)
    created = published_at - timedelta(minutes=5)
    valid_base = NOW - timedelta(days=5 if product == "daily" else 2)
    y_true = np.linspace(12.0, 24.0, n)
    y_pred = y_true - 1.5
    source_kinds = ["live"] * n
    if mixed_source_kind:
        source_kinds[-1] = "synthetic"
    levels_json = json.dumps(list(_EMOS_LEVELS)) if with_quantiles else "[]"
    quantiles_col = (
        [json.dumps([float(p + z) for z in _EMOS_OFFSETS]) for p in y_pred]
        if with_quantiles
        else [None] * n
    )
    frame = pl.DataFrame(
        {
            "method_id": [method_id] * n,
            "variable": [variable] * n,
            "product": [product] * n,
            "source_kind": source_kinds,
            "evaluation_id": [evaluation_id] * n,
            "evaluation_created_at": [created] * n,
            "dataset_fingerprint": [dataset_fp] * n,
            "source_set_json": ['["nws","open_meteo"]'] * n,
            "feature_set_json": ["[]"] * n,
            "semantics": ["inst"] * n,
            "code_version": [code_identity()] * n,
            "config_fingerprint": [config_fingerprint(config)] * n,
            "window": ["expanding"] * n,
            "fold_origin": [valid_base - timedelta(days=2)] * n,
            "issue_time": [valid_base - timedelta(hours=1)] * n,
            "valid_time": [valid_base] * n,
            "lead_hours": [0.5] * n,
            "lead_bucket": [bucket] * n,
            "y_pred": y_pred,
            "y_true": y_true,
            "quantile_levels_json": [levels_json] * n,
            "quantiles_json": quantiles_col,
            "prediction_overflow": [False] * n,
        }
    ).cast(SCORES_SCHEMA)
    token = f"tok-{evaluation_id}"
    parquet = cal_dir / f"scores_{product}_live_{evaluation_id}.parquet"
    frame.write_parquet(parquet, metadata={PUBLICATION_KEY: token})
    receipt_path(parquet).write_text(
        json.dumps(
            {
                "version": 1,
                "token": token,
                "truth": {},
                "published_at": published_at.isoformat(),
                "evaluation_id": evaluation_id,
                "product": product,
            }
        )
    )
    return parquet


def _activate_with_calibration(
    runtime,
    config,
    sequence,
    at,
    visible,
    *,
    selections,
    populate_cal=None,
    compatible=True,
    code_ver=None,
    receipt_time=None,
):
    identity = f"{sequence:x}" * 64
    cal_dir = runtime.path.parent / "calibration" / identity
    cal_dir.mkdir(parents=True, exist_ok=True)
    if populate_cal is not None:
        populate_cal(cal_dir)
    digests = {p.name: Artifact.read(p).sha256 for p in cal_dir.iterdir()}
    runtime.commit(
        [Fact.json("calibration/" + identity, "calibration", "installed", digests)],
        at=receipt_time or at,
    )
    release_code = code_ver or code_identity()
    release = {
        "release_id": f"release{sequence}",
        "approval_required": True,
        "promoted_at": visible.isoformat(),
        "config_fingerprint": config_fingerprint(config) if compatible else "old-cfg",
        "dataset_fingerprint": dataset_fingerprint(config),
        "code_version": release_code,
        "selections": selections,
    }
    data = {
        "origin": "lab",
        "sequence": sequence,
        "approval": f"{sequence:020d}-release{sequence}",
        "approved_at": visible.isoformat(),
        "visible_at": visible.isoformat(),
        "release": json.dumps(release),
    }
    event = runtime.commit(
        [Fact.json("activation/" + identity, "activations", "activated", data)], at=at
    )[0]
    return event, cal_dir


class _LazyCorruptPools(Mapping[PoolKey, FrozenPool]):
    """Empty when iterated (bypassing _validate_policy_pools), returns corrupt pool on lookup."""

    def __init__(self, target_key: PoolKey, pool: FrozenPool) -> None:
        self._target_key = target_key
        self._pool = pool

    def __getitem__(self, key: PoolKey) -> FrozenPool:
        if key == self._target_key:
            return self._pool
        raise KeyError(key)

    def __iter__(self) -> Iterator[PoolKey]:
        return iter(())

    def __len__(self) -> int:
        return 0


def test_end_to_end_calibration_freezing_dressing_and_recalibration(
    tmp_path, monkeypatch
):
    # Dressing path: equal_weight (point-only) gets dressed bands via frozen pool.
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    published = NOW - timedelta(hours=1)
    _, cal_dir = _activate_with_calibration(
        runtime,
        config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-dress",
            published_at=published,
        ),
    )

    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    assert prepared.inputs.pools
    assert any(k[0] == "hourly" and k[1] == "temp_c" for k in prepared.inputs.pools)
    evidence = prepared.evidence()
    assert evidence["calibration"]
    assert evidence["calibration"][0]["evaluations"] == ("eval-dress",)

    # Replaying uses ONLY frozen pools (zero parquet scans) and produces dressed bands.
    forbidden = Mock(side_effect=AssertionError("unexpected disk score scan"))
    monkeypatch.setattr(pl, "scan_parquet", forbidden)
    replayed = engine.replay_policy(config, prepared.inputs)
    forbidden.assert_not_called()
    assert replayed.status == "ready"
    dressed_points = [
        p
        for p in replayed.hourly
        if p.quantiles_source.get("temp_c") == "dressed_bucket"
    ]
    assert dressed_points
    assert dressed_points[0].quantiles["temp_c"]

    # Direct freeze_calibration helper exercises the standalone path too.
    monkeypatch.undo()
    direct = freeze_calibration(
        config,
        replace(prepared.inputs, pools={}),
        scores=cal_dir,
        activation=prepared.activation,
        installed_at=NOW,
    )
    assert direct.inputs.pools.keys() == prepared.inputs.pools.keys()

    # Recalibration path: EMOS emits native quantiles and CQR recalibrates via frozen pool.
    cqr_dir = tmp_path / "cqr"
    cqr_dir.mkdir()
    cqr_config = build_fixture(
        cqr_dir, extra_toml='[predict.quantile_recalibration]\nhourly = "cqr"\n'
    )
    cqr_dataset = _rich_training_dataset(cqr_config)
    cqr_runtime = Journal.create(cqr_dir / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        cqr_runtime,
        cqr_config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "emos",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            cqr_config,
            product="hourly",
            variable="temp_c",
            method_id="emos",
            bucket="0-1h",
            dataset_fp=cqr_dataset.fingerprint,
            evaluation_id="eval-cqr",
            published_at=published,
            n=60,
            with_quantiles=True,
        ),
    )
    cqr_prepared = prepare_current(
        cqr_config, cqr_runtime, NOW, "inst", dataset=cqr_dataset
    )
    assert any("quantiles_json" in key[4] for key in cqr_prepared.inputs.pools)
    cqr_forecast = engine.replay_policy(cqr_config, cqr_prepared.inputs)
    assert any(
        p.quantiles_source.get("temp_c") == "recalibrated_cqr_bucket"
        for p in cqr_forecast.hourly
    )


def test_all_incompatible_activations_yield_zero_and_never_leak_calibration(
    tmp_path, monkeypatch
):
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    sel = {
        "hourly.temp_c.0-1h": {
            "method_id": "equal_weight",
            "reason": "approved",
            "truth_semantics": "inst",
            "code_version": code_identity(),
        }
    }
    # Activation 1: wrong config_fingerprint with real calibration scores.
    _, cal1 = _activate_with_calibration(
        runtime,
        config,
        1,
        NOW - timedelta(minutes=2),
        NOW - timedelta(minutes=2),
        selections=sel,
        compatible=False,
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-incompat-cfg",
            published_at=NOW - timedelta(hours=1),
        ),
    )
    # Activation 2: wrong code_version whose calibration directory is even tampered with.
    act2, cal2 = _activate_with_calibration(
        runtime,
        config,
        2,
        NOW - timedelta(minutes=1),
        NOW - timedelta(minutes=1),
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": "stale-code",
            }
        },
        code_ver="stale-code",
    )
    (cal2 / "rogue.txt").write_text("tampered")
    assert list(cal1.iterdir())

    forbidden_freeze = Mock(
        side_effect=AssertionError("leaked incompatible calibration")
    )
    monkeypatch.setattr(
        "grounded_weather_forecast.policy_inputs._freeze", forbidden_freeze
    )
    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    forbidden_freeze.assert_not_called()
    assert prepared.activation == 0
    assert prepared.activation_head == act2.seq
    assert prepared.release_activations == ()
    assert not prepared.inputs.selections
    assert not prepared.inputs.pools
    assert prepared.inputs.policy_available == NOW


def test_runtime_installed_at_bounds_frozen_pool_available_at(tmp_path):
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    score_published = NOW - timedelta(hours=2)
    installed_at = NOW - timedelta(minutes=10)
    activated_at = NOW - timedelta(minutes=5)
    _activate_with_calibration(
        runtime,
        config,
        1,
        activated_at,
        NOW - timedelta(hours=1),
        receipt_time=installed_at,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-h2",
            published_at=score_published,
        ),
    )
    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    assert prepared.inputs.pools
    for pool in prepared.inputs.pools.values():
        assert pool.available_at == installed_at
        assert pool.available_at > score_published

    # Never back-date causal availability before Runtime installation:
    # replaying at an issue time between score_published and installed_at must fail.
    early = NOW - timedelta(minutes=15)
    early_inputs = replace(
        prepared.inputs,
        snapshot=replace(
            prepared.inputs.snapshot, issue_time=early, observation_at=early
        ),
        policy_available=early,
        inputs_available=early,
    )
    with pytest.raises(CalibrationIntegrityError, match="calibration"):
        engine.replay_policy(config, early_inputs)


def test_multi_release_choices_verify_and_search_both_calibration_directories(tmp_path):
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    published = NOW - timedelta(hours=1)
    # Release 1 owns hourly.temp_c and carries ONLY hourly calibration scores.
    act1, cal1 = _activate_with_calibration(
        runtime,
        config,
        1,
        NOW - timedelta(minutes=2),
        NOW - timedelta(minutes=2),
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-r1-hourly",
            published_at=published,
        ),
    )
    # Release 2 owns daily.temp_max_c and carries ONLY daily calibration scores.
    act2, cal2 = _activate_with_calibration(
        runtime,
        config,
        2,
        NOW - timedelta(minutes=1),
        NOW - timedelta(minutes=1),
        selections={
            "daily.temp_max_c.D1": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="daily",
            variable="temp_max_c",
            method_id="equal_weight",
            bucket="D1",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-r2-daily",
            published_at=published,
        ),
    )

    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    assert prepared.activation == act2.seq
    assert prepared.release_activations == (
        ("release1", act1.seq),
        ("release2", act2.seq),
    )
    products_frozen = {key[0] for key in prepared.inputs.pools}
    assert products_frozen == {"hourly", "daily"}
    replayed = engine.replay_policy(config, prepared.inputs)
    assert any(
        p.quantiles_source.get("temp_c") == "dressed_bucket" for p in replayed.hourly
    )
    assert any(
        p.quantiles_source.get("temp_max_c") == "dressed_bucket" for p in replayed.daily
    )

    # Tampering with EITHER release's calibration directory fails verification.
    for cal_dir in (cal1, cal2):
        rogue = cal_dir / "tampered.bin"
        rogue.write_bytes(b"bad")
        try:
            with pytest.raises(JournalError, match="unavailable at issue"):
                prepare_current(config, runtime, NOW, "inst", dataset=dataset)
        finally:
            rogue.unlink()


def test_mixed_provenance_propagates_and_synthetic_snapshots_rejected(tmp_path):
    # 1. MixedProvenanceError propagates through dressing (NOT swallowed).
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        runtime,
        config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-mixed-dress",
            published_at=NOW - timedelta(hours=1),
            mixed_source_kind=True,
        ),
    )
    with pytest.raises(MixedProvenanceError, match="mixes source kinds"):
        prepare_current(config, runtime, NOW, "inst", dataset=dataset)

    # 2. MixedProvenanceError propagates through recalibration (NOT swallowed).
    cqr_dir = tmp_path / "cqr-mixed"
    cqr_dir.mkdir()
    cqr_config = build_fixture(
        cqr_dir, extra_toml='[predict.quantile_recalibration]\nhourly = "cqr"\n'
    )
    cqr_dataset = _rich_training_dataset(cqr_config)
    cqr_runtime = Journal.create(cqr_dir / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        cqr_runtime,
        cqr_config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "emos",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            cqr_config,
            product="hourly",
            variable="temp_c",
            method_id="emos",
            bucket="0-1h",
            dataset_fp=cqr_dataset.fingerprint,
            evaluation_id="eval-mixed-cqr",
            published_at=NOW - timedelta(hours=1),
            with_quantiles=True,
            mixed_source_kind=True,
        ),
    )
    with pytest.raises(MixedProvenanceError, match="mixes source kinds"):
        prepare_current(cqr_config, cqr_runtime, NOW, "inst", dataset=cqr_dataset)

    # 3. Synthetic or mixed snapshot/training rows are rejected in _run_policy / replay_policy.
    base_inputs = engine.ReplayInputs(
        engine.build_snapshot(config, NOW),
        dataset,
        {},
        TruthSemantics.INSTANTANEOUS,
        NOW,
        NOW,
        {},
        "missing",
    )
    with pytest.raises(ValueError, match="live inputs"):
        engine.replay_policy(
            config,
            replace(
                base_inputs,
                snapshot=replace(
                    base_inputs.snapshot,
                    hourly=base_inputs.snapshot.hourly.with_columns(
                        pl.lit("synthetic").alias("source_kind")
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="live inputs"):
        engine.replay_policy(
            config,
            replace(
                base_inputs,
                snapshot=replace(
                    base_inputs.snapshot,
                    daily=base_inputs.snapshot.daily.with_columns(
                        pl.lit("synthetic").alias("source_kind")
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="live inputs"):
        engine.replay_policy(
            config,
            replace(
                base_inputs,
                snapshot=replace(
                    base_inputs.snapshot,
                    minutely=base_inputs.snapshot.minutely.with_columns(
                        pl.lit("synthetic").alias("source_kind")
                    ),
                ),
            ),
        )
    mixed_hourly = pl.concat(
        [
            base_inputs.snapshot.hourly.head(1),
            base_inputs.snapshot.hourly.tail(1).with_columns(
                pl.lit("synthetic").alias("source_kind")
            ),
        ]
    )
    with pytest.raises(MixedProvenanceError, match="mixes source kinds"):
        engine.replay_policy(
            config,
            replace(
                base_inputs,
                snapshot=replace(base_inputs.snapshot, hourly=mixed_hourly),
            ),
        )


def test_corrupted_frozen_pool_signature_propagates_calibration_integrity_error(
    tmp_path,
):
    # Dressing path: corrupted FrozenPool.signature raises CalibrationIntegrityError
    # both at _validate_policy_pools and inside ResidualDresser -> _frozen_pool.
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        runtime,
        config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-sig-dress",
            published_at=NOW - timedelta(hours=1),
        ),
    )
    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    pool_key, valid_pool = next(iter(prepared.inputs.pools.items()))
    corrupt_pool = replace(valid_pool, signature=(frozenset({"tampered_source"}), ()))

    # 1. Direct dict triggers _validate_policy_pools -> CalibrationIntegrityError.
    with pytest.raises(CalibrationIntegrityError, match="calibration"):
        engine.replay_policy(
            config, replace(prepared.inputs, pools={pool_key: corrupt_pool})
        )

    # 2. Lazy mapping reaches _frozen_pool inside ResidualDresser -> propagates out of _apply_calibration.
    with pytest.raises(
        CalibrationIntegrityError, match="incompatible frozen calibration"
    ):
        engine.replay_policy(
            config,
            replace(prepared.inputs, pools=_LazyCorruptPools(pool_key, corrupt_pool)),
        )

    # 3. Recalibration path: corrupted signature propagates out of QuantileRecalibrator -> _apply_calibration.
    cqr_dir = tmp_path / "cqr-sig"
    cqr_dir.mkdir()
    cqr_config = build_fixture(
        cqr_dir, extra_toml='[predict.quantile_recalibration]\nhourly = "cqr"\n'
    )
    cqr_dataset = _rich_training_dataset(cqr_config)
    cqr_runtime = Journal.create(cqr_dir / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        cqr_runtime,
        cqr_config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "emos",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            cqr_config,
            product="hourly",
            variable="temp_c",
            method_id="emos",
            bucket="0-1h",
            dataset_fp=cqr_dataset.fingerprint,
            evaluation_id="eval-sig-cqr",
            published_at=NOW - timedelta(hours=1),
            with_quantiles=True,
        ),
    )
    cqr_prepared = prepare_current(
        cqr_config, cqr_runtime, NOW, "inst", dataset=cqr_dataset
    )
    cqr_key, cqr_pool = next(
        (k, p) for k, p in cqr_prepared.inputs.pools.items() if "quantiles_json" in k[4]
    )
    corrupt_cqr = replace(cqr_pool, signature=(frozenset({"tampered_source"}), ()))
    with pytest.raises(
        CalibrationIntegrityError, match="incompatible frozen calibration"
    ):
        engine.replay_policy(
            cqr_config,
            replace(cqr_prepared.inputs, pools=_LazyCorruptPools(cqr_key, corrupt_cqr)),
        )


def test_negative_ages_naive_training_cutoff_and_evidence_semantics(tmp_path):
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    snapshot = engine.build_snapshot(config, NOW)
    base_inputs = engine.ReplayInputs(
        snapshot,
        dataset,
        {},
        TruthSemantics.INSTANTANEOUS,
        NOW,
        NOW,
        {},
        "missing",
    )

    # Negative age__* and *__age_min columns are rejected by _validate_snapshot_clocks.
    for col in ("age__nws", "nbr__ksbd__age_min"):
        bad_hourly = snapshot.hourly.with_columns(pl.lit(-0.5).alias(col))
        with pytest.raises(ValueError, match="unavailable provider data at issue"):
            engine.replay_policy(
                config,
                replace(base_inputs, snapshot=replace(snapshot, hourly=bad_hourly)),
            )

    # Naive training_cutoff is rejected, as is future training_cutoff.
    naive_sel = Selection(
        "equal_weight",
        "approved",
        release_id="r1",
        truth_semantics="inst",
        training_cutoff=NOW.replace(tzinfo=None),
    )
    with pytest.raises(ValueError, match="future or naive policy inputs"):
        engine.replay_policy(
            config,
            replace(base_inputs, selections={("hourly", "temp_c", "0-1h"): naive_sel}),
        )
    future_sel = replace(naive_sel, training_cutoff=NOW + timedelta(seconds=1))
    with pytest.raises(ValueError, match="training cutoff follows issuance"):
        engine.replay_policy(
            config,
            replace(base_inputs, selections={("hourly", "temp_c", "0-1h"): future_sel}),
        )

    # PreparedPolicy.evidence() records semantics for both single TruthSemantics and per-variable map.
    scalar_evidence = PreparedPolicy(base_inputs, (), 0, 0).evidence()
    assert scalar_evidence["semantics"] == "inst"

    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    mapped_policy = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    mapped_semantics = mapped_policy.evidence()["semantics"]
    assert isinstance(mapped_semantics, dict)
    assert mapped_semantics["temp_c"] == "inst"
    assert list(mapped_semantics) == sorted(mapped_semantics)


def test_issue_current_single_pass_parity_with_prepare_and_replay(
    tmp_path, monkeypatch
):
    config = build_fixture(tmp_path)
    dataset = _rich_training_dataset(config)
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")
    _activate_with_calibration(
        runtime,
        config,
        1,
        NOW,
        NOW,
        selections={
            "hourly.temp_c.0-1h": {
                "method_id": "equal_weight",
                "reason": "approved",
                "truth_semantics": "inst",
                "code_version": code_identity(),
            }
        },
        populate_cal=lambda d: _write_calibration_scores(
            d,
            config,
            product="hourly",
            variable="temp_c",
            method_id="equal_weight",
            bucket="0-1h",
            dataset_fp=dataset.fingerprint,
            evaluation_id="eval-h24",
            published_at=NOW - timedelta(hours=1),
        ),
    )

    fit_spy = Mock(wraps=engine._fit_methods)
    monkeypatch.setattr(engine, "_fit_methods", fit_spy)

    prepared = prepare_current(config, runtime, NOW, "inst", dataset=dataset)
    replayed = engine.replay_policy(config, prepared.inputs)
    two_pass_fits = fit_spy.call_count
    assert two_pass_fits > 0
    assert not (config.artifacts_dir / "observability").exists()

    fit_spy.reset_mock()
    issued, issued_policy = issue_current(config, runtime, NOW, "inst", dataset=dataset)
    one_pass_fits = fit_spy.call_count

    assert one_pass_fits > 0
    assert two_pass_fits == 2 * one_pass_fits
    assert issued.to_json() == replayed.to_json()
    assert issued_policy.evidence() == prepared.evidence()
    assert issued_policy.inputs.pools.keys() == prepared.inputs.pools.keys()
    assert any(
        p.quantiles_source.get("temp_c") == "dressed_bucket" for p in issued.hourly
    )
