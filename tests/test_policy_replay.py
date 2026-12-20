from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import polars as pl
import pytest
from serve.test_predict import NOW, build_fixture

from grounded_weather_forecast.policy_inputs import prepare_current
from grounded_weather_forecast.journal import Journal
from grounded_weather_forecast.serve.score_pool import FrozenPool
from grounded_weather_forecast.contracts import TruthSemantics
from grounded_weather_forecast.serve import predict as engine
from grounded_weather_forecast.serve.dataset_snapshot import load_live_snapshot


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
