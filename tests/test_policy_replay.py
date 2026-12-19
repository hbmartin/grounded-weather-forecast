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
