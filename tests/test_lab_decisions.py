import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from conftest import synthetic_hourly_matrix, write_config
from test_lab_catalog import lab

from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.cli import main
from grounded_weather_forecast import lab_catalog as catalog, lab_decisions
from grounded_weather_forecast.serve.selection import LiveEvidence
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.journal import ConflictError, JournalError
from grounded_weather_forecast.lab_decisions import (
    Election,
    advance,
    checkpoint,
    decide,
    record,
    render,
)
from grounded_weather_forecast.serve.approvals import ApprovalSnapshot

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def scores_fixture(tmp_path):
    config = write_config(
        tmp_path, extra_toml="[backtest]\ninitial_train_days=5\nstep_days=3\n"
    )
    request = BacktestRequest(
        variables=(hourly_variable("temp_c"),),
        methods=("equal_weight", "best_provider", "damped_grounded_equal_weight"),
    )
    scores = run_backtest(synthetic_hourly_matrix(days=12), request, config)
    return config, scores


def test_durable_advance_retries_and_detached_election(tmp_path, lab):
    config, scores = scores_fixture(tmp_path)
    event = advance(lab, config, scores, batch="one", expected=0, at=NOW)
    assert advance(lab, config, scores, batch="one", expected=0, at=NOW) == event
    with pytest.raises(ConflictError):
        advance(lab, config, scores, batch="two", expected=0, at=NOW)
    with pytest.raises(JournalError):
        advance(lab, config, scores.reverse(), batch="one", expected=0, at=NOW)
    with pytest.raises(JournalError):
        advance(
            lab,
            config,
            scores.with_columns(pl.lit("synthetic").alias("source_kind")),
            batch="test",
            expected=0,
            at=NOW,
        )
    state = checkpoint(config, event)
    slices = scores.partition_by(["product", "variable", "lead_bucket"], as_dict=True)
    inputs = Election(
        "test",
        slices,
        {},
        ApprovalSnapshot((), (), NOW, 0),
        {},
        {"hourly": state},
        pl.DataFrame(),
        pl.DataFrame(),
        frozenset(),
    )
    result = decide(config, inputs)
    assert result == decide(config, inputs)
    assert result.choices
    item = record(lab, result, evidence=event.seq, policy="current", cutoff=NOW)
    position = lab.position()
    assert render(item) == render(item) and "hourly" in render(item)
    assert checkpoint(config, event).entries == state.entries
    assert (
        lab.position() == position and not (config.artifacts_dir / "eprocess").exists()
    )


def registered_inputs(lab, tmp_path, *, retain=True):
    config, scores = scores_fixture(tmp_path)
    run = scores["evaluation_id"][0]
    dataset = scores["dataset_fingerprint"][0]
    matrices = {
        "hourly": synthetic_hourly_matrix(days=12),
        "daily": pl.DataFrame(schema={"forecast_date": pl.Date}),
    }
    files = {}
    members = {}
    for role, matrix in matrices.items():
        target = tmp_path / (role + ".parquet")
        matrix.write_parquet(target)
        item = catalog.Artifact.read(target)
        files[role + "_matrix"] = {"rows": matrix.height, "sha256_16": item.sha256[:16]}
        members[role + "_matrix"] = item
    manifest = {"fingerprint": dataset, "files": files}
    if retain:
        catalog.generation(lab, manifest, members)
    else:
        catalog.dataset(lab, manifest)
    path = tmp_path / "data.parquet"
    scores.write_parquet(path, metadata={"grounded_score_publication_token": "t"})
    receipt = path.with_suffix(".receipt.json")
    at = datetime.now(UTC) - timedelta(minutes=1)
    receipt.write_text(
        json.dumps(
            {
                "version": 1,
                "token": "t",
                "truth": {},
                "published_at": at.isoformat(),
                "evaluation_id": run,
                "product": "hourly",
            }
        )
    )
    catalog.Evaluation(
        run,
        dataset,
        "hourly",
        "live",
        {},
        catalog.Artifact.read(path),
        catalog.Artifact.read(receipt),
    ).register(lab)
    inputs = dict(
        matrices=matrices,
        live=LiveEvidence(pl.DataFrame(), pl.DataFrame()),
    )
    return config, run, at, inputs


def test_promote_catalog_then_report_without_side_effects(lab, tmp_path, capsys):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    with pytest.raises(JournalError, match="future"):
        lab_decisions.promote(
            lab, config, (run,), batch="x", cutoff=at - timedelta(seconds=1), **inputs
        )
    before = datetime.now(UTC)
    event = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    assert event.data()["approval"]
    assert before <= event.observed <= datetime.now(UTC)
    assert catalog.approvals(lab, at).records() == []
    assert catalog.approved_plan(lab, event.observed).approved_at == catalog.utc(
        event.observed
    )
    assert event.data()["inputs"]["cutoff"] == catalog.utc(at)
    assert event == lab_decisions.promote(
        lab, config, (run,), batch="x", cutoff=at, **inputs
    )
    with pytest.raises(JournalError, match="different evidence"):
        lab_decisions.promote(
            lab,
            config,
            (run,),
            batch="x",
            cutoff=at,
            matrices={"hourly": pl.DataFrame(), "daily": pl.DataFrame()},
            live=inputs["live"],
        )
    approval = lab.head("approvals")
    assert approval is not None
    follow = lab_decisions.promote(lab, config, (run,), batch="y", cutoff=at, **inputs)
    assert follow.seq > event.seq and not follow.data()["approval"]
    assert lab.head("approvals") == approval
    assert lab_decisions.replay_decision(lab, config, event.seq) == event
    assert lab_decisions.replay_decision(lab, config, follow.seq) == follow
    binding = tmp_path / "lab.json"
    binding.write_text(json.dumps(lab.binding("lab")))
    start = lab.position()
    reports = []
    for _ in range(2):
        assert main(["report", "--lab-journal", str(binding)]) == 0
        reports.append(capsys.readouterr().out)
    assert reports[0] == reports[1] and "hourly" in reports[0]
    assert lab.position() == start


def test_future_commit_requires_explicit_rehearsal_clock(lab, tmp_path):
    config, run, _, inputs = registered_inputs(lab, tmp_path)
    at = datetime.now(UTC) + timedelta(days=100)
    with pytest.raises(JournalError, match="future election"):
        lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    assert not lab.head("decisions")
    event = lab_decisions.promote(
        lab, config, (run,), batch="x", cutoff=at, simulated_at=at, **inputs
    )
    assert event.observed == at and event.data()["inputs"][
        "simulated_at"
    ] == catalog.utc(at)
    assert not catalog.approvals(lab, at).records()
    assert lab_decisions.replay_decision(lab, config, event.seq) == event


def test_election_requires_an_exact_retained_pair(lab, tmp_path):
    config, run, at, inputs = registered_inputs(lab, tmp_path, retain=False)
    with pytest.raises(JournalError, match="lacks a retained dataset"):
        lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    assert not lab.head("decisions")


def test_election_rejects_changed_inputs_before_any_approval(lab, tmp_path):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    matrices = inputs["matrices"]
    for changed in (
        matrices | {"hourly": matrices["hourly"].reverse()},
        matrices | {"minutely": pl.DataFrame()},
        {"hourly": matrices["hourly"]},
    ):
        with pytest.raises(JournalError, match="matrix|matrices"):
            lab_decisions.promote(
                lab,
                config,
                (run,),
                batch="x",
                cutoff=at,
                matrices=changed,
                live=inputs["live"],
            )
    assert not lab.head("approvals") and not lab.head("decisions")


def test_preflight_and_re_electing_current_release(lab, tmp_path, monkeypatch):
    config, run, at, inputs = registered_inputs(lab, tmp_path)

    def unavailable(release):
        assert run in release["evaluation_ids"]
        raise JournalError("missing calibration")

    position = lab.position()
    with pytest.raises(JournalError, match="missing calibration"):
        lab_decisions.promote(
            lab,
            config,
            (run,),
            batch="x",
            cutoff=at,
            validate_release=unavailable,
            **inputs,
        )
    assert lab.position() == position
    first = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    approval = lab.head("approvals")
    assert approval
    monkeypatch.setattr(
        lab_decisions.selection, "_approved_choices", lambda *args, **kwargs: {}
    )
    second = lab_decisions.promote(lab, config, (run,), batch="y", cutoff=at, **inputs)
    assert second.data()["choices"] == first.data()["choices"]
    assert second.data()["approval"] is None
    assert lab.head("approvals") == approval


@pytest.mark.parametrize("changed", ["code", "config"])
def test_advance_resets_incompatible_epoch_and_keeps_old_evidence(
    lab, tmp_path, changed
):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    scores = catalog.evaluation_scores(lab, run)
    state = checkpoint(config, None)
    old = {
        "config": state.config_fingerprint,
        "code": state.code_version,
        "resets": 2,
        "entries": {"old": {"t": 42}},
    }
    old[changed] = "incompatible"
    prior = lab.commit(
        [catalog.Fact.json("prior", "wealth/hourly", "checkpoint", old)]
    )[0]
    assert not checkpoint(config, prior).entries
    chosen = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    assert chosen.data()["approval"]
    event = advance(lab, config, scores, batch="new", expected=prior.seq, at=at)
    assert event.data()["resets"] == 3 and event.data()["prior"] == prior.seq
    assert "old" not in checkpoint(config, event).entries
    assert lab.at(prior.seq).data() == old
    assert event == advance(lab, config, scores, batch="new", expected=prior.seq, at=at)


def test_scoped_election_ignores_later_bets(lab, tmp_path, monkeypatch):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    config = replace(config, promotion=replace(config.promotion, rule="seq_mcs"))
    with pytest.raises(JournalError, match="scoped"):
        lab_decisions.promote(
            lab, config, (run,), batch="x", cutoff=at, scoped=False, **inputs
        )
    first = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    later = catalog.evaluation_scores(lab, run).with_columns(
        pl.lit("newer").alias("evaluation_id"),
        (pl.col("valid_time") + pl.duration(days=1)).alias("valid_time"),
    )
    candidate = later.filter(pl.col("method_id") == "equal_weight").with_columns(
        pl.lit("grounded_equal_weight").alias("method_id"),
        pl.col("y_true").alias("y_pred"),
    )
    later = pl.concat([later, candidate])
    event = advance(
        lab, config, later, batch="later", expected=0, at=at + timedelta(days=1)
    )
    assert event.data()["entries"]

    def unrelated_state(*args, **kwargs):
        pytest.fail("scoped elections must not load persistent wealth")

    monkeypatch.setattr(lab_decisions, "checkpoint", unrelated_state)
    second = lab_decisions.promote(lab, config, (run,), batch="y", cutoff=at, **inputs)
    assert first.data()["choices"] == second.data()["choices"]
    assert lab_decisions.replay_decision(lab, config, first.seq) == first
    assert lab.head("wealth/hourly") == event


def test_replay_formats_and_bounded_score_digest(lab, tmp_path, monkeypatch):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    event = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    scores = catalog.evaluation_scores(lab, run)
    original = lab_decisions._score_digest(scores)
    monkeypatch.setattr(lab_decisions, "_SCORE_CHUNK", 19)
    assert lab_decisions._score_digest(scores) == original
    update = advance(lab, config, scores, batch="x", expected=0, at=at)
    assert update.data()["polars"] == pl.__version__
    assert event.data()["inputs"]["polars"] == pl.__version__
    monkeypatch.setattr(pl, "__version__", "different")
    with pytest.raises(JournalError, match="original format"):
        lab_decisions.replay_decision(lab, config, event.seq)
    with pytest.raises(JournalError, match="original format"):
        advance(lab, config, scores, batch="x", expected=0, at=at)
