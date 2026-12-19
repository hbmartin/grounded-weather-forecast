import json
from datetime import UTC, datetime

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


def test_promote_catalog_then_report_without_side_effects(lab, tmp_path, capsys):
    config, scores = scores_fixture(tmp_path)
    run = scores["evaluation_id"][0]
    dataset = scores["dataset_fingerprint"][0]
    catalog.dataset(lab, {"fingerprint": dataset, "files": {"truth": "example"}})
    path = tmp_path / "data.parquet"
    scores.write_parquet(path, metadata={"grounded_score_publication_token": "t"})
    receipt = path.with_suffix(".receipt.json")
    at = datetime(2032, 1, 1, tzinfo=UTC)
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
        matrices={"hourly": synthetic_hourly_matrix(days=12), "daily": pl.DataFrame()},
        live=LiveEvidence(pl.DataFrame(), pl.DataFrame()),
    )
    with pytest.raises(JournalError, match="future"):
        lab_decisions.promote(lab, config, (run,), batch="x", cutoff=NOW, **inputs)
    event = lab_decisions.promote(lab, config, (run,), batch="x", cutoff=at, **inputs)
    assert event.data()["approval"]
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
    binding = tmp_path / "lab.json"
    binding.write_text(json.dumps(lab.binding("lab")))
    start = lab.position()
    reports = []
    for _ in range(2):
        assert main(["report", "--lab-journal", str(binding)]) == 0
        reports.append(capsys.readouterr().out)
    assert reports[0] == reports[1] and "hourly" in reports[0]
    assert lab.position() == start
