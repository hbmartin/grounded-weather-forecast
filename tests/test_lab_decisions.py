import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import polars as pl
import pytest
from conftest import synthetic_hourly_matrix, write_config
from test_lab_catalog import lab

from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.cli import main
from grounded_weather_forecast import lab_catalog as catalog, lab_decisions
from grounded_weather_forecast.serve.selection import LiveEvidence
from grounded_weather_forecast.config import config_fingerprint
from grounded_weather_forecast.contracts import hourly_variable
from grounded_weather_forecast.journal import ConflictError, Fact, Journal, JournalError
from grounded_weather_forecast.reports.eprocess import EProcessStore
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


def _register_extra_evaluation(lab, tmp_path, scores, *, name, at, product="hourly"):
    run = str(scores["evaluation_id"][0])
    dataset = str(scores["dataset_fingerprint"][0])
    path = tmp_path / f"{name}.parquet"
    scores.write_parquet(path, metadata={"grounded_score_publication_token": name})
    receipt = path.with_suffix(".receipt.json")
    receipt.write_text(
        json.dumps(
            {
                "version": 1,
                "token": name,
                "truth": {},
                "published_at": at.isoformat(),
                "evaluation_id": run,
                "product": product,
            }
        )
    )
    catalog.Evaluation(
        run,
        dataset,
        product,
        "live",
        {},
        catalog.Artifact.read(path),
        catalog.Artifact.read(receipt),
    ).register(lab)
    return run


def test_config_rollback_a_b_a_requires_fresh_approval_and_validates_current(
    lab, tmp_path
):
    config_a, run_a, at, inputs = registered_inputs(lab, tmp_path)
    scores_a = catalog.evaluation_scores(lab, run_a)

    # Promote config A -> managed approval seq 1.
    first_a = lab_decisions.promote(
        lab, config_a, (run_a,), batch="a1", cutoff=at, **inputs
    )
    approval_a1 = first_a.data()["approval"]
    assert approval_a1 is not None
    release_a_id = approval_a1.split("-", maxsplit=1)[1]

    # Unchanged re-election on config A validates the current release via read-only view.
    seen_releases = []

    def inspect_release(release):
        seen_releases.append(release)

    unchanged = lab_decisions.promote(
        lab,
        config_a,
        (run_a,),
        batch="a1-repeat",
        cutoff=at,
        validate_release=inspect_release,
        **inputs,
    )
    assert unchanged.data()["approval"] is None
    assert len(seen_releases) == 1
    assert isinstance(seen_releases[0], MappingProxyType)
    assert seen_releases[0]["release_id"] == release_a_id

    # Switch to config B (different config_fingerprint) and promote -> managed approval seq 2.
    config_b = replace(
        config_a,
        predict=replace(config_a.predict, minutely_tau_hours=4.0),
    )
    assert config_fingerprint(config_b) != config_fingerprint(config_a)
    scores_b = scores_a.with_columns(
        pl.lit("run-b").alias("evaluation_id"),
        pl.lit(config_fingerprint(config_b)).alias("config_fingerprint"),
    )
    run_b = _register_extra_evaluation(lab, tmp_path, scores_b, name="scores-b", at=at)
    promoted_b = lab_decisions.promote(
        lab, config_b, (run_b,), batch="b1", cutoff=at, **inputs
    )
    approval_b = promoted_b.data()["approval"]
    assert approval_b is not None
    release_b_id = approval_b.split("-", maxsplit=1)[1]
    assert release_b_id != release_a_id

    # Roll back config from B -> A: selections match A's carried choices, yet B is the
    # latest overall approval, so A MUST receive a fresh approval sequence (seq 3).
    rollback_a = lab_decisions.promote(
        lab, config_a, (run_a,), batch="a2-rollback", cutoff=at, **inputs
    )
    approval_a2 = rollback_a.data()["approval"]
    assert approval_a2 is not None
    assert approval_a2 != approval_a1
    assert approval_a2.startswith(f"{3:020d}-")
    records = catalog.approvals(lab, rollback_a.observed).records()
    assert records[0].sequence == 3
    assert records[0].release["config_fingerprint"] == config_fingerprint(config_a)
    assert rollback_a.data()["choices"] == first_a.data()["choices"]
    assert lab_decisions.replay_decision(lab, config_a, rollback_a.seq) == rollback_a


def test_unmanaged_legacy_release_is_adopted_into_managed_approval(lab, tmp_path):
    # First obtain a real release document produced by promote() in a scratch lab,
    # then import it into our target lab as an UNMANAGED legacy release (approval_required=False,
    # no approvals/*.json) to verify promote() still issues a managed approval.
    scratch_dir = tmp_path / "scratch-data"
    scratch_dir.mkdir()
    scratch = Journal.create(tmp_path / "scratch.sqlite", "lab", "test")
    config, run, at, inputs = registered_inputs(scratch, scratch_dir)
    # Build matching registered inputs in `lab` with the exact same dataset/run/scores.
    scores = catalog.evaluation_scores(scratch, run)
    dataset = str(scores["dataset_fingerprint"][0])
    matrices = inputs["matrices"]
    files = {}
    members = {}
    for role, matrix in matrices.items():
        target = tmp_path / f"lab-{role}.parquet"
        matrix.write_parquet(target)
        item = catalog.Artifact.read(target)
        files[role + "_matrix"] = {"rows": matrix.height, "sha256_16": item.sha256[:16]}
        members[role + "_matrix"] = item
    catalog.generation(lab, {"fingerprint": dataset, "files": files}, members)
    _register_extra_evaluation(lab, tmp_path, scores, name="lab-scores", at=at)

    promoted = lab_decisions.promote(
        scratch, config, (run,), batch="seed", cutoff=at, **inputs
    )
    seed_approval = promoted.data()["approval"]
    assert seed_approval is not None
    seed_release_id = seed_approval.split("-", maxsplit=1)[1]
    legacy_release = scratch.get("release/" + seed_release_id).data() | {
        "approval_required": False,
        "promoted_at": at.isoformat(),
    }

    legacy_dir = tmp_path / "legacy-releases"
    legacy_dir.mkdir()
    (legacy_dir / f"{seed_release_id}.json").write_text(json.dumps(legacy_release))
    catalog.import_approvals(lab, legacy_dir)

    # Confirm the legacy release is unmanaged: approved_plan refuses it.
    with pytest.raises(JournalError, match="no visible managed approval"):
        catalog.approved_plan(lab, at)

    # Promoting on the same run must create a managed approval even though the
    # unmanaged legacy release already carried the same selections.
    adopted = lab_decisions.promote(
        lab, config, (run,), batch="adopt", cutoff=at, **inputs
    )
    assert adopted.data()["approval"] is not None
    plan = catalog.approved_plan(lab, adopted.observed)
    assert plan.sequence == 1


def test_advance_rejects_policy_mismatch_invalid_inputs_and_sorts_quality_rows(
    tmp_path, lab
):
    config, scores = scores_fixture(tmp_path)
    event = advance(lab, config, scores, batch="h9", expected=0, at=NOW)

    # Changing promotion policy keeps config_fingerprint identical, yet retry MUST fail.
    different_promo = replace(config, promotion=replace(config.promotion, alpha=0.05))
    assert config_fingerprint(different_promo) == config_fingerprint(config)
    with pytest.raises(JournalError, match="different inputs"):
        advance(lab, different_promo, scores, batch="h9", expected=0, at=NOW)

    # Blank batch key rejected.
    with pytest.raises(JournalError, match="missing checkpoint batch"):
        advance(lab, config, scores, batch="   ", expected=event.seq, at=NOW)

    # Null / invalid product or evaluation_id, or missing required columns rejected.
    bad_frames = (
        scores.drop("evaluation_id"),
        scores.with_columns(pl.lit(None, dtype=pl.String).alias("product")),
        scores.with_columns(pl.lit(None, dtype=pl.String).alias("evaluation_id")),
        scores.with_columns(pl.lit("weekly").alias("product")),
        scores.with_columns(pl.lit("   ").alias("evaluation_id")),
    )
    for idx, bad in enumerate(bad_frames):
        with pytest.raises(JournalError, match="expected one current live evaluation"):
            advance(
                lab,
                config,
                bad,
                batch=f"bad-{idx}",
                expected=event.seq,
                at=NOW,
            )

    # Quality rows are deterministically sorted by _QUALITY_SORT_KEYS regardless of input order.
    quality = json.loads(event.data()["quality"])
    assert quality
    sort_keys = [
        tuple(row.get(k) for k in lab_decisions._QUALITY_SORT_KEYS if k in row)
        for row in quality
    ]
    assert sort_keys == sorted(sort_keys)

    lab_reversed = Journal.create(tmp_path / "lab-rev.sqlite", "lab", "test")
    rev_event = advance(
        lab_reversed, config, scores.reverse(), batch="h9", expected=0, at=NOW
    )
    rev_quality = json.loads(rev_event.data()["quality"])
    rev_sort_keys = [
        tuple(row.get(k) for k in lab_decisions._QUALITY_SORT_KEYS if k in row)
        for row in rev_quality
    ]
    assert rev_sort_keys == sort_keys


def test_promote_rejects_incompatible_duplicate_product_run_and_isolates_recorded_tokens(
    lab, tmp_path
):
    config, run_good, at, inputs = registered_inputs(lab, tmp_path)
    scores_good = catalog.evaluation_scores(lab, run_good)

    # Register a second hourly evaluation on the same dataset with an incompatible config_fingerprint.
    scores_incompat = scores_good.with_columns(
        pl.lit("run-incompatible").alias("evaluation_id"),
        pl.lit("incompatible-config").alias("config_fingerprint"),
    )
    run_bad = _register_extra_evaluation(
        lab, tmp_path, scores_incompat, name="scores-incompat", at=at
    )
    with pytest.raises(JournalError, match="incompatible evaluation in scope"):
        lab_decisions.promote(
            lab,
            config,
            (run_good, run_bad),
            batch="dup-product",
            cutoff=at,
            **inputs,
        )
    assert not lab.head("decisions")

    # record() uses the distinct "recorded-decision/" prefix so it never collides with promote()'s "decision/".
    slices = scores_good.partition_by(
        ["product", "variable", "lead_bucket"], as_dict=True
    )
    decision = decide(
        config,
        Election(
            str(scores_good["dataset_fingerprint"][0]),
            slices,
            {},
            ApprovalSnapshot((), (), at, 0),
            {},
            {},
            pl.DataFrame(),
            pl.DataFrame(),
            frozenset(),
        ),
    )
    recorded = record(lab, decision, evidence=lab.position(), policy="test", cutoff=at)
    assert recorded.fact.token.startswith("recorded-decision/")
    suffix = recorded.fact.token.removeprefix("recorded-decision/")

    # promote() with the same suffix commits under "decision/<suffix>" without colliding.
    promoted = lab_decisions.promote(
        lab, config, (run_good,), batch=suffix, cutoff=at, **inputs
    )
    assert promoted.fact.token == "decision/" + suffix
    assert promoted.fact.token != recorded.fact.token

    # A pre-existing "decision/" record without catalog inputs/heads is rejected by promote().
    lab.commit([Fact.json("decision/non-catalog", "decisions", "decision", {"x": 1})])
    with pytest.raises(JournalError, match="non-catalog record"):
        lab_decisions.promote(
            lab, config, (run_good,), batch="non-catalog", cutoff=at, **inputs
        )


def test_decide_seq_mcs_unscoped_validates_and_detaches_checkpoints(tmp_path, lab):
    config, scores = scores_fixture(tmp_path)
    seq_config = replace(config, promotion=replace(config.promotion, rule="seq_mcs"))
    ev = advance(lab, seq_config, scores, batch="seq-cp", expected=0, at=NOW)
    state = checkpoint(seq_config, ev)
    original_entries = {key: replace(entry) for key, entry in state.entries.items()}
    slices = scores.partition_by(["product", "variable", "lead_bucket"], as_dict=True)

    def make_election(checkpoints):
        return Election(
            "test",
            slices,
            {},
            ApprovalSnapshot((), (), NOW, 0),
            {},
            checkpoints,
            pl.DataFrame(),
            pl.DataFrame(),
            frozenset(),
            scoped=False,
        )

    # Positive path: valid checkpoint runs deterministically without mutating caller state or disk.
    first = decide(seq_config, make_election({"hourly": state}))
    second = decide(seq_config, make_election({"hourly": state}))
    assert first == second
    assert state.entries == original_entries
    assert not (seq_config.artifacts_dir / "eprocess").exists()

    # Negative: missing checkpoint for a product in slices.
    with pytest.raises(ValueError, match="missing e-process checkpoint for hourly"):
        decide(seq_config, make_election({}))

    # Negative: incompatible config_fingerprint in checkpoint.
    bad_cfg_store = EProcessStore(
        Path("detached"), "wrong-config", state.code_version, writable=False
    )
    with pytest.raises(
        ValueError, match="incompatible e-process checkpoint for hourly"
    ):
        decide(seq_config, make_election({"hourly": bad_cfg_store}))

    # Negative: incompatible code_version in checkpoint.
    bad_code_store = EProcessStore(
        Path("detached"), state.config_fingerprint, "wrong-code", writable=False
    )
    with pytest.raises(
        ValueError, match="incompatible e-process checkpoint for hourly"
    ):
        decide(seq_config, make_election({"hourly": bad_code_store}))


def test_promote_rejects_future_evaluation_created_at(lab, tmp_path):
    config, run, at, inputs = registered_inputs(lab, tmp_path)
    event = lab.get(f"evaluation/{run}")
    assert event is not None
    # Rewrite evaluation_created_at inside the score parquet into the future
    # while keeping valid_time and receipt published_at <= cutoff.
    scores_path = Path(catalog.Artifact(**event.data()["scores"]).local(lab).path)
    original = pl.read_parquet(scores_path)
    future_run = "eval-future-created"
    future_created = datetime.now(UTC) + timedelta(days=5)
    mutated = original.with_columns(
        pl.lit(future_created)
        .cast(pl.Datetime("us", "UTC"))
        .alias("evaluation_created_at"),
        pl.lit(future_run).alias("evaluation_id"),
    )
    out_dir = tmp_path / "future-eval"
    out_dir.mkdir()
    score_file = out_dir / f"scores_hourly_live_expanding_{future_run}.parquet"
    mutated.write_parquet(
        score_file, metadata={"grounded_score_publication_token": "tok-future"}
    )
    receipt_file = score_file.with_suffix(".receipt.json")
    receipt_file.write_text(
        json.dumps(
            {
                "version": 1,
                "token": "tok-future",
                "truth": {},
                "published_at": at.isoformat(),
                "evaluation_id": future_run,
                "product": "hourly",
            }
        )
    )
    catalog.Evaluation(
        future_run,
        original["dataset_fingerprint"][0],
        "hourly",
        "live",
        {},
        catalog.Artifact.read(score_file),
        catalog.Artifact.read(receipt_file),
    ).register(lab)
    with pytest.raises(JournalError, match="future evaluation metadata"):
        lab_decisions.promote(
            lab,
            config,
            (future_run,),
            batch="b-future-created",
            cutoff=at,
            **inputs,
        )
