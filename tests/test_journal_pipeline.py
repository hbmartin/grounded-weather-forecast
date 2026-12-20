import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest
from conftest import write_config
from filelock import Timeout
from test_qualification import replay

from grounded_weather_forecast import journal_pipeline as pipeline
from grounded_weather_forecast import lab_catalog, lab_decisions
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.config import load_config
from grounded_weather_forecast.evaluation import dataset_fingerprint
from grounded_weather_forecast.journal import BusyError, Fact, Journal, JournalError
from grounded_weather_forecast.policy_inputs import prepare_current
from grounded_weather_forecast.status import EXIT_NO_FOLDS


def test_isolated_command_handoff_and_receipt_drift(
    replay, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    source = replay / "candidate"
    for name in ("config.toml", "fx.sqlite", "station.db"):
        shutil.copyfile(source / name, name)
    shutil.copytree(
        source / "data",
        "data",
        ignore=shutil.ignore_patterns(
            "scores", "runs*", "served_forecasts", "predict_history*"
        ),
    )
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "fixture")
    lab = Journal.create(tmp_path / "lab.sqlite", "lab", "fixture")
    Path("lab.json").write_text(json.dumps(lab.binding("lab")))
    Path("runtime.json").write_text(json.dumps(runtime.binding("managed")))
    args = [
        "backtest",
        "--products",
        "hourly",
        "--hourly-variables",
        "temp_c",
        "--methods",
        "equal_weight,best_provider,climatology,damped_grounded_equal_weight,grounded_equal_weight",
        "--lab-journal",
        "lab.json",
    ]
    assert main(args) == 2
    args.extend(["--runtime-journal", "runtime.json"])
    assert main([*args, "--source", "synthetic"]) == 2
    for invalid in (
        ["--methods", "bad_method"],
        ["--hourly-variables", "bad_variable"],
        ["--products", "bogus"],
        ["--products", "daily", "--methods", "persistence"],
    ):
        assert main([*args, *invalid]) == 2
    assert lab.position() == 0
    for contention in (Timeout("fold.lock"), BusyError("contended")):

        def busy(*_args, error=contention, **_kwargs):
            raise error

        with monkeypatch.context() as stage:
            stage.setattr(pipeline, "evaluate_product", busy)
            assert main(args) == 75
    assert not lab.head("products")
    original = pipeline._members
    with monkeypatch.context() as stage:

        def carry(store, release):
            return original(
                store,
                {
                    **release,
                    "evaluation_ids": [*release["evaluation_ids"], "uncatalogued"],
                },
            )

        stage.setattr(pipeline, "_members", carry)
        assert main(args) == 1
        assert "missing calibration evaluation" in capsys.readouterr().err
    assert not lab.head("decisions")
    assert not lab.head("wealth/hourly")
    assert not runtime.head("activations")
    prior = lab.commit(
        [
            Fact.json(
                "wealth/hourly/legacy",
                "wealth/hourly",
                "checkpoint",
                {
                    "code": "old",
                    "config": "old",
                    "entries": {"unrelated": {}},
                    "resets": 2,
                },
            )
        ]
    )[0]
    capsys.readouterr()
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["products"] == {
        "hourly": "completed",
        "daily": "unrequested",
        "minutely": "unrequested",
    }
    assert result["activation"] and result["decision"]
    assert lab.head("wealth/hourly").data()["resets"] == 3
    assert lab.head("wealth/hourly").data()["prior"] == prior.seq
    assert lab.head("quality")
    assert lab.head("acks") and not Path("artifacts/releases").exists()
    assert not Path("data/runs.parquet").exists()
    assert main(["report", "--lab-journal", "lab.json"]) == 0
    assert "hourly" in capsys.readouterr().out
    positions = runtime.position(), lab.position()
    assert runtime.verify() == positions[0] and lab.verify() == positions[1]
    replayed = lab_decisions.replay_decision(
        lab, load_config(Path("config.toml")), result["decision"]
    )
    assert replayed == lab.head("decisions")
    assert lab.position() == positions[1]
    approval = lab_catalog.approved_plan(lab, datetime.now(UTC))
    receipt = next((Path("calibration") / approval.identity).glob("*.receipt.json"))
    receipt.write_bytes(b"changed")
    with pytest.raises(JournalError, match="calibration"):
        prepare_current(
            load_config(Path("config.toml")), runtime, datetime.now(UTC), "auto"
        )
    assert main([*args, "--resume-handoff"]) == 0
    assert json.loads(capsys.readouterr().out)["activation"] == result["activation"]
    assert receipt.read_bytes() != b"changed"
    damaged = next(Path("calibration").glob("*.damaged-*"))
    assert (damaged / receipt.name).read_bytes() == b"changed"
    assert (runtime.position(), lab.position()) == positions

    # A completed candidate may fail before its first durable Runtime receipt.
    other = Journal.create(tmp_path / "second.sqlite", "runtime", "fixture")
    original_sync = pipeline._sync

    def interrupt(path):
        if path.name == "calibration":
            raise OSError("interrupted sync")
        original_sync(path)

    with monkeypatch.context() as stage:
        stage.setattr(pipeline, "_sync", interrupt)
        with pytest.raises(OSError, match="interrupted sync"):
            pipeline.install_calibration(lab, other, approval)
    assert not other.head("calibration")
    pipeline.install_calibration(lab, other, approval)
    assert other.head("calibration")


def test_journal_uses_minute_grid_and_resolves_daily_truth():
    from conftest import synthetic_hourly_matrix
    from grounded_weather_forecast.contracts import TruthSemantics, daily_variable
    from grounded_weather_forecast.serve.dataset_snapshot import LiveDatasetSnapshot

    hourly = synthetic_hourly_matrix(days=8, max_lead=1)
    daily = hourly.rename(
        {
            "fx__alpha__temp_c": "fxd__alpha__temp_max_c",
            "fx__beta__temp_c": "fxd__beta__temp_max_c",
            "t__temp_c__inst": "t__temp_max_c",
        }
    ).with_columns(
        pl.col("valid_time").dt.date().alias("forecast_date"),
        pl.lit(1).alias("lead_days"),
    )
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    raw = pl.DataFrame(
        {
            "ts": [origin.replace(second=17), origin.replace(second=44)],
            "temp_c": [10.0, 14.0],
        }
    )
    data = LiveDatasetSnapshot("test", hourly, daily, raw)
    scope = pipeline.Scope(
        (daily_variable("temp_max_c"),), ("equal_weight",), "expanding"
    )
    semantics = {"temp_max_c": TruthSemantics.INTERVAL_MEAN}
    matrix, request, grid = pipeline._inputs(data, "minutely", scope, semantics)
    assert matrix is hourly and request.window == "expanding"
    assert grid.select("valid_time", "temp_c").rows() == [(origin, 12.0)]
    matrix, request, truth = pipeline._inputs(data, "daily", scope, semantics)
    assert matrix is daily and truth is data.truth_daily
    assert request.daily and request.semantics == {
        "temp_max_c": TruthSemantics.INSTANTANEOUS
    }
    with pytest.raises(JournalError, match="no evaluable"):
        pipeline._inputs(
            LiveDatasetSnapshot("test", hourly, daily, raw.clear()),
            "minutely",
            scope,
            semantics,
        )


def test_independent_product_failures_and_shared_integrity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from conftest import write_config
    from grounded_weather_forecast.contracts import hourly_variable

    config = write_config(tmp_path)
    lab = Journal.create(tmp_path / "products.sqlite", "lab", "fixture")
    data = pipeline.LiveDatasetSnapshot(
        "unknown", pl.DataFrame(), pl.DataFrame(), pl.DataFrame()
    )
    scope = pipeline.Scope((hourly_variable("temp_c"),), ("equal_weight",), "expanding")
    scopes = dict.fromkeys(("hourly", "daily"), scope)
    monkeypatch.setattr(
        pipeline, "_inputs", lambda _data, name, *_rest: (name, None, None)
    )

    def evaluate(_lab, name, *_args, pinned_dataset, **_kwargs):
        assert pinned_dataset == data.fingerprint
        if name == "hourly":
            raise RuntimeError("estimator failed")
        return SimpleNamespace(evaluation=SimpleNamespace(evaluation_id="daily-only"))

    monkeypatch.setattr(pipeline, "evaluate_product", evaluate)
    outcomes, runs = pipeline._evaluate(lab, "parent", config, data, scopes, {})
    assert outcomes == {
        "hourly": "failed",
        "daily": "completed",
        "minutely": "unrequested",
    }
    assert runs == ("daily-only",)
    assert (
        lab.get("parent/hourly/error").data()["reason"]
        == "RuntimeError: estimator failed"
    )

    def changed(*_args, **_kwargs):
        raise JournalError("changed partition")

    monkeypatch.setattr(pipeline, "evaluate_product", changed)
    with pytest.raises(JournalError, match="changed partition"):
        pipeline._evaluate(lab, "next", config, data, scopes, {})
    assert lab.get("next/daily") is None

    def change_generation(*_args, **_kwargs):
        config.dataset.dir.mkdir(exist_ok=True)
        (config.dataset.dir / "manifest.json").write_text('{"fingerprint":"B"}')
        return SimpleNamespace(
            evaluation=SimpleNamespace(evaluation_id="hourly-before-swap")
        )

    monkeypatch.setattr(pipeline, "evaluate_product", change_generation)
    with pytest.raises(JournalError, match="dataset changed"):
        pipeline._evaluate(lab, "changed", config, data, scopes, {})
    assert lab.get("changed/hourly").data()["generation"] == "unknown"
    assert lab.get("changed/daily") is None


def _setup_isolated_replay(
    replay: Path, root: Path
) -> tuple[Journal, Journal, list[str]]:
    source = replay / "candidate"
    for name in ("config.toml", "fx.sqlite", "station.db"):
        shutil.copyfile(source / name, root / name)
    shutil.copytree(
        source / "data",
        root / "data",
        ignore=shutil.ignore_patterns(
            "scores", "runs*", "served_forecasts", "predict_history*"
        ),
    )
    runtime = Journal.create(root / "runtime.sqlite", "runtime", "fixture")
    lab = Journal.create(root / "lab.sqlite", "lab", "fixture")
    (root / "lab.json").write_text(json.dumps(lab.binding("lab")))
    (root / "runtime.json").write_text(json.dumps(runtime.binding("managed")))
    args = [
        "backtest",
        "--products",
        "hourly",
        "--hourly-variables",
        "temp_c",
        "--methods",
        "equal_weight,best_provider,climatology,damped_grounded_equal_weight,grounded_equal_weight",
        "--lab-journal",
        "lab.json",
        "--runtime-journal",
        "runtime.json",
    ]
    return lab, runtime, args


def _append_station_observation(station_db: Path) -> None:
    with closing(sqlite3.connect(station_db)) as db:
        (latest,) = db.execute("SELECT MAX(ts) FROM observations").fetchone()
        next_ts = (datetime.fromisoformat(latest) + timedelta(minutes=1)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        db.execute(
            "INSERT INTO observations (ts, outTemp, outHumi) VALUES (?, ?, ?)",
            (next_ts, 71.5, 45.0),
        )
        db.commit()


def test_resume_handoff_succeeds_after_subsequent_build_dataset(
    replay, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    lab, runtime, args = _setup_isolated_replay(replay, tmp_path)
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["activation"]
    config = load_config(Path("config.toml"))
    before_fp = dataset_fingerprint(config)
    positions_before = runtime.position(), lab.position()

    approval = lab_catalog.approved_plan(lab, datetime.now(UTC))
    receipt = next((Path("calibration") / approval.identity).glob("*.receipt.json"))
    expected_bytes = receipt.read_bytes()
    receipt.write_bytes(b"damaged-after-rebuild")

    _append_station_observation(Path("station.db"))
    assert main(["build-dataset"]) == 0
    capsys.readouterr()
    assert dataset_fingerprint(config) != before_fp

    assert main([*args, "--resume-handoff"]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["activation"] == first["activation"]
    assert receipt.read_bytes() == expected_bytes
    damaged = list(Path("calibration").glob(f"{approval.identity}.damaged-*"))
    assert len(damaged) == 1
    assert (damaged[0] / receipt.name).read_bytes() == b"damaged-after-rebuild"
    assert (runtime.position(), lab.position()) == positions_before


def _other_runtime(root: Path) -> Journal:
    """A second Runtime for the same station, in the same isolated root."""
    other = Journal.create(root / "other-runtime.sqlite", "runtime", "fixture")
    (root / "other.json").write_text(json.dumps(other.binding("managed")))
    return other


def test_resume_handoff_refuses_a_runtime_never_prepared(
    replay, tmp_path, monkeypatch, capsys
):
    """A decision handed off to one Runtime is never transferred to another
    through the crash-window fallback (2026-12-20 review of #263)."""
    monkeypatch.chdir(tmp_path)
    lab, runtime, args = _setup_isolated_replay(replay, tmp_path)
    assert main(args) == 0
    capsys.readouterr()
    assert lab.head("handoff/" + runtime.database_id) is not None
    other = _other_runtime(tmp_path)
    assert args[-1] == "runtime.json"
    assert main([*args[:-1], "other.json", "--resume-handoff"]) != 0
    assert "no matching prepared handoff" in capsys.readouterr().err
    assert other.head("activations") is None
    assert other.head("calibration") is None


@pytest.mark.parametrize("recovery", ["resume_handoff", "next_cycle"])
def test_crash_between_promote_and_handoff_commit_recovers_cleanly(
    replay, tmp_path, monkeypatch, capsys, recovery
):
    monkeypatch.chdir(tmp_path)
    lab, runtime, args = _setup_isolated_replay(replay, tmp_path)
    original_commit = Journal.commit

    def crash_on_handoff(self, facts, *, expected=None, at=None):
        if any(fact.stream.startswith("handoff/") for fact in facts):
            raise OSError("simulated crash before handoff commit")
        return original_commit(self, facts, expected=expected, at=at)

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "commit", crash_on_handoff)
        assert main(args) == 1
    capsys.readouterr()

    decision = lab.head("decisions")
    assert decision is not None
    assert decision.data().get("approval") is not None
    assert lab.head("handoff/" + runtime.database_id) is None
    assert runtime.head("activations") is None
    assert runtime.head("calibration") is None

    if recovery == "resume_handoff":
        # The crashed cycle read this Runtime's evidence: no other may take it.
        other = _other_runtime(tmp_path)
        assert main([*args[:-1], "other.json", "--resume-handoff"]) != 0
        assert "no matching prepared handoff" in capsys.readouterr().err
        assert other.head("activations") is None
        assert other.head("calibration") is None
        assert main([*args, "--resume-handoff"]) == 0
        resumed = json.loads(capsys.readouterr().out)
        activation = resumed["activation"]
        assert activation > 0
        assert runtime.head("activations").seq == activation
        assert (
            runtime.head("activations").data()["approval"]
            == decision.data()["approval"]
        )
        assert runtime.head("calibration") is not None
        assert lab.head("acks") is not None
        assert len(list(runtime.scan(stream="activations"))) == 1
        assert len(list(lab.scan(stream="approvals"))) == 1

        positions = runtime.position(), lab.position()
        assert main([*args, "--resume-handoff"]) == 0
        assert json.loads(capsys.readouterr().out)["activation"] == activation
        assert (runtime.position(), lab.position()) == positions
    else:
        assert main(args) == 0
        recovered = json.loads(capsys.readouterr().out)
        activation = recovered["activation"]
        assert activation > 0
        assert runtime.head("activations").seq == activation
        assert runtime.head("calibration") is not None
        assert lab.head("handoff/" + runtime.database_id) is not None
        assert lab.head("wealth/hourly") is not None
        assert lab.head("acks") is not None
        assert len(list(runtime.scan(stream="activations"))) == 1

    active = lab_catalog.active_snapshot(runtime, datetime.now(UTC)).records()
    assert len(active) == 1
    assert active[0].approval_id == runtime.head("activations").data()["approval"]
    assert runtime.verify() == runtime.position()
    assert lab.verify() == lab.position()


def test_install_calibration_quarantines_damaged_dest_without_prior_receipt(
    replay, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    lab, _runtime, args = _setup_isolated_replay(replay, tmp_path)
    assert main(args) == 0
    capsys.readouterr()
    approval = lab_catalog.approved_plan(lab, datetime.now(UTC))

    fresh_dir = tmp_path / "fresh_runtime"
    fresh_dir.mkdir()
    fresh_runtime = Journal.create(fresh_dir / "runtime.sqlite", "runtime", "fixture")
    assert fresh_runtime.get("calibration/" + approval.identity) is None

    dest = fresh_dir / "calibration" / approval.identity
    dest.mkdir(parents=True)
    (dest / "corrupt.receipt.json").write_bytes(b"corrupt-payload")

    installed = pipeline.install_calibration(lab, fresh_runtime, approval)
    assert installed == dest
    receipt_event = fresh_runtime.get("calibration/" + approval.identity)
    assert receipt_event is not None
    assert not (dest / "corrupt.receipt.json").exists()
    assert {
        p.name: lab_catalog.Artifact.read(p).sha256 for p in dest.iterdir()
    } == receipt_event.data()
    damaged_dirs = list(
        (fresh_dir / "calibration").glob(f"{approval.identity}.damaged-*")
    )
    assert len(damaged_dirs) == 1
    assert (damaged_dirs[0] / "corrupt.receipt.json").read_bytes() == b"corrupt-payload"

    # A non-directory destination without a prior receipt is still rejected.
    file_dir = tmp_path / "file_runtime"
    file_dir.mkdir()
    file_runtime = Journal.create(file_dir / "runtime.sqlite", "runtime", "fixture")
    bad_dest = file_dir / "calibration" / approval.identity
    bad_dest.parent.mkdir(parents=True)
    bad_dest.write_bytes(b"not-a-directory")
    with pytest.raises(JournalError, match="unrecognized calibration destination"):
        pipeline.install_calibration(lab, file_runtime, approval)


def test_cli_lab_report_and_backtest_exit_codes(tmp_path, monkeypatch, capsys):
    write_config(tmp_path)
    lab = Journal.create(tmp_path / "lab.sqlite", "lab", "fixture")
    runtime = Journal.create(tmp_path / "runtime.sqlite", "runtime", "fixture")
    lab_binding = tmp_path / "lab.json"
    runtime_binding = tmp_path / "runtime.json"
    lab_binding.write_text(json.dumps(lab.binding("lab")))
    runtime_binding.write_text(json.dumps(runtime.binding("managed")))

    for override in ("inst", "mean"):
        assert (
            main(["report", "--lab-journal", str(lab_binding), "--semantics", override])
            == 2
        )
        assert "do not accept --semantics overrides" in capsys.readouterr().err

    with monkeypatch.context() as patch:
        patch.setattr(lab_decisions, "report", Mock(side_effect=BusyError("contended")))
        assert main(["report", "--lab-journal", str(lab_binding)]) == 75

    with monkeypatch.context() as patch:
        patch.setattr(
            lab_decisions,
            "report",
            Mock(side_effect=sqlite3.DatabaseError("database disk image is malformed")),
        )
        assert main(["report", "--lab-journal", str(lab_binding)]) == 1
        assert "Cannot read committed decision" in capsys.readouterr().err

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_runtime = Journal.create(
        outside_dir / "runtime.sqlite", "runtime", "fixture"
    )
    outside_binding = tmp_path / "outside_runtime.json"
    outside_binding.write_text(json.dumps(outside_runtime.binding("managed")))
    assert (
        main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                "backtest",
                "--lab-journal",
                str(lab_binding),
                "--runtime-journal",
                str(outside_binding),
            ]
        )
        == 2
    )
    assert "isolated generation under the Runtime root" in capsys.readouterr().err

    backtest_args = [
        "--config",
        str(tmp_path / "config.toml"),
        "backtest",
        "--products",
        "hourly",
        "--hourly-variables",
        "temp_c",
        "--methods",
        "equal_weight",
        "--lab-journal",
        str(lab_binding),
        "--runtime-journal",
        str(runtime_binding),
    ]
    for pending_cycle in (
        pipeline.Cycle(
            {"hourly": "pending", "daily": "unrequested", "minutely": "unrequested"},
            (),
            None,
            None,
        ),
        pipeline.Cycle(
            {"hourly": "completed", "daily": "pending", "minutely": "unrequested"},
            ("eval-1",),
            1,
            None,
        ),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(pipeline, "cycle", Mock(return_value=pending_cycle))
            assert main(backtest_args) == EXIT_NO_FOLDS == 3
        capsys.readouterr()
