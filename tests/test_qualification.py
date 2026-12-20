"""Offline B0 inventory and B1 differential qualification gates."""

import hashlib
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from grounded_weather_forecast.serve.history import load_history


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


snapshot = load_script("qualification_snapshot")
baseline = load_script("qualify_baseline")
restore = load_script("qualification_restore")
worker = load_script("qualification_replay")


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    output = tmp_path_factory.mktemp("qualification") / "run"
    assert baseline.qualify(output, "HEAD", "HEAD") == 0
    return output


def test_fresh_processes_match_and_keep_evidence(replay):
    summary = json.loads((replay / "comparison.json").read_bytes())
    left, right = (summary["runs"][side] for side in ("reference", "candidate"))
    assert left["facts_sha256"] == right["facts_sha256"]
    assert left["counts"]["scores"] > 0
    assert summary["result"] == "match"
    assert summary["differences"] == {}
    assert set(summary["inputs"]) == set(baseline.INPUTS)
    for side in ("reference", "candidate"):
        folder = replay / side
        facts = json.loads((folder / "facts.json").read_bytes())
        assert summary["runs"][side]["peak_rss_bytes"] > 0
        assert facts["dataset_sha256"]["manifest.json"] == baseline.digest(
            folder / "data/manifest.json"
        )
        assert facts["active"]["release_ids"] == facts["forecast"]["release_ids"]
        assert facts["actions"] == [
            ["published_ready", len(facts["local"])],
            ["published_ready", 0],
            ["held_last_good", 0],
        ]
        assert facts["modes"]["archived"]["calls"] == []
        assert facts["modes"]["forced"]["calls"] == ["equal_weight"]
        assert facts["modes"]["no-history"]["calls"] == [None]
        assert facts["schemas"]["station"] == facts["schemas"]["local"]
        assert facts["physical_schemas"]["local"] == worker.physical_schema(
            folder / "data/predict_history.parquet"
        )
        assert facts["physical_schemas"]["scores"] == {
            p.name: worker.physical_schema(p)
            for p in (folder / "data/scores").glob("*_????????????????.parquet")
        }
        assert facts["corrections"][-1]["physical_schemas"][
            "local"
        ] == worker.physical_schema(folder / "corrections/history.parquet")
        assert facts["station"] == facts["local"]
        assert (
            facts["attribution"]["history"]["recorded_digest"] == facts["local_sha256"]
        )
        assert facts["receipt"]["forecast_sha256"] == baseline.digest(
            folder / "public.json"
        )
        assert facts["receipt"]["source_sha256"] == baseline.digest(
            folder / "forecast.json"
        )
        assert [
            step["station"][0]["serving_build"] for step in facts["corrections"]
        ] == ["build-1", "build-2", "build-1", "build-4"]
        assert [step["rows"] for step in facts["corrections"]] == [1, 2, 2, 3]
        for name, digest in summary["inputs"].items():
            assert baseline.digest(folder / name) == digest


@pytest.mark.parametrize(
    ("field", "key", "replacement"),
    [
        ("scores", "source_kind", "synthetic"),
        ("scores", "y_pred", 999.0),
        ("station", "serving_build", "another build"),
        ("local", "release_id", "wrong release"),
        ("local", "quantiles_json", "{}"),
        ("score_receipts", "published_at", "2100-01-01T00:00:00+00:00"),
    ],
)
def test_changed_case_cannot_pass(replay, field, key, replacement):
    original = json.loads((replay / "reference/facts.json").read_bytes())[field]
    changed = deepcopy(original)
    changed[0][key] = replacement
    assert baseline.difference(original, changed)["path"] == f"$[0].{key}"


def test_duplicate_missing_or_empty_is_not_parity(replay):
    facts = json.loads((replay / "reference/facts.json").read_bytes())
    rows = facts["local"]
    assert baseline.difference(rows, rows[:-1])["path"] == "$.length"
    assert baseline.difference(rows, [*rows, rows[-1]])["path"] == "$.length"
    assert baseline.difference(1, right=True)
    assert baseline.difference({"a": None}, {})["missing"] == "candidate"
    with pytest.raises(ValueError, match="missing station"):
        baseline.check_complete(facts | {"station": []})
    with pytest.raises(ValueError, match="wrong source kind"):
        baseline.check_complete(facts | {"scores": [{"source_kind": "synthetic"}]})
    with pytest.raises(FileExistsError):
        baseline.qualify(replay, "HEAD", "HEAD")


def test_worker_failures_are_explicit(tmp_path):
    for error, code in (
        (baseline.UnsupportedInputsError("version"), 4),
        (OSError("interrupted"), 3),
    ):
        folder = tmp_path / str(code)
        with patch.object(baseline, "extract", side_effect=error):
            assert baseline.qualify(folder, "HEAD", "HEAD") == code
        assert json.loads((folder / "comparison.json").read_bytes())["error"] == str(
            error
        )


def test_both_sides_cannot_pass_with_the_same_omission(replay):
    facts = json.loads((replay / "reference/facts.json").read_bytes())
    for change in (
        {"actions": facts["actions"][:-1]},
        {"corrections": facts["corrections"][:-1]},
        {"modes": {}},
        {"scores": [*facts["scores"], facts["scores"][0]]},
        {"score_receipts": [{"evaluation_id": "other"}]},
        {"score_receipts": [{}]},
        {"score_receipts": facts["score_receipts"] * 2},
        {"physical_schemas": {}},
    ):
        with pytest.raises(
            ValueError, match=r"incomplete|unexpected|duplicate|wrong score"
        ):
            baseline.check_complete(facts | change)


def test_refuse_changed_checkout(installation):
    project, _, _ = installation
    with (
        patch.object(snapshot, "git_output", return_value=str(project.parent)),
        pytest.raises(ValueError, match="checkout root"),
    ):
        snapshot.checkout_revision(project)
    with (
        patch.object(snapshot, "git_output", side_effect=[str(project), "uv.lock"]),
        pytest.raises(ValueError, match="tracked implementation"),
    ):
        snapshot.checkout_revision(project)
    with (
        patch.object(
            snapshot,
            "git_output",
            side_effect=[
                str(project),
                "src/grounded_weather_forecast/cli.py\npyproject.toml\nuv.lock",
                " M src/file.py",
            ],
        ),
        pytest.raises(ValueError, match="clean implementation"),
    ):
        snapshot.capture(*installation)


def test_schema_catches_equal_serialized_values():
    original = pl.DataFrame({"when": ["2026-01-01"]})
    changed = original.with_columns(pl.col("when").str.to_date())
    assert json.dumps(original.to_dicts()) == json.dumps(
        changed.to_dicts(), default=str
    )
    assert (
        baseline.difference(
            worker.frame_schema(original), worker.frame_schema(changed)
        )["path"]
        == "$[0][1]"
    )


def test_physical_history_schema_precedes_reader_casts(replay, tmp_path):
    original = replay / "reference/data/predict_history.parquet"
    changed = tmp_path / "history.parquet"
    pl.read_parquet(original).with_columns(
        pl.col("issued_at").dt.cast_time_unit("ns")
    ).write_parquet(changed)
    assert load_history(original).equals(load_history(changed))
    assert worker.physical_schema(original) != worker.physical_schema(changed)


def test_backup_pins_a_single_generation_while_writers_commit(tmp_path, monkeypatch):
    path = tmp_path / "source.db"
    dest = tmp_path / "copy.db"
    connect = sqlite3.connect
    with closing(connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE sample (version INT, data BLOB)")
        writer.execute("INSERT INTO sample VALUES (0, zeroblob(5000000))")
        writer.commit()
        steps = []

        class BusySource(sqlite3.Connection):
            def backup(self, target, *, progress, **kwargs):
                def commit(status, remaining, total):
                    steps.append(remaining)
                    if len(steps) > 6:
                        pytest.fail("copy restarted after a concurrent WAL commit")
                    writer.execute("UPDATE sample SET version=version+1")
                    writer.commit()
                    progress(status, remaining, total)

                super().backup(target, progress=commit, **kwargs)

        monkeypatch.setattr(
            snapshot.sqlite3,
            "connect",
            lambda *args, **kwargs: connect(*args, factory=BusySource, **kwargs),
        )
        snapshot.backup(path, dest)
        assert len(steps) > 1
        assert steps[-1] == 0
        with closing(connect(dest)) as copy:
            assert copy.execute("SELECT version FROM sample").fetchone() == (0,)
        assert writer.execute("SELECT version FROM sample").fetchone() == (len(steps),)


def test_mismatch_result_has_first_differing_path(tmp_path, replay, monkeypatch):
    def simulate(folder, stage):
        if stage == "fixtures":
            for name in baseline.INPUTS:
                shutil.copyfile(replay / "reference" / name, folder / name)
        else:
            facts = json.loads((replay / "reference/facts.json").read_bytes())
            if folder.name == "candidate":
                facts["actions"][2][0] = "published_ready"
                facts["corrections"][1]["rows"] = 77
                facts["schemas"]["scores"][0][1] = "StringChanged"
                facts["physical_schemas"]["local"][0][1] = "StringChanged"
                facts["score_receipts"].append(facts["score_receipts"][0])
                facts["local"][0]["serving_build"] = "incorrect"
                facts["receipt"]["forecast_sha256"] = "incorrect"
            (folder / "facts.json").write_text(json.dumps(facts))
        return {}

    monkeypatch.setattr(baseline, "worker", simulate)
    folder = tmp_path / "run"
    assert baseline.qualify(folder, "HEAD", "HEAD") == 1
    report = json.loads((folder / "comparison.json").read_bytes())
    assert report["differences"]["actions"]["path"] == "$.actions[2][0]"
    assert report["differences"]["corrections"]["path"] == "$.corrections[1].rows"
    assert report["differences"]["schemas"]["path"] == "$.schemas.scores[0][1]"
    assert (
        report["differences"]["physical_schemas"]["path"]
        == "$.physical_schemas.local[0][1]"
    )
    assert report["differences"]["score_receipts"]["path"] == "$.score_receipts.length"
    assert report["differences"]["local"]["path"] == "$.local[0].serving_build"
    assert report["differences"]["receipt"]["path"] == "$.receipt.forecast_sha256"


@pytest.fixture
def installation(tmp_path, monkeypatch):
    project = tmp_path / "project"
    runtime = tmp_path / "runtime"
    for path in (project / "data", project / "artifacts", runtime / "publish"):
        path.mkdir(parents=True)
    for source in ("station", "forecasts"):
        with closing(sqlite3.connect(project / f"{source}.db")) as db:
            db.execute("CREATE TABLE sample (x INT)")
    (project / "config.toml").write_text(
        '[station]\ndb_path="station.db"\n[forecasts]\ndb_path="forecasts.db"\n'
    )
    for name in (
        "data/manifest.json",
        "data/predict_history.parquet",
        "artifacts/active_release.json",
        "forecast.json",
    ):
        (project / name).write_bytes(b"fixture")
    (runtime / "publish/last-published").write_text("floor")

    def git_output(root, cmd, *args):
        if "--show-toplevel" in args:
            return str(root)
        if cmd == "ls-files":
            return "\n".join(args[1:])
        return "" if cmd == "status" else "ab" * 20

    monkeypatch.setattr(snapshot, "git_output", git_output)
    return project, runtime, tmp_path / "snapshot"


def test_capture_copies_sqlite_and_never_overwrites(installation):
    project, runtime, dest = installation
    original = (project / "forecast.json").read_bytes()
    result = snapshot.capture(*installation)
    assert "data/history_repairs" in result["missing"]
    assert (
        result["files"]["project/forecast.json"]["sha256"]
        == hashlib.sha256(original).hexdigest()
    )
    assert (dest / "publish/last-published").read_text() == "floor"
    assert not list(dest.rglob("config.toml"))
    assert json.loads((dest / "inventory.json").read_bytes()) == result
    with closing(sqlite3.connect(dest / "station.sqlite")) as db:
        assert db.execute("select count(*) from sample").fetchone() == (0,)
    with pytest.raises(FileExistsError):
        snapshot.capture(*installation)
    with pytest.raises(ValueError, match="outside input"):
        snapshot.capture(project, runtime, project / "output")
    with pytest.raises(ValueError, match="outside input"):
        snapshot.capture(project, runtime, runtime / "output")


def test_moving_snapshot_never_marked_complete(installation, monkeypatch):
    project, _, dest = installation
    original = shutil.copy2

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        (project / "data/new.json").write_text("{}")
        return result

    monkeypatch.setattr(snapshot.shutil, "copy2", change)
    with pytest.raises(ValueError, match="source set changed"):
        snapshot.capture(*installation)
    assert not (dest / "inventory.json").exists()


def test_changed_deployment_cannot_be_a_baseline(installation):
    with (
        patch.object(snapshot, "checkout_revision", side_effect=["a" * 40, "b" * 40]),
        pytest.raises(ValueError, match="source set changed"),
    ):
        snapshot.capture(*installation)
    assert not (installation[2] / "inventory.json").exists()


@pytest.mark.parametrize("directory", [".cache", "site", "docs"])
def test_private_evidence_stays_out_of_docs_and_cleaned_dirs(installation, directory):
    project, runtime, _ = installation
    destination = snapshot.ROOT / directory / "private-evidence"
    with pytest.raises(ValueError, match="build directories"):
        snapshot.capture(project, runtime, destination)
    with pytest.raises(ValueError, match="build directories"):
        baseline.qualify(destination, "HEAD", "HEAD")


@pytest.mark.parametrize(
    "redirect",
    [
        '[predict]\nhistory_path = "../other.parquet"',
        '[artifacts]\ndir = "/another/location"',
        '[reports.publication]\narchive_dir = "/another/archive"',
        '[station]\ndb_path = "/outside/station.db"',
    ],
)
def test_rejects_external_fixture_paths(tmp_path, redirect):
    for name in baseline.INPUTS:
        (tmp_path / name).touch()
    (tmp_path / "config.toml").write_text(redirect)
    with pytest.raises(ValueError, match="fixture"):
        baseline.validate_fixture(tmp_path)


def test_no_links_or_overlapping_capture(installation):
    project, _, dest = installation
    (project / "data/scores").symlink_to(project / "artifacts")
    with pytest.raises(ValueError, match="linked snapshot"):
        snapshot.capture(*installation)
    assert not dest.exists()


def test_restore_reads_only_matching_configuration_from_stdin(tmp_path):
    source = b"[station]\n"
    manifest = {"schema": 1, "config_sha256": hashlib.sha256(source).hexdigest()}
    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()
    (snapshot_dir / "inventory.json").write_text(json.dumps(manifest))
    report = tmp_path / "report.json"
    command = [
        sys.executable,
        "-I",
        "-B",
        restore.__file__,
        "--snapshot",
        str(snapshot_dir),
        "--report",
        str(report),
    ]

    def invoke(config: bytes, *args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(  # noqa: S603 -- isolated fixture interpreter
            [*command, *args],
            input=config,
            capture_output=True,
            check=False,
            timeout=30,
        )

    refused = invoke(source, "--config", str(report))
    assert refused.returncode == 2
    for invalid in (b"", b"wrong"):
        result = invoke(invalid, "--config-stdin")
        assert result.returncode == 3
        assert b"configuration has changed" in result.stderr
    # The matching bytes must reach member verification.
    valid = invoke(source, "--config-stdin")
    assert valid.returncode == 3
    assert b"'files'" in valid.stderr
    assert not report.exists()


def test_restore_rejects_modified_and_uncontained_files(installation, tmp_path):
    _, _, dest = installation
    manifest = snapshot.capture(*installation)
    restore.restore_members(dest, tmp_path / "restored", manifest["files"])
    (dest / "project/forecast.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot verification failed"):
        restore.restore_members(dest, tmp_path / "corrupt", manifest["files"])
    with pytest.raises(ValueError, match="invalid snapshot member"):
        restore.restore_members(dest, tmp_path / "unsafe", {"../config.toml": {}})
    with pytest.raises(ValueError, match="full Git commit"):
        restore.restore_sources("HEAD", tmp_path)


def test_public_bytes_choice_and_bands_are_significant(replay):
    facts = json.loads((replay / "reference/facts.json").read_bytes())
    changed = deepcopy(facts)
    changed["forecast"]["hourly"][0]["methods"]["temp_c"] = "different"
    changed["receipt"]["forecast_base64"] += "AA=="
    changed["corrections"][0]["station"][0]["quantiles_json"] = "{}"
    for key, path in (
        ("forecast", "$.hourly[0].methods.temp_c"),
        ("receipt", "$.forecast_base64"),
        ("corrections", "$[0].station[0].quantiles_json"),
    ):
        assert baseline.difference(facts[key], changed[key])["path"] == path


@pytest.mark.parametrize(
    "event", ["socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"]
)
def test_replay_disallows_network_and_external_jobs(event):
    with pytest.raises(RuntimeError, match="offline qualification"):
        worker.offline(event, ())


def test_worker_refuses_unrelated_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker.sys, "argv", ["qualification_replay.py", "fixtures"])
    (tmp_path / "config.toml").write_bytes(b"existing")
    with pytest.raises(SystemExit, match="isolated"):
        worker.run()
    assert (tmp_path / "config.toml").read_bytes() == b"existing"
