import json
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime

import polars as pl
import pytest

from grounded_weather_forecast import journal as journal_module
from grounded_weather_forecast import legacy_inventory
from grounded_weather_forecast.journal import (
    BusyError,
    ConflictError,
    Fact,
    Journal,
    JournalError,
    digest,
)
from grounded_weather_forecast.legacy_inventory import inventory, read_legacy
from grounded_weather_forecast.serve.history import canonical_archive, forecast_to_rows
from grounded_weather_forecast.serve.schema import Forecast, HourlyPoint


@pytest.fixture
def journal(tmp_path):
    return Journal.create(tmp_path / "runtime.sqlite", "runtime", "test")


def document(value=10.0):
    return Forecast(
        schema_version=6,
        issued_at="2026-08-01T12:00:00+00:00",
        latitude=0,
        longitude=0,
        dataset_fingerprint="fixed",
        sources=["nws"],
        observation_at=None,
        hourly=[
            HourlyPoint(
                valid_time="2026-08-01T13:00:00+00:00",
                lead_hours=1,
                lead_bucket="1-3h",
                values={"temp_c": value},
                methods={"temp_c": "equal_weight"},
            )
        ],
        minutely=[],
        daily=[],
    )


def test_atomicity_idempotence_and_verified_backup(journal, tmp_path):
    a = Fact.json("a", "station", "published", {"value": 1})
    b = replace(a, token="b")  # noqa: S106 -- journal event ID
    (first,) = journal.commit([a], expected={"station": 0})
    assert journal.commit([a]) == (first,)
    with pytest.raises(ConflictError):
        journal.commit([b, replace(a, kind="hold")])
    assert journal.get("b") is None
    assert journal.head("station") == first
    with pytest.raises(ConflictError):
        journal.commit([b], expected={"station": 0})
    replica = journal.backup(tmp_path / "copy.sqlite")
    journal.commit([b])
    assert list(replica.scan()) == list(journal.scan(through=1)) == [first]
    assert journal.verify() == 2
    with journal.connection(write=True) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM facts")
    with pytest.raises(FileExistsError):
        journal.backup(replica.path)
    with pytest.raises(JournalError):
        journal.commit([replace(b, token="c")], at=datetime(2026, 1, 1))  # noqa: S106, DTZ001 -- test a naive timestamp
    assert first.observed.tzinfo == UTC


def test_fencing_schema_and_identity(journal, tmp_path):
    current = journal.advance()
    assert current.verify() == 0
    for stale in (
        journal,
        replace(current, station="other"),
        replace(current, owner="lab"),
        replace(current, database_id="other"),
    ):
        with pytest.raises(ConflictError):
            stale.commit([])
    with current.connection(write=True) as db:
        db.execute("PRAGMA user_version=2")
    with pytest.raises(JournalError, match="schema"):
        current.verify()
    with pytest.raises(JournalError):
        replace(current, path=tmp_path / "missing").verify()
    assert not (tmp_path / "missing").exists()


def test_offline_legacy_duplicates_aliases_and_corruption(journal, tmp_path):
    root = tmp_path / "copy"
    path = root / "data/predict_history.parquet"
    doc = document()
    archive = canonical_archive(path, doc.issued_at)
    archive.parent.mkdir(parents=True)
    archive.write_text(doc.to_json())
    other = replace(document(12.0), issued_at="2026-08-01T13:00:00+01:00")
    canonical_archive(path, other.issued_at).write_text(other.to_json())
    rows = forecast_to_rows(doc)
    rows = (
        pl.concat([rows] * 760)
        .with_row_index("index")
        .with_columns(pl.col("index").cast(pl.Float64).alias("y_pred"))
        .drop("index")
    )
    pl.concat([rows, rows]).write_parquet(path)
    corrupt = archive.parent / "bad.json"
    corrupt.write_bytes(b"{")
    pending = path.parent / "history_repairs" / "pending.json"
    pending.parent.mkdir()
    pending.write_text("{}")
    files = {
        str(p.relative_to(root)): {
            "sha256": digest(p.read_bytes()),
            "bytes": p.stat().st_size,
        }
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "inventory.json").write_text(json.dumps({"schema": 1, "files": files}))
    report = inventory(root, journal)
    assert inventory(root, journal) == report
    assert journal.position() == len(files) + 1
    assert report.rows == 1520
    assert report.distinct == 760
    assert report.station == 0
    assert "conflicting-archives" in report.findings.values()
    assert "pending-repair" in report.findings.values()
    assert report.findings["surrogate-index"] == "unknown"
    assert report.findings["data/served_forecasts/bad.json"]
    assert corrupt.read_bytes() == b"{"
    views = read_legacy(root, journal)
    assert views.local.height == 760
    assert views.station.is_empty()
    assert not views.documents
    assert views.local["serving_build"].null_count() == 760
    corrupt.write_text("changed")
    with pytest.raises(ConflictError):
        inventory(root, journal)


def test_binding_and_migration_guard(journal, tmp_path):
    binding = tmp_path / "binding"
    binding.write_text(json.dumps(journal.binding("shadow")))
    assert Journal.bound(binding, "runtime", "shadow") == journal
    with pytest.raises(JournalError):
        Journal.bound(binding, "runtime", "managed")
    assert journal.heads(["a"]) == {"a": 0}
    with pytest.raises(JournalError):
        journal.at(1)
    with journal.connection(write=True) as db:
        db.execute("DELETE FROM migrations")
    with pytest.raises(JournalError, match="migration"):
        journal.verify()


def test_sealed_read_only_legacy(journal, tmp_path):
    root = tmp_path / "frozen"
    path = root / "data/predict_history.parquet"
    doc = document()
    archive = canonical_archive(path, doc.issued_at)
    archive.parent.mkdir(parents=True)
    archive.write_text(doc.to_json())
    path.with_suffix(".surrogate-issues.json").write_text("[]")
    forecast_to_rows(doc).write_parquet(path)
    files = {
        str(p.relative_to(root)): {
            "bytes": p.stat().st_size,
            "sha256": digest(p.read_bytes()),
        }
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "inventory.json").write_text(json.dumps({"schema": 1, "files": files}))
    with pytest.raises(JournalError, match="sealed"):
        read_legacy(root, journal)
    report = inventory(root, journal)
    view = read_legacy(root, journal)
    assert report.station == view.station.height == 1
    assert view.replay(datetime.fromisoformat(doc.issued_at)) == doc.to_json().encode()
    assert journal.head("local") is None
    archive.write_text("{}")
    with pytest.raises(JournalError, match="changed source"):
        read_legacy(root, journal)


def test_guarded_retry_requires_every_fact_to_match(journal):
    a = Fact.json("a", "s", "first", {})
    b = Fact.json("b", "s", "second", {})
    c = Fact.json("c", "s", "third", {})
    expected = {"s": 0}
    committed = journal.commit([a, b], expected=expected)
    assert journal.commit([a, b], expected=expected) == committed
    for batch in ([a, c], [a, replace(b, kind="other")], [c]):
        with pytest.raises(ConflictError):
            journal.commit(batch, expected=expected)
    assert journal.verify() == 2


def test_redirected_create_fails_before_touch(tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(JournalError, match="redirected"):
        Journal.create(alias / "db", "runtime", "station")
    assert not (tmp_path / "db").exists()


@pytest.mark.parametrize("owner", ["runtime", "lab"])
def test_busy_reader_is_retryable(tmp_path, monkeypatch, owner):
    monkeypatch.setattr(journal_module, "_BUSY_TIMEOUT", 0.01)
    store = Journal.create(tmp_path / "db", owner, "station")
    fact = Fact.json("a", "s", "first", {})
    with store.connection(), pytest.raises(BusyError, match="busy"):
        store.commit([fact])
    assert store.position() == 0
    store.commit([fact])
    assert store.verify() == 1
    with (
        store.connection() as db,
        pytest.raises(sqlite3.OperationalError, match="no such table"),
    ):
        db.execute("SELECT * FROM missing")


def test_binding_recovers_hot_rollback_then_reopens_read_only(journal, tmp_path):
    journal.commit([Fact.json("committed", "s", "first", {})])
    binding = tmp_path / "binding"
    binding.write_text(json.dumps(journal.binding("shadow")))
    # A tiny page cache forces uncommitted dirty pages onto disk before
    # abrupt exit, so a read-only open really does require rollback.
    subprocess.run(  # noqa: S603 -- local interrupted writer fixture
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE identity SET generation=99")
db.execute("CREATE TABLE unfinished(payload BLOB)")
db.execute("INSERT INTO unfinished VALUES(zeroblob(1048576))")
os._exit(0)
""",
            str(journal.path),
        ],
        check=True,
        timeout=20,
    )
    assert journal.path.with_name(journal.path.name + "-journal").stat().st_size > 0
    assert Journal.bound(binding, "runtime", "shadow") == journal
    assert journal.verify() == 1
    with (
        journal.connection() as db,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        db.execute("UPDATE identity SET generation=2")


def _fixture(root, *, empty=False):
    path = root / "data/predict_history.parquet"
    archive = canonical_archive(path, document().issued_at)
    archive.parent.mkdir(parents=True)
    archive.write_text(document().to_json())
    path.with_suffix(".surrogate-issues.json").write_text("[]")
    rows = forecast_to_rows(document())
    (rows.clear() if empty else rows).write_parquet(path)
    return path, archive


def _freeze(root):
    files = {
        str(p.relative_to(root)): {
            "bytes": p.stat().st_size,
            "sha256": digest(p.read_bytes()),
        }
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "inventory.json").write_text(json.dumps({"schema": 1, "files": files}))


def test_seal_reopens_with_issue_gaps_and_equivalent_aliases(journal, tmp_path):
    root = tmp_path / "copy"
    path, archive = _fixture(root)
    equivalent = replace(document(), issued_at="2026-08-01T13:00:00+01:00")
    canonical_archive(path, equivalent.issued_at).write_text(equivalent.to_json())
    other = replace(document(), issued_at="2026-08-01T14:00:00+00:00")
    canonical_archive(path, other.issued_at).write_text(other.to_json())
    (archive.parent / ".DS_Store").write_bytes(b"ignored")
    (archive.parent / "nested").mkdir()
    (archive.parent / "nested" / "other.json").write_bytes(b"ignored")
    _freeze(root)
    report = inventory(root, journal)
    result = read_legacy(root, journal)
    assert list(report.findings.values()) == ["archive-only"]
    assert report.station == result.station.height == 1
    assert (
        result.replay(datetime.fromisoformat(document().issued_at))
        == archive.read_bytes()
    )
    assert [e.fact.kind for e in journal.scan()].count("preserved-source") == 2
    (archive.parent / "unlisted.json").write_bytes(b"{}")
    with pytest.raises(JournalError, match="membership"):
        read_legacy(root, journal)


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("corrupt", [True, False])
def test_ambiguous_alias_never_replayed(journal, tmp_path, empty, corrupt):
    root = tmp_path / "copy"
    path, _ = _fixture(root, empty=empty)
    other = replace(document(12.0), issued_at="2026-08-01T13:00:00+01:00")
    canonical_archive(path, other.issued_at).write_text(
        "{" if corrupt else other.to_json()
    )
    _freeze(root)
    report = inventory(root, journal)
    assert "conflicting-archives" in report.findings.values()
    result = read_legacy(root, journal)
    assert not result.documents
    assert result.station.is_empty()


def test_read_failure_can_resume_after_first_committed_batch(
    journal, tmp_path, monkeypatch
):
    root = tmp_path / "copy"
    path, _ = _fixture(root)
    for i in range(128):
        (root / f"before{i}").write_bytes(b"data")
    _freeze(root)
    check = legacy_inventory._check

    def interrupted(folder, name, info):
        if folder / name == path:
            raise PermissionError
        return check(folder, name, info)

    with monkeypatch.context() as patch:
        patch.setattr(legacy_inventory, "_check", interrupted)
        with pytest.raises(PermissionError):
            inventory(root, journal)
    assert journal.position() == 128
    with pytest.raises(JournalError, match="sealed"):
        read_legacy(root, journal)
    assert inventory(root, journal).station == 1
    assert read_legacy(root, journal).station.height == 1


def test_station_join_and_replay_use_the_verified_bytes(journal, tmp_path, monkeypatch):
    root = tmp_path / "copy"
    path, archive = _fixture(root)
    _freeze(root)
    inventory(root, journal)
    original = legacy_inventory._check

    def change_after_check(folder, name, info):
        raw = original(folder, name, info)
        if folder / name == path:
            forecast_to_rows(document(99.0)).write_parquet(path)
        elif folder / name == archive:
            archive.write_text(document(99.0).to_json())
        else:
            (folder / name).write_text(json.dumps([document().issued_at]))
        return raw

    monkeypatch.setattr(legacy_inventory, "_check", change_after_check)
    result = read_legacy(root, journal)
    assert (
        result.station["y_pred"].to_list() == result.local["y_pred"].to_list() == [10.0]
    )
    assert (
        result.replay(datetime.fromisoformat(document().issued_at))
        == document().to_json().encode()
    )
    with pytest.raises(ConflictError, match="changed source"):
        read_legacy(root, journal)
