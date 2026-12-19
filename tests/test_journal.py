import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import polars as pl
import pytest

from grounded_weather_forecast.journal import (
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
    b = replace(a, token="b")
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
        journal.commit([replace(b, token="c")], at=datetime(2026, 1, 1))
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
    other = replace(doc, issued_at="2026-08-01T13:00:00+01:00")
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
    assert report.rows == 1520 and report.distinct == 760 and report.station == 0
    assert "conflicting-archives" in report.findings.values()
    assert "pending-repair" in report.findings.values()
    assert report.findings["surrogate-index"] == "unknown"
    assert report.findings["data/served_forecasts/bad.json"]
    assert corrupt.read_bytes() == b"{"
    views = read_legacy(root, journal)
    assert views.local.height == 760 and views.station.is_empty()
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
