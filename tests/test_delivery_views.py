import json
from dataclasses import replace
from datetime import datetime

import pytest
from test_journal import document
from reports.test_publications import REMOTE, payload, receipt

from grounded_weather_forecast.delivery_views import (
    confirm_public,
    delivery,
    observe,
    views,
)
from grounded_weather_forecast.journal import Journal, JournalError


def test_reissue_and_cutoff(tmp_path):
    store = Journal.create(tmp_path / "db", "runtime", "station")
    for n, value in enumerate([10.0, 11.0, 10.0, 12.0], start=1):
        raw = document(value).to_json().encode()
        store.commit([delivery(str(n), raw, str(n))])
    old = views(store, through=3)
    assert old.local.height == 2
    assert old.station["serving_build"].to_list() == ["1"]
    assert (
        old.replay(datetime.fromisoformat(document().issued_at))
        == document().to_json().encode()
    )
    current = views(store)
    assert current.local.height == 3 and current.station["serving_build"].to_list() == [
        "4"
    ]
    assert current.differences(old.local, old.station, {}) == ("local", "station")
    surrogate = replace(document(), observation_source="neighbor:test")
    store.commit([delivery("5", surrogate.to_json().encode(), "5")])
    assert views(store).station.is_empty()


def test_shadow_failure_isolated_and_holds_excluded(tmp_path, caplog):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    path = tmp_path / "binding"
    target = tmp_path / "output"
    target.write_text(document().to_json())
    observe(path, document(), target, "predict")
    assert "Shadow capture failed" in caplog.text
    path.write_text(
        json.dumps(
            {
                "purpose": "shadow",
                "path": str(db.path),
                "station": db.station,
                "generation": db.generation,
                "database_id": db.database_id,
            }
        )
    )
    for action, value in (
        ("predict", 10.0),
        ("held_last_good", 11.0),
        ("predict", 12.0),
    ):
        observe(path, document(value), target, action)
    assert [e.fact.kind for e in db.scan()] == ["emitted", "held", "unconfirmed"]
    assert views(db).local.is_empty() and views(db, shadow=True).local.height == 1


def test_public_requires_valid_receipt(tmp_path):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    record = receipt(payload())
    with pytest.raises(JournalError):
        confirm_public(db, REMOTE, "data", record, source=b"wrong")
    assert db.position() == 0
    assert (
        confirm_public(db, REMOTE, "data", record)
        == confirm_public(db, REMOTE, "data", record)
        == 1
    )
    evidence = views(db)
    assert evidence.local.is_empty() and len(evidence.public) == 1
    assert json.loads(next(iter(evidence.public.values()))) == payload()
