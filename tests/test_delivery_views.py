import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta

import polars as pl
import pytest
from reports.test_publications import ISSUE, REMOTE, payload, receipt
from test_journal import document

from grounded_weather_forecast import cli
from grounded_weather_forecast.delivery_views import (
    confirm_public,
    delivery,
    observe,
    views,
)
from grounded_weather_forecast.journal import Fact, Journal, JournalError, utc
from grounded_weather_forecast.serve import publish
from grounded_weather_forecast.serve.history import (
    append_history,
    load_history,
    read_station_history,
)
from grounded_weather_forecast.shadow_artifacts import EvidenceError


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
    issued = datetime.fromisoformat(document().issued_at)
    assert current.replay(issued, revision=2) == document(11.0).to_json().encode()
    assert old.attribution(issued).build == "1"
    assert current.attribution(issued).build == "4"
    with pytest.raises(JournalError):
        current.replay(issued, revision=0)
    assert current.verify("station", pl.DataFrame()).is_empty()
    assert current.local.height == 3
    assert current.station["serving_build"].to_list() == ["4"]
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
    assert len(views(db, shadow=True).pending) == 1
    with pytest.raises(JournalError):
        views(db, shadow=True).verify("local", pl.DataFrame())
    assert views(db).local.is_empty()
    assert views(db, shadow=True).local.height == 1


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
    assert evidence.local.is_empty()
    assert len(evidence.public) == 1
    assert not views(db, destination=(REMOTE, "different")).public
    assert not views(
        db, as_of=datetime.fromisoformat("2000-01-01T00:00:00+00:00")
    ).public
    assert json.loads(next(iter(evidence.public.values()))) == payload()


def test_receipt_validation_is_write_free_and_matches_archive_order(
    tmp_path, monkeypatch, caplog
):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    monkeypatch.setenv("GWF_RUNTIME_ROOT", str(tmp_path / "runtime"))
    first = payload(release="first")
    later = payload(published=ISSUE + timedelta(hours=1), release="held")
    tie = payload(release="tie")
    invalid = receipt(payload(), "0" * 40) | {"forecast_sha256": "0" * 64}
    with pytest.raises(EvidenceError):
        confirm_public(db, REMOTE, "data", invalid)
    # A malformed old candidate must not suppress the first valid push.
    db.commit([Fact.json("bad", "public", "receipt", invalid)])
    for commit, doc in (("b", tie), ("a", first), ("c", later)):
        confirm_public(db, REMOTE, "data", receipt(doc, commit * 40))
    assert not (tmp_path / "runtime").exists()
    assert views(db).public == {utc(ISSUE): json.dumps(first).encode()}
    assert "Rejected public receipt" in caplog.text
    assert views(db, through=2).protected == {"tie"}


def test_all_receipts_protect_releases_even_if_filtered(tmp_path):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    confirm_public(db, REMOTE, "data", receipt(payload(release="prod")))
    confirm_public(
        db,
        REMOTE,
        "staging",
        receipt(payload(release="staged")) | {"branch": "staging"},
    )
    with pytest.raises(JournalError, match="destination"):
        views(db)
    for result in (
        views(db, destination=(REMOTE, "data")),
        views(db, as_of=ISSUE),
        views(db, local_only=True),
    ):
        assert result.protected == {"prod", "staged"}
    assert not views(db, local_only=True).public
    assert not views(db, as_of=ISSUE).public
    assert views(db, through=1).protected == {"prod"}


def test_replay_and_scoring_keep_independent_revisions(tmp_path):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    path = tmp_path / "history.parquet"
    initial = document()
    update = replace(initial, status="degraded", status_reason="metadata change")
    corrected = document(11.0)
    issue = datetime.fromisoformat(initial.issued_at)
    for n, item in enumerate([initial, update, corrected, update], 1):
        build = f"b{n}"
        append_history(item, path, serving_build=build)
        db.commit([delivery(str(n), item.to_json().encode(), build)])
        result = views(db)
        assert (
            result.differences(load_history(path), read_station_history(path), {}) == ()
        )
        assert result.replay(issue) == item.to_json().encode()
    assert len(result.revisions[utc(issue)]) == 2
    assert result.attribution(issue).build == "b1"
    for version, item in enumerate([initial, update, corrected], 1):
        assert result.replay(issue, revision=version) == item.to_json().encode()


def test_compare_normalizes_group_order_and_instants_only(tmp_path):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    for n in range(3):
        item = replace(document(), issued_at=(ISSUE + timedelta(hours=n)).isoformat())
        db.commit([delivery(str(n), item.to_json().encode(), "build")])
    confirm_public(db, REMOTE, "data", receipt(payload()))
    result = views(db)
    public = {ISSUE.isoformat(): json.dumps(payload()).encode()}
    assert (
        result.differences(result.local.reverse(), result.station.reverse(), public)
        == ()
    )
    duplicate = pl.concat([result.station.head(2), result.station.head(1)])
    assert result.differences(result.local, duplicate, public) == ("station",)
    assert result.differences(result.local, result.station, public | result.public) == (
        "public",
    )
    assert result.differences(result.local, result.station, {"bad time": b"bogus"}) == (
        "public",
    )


@pytest.mark.parametrize("command", ["predict", "publish"])
def test_import_failure_cannot_interrupt_writer(
    command, tmp_path, la_config, monkeypatch, capsys
):
    target = tmp_path / "forecast.json"
    monkeypatch.setattr(cli, "_forecast_document", lambda *_args, **_kwargs: document())
    monkeypatch.setattr(publish, "schedule_recovery", lambda *_args, **_kwargs: False)
    monkeypatch.setitem(sys.modules, "grounded_weather_forecast.delivery_views", None)
    assert (
        cli.main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                command,
                "--out",
                str(target),
                "--shadow-journal",
                str(tmp_path / "binding"),
            ]
        )
        == 0
    )
    assert "shadow capture failed" in capsys.readouterr().err
    assert target.read_bytes() == document().to_json().encode()
    active = json.loads((la_config.artifacts_dir / "active_release.json").read_bytes())
    assert active["output_path"] == str(target)
    assert load_history(la_config.predict.history_path).height == 1
    if command == "publish":
        assert (la_config.artifacts_dir / "latest_publish_attempt.json").exists()


def test_refused_dispatch_is_terminal(tmp_path):
    db = Journal.create(tmp_path / "db", "runtime", "station")
    db.commit(
        [
            Fact.json("a", "delivery/1", "dispatch", {}),
            Fact.json("b", "delivery/1", "refused", {}),
        ]
    )
    assert len(views(db, through=1).pending) == 1
    assert not views(db).pending
