import errno
import hashlib
import inspect
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

import polars as pl
import pytest
from conftest import utc, write_config

from grounded_weather_forecast import cli as cli_module
from grounded_weather_forecast import evaluation as evaluation_module
from grounded_weather_forecast.cli import main
from grounded_weather_forecast.evaluation import (
    activate_served_document,
    active_release_path,
)
from grounded_weather_forecast.reports.alerts import AlertInputs, evaluate_alerts
from grounded_weather_forecast.reports.verification import (
    cohort_quality,
    compare_to_backtest,
    scored_history,
    verify_history,
)
from grounded_weather_forecast.runs import read_runs, runs_path
from grounded_weather_forecast.serve import history as history_module
from grounded_weather_forecast.serve import history_repairs as repairs_module
from grounded_weather_forecast.serve.history import (
    HISTORY_SCHEMA,
    ForecastArchiveConflictError,
    ForecastArchiveError,
    HistoryChangedError,
    HistoryDeferredError,
    append_history,
    collapse_repeated_rows,
    forecast_to_rows,
    load_archived_forecast,
    load_history,
    queued_repairs,
    read_station_history,
    station_history,
)
from grounded_weather_forecast.serve.history_repairs import (
    HistoryRepair,
    document_digest,
    pending_repairs,
)
from grounded_weather_forecast.serve.publish import publish_document
from grounded_weather_forecast.serve.schema import (
    DailyPoint,
    Forecast,
    HourlyPoint,
    MinutelyPoint,
)
from grounded_weather_forecast.storage import atomic_write_text

ISSUED = utc(2026, 3, 22, 17, 0)


def reissued(forecast, index):
    """The same served values from an issue ``index`` minutes earlier.

    Appending one document repeatedly adds nothing after the first time, so
    fixtures that need several cases serve them from distinct issues.
    """
    issued = datetime.fromisoformat(forecast.issued_at) - timedelta(minutes=index)
    return replace(forecast, issued_at=issued.isoformat())


def banded_high(forecast, high):
    """``forecast`` with a daily high of ``high`` inside a ±3 °C band."""
    day = replace(
        forecast.daily[0],
        values={"temp_max_c": high},
        quantiles={"temp_max_c": {"0.05": high - 3.0, "0.95": high + 3.0}},
    )
    return replace(forecast, daily=[day])


def make_forecast(temp=20.0):
    return Forecast(
        schema_version=1,
        issued_at=ISSUED.isoformat(),
        latitude=34.28,
        longitude=-117.17,
        dataset_fingerprint="abc123",
        sources=["nws"],
        observation_at=ISSUED.isoformat(),
        minutely=[MinutelyPoint(valid_time=ISSUED.isoformat(), minutes_ahead=1)],
        hourly=[
            HourlyPoint(
                valid_time=utc(2026, 3, 22, 18).isoformat(),
                lead_hours=1.0,
                lead_bucket="1-3h",
                values={"temp_c": temp, "wind_speed_ms": None},
                methods={"temp_c": "grounded_equal_weight"},
            )
        ],
        daily=[
            DailyPoint(
                date_local="2026-03-23",
                lead_days=1,
                values={"temp_max_c": 25.0},
                methods={"temp_max_c": "gbm"},
            )
        ],
        timezone="America/Los_Angeles",
    )


def test_override_provenance_is_optional_in_the_json():
    """A document with no override provenance stays byte-identical to one
    written before ``replaced_release_ids`` existed; a point with it keeps
    it through a round trip."""
    plain = make_forecast()
    assert "replaced_release_ids" not in plain.to_json()
    hour = replace(plain.hourly[0], replaced_release_ids={"temp_c": "r1"})
    marked = replace(plain, hourly=[hour])
    assert '"replaced_release_ids": {' in marked.to_json()
    assert Forecast.from_json(marked.to_json()) == marked


@pytest.mark.parametrize(
    "spelling",
    ["2026-03-22T10:00:00-07:00", "2026-03-22T22:30:00+05:30", "2026-03-22T17:00:00Z"],
)
def test_archive_lookup_accepts_legacy_spellings(tmp_path, spelling):
    path = tmp_path / "history.parquet"
    forecast = replace(make_forecast(), issued_at=spelling)
    append_history(forecast, path)
    directory = tmp_path / "served_forecasts"
    (canonical,) = directory.glob("*.json")
    assert canonical.name == "2026-03-22T17-00-00_00-00.json"
    assert load_archived_forecast(path, spelling).issued_at == spelling
    legacy = directory / (spelling.replace(":", "-").replace("+", "_") + ".json")
    canonical.rename(legacy)
    assert load_archived_forecast(path, ISSUED.isoformat()).issued_at == spelling
    stored = load_history(path)
    assert station_history(stored, path).height == stored.height


def test_a_replay_never_adds_served_cases(tmp_path, capsys):
    """A --now replay of the archive appended the old document again, stamped
    with the running build, so 24 replays made 24 current-build cases
    (2026-12-16 review)."""
    history = tmp_path / "history.parquet"
    write_config(tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n')
    append_history(make_forecast(), history, serving_build="served-build")
    before = history.read_bytes()
    args = [
        "--config",
        str(tmp_path / "config.toml"),
        "predict",
        "--now",
        ISSUED.isoformat(),
        "--out",
        "-",
    ]
    for _ in range(24):
        assert main(args) == 0
    assert "replayed the archived forecast" in capsys.readouterr().err
    assert history.read_bytes() == before
    assert set(load_history(history)["serving_build"]) == {"served-build"}


def test_appending_a_recorded_document_adds_nothing(tmp_path):
    path = tmp_path / "history.parquet"
    document = make_forecast()
    assert append_history(document, path, serving_build="first") == 2
    assert append_history(document, path, serving_build="second") == 0
    assert load_history(path)["serving_build"].to_list() == ["first", "first"]
    # A different document for the same instant is still recorded whole.
    assert append_history(make_forecast(21.0), path, serving_build="second") == 2


def archived(path):
    (archive,) = (path.parent / "served_forecasts").glob("*.json")
    return Forecast.from_json(archive.read_text())


def test_the_archive_holds_the_latest_document_after_a_reissue(tmp_path):
    """A reissue of an earlier document added no rows and left the archive
    holding the one between, so the live gate kept that one's rows
    (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    first, second = make_forecast(), make_forecast(21.0)
    assert append_history(first, path) == 2
    assert append_history(second, path) == 2
    assert append_history(first, path) == 0
    assert archived(path) == first
    # Each document is recorded whole, as revisions 1 and 2.
    assert load_history(path).height == 4
    kept = station_history(load_history(path), path)
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [20.0]
    assert kept["revision"].to_list() == [1, 1]


def test_a_revision_counts_each_unchanged_row_once(tmp_path):
    """A revision that changed only the hourly temperature recorded the daily
    high again; both copies matched the archive, so the live gate counted
    one case twice (2026-12-17 review). Keeping one copy instead stamped it
    with the revision's build, which kept it after the first document was
    restored, so build b2 was judged on b1's daily case (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    assert append_history(make_forecast(), path, serving_build="b1") == 2
    assert append_history(make_forecast(temp=21.0), path, serving_build="b2") == 2
    assert load_history(path).height == 4
    kept = station_history(load_history(path), path)
    assert kept.sort("product")["serving_build"].to_list() == ["b2", "b2"]
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [21.0]
    # Serving the first document again adds nothing, and its own rows count.
    assert append_history(make_forecast(), path, serving_build="b3") == 0
    restored = station_history(load_history(path), path)
    assert restored.sort("product")["serving_build"].to_list() == ["b1", "b1"]
    assert restored.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [20.0]


def test_restored_issues_give_the_revising_build_no_cases(tmp_path):
    """24 issues served by b1, revised by b2, then restored: b2 inherited
    every shared daily case and failed its current-build gate on b1's
    errors, while b1 kept none of them (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    for hour in range(24):
        issue = (ISSUED + timedelta(hours=hour)).isoformat()
        first = replace(make_forecast(), issued_at=issue)
        append_history(first, path, serving_build="b1")
        append_history(
            replace(make_forecast(21.0), issued_at=issue), path, serving_build="b2"
        )
        assert append_history(first, path, serving_build="b2") == 0
    kept = station_history(load_history(path), path)
    assert kept.height == 48
    assert kept["serving_build"].unique().to_list() == ["b1"]


def test_a_read_from_before_a_publish_credits_no_build(tmp_path):
    """A history read just before a publish, scored beside the archive that
    publish then wrote, matched no revision; the row match credited the
    older revision's build with the new document's unchanged daily row
    (2026-12-17 review). That read skips the issue; the next counts it."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    snapshot = load_history(path)
    append_history(make_forecast(21.0), path, serving_build="b")
    assert station_history(snapshot, path).is_empty()
    fresh = station_history(load_history(path), path)
    assert fresh["serving_build"].to_list() == ["b", "b"]
    assert fresh.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [21.0]


def test_a_publish_during_the_archive_reads_is_read_again(tmp_path, monkeypatch):
    """Legacy document A, then B for the same issue with only its hourly
    value changed, published after the history was loaded and before its
    archives were read: with no numbered revision in that snapshot, the row
    match credited A's build with B's unchanged daily row (2026-12-17
    review). The history is examined again after the archives are read, and
    the read repeats once it changed."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    load_history(path).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("revision")
    ).write_parquet(path)
    real_paths = history_module._archive_paths
    reads = []
    publishing = []

    def publish_first(history_path):
        if publishing:  # the publish's own archive listing
            return real_paths(history_path)
        reads.append(history_path)
        if len(reads) == 1:
            publishing.append(True)
            append_history(make_forecast(21.0), path, serving_build="b")
            publishing.clear()
        return real_paths(history_path)

    monkeypatch.setattr(history_module, "_archive_paths", publish_first)
    kept = read_station_history(path)
    assert len(reads) == 2
    assert kept["serving_build"].to_list() == ["b", "b"]
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [21.0]


def test_a_history_that_keeps_changing_is_not_scored(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    real_paths = history_module._archive_paths
    temps = iter(range(30, 40))
    publishing = []

    def publish_each_time(history_path):
        if not publishing:
            publishing.append(True)
            append_history(make_forecast(float(next(temps))), path)
            publishing.clear()
        return real_paths(history_path)

    monkeypatch.setattr(history_module, "_archive_paths", publish_each_time)
    with pytest.raises(HistoryChangedError, match="changed during each of 3 reads"):
        read_station_history(path)


def test_a_reissued_legacy_document_keeps_its_rows(tmp_path):
    """Legacy rows of document A, a revision B by the new writer, then A
    reissued: ``append_history`` takes A as recorded and appends nothing, so
    no numbered revision matches the archive. Skipping every such issue
    dropped it from station verification for good (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    load_history(path).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("revision")
    ).write_parquet(path)
    append_history(make_forecast(21.0), path, serving_build="b")
    assert append_history(make_forecast(), path, serving_build="c") == 0
    assert archived(path) == make_forecast()
    kept = station_history(load_history(path), path)
    assert kept["serving_build"].to_list() == ["a", "a"]
    assert kept["revision"].to_list() == [None, None]
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [20.0]


def test_rows_written_before_revisions_count_once(tmp_path):
    """History rows without a revision fall back to matching the archive row
    by row, each row once."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    append_history(make_forecast(21.0), path)
    append_history(make_forecast(), path)
    legacy = load_history(path).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("revision")
    )
    kept = station_history(legacy, path)
    assert kept.height == 2
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [20.0]


def test_a_document_differing_outside_its_rows_is_archived(tmp_path):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    explained = replace(make_forecast(), status_reason="provider outage")
    assert append_history(explained, path) == 0
    assert archived(path) == explained


def test_an_identical_retry_repairs_a_failed_archive_write(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    real_write = history_module._write_archive

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    with pytest.raises(HistoryDeferredError, match="No space.*; repair queued"):
        append_history(make_forecast(), path)
    assert load_history(path).height == 2
    assert not list((tmp_path / "served_forecasts").glob("*.json"))
    assert len(pending_repairs(path)) == 1
    monkeypatch.setattr(history_module, "_write_archive", real_write)
    assert append_history(make_forecast(), path) == 0
    assert archived(path) == make_forecast()
    assert station_history(load_history(path), path).height == 2
    assert pending_repairs(path) == ()


def test_a_reissue_of_the_archived_document_writes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    writes = []
    monkeypatch.setattr(
        history_module, "atomic_write_text", lambda *args, **_: writes.append(args)
    )
    monkeypatch.setattr(
        history_module, "atomic_write_parquet", lambda *args, **_: writes.append(args)
    )
    monkeypatch.setattr(
        history_module, "_write_archive", lambda *args, **_: writes.append(args)
    )
    assert append_history(make_forecast(), path) == 0
    assert writes == []


def test_predict_now_reports_conflicting_archive_paths(tmp_path, capsys):
    history = tmp_path / "history.parquet"
    write_config(tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n')
    original = make_forecast()
    append_history(original, history)
    directory = tmp_path / "served_forecasts"
    (canonical,) = directory.glob("*.json")
    alternate = directory / "2026-03-22T10-00-00-07-00.json"
    offset = "2026-03-22T10:00:00-07:00"
    alternate.write_text(replace(original, issued_at=offset).to_json())
    args = [
        "--config",
        str(tmp_path / "config.toml"),
        "predict",
        "--now",
        ISSUED.isoformat(),
        "--out",
        "-",
    ]
    assert main([*args, "--no-history"]) == 0
    assert Forecast.from_json(capsys.readouterr().out) == original

    alternate.write_text(replace(make_forecast(temp=25.0), issued_at=offset).to_json())
    archived = {path: path.read_bytes() for path in (history, canonical, alternate)}
    assert main(args) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "cannot predict: conflicting archived forecasts" in output.err
    assert all(
        value in output.err
        for value in (ISSUED.isoformat(), str(canonical), str(alternate))
    )
    assert {path: path.read_bytes() for path in archived} == archived


def test_the_next_predict_completes_a_deferred_history_with_its_build(
    tmp_path, monkeypatch, capsys
):
    """An archive read error after predict wrote and activated its document
    exited nonzero, so the hourly wrapper never published (2026-12-17
    review). Deferring it fixed that, but the wrapper ships through Open
    Sun's publisher, which appends nothing, so nothing retried the issue it
    shipped; the old test retried through ``publish``, which the wrapper
    never runs (2026-12-17 review). The document waits in the repair queue,
    and the next scheduled predict completes it exactly as served, under
    the build that served it."""
    history = tmp_path / "history.parquet"
    config = write_config(
        tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n'
    )
    append_history(make_forecast(), history)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    revised = make_forecast(21.0)
    later = replace(
        make_forecast(22.0), issued_at=(ISSUED + timedelta(hours=1)).isoformat()
    )
    documents = iter([revised, later])
    monkeypatch.setattr(
        cli_module, "_forecast_document", lambda *_, **__: next(documents)
    )
    monkeypatch.setattr(evaluation_module, "serving_identity", lambda: "build-a")
    real_read = history_module.read_regular_bytes

    def failing_read(target, signature):
        if Path(target) == canonical:
            raise OSError(5, "Input/output error")
        return real_read(target, signature)

    monkeypatch.setattr(history_module, "read_regular_bytes", failing_read)
    candidate = tmp_path / "candidate.json"
    base = ["--config", str(tmp_path / "config.toml")]
    assert main([*base, "predict", "--out", str(candidate)]) == 0
    err = capsys.readouterr().err
    assert "warning: history deferred: ForecastArchiveUnreadableError" in err
    assert "repair queued" in err
    shipped = candidate.read_text()
    assert Forecast.from_json(shipped) == revised
    active = json.loads(active_release_path(config.artifacts_dir).read_text())
    assert active["output_path"] == str(candidate.absolute())
    run = read_runs(runs_path(config)).filter(pl.col("command") == "predict")
    assert run["exit_code"].to_list() == [0]
    assert "repair queued" in run["error_detail"].item()
    (queued,) = pending_repairs(history)
    assert queued.serving_build == "build-a"
    assert queued.document == shipped
    assert archived(history) == make_forecast()

    # Open Sun publishes the candidate; nothing of ours runs until the next
    # hour's predict, under a new build.
    monkeypatch.setattr(history_module, "read_regular_bytes", real_read)
    monkeypatch.setattr(evaluation_module, "serving_identity", lambda: "build-b")
    assert main([*base, "predict", "--out", str(candidate)]) == 0
    out = capsys.readouterr().out
    assert (
        f"completed the queued history of {ISSUED.isoformat()} (build build-a)" in out
    )
    assert pending_repairs(history) == ()
    assert canonical.read_text() == shipped
    rows = load_history(history)
    assert rows.filter(pl.col("revision") == 2)["serving_build"].unique().to_list() == [
        "build-a"
    ]
    assert rows.filter(pl.col("issued_at") == ISSUED + timedelta(hours=1))[
        "serving_build"
    ].unique().to_list() == ["build-b"]
    kept = station_history(rows, history).filter(pl.col("issued_at") == ISSUED)
    assert kept["serving_build"].unique().to_list() == ["build-a"]
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [21.0]


def test_a_document_waits_behind_an_earlier_queued_one_of_its_issue(
    tmp_path, monkeypatch
):
    """A late retry must never replace a newer revision of its issue
    (2026-12-17 review): while an earlier document for the issue stays
    queued, a newer one queues behind it, and both complete in order."""
    path = tmp_path / "history.parquet"
    real_write = history_module._write_archive

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    with pytest.raises(HistoryDeferredError, match="No space"):
        append_history(make_forecast(), path, serving_build="a")
    with pytest.raises(HistoryDeferredError, match="awaits repair; repair queued"):
        append_history(make_forecast(21.0), path, serving_build="b")
    assert load_history(path)["revision"].to_list() == [1, 1]
    assert [repair.serving_build for repair in pending_repairs(path)] == ["a", "b"]

    monkeypatch.setattr(history_module, "_write_archive", real_write)
    other = replace(
        make_forecast(), issued_at=(ISSUED + timedelta(hours=1)).isoformat()
    )
    seen = []
    assert append_history(other, path, serving_build="c", notify=seen.append) == 2
    assert len(seen) == 2
    assert pending_repairs(path) == ()
    assert load_archived_forecast(path, ISSUED.isoformat()) == make_forecast(21.0)
    rows = load_history(path).filter(pl.col("issued_at") == ISSUED)
    assert rows.select("revision", "serving_build").unique().sort(
        "revision"
    ).rows() == [
        (1, "a"),
        (2, "b"),
    ]


def test_a_queued_repair_never_replaces_a_newer_revision(tmp_path, monkeypatch):
    """A writer outside the queue that records a newer document for the
    issue supersedes the queued one: completing it would replace the newer
    archive."""
    path = tmp_path / "history.parquet"
    real_write = history_module._write_archive

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    with pytest.raises(HistoryDeferredError):
        append_history(make_forecast(), path, serving_build="a")
    monkeypatch.setattr(history_module, "_write_archive", real_write)
    # A writer that does not drain the queue (an older build) records a
    # newer document for the issue.
    monkeypatch.setattr(history_module, "_complete_repairs", lambda *_: set())
    assert append_history(make_forecast(21.0), path, serving_build="z") == 2
    monkeypatch.undo()
    seen = []
    other = replace(
        make_forecast(), issued_at=(ISSUED + timedelta(hours=1)).isoformat()
    )
    append_history(other, path, notify=seen.append)
    assert seen == [_dropped()]
    assert pending_repairs(path) == ()
    assert load_archived_forecast(path, ISSUED.isoformat()) == make_forecast(21.0)


def _dropped():
    return (
        f"dropped the queued history of {ISSUED.isoformat()}: a document served "
        "outside the queue replaced its archive after it was queued"
    )


def _completed(build="a"):
    return f"completed the queued history of {ISSUED.isoformat()} (build {build})"


def _recorded_only(settling):
    return (
        f"recorded the queued history of {_issue()} without archiving it:"
        f" {settling.path.name}, served after it with nothing served since,"
        " archives the issue"
    )


def _follow(held, entry, *, keep=False):
    """Merge into ``entry`` the JSON the hold message gives: the first to
    complete it, the second to keep the archive."""
    complete, keep_archive = (
        json.loads(fragment) for fragment in re.findall(r'\{"[^{}]*\}', held)
    )
    raw = json.loads(entry.path.read_text())
    entry.path.write_text(json.dumps(raw | (keep_archive if keep else complete)))


def _digest(forecast):
    return document_digest(forecast.to_json())


def _fail_archive_once(monkeypatch, path, forecast, build="a"):
    real_write = history_module._write_archive

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    with pytest.raises(HistoryDeferredError):
        append_history(forecast, path, serving_build=build)
    monkeypatch.setattr(history_module, "_write_archive", real_write)


def _next_hour(path):
    seen = []
    other = replace(
        make_forecast(), issued_at=(ISSUED + timedelta(hours=1)).isoformat()
    )
    append_history(other, path, serving_build="a", notify=seen.append)
    return seen


def test_a_queued_reissue_of_an_earlier_revision_completes(tmp_path, monkeypatch):
    """A document served again after a newer one of its issue is the last
    served, though its rows are an older revision's: its queued archive
    completes, and nothing newer was recorded after it."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    append_history(make_forecast(21.0), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast())
    # The archive held the newer document when this one was queued.
    assert pending_repairs(path)[0].archive_before == _digest(make_forecast(21.0))
    assert _next_hour(path) == [_completed()]
    assert pending_repairs(path) == ()
    assert load_archived_forecast(path, ISSUED.isoformat()) == make_forecast()
    history = load_history(path)
    assert history.filter(pl.col("issued_at") == ISSUED)["revision"].max() == 2
    station = station_history(history, path).filter(pl.col("issued_at") == ISSUED)
    assert station["revision"].unique().to_list() == [1]


def test_a_reissue_queued_behind_its_issue_completes_after_it(tmp_path, monkeypatch):
    """A document queued behind an earlier entry of its issue completes after
    it, even as an older revision's rows: the archive then holds the document
    of the entry ahead of it."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    monkeypatch.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
    _fail_archive_once(monkeypatch, path, make_forecast())
    monkeypatch.undo()
    assert [repair.archive_before for repair in pending_repairs(path)] == [
        _digest(make_forecast()),
        _digest(make_forecast()),
    ]
    assert _next_hour(path) == [_completed(), _completed()]
    assert load_archived_forecast(path, ISSUED.isoformat()) == make_forecast()


def _issue():
    return history_module._issue_key(ISSUED.isoformat())


def _older_writer(monkeypatch, forecast, path, build="old"):
    """Serve ``forecast`` as a build without the queue would: it neither
    completes queued documents nor queues its own."""
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: set())
        append_history(forecast, path, serving_build=build)


def _archived(path):
    return load_archived_forecast(path, ISSUED.isoformat())


def test_a_listing_error_queues_the_document_under_the_lock(tmp_path, monkeypatch):
    """A queue listing that failed released the history lock before the
    document was queued, so another writer recorded and archived the issue
    in between, and the next drain replaced its archive with the older
    document (2026-12-18 review). It is queued while the lock is held."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    held: list[bool] = []
    real_lock = history_module.locked_path

    @contextmanager
    def tracked(target, *args, **kwargs):
        with real_lock(target, *args, **kwargs):
            held.append(True)
            try:
                yield
            finally:
                held.pop()

    monkeypatch.setattr(history_module, "locked_path", tracked)
    real_pending = history_module.pending_repairs
    listings = iter([OSError(5, "Input/output error")])

    def flaky(history_path):
        if (error := next(listings, None)) is not None:
            raise error
        return real_pending(history_path)

    monkeypatch.setattr(history_module, "pending_repairs", flaky)
    real_queue = history_module.queue_repair
    later = make_forecast(22.0)
    queued_while_held: list[bool] = []

    def queue(*args, **kwargs):
        queued_while_held.append(bool(held))
        if not held:  # another writer takes the released lock first
            append_history(later, path, serving_build="b")
        return real_queue(*args, **kwargs)

    monkeypatch.setattr(history_module, "queue_repair", queue)
    served = make_forecast(21.0)
    with pytest.raises(HistoryDeferredError, match="repair queued"):
        append_history(served, path, serving_build="a")
    if queued_while_held == [True]:
        append_history(later, path, serving_build="b")
    _next_hour(path)
    assert queued_while_held == [True]
    assert _archived(path) == later


def test_a_queue_that_cannot_be_listed_queues_nothing(tmp_path, monkeypatch):
    """Placed by the clock alone when the queue could not be listed, a
    document landed ahead of an older one after the clock stepped back, and
    the older one was archived last (2026-12-18 review). Nothing is queued,
    and the run says so, which raises the red alert."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (queued,) = pending_repairs(path)

    def unlistable(_path):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "pending_repairs", unlistable)
        patched.setattr(repairs_module.time, "time_ns", lambda: 1)
        with pytest.raises(HistoryDeferredError) as raised:
            append_history(make_forecast(22.0), path, serving_build="a")
    assert not raised.value.queued
    assert str(raised.value).endswith(
        "; repair not queued: the repair queue could not be listed:"
        " OSError: [Errno 5] Input/output error"
    )
    assert pending_repairs(path) == (queued,)


def test_a_clock_stepped_back_keeps_the_publication_order(tmp_path, monkeypatch):
    """Listed under the lock, the queue places a later document after every
    entry, whatever the clock says."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    clock = iter([2_000, 1_000])
    monkeypatch.setattr(repairs_module.time, "time_ns", lambda: next(clock))
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    monkeypatch.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
    _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    monkeypatch.undo()
    assert [repair.sequence for repair in pending_repairs(path)] == [2_000, 2_001]
    assert _next_hour(path) == [_completed(), _completed()]
    assert _archived(path) == make_forecast(22.0)


def test_a_seeded_alias_is_not_an_outside_writer(tmp_path, monkeypatch):
    """An issue archived only under a legacy alias queued as absent; a retry
    seeded the canonical name with the alias, then failed to replace it, and
    the next took the seed for an outside writer and dropped the queued
    document (2026-12-18 review). The alias stands for the archive."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda _raw: None)
    served = make_forecast(21.0)
    real_write = history_module._write_archive
    failing = {"every write": True}

    def full_disk(text, target, *hook):
        if failing["every write"] or text == served.to_json():
            raise OSError(28, "No space left on device")
        real_write(text, target, *hook)

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    with pytest.raises(HistoryDeferredError, match="repair queued"):
        append_history(served, path, serving_build="a")
    (queued,) = pending_repairs(path)
    assert queued.archive_before == hashlib.sha256(alias.read_bytes()).hexdigest()
    # The retry seeds the canonical name, retires the alias, then fails.
    failing["every write"] = False
    assert _next_hour(path) == [
        f"held back the queued history of {_issue()}:"
        " OSError: [Errno 28] No space left on device"
    ]
    assert not alias.exists()
    monkeypatch.setattr(history_module, "_write_archive", real_write)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == served


def _as_round_11(entry):
    """Rewrite ``entry`` as round 11 (513dfb5) queued it: that build
    fingerprinted the canonical name alone, so an issue archived only under
    an alias was absent."""
    raw = json.loads(entry.path.read_text())
    raw.pop("archive_scope", None)
    raw.pop("records_outcome", None)
    entry.path.write_text(json.dumps(raw | {"archive_before": "absent"}))


@pytest.mark.parametrize("seed_fails", [False, True])
def test_a_round_11_entry_beside_a_legacy_alias_completes(
    tmp_path, monkeypatch, seed_fails
):
    """Round 11 queued an issue archived only under a legacy alias as absent;
    this build read the alias there, took it for an outside writer and
    dropped the queued document (2026-12-18 review). The entry is rebased
    on the alias before a seed deletes it, so a seed that then fails to
    replace it keeps the entry too."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda _raw: None)
    alias_digest = hashlib.sha256(alias.read_bytes()).hexdigest()
    served = make_forecast(21.0)
    _fail_archive_once(monkeypatch, path, served)
    (queued,) = pending_repairs(path)
    _as_round_11(queued)
    if seed_fails:
        real_write = history_module._write_archive

        def full_disk(text, target, *hook):
            if text == served.to_json():
                raise OSError(28, "No space left on device")
            real_write(text, target, *hook)

        with monkeypatch.context() as patched:
            patched.setattr(history_module, "_write_archive", full_disk)
            assert _next_hour(path) == [
                f"held back the queued history of {_issue()}:"
                " OSError: [Errno 28] No space left on device"
            ]
        assert not alias.exists()
        assert pending_repairs(path)[0].archive_before == alias_digest
    else:
        assert pending_repairs(path)[0].archive_before == "absent"
    assert _next_hour(path) == [_completed()]
    assert pending_repairs(path) == ()
    assert _archived(path) == served


def _round_11_seed(path, alias):
    """What a round-11 retry did before its write failed: copy the legacy
    file to the canonical name and delete it."""
    canonical = path.parent / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    canonical.write_bytes(alias.read_bytes())
    alias.unlink()
    return canonical


@pytest.mark.parametrize("changed_by", ["round-11 retry", "older build"])
def test_a_round_11_entry_whose_archive_changed_waits_flagged(
    tmp_path, monkeypatch, changed_by
):
    """A round-11 retry that copied the legacy file to the canonical name and
    then failed looks like another build serving the issue: dropping it lost
    the queued document (2026-12-18 review). Neither is dropped; the entry
    waits for an operator, who can complete it."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda _raw: None)
    served = make_forecast(21.0)
    _fail_archive_once(monkeypatch, path, served)
    (queued,) = pending_repairs(path)
    _as_round_11(queued)
    if changed_by == "round-11 retry":
        canonical = _round_11_seed(path, alias)
    else:
        _older_writer(monkeypatch, make_forecast(19.0), path)
        (canonical,) = (path.parent / "served_forecasts").glob("*.json")
    current = hashlib.sha256(canonical.read_bytes()).hexdigest()
    (held,) = _next_hour(path)
    assert held.startswith(
        f"held back the queued history of {_issue()}: AmbiguousRepairError:"
        f" {queued.path.name} was queued before legacy-named archives were tracked"
    )
    assert f'"archive_before": "{current}"' in held
    (entry,) = queued_repairs(path)
    assert entry.document == served.to_json()
    assert entry.last_error == held.split(": ", 1)[1]
    _follow(held, entry)  # the operator completes it
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == served


def test_a_round_11_entry_is_rebased_before_the_seed(tmp_path, monkeypatch):
    """The entry names the alias's digest before the seed deletes the alias,
    or a crash between them left nothing to recognise the seed by."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda _raw: None)
    alias_digest = hashlib.sha256(alias.read_bytes()).hexdigest()
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (queued,) = pending_repairs(path)
    _as_round_11(queued)
    seen: list[str | None] = []
    real_retire = history_module._retire_equivalent_aliases

    def note_the_entry(*args):
        seen.extend(entry.archive_before for entry in pending_repairs(path))
        return real_retire(*args)

    monkeypatch.setattr(history_module, "_retire_equivalent_aliases", note_the_entry)
    assert _next_hour(path) == [_completed()]
    assert seen[0] == alias_digest


def _corrupt(raw):
    raw["hourly"] = "unreadable"


def test_a_round_11_entry_is_not_rebased_on_a_corrupt_legacy_file(
    tmp_path, monkeypatch
):
    """The rebase took the legacy file's raw digest: a repair then completed
    beside the corrupt file, and the issue's archive stayed unusable
    (2026-12-18 review). The archive reader validates it first."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, _corrupt)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (queued,) = pending_repairs(path)
    _as_round_11(queued)
    (held,) = _next_hour(path)
    assert held.startswith(
        f"held back the queued history of {_issue()}: ForecastArchiveError:"
        f" invalid archived forecast at {alias}"
    )
    (entry,) = queued_repairs(path)
    assert (entry.archive_before, entry.archive_scope) == ("absent", None)
    assert not (path.parent / "served_forecasts" / _CANONICAL).exists()


_CANONICAL = "2026-03-22T17-00-00_00-00.json"


def test_a_repair_completes_only_when_its_archive_reads_back(tmp_path, monkeypatch):
    """Beside a corrupt legacy file, a repair wrote the canonical document,
    reported completion and removed its entry, though the issue's archive
    could not be read (2026-12-18 review). It waits until it can."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, _corrupt)
    served = make_forecast(21.0)
    _fail_archive_once(monkeypatch, path, served)
    (held,) = _next_hour(path)
    assert held.startswith(
        f"held back the queued history of {_issue()}: ForecastArchiveError:"
    )
    assert len(queued_repairs(path)) == 1
    with pytest.raises(ForecastArchiveError):
        _archived(path)
    alias.unlink()  # the operator removes the corrupt file
    assert _next_hour(path) == [_completed()]
    assert queued_repairs(path) == ()
    assert _archived(path) == served


def test_a_read_only_queue_keeps_its_cause_beside_it(tmp_path, monkeypatch):
    """A queue directory that refused both the removal and the note left the
    alert on the error from when the entry was queued (2026-12-18 review).
    The note goes beside the queue, and the alert reads it. The archive is
    not written either: a write the entry cannot note first would look like
    another build's once interrupted (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    queue = path.parent / "history_repairs"
    queue.chmod(0o500)
    try:
        seen = _next_hour(path)
    finally:
        queue.chmod(0o700)
    (held,) = seen
    assert held.startswith(
        f"held back the queued history of {_issue()}: PermissionError:"
    )
    assert _archived(path) == make_forecast()
    (entry,) = queued_repairs(path)
    assert (entry.last_error, entry.outcome) == (None, None)
    (noted,) = repairs_module.with_held_back_notes(path, queued_repairs(path))
    assert noted.last_error == held.split(": ", 1)[1]
    alerts = evaluate_alerts(
        AlertInputs(
            config=write_config(tmp_path),
            now=ISSUED + timedelta(hours=2),
            history_repairs=(noted,),
        )
    )
    (pending,) = [alert for alert in alerts if alert.panel_id == "serving-history"]
    assert f"held back {noted.last_tried_at}: PermissionError" in pending.message
    # Writable again, the entry runs once more, as the newest document
    # applied, records its outcome and leaves.
    assert _next_hour(path) == [_completed()]
    assert queued_repairs(path) == ()


def test_a_later_entry_starts_without_an_earlier_entry_s_note(tmp_path, monkeypatch):
    """Keyed by issue, a note an earlier entry left beside the queue showed
    on a later entry of the issue (2026-12-18 review). Notes are keyed by
    entry and retired with it."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    queue = path.parent / "history_repairs"
    queue.chmod(0o500)
    try:
        _next_hour(path)
    finally:
        queue.chmod(0o700)
    notes = path.parent / repairs_module.HELD_BACK_NOTES
    (earlier,) = queued_repairs(path)
    assert list(json.loads(notes.read_text())) == [earlier.path.name]
    assert _next_hour(path) == [_completed()]
    assert not notes.exists()
    _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    (later,) = repairs_module.with_held_back_notes(path, queued_repairs(path))
    assert later.last_error is None
    # A note left by an entry that is gone is retired by the next drain.
    notes.write_text(
        json.dumps({earlier.path.name: {"last_error": "old", "last_tried_at": "t"}})
    )
    assert _next_hour(path) == [_completed()]
    assert not notes.exists()
    # So is one beside an empty queue, as an issue-keyed note of the first
    # version may be.
    notes.write_text(
        json.dumps({_issue(): {"last_error": "old", "last_tried_at": "t"}})
    )
    assert _next_hour(path) == []
    assert not notes.exists()


def test_entries_completed_together_survive_a_failed_cleanup(tmp_path, monkeypatch):
    """Two entries of an issue completed, the first could not be removed,
    and the next drain took the later document in the archive for an
    outside writer: a round-11 pair then waited for good, and a newer pair
    reported its first entry dropped (2026-12-18 review). Every document of
    the issue's entries is expected."""
    path = tmp_path / "history.parquet"
    # Nothing archived yet: both entries are queued as absent.
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    assert [entry.archive_before for entry in pending_repairs(path)] == [
        "absent",
        "absent",
    ]
    real_remove = history_module.remove_repair
    failures = iter([PermissionError(13, "Permission denied")])

    def once(repair):
        if (error := next(failures, None)) is not None:
            raise error
        real_remove(repair)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "remove_repair", once)
        assert _next_hour(path)[:2] == [_completed(), _completed()]
    assert [entry.outcome for entry in queued_repairs(path)] == [
        "completed",
        "completed",
    ]
    assert _archived(path) == make_forecast(22.0)
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert queued_repairs(path) == ()
    assert _archived(path) == make_forecast(22.0)
    history = load_history(path).filter(pl.col("issued_at") == ISSUED)
    assert history["revision"].max() == 2


def _without_outcomes(path):
    """Rewrite the queue as a build that records no outcome left it."""
    for entry in queued_repairs(path):
        raw = json.loads(entry.path.read_text())
        for key in ("outcome", "outcome_at", "records_outcome"):
            raw.pop(key, None)
        entry.path.write_text(json.dumps(raw))


def _set_on_queue(path, **fields):
    for entry in queued_repairs(path):
        raw = json.loads(entry.path.read_text())
        entry.path.write_text(json.dumps(raw | fields))


def test_a_finished_pair_from_a_build_without_outcomes_waits(tmp_path, monkeypatch):
    """#239 completed B and then A again over an issue archived as A, and
    could not remove them; the next build took A for B's baseline, rewrote
    the archive to B, and left it there when A's write failed (2026-12-18
    review). Two or more entries without outcomes wait for an operator."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast())
    with monkeypatch.context() as patched:
        _first_removal_fails(patched)
        _next_hour(path)
    _without_outcomes(path)
    settled = _settled(path)
    assert _archived(path) == make_forecast()
    written: list[str] = []
    real_write = history_module._write_archive
    archived_first = make_forecast().to_json()

    def first_document_fails(text, target, *hook):
        if Path(target).name.startswith("2026-03-22T17"):
            written.append(text)
            if text == archived_first:
                raise OSError(5, "Input/output error")
        real_write(text, target, *hook)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_write_archive", first_document_fails)
        (held,) = _next_hour(path)
    assert held.startswith(
        f"held back the queued history of {_issue()}: 2 entries were queued by an"
        ' earlier build, before entries were marked "records_outcome"'
    )
    assert written == []
    assert _settled(path) == settled
    # They ran: the operator records that, and the next drain removes them.
    _set_on_queue(path, outcome="completed")
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert _settled(path) == settled


def test_a_round_11_pair_waits_until_marked_to_run(tmp_path, monkeypatch):
    """Two round-11 entries may have run already, unrecorded; once the
    operator marks them as not run, they complete."""
    path = tmp_path / "history.parquet"
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    for entry in pending_repairs(path):
        _as_round_11(entry)
    (held,) = _next_hour(path)[-1:]
    assert 'before entries were marked "records_outcome"' in held
    assert "at most the first of these ran" in held
    assert 'set "records_outcome": true on each' in held
    assert len(queued_repairs(path)) == 2
    _set_on_queue(path, records_outcome=True)
    assert _next_hour(path) == [_completed(), _completed()]
    assert queued_repairs(path) == ()
    assert _archived(path) == make_forecast(22.0)


def _settled(path):
    """The issue's archive text and its revisions with their builds."""
    rows = load_history(path).filter(pl.col("issued_at") == ISSUED)
    revisions = rows.group_by("revision", "serving_build").len().sort("revision")
    archive = path.parent / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    return archive.read_bytes(), revisions.rows()


def _first_removal_fails(monkeypatch):
    real_remove = history_module.remove_repair
    failures = iter([PermissionError(13, "Permission denied")])

    def once(repair):
        if (error := next(failures, None)) is not None:
            raise error
        real_remove(repair)

    monkeypatch.setattr(history_module, "remove_repair", once)


def test_a_cleanup_retry_never_rewrites_the_archive(tmp_path, monkeypatch):
    """Two repairs completed and their removal failed; the retry ran the
    first again, rewrote the archive to it, and a failed write then left it
    there, so station evidence read the older revision (2026-12-18 review).
    An entry that ran never runs again."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _first_removal_fails(patched)
        _next_hour(path)
    settled = _settled(path)
    written: list[str] = []
    real_write = history_module._write_archive
    newest = make_forecast(22.0).to_json()

    def newest_fails(text, target, *hook):
        # As reported: rewriting the older document works, restoring the
        # newer one fails.
        if Path(target).name.startswith("2026-03-22T17"):
            written.append(text)
            if text == newest:
                raise OSError(5, "Input/output error")
        real_write(text, target, *hook)

    monkeypatch.setattr(history_module, "_write_archive", newest_fails)
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert written == []
    assert _settled(path) == settled
    assert _archived(path) == make_forecast(22.0)


def _queue_without_rows(monkeypatch, path, forecast):
    """Queue ``forecast`` before any of its rows are recorded: the history
    cannot be read."""
    real_load = history_module.load_history
    loads = iter([OSError(5, "Input/output error")])

    def flaky(history_path):
        if (error := next(loads, None)) is not None:
            raise error
        return real_load(history_path)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "load_history", flaky)
        with pytest.raises(HistoryDeferredError, match="repair queued"):
            append_history(forecast, path, serving_build="a")


def test_a_dropped_entry_stays_dropped_after_a_failed_cleanup(tmp_path, monkeypatch):
    """An older writer superseded A; the drain dropped A and completed B, and
    removal failed. The retry then recorded A as a revision after the newer
    ones (2026-12-18 review). The dropped outcome is kept."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _first_removal_fails(patched)
        assert _next_hour(path)[:2] == [_dropped(), _completed()]
    assert [entry.outcome for entry in queued_repairs(path)] == [
        "dropped",
        "completed",
    ]
    settled = _settled(path)
    assert [build for _, build, _ in settled[1]] == ["a", "old", "a"]
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert _settled(path) == settled
    assert queued_repairs(path) == ()


@pytest.mark.parametrize("queued", [False, True])
def test_a_notes_file_that_cannot_be_looked_up_defers_nothing(
    tmp_path, monkeypatch, queued
):
    """An I/O error looking up the optional notes file deferred a healthy
    append and queued it (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    if queued:
        _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    notes = path.parent / repairs_module.HELD_BACK_NOTES
    real_exists = Path.exists

    def unreadable(self, *args, **kwargs):
        if self == notes:
            raise OSError(5, "Input/output error")
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", unreadable)
    assert _next_hour(path) == ([_completed()] if queued else [])
    assert queued_repairs(path) == ()
    later = load_history(path).filter(pl.col("issued_at") > ISSUED)
    assert later.height > 0


def _removals_fail(monkeypatch):
    def undeletable(_repair):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(history_module, "remove_repair", undeletable)


@pytest.mark.parametrize("finished", ["completed", "dropped"])
def test_a_document_served_again_is_not_taken_for_a_finished_entry(
    tmp_path, monkeypatch, finished
):
    """A finished entry that could not be removed still matched a new
    publication of its document, which was then never queued: served again
    after an outside writer, it was lost when the entry left (2026-12-18
    review). Only an entry still to run is a retry of the same publication."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    if finished == "completed":
        _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    else:
        _queue_without_rows(monkeypatch, path, make_forecast(21.0))
        _older_writer(monkeypatch, make_forecast(19.0), path)
    with monkeypatch.context() as patched:
        _removals_fail(patched)
        _next_hour(path)
        assert [entry.outcome for entry in queued_repairs(path)] == [finished]
        if finished == "completed":
            _older_writer(monkeypatch, make_forecast(), path)
        with pytest.raises(HistoryDeferredError) as raised:
            append_history(make_forecast(21.0), path, serving_build="a")
    assert str(raised.value).endswith("repair queued")
    _next_hour(path)
    assert queued_repairs(path) == ()
    assert _archived(path) == make_forecast(21.0)
    rows = load_history(path).filter(pl.col("issued_at") == ISSUED)
    served = (pl.col("variable") == "temp_c") & (pl.col("y_pred") == 21.0)
    assert rows.filter(served).height > 0


def test_a_dropped_entry_ahead_archived_nothing(tmp_path, monkeypatch):
    """A was dropped and B waited on a failed archive write; an outside writer
    then served A, and B took A's document for its own queue's and replaced
    the newer archive (2026-12-18 review). Only a completed entry ahead
    wrote the archive."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    real_write = history_module._write_archive
    refused = make_forecast(22.0).to_json()

    def refuse_b(text, target, *hook):
        if text == refused:
            raise OSError(28, "No space left on device")
        real_write(text, target, *hook)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_write_archive", refuse_b)
        seen = _next_hour(path)
    assert seen[0] == _dropped()
    assert seen[1].startswith(f"held back the queued history of {_issue()}: OSError")
    _older_writer(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_a_malformed_outcome_holds_its_issue(tmp_path, monkeypatch):
    """Any string passed as an outcome, so a mistyped one made the next drain
    remove a pending entry without running it (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _set_on_queue(path, outcome="completd")
    (held,) = _next_hour(path)
    assert held.startswith(f"held back the queued history of {_issue()}: unusable")
    assert "outcome must be one of completed, dropped, recorded, not 'completd'" in held
    assert len(queued_repairs(path)) == 1
    assert _archived(path) == make_forecast()
    for entry in queued_repairs(path):
        raw = json.loads(entry.path.read_text())
        raw.pop("outcome")
        entry.path.write_text(json.dumps(raw))
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(21.0)


def test_the_repair_is_on_disk_before_its_outcome(tmp_path, monkeypatch):
    """The outcome was written durably after the history and the archive were
    swapped in without a flush, so a power loss could keep the outcome and
    lose the repair; the next drain then removed the entry (2026-12-18
    review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    synced: list[Path] = []
    at_outcome: list[list[Path]] = []
    real_sync = getattr(history_module, "flush_to_storage", None)
    real_outcome = history_module.record_outcome

    def tracked_sync(target):
        synced.append(Path(target))
        if real_sync is not None:
            real_sync(target)

    def tracked_outcome(*args, **kwargs):
        at_outcome.append(list(synced))
        real_outcome(*args, **kwargs)

    monkeypatch.setattr(history_module, "flush_to_storage", tracked_sync, raising=False)
    monkeypatch.setattr(history_module, "record_outcome", tracked_outcome)
    assert _next_hour(path)[0] == _completed()
    archive = path.parent / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    (before,) = at_outcome
    assert {path, archive, archive.parent, path.parent} <= set(before)


def test_a_document_served_again_is_not_taken_for_an_overtaken_entry(
    tmp_path, monkeypatch
):
    """An outside writer overtook a queued 21; its drop failed to flush, so
    the entry still looked pending when 21 was served again, which then
    kept that entry, and the next drain dropped it: 21 was lost (2026-12-18
    review). An entry is a retry only while the archive holds what it
    expects to replace."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    real_flush = history_module.flush_to_storage

    def failing(_target):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "flush_to_storage", failing)
        with pytest.raises(HistoryDeferredError) as raised:
            append_history(make_forecast(21.0), path, serving_build="a")
    assert str(raised.value).endswith("; repair queued")
    assert [entry.outcome for entry in queued_repairs(path)] == [None, None]
    monkeypatch.setattr(history_module, "flush_to_storage", real_flush)
    assert _next_hour(path) == [_dropped(), _completed()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def _served_again_unread(monkeypatch, path, forecast):
    """Serve ``forecast`` again while its archive cannot be read."""
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        patched.setattr(history_module, "_archive_state", lambda *_: None)
        with pytest.raises(HistoryDeferredError) as raised:
            append_history(forecast, path, serving_build="a")
    return raised.value


def _unresolved(path):
    dropped, held = _next_hour(path)  # the first entry expected 20
    assert dropped == _dropped()
    assert held.startswith(f"held back the queued history of {_issue()}:")
    assert "could not be read, so whether it came before or after" in held
    return held


@pytest.mark.parametrize("older_first", [False, True])
def test_a_document_served_again_unread_waits_for_an_operator(
    tmp_path, monkeypatch, older_first
):
    """With the archive unreadable, 21 served again is either a retry made
    before an older build served 19 (19 must stay) or a newer serving after
    it (21 must win), and the drain sees the same queue and archive either
    way. Queued with no baseline, the copy replaced 19 in the first order;
    taken for a retry, it was dropped and 19 stayed in the second
    (2026-12-18 reviews). It keeps the pending entry's baseline and waits."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    (pending,) = queued_repairs(path)
    if older_first:
        _older_writer(monkeypatch, make_forecast(19.0), path)
    deferred = _served_again_unread(monkeypatch, path, make_forecast(21.0))
    assert deferred.queued
    if not older_first:
        _older_writer(monkeypatch, make_forecast(19.0), path)
    first, copy = queued_repairs(path)
    assert (copy.archive_before, copy.baseline_unread) == (
        pending.archive_before,
        True,
    )
    held = _unresolved(path)
    assert _archived(path) == make_forecast(19.0)
    assert queued_repairs(path)[0].outcome == "dropped"
    current = _digest(make_forecast(19.0))
    assert f'"archive_before": "{current}"' in held
    if older_first:  # the operator knows 21 was served last
        _follow(held, copy)
        assert _next_hour(path) == [_completed()]
        assert _archived(path) == make_forecast(21.0)
    else:  # the operator keeps the archive
        _follow(held, copy, keep=True)
        assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
        assert _archived(path) == make_forecast(19.0)
    assert queued_repairs(path) == ()


def test_another_unread_retry_adds_nothing(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    again = _served_again_unread(monkeypatch, path, make_forecast(21.0))
    assert "repair already queued" in str(again)
    assert len(queued_repairs(path)) == 2


def test_an_unread_copy_completes_when_nothing_else_served(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    assert _next_hour(path) == [_completed(), _completed()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_a_later_serving_read_as_it_is_settles_an_unread_copy(tmp_path, monkeypatch):
    """20 archived, 21 queued, an older build served 19, then 21 was
    published while the archive could not be read, and once more after
    reads recovered: that last entry knows it followed 19, but the drain
    stopped at the unread copy ahead of it, and stations scored 19 under the
    older build while the published file held 21 (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()  # what publish records
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_archive_state", lambda *_: None)
        publish_document(make_forecast(21.0), target, path, now=ISSUED)
    publish_document(make_forecast(21.0), target, path, now=ISSUED)
    _, copy, last = queued_repairs(path)
    assert copy.baseline_unread
    assert (last.baseline_unread, last.archive_before) == (
        False,
        _digest(make_forecast(19.0)),
    )
    assert Forecast.from_json(target.read_text()) == make_forecast(21.0)
    # The copy records its rows, and the entry that settles it archives.
    recorded, completed = _next_hour(path)
    assert recorded == _recorded_only(last)
    assert completed == _completed(build)
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()
    issue = station_history(load_history(path), path).filter(
        pl.col("issued_at") == ISSUED
    )
    assert issue["serving_build"].unique().to_list() == [build]
    hourly = issue.filter(pl.col("product") == "hourly")
    assert hourly["y_pred"].to_list() == [21.0]


def _republished_as_bf1547e(monkeypatch, forecast, path):
    """Serve ``forecast`` as bf1547e does: past the queue, rewriting the
    archive even when it holds the same bytes."""
    _older_writer(monkeypatch, forecast, path)
    canonical = (
        path.parent / "served_forecasts" / history_module._archive_name(_issue())
    )
    before = canonical.stat().st_mtime_ns
    staged = canonical.with_name(f"{canonical.name}.staged")
    staged.write_bytes(forecast.to_json().encode("utf-8"))
    staged.replace(canonical)
    os.utime(canonical, ns=(before, before + 1_000_000_000))


def _unread_then(monkeypatch, path, target, later):
    """20 archived, 21 queued, an older build serves 19, 21 is published
    while the archive cannot be read, then ``later`` once reads recover."""
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_archive_state", lambda *_: None)
        publish_document(make_forecast(21.0), target, path, now=ISSUED)
    publish_document(later, target, path, now=ISSUED)


def test_a_byte_identical_republication_keeps_an_unread_copy_waiting(
    tmp_path, monkeypatch
):
    """After the later 21 was queued, the older build published 19 again,
    byte for byte: readers had 19, and settling on the later entry's digest
    archived 21 for stations (2026-12-18 review). bf1547e rewrites the
    archive at every serving, so its time moved, and nothing settles."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    _unread_then(monkeypatch, path, target, make_forecast(21.0))
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    (held,) = _next_hour(path)
    assert "could not be read" in held
    assert "read the archive as it is now, but the archive was written again" in held
    assert _archived(path) == make_forecast(19.0)
    # The operator keeps the archive: the later entry then sees the rewrite.
    _, copy, _ = queued_repairs(path)
    _follow(held, copy, keep=True)
    dropped = _next_hour(path)[0]
    assert dropped == (
        f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}"
    )
    assert _archived(path) == make_forecast(19.0)
    assert queued_repairs(path) == ()


def test_a_later_different_document_keeps_the_unread_copys_revision(
    tmp_path, monkeypatch
):
    """With 19 archived, 21 published while reads failed and 22 after they
    recovered: settling dropped 21, so all-revision verification lost it
    (2026-12-18 review). The copy completes before 22, keeping both."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()
    _unread_then(monkeypatch, path, target, make_forecast(22.0))
    *_, last = queued_repairs(path)
    assert _next_hour(path) == [_recorded_only(last), _completed(build)]
    assert _archived(path) == make_forecast(22.0)
    assert queued_repairs(path) == ()
    issue = load_history(path).filter(
        (pl.col("issued_at") == ISSUED) & (pl.col("product") == "hourly")
    )
    assert sorted(set(issue["y_pred"].to_list())) == [19.0, 20.0, 21.0, 22.0]
    scored = station_history(load_history(path), path).filter(
        (pl.col("issued_at") == ISSUED) & (pl.col("product") == "hourly")
    )
    assert scored["y_pred"].to_list() == [22.0]
    assert scored["serving_build"].to_list() == [build]


def test_a_byte_identical_republication_drops_a_queued_document(tmp_path, monkeypatch):
    """The digest cannot see an older build serving its document again,
    byte for byte, after a queued one; the archive's time can."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (entry,) = queued_repairs(path)
    assert entry.archive_stamp.startswith(f"{_digest(make_forecast(19.0))}@")
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    assert _next_hour(path)[0] == (
        f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}"
    )
    assert _archived(path) == make_forecast(19.0)


def test_an_archive_copied_with_its_times_keeps_the_stamp(tmp_path, monkeypatch):
    """The rollback snapshot copies archives with their times, so a queued
    entry restored with them still completes."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    served = path.parent / "served_forecasts"
    shutil.copytree(served, tmp_path / "copy")
    served.rename(tmp_path / "away")
    (tmp_path / "copy").rename(served)
    assert _next_hour(path)[0] == _completed()
    assert _archived(path) == make_forecast(21.0)


def test_a_retry_of_a_pending_document_keeps_its_entry(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        with pytest.raises(HistoryDeferredError, match="repair already queued"):
            append_history(make_forecast(21.0), path, serving_build="a")
    assert len(queued_repairs(path)) == 1


def test_a_history_that_cannot_be_flushed_is_not_skipped(tmp_path, monkeypatch):
    """On Python 3.14 ``Path.exists`` answers ``False`` for a file it cannot
    stat, so an I/O error skipped the history's flush, and the repair was
    recorded as completed without it (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    real_exists = Path.exists
    real_open = os.open

    def as_on_3_14(self, *args, **kwargs):
        return False if self == path else real_exists(self, *args, **kwargs)

    def unreadable(target, *args, **kwargs):
        if Path(target) == path and args == (os.O_RDONLY,):
            raise OSError(5, "Input/output error")
        return real_open(target, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "exists", as_on_3_14)
        patched.setattr(os, "open", unreadable)
        (held,) = _next_hour(path)
    assert held.endswith("OSError: [Errno 5] Input/output error")
    (entry,) = queued_repairs(path)
    assert entry.outcome is None
    assert _next_hour(path) == [_completed()]


@pytest.mark.skipif(os.name != "posix", reason="flushes only on POSIX")
@pytest.mark.parametrize(
    ("refusal", "fallback"), [(errno.ENOTSUP, True), (errno.EIO, False)]
)
def test_a_full_flush_the_file_system_refuses_falls_back(
    tmp_path, monkeypatch, refusal, fallback
):
    """``F_FULLFSYNC`` flushes the drive's cache on macOS, where ``fsync``
    does not; a file system without it gets ``fsync``, and any other error
    is raised."""
    fcntl = pytest.importorskip("fcntl")
    target = tmp_path / "x"
    target.write_text("x")
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    synced: list[int] = []

    def refused(_descriptor, _command, *_):
        raise OSError(refusal, os.strerror(refusal))

    monkeypatch.setattr(fcntl, "fcntl", refused)
    monkeypatch.setattr(os, "fsync", synced.append)
    if fallback:
        history_module.flush_to_storage(target)
        assert len(synced) == 1
    else:
        with pytest.raises(OSError, match="Input/output"):
            history_module.flush_to_storage(target)
        assert synced == []


def test_a_repair_that_cannot_be_flushed_runs_again(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    real_sync = history_module.flush_to_storage
    failures = iter([OSError(5, "Input/output error")])

    def flaky(target):
        if (error := next(failures, None)) is not None:
            raise error
        real_sync(target)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "flush_to_storage", flaky)
        (held,) = _next_hour(path)
    assert held == (
        f"held back the queued history of {_issue()}: OSError: [Errno 5]"
        " Input/output error"
    )
    (entry,) = queued_repairs(path)
    assert entry.outcome is None
    assert _next_hour(path) == [_completed()]
    assert queued_repairs(path) == ()


def test_a_note_kept_nowhere_is_said(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    queue = path.parent / "history_repairs"
    (path.parent / repairs_module.HELD_BACK_NOTES).mkdir()  # unwritable as a file
    queue.chmod(0o500)
    try:
        seen = _next_hour(path)
    finally:
        queue.chmod(0o700)
    (nowhere,) = [line for line in seen if line.startswith("could not record why")]
    assert nowhere.startswith(f"could not record why {_issue()} waits: ")
    assert "beside the queue: " in nowhere


def test_an_older_note_beside_the_queue_does_not_replace_a_newer_one(tmp_path):
    path = tmp_path / "history.parquet"
    entry = HistoryRepair(
        tmp_path / "history_repairs" / "x.json",
        1,
        "stem",
        "issue",
        "2026-07-18T11:00:05+00:00",
        "a",
        "absent",
        "OSError: disk",
        "{}",
        "newer",
        "2026-07-18T13:00:00+00:00",
    )
    (tmp_path / repairs_module.HELD_BACK_NOTES).write_text(
        json.dumps(
            {"x.json": {"last_error": "older", "last_tried_at": "2026-07-18T12:00:00"}}
        )
    )
    assert repairs_module.with_held_back_notes(path, (entry,)) == (entry,)
    later = entry._replace(last_error=None, last_tried_at=None)
    (noted,) = repairs_module.with_held_back_notes(path, (later,))
    assert noted.last_error == "older"


def test_a_retry_note_is_as_durable_as_the_entry(tmp_path, monkeypatch):
    """The note replaced the only copy of the queued document without a sync,
    where the queue had synced the file and its directory (2026-12-18
    review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (entry,) = queued_repairs(path)
    synced: list[int] = []
    real_fsync = os.fsync

    def counted(fd):
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", counted)
    repairs_module.note_attempt(entry, "PermissionError: denied")
    assert len(synced) >= 2  # the entry, then its directory
    (noted,) = queued_repairs(path)
    assert (noted.document, noted.last_error) == (
        entry.document,
        "PermissionError: denied",
    )


def test_a_completed_entry_that_stays_says_why(tmp_path, monkeypatch):
    """A completed repair whose entry could not be removed told stderr and
    the publish receipt why, while the alert kept the error from when it was
    queued (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    denied = "PermissionError: [Errno 13] Permission denied"

    def undeletable(_repair):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "remove_repair", undeletable)
        assert _next_hour(path) == [
            _completed(),
            f"kept the finished queue entries of {_issue()}: {denied}",
        ]
    (entry,) = queued_repairs(path)
    cause = f"finished, but its queue entry could not be removed: {denied}"
    assert entry.last_error == cause
    alerts = evaluate_alerts(
        AlertInputs(
            config=write_config(tmp_path),
            now=ISSUED + timedelta(hours=2),
            history_repairs=queued_repairs(path),
        )
    )
    (pending,) = [alert for alert in alerts if alert.panel_id == "serving-history"]
    assert pending.message.endswith(
        f"; {_issue()} held back {entry.last_tried_at}: {cause}"
    )
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert queued_repairs(path) == ()


def test_a_held_back_issue_records_why_it_waits_now(tmp_path, monkeypatch):
    """The alert showed the error from when the entry was queued, whatever
    held it back since (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    served = make_forecast(21.0)
    _fail_archive_once(monkeypatch, path, served)
    real_write = history_module._write_archive

    def denied(text, target, *hook):
        if text == served.to_json():
            raise PermissionError(13, "Permission denied")
        real_write(text, target, *hook)

    monkeypatch.setattr(history_module, "_write_archive", denied)
    cause = "PermissionError: [Errno 13] Permission denied"
    assert _next_hour(path) == [f"held back the queued history of {_issue()}: {cause}"]
    (entry,) = queued_repairs(path)
    assert entry.error == "OSError: [Errno 28] No space left on device"
    assert (entry.last_error, entry.document) == (cause, served.to_json())
    alerts = evaluate_alerts(
        AlertInputs(
            config=write_config(tmp_path),
            now=ISSUED + timedelta(hours=2),
            history_repairs=queued_repairs(path),
        )
    )
    (pending,) = [alert for alert in alerts if alert.panel_id == "serving-history"]
    assert pending.message.endswith(
        f"; {_issue()} held back {entry.last_tried_at}: {cause}"
    )


def test_an_unusable_entry_behind_a_good_one_is_named(tmp_path, monkeypatch):
    """A malformed second entry held its issue back without a word, and the
    alert named only the oldest entry (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    (first,) = pending_repairs(path)
    raw = json.loads(make_forecast(22.0).to_json())
    raw["hourly"][0]["values"] = None
    document = json.dumps(raw)
    second = first.path.parent / (
        f"{first.sequence + 1:020d}--2026-03-22T17-00-00_00-00--"
        f"{document_digest(document)[:16]}.json"
    )
    payload = json.loads(first.path.read_text()) | {"document": document}
    second.write_text(json.dumps(payload))
    malformed = "malformed repair entry: ValueError: hourly values must be an object"
    assert _next_hour(path) == [
        f"held back the queued history of {_issue()}: unusable entry"
        f" {second.name}: {malformed}"
    ]
    alerts = evaluate_alerts(
        AlertInputs(
            config=write_config(tmp_path),
            now=ISSUED + timedelta(hours=2),
            history_repairs=queued_repairs(path),
        )
    )
    (pending,) = [alert for alert in alerts if alert.panel_id == "serving-history"]
    assert pending.message.startswith("history repair pending for 2 served document(s)")
    assert pending.message.endswith(
        f"; 1 unusable entry, first {second.name}: {malformed}"
    )


def test_a_document_served_again_after_another_is_queued_again(tmp_path, monkeypatch):
    """A, then B, then A again for one issue while archives cannot be
    written: the last A reused the first one's entry and its place, so B
    became the archive though A was served last (2026-12-18 review)."""
    path = tmp_path / "history.parquet"

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    for forecast in (make_forecast(), make_forecast(21.0), make_forecast()):
        with pytest.raises(HistoryDeferredError, match="repair queued"):
            append_history(forecast, path, serving_build="a")
    queued = pending_repairs(path)
    assert [repair.document for repair in queued] == [
        make_forecast().to_json(),
        make_forecast(21.0).to_json(),
        make_forecast().to_json(),
    ]
    monkeypatch.undo()
    assert _next_hour(path) == [_completed()] * 3
    assert _archived(path) == make_forecast()
    station = station_history(load_history(path), path)
    assert station.filter(pl.col("issued_at") == ISSUED)[
        "revision"
    ].unique().to_list() == [1]


def test_the_same_document_retried_keeps_its_entry(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"

    def full_disk(text, target, *hook):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    served = make_forecast()
    with pytest.raises(HistoryDeferredError, match="repair queued"):
        append_history(served, path, serving_build="a")
    served = make_forecast()
    with pytest.raises(HistoryDeferredError, match="repair already queued"):
        append_history(served, path, serving_build="a")
    assert len(pending_repairs(path)) == 1


def test_an_older_writer_after_an_unreadable_history_keeps_its_archive(
    tmp_path, monkeypatch
):
    """A reissue queued while the history could not be read had no
    revision floor, so it completed over the document an older build served
    after it (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    real_load = history_module.load_history
    loads = iter([OSError(5, "Input/output error")])

    def flaky(history_path):
        if (error := next(loads, None)) is not None:
            raise error
        return real_load(history_path)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "load_history", flaky)
        served = make_forecast()
        with pytest.raises(HistoryDeferredError, match="repair queued"):
            append_history(served, path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast(21.0)


def test_an_older_writer_after_an_entry_queued_behind_keeps_its_archive(
    tmp_path, monkeypatch
):
    """The entry ahead was dropped after an older build served the issue,
    then the entry queued behind it, which had no floor, replaced that
    newer archive (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        served = make_forecast(22.0)
        with pytest.raises(HistoryDeferredError, match="repair queued"):
            append_history(served, path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(23.0), path)
    assert _next_hour(path) == [_dropped(), _dropped()]
    assert _archived(path) == make_forecast(23.0)


def test_an_older_writer_reissue_that_adds_no_rows_keeps_its_archive(
    tmp_path, monkeypatch
):
    """An older build serving again a document already recorded adds no
    revision, so a revision floor never saw it, and the queued document
    replaced the archive it had just written (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    append_history(make_forecast(21.0), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    rows = load_history(path).height
    _older_writer(monkeypatch, make_forecast(), path)
    assert load_history(path).height == rows
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast()


def test_an_issue_waits_whole_so_its_later_entry_finds_the_one_ahead(
    tmp_path, monkeypatch
):
    """The entry ahead completes in a pass where the next one fails; both
    stay, so the next pass still accepts the archive the first one wrote."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        served = make_forecast(22.0)
        with pytest.raises(HistoryDeferredError, match="repair queued"):
            append_history(served, path, serving_build="a")
    real_write = history_module._write_archive
    refused = make_forecast(22.0).to_json()

    def refuse_last(text, target, *hook):
        if text == refused:
            raise OSError(28, "No space left on device")
        return real_write(text, target, *hook)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_write_archive", refuse_last)
        assert _next_hour(path) == [
            _completed(),
            f"held back the queued history of {ISSUED.isoformat()}: "
            "OSError: [Errno 28] No space left on device",
        ]
    assert _archived(path) == make_forecast(21.0)
    assert len(pending_repairs(path)) == 2
    later = replace(
        make_forecast(), issued_at=(ISSUED + timedelta(hours=2)).isoformat()
    )
    seen: list[str] = []
    append_history(later, path, serving_build="a", notify=seen.append)
    assert seen == [_completed()]  # the first one ran and recorded it
    assert _archived(path) == make_forecast(22.0)
    assert pending_repairs(path) == ()


def test_a_malformed_entry_holds_back_only_its_issue(tmp_path):
    """A queued document that parses but cannot give rows (``values: null``)
    raised from every append, every hour (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    raw = json.loads(make_forecast().to_json())
    raw["hourly"][0]["values"] = None
    document = json.dumps(raw)
    directory = tmp_path / "history_repairs"
    directory.mkdir()
    entry = directory / (
        f"{1:020d}--2026-03-22T17-00-00_00-00--{document_digest(document)[:16]}.json"
    )
    entry.write_text(
        json.dumps(
            {
                "issued_at": ISSUED.isoformat(),
                "queued_at": ISSUED.isoformat(),
                "serving_build": "a",
                "archive_before": "absent",
                "error": "OSError: earlier",
                "document": document,
            }
        )
    )
    malformed = "malformed repair entry: ValueError: hourly values must be an object"
    # It says why each time, which it did not (2026-12-18 review).
    assert _next_hour(path) == [
        f"held back the queued history of {ISSUED.isoformat()}: unusable entry"
        f" {entry.name}: {malformed}"
    ]
    assert load_history(path).height > 0
    (held,) = queued_repairs(path)
    assert held.document is None
    assert held.error == malformed
    served = make_forecast()
    with pytest.raises(HistoryDeferredError, match="awaits repair"):
        append_history(served, path, serving_build="a")
    alerts = evaluate_alerts(
        AlertInputs(
            config=write_config(tmp_path),
            now=ISSUED + timedelta(hours=2),
            history_repairs=queued_repairs(path),
        )
    )
    (held_back,) = [alert for alert in alerts if alert.panel_id == "serving-history"]
    assert "malformed repair entry: ValueError" in held_back.message


def test_a_document_that_cannot_be_queued_says_so(tmp_path, monkeypatch):
    path = tmp_path / "history.parquet"

    def full_disk(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_archive", full_disk)
    monkeypatch.setattr(history_module, "queue_repair", full_disk)
    with pytest.raises(
        HistoryDeferredError, match="repair not queued: OSError"
    ) as error:
        append_history(make_forecast(), path)
    assert error.value.queued is False


def test_a_malformed_surrogate_index_defers_predict_and_is_kept(
    tmp_path, monkeypatch, capsys
):
    """A malformed sidecar raised a bare JSON decoder error after predict
    wrote and activated its document, which no handler caught, so the hourly
    wrapper stopped before publishing (2026-12-17 review). It is a history
    metadata error now: the run defers, queues the document, and leaves the
    file for an operator, after which the next append completes it."""
    history = tmp_path / "history.parquet"
    write_config(tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n')
    sidecar = history.with_suffix(".surrogate-issues.json")
    sidecar.write_text("{")
    monkeypatch.setattr(
        cli_module, "_forecast_document", lambda *_, **__: make_forecast()
    )
    candidate = tmp_path / "candidate.json"
    base = ["--config", str(tmp_path / "config.toml")]
    assert main([*base, "predict", "--out", str(candidate)]) == 0
    assert (
        "warning: history deferred: HistoryMetadataError: invalid surrogate issue index"
        in capsys.readouterr().err
    )
    assert sidecar.read_text() == "{"
    assert len(pending_repairs(history)) == 1
    sidecar.unlink()
    assert main([*base, "predict", "--out", str(candidate)]) == 0
    assert pending_repairs(history) == ()
    assert archived(history) == make_forecast()
    assert json.loads(sidecar.read_text()) == []


def test_an_undecodable_surrogate_index_defers_predict(tmp_path, monkeypatch, capsys):
    """Bytes that are not UTF-8 escaped as a ``UnicodeDecodeError`` after
    predict wrote its document, and the wrapper never published it
    (2026-12-18 review)."""
    history = tmp_path / "history.parquet"
    write_config(tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n')
    sidecar = history.with_suffix(".surrogate-issues.json")
    sidecar.write_bytes(b"[\xff\xfe]")
    monkeypatch.setattr(
        cli_module, "_forecast_document", lambda *_, **__: make_forecast()
    )
    candidate = tmp_path / "candidate.json"
    assert (
        main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                "predict",
                "--out",
                str(candidate),
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "HistoryMetadataError: invalid surrogate issue index" in err
    assert "repair queued" in err
    assert sidecar.read_bytes() == b"[\xff\xfe]"
    assert len(pending_repairs(history)) == 1


@pytest.mark.parametrize(
    "problem", ["truncated", "missing-field", "wrong-shape", "wrong-issue", "directory"]
)
def test_predict_now_reports_bad_archive_without_outputs(tmp_path, capsys, problem):
    history = tmp_path / "history.parquet"
    write_config(tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n')
    forecast = make_forecast()
    append_history(forecast, history)
    (archive,) = (tmp_path / "served_forecasts").glob("*.json")
    match problem:
        case "truncated":
            archive.write_text("{")
        case "missing-field":
            archive.write_text("{}")
        case "wrong-shape":
            archive.write_text("[]")
        case "wrong-issue":
            archive.write_text(
                replace(
                    forecast, issued_at=(ISSUED + timedelta(minutes=1)).isoformat()
                ).to_json()
            )
        case "directory":
            archive.unlink()
            archive.mkdir()
    original_history = history.read_bytes()
    args = [
        "--config",
        str(tmp_path / "config.toml"),
        "predict",
        "--now",
        ISSUED.isoformat(),
        "--out",
        "-",
    ]
    assert main(args) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert f"cannot predict: invalid archived forecast at {archive}" in result.err
    assert history.read_bytes() == original_history


@pytest.mark.parametrize("no_history", [False, True])
@pytest.mark.parametrize(
    "damage", ["values", "date", "valid_time", "latitude", "quantiles"]
)
def test_replay_validates_point_data_before_publishing(
    tmp_path, capsys, no_history, damage
):
    history = tmp_path / "history.parquet"
    config = write_config(
        tmp_path, extra_toml=f'[predict]\nhistory_path = "{history}"\n'
    )
    forecast = make_forecast()
    append_history(forecast, history)
    (archive,) = (tmp_path / "served_forecasts").glob("*.json")
    document = json.loads(archive.read_text())
    match damage:
        case "values":
            document["hourly"][0]["values"] = []
        case "date":
            document["daily"][0].update(
                date_local="invalid", values={"temp_max_c": None}
            )
        case "valid_time":
            document["minutely"][0]["valid_time"] = "invalid"
        case "latitude":
            document["latitude"] = "nan"
        case "quantiles":
            document["hourly"][0]["quantiles"] = {"temp_c": []}
    archive.write_text(json.dumps(document))
    output = tmp_path / "forecast.json"
    output.write_text(forecast.to_json())
    pointer = activate_served_document(config.artifacts_dir, ["previous"], output)
    previous = {path: path.read_bytes() for path in (output, pointer, history, archive)}
    args = [
        "--config",
        str(tmp_path / "config.toml"),
        "predict",
        "--now",
        ISSUED.isoformat(),
        "--out",
        str(output),
    ]
    if no_history:
        args.append("--no-history")
    assert main(args) == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert f"cannot predict: invalid archived forecast at {archive}" in result.err
    assert {path: path.read_bytes() for path in previous} == previous


@pytest.mark.parametrize(
    "problem", ["conflict", "wrong-issue", "unreadable", "surrogate"]
)
def test_archive_aliases_fail_closed_for_the_live_gate(tmp_path, problem):
    path = tmp_path / "history.parquet"
    original = make_forecast()
    append_history(original, path)
    offset = ISSUED.astimezone(timezone(timedelta(hours=-7))).isoformat()
    alternate = tmp_path / "served_forecasts" / "2026-03-22T10-00-00-07-00.json"
    duplicate = replace(original, issued_at=offset)
    alternate.write_text(duplicate.to_json())
    stored = load_history(path)
    assert station_history(stored, path).height == stored.height

    match problem:
        case "conflict":
            alternate.write_text(
                replace(make_forecast(temp=25.0), issued_at=offset).to_json()
            )
        case "wrong-issue":
            alternate.write_text(
                replace(
                    original, issued_at=(ISSUED + timedelta(hours=1)).isoformat()
                ).to_json()
            )
        case "unreadable":
            alternate.write_text("{")
        case "surrogate":
            alternate.write_text(
                replace(duplicate, observation_source="neighbor:E9934").to_json()
            )
    assert station_history(stored, path).is_empty()
    assert load_history(path).height == stored.height


class TestHistory:
    def test_flattens_scoreable_rows(self):
        rows = forecast_to_rows(make_forecast())
        assert rows.schema == HISTORY_SCHEMA
        assert rows.height == 2  # null values are not scoreable and are dropped
        hourly = rows.filter(pl.col("product") == "hourly").row(0, named=True)
        assert hourly["variable"] == "temp_c"
        assert hourly["method_id"] == "grounded_equal_weight"
        assert hourly["valid_time"] == utc(2026, 3, 22, 18)
        assert hourly["dataset_fingerprint"] == "abc123"
        assert hourly["truth_semantics"] == "inst"

    def test_append_accumulates(self, tmp_path):
        path = tmp_path / "history.parquet"
        assert append_history(make_forecast(20.0), path) == 2
        assert append_history(make_forecast(21.0), path) == 2
        assert load_history(path).height == 4
        assert load_history(path)["revision"].to_list() == [1, 1, 2, 2]
        replayed = load_archived_forecast(path, ISSUED.isoformat())
        assert replayed is not None
        assert replayed.to_json() == make_forecast(21.0).to_json()

    def test_rows_record_the_serving_build_and_stay_station_anchored(self, tmp_path):
        """A serving change must be measurable apart from earlier builds
        (2026-12-16 review); the archive cannot carry the build, so it must not
        decide whether the rows are corroborated."""
        path = tmp_path / "history.parquet"
        append_history(make_forecast(20.0), path, serving_build="build-a")
        stored = load_history(path)
        assert stored["serving_build"].to_list() == ["build-a"] * stored.height
        assert forecast_to_rows(make_forecast())["serving_build"].is_null().all()
        anchored = station_history(stored, path)
        assert anchored.height == stored.height
        assert anchored["serving_build"].to_list() == ["build-a"] * stored.height

    def test_scored_rows_keep_the_serving_build(self, tmp_path):
        from grounded_weather_forecast.reports.verification import (  # noqa: PLC0415
            scored_history,
        )

        path = tmp_path / "history.parquet"
        append_history(make_forecast(20.0), path, serving_build="build-a")
        truth = pl.DataFrame(
            {"valid_hour": [utc(2026, 3, 22, 18)], "t__temp_c__inst": [19.0]}
        )
        scored = scored_history(path, truth)
        assert scored["serving_build"].to_list() == ["build-a"]

    def test_concurrent_appends_are_serialized(self, tmp_path):
        path = tmp_path / "history.parquet"
        temperatures = tuple(float(value) for value in range(8))
        barrier = Barrier(len(temperatures))

        def append(temp):
            barrier.wait()
            return append_history(make_forecast(temp), path)

        with ThreadPoolExecutor(max_workers=len(temperatures)) as executor:
            rows_added = tuple(executor.map(append, temperatures))

        assert rows_added == (2,) * len(temperatures)
        stored = load_history(path)
        assert stored.height == 2 * len(temperatures)
        # Serialized appends number the revisions without a gap or repeat.
        assert sorted(stored["revision"].unique().to_list()) == list(
            range(1, len(temperatures) + 1)
        )

    def test_daily_history_uses_local_midnight(self):
        rows = forecast_to_rows(make_forecast())
        daily = rows.filter(pl.col("product") == "daily").row(0, named=True)
        assert daily["valid_time"] == utc(2026, 3, 23, 7)
        assert str(daily["valid_date"]) == "2026-03-23"

    def test_load_missing_is_empty(self, tmp_path):
        assert load_history(tmp_path / "none.parquet").is_empty()


class TestVerification:
    def truth(self, values):
        return pl.DataFrame(
            {
                "valid_hour": [utc(2026, 3, 22, 18)] * len(values),
                "t__temp_c__inst": values,
            },
            schema={
                "valid_hour": pl.Datetime("us", "UTC"),
                "t__temp_c__inst": pl.Float64,
            },
        )

    def test_scores_served_rows_against_truth(self, tmp_path):
        path = tmp_path / "history.parquet"
        for temp in (18.0, 19.0, 20.0, 21.0, 22.0, 23.0):
            append_history(make_forecast(temp), path)
        # every forecast targeted the same hour; truth for it was 20.0
        live = verify_history(path, self.truth([20.0]))
        row = live.filter(pl.col("product") == "hourly").row(0, named=True)
        assert row["n"] == 6
        assert row["live_mae"] == pytest.approx((2 + 1 + 0 + 1 + 2 + 3) / 6)
        assert row["live_bias"] == pytest.approx(0.5)
        assert row["lead_bucket"] == "1-3h"
        assert row["dataset_fingerprint"] == "abc123"

    def test_compares_to_backtest_expectation(self, tmp_path):
        path = tmp_path / "history.parquet"
        for temp in (19.0, 20.0, 21.0, 22.0, 23.0, 24.0):
            append_history(make_forecast(temp), path)
        live = verify_history(path, self.truth([20.0]))
        board = pl.DataFrame(
            {
                "product": ["hourly"],
                "variable": ["temp_c"],
                "lead_bucket": ["1-3h"],
                "method_id": ["grounded_equal_weight"],
                "n": [100],
                "mae": [1.0],
            }
        )
        compared = compare_to_backtest(live, board)
        row = compared.row(0, named=True)
        assert row["backtest_mae"] == pytest.approx(1.0)
        assert row["mae_gap"] == pytest.approx(row["live_mae"] - 1.0)
        assert row["metric"] == "mae"
        # A board from before the ``loss`` column promises its MAE.
        assert row["backtest_loss"] == pytest.approx(1.0)
        assert row["loss_gap"] == pytest.approx(row["mae_gap"])

    @staticmethod
    def selection_live():
        return pl.DataFrame(
            {
                "product": ["hourly", "hourly"],
                "variable": ["temp_c", "pop"],
                "lead_bucket": ["1-3h", "1-3h"],
                "method_id": ["m", "m"],
                "n": [30, 30],
                "live_mae": [1.5, 0.4],
                "live_rmse": [2.0, 0.5],
            }
        )

    def test_a_probability_is_compared_in_brier(self):
        board = pl.DataFrame(
            {
                "product": ["hourly"] * 3,
                "variable": ["temp_c", "pop", "pop"],
                "lead_bucket": ["1-3h"] * 3,
                "method_id": ["m"] * 3,
                "n": [10, 10, 30],
                "mae": [1.0, 0.3, 0.3],
                "loss": [1.0, 0.08, 0.12],
            }
        )
        rows = {
            row["variable"]: row
            for row in compare_to_backtest(self.selection_live(), board).iter_rows(
                named=True
            )
        }
        assert rows["temp_c"]["metric"] == "mae"
        assert rows["temp_c"]["live_loss"] == pytest.approx(1.5)
        assert rows["pop"]["metric"] == "brier"
        # Live Brier is the squared live RMSE; the promise is n-weighted.
        assert rows["pop"]["live_loss"] == pytest.approx(0.25)
        assert rows["pop"]["backtest_loss"] == pytest.approx(0.11)
        assert rows["pop"]["loss_gap"] == pytest.approx(0.14)
        assert rows["pop"]["backtest_mae"] == pytest.approx(0.3)

    def test_a_legacy_board_leaves_brier_without_a_promise(self):
        board = pl.DataFrame(
            {
                "product": ["hourly", "hourly"],
                "variable": ["temp_c", "pop"],
                "lead_bucket": ["1-3h", "1-3h"],
                "method_id": ["m", "m"],
                "n": [10, 10],
                "mae": [1.0, 0.3],
            }
        )
        rows = {
            row["variable"]: row
            for row in compare_to_backtest(self.selection_live(), board).iter_rows(
                named=True
            )
        }
        assert rows["temp_c"]["backtest_loss"] == pytest.approx(1.0)
        assert rows["pop"]["backtest_loss"] is None
        assert rows["pop"]["loss_gap"] is None

    def test_scores_daily_rows_against_daily_truth(self, tmp_path):
        path = tmp_path / "history.parquet"
        for index in range(6):
            append_history(reissued(make_forecast(), index), path)
        daily_truth = pl.DataFrame(
            {
                "date_local": [date(2026, 3, 23)],
                "t__temp_max_c": [24.0],
            }
        )
        live = verify_history(
            path,
            self.truth([20.0]),
            truth_daily=daily_truth,
        )
        row = live.filter(pl.col("product") == "daily").row(0, named=True)
        assert row["n"] == 6
        assert row["live_mae"] == pytest.approx(1.0)

    def test_a_revision_does_not_repeat_its_unchanged_rows(self, tmp_path):
        """Every revision is appended whole, so an hourly-only revision of the
        missed issue recorded its daily row again. Verification scored both
        copies: 5 daily rows, 2.8 °C and 60% coverage, over the reporting
        floor (2026-12-17 review). Identical rows count once."""
        path = tmp_path / "history.parquet"
        forecasts = [
            reissued(banded_high(make_forecast(), high), index)
            for index, high in enumerate((22.0, 22.0, 26.0, 28.0))
        ]
        for forecast in forecasts:
            append_history(forecast, path)
        missed = forecasts[-1]
        hour = replace(missed.hourly[0], values={"temp_c": 21.0, "wind_speed_ms": None})
        append_history(replace(missed, hourly=[hour]), path)
        assert load_history(path).filter(pl.col("product") == "daily").height == 5
        daily_truth = pl.DataFrame(
            {"date_local": [date(2026, 3, 23)], "t__temp_max_c": [24.0]}
        )
        scored = scored_history(path, self.truth([20.0]), truth_daily=daily_truth)
        daily = scored.filter(pl.col("product") == "daily")
        assert daily.height == 4
        # Distinct predictions for one issue still count separately.
        assert scored.filter(pl.col("product") == "hourly").height == 5
        (row,) = cohort_quality(daily, min_rows=1).iter_rows(named=True)
        assert row["live_mae"] == pytest.approx(2.5)
        assert row["coverage90"] == pytest.approx(0.75)
        live = verify_history(path, self.truth([20.0]), truth_daily=daily_truth)
        assert live.filter(pl.col("product") == "daily").is_empty()

    def test_a_row_with_implicit_semantics_is_its_revisions_row(self, tmp_path):
        """A row from a history without ``truth_semantics`` and its copy in
        a later hourly-only revision differed only in that column, null
        against the scoring default, so both were scored, each as
        instantaneous (2026-12-17 review). The default applies first."""
        path = tmp_path / "history.parquet"
        append_history(make_forecast(), path)
        load_history(path).drop("truth_semantics", "revision").write_parquet(path)
        append_history(make_forecast(21.0), path)
        stored = load_history(path).filter(pl.col("product") == "daily")
        assert stored["truth_semantics"].to_list() == [None, "inst"]
        daily_truth = pl.DataFrame(
            {"date_local": [date(2026, 3, 23)], "t__temp_max_c": [24.0]}
        )
        scored = scored_history(path, self.truth([20.0]), truth_daily=daily_truth)
        assert scored.filter(pl.col("product") == "daily").height == 1

    def test_scores_daily_when_hourly_truth_is_empty(self, tmp_path):
        path = tmp_path / "history.parquet"
        for index in range(6):
            append_history(reissued(make_forecast(), index), path)
        daily_truth = pl.DataFrame(
            {
                "date_local": [date(2026, 3, 23)],
                "t__temp_max_c": [24.0],
            }
        )

        live = verify_history(
            path,
            self.truth([]),
            truth_daily=daily_truth,
        )

        row = live.filter(pl.col("product") == "daily").row(0, named=True)
        assert row["n"] == 6
        assert row["live_mae"] == pytest.approx(1.0)

    def test_scores_minutely_rows_at_minute_grain(self, tmp_path):
        path = tmp_path / "history.parquet"
        minutely = MinutelyPoint(
            valid_time=(ISSUED + timedelta(minutes=1)).isoformat(),
            minutes_ahead=1,
            temp_c=20.0,
            methods={"temp_c": "anchored_hourly_blend"},
        )
        for index in range(6):
            append_history(
                reissued(replace(make_forecast(), minutely=[minutely]), index), path
            )
        truth_minute = pl.DataFrame(
            {
                "ts": [ISSUED + timedelta(minutes=1, seconds=30)],
                "temp_c": [19.0],
            },
            schema_overrides={"ts": pl.Datetime("us", "UTC")},
        )
        live = verify_history(
            path,
            self.truth([20.0]),
            truth_minute=truth_minute,
        )
        row = live.filter(pl.col("product") == "minutely").row(0, named=True)
        assert row["n"] == 6
        assert row["live_mae"] == pytest.approx(1.0)

    def test_scores_minutely_when_hourly_truth_is_empty(self, tmp_path):
        path = tmp_path / "history.parquet"
        minutely = MinutelyPoint(
            valid_time=(ISSUED + timedelta(minutes=1)).isoformat(),
            minutes_ahead=1,
            temp_c=20.0,
            methods={"temp_c": "anchored_hourly_blend"},
        )
        for index in range(6):
            append_history(
                reissued(replace(make_forecast(), minutely=[minutely]), index), path
            )
        truth_minute = pl.DataFrame(
            {
                "ts": [ISSUED + timedelta(minutes=1, seconds=30)],
                "temp_c": [19.0],
            },
            schema_overrides={"ts": pl.Datetime("us", "UTC")},
        )

        live = verify_history(
            path,
            self.truth([]),
            truth_minute=truth_minute,
        )

        row = live.filter(pl.col("product") == "minutely").row(0, named=True)
        assert row["n"] == 6
        assert row["live_mae"] == pytest.approx(1.0)

    def test_release_and_bucket_cohorts_are_scored_separately(self, tmp_path):
        path = tmp_path / "history.parquet"
        base = make_forecast()
        long_point = replace(base.hourly[0], lead_hours=30.0)
        for index in range(5):
            append_history(
                reissued(replace(base, release_ids=["release-short"]), index), path
            )
            append_history(
                reissued(
                    replace(base, release_ids=["release-long"], hourly=[long_point]),
                    index,
                ),
                path,
            )
        live = verify_history(path, self.truth([20.0]))
        hourly = live.filter(pl.col("product") == "hourly")
        assert hourly.height == 2
        assert set(hourly["lead_bucket"].to_list()) == {"1-3h", "24-48h"}
        assert set(hourly["release_id"].to_list()) == {
            "release-short",
            "release-long",
        }

    def test_hourly_truth_semantics_are_scored_as_separate_targets(self, tmp_path):
        path = tmp_path / "history.parquet"
        base = replace(make_forecast(20.0), schema_version=4)
        mean_point = replace(base.hourly[0], truth_semantics={"temp_c": "mean"})
        instantaneous_point = replace(
            base.hourly[0],
            values={"temp_c": 100.0},
            truth_semantics={"temp_c": "inst"},
        )
        for index in range(5):
            append_history(reissued(replace(base, hourly=[mean_point]), index), path)
            append_history(
                reissued(replace(base, hourly=[instantaneous_point]), index), path
            )
        truth = pl.DataFrame(
            {
                "valid_hour": [utc(2026, 3, 22, 18)],
                "t__temp_c__inst": [100.0],
                "t__temp_c__mean": [20.0],
            },
            schema_overrides={"valid_hour": pl.Datetime("us", "UTC")},
        )

        hourly = verify_history(path, truth).filter(pl.col("product") == "hourly")

        assert hourly.height == 2
        assert set(hourly["truth_semantics"].to_list()) == {"inst", "mean"}
        assert hourly["live_mae"].to_list() == [0.0, 0.0]
        board = pl.DataFrame(
            {
                "product": ["hourly", "hourly"],
                "variable": ["temp_c", "temp_c"],
                "truth_semantics": ["inst", "mean"],
                "lead_bucket": ["1-3h", "1-3h"],
                "method_id": ["grounded_equal_weight", "grounded_equal_weight"],
                "n": [100, 100],
                "mae": [1.0, 2.0],
            }
        )
        compared = compare_to_backtest(hourly, board)
        expected = dict(
            zip(
                compared["truth_semantics"],
                compared["backtest_mae"],
                strict=True,
            )
        )
        assert expected == {"inst": 1.0, "mean": 2.0}

    def test_empty_history(self, tmp_path):
        assert verify_history(tmp_path / "none.parquet", self.truth([20.0])).is_empty()


class TestReleaseProvenance:
    """Each scored row must name the release that actually chose its method."""

    def _rows(self, forecast):
        from grounded_weather_forecast.serve.history import forecast_to_rows

        return forecast_to_rows(forecast)

    def test_per_variable_release_wins_over_the_document(self):
        from dataclasses import replace

        forecast = make_forecast()
        hourly = replace(forecast.hourly[0], release_ids={"temp_c": "release-x"})
        forecast = replace(
            forecast, hourly=[hourly], release_ids=["release-y", "release-z"]
        )
        rows = self._rows(forecast).filter(
            (pl.col("product") == "hourly") & (pl.col("variable") == "temp_c")
        )
        assert rows["release_id"].to_list() == ["release-x"]

    def test_a_single_document_release_is_inherited(self):
        """Archived schema-2 documents carry no per-point ids."""
        from dataclasses import replace

        forecast = replace(make_forecast(), release_ids=["release-only"])
        rows = self._rows(forecast).filter(pl.col("product") == "hourly")
        assert set(rows["release_id"].to_list()) == {"release-only"}

    def test_several_document_releases_yield_null_not_a_joined_string(self):
        """A joined id would match no selection and silently disarm the gate."""
        from dataclasses import replace

        forecast = replace(make_forecast(), release_ids=["release-y", "release-z"])
        rows = self._rows(forecast).filter(pl.col("product") == "hourly")
        assert set(rows["release_id"].to_list()) == {None}

    def test_schema_three_does_not_invent_missing_variable_provenance(self):
        forecast = replace(
            make_forecast(),
            schema_version=3,
            release_ids=["release-promoted"],
            hourly=[
                replace(
                    make_forecast().hourly[0],
                    values={"temp_c": 20.0, "humidity_pct": 50.0},
                    methods={"temp_c": "gbm", "humidity_pct": "equal_weight"},
                    release_ids={"temp_c": "release-promoted"},
                )
            ],
        )

        rows = self._rows(forecast).filter(pl.col("product") == "hourly")
        releases = dict(zip(rows["variable"], rows["release_id"], strict=True))
        assert releases == {
            "temp_c": "release-promoted",
            "humidity_pct": None,
        }

    def test_release_id_survives_a_long_null_minutely_prefix(self):
        """A served document fronts hourly rows with ~360 null-release minutely
        rows, past any schema-inference window; the first tagged hourly row
        must not fail to build."""
        base = make_forecast()
        minutely = [
            replace(
                base.minutely[0],
                valid_time=(ISSUED + timedelta(minutes=minute)).isoformat(),
                minutes_ahead=minute,
                temp_c=20.0,
                pop=0.0,
            )
            for minute in range(1, 61)
        ]
        forecast = replace(
            base,
            schema_version=3,
            minutely=minutely,
            hourly=[
                replace(base.hourly[0], release_ids={"temp_c": "release-promoted"})
            ],
        )

        rows = self._rows(forecast)
        hourly = rows.filter(pl.col("product") == "hourly")
        assert hourly["release_id"].to_list() == ["release-promoted"]
        assert rows.schema == HISTORY_SCHEMA


def test_verification_can_scope_evidence_by_served_time(tmp_path):
    path = tmp_path / "history.parquet"
    for index in range(6):
        append_history(reissued(make_forecast(), index), path)

    live = verify_history(
        path,
        TestVerification().truth([20.0]),
        issued_after=ISSUED + timedelta(minutes=1),
        issued_before=ISSUED + timedelta(days=1),
    )

    assert live.is_empty()


def offset_alias(path, document):
    """``document`` archived again under the issue's legacy -07:00 spelling."""
    offset = ISSUED.astimezone(timezone(timedelta(hours=-7))).isoformat()
    alias = path.parent / "served_forecasts" / "2026-03-22T10-00-00-07-00.json"
    alias.write_text(replace(document, issued_at=offset).to_json())
    return alias


def test_a_reissue_retires_equivalent_legacy_aliases(tmp_path):
    """Rewriting only the canonical name left an equal legacy alias
    disagreeing with it, so the issue became an archive conflict
    (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    alias = offset_alias(path, make_forecast())
    explained = replace(make_forecast(), status_reason="provider outage")
    assert append_history(explained, path) == 0
    assert not alias.exists()
    assert archived(path) == explained
    assert load_archived_forecast(path, ISSUED.isoformat()) == explained


def test_conflicting_aliases_are_left_for_the_reader(tmp_path):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    alias = offset_alias(path, make_forecast(temp=25.0))
    before = alias.read_bytes()
    append_history(replace(make_forecast(), status_reason="provider outage"), path)
    assert alias.read_bytes() == before
    with pytest.raises(ForecastArchiveConflictError):
        load_archived_forecast(path, ISSUED.isoformat())


def test_a_linked_archive_is_replaced_not_followed(tmp_path):
    """The unchanged-document shortcut read through a symbolic link, so the
    link stood in for the archive (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(make_forecast().to_json())
    canonical.unlink()
    canonical.symlink_to(elsewhere)
    assert append_history(make_forecast(), path) == 0
    assert not canonical.is_symlink()
    assert archived(path) == make_forecast()
    assert elsewhere.read_text() == make_forecast().to_json()


def test_an_interrupted_alias_retirement_is_finished_by_the_next_append(
    tmp_path, monkeypatch
):
    """The new document was written before the aliases were removed, so a
    failed unlink left a disagreeing alias that every later append treated
    as a genuine conflict (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    alias = offset_alias(path, make_forecast())
    explained = replace(make_forecast(), status_reason="provider outage")
    unlink = Path.unlink
    seen = []

    def interrupted(target, *args, **kwargs):
        seen.append(load_archived_forecast(path, ISSUED.isoformat()))
        if target == alias and len(seen) == 1:
            raise PermissionError(1, "Operation not permitted")
        return unlink(target, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted)
    with pytest.raises(HistoryDeferredError, match="PermissionError"):
        append_history(explained, path)
    # Interrupted mid-cleanup, the issue still reads, as the old document.
    assert seen == [make_forecast()]
    assert load_archived_forecast(path, ISSUED.isoformat()) == make_forecast()
    stored = load_history(path)
    assert station_history(stored, path).height == stored.height

    assert append_history(explained, path) == 0
    assert not alias.exists()
    assert load_archived_forecast(path, ISSUED.isoformat()) == explained


def test_a_transient_alias_read_cannot_split_a_legacy_only_archive(
    tmp_path, monkeypatch
):
    """Retirement validated the sole legacy alias, then read it a second time
    to seed the canonical name. A one-time EIO there was swallowed, the new
    document was written beside the old alias, and the issue stayed an
    archive conflict after every retry (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    canonical.unlink()
    alias = offset_alias(path, make_forecast())
    real_read = history_module.read_regular_bytes
    alias_reads: list[Path] = []

    def flaky_read(target, signature):
        if Path(target) == alias:
            alias_reads.append(alias)
            if len(alias_reads) == 2:
                raise OSError(5, "Input/output error")
        return real_read(target, signature)

    monkeypatch.setattr(history_module, "read_regular_bytes", flaky_read)
    explained = replace(make_forecast(), status_reason="provider outage")
    assert append_history(explained, path) == 0
    monkeypatch.setattr(history_module, "read_regular_bytes", real_read)
    assert append_history(explained, path) == 0
    assert not alias.exists()
    assert archived(path) == explained


def legacy_only_alias(path, edit):
    """The issue archived only under its legacy spelling, as ``edit`` leaves
    the document's JSON object."""
    append_history(make_forecast(), path)
    (canonical,) = (path.parent / "served_forecasts").glob("*.json")
    canonical.unlink()
    alias = offset_alias(path, make_forecast())
    raw = json.loads(alias.read_text())
    edit(raw)
    alias.write_text(json.dumps(raw, indent=1))
    return alias


def test_the_canonical_seed_keeps_the_alias_bytes(tmp_path, monkeypatch):
    """The seed reserialized the parsed alias, dropping a top-level field it
    carried and filling one it omitted; a failed replacement then left that
    rewrite as the archive (2026-12-17 review)."""
    path = tmp_path / "history.parquet"

    def extend(raw):
        raw["x_note"] = "kept"
        del raw["status_reason"]

    alias = legacy_only_alias(path, extend)
    original = alias.read_bytes()
    canonical = tmp_path / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    real_write = history_module._write_archive

    def fail_the_replacement(text, target, *hook):
        if Path(target) == canonical and canonical.exists():
            raise OSError(28, "No space left on device")
        real_write(text, target, *hook)

    monkeypatch.setattr(history_module, "_write_archive", fail_the_replacement)
    with pytest.raises(HistoryDeferredError, match="No space"):
        append_history(make_forecast(21.0), path)
    assert not alias.exists()
    assert canonical.read_bytes() == original


def test_a_legacy_value_the_parser_coerces_cannot_block_a_revision(tmp_path):
    """A legacy coordinate written as "NaN" parses, but cannot be serialized
    again, so seeding from the parsed alias failed on every retry
    (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda raw: raw.update(latitude="NaN"))
    revised = make_forecast(21.0)
    assert append_history(revised, path) == 2
    assert not alias.exists()
    assert archived(path) == revised


def test_an_alias_that_cannot_be_read_defers_the_archive(tmp_path, monkeypatch):
    """Validation took an EIO on the alias for "no alias", so the revision was
    written beside it; readable again, the alias disagreed with it and the
    issue stayed an archive conflict after every retry (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda raw: None)
    real_read = history_module.read_regular_bytes

    def failing_read(target, signature):
        if Path(target) == alias:
            raise OSError(5, "Input/output error")
        return real_read(target, signature)

    monkeypatch.setattr(history_module, "read_regular_bytes", failing_read)
    revised = make_forecast(21.0)
    with pytest.raises(
        HistoryDeferredError, match="ForecastArchiveUnreadableError.*Input/output"
    ):
        append_history(revised, path)
    assert [entry.name for entry in (tmp_path / "served_forecasts").iterdir()] == [
        alias.name
    ]
    monkeypatch.setattr(history_module, "read_regular_bytes", real_read)
    assert append_history(revised, path) == 0
    assert not alias.exists()
    assert archived(path) == revised
    assert load_archived_forecast(path, ISSUED.isoformat()) == revised


def test_an_unreadable_canonical_archive_defers_the_write(tmp_path, monkeypatch):
    """With no alias, nothing read the canonical archive before the unchanged
    check, which took an EIO for "differs" and replaced the file it could not
    read (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    before = canonical.read_bytes()
    real_read = history_module.read_regular_bytes

    def failing_read(target, signature):
        if Path(target) == canonical:
            raise OSError(5, "Input/output error")
        return real_read(target, signature)

    monkeypatch.setattr(history_module, "read_regular_bytes", failing_read)
    revised = make_forecast(21.0)
    with pytest.raises(
        HistoryDeferredError, match="ForecastArchiveUnreadableError.*Input/output"
    ):
        append_history(revised, path)
    assert canonical.read_bytes() == before
    monkeypatch.setattr(history_module, "read_regular_bytes", real_read)
    assert append_history(revised, path) == 0
    assert archived(path) == revised


def test_a_seeded_nan_alias_stays_retryable_when_removal_fails(tmp_path, monkeypatch):
    """Seeded from a legacy "NaN" alias, the canonical file holds the alias's
    text, yet parses unequal to it. When removing the alias failed, the retry
    took the two for a conflict and replaced the canonical file beside the
    alias, an issue no later append could read (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda raw: raw.update(latitude="NaN"))
    real_unlink = Path.unlink

    def failing_unlink(self, missing_ok=False):
        if self == alias:
            raise OSError(5, "Input/output error")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    revised = make_forecast(21.0)
    with pytest.raises(HistoryDeferredError, match="Input/output"):
        append_history(revised, path)
    assert alias.exists()
    # Between the failed removal and the retry, the issue holds the seeded
    # legacy document, which the reader cannot replay; station evidence
    # took its rows anyway (2026-12-17 review).
    with pytest.raises(ForecastArchiveError):
        load_archived_forecast(path, ISSUED.isoformat())
    assert station_history(load_history(path), path).is_empty()
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert append_history(revised, path) == 0
    assert not alias.exists()
    assert archived(path) == revised
    # The issue replays: the reader and the gate see the revision.
    assert load_archived_forecast(path, ISSUED.isoformat()) == revised
    kept = station_history(load_history(path), path)
    assert kept.filter(pl.col("product") == "hourly")["y_pred"].to_list() == [21.0]


@pytest.mark.parametrize(("readable", "completes"), [(0, False), (1, True)])
def test_the_canonical_archive_is_read_before_any_alias_goes(
    tmp_path, monkeypatch, readable, completes
):
    """With an equivalent alias, the canonical file was read again after the
    alias was removed; that read could fail after the aliases had gone
    (2026-12-17 review). Then it was still read twice, once for the write
    and once for the alias comparison, so a second-read error deferred a
    write the first read had made safe (2026-12-17 review). One read now
    decides both, before any change: a failure there defers with the alias
    kept."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    alias = offset_alias(path, make_forecast())
    before = canonical.read_bytes()
    real_read = history_module.read_regular_bytes
    reads = []

    def flaky_read(target, signature):
        if Path(target) == canonical:
            reads.append(target)
            if len(reads) > readable:
                raise OSError(5, "Input/output error")
        return real_read(target, signature)

    monkeypatch.setattr(history_module, "read_regular_bytes", flaky_read)
    revised = make_forecast(21.0)
    if completes:
        assert append_history(revised, path) == 2
        assert not alias.exists()
        assert archived(path) == revised
        assert len(reads) == 1
        return
    with pytest.raises(HistoryDeferredError, match="Input/output"):
        append_history(revised, path)
    assert alias.exists()
    assert canonical.read_bytes() == before


def test_archive_writes_keep_the_text_line_endings(tmp_path, monkeypatch):
    """The seed went through a stream that translates newlines, so on Windows
    a CRLF alias became CR-CR-LF in the canonical file, the copy left behind
    when the revision's write then failed (2026-12-17 review)."""
    path = tmp_path / "history.parquet"
    alias = legacy_only_alias(path, lambda raw: None)
    alias.write_bytes(alias.read_bytes().replace(b"\n", b"\r\n"))
    original = alias.read_bytes()
    canonical = tmp_path / "served_forecasts" / "2026-03-22T17-00-00_00-00.json"
    real_write = history_module._write_archive

    def fail_the_replacement(text, target, *hook):
        if canonical.exists():
            raise OSError(28, "No space left on device")
        real_write(text, target, *hook)

    monkeypatch.setattr(history_module, "_write_archive", fail_the_replacement)
    with pytest.raises(HistoryDeferredError, match="No space"):
        append_history(make_forecast(21.0), path)
    assert canonical.read_bytes() == original


def test_an_archive_write_keeps_its_bytes_and_leaves_storage_alone(tmp_path):
    """The line-ending fix added an option to ``storage``, which is in the
    evidence identity's import closure, so it rotated that identity and
    voided approvals for a change to archives alone (2026-12-17 review).
    The archive writes its own bytes instead."""
    target = tmp_path / "served_forecasts" / "archive.json"
    target.parent.mkdir()
    history_module._write_archive('{"a": 1}\r\n{"b": 2}\n', target)
    assert target.read_bytes() == b'{"a": 1}\r\n{"b": 2}\n'
    assert [entry.name for entry in target.parent.iterdir()] == ["archive.json"]
    assert "newline" not in inspect.signature(atomic_write_text).parameters


def test_a_legacy_only_archive_moves_to_its_canonical_name(tmp_path):
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path)
    (canonical,) = (tmp_path / "served_forecasts").glob("*.json")
    canonical.unlink()
    alias = offset_alias(path, make_forecast())
    explained = replace(make_forecast(), status_reason="provider outage")
    assert append_history(explained, path) == 0
    assert not alias.exists()
    assert archived(path) == explained


def test_collapsing_compares_only_rows_that_can_repeat(tmp_path):
    """Comparing every column of every row took about three times the
    memory of the context load (2026-12-17 review). Only rows sharing an
    issue, product, variable and time are compared, with the same result."""
    path = tmp_path / "history.parquet"
    for hour in range(4):
        issue = (ISSUED + timedelta(hours=hour)).isoformat()
        append_history(replace(make_forecast(), issued_at=issue), path)
        if hour % 2:
            append_history(replace(make_forecast(21.0), issued_at=issue), path)
            append_history(replace(make_forecast(22.0), issued_at=issue), path)
    history = load_history(path)
    expected = history.unique(
        subset=[
            name
            for name in HISTORY_SCHEMA
            if name not in {"serving_build", "revision", "document_sha256"}
        ],
        keep="last",
        maintain_order=True,
    )
    collapsed = collapse_repeated_rows(history)
    assert collapsed.equals(expected)
    assert collapsed.height == history.height - 4
    unrevised = history.filter(pl.col("revision") == 1)
    assert collapse_repeated_rows(unrevised).equals(unrevised)


def _predictions(path):
    """The hourly predictions every revision of the issue recorded."""
    issue = load_history(path).filter(
        (pl.col("issued_at") == ISSUED) & (pl.col("product") == "hourly")
    )
    return sorted(set(issue["y_pred"].to_list()))


def _served_while_waiting(monkeypatch, path, forecast):
    """Serve ``forecast`` while the queue holds its issue."""
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_complete_repairs", lambda *_: {_issue()})
        with pytest.raises(HistoryDeferredError) as raised:
            append_history(forecast, path, serving_build="a")
    return raised.value


def test_a_retry_after_a_byte_identical_republication_queues_again(
    tmp_path, monkeypatch
):
    """21 queued against 19, bf1547e served 19 again byte for byte, then 21
    again while the queue was held: matched on its digest, the retry kept
    the entry, the drain dropped it, and readers had 21 while the archive
    kept 19 (2026-12-18 review). The retry sees the rewrite and queues."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    retried = _served_while_waiting(monkeypatch, path, make_forecast(21.0))
    assert retried.queued
    first, again = queued_repairs(path)
    assert first.archive_stamp != again.archive_stamp
    assert _next_hour(path) == [
        f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}",
        _completed(),
    ]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def _without_stamps(path):
    """The queue as a build before archive stamps left it."""
    for entry in queued_repairs(path):
        raw = json.loads(entry.path.read_text())
        raw.pop("archive_stamp", None)
        entry.path.write_text(json.dumps(raw))


def test_a_retry_adds_the_stamp_an_older_entry_lacks(tmp_path, monkeypatch):
    """Entries queued before stamps hold an unread copy, since none shows
    nothing served since; serving the newest document again reused the
    unstamped entry, and the issue stayed held (2026-12-18 review). The
    retry queues it with a stamp, which settles the copy."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()
    _unread_then(monkeypatch, path, target, make_forecast(21.0))
    _without_stamps(path)
    (held,) = _next_hour(path)
    assert "it recorded no archive time" in held
    publish_document(make_forecast(21.0), target, path, now=ISSUED)
    *_, last = queued_repairs(path)
    assert last.archive_stamp is not None
    assert _next_hour(path) == [
        _recorded_only(last),
        _completed(build),
        _completed(build),
    ]
    assert _archived(path) == make_forecast(21.0)


def test_a_stale_entry_does_not_hide_a_later_ones_evidence(tmp_path, monkeypatch):
    """An unread copy of 21, then 22 queued against 19; bf1547e served 19
    again, then 23 queued with the new time. The search stopped at 22, so
    the copy held, and readers had 23 while the archive kept 19 (2026-12-18
    review). 23 settles the copy; 22, served before 19 again, is dropped."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()
    _unread_then(monkeypatch, path, target, make_forecast(22.0))
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    publish_document(make_forecast(23.0), target, path, now=ISSUED)
    *_, last = queued_repairs(path)
    assert _next_hour(path) == [
        _recorded_only(last),
        f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}",
        _completed(build),
    ]
    assert _archived(path) == make_forecast(23.0)
    assert _predictions(path) == [19.0, 20.0, 21.0, 23.0]


def test_a_settled_copy_leaves_the_archive_to_the_entry_after_it(tmp_path, monkeypatch):
    """The settled copy of 21 completed, writing its archive, then the disk
    filled on 22's: stations scored 21 while readers had 22, where the
    archive had kept 19 (2026-12-18 review). The copy records its rows and
    leaves the archive to 22, which completes once it can be written."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()
    _unread_then(monkeypatch, path, target, make_forecast(22.0))
    *_, last = queued_repairs(path)
    real_write = history_module._write_archive
    refused = make_forecast(22.0).to_json()

    def full_for_22(text, archive, *hook):
        if text == refused:
            raise OSError(28, "No space left on device")
        real_write(text, archive, *hook)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_write_archive", full_for_22)
        recorded, held = _next_hour(path)
    assert recorded == _recorded_only(last)
    assert "No space left on device" in held
    assert _archived(path) == make_forecast(19.0)
    assert _predictions(path) == [19.0, 20.0, 21.0, 22.0]
    assert _next_hour(path) == [_completed(build)]
    assert _archived(path) == make_forecast(22.0)
    assert _predictions(path) == [19.0, 20.0, 21.0, 22.0]


def test_the_hold_messages_instructions_release_it(tmp_path, monkeypatch):
    """With 19 rewritten byte for byte, the archive_before the message gave
    was already the entry's, its stamp still showed the rewrite, and the
    hold repeated (2026-12-18 review). Its fields, merged as printed,
    complete the entry."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    dropped, held = _next_hour(path)
    assert dropped == (
        f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}"
    )
    _, copy = queued_repairs(path)
    assert copy.archive_before == _digest(make_forecast(19.0))
    assert f'"archive_before": "{copy.archive_before}"' in held
    assert '"archive_stamp": null' in held
    _follow(held, copy)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(21.0)


def _no_time(descriptor):
    raise OSError(5, "Input/output error")


def test_a_time_that_cannot_be_read_keeps_the_entry(tmp_path, monkeypatch):
    """A failed lookup of the archive's time compared as a time, and the
    drain dropped the pending forecast (2026-12-18 review). Without it, a
    stamped entry waits, and one queued then keeps its baseline."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_file_time", _no_time)
        (held,) = _next_hour(path)
        assert "cannot read the time of the archive" in held
        (entry,) = queued_repairs(path)
        assert entry.outcome is None
        assert _archived(path) == make_forecast()
        retried = _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    assert retried.queued
    _, unstamped = queued_repairs(path)
    assert unstamped.archive_before == _digest(make_forecast())
    assert unstamped.archive_stamp is None
    assert _next_hour(path) == [_completed(), _completed()]
    assert _archived(path) == make_forecast(22.0)


def _served_again(path):
    return f"dropped the queued history of {_issue()}: {history_module.SERVED_AGAIN}"


@pytest.mark.parametrize("republished", [False, True])
def test_a_retry_whose_archive_time_cannot_be_read_keeps_the_stamp(
    tmp_path, monkeypatch, republished
):
    """19 archived, 21 queued with its time; 21 served again while only the
    time could not be read was queued without a stamp, so once bf1547e
    served 19 again byte for byte, the stamped 21 was dropped and the
    unstamped one archived 21 after readers had 19 (2026-12-18 review). The
    retry keeps the entry's baseline and stamp, unread, and so waits."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_file_time", _no_time)
        assert _served_while_waiting(monkeypatch, path, make_forecast(21.0)).queued
    first, copy = queued_repairs(path)
    assert (copy.baseline_unread, copy.archive_before, copy.archive_stamp) == (
        True,
        first.archive_before,
        first.archive_stamp,
    )
    if republished:
        _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
        dropped, held = _next_hour(path)
        assert dropped == _served_again(path)
        assert ", or its time, could not be read" in held
        assert _archived(path) == make_forecast(19.0)
    else:
        assert _next_hour(path) == [_completed(), _completed()]
        assert _archived(path) == make_forecast(21.0)


def _refusing(monkeypatch, forecast):
    """Fill the disk only when writing ``forecast``'s archive."""
    real_write = history_module._write_archive
    refused = forecast.to_json()

    def full(text, archive, *hook):
        if text == refused:
            raise OSError(28, "No space left on device")
        real_write(text, archive, *hook)

    monkeypatch.setattr(history_module, "_write_archive", full)


def test_a_completion_that_wrote_nothing_vouches_for_nothing(tmp_path, monkeypatch):
    """Unread 21, then 19, 22 and, after bf1547e served 19 again, 23. 19
    completed without writing, as the archive held it; counted as the
    queue's write, it let 22 skip its stamp and replace 19, and when 23's
    write failed, stations scored 22 while readers had 23 (2026-12-18
    review). Only a write counts: 22 is dropped, and 19 stays."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    for value in (19.0, 22.0):
        _served_while_waiting(monkeypatch, path, make_forecast(value))
    _republished_as_bf1547e(monkeypatch, make_forecast(19.0), path)
    _served_while_waiting(monkeypatch, path, make_forecast(23.0))
    *_, last = queued_repairs(path)
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(23.0))
        *notes, held = _next_hour(path)
    assert notes == [
        _dropped(),
        _recorded_only(last),
        _completed(),
        _served_again(path),
    ]
    assert "No space left on device" in held
    assert _archived(path) == make_forecast(19.0)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(23.0)
    assert _predictions(path) == [19.0, 20.0, 21.0, 23.0]


@pytest.mark.parametrize("republished", [False, True])
def test_the_queues_last_write_is_known_across_drains(
    tmp_path, monkeypatch, republished
):
    """21 archived by the queue, then 22's write failed. The next drain knew
    the queue's write by its digest alone, so 22 replaced an archive bf1547e
    had served again byte for byte. The write's time is recorded with its
    outcome, and the next drain compares it."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, _ = queued_repairs(path)
    canonical = (
        path.parent / "served_forecasts" / history_module._archive_name(_issue())
    )
    assert first.archive_written == (
        f"{_digest(make_forecast(21.0))}@{canonical.stat().st_mtime_ns}"
    )
    if republished:
        _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
        assert _next_hour(path) == [_dropped()]
        assert _archived(path) == make_forecast(21.0)
    else:
        assert _next_hour(path) == [_completed()]
        assert _archived(path) == make_forecast(22.0)


def test_a_retry_of_the_archived_document_adds_a_missing_stamp(tmp_path, monkeypatch):
    """Unread 21 ahead of 19, queued before stamps, with 19 archived: 19
    served again was taken for a retry, as its archive held it, so nothing
    settled 21, and its revision stayed missing (2026-12-18 review). The
    retry adds the stamp the entry lacks."""
    path = tmp_path / "history.parquet"
    target = tmp_path / "forecast.json"
    build = evaluation_module.serving_identity()
    append_history(make_forecast(), path, serving_build="a")
    _queue_without_rows(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(19.0))
    _without_stamps(path)
    dropped, held = _next_hour(path)
    assert dropped == _dropped()
    assert "it recorded no archive time" in held
    publish_document(make_forecast(19.0), target, path, now=ISSUED)
    *_, last = queued_repairs(path)
    assert last.archive_stamp is not None
    assert _next_hour(path) == [
        _recorded_only(last),
        _completed(),
        _completed(build),
    ]
    assert _archived(path) == make_forecast(19.0)
    assert _predictions(path) == [19.0, 20.0, 21.0]


def _interrupt_once(monkeypatch, where):
    """Fail once after a repair wrote the archive: flushing it, or recording
    its outcome."""
    failures = iter([OSError(5, "Input/output error")])
    match where:
        case "flush":
            real_sync = history_module._sync_issue

            def sync(history_path, issue, *, completed):
                if completed and (error := next(failures, None)) is not None:
                    raise error
                real_sync(history_path, issue, completed=completed)

            monkeypatch.setattr(history_module, "_sync_issue", sync)
        case "outcome":
            real_record = history_module.record_outcome

            def record(repair, outcome, **recorded):
                if (error := next(failures, None)) is not None:
                    raise error
                real_record(repair, outcome, **recorded)

            monkeypatch.setattr(history_module, "record_outcome", record)


def _interrupted_after_writing_21(monkeypatch, path, where):
    """20 archived, 21 and 22 queued against it; the drain writes 21's
    archive and is interrupted before 21 records its outcome."""
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _interrupt_once(patched, where)
        _next_hour(path)
    assert _archived(path) == make_forecast(21.0)


@pytest.mark.parametrize("where", ["flush", "outcome"])
def test_an_interrupted_repair_keeps_its_archive_write(tmp_path, monkeypatch, where):
    """Run again, 21 found its document archived and recorded no write, so
    22 took the queue's own write for another build's and was dropped:
    readers had 22, stations 21, and the queue was empty (2026-12-18
    review). The file it installs is noted on the entry, with its time,
    before it is installed."""
    path = tmp_path / "history.parquet"
    _interrupted_after_writing_21(monkeypatch, path, where)
    first, _ = queued_repairs(path)
    archive = history_module.canonical_archive(path, _issue())
    assert (first.outcome, first.archive_written) == (
        None,
        f"{_digest(make_forecast(21.0))}@{archive.stat().st_mtime_ns}",
    )
    assert _next_hour(path) == [_completed(), _completed()]
    assert _archived(path) == make_forecast(22.0)
    assert queued_repairs(path) == ()


@pytest.mark.parametrize(
    "note",
    [
        "absent",
        "a digest alone",
        "malformed",
        "legacy timed note",
        "bare integer evidence",
        "wrong-stamp evidence",
    ],
)
def test_an_interrupted_write_without_a_note_holds_the_next_entry(
    tmp_path, monkeypatch, note
):
    """A build that did not note its writes first, noted only their digest,
    or left an unversioned/mismatched timed note leaves no proven evidence
    of which file it installed: the next entry waits for an operator instead
    of being dropped or silently replacing the archive."""
    path = tmp_path / "history.parquet"
    _interrupted_after_writing_21(monkeypatch, path, "flush")
    first, _ = queued_repairs(path)
    raw = json.loads(first.path.read_text())
    digest = _digest(make_forecast(21.0))
    match note:
        case "absent":
            raw.pop("archive_written", None)
            raw.pop("write_evidence", None)
        case "a digest alone":
            raw["archive_written"] = digest
            raw.pop("write_evidence", None)
        case "malformed":  # any suffix was taken for a time (2026-12-18 review)
            raw["archive_written"] = f"{digest}@unreadable"
            raw.pop("write_evidence", None)
        case "legacy timed note":  # #250 timed note without write_evidence
            raw.pop("write_evidence", None)
        case "bare integer evidence":  # #251 bare int write_evidence
            raw["write_evidence"] = 2
        case "wrong-stamp evidence":
            raw["write_evidence"] = f"2:{digest}@1"
    first.path.write_text(json.dumps(raw))
    completed, held = _next_hour(path)
    assert completed == _completed()
    assert "which recorded no write" in held
    assert _archived(path) == make_forecast(21.0)
    first_after, waiting = queued_repairs(path)
    assert (first_after.archive_written, first_after.write_evidence) == (
        "unchanged",
        None,
    )
    _follow(held, waiting)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(22.0)
    assert queued_repairs(path) == ()


def test_a_retry_read_without_its_time_gives_way_to_a_later_document(
    tmp_path, monkeypatch
):
    """19 archived, 21 queued; 21 served again while only the archive's
    time could not be read, then bf1547e served 23. The retry read 19, so 23
    came after it, yet it waited for an operator (2026-12-18 review). It is
    dropped, as the entry it copies is."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_file_time", _no_time)
        _served_while_waiting(monkeypatch, path, make_forecast(21.0))
    _, copy = queued_repairs(path)
    assert (copy.baseline_unread, copy.time_unread) == (True, True)
    _older_writer(monkeypatch, make_forecast(23.0), path)
    assert _next_hour(path) == [_dropped(), _dropped()]
    assert _archived(path) == make_forecast(23.0)
    assert queued_repairs(path) == ()


def _recorded_as(entry, **fields):
    """Rewrite ``entry`` as an earlier build recorded it: ``fields`` merged,
    without this build's ``write_evidence``; a ``None`` field removed."""
    raw = json.loads(entry.path.read_text()) | fields
    raw.pop("write_evidence", None)
    entry.path.write_text(
        json.dumps({key: value for key, value in raw.items() if value is not None})
    )


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        ("absent", "whose write an earlier build recorded"),
        ("a digest alone", "whose write an earlier build recorded"),
        ("a stamp", "whose write an earlier build recorded"),
        ("bare integer version", "whose write an earlier build recorded"),
        ("malformed", "which recorded no write it made"),
    ],
)
def test_a_write_an_earlier_build_recorded_holds_the_next_entry(
    tmp_path, monkeypatch, record, reason
):
    """An earlier build's record of a write proves none: #249 recorded
    another build's file as its own after a failed install, with the same
    ``digest@time`` as this build's evidence, and an upgrade let the next
    entry replace that build's document (2026-12-18 review). Where the
    record is the only reason to replace the archive, the next entry waits
    for an operator; so does one behind a malformed record."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, waiting = queued_repairs(path)
    digest = _digest(make_forecast(21.0))
    stamp = history_module.canonical_archive(path, _issue()).stat().st_mtime_ns
    written = {
        "absent": None,
        "a digest alone": digest,
        "a stamp": f"{digest}@{stamp}",
        "bare integer version": f"{digest}@{stamp}",
        "malformed": f"{digest}@unreadable",
    }[record]
    extra = {"write_evidence": 2} if record == "bare integer version" else {}
    _recorded_as(first, archive_written=written)
    if extra:
        raw = json.loads(first.path.read_text()) | extra
        first.path.write_text(json.dumps(raw))
    (held,) = _next_hour(path)
    assert reason in held
    assert _archived(path) == make_forecast(21.0)
    _follow(held, waiting)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(22.0)
    assert queued_repairs(path) == ()


def test_a_stamp_249_recorded_for_another_builds_file_holds_after_an_upgrade(
    tmp_path, monkeypatch
):
    """20 archived, 21 and 22 queued. Under #249, 21's install failed after
    its note; bf1547e then served 21; #249 took its note for its own write,
    recorded bf1547e's file as written, and 22's repair failed. Upgraded,
    the next build took that stamp for its own evidence and archived 22
    while readers had 21 (2026-12-18 review). 22 waits for an operator."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _install_fails_once(patched)
        _next_hour(path)
    _older_writer(monkeypatch, make_forecast(21.0), path)
    first, waiting = queued_repairs(path)
    outside = history_module.canonical_archive(path, _issue()).stat().st_mtime_ns
    _recorded_as(
        first,
        outcome="completed",
        outcome_at="2026-03-22T19:00:00.000000+00:00",
        archive_written=f"{_digest(make_forecast(21.0))}@{outside}",
    )
    (held,) = _next_hour(path)
    assert "whose write an earlier build recorded" in held
    assert _archived(path) == make_forecast(21.0)
    _follow(held, waiting, keep=True)
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


@pytest.mark.parametrize("setup", ["no-op alone", "written then no-op"])
def test_a_write_of_another_document_retires_a_no_op_ahead(
    tmp_path, monkeypatch, setup
):
    """An entry that completed without a write (setting ``ahead.unwritten``)
    is retired once a later entry writes a different document: if bf1547e
    then serves the first document again, the next pending entry is dropped
    rather than held for an operator."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    if setup == "no-op alone":
        _fail_archive_once(monkeypatch, path, make_forecast(21.0))
        _served_while_waiting(monkeypatch, path, make_forecast(22.0))
        _served_while_waiting(monkeypatch, path, make_forecast(23.0))
        _older_writer(monkeypatch, make_forecast(21.0), path)
        completed_first, held_second = _next_hour(path)
        assert completed_first == _completed()
        assert "which recorded no write it made" in held_second
        first, second, _ = queued_repairs(path)
        assert first.archive_written == "unchanged"
        _follow(held_second, second)
        with monkeypatch.context() as patched:
            _refusing(patched, make_forecast(23.0))
            completed_second, held = _next_hour(path)
        assert completed_second == _completed()
        assert "No space left on device" in held
    else:
        _fail_archive_once(monkeypatch, path, make_forecast(21.0))
        _served_again_unread(monkeypatch, path, make_forecast(21.0))
        _served_while_waiting(monkeypatch, path, make_forecast(22.0))
        _served_while_waiting(monkeypatch, path, make_forecast(23.0))
        with monkeypatch.context() as patched:
            _refusing(patched, make_forecast(23.0))
            *completed, held = _next_hour(path)
        assert completed == [_completed()] * 3
        assert "No space left on device" in held
    assert _archived(path) == make_forecast(22.0)
    _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_a_staged_archive_whose_time_cannot_be_read_is_not_installed(
    tmp_path, monkeypatch
):
    """Without the staged file's time, nothing would tell the queue's
    install from another build's: the archive is left as it is, and the
    entry waits for the next drain."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))

    def no_time(staged):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_staged_time", no_time)
        (held,) = _next_hour(path)
    assert "Input/output error" in held
    assert _archived(path) == make_forecast()
    archives = path.parent / "served_forecasts"
    assert not [found for found in archives.iterdir() if found.suffix == ".tmp"]
    (waiting,) = queued_repairs(path)
    assert waiting.archive_written is None
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(21.0)


def _install_fails_once(monkeypatch):
    """Fail the next archive install, after its staged file was noted."""
    real_publish = history_module.publish_parquet
    failures = iter([OSError(5, "Input/output error")])

    def publish(staged, target):
        if (error := next(failures, None)) is not None:
            raise error
        real_publish(staged, target)

    monkeypatch.setattr(history_module, "publish_parquet", publish)


def test_a_noted_install_that_failed_leaves_a_later_publication(tmp_path, monkeypatch):
    """20 archived, 21 and 22 queued; the drain noted 21 and failed to
    install it, then bf1547e served 21. The note was taken for proof that
    the queue installed the archive, so 22 replaced that publication:
    readers had 21, stations 22, and the queue was empty (2026-12-18
    review). The note names the staged file by its time, which another
    build's file does not share, so 22 is dropped."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _install_fails_once(patched)
        (held,) = _next_hour(path)
    assert "Input/output error" in held
    assert _archived(path) == make_forecast()
    _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_completed(), _dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


@pytest.mark.parametrize("where", ["flush", "outcome"])
def test_an_interrupted_install_republished_by_bf1547e_drops_the_next_entry(
    tmp_path, monkeypatch, where
):
    """The queue installed 21 and was interrupted; bf1547e then served 21
    again byte for byte, after 22. The note took the republication for the
    queue's own install, and 22 replaced it (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    _interrupted_after_writing_21(monkeypatch, path, where)
    _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_completed(), _dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_a_retry_unread_after_a_time_unread_copy_is_queued_apart(tmp_path, monkeypatch):
    """19 archived, 21 queued; 21 served again while only the archive's time
    could not be read, bf1547e then served 23, and 21 was served again while
    the archive could not be read at all. That last serving was taken for a
    retry of the copy, whose reading of 19 dropped both: readers had 21,
    stations 23, and the queue was empty (2026-12-18 review). It is queued
    apart, and waits for an operator."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _older_writer(monkeypatch, make_forecast(19.0), path)
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_file_time", _no_time)
        _served_while_waiting(monkeypatch, path, make_forecast(21.0))
    _older_writer(monkeypatch, make_forecast(23.0), path)
    deferred = _served_again_unread(monkeypatch, path, make_forecast(21.0))
    assert str(deferred).endswith("; repair queued")
    *_, last = queued_repairs(path)
    assert (last.baseline_unread, last.time_unread) == (True, False)
    first, copy, held = _next_hour(path)
    assert first == copy == _dropped()
    assert "could not be read" in held
    assert _archived(path) == make_forecast(23.0)
    assert [entry.outcome for entry in queued_repairs(path)] == [
        "dropped",
        "dropped",
        None,
    ]


def test_a_later_entry_settles_one_held_behind_an_unwritten_document(
    tmp_path, monkeypatch
):
    """bf1547e served 21 after 22 was queued; 21's entry then completed
    without a write, and 22 waited, as it must. 23, served next with the
    archive's stamp, waited behind it at every drain, unarchived
    (2026-12-18 review). 23 shows that nothing was served since, so 22
    records its rows and 23 archives the issue."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    _older_writer(monkeypatch, make_forecast(21.0), path)
    completed, held = _next_hour(path)
    assert completed == _completed()
    assert "which recorded no write" in held
    _served_while_waiting(monkeypatch, path, make_forecast(23.0))
    recorded, completed = _next_hour(path)
    assert "served after it with nothing served since" in recorded
    assert completed == _completed()
    assert _archived(path) == make_forecast(23.0)
    assert queued_repairs(path) == ()


def test_a_recorded_write_ahead_still_shows_a_republication(tmp_path, monkeypatch):
    """The queue wrote 21, an unread copy of it then completed without a
    write, and 22's write failed; bf1547e then served 21 again byte for
    byte. The copy's missing write held 22 for an operator, offering to
    complete it over the newer publication, though the queue's recorded
    write showed the archive's time had moved (2026-12-18 review). 22 is
    dropped."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        written, unwritten, held = _next_hour(path)
    assert written == unwritten == _completed()
    assert "No space left on device" in held
    _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_rollback_to_249_cannot_preserve_write_evidence_across_overwritten_stamp(
    tmp_path, monkeypatch
):
    """This build notes ``archive_written`` and ``write_evidence`` bound to
    the staged stamp before install. If install fails and a rollback to #249
    then overwrites ``archive_written`` (via ``raw | changes``) with
    bf1547e's file time, the surviving ``write_evidence`` token still names
    the earlier staged stamp, so upgrading back holds the next entry instead
    of replacing bf1547e's archive."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _install_fails_once(patched)
        _next_hour(path)
    first, waiting = queued_repairs(path)
    assert first.write_evidence is not None
    _older_writer(monkeypatch, make_forecast(21.0), path)
    archive = history_module.canonical_archive(path, _issue())
    outside = archive.stat().st_mtime_ns + 1_000_000
    os.utime(archive, ns=(outside, outside))
    # Simulate #249's ``raw | changes`` leaving the sibling write_evidence key intact.
    raw = json.loads(first.path.read_text()) | {
        "outcome": "completed",
        "outcome_at": "2026-03-22T19:00:00.000000+00:00",
        "archive_written": f"{_digest(make_forecast(21.0))}@{outside}",
    }
    first.path.write_text(json.dumps(raw))
    (held,) = _next_hour(path)
    assert "whose write an earlier build recorded" in held
    assert _archived(path) == make_forecast(21.0)
    _follow(held, waiting, keep=True)
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_a_malformed_record_after_a_valid_write_of_the_same_document_holds(
    tmp_path, monkeypatch
):
    """A malformed ``archive_written`` on a second completed entry of the
    same document must not silently inherit the first entry's valid write
    (which would drop the next entry if the archive moved to a new time)."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_again_unread(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        first_msg, second_msg, held = _next_hour(path)
    assert first_msg == second_msg == _completed()
    assert "No space left on device" in held
    _, second, waiting = queued_repairs(path)
    digest = _digest(make_forecast(21.0))
    raw = json.loads(second.path.read_text()) | {"archive_written": f"{digest}@corrupt"}
    second.path.write_text(json.dumps(raw))
    archive = history_module.canonical_archive(path, _issue())
    later = archive.stat().st_mtime_ns + 1_000_000
    os.utime(archive, ns=(later, later))
    (held,) = _next_hour(path)
    assert "which recorded no write it made" in held
    assert _archived(path) == make_forecast(21.0)
    _follow(held, waiting, keep=True)
    assert _next_hour(path) == [f"removed the finished queue entries of {_issue()}"]
    assert queued_repairs(path) == ()


@pytest.mark.parametrize(
    "scenario",
    [
        "auto-dropped then republished",
        "operator-dropped before normal",
        "operator-dropped before unread copy",
    ],
)
def test_a_dropped_entry_clears_prior_write_evidence(tmp_path, monkeypatch, scenario):
    """A ``dropped`` entry proves an outside writer took over the archive, so
    earlier write evidence ahead of it must not linger onto later entries."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    if scenario == "operator-dropped before unread copy":
        _served_again_unread(monkeypatch, path, make_forecast(22.0))
    else:
        _served_while_waiting(monkeypatch, path, make_forecast(23.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, second, third = queued_repairs(path)
    _recorded_as(first, archive_written=None)  # untimed legacy write of 21
    if scenario == "auto-dropped then republished":
        _older_writer(monkeypatch, make_forecast(25.0), path)
        real_record = history_module.record_outcome
        failed = False

        def fail_third(entry, outcome, **kwargs):
            nonlocal failed
            if entry.path == third.path and not failed:
                failed = True
                raise OSError(28, "No space left on device")
            real_record(entry, outcome, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(history_module, "record_outcome", fail_third)
            dropped, _, failed_msg = _next_hour(path)
        assert dropped == _dropped()
        assert "No space left on device" in failed_msg
        _older_writer(monkeypatch, make_forecast(21.0), path)
        assert _next_hour(path) == [_dropped()]
        assert _archived(path) == make_forecast(21.0)
        assert queued_repairs(path) == ()
        return
    # Operator confirms bf1547e wrote 21 and drops Entry 2.
    (held,) = _next_hour(path)
    assert "whose write an earlier build recorded" in held
    _follow(held, second, keep=True)
    if scenario == "operator-dropped before normal":
        assert _next_hour(path) == [_dropped()]
        assert _archived(path) == make_forecast(21.0)
        assert queued_repairs(path) == ()
    else:
        (held_copy,) = _next_hour(path)
        assert "served again while the archive" in held_copy
        assert "If it was served last" in held_copy


def test_an_unstamped_baseline_or_override_completes_when_archive_time_is_unreadable(
    tmp_path, monkeypatch
):
    """When an entry's own baseline allows completion without a stamp (for
    example after an operator merges the hold override JSON), an unreadable
    archive mtime must not fail early in ``_left_by_queue``."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, waiting = queued_repairs(path)
    digest = _digest(make_forecast(21.0))
    stamp = history_module.canonical_archive(path, _issue()).stat().st_mtime_ns
    _recorded_as(first, archive_written=f"{digest}@{stamp}")
    (held,) = _next_hour(path)
    _follow(held, waiting)
    with monkeypatch.context() as patched:
        patched.setattr(history_module, "_file_time", _no_time)
        assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(22.0)
    assert queued_repairs(path) == ()


@pytest.mark.parametrize("unread_copy", [False, True])
def test_a_moved_own_stamp_behind_a_legacy_write_of_it_waits(
    tmp_path, monkeypatch, unread_copy
):
    """When an entry expected 21 at t0 and the archive now holds 21 at t1,
    exactly as an earlier build recorded writing it ahead, that build's
    own rewrite (A, B, then A again) and another build serving 21 look
    alike. Dropped as served again, the entry lost the newest forecast
    (2026-12-19 review): a stamped entry waits for an operator, and an
    unread copy keeps its own hold."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, waiting = queued_repairs(path)
    archive = history_module.canonical_archive(path, _issue())
    d21 = _digest(make_forecast(21.0))
    t0 = archive.stat().st_mtime_ns
    t1 = t0 + 1_000_000
    os.utime(archive, ns=(t1, t1))
    _recorded_as(first, archive_written=f"{d21}@{t1}")
    raw = json.loads(waiting.path.read_text()) | {
        "archive_before": d21,
        "archive_stamp": f"{d21}@{t0}",
        "baseline_unread": unread_copy,
    }
    waiting.path.write_text(json.dumps(raw))
    if not unread_copy:
        (held,) = _next_hour(path)
        assert "rewritten since it was queued against those bytes" in held
        assert "whose write an earlier build recorded" in held
        assert _archived(path) == make_forecast(21.0)
        (_, still) = queued_repairs(path)
        assert still.outcome is None
        _follow(held, still)
        assert _next_hour(path) == [_completed()]
        assert _archived(path) == make_forecast(22.0)
        assert queued_repairs(path) == ()
    else:
        (held,) = _next_hour(path)
        assert "served again while the archive" in held
        assert "(the archive was rewritten since)" in held


def _as_earlier_build(entry, build):
    """Rewrite ``entry``'s write evidence as ``build`` recorded it: #251
    wrote a bare integer, #250 none; this build's stays."""
    raw = json.loads(entry.path.read_text())
    match build:
        case "#251":
            raw["write_evidence"] = 2
        case "#250":
            raw.pop("write_evidence", None)
    entry.path.write_text(json.dumps(raw))


def _stopping_at(monkeypatch, forecast):
    """Stop the drain on an I/O error when it reaches ``forecast``'s
    entry, before it records any of its rows."""
    real_complete = history_module._complete_repair
    stopped = forecast.to_json()

    def complete(path, repair, *rest):
        if repair.document == stopped:
            raise OSError(5, "Input/output error")
        return real_complete(path, repair, *rest)

    monkeypatch.setattr(history_module, "_complete_repair", complete)


def _queued_b_a_c(monkeypatch, path):
    """20 archived at t0; 22, 20 again and 23 queued against it."""
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(22.0))
    _served_while_waiting(monkeypatch, path, make_forecast())
    _served_while_waiting(monkeypatch, path, make_forecast(23.0))


def _drained_b_a(monkeypatch, path, build):
    """``_queued_b_a_c``, then a drain that writes 22, writes 20 again at
    t1, and stops before 23 records any rows; ``build`` recorded both
    writes. Returns 23's entry."""
    _queued_b_a_c(monkeypatch, path)
    with monkeypatch.context() as patched:
        _stopping_at(patched, make_forecast(23.0))
        *completed, held = _next_hour(path)
    assert completed == [_completed(), _completed()]
    assert "Input/output error" in held
    assert _archived(path) == make_forecast()
    written_b, written_a, newest = queued_repairs(path)
    for entry in (written_b, written_a):
        _as_earlier_build(entry, build)
    return newest


@pytest.mark.parametrize("build", ["this", "#251", "#250"])
def test_an_earlier_builds_a_b_a_drain_keeps_the_entry_behind_it(
    tmp_path, monkeypatch, build
):
    """20 archived; 22, 20 and 23 queued. A drain wrote 22, then 20 again,
    and stopped before 23 recorded any rows. Resumed after an upgrade from
    #251 or #250, 23 was dropped as served again, though the queue itself
    had rewritten 20, and the only queued copy of the newest forecast was
    lost (2026-12-19 review). This build's own records complete it; an
    earlier build's, matching the archive exactly, hold it for an operator,
    who completes it."""
    path = tmp_path / "history.parquet"
    newest = _drained_b_a(monkeypatch, path, build)
    if build == "this":
        assert _next_hour(path) == [_completed()]
    else:
        (held,) = _next_hour(path)
        assert "rewritten since it was queued against those bytes" in held
        assert "whose write an earlier build recorded" in held
        assert _archived(path) == make_forecast()
        *_, waiting = queued_repairs(path)
        assert (waiting.path, waiting.outcome) == (newest.path, None)
        _follow(held, waiting)
        assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(23.0)
    assert queued_repairs(path) == ()


def test_a_later_entry_settles_one_behind_an_earlier_builds_a_b_a(
    tmp_path, monkeypatch
):
    """24, served after the #251 drain stopped, read 20 as that drain left
    it, time included: nothing was served since, so 23 records its rows and
    24 archives the issue."""
    path = tmp_path / "history.parquet"
    _drained_b_a(monkeypatch, path, "#251")
    _served_while_waiting(monkeypatch, path, make_forecast(24.0))
    *_, settling = queued_repairs(path)
    assert _next_hour(path) == [_recorded_only(settling), _completed()]
    assert _archived(path) == make_forecast(24.0)
    assert queued_repairs(path) == ()


def test_an_entry_queued_between_earlier_build_drains_waits_behind_the_hold(
    tmp_path, monkeypatch
):
    """20 archived; 22, 20 and 23 queued. A #251 drain wrote 22 and failed
    on 20; 24 was queued against 22; the next drain wrote 20 again and
    stopped before 23. 23 was dropped as served again, which cleared the
    queue's evidence, so 24 was dropped as replaced by another build
    (2026-12-19 review). 23 waits, and 24 behind it; completed, both run."""
    path = tmp_path / "history.parquet"
    _queued_b_a_c(monkeypatch, path)
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast())
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    _served_while_waiting(monkeypatch, path, make_forecast(24.0))
    with monkeypatch.context() as patched:
        _stopping_at(patched, make_forecast(23.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "Input/output error" in held
    written_b, written_a, newest, last = queued_repairs(path)
    assert last.archive_before == _digest(make_forecast(22.0))
    for entry in (written_b, written_a):
        _as_earlier_build(entry, "#251")
    (held,) = _next_hour(path)
    assert "whose write an earlier build recorded" in held
    assert [entry.outcome for entry in queued_repairs(path)] == [
        "completed",
        "completed",
        None,
        None,
    ]
    assert _archived(path) == make_forecast()
    _follow(held, newest)
    assert _next_hour(path) == [_completed(), _completed()]
    assert _archived(path) == make_forecast(24.0)
    assert queued_repairs(path) == ()


@pytest.mark.parametrize("build", ["#251", "#250"])
def test_an_interrupted_rewrite_after_another_document_holds_the_next_entry(
    tmp_path, monkeypatch, build
):
    """As above, but the drain was interrupted after writing 20 again,
    before recording it: 20 now completes without a write it can prove,
    and 23, whose own stamp moved with that rewrite, waits instead of
    being dropped as served again (2026-12-19 review)."""
    path = tmp_path / "history.parquet"
    _queued_b_a_c(monkeypatch, path)
    real_record = history_module.record_outcome
    interrupted = make_forecast().to_json()

    def record(repair, outcome, **recorded):
        if repair.document == interrupted:
            raise OSError(5, "Input/output error")
        real_record(repair, outcome, **recorded)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "record_outcome", record)
        *completed, held = _next_hour(path)
    assert completed == [_completed(), _completed()]
    assert "completed, but could not record that" in held
    written_b, noted_a, newest = queued_repairs(path)
    assert noted_a.outcome is None
    assert noted_a.archive_written is not None
    for entry in (written_b, noted_a):
        _as_earlier_build(entry, build)
    completed, held = _next_hour(path)
    assert completed == _completed()
    assert "rewritten since it was queued against those bytes" in held
    assert "which recorded no write it made" in held
    assert _archived(path) == make_forecast()
    _follow(held, newest)
    assert _next_hour(path) == [_completed()]
    assert _archived(path) == make_forecast(23.0)
    assert queued_repairs(path) == ()


def test_a_later_entry_settles_one_held_behind_a_legacy_write(tmp_path, monkeypatch):
    """A settling entry behind one held for an earlier build's write record
    records the held entry's rows and archives the issue."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, _ = queued_repairs(path)
    digest = _digest(make_forecast(21.0))
    stamp = history_module.canonical_archive(path, _issue()).stat().st_mtime_ns
    _recorded_as(first, archive_written=f"{digest}@{stamp}")
    _served_while_waiting(monkeypatch, path, make_forecast(23.0))
    recorded, completed = _next_hour(path)
    assert "served after it with nothing served since" in recorded
    assert completed == _completed()
    assert _archived(path) == make_forecast(23.0)
    assert queued_repairs(path) == ()


def test_a_timed_legacy_write_republished_at_another_time_drops(tmp_path, monkeypatch):
    """When an earlier build recorded ``21@t1`` and bf1547e later republished
    21 at ``t2 != t1``, the next entry is dropped rather than held."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _refusing(patched, make_forecast(22.0))
        completed, held = _next_hour(path)
    assert completed == _completed()
    assert "No space left on device" in held
    first, _ = queued_repairs(path)
    digest = _digest(make_forecast(21.0))
    t1 = history_module.canonical_archive(path, _issue()).stat().st_mtime_ns
    _recorded_as(first, archive_written=f"{digest}@{t1}")
    _republished_as_bf1547e(monkeypatch, make_forecast(21.0), path)
    assert _next_hour(path) == [_dropped()]
    assert _archived(path) == make_forecast(21.0)
    assert queued_repairs(path) == ()


def test_dropped_entry_clears_stale_pending_write_note(tmp_path, monkeypatch):
    """If an install fails after ``note_archive_write`` and an outside writer
    then replaces the archive, recording ``dropped`` clears the stale
    ``archive_written`` and ``write_evidence`` fields from the entry."""
    path = tmp_path / "history.parquet"
    append_history(make_forecast(), path, serving_build="a")
    _fail_archive_once(monkeypatch, path, make_forecast(21.0))
    _served_while_waiting(monkeypatch, path, make_forecast(22.0))
    with monkeypatch.context() as patched:
        _install_fails_once(patched)
        _next_hour(path)
    first, second = queued_repairs(path)
    assert first.archive_written is not None and first.write_evidence is not None
    _older_writer(monkeypatch, make_forecast(25.0), path)
    real_record = history_module.record_outcome

    def stop_second(entry, outcome, **kwargs):
        if entry.path == second.path:
            raise OSError(28, "No space left on device")
        real_record(entry, outcome, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(history_module, "record_outcome", stop_second)
        dropped, _, failed = _next_hour(path)
    assert dropped == _dropped()
    assert "No space left on device" in failed
    first_after, _ = queued_repairs(path)
    assert (
        first_after.outcome,
        first_after.archive_written,
        first_after.write_evidence,
    ) == ("dropped", None, None)
    raw = json.loads(first_after.path.read_text())
    assert "archive_written" not in raw and "write_evidence" not in raw


def test_written_time_and_evidence_parsing():
    """``_written_time`` accepts canonical signed ASCII nanosecond integers
    only, and ``_evidence`` accepts only string tokens."""
    from grounded_weather_forecast.serve.history import _written_time
    from grounded_weather_forecast.serve.history_repairs import _evidence

    d = "a" * 64
    assert _written_time(f"{d}@0", d) == "0"
    assert _written_time(f"{d}@123456789", d) == "123456789"
    assert _written_time(f"{d}@-1000000000", d) == "-1000000000"
    for bad in (
        None,
        "",
        d,
        f"{d}@",
        f"{d}@-0",
        f"{d}@0123",
        f"{d}@-0123",
        f"{d}@+123",
        f"{d}@123 ",
        f"{d}@123\n",
        f"{d}@123@456",
        f"{d}@unreadable",
        f"{d}@\u0661\u0662\u0663",  # Arabic-Indic digits
        f"{'b' * 64}@123",
    ):
        assert _written_time(bad, d) is None

    assert _evidence(f"2:{d}@123") == f"2:{d}@123"
    for bad_ev in (None, 2, True, False, 2.0, ["2"], {"v": 2}):
        assert _evidence(bad_ev) is None
