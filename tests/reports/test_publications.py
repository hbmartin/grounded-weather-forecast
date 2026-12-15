import base64
import hashlib
import json
import os
import shutil
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.config import (
    ConfigError,
    PublicationArchiveConfig,
    config_fingerprint,
)
from grounded_weather_forecast.reports.public_ranges import public_interval_summary
from grounded_weather_forecast.reports.served_intervals import ALL_LEADS
from grounded_weather_forecast.serve import publications
from grounded_weather_forecast.serve.publications import (
    INDEX_NAME,
    PublicationIndexMismatchError,
    archive_publisher_receipt,
    import_publications,
    scan_publications,
)
from grounded_weather_forecast.shadow_artifacts import BINDING, EvidenceError

ISSUE = datetime(2026, 12, 13, 15, 39, tzinfo=UTC)
HOUR = datetime(2026, 12, 13, 16, tzinfo=UTC)
REMOTE = "git@github.com:example/open-sun.git"


def payload(
    *,
    upper=68.0,
    issued=ISSUE,
    published=None,
    release="release",
):
    first_hour = (issued + timedelta(hours=1)).replace(minute=0, second=0)
    published = published or issued + timedelta(minutes=2)
    return {
        "schema_version": 2,
        "publisher_version": "2.4.4",
        "issued_at": issued.isoformat(),
        "published_at": published.isoformat(),
        "status": "ready",
        "release_ids": [release],
        "units": {"temp_f": "F", "humidity_pct": "percent"},
        "truth_semantics": {"temp_f": "mean", "humidity_pct": "mean"},
        "hourly": [
            {
                "valid_time": (first_hour + timedelta(hours=i)).isoformat(),
                "release_ids": {"temp_f": release, "humidity_pct": release},
                "quantiles": {
                    "temp_f": {"0.05": 60.0, "0.95": upper},
                    "humidity_pct": {"0.05": 35.0, "0.95": 65.0},
                },
            }
            for i in range(96)
        ],
    }


def receipt(doc, commit="a" * 40):
    raw = json.dumps(doc).encode()
    return {
        "schema_version": 1,
        "public_schema_version": 2,
        "commit_binding": BINDING,
        "source_sha256": "f" * 64,
        "commit": commit,
        "remote": REMOTE,
        "branch": "data",
        "issued_at": doc["issued_at"],
        "published_at": doc["published_at"],
        "publisher_version": doc["publisher_version"],
        "forecast_sha256": hashlib.sha256(raw).hexdigest(),
        "forecast_base64": base64.b64encode(raw).decode(),
    }


def test_public_payload_scores_at_published_boundary_and_deduplicates_held_issues(
    tmp_path,
):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    initial = receipt(payload())
    held = receipt(payload(upper=67.99, published=ISSUE + timedelta(hours=1)), "b" * 40)
    assert archive_publisher_receipt(config, initial)
    assert not archive_publisher_receipt(config, initial)
    assert archive_publisher_receipt(config, held)
    with pytest.raises(EvidenceError, match="destination"):
        archive_publisher_receipt(config, initial | {"remote": "wrong"})
    with pytest.raises(EvidenceError, match="payload"):
        archive_publisher_receipt(config, initial | {"forecast_sha256": "0" * 64})
    now = ISSUE + timedelta(days=5)
    scan = scan_publications(config, now=now)
    assert not scan.rejected and len(scan.records) == 2
    truth = pl.DataFrame(
        {
            "valid_hour": [HOUR],
            "t__temp_c__mean": [20.0],
            "t__humidity_pct__mean": [50.0],
        }
    )
    summary, rejected, index_error = public_interval_summary(
        config, truth, timezone="America/Los_Angeles", now=now
    )
    assert not rejected and index_error is None
    rows = summary.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)
    assert rows["coverage90"].to_list() == [1.0, 1.0]
    assert rows["pairs"].to_list() == [1, 1]
    assert rows["status"].to_list() == ["thin", "thin"]
    assert rows["width90_median"].to_list() == [30.0, 8.0]


def _git(repo, *args):
    binary = shutil.which("git")
    assert binary
    return subprocess.check_output([binary, "-C", str(repo), *args]).decode().strip()  # noqa: S603


def _counting_reads(monkeypatch) -> list[str]:
    decoded: list[str] = []
    original = publications._read_record

    def read(path, config):
        decoded.append(path.name)
        return original(path, config)

    monkeypatch.setattr(publications, "_read_record", read)
    return decoded


def _archive(config, issued, release, commit):
    assert archive_publisher_receipt(
        config, receipt(payload(issued=issued, release=release), commit)
    )


def test_scan_decodes_only_unindexed_and_window_records(tmp_path, monkeypatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    now = ISSUE + timedelta(days=45)
    # A release rolled back after a long absence keeps its first public issue,
    # even though that issue is outside the 30-day scoring window.
    _archive(config, now - timedelta(days=40), "rolled-back", "a" * 40)
    _archive(config, now - timedelta(days=3), "rolled-back", "b" * 40)
    _archive(config, now - timedelta(days=2), "new", "c" * 40)
    first = scan_publications(config, now=now)
    assert len(first.records) == 3
    index = config.archive_dir / INDEX_NAME
    written = index.stat().st_mtime_ns
    decoded = _counting_reads(monkeypatch)
    scan = scan_publications(config, now=now)
    assert scan == first
    assert decoded == []
    assert index.stat().st_mtime_ns == written
    truth = pl.DataFrame(
        {
            "valid_hour": [
                (now - timedelta(days=offset) + timedelta(hours=1)).replace(minute=0)
                for offset in (40, 3, 2)
            ],
            "t__temp_c__mean": [20.0] * 3,
            "t__humidity_pct__mean": [50.0] * 3,
        }
    )
    summary, rejected, index_error = public_interval_summary(
        config, truth, timezone="America/Los_Angeles", now=now
    )
    assert not rejected and index_error is None
    assert decoded == ["b" * 40 + ".json", "c" * 40 + ".json"]
    assert set(summary.by_release["release_id"].to_list()) == {"new"}
    pooled = summary.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)
    # Each window issue matches its own first hour; the earlier one also
    # covers the later issue's first hour. The out-of-window issue adds none.
    assert pooled["pairs"].to_list() == [3, 3]


@pytest.mark.parametrize(
    "damage",
    ["garbage", "destination", "checksum", "size", "commit", "issue", "release"],
)
def test_unusable_index_is_rebuilt_from_records(tmp_path, monkeypatch, damage):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    _archive(config, ISSUE, "release", "a" * 40)
    now = ISSUE + timedelta(days=1)
    first = scan_publications(config, now=now)
    index = config.archive_dir / INDEX_NAME
    original = index.read_text()
    document = json.loads(original)
    entry = document["records"]["a" * 40 + ".json"]
    match damage:
        case "garbage":
            index.write_text("{")
        case "destination":
            document["destination_sha256"] = "0" * 64
            document.pop("index_sha256")
            digest = hashlib.sha256(
                json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
            )
            index.write_text(
                json.dumps(document | {"index_sha256": digest.hexdigest()})
            )
        case "checksum":
            index.write_text(json.dumps(document | {"index_sha256": "0" * 64}))
        case "size":
            entry["file"][2] += 1
            index.write_text(json.dumps(document))
        case "commit":
            entry["commit"] = "b" * 40
            index.write_text(json.dumps(document))
        case "issue":
            entry["issued_at"] = (ISSUE - timedelta(days=40)).isoformat()
            index.write_text(json.dumps(document))
        case "release":
            entry["release_ids"] = ["other"]
            index.write_text(json.dumps(document))
    decoded = _counting_reads(monkeypatch)
    scan = scan_publications(config, now=now)
    assert scan == first and not scan.rejected
    assert decoded == ["a" * 40 + ".json"]
    assert index.read_text() == original


@pytest.mark.parametrize("legacy_index", [False, True])
def test_index_is_private_and_replaces_v1(tmp_path, monkeypatch, legacy_index):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    config.archive_dir.mkdir(mode=0o755)
    _archive(config, ISSUE, "release", "a" * 40)
    index = config.archive_dir / INDEX_NAME
    if legacy_index:
        index.write_text(json.dumps({"schema_version": 1, "remote": REMOTE}))
        index.chmod(0o644)

    decoded = _counting_reads(monkeypatch)
    scan = scan_publications(config, now=ISSUE + timedelta(days=1))
    assert not scan.rejected and scan.index_error is None
    assert decoded == ["a" * 40 + ".json"]
    assert json.loads(index.read_bytes())["schema_version"] == 2
    assert REMOTE.encode() not in index.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(index.stat().st_mode) == 0o600


def test_replacement_with_same_size_and_mtime_is_reindexed(tmp_path, monkeypatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    replacement = PublicationArchiveConfig(tmp_path / "replacement", REMOTE, "data")
    commit = "a" * 40
    now = ISSUE + timedelta(days=1)
    _archive(config, ISSUE - timedelta(days=40), "release", commit)
    assert not scan_publications(config, now=now).rejected
    _archive(replacement, ISSUE, "release", commit)
    original = config.archive_dir / f"{commit}.json"
    incoming = replacement.archive_dir / original.name
    before = original.stat()
    os.utime(incoming, ns=(before.st_atime_ns, before.st_mtime_ns))
    incoming.replace(original)
    assert (original.stat().st_size, original.stat().st_mtime_ns) == (
        before.st_size,
        before.st_mtime_ns,
    )

    decoded = _counting_reads(monkeypatch)
    scan = scan_publications(config, now=now)
    assert not scan.rejected
    assert decoded == [original.name]
    assert scan.records[0].entry.issued_at == ISSUE


def test_unsaved_index_is_reported_and_scoring_continues(tmp_path, monkeypatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    _archive(config, ISSUE, "release", "a" * 40)

    def unwritable(*_args, **_kwargs):
        raise OSError("read-only archive")

    monkeypatch.setattr(publications, "_write_index", unwritable)
    summary, rejected, index_error = public_interval_summary(
        config, _hourly_truth(HOUR), timezone="UTC", now=ISSUE + timedelta(days=1)
    )
    assert index_error == "read-only archive" and not rejected
    assert summary.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)[
        "pairs"
    ].to_list() == [1, 1]
    assert not (config.archive_dir / INDEX_NAME).exists()


def _hourly_truth(*hours):
    return pl.DataFrame(
        {
            "valid_hour": list(hours),
            "t__temp_c__mean": [20.0] * len(hours),
            "t__humidity_pct__mean": [50.0] * len(hours),
        }
    )


def test_warm_scan_uses_same_fallback_and_release_dates_as_cold_scan(
    tmp_path, monkeypatch
):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    now = ISSUE + timedelta(days=2)
    earlier = now - timedelta(days=18)
    _archive(config, earlier, "returning", "a" * 40)
    assert archive_publisher_receipt(
        config,
        receipt(
            payload(
                issued=earlier,
                published=earlier + timedelta(minutes=3),
                release="earlier",
            ),
            "b" * 40,
        ),
    )
    _archive(config, ISSUE, "returning", "c" * 40)
    scan_publications(config, now=now)
    truth = _hourly_truth(HOUR - timedelta(days=16), HOUR)
    original = publications._read_record

    def read(path, settings):
        if path.stem == "a" * 40:
            raise OSError("publication unavailable")
        return original(path, settings)

    monkeypatch.setattr(publications, "_read_record", read)
    warm, rejected, error = public_interval_summary(
        config, truth, timezone="UTC", now=now
    )
    (config.archive_dir / INDEX_NAME).unlink()
    cold, cold_rejected, cold_error = public_interval_summary(
        config, truth, timezone="UTC", now=now
    )
    assert error is cold_error is None
    assert rejected == cold_rejected == ["a" * 40 + ".json: publication unavailable"]
    assert_frame_equal(warm.pooled, cold.pooled)
    assert_frame_equal(warm.by_release, cold.by_release)
    assert set(warm.by_release["release_id"]) == {"returning"}
    assert warm.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)[
        "pairs"
    ].to_list() == [2, 2]


@pytest.mark.parametrize("repeat_mismatch", [False, True])
def test_index_mismatch_restarts_scoring_once(tmp_path, monkeypatch, repeat_mismatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    now = ISSUE + timedelta(days=5)
    later = ISSUE + timedelta(days=2)
    _archive(config, ISSUE, "early", "a" * 40)
    _archive(config, later, "later", "b" * 40)
    assert archive_publisher_receipt(
        config,
        receipt(
            payload(
                issued=later, published=later + timedelta(minutes=3), release="fallback"
            ),
            "c" * 40,
        ),
    )
    original_scan = publications.PublicationIndex.scan
    original_verify = publications._verified_entry
    scans: list[bool] = []

    def scan(settings, now, *, rebuild):
        scans.append(rebuild)
        return original_scan(settings, now, rebuild=rebuild)

    def verify(settings, record):
        if record.entry.commit == "b" * 40 and (len(scans) == 1 or repeat_mismatch):
            raise PublicationIndexMismatchError("snapshot changed")
        return original_verify(settings, record)

    monkeypatch.setattr(publications.PublicationIndex, "scan", scan)
    monkeypatch.setattr(publications, "_verified_entry", verify)
    summary, rejected, error = public_interval_summary(
        config, _hourly_truth(HOUR, HOUR + timedelta(days=2)), timezone="UTC", now=now
    )
    assert scans == [False, True] and error is None
    assert rejected == (
        ["b" * 40 + ".json: snapshot changed"] if repeat_mismatch else []
    )
    assert set(summary.by_release["release_id"]) == {
        "early",
        "fallback" if repeat_mismatch else "later",
    }
    assert summary.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)[
        "pairs"
    ].to_list() == [3, 3]


def test_failed_record_is_removed_before_another_verifier_uses_history(
    tmp_path, monkeypatch
):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    early = "a" * 40 + ".json"
    late_issue = ISSUE + timedelta(days=27)
    _archive(config, ISSUE, "release", "a" * 40)
    _archive(config, late_issue, "release", "b" * 40)
    _archive(config, ISSUE + timedelta(days=40), "future", "c" * 40)
    before = ISSUE + timedelta(days=29)
    after = ISSUE + timedelta(days=31)
    truth = _hourly_truth(HOUR, HOUR + timedelta(days=27))
    scan_publications(config, now=before)
    cache = config.archive_dir / INDEX_NAME
    original_read = publications._read_record
    original_lock = publications.locked_path
    first_attempt = Event()
    second_attempt = Event()
    recovered = Event()

    def read(path, settings):
        if path.name == early and not recovered.is_set():
            first_attempt.set()
            assert second_attempt.wait(timeout=5)
            raise OSError("verified read failed")
        return original_read(path, settings)

    def lock(path, *, timeout):
        if first_attempt.is_set():
            second_attempt.set()
        return original_lock(path, timeout=timeout)

    def score(now):
        return public_interval_summary(config, truth, timezone="UTC", now=now)

    monkeypatch.setattr(publications, "_read_record", read)
    monkeypatch.setattr(publications, "locked_path", lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(score, before)
        assert first_attempt.wait(timeout=5)
        second = pool.submit(score, after)
        _, first_rejected, first_error = first.result(timeout=10)
        warm, warm_rejected, warm_error = second.result(timeout=10)

    assert first_rejected == warm_rejected == [f"{early}: verified read failed"]
    assert first_error is warm_error is None
    indexed = json.loads(cache.read_text())["records"]
    assert set(indexed) == {"b" * 40 + ".json", "c" * 40 + ".json"}
    cache.unlink()
    cold, _, _ = score(after)
    assert_frame_equal(warm.by_release, cold.by_release)
    assert set(warm.by_release["release_id"]) == {"release"}

    recovered.set()
    fixed, rejected, error = score(after)
    assert not rejected and error is None
    assert fixed.by_release.is_empty()
    assert early in json.loads(cache.read_text())["records"]


def test_index_lock_failure_reads_archive_without_updating_cache(tmp_path, monkeypatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    _archive(config, ISSUE, "release", "a" * 40)
    now = ISSUE + timedelta(days=1)
    scan_publications(config, now=now)
    cache = config.archive_dir / INDEX_NAME
    original = cache.read_bytes()

    def lock(*_args, **_kwargs):
        raise PermissionError("archive index lock unavailable")

    monkeypatch.setattr(publications, "locked_path", lock)
    decoded = _counting_reads(monkeypatch)
    summary, rejected, error = public_interval_summary(
        config, _hourly_truth(HOUR), timezone="UTC", now=now
    )
    assert error == "archive index lock unavailable"
    assert not rejected and not summary.pooled.is_empty()
    assert decoded == ["a" * 40 + ".json"] * 2
    assert cache.read_bytes() == original


def _public_repo(tmp_path):
    repo = tmp_path / "public"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "remote", "add", "origin", REMOTE)
    (repo / "forecast.json").write_text(json.dumps(payload()))
    _git(repo, "add", "forecast.json")
    _git(
        repo,
        "-c",
        "user.name=Weather",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-qm",
        "forecast",
    )
    return repo, _git(repo, "rev-parse", "HEAD")


def test_import_git_log_window_dry_run_and_replay(tmp_path):
    repo, commit = _public_repo(tmp_path)
    log = tmp_path / "predict.log"
    good = f"published {ISSUE.isoformat()} (ready) as {commit[:12]} to data: 99 bytes\n"
    log.write_text(
        good
        + good
        + good.replace(" to data:", " to other:")
        + good.replace(commit[:12], "e" * 12)
        + good.replace(ISSUE.isoformat(), (ISSUE + timedelta(hours=1)).isoformat())
    )
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    bounds = (ISSUE - timedelta(hours=2), ISSUE + timedelta(days=1))
    expected = {"accepted": 1, "duplicate": 1, "missing": 1, "rejected": 2}
    assert import_publications(config, repo, log, *bounds, dry_run=True) == expected
    assert not config.archive_dir.exists()
    assert import_publications(config, repo, log, *bounds, dry_run=False) == expected
    assert (
        import_publications(config, repo, log, *bounds, dry_run=False)["duplicate"] == 2
    )
    scan = scan_publications(config, now=bounds[1])
    decoded = scan.publications(
        *bounds, selected=[], rejected=[], rebuild_on_mismatch=True
    )
    assert [entry.payload for entry in decoded] == [
        (repo / "forecast.json").read_bytes()
    ]
    with pytest.raises(EvidenceError, match="30 days"):
        import_publications(
            config, repo, log, ISSUE, ISSUE + timedelta(days=31), dry_run=True
        )


def test_import_ignores_inherited_repository_locations(tmp_path, monkeypatch):
    repo, commit = _public_repo(tmp_path)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    _git(unrelated, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(unrelated / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(unrelated))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(unrelated / ".git" / "objects"))
    log = tmp_path / "push.log"
    log.write_text(
        f"published {ISSUE.isoformat()} (ready) as {commit[:12]} to data: 99 bytes\n"
    )
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    assert import_publications(
        config, repo, log, ISSUE, ISSUE + timedelta(days=1), dry_run=False
    ) == {"accepted": 1}
    assert (config.archive_dir / f"{commit}.json").is_file()


@pytest.mark.parametrize(
    ("branch", "valid"),
    [
        ("data", True),
        ("weather+data", True),
        ("a/b", True),
        ("data..old", False),
        ("data.lock", False),
        ("a//b", False),
        ("a/.hidden", False),
        ("HEAD", False),
        ("-data", False),
        ("@{-1}", False),
    ],
)
def test_publication_config_validates_literal_git_branches(tmp_path, branch, valid):
    from conftest import write_config  # noqa: PLC0415

    settings = (
        f'\n[reports.publication]\narchive_dir = "{tmp_path / "archive"}"'
        f'\nremote = "{REMOTE}"\nbranch = {json.dumps(branch)}\n'
    )
    if valid:
        config = write_config(tmp_path, extra_toml=settings)
        assert config.publication_archive is not None
        assert config.publication_archive.branch == branch
    else:
        with pytest.raises(ConfigError, match="branch must be a Git branch name"):
            write_config(tmp_path, extra_toml=settings)


def test_import_reads_push_lines_after_carriage_returns(tmp_path):
    repo, commit = _public_repo(tmp_path)
    good = f"published {ISSUE.isoformat()} (ready) as {commit[:12]} to data: 99 bytes".encode()
    log = tmp_path / "predict.log"
    log.write_bytes(b"Writing objects: 100%\r" + good + b"\n" + good + b"\r\n")
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    bounds = (ISSUE - timedelta(hours=2), ISSUE + timedelta(days=1))
    assert import_publications(config, repo, log, *bounds, dry_run=True) == {
        "accepted": 1,
        "duplicate": 1,
    }


@pytest.mark.parametrize("field", ["issue", "status", "commit", "branch", None])
def test_import_cli_isolates_undecodable_push_log_bytes(tmp_path, capsys, field):
    from conftest import write_config  # noqa: PLC0415

    repo, commit = _public_repo(tmp_path)
    since, until = ISSUE, ISSUE + timedelta(days=1)
    issue = ISSUE.isoformat().encode()
    good = f"published {ISSUE.isoformat()} (ready) as {commit[:12]} to data: 99 bytes ".encode()
    bad = {
        "issue": good.replace(issue, b"\xff"),
        "status": good.replace(b"(ready)", b"(re\xffdy)"),
        "commit": good.replace(commit[:12].encode(), b"a\xffcdef123456"),
        "branch": good.replace(b" to data:", b" to d\xffta:"),
    }
    log = tmp_path / "predict.log"
    log.write_bytes(
        b"child output \xff\xfe\n"
        + good
        + b"\xff\n"
        + bad["branch"].replace(
            issue, (since - timedelta(seconds=1)).isoformat().encode()
        )
        + b"\n"
        + bad["status"].replace(issue, until.isoformat().encode())
        + b"\n"
        + (bad[field] + b"\n" if field else b"")
    )
    archive = tmp_path / "archive"
    write_config(
        tmp_path,
        extra_toml=f'\n[reports.publication]\narchive_dir = "{archive}"\nremote = "{REMOTE}"\nbranch = "data"\n',
    )
    rejected = int(field is not None)
    assert (
        main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                "import-public-forecasts",
                "--public-repo",
                str(repo),
                "--push-log",
                str(log),
                "--since",
                since.isoformat(),
                "--until",
                until.isoformat(),
                "--dry-run",
            ]
        )
        == rejected
    )
    assert (
        f"1 accepted, 0 duplicate, 0 missing, {rejected} rejected"
        in capsys.readouterr().out
    )
    assert not archive.exists()


def test_archive_configuration_is_optional_and_dry_run_writes_no_runs(tmp_path, capsys):
    from conftest import write_config  # noqa: PLC0415

    plain = write_config(tmp_path)
    archive = tmp_path / "archive"
    active = write_config(
        tmp_path,
        extra_toml=f'\n[reports.publication]\narchive_dir = "{archive}"\nremote = "{REMOTE}"\nbranch = "data"\n',
    )
    assert active.publication_archive is not None
    assert asdict(active.publication_archive)["archive_dir"] == archive
    assert config_fingerprint(plain) == config_fingerprint(active)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "remote", "add", "origin", REMOTE)
    log = tmp_path / "push.log"
    log.touch()
    assert (
        main(
            [
                "--config",
                str(tmp_path / "config.toml"),
                "import-public-forecasts",
                "--public-repo",
                str(repo),
                "--push-log",
                str(log),
                "--since",
                ISSUE.isoformat(),
                "--until",
                (ISSUE + timedelta(days=1)).isoformat(),
                "--dry-run",
            ]
        )
        == 0
    )
    assert "0 accepted" in capsys.readouterr().out
    assert not archive.exists()
    assert not Path(active.artifacts_dir).exists()


def test_import_rejects_ambiguous_logged_prefix(tmp_path, monkeypatch):
    config = PublicationArchiveConfig(tmp_path / "archive", REMOTE, "data")
    log = tmp_path / "push.log"
    log.write_text(
        f"published {ISSUE.isoformat()} (ready) as {'a' * 12} to data: 1 bytes\n"
    )

    def git(_repo, verb, *args):
        if verb == "config":
            return REMOTE.encode()
        assert (verb, args) == ("rev-parse", ("--disambiguate=" + "a" * 12,))
        return ("a" * 40 + "\n" + "a" * 12 + "b" * 28).encode()

    monkeypatch.setattr(publications, "_git", git)
    counts = import_publications(
        config, tmp_path, log, ISSUE, ISSUE + timedelta(days=1), dry_run=False
    )
    assert counts["rejected"] == 1
    assert not config.archive_dir.exists()
