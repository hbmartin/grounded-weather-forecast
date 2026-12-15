import base64
import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.config import (
    PublicationArchiveConfig,
    config_fingerprint,
)
from grounded_weather_forecast.reports.public_ranges import public_interval_summary
from grounded_weather_forecast.reports.served_intervals import ALL_LEADS
from grounded_weather_forecast.serve import publications
from grounded_weather_forecast.serve.publications import (
    archive_publisher_receipt,
    import_publications,
    load_publications,
)
from grounded_weather_forecast.shadow_artifacts import BINDING, EvidenceError

ISSUE = datetime(2026, 12, 13, 15, 39, tzinfo=UTC)
HOUR = datetime(2026, 12, 13, 16, tzinfo=UTC)
REMOTE = "git@github.com:example/open-sun.git"


def payload(*, upper=68.0, published=ISSUE + timedelta(minutes=2)):
    return {
        "schema_version": 2,
        "publisher_version": "2.4.4",
        "issued_at": ISSUE.isoformat(),
        "published_at": published.isoformat(),
        "status": "ready",
        "release_ids": ["release"],
        "units": {"temp_f": "F", "humidity_pct": "percent"},
        "truth_semantics": {"temp_f": "mean", "humidity_pct": "mean"},
        "hourly": [
            {
                "valid_time": (HOUR + timedelta(hours=i)).isoformat(),
                "release_ids": {"temp_f": "release", "humidity_pct": "release"},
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
    archived, rejected = load_publications(config, now=now)
    assert not rejected and [entry.commit for entry in archived] == ["a" * 40]
    assert len(archived[0].document["hourly"]) == 96
    truth = pl.DataFrame(
        {
            "valid_hour": [HOUR],
            "t__temp_c__mean": [20.0],
            "t__humidity_pct__mean": [50.0],
        }
    )
    summary, rejected = public_interval_summary(
        archived, truth, timezone="America/Los_Angeles", now=now
    )
    assert not rejected
    rows = summary.pooled.filter(pl.col("lead_bucket") == ALL_LEADS)
    assert rows["coverage90"].to_list() == [1.0, 1.0]
    assert rows["pairs"].to_list() == [1, 1]
    assert rows["status"].to_list() == ["thin", "thin"]
    assert rows["width90_median"].to_list() == [30.0, 8.0]


def _git(repo, *args):
    binary = shutil.which("git")
    assert binary
    return subprocess.check_output([binary, "-C", str(repo), *args]).decode().strip()  # noqa: S603


def test_import_git_log_window_dry_run_and_replay(tmp_path):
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
    commit = _git(repo, "rev-parse", "HEAD")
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
    assert (
        load_publications(config, now=bounds[1])[0][0].payload
        == (repo / "forecast.json").read_bytes()
    )
    with pytest.raises(EvidenceError, match="30 days"):
        import_publications(
            config, repo, log, ISSUE, ISSUE + timedelta(days=31), dry_run=True
        )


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
