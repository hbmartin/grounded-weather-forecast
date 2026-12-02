"""Quarantine preserves ownership across failures and process restarts."""

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from stat import S_IMODE, S_IWGRP

import pytest

from grounded_weather_forecast.backtest import score_quarantine
from grounded_weather_forecast.backtest.score_quarantine import (
    quarantine_score,
    recover_score_quarantine,
    regular_signature,
)
from grounded_weather_forecast.backtest.score_receipt import receipt_path

EVALUATION = "0000000000000001"


@pytest.fixture
def pair(tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    score = scores / f"scores_hourly_live_expanding_{EVALUATION}.parquet"
    score.write_bytes(b"damaged score")
    receipt = receipt_path(score)
    receipt.write_text(
        json.dumps({"version": 1, "evaluation_id": EVALUATION, "product": "hourly"})
    )
    return score, receipt


@pytest.mark.parametrize("stop_after", ["score", "receipt"])
def test_interrupted_quarantine_resumes_into_the_same_archive(pair, stop_after):
    score, receipt = pair
    before = receipt.read_bytes()
    stop_path = score if stop_after == "score" else receipt
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from pathlib import Path

from grounded_weather_forecast.backtest.score_quarantine import (
    quarantine_score,
    regular_signature,
)

score, stop_path = map(Path, sys.argv[1:])
replace_path = Path.replace

def interrupt(source, destination):
    result = replace_path(source, destination)
    if source == stop_path:
        os._exit(73)
    return result

Path.replace = interrupt
quarantine_score(score, regular_signature(score), kind="corrupt", detail="test")
""",
            str(score),
            str(stop_path),
        ],
        check=False,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 73, result.stderr.decode()
    quarantine = score.parent / "quarantine"
    archived = next(quarantine.glob(f"corrupt-*/{score.name}"))
    assert len(list((quarantine / ".pending").glob("*.json"))) == 1
    assert receipt.exists() is (stop_after == "score")

    recover_score_quarantine(score.parent)
    recover_score_quarantine(score.parent)
    assert archived.read_bytes() == b"damaged score"
    assert receipt_path(archived).read_bytes() == before
    assert not receipt.exists()
    assert not score.exists()
    assert list(quarantine.glob("corrupt-*")) == [archived.parent]
    assert not list((quarantine / ".pending").iterdir())


@pytest.mark.parametrize(
    "problem", ["replacement", "receipt-replacement", "symlink", "unsafe-record"]
)
def test_pending_quarantine_preserves_files_on_conflict(pair, monkeypatch, problem):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    replace_path = type(receipt).replace

    def deny(source, dest):
        if source == receipt:
            raise PermissionError(errno.EACCES, "receipt move blocked", source)
        return replace_path(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(type(receipt), "replace", deny)
        with pytest.raises(PermissionError, match="receipt move blocked"):
            quarantine_score(score, signature, kind="corrupt", detail="test")
    quarantine = score.parent / "quarantine"
    archive = next(quarantine.glob("corrupt-*"))
    marker = next((quarantine / ".pending").glob("*.json"))
    archived = archive / score.name
    receipt_bytes = receipt.read_bytes()
    receipt_identity = regular_signature(receipt)
    if problem == "replacement":
        score.write_bytes(b"replacement")
        pattern = "quarantine destination conflicts"
    elif problem == "receipt-replacement":
        before = receipt.stat()
        replacement = receipt.with_name("replacement.json")
        replacement.write_bytes(receipt_bytes)
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(receipt)
        after = receipt.stat()
        assert after.st_ino != before.st_ino
        assert after.st_size == before.st_size
        assert after.st_mtime_ns == before.st_mtime_ns
        receipt_identity = regular_signature(receipt)
        pattern = "quarantine source changed"
    elif problem == "symlink":
        actual = archive.with_name("displaced")
        archive.rename(actual)
        archive.symlink_to(actual, target_is_directory=True)
        pattern = "expected a real quarantine directory"
    else:
        raw = json.loads(marker.read_text())
        raw["archive"] = "../outside"
        marker.write_text(json.dumps(raw))
        pattern = "invalid quarantine record"

    with pytest.raises(OSError, match=pattern):
        recover_score_quarantine(score.parent)
    assert marker.is_file()
    assert receipt.read_bytes() == receipt_bytes
    assert regular_signature(receipt) == receipt_identity
    assert not receipt_path(archived).exists()
    assert archived.read_bytes() == b"damaged score"
    if problem == "replacement":
        assert score.read_bytes() == b"replacement"


@pytest.mark.parametrize(
    "state", ["archive-present", "archive-missing", "source-replaced"]
)
def test_retry_of_tracked_score_move(pair, monkeypatch, state):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    replace_path = Path.replace

    def deny(source, target):
        if source == score:
            raise PermissionError(errno.EACCES, "score move blocked", source)
        return replace_path(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", deny)
        with pytest.raises(PermissionError, match="score move blocked"):
            quarantine_score(score, signature, kind="corrupt", detail="test")

    quarantine = score.parent / "quarantine"
    (archive,) = quarantine.glob("corrupt-*")
    (marker,) = quarantine.glob(".pending/*.json")
    if state != "archive-present":
        archive.rmdir()

    before = score.stat()
    if state == "source-replaced":
        replacement = score.with_suffix(".new")
        replacement.write_bytes(score.read_bytes())
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        replacement.replace(score)
        assert score.stat().st_ino != before.st_ino
        with pytest.raises(OSError, match="quarantine source changed") as caught:
            recover_score_quarantine(score.parent)
        assert str(marker) in str(caught.value)
        assert marker.is_file()
        assert score.is_file() and receipt.is_file()
        assert not archive.exists()
        return

    score.chmod(S_IMODE(before.st_mode) ^ S_IWGRP)
    after = regular_signature(score)
    assert after is not None
    assert after[:4] == signature[:4]
    assert after[4] != signature[4]

    recover_score_quarantine(score.parent)
    assert not score.exists() and not receipt.exists()
    assert not marker.exists()
    assert (archive / score.name).read_bytes() == b"damaged score"
    assert (archive / receipt.name).is_file()


@pytest.mark.parametrize("receipt_type", ["directory", "symlink"])
def test_nonregular_receipt_does_not_block_quarantine(pair, capsys, receipt_type):
    score, receipt = pair
    receipt.unlink()
    target = receipt.with_suffix(".other")
    if receipt_type == "directory":
        receipt.mkdir()
    else:
        target.write_text("other evidence")
        receipt.symlink_to(target)
    signature = regular_signature(score)
    assert signature is not None

    quarantine_score(score, signature, kind="corrupt", detail="test")

    assert not score.exists()
    (archived,) = score.parent.glob(f"quarantine/corrupt-*/{score.name}")
    assert not receipt_path(archived).exists()
    assert receipt.is_dir() is (receipt_type == "directory")
    if receipt_type == "symlink":
        assert receipt.is_symlink()
        assert target.read_text() == "other evidence"
    assert str(receipt) in capsys.readouterr().err


@pytest.mark.parametrize("interrupted", ["staged", "quarantine", "score", "archive"])
def test_quarantine_sync_order_and_recovery(pair, monkeypatch, interrupted):
    score, receipt = pair
    scores = score.parent
    quarantine = scores / "quarantine"
    pending = quarantine / ".pending"
    marker = pending / f"{score.name}.json"
    signature = regular_signature(score)
    assert signature is not None
    replace_path = Path.replace
    unlink_path = Path.unlink
    events = []

    def observe(event):
        events.append(event)
        if event == interrupted:
            raise OSError(f"interrupted at {event}")

    def sync_file(path):
        observe("marker-file" if path == marker else "staged")

    def sync_directory(path):
        observe("archive" if path.name.startswith("corrupt-") else path.name)

    def replace(source, target):
        result = replace_path(source, target)
        observe(
            "published"
            if target == marker
            else "score"
            if source == score
            else "receipt"
        )
        return result

    def unlink(path, **kwargs):
        if path == marker:
            observe("retired")
        return unlink_path(path, **kwargs)

    monkeypatch.setattr(score_quarantine, "_sync_file", sync_file)
    monkeypatch.setattr(score_quarantine, "_sync_directory", sync_directory)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(Path, "unlink", unlink)

    with pytest.raises(OSError, match=f"interrupted at {interrupted}"):
        quarantine_score(score, signature, kind="corrupt", detail="test")
    full = [
        "staged",
        "published",
        ".pending",
        "quarantine",
        "scores",
        "score",
        "receipt",
        "archive",
        "scores",
        "retired",
        ".pending",
    ]
    assert events == full[: full.index(interrupted) + 1]
    assert score.exists() is (interrupted in ("staged", "quarantine"))
    assert receipt.exists() is (interrupted != "archive")
    assert marker.exists() is (interrupted != "staged")

    events.clear()
    failed = interrupted
    interrupted = None
    if failed == "staged":
        assert not list(quarantine.glob("corrupt-*"))
        quarantine_score(score, signature, kind="corrupt", detail="test")
        assert events == full
    else:
        (expected_archive,) = quarantine.glob("corrupt-*")
        recover_score_quarantine(scores)
        assert events == [
            "marker-file",
            ".pending",
            "quarantine",
            "scores",
            *(
                {
                    "quarantine": ["score", "receipt"],
                    "score": ["receipt"],
                    "archive": [],
                }[failed]
            ),
            "archive",
            "scores",
            "retired",
            ".pending",
        ]
        assert list(quarantine.glob("corrupt-*")) == [expected_archive]
    (archived,) = quarantine.glob(f"corrupt-*/{score.name}")
    assert archived.read_bytes() == b"damaged score"
    assert receipt_path(archived).is_file()
    assert not list(pending.iterdir())


def test_retry_retires_marker_after_archive_was_removed(pair, monkeypatch, capsys):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    replace_path = Path.replace

    def deny(source, target):
        if source == receipt:
            raise PermissionError(errno.EACCES, "receipt move blocked", source)
        return replace_path(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", deny)
        with pytest.raises(PermissionError, match="receipt move blocked"):
            quarantine_score(score, signature, kind="corrupt", detail="test")
    quarantine = score.parent / "quarantine"
    (archive,) = quarantine.glob("corrupt-*")
    (marker,) = quarantine.glob(".pending/*.json")
    shutil.rmtree(archive)
    before = receipt.read_bytes()

    recover_score_quarantine(score.parent)

    assert not marker.exists()
    assert not archive.exists()
    assert receipt.read_bytes() == before
    assert f"retired quarantine record {marker}" in capsys.readouterr().err
    recover_score_quarantine(score.parent)
    assert "retired quarantine record" not in capsys.readouterr().err


def test_unmatched_historical_receipts_are_summarized(pair, capsys):
    score, receipt = pair
    score.unlink()
    another = receipt.with_name(receipt.name.replace(EVALUATION, "0" * 16))
    contents = receipt.read_bytes()
    another.write_bytes(contents)
    (score.parent / "quarantine").mkdir()

    recover_score_quarantine(score.parent)

    assert capsys.readouterr().err.splitlines() == [
        f"warning: kept 2 historical score receipt(s) without matching archives in {score.parent}"
    ]
    assert receipt.read_bytes() == another.read_bytes() == contents


@pytest.mark.parametrize(
    "state", ["unique", "duplicate", "replacement", "occupied", "wrong-id"]
)
def test_historical_orphan_repair_requires_an_unambiguous_pair(pair, capsys, state):
    score, receipt = pair
    quarantine = score.parent / "quarantine"
    archive = quarantine / "corrupt-original"
    archive.mkdir(parents=True)
    archived = score.replace(archive / score.name)
    destination = receipt_path(archived)
    if state == "duplicate":
        second = quarantine / "unreadable-legacy-second"
        second.mkdir()
        (second / score.name).write_bytes(b"another archived score")
    if state == "replacement":
        score.write_bytes(b"active replacement")
    if state == "occupied":
        destination.write_text("existing receipt")
    if state == "wrong-id":
        receipt.write_text(
            json.dumps({"version": 1, "product": "hourly", "evaluation_id": "other"})
        )
    expected = receipt.read_bytes()

    recover_score_quarantine(score.parent)
    output = capsys.readouterr()
    if state == "unique":
        assert "repaired historical score receipt" in output.out
        assert destination.read_bytes() == expected
        assert not receipt.exists()
    else:
        assert receipt.read_bytes() == expected
        assert ("warning:" in output.err) is (state != "replacement")
        if state == "occupied":
            assert destination.read_text() == "existing receipt"
        else:
            assert not destination.exists()
