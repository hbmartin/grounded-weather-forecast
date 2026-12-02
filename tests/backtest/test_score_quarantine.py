"""Quarantine preserves ownership across failures and process restarts."""

import errno
import json
import os
import subprocess
import sys

import pytest

from grounded_weather_forecast.backtest.score_quarantine import recover_score_quarantine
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
    from grounded_weather_forecast.backtest.score_quarantine import (
        quarantine_score,
        regular_signature,
    )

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
