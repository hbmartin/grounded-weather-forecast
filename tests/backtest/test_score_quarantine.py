"""Quarantine preserves ownership across failures and process restarts."""

import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from grounded_weather_forecast import storage
from grounded_weather_forecast.backtest import score_quarantine
from grounded_weather_forecast.backtest.score_quarantine import (
    cleanup_historical_receipt_stages,
    quarantine_score,
    recover_score_quarantine,
    regular_signature,
)
from grounded_weather_forecast.backtest.score_receipt import (
    PUBLICATION_KEY,
    receipt_path,
)
from grounded_weather_forecast.backtest.score_storage import ScoreCoordinationTimeout

EVALUATION = "0000000000000001"
TOKEN = "fixture-token"


def write_historical_pair(score, archive, *, token=TOKEN):
    contents = json.dumps(
        {
            "version": 1,
            "evaluation_id": score.stem[-16:],
            "product": "hourly",
            "token": token,
        }
    )
    receipt_path(score).write_text(contents)
    archive.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"value": [1]}).replace_schema_metadata({PUBLICATION_KEY: token}),
        archive / score.name,
    )


def pause_quarantine(score, blocked, monkeypatch):
    signature = regular_signature(score)
    assert signature is not None
    replace = Path.replace

    def deny(source, target):
        if source == blocked:
            raise PermissionError(errno.EACCES, "fixture move blocked", source)
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", deny)
        with pytest.raises(PermissionError, match="fixture move blocked"):
            quarantine_score(score, signature, kind="corrupt", detail="test")
    return score.parent / "quarantine" / ".pending" / f"{score.name}.json"


@pytest.fixture
def pair(tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    score = scores / f"scores_hourly_live_expanding_{EVALUATION}.parquet"
    score.write_bytes(b"damaged score")
    receipt = receipt_path(score)
    receipt.write_text(
        json.dumps(
            {
                "version": 1,
                "evaluation_id": EVALUATION,
                "product": "hourly",
                "token": TOKEN,
            }
        )
    )
    return score, receipt


@pytest.mark.parametrize(
    "failure", ["permission", "directory", "replacement", "vanished", "io"]
)
def test_optional_receipt_capture_failure(pair, monkeypatch, capsys, failure):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    before = receipt.read_bytes()
    original_digest = score_quarantine._file_digest

    def digest(path, expected):
        if path == receipt:
            if failure == "permission":
                raise PermissionError(errno.EACCES, "receipt access denied", path)
            if failure == "io":
                raise OSError(errno.EIO, "receipt disk read failed", path)
            receipt.replace(receipt.with_suffix(".old"))
            if failure == "directory":
                receipt.mkdir()
            elif failure == "replacement":
                receipt.write_bytes(before)
        return original_digest(path, expected)

    monkeypatch.setattr(score_quarantine, "_file_digest", digest)
    if failure == "io":
        with pytest.raises(OSError, match="receipt disk read failed"):
            quarantine_score(score, signature, kind="corrupt", detail="test")
        assert score.is_file() and receipt.read_bytes() == before
        assert not (score.parent / "quarantine").exists()
        return

    quarantine_score(score, signature, kind="corrupt", detail="test")
    (archived,) = score.parent.glob(f"quarantine/corrupt-*/{score.name}")
    assert archived.read_bytes() == b"damaged score"
    assert not receipt_path(archived).exists()
    assert not score.exists()
    assert receipt.exists() is (failure != "vanished")
    assert ("leaving score receipt" in capsys.readouterr().err) is (
        failure != "vanished"
    )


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

    with pytest.raises(OSError, match=pattern) as caught:
        recover_score_quarantine(score.parent)
    assert "[Errno None]" not in str(caught.value)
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

    raw = json.loads(marker.read_text())
    raw["score"][4] = signature.ctime_ns - 1
    marker.write_text(json.dumps(raw))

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
    recover_score_quarantine(score.parent)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("target", ["score", "receipt"])
def test_initial_move_requires_unchanged_ctime(pair, monkeypatch, target):
    score, receipt = pair
    path = score if target == "score" else receipt
    signature = regular_signature(score)
    target_signature = regular_signature(path)
    assert signature is not None and target_signature is not None
    stage_attempt = score_quarantine._stage_attempt
    signature_from_stat = score_quarantine._signature
    staged = False

    def stage(attempt, marker):
        nonlocal staged
        result = stage_attempt(attempt, marker)
        staged = True
        return result

    def changed(info):
        actual = signature_from_stat(info)
        if staged and actual.inode == target_signature.inode:
            return actual._replace(ctime_ns=actual.ctime_ns + 1)
        return actual

    monkeypatch.setattr(score_quarantine, "_stage_attempt", stage)
    monkeypatch.setattr(score_quarantine, "_signature", changed)
    with pytest.raises(OSError, match=f"quarantine source changed: {path}"):
        quarantine_score(score, signature, kind="corrupt", detail="test")
    assert path.is_file()
    assert list(score.parent.glob("quarantine/.pending/*.json"))


@pytest.mark.parametrize("target", ["score", "receipt", "archived-score"])
def test_resume_rejects_rewritten_v2_files(pair, monkeypatch, target):
    score, receipt = pair
    marker = pause_quarantine(
        score, score if target == "score" else receipt, monkeypatch
    )
    raw = json.loads(marker.read_text())
    assert raw["version"] == 2
    archive = marker.parent.parent / raw["archive"]
    path = {"score": score, "receipt": receipt, "archived-score": archive / score.name}[
        target
    ]
    before = path.stat()
    original = path.read_bytes()
    updated = b"x" + original[1:]
    path.write_bytes(updated)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )

    with pytest.raises(OSError, match="quarantine file contents changed"):
        recover_score_quarantine(score.parent)

    assert marker.is_file()
    assert path.read_bytes() == updated


@pytest.mark.parametrize("target", ["score", "receipt", "archived-score"])
def test_v1_marker_requires_review_for_ctime_change_in_live_file(
    pair, monkeypatch, target
):
    score, receipt = pair
    marker = pause_quarantine(
        score, score if target == "score" else receipt, monkeypatch
    )
    raw = json.loads(marker.read_text())
    raw["version"] = 1
    del raw["score_sha256"], raw["receipt_sha256"]
    raw["receipt" if target == "receipt" else "score"][4] -= 1
    marker.write_text(json.dumps(raw))
    archive = marker.parent.parent / raw["archive"]

    if target == "archived-score":
        recover_score_quarantine(score.parent)
        assert not marker.exists()
        assert (archive / receipt.name).is_file()
    else:
        with pytest.raises(OSError, match="manual review required.*version 1"):
            recover_score_quarantine(score.parent)
        assert marker.is_file()
        assert (score if target == "score" else receipt).is_file()
        assert not (archive / receipt.name).exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS immutable flag")
@pytest.mark.parametrize("target", ["score", "receipt"])
def test_mac_immutable_file_repair_smoke(pair, target):
    score, receipt = pair
    path = score if target == "score" else receipt
    os.chflags(path, stat.UF_IMMUTABLE)
    try:
        signature = regular_signature(score)
        assert signature is not None
        with pytest.raises(PermissionError):
            quarantine_score(score, signature, kind="corrupt", detail="test")
    finally:
        os.chflags(path, 0)
    recover_score_quarantine(score.parent)
    assert not path.exists()
    assert not list(score.parent.glob("quarantine/.pending/*.json"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory sync")
@pytest.mark.parametrize(
    "failure", [errno.EINVAL, errno.EBADF, errno.ENOTSUP, errno.EIO]
)
def test_directory_sync_errors(pair, monkeypatch, failure):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    real_sync = score_quarantine._sync_fd

    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(failure, "directory sync fixture")
        real_sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(score_quarantine, "_sync_fd", sync)
        if failure == errno.EIO:
            with pytest.raises(OSError, match="could not sync quarantine directory"):
                quarantine_score(score, signature, kind="corrupt", detail="test")
            with pytest.raises(OSError, match="could not sync quarantine directory"):
                recover_score_quarantine(score.parent)
            assert score.is_file() and receipt.is_file()
            assert list(score.parent.glob("quarantine/.pending/*.json"))
        else:
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("default")
                quarantine_score(score, signature, kind="corrupt", detail="test")
            assert len(observed) == 1
            assert "directory sync is unsupported" in str(observed[0].message)
    recover_score_quarantine(score.parent)
    assert not score.exists() and not receipt.exists()
    assert not list(score.parent.glob("quarantine/.pending/*.json"))


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS full sync")
def test_full_sync_unsupported_ioctl_falls_back(pair, monkeypatch):
    import fcntl

    score, _ = pair
    synced = []

    def unsupported(_fd, _op):
        raise OSError(errno.ENOTTY, "unsupported ioctl")

    monkeypatch.setattr(fcntl, "fcntl", unsupported)
    monkeypatch.setattr(os, "fsync", synced.append)
    with score.open("rb") as stream:
        score_quarantine._sync_fd(stream.fileno())
        assert synced == [stream.fileno()]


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

    def sync_file(path, signature):
        assert signature == regular_signature(path)
        observe("marker-file" if path == marker else "staged")

    def sync_directory(path, **kwargs):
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
    assert events == full[: full.index(interrupted) + 1] + (
        ["archive"] if interrupted == "score" else []
    )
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
            *(
                ["archive"]
                if failed in ("score", "archive") and os.name == "posix"
                else []
            ),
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


@pytest.mark.parametrize("receipt_survives", [True, False])
@pytest.mark.parametrize("archive_survives", [True, False])
def test_retry_when_tracked_files_disappear(
    pair, monkeypatch, capsys, receipt_survives, archive_survives
):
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
    if archive_survives:
        (archive / score.name).unlink()
    else:
        shutil.rmtree(archive)
    before = receipt.read_bytes()
    if not receipt_survives:
        receipt.unlink()

    recover_score_quarantine(score.parent)

    assert not marker.exists()
    assert not receipt.exists()
    output = capsys.readouterr().err
    if receipt_survives:
        assert (archive / receipt.name).read_bytes() == before
        assert "archived orphan score receipt" in output
    else:
        assert not archive.exists()
        assert f"retired quarantine record {marker}" in output
    recover_score_quarantine(score.parent)
    assert capsys.readouterr().err == ""


def test_recovers_independent_markers_and_orphans(pair, monkeypatch):
    score, receipt = pair
    scores = score.parent
    marker = pause_quarantine(score, score, monkeypatch)
    quarantine = marker.parent.parent
    archive = quarantine / "corrupt-historical"
    blocked = score.with_name(score.name.replace(EVALUATION, "0" * 16))
    historical = score.with_name(score.name.replace(EVALUATION, "f" * 16))
    write_historical_pair(blocked, archive)
    write_historical_pair(historical, archive)
    malformed = marker.with_name(f"{blocked.name}.json")
    malformed.write_text("malformed")
    other_malformed = marker.with_name(marker.name.replace(EVALUATION, "e" * 16))
    other_malformed.write_text("malformed too")

    with pytest.raises(OSError, match="could not read quarantine record") as caught:
        recover_score_quarantine(scores)

    assert str(caught.value).count(str(malformed)) == 1
    assert f" | quarantine record {other_malformed}" in str(caught.value)
    assert malformed.is_file() and receipt_path(blocked).is_file()
    assert not (archive / receipt_path(blocked).name).exists()
    assert not marker.exists() and not score.exists() and not receipt.exists()
    assert not receipt_path(historical).exists()
    assert (archive / receipt_path(historical).name).is_file()


@pytest.mark.skipif(os.name != "posix", reason="POSIX no-follow and directory sync")
@pytest.mark.parametrize("replacement", ["file", "symlink"])
def test_replaced_marker_keeps_preflight_and_independent_recovery(
    pair, monkeypatch, replacement
):
    score, receipt = pair
    scores = score.parent
    changed = pause_quarantine(score, score, monkeypatch)
    other = score.with_name(score.name.replace(EVALUATION, "f" * 16))
    other.write_bytes(b"another score")
    independent = pause_quarantine(other, other, monkeypatch)
    archive = changed.parent.parent / json.loads(changed.read_text())["archive"]
    backup = changed.with_suffix(".backup")
    real_open, real_sync = os.open, score_quarantine._sync_directory
    synced = []

    def open_path(path, flags, *args, **kwargs):
        if Path(path) == changed and not backup.exists():
            assert flags & os.O_NOFOLLOW
            assert flags & os.O_NONBLOCK
            changed.rename(backup)
            if replacement == "symlink":
                changed.symlink_to(backup)
            else:
                changed.write_bytes(backup.read_bytes())
        return real_open(path, flags, *args, **kwargs)

    def sync_directory(path, **kwargs):
        synced.append(path)
        return real_sync(path, **kwargs)

    monkeypatch.setattr(os, "open", open_path)
    monkeypatch.setattr(score_quarantine, "_sync_directory", sync_directory)
    with pytest.raises(OSError, match="file changed before reading") as caught:
        recover_score_quarantine(scores)

    assert str(changed) in str(caught.value)
    assert synced.index(archive) < synced.index(scores)
    assert (
        changed.exists() and backup.is_file() and score.is_file() and receipt.is_file()
    )
    assert not independent.exists() and not other.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX no-follow and directory sync")
@pytest.mark.parametrize("phase", ["sync-open", "retire", "empty-retire"])
def test_late_marker_replacement_keeps_record_and_rechecks_archives(
    pair, monkeypatch, phase
):
    score, receipt = pair
    scores = score.parent
    marker = pause_quarantine(score, score, monkeypatch)
    quarantine = marker.parent.parent
    archive = quarantine / json.loads(marker.read_text())["archive"]
    other = score.with_name(score.name.replace(EVALUATION, "f" * 16))
    other.write_bytes(b"independent score")
    independent = pause_quarantine(other, other, monkeypatch)
    possible_archive = quarantine / "corrupt-unknown"
    possible_archive.mkdir()
    events = []
    opens = 0
    if phase == "empty-retire":
        score.unlink()
        receipt.unlink()
        archive.rmdir()

    def replace_marker():
        replacement = marker.with_suffix(".next")
        replacement.write_text("new marker contents")
        replacement.replace(marker)
        events.append("replacement")

    real_open = os.open
    real_sync = score_quarantine._sync_directory
    real_recreate = score_quarantine._recreate_archive

    def open_path(path, flags, *args, **kwargs):
        nonlocal opens
        if Path(path) == marker:
            opens += 1
            if phase == "sync-open" and opens == 2:
                assert flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
                replace_marker()
        return real_open(path, flags, *args, **kwargs)

    def sync_directory(path, **kwargs):
        events.append(path)
        if phase == "retire" and path == scores and events.count(scores) == 2:
            replace_marker()
        return real_sync(path, **kwargs)

    def recreate(*args, **kwargs):
        result = real_recreate(*args, **kwargs)
        if phase == "empty-retire":
            assert result is None
            replace_marker()
        return result

    monkeypatch.setattr(os, "open", open_path)
    monkeypatch.setattr(score_quarantine, "_sync_directory", sync_directory)
    monkeypatch.setattr(score_quarantine, "_recreate_archive", recreate)
    with pytest.raises(OSError, match="quarantine record changed") as caught:
        recover_score_quarantine(scores)

    assert str(caught.value).count(str(marker)) == 1
    assert marker.read_text() == "new marker contents"
    after_replacement = events[events.index("replacement") + 1 :]
    assert after_replacement.index(possible_archive) < after_replacement.index(scores)
    assert not independent.exists() and not other.exists()
    assert score.exists() is (phase == "sync-open")
    assert (archive / score.name).exists() is (phase == "retire")


def test_fresh_quarantine_checks_the_published_attempt(pair, monkeypatch):
    score, receipt = pair
    real_replace = Path.replace

    def changed_publication(source, destination):
        result = real_replace(source, destination)
        if destination.parent.name == ".pending":
            attempt = json.loads(destination.read_text())
            destination.write_text(json.dumps(dict(attempt, detail="changed")))
        return result

    monkeypatch.setattr(Path, "replace", changed_publication)
    with pytest.raises(OSError, match="quarantine record changed"):
        quarantine_score(score, regular_signature(score), kind="corrupt", detail="test")
    (marker,) = score.parent.glob("quarantine/.pending/*.json")
    assert json.loads(marker.read_text())["detail"] == "changed"
    assert score.is_file() and receipt.is_file()


def test_fresh_quarantine_reports_the_actual_marker_errno(pair, monkeypatch):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    marker = score.parent / "quarantine" / ".pending" / f"{score.name}.json"
    inspections = 0

    def inspect(path):
        nonlocal inspections
        if path == marker:
            inspections += 1
            if inspections == 2:
                raise PermissionError(errno.EACCES, "fixture inspection denied", path)
        return regular_signature(path)

    monkeypatch.setattr(score_quarantine, "regular_signature", inspect)
    with pytest.raises(OSError) as caught:
        quarantine_score(score, signature, kind="corrupt", detail="test")

    error = caught.value
    detail = str(error)
    assert error.errno == errno.EACCES
    assert detail.count("[Errno ") == 1
    assert f"[Errno {errno.EACCES}]: fixture inspection denied" in detail
    assert detail.count(str(marker)) == 1
    assert marker.is_file() and score.is_file() and receipt.is_file()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory sync")
@pytest.mark.parametrize("identity", ["unchanged", "changed", "unreadable"])
def test_failed_marker_retirement_rechecks_identity(pair, monkeypatch, identity):
    score, _ = pair
    scores = score.parent
    marker = pause_quarantine(score, score, monkeypatch)
    other = score.with_name(score.name.replace(EVALUATION, "f" * 16))
    other.write_bytes(b"independent score")
    independent = pause_quarantine(other, other, monkeypatch)
    possible_archive = marker.parent.parent / "corrupt-unknown"
    possible_archive.mkdir()
    events = []
    unlink_failed = False
    real_unlink = Path.unlink
    real_signature = score_quarantine.regular_signature
    real_sync = score_quarantine._sync_directory

    def unlink(path, *args, **kwargs):
        nonlocal unlink_failed
        if path == marker:
            unlink_failed = True
            events.append("unlink failed")
            if identity == "changed":
                raise IsADirectoryError(
                    errno.EISDIR, "fixture entry is a directory", path
                )
            raise OSError(errno.EIO, "fixture unlink failed", path)
        if path == independent and identity == "changed":
            raise PermissionError(
                errno.EPERM, "fixture independent unlink denied", path
            )
        return real_unlink(path, *args, **kwargs)

    def signature(path):
        if path == marker and unlink_failed:
            if identity == "changed":
                return None
            if identity == "unreadable":
                raise PermissionError(errno.EACCES, "fixture inspection denied", path)
        return real_signature(path)

    def sync_directory(path, **kwargs):
        events.append(path)
        return real_sync(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(score_quarantine, "regular_signature", signature)
    monkeypatch.setattr(score_quarantine, "_sync_directory", sync_directory)
    with pytest.raises(OSError) as caught:
        recover_score_quarantine(scores)

    detail = str(caught.value)
    assert detail.count(str(marker)) == 1
    after_failure = events[events.index("unlink failed") + 1 :]
    if identity == "unchanged":
        assert (
            f"could not delete quarantine record [Errno {errno.EIO}]: fixture unlink failed"
            in detail
        )
        assert detail.count("[Errno ") == 1
        assert possible_archive not in after_failure
    else:
        assert after_failure.index(possible_archive) < after_failure.index(scores)
        assert "could not delete quarantine record" in detail
        if identity == "changed":
            first, second = detail.split(" | ")
            assert str(marker) in first and str(independent) in second
            assert (
                "quarantine record changed; could not delete quarantine record" in first
            )
            assert f"[Errno {errno.EISDIR}]: fixture entry is a directory" in first
            assert f"[Errno {errno.EPERM}]: fixture independent unlink denied" in second
        else:
            assert "could not verify quarantine record identity" in detail
            assert f"[Errno {errno.EACCES}]: fixture inspection denied" in detail
            assert f"[Errno {errno.EIO}]: fixture unlink failed" in detail
            assert detail.count("[Errno ") == 2
    assert marker.exists() and independent.exists() is (identity == "changed")
    assert not score.exists() and not other.exists()


@pytest.mark.parametrize("pending_work", [False, True])
@pytest.mark.parametrize("failure", ["orphan-list", "archive-list", "contention"])
def test_optional_historical_repair_errors(
    pair, monkeypatch, capsys, pending_work, failure
):
    score, receipt = pair
    scores = score.parent
    quarantine = scores / "quarantine"
    quarantine.mkdir()
    score.unlink()
    blocked = score.with_name(score.name.replace(EVALUATION, "0000000000000000"))
    iterdir, replace = Path.iterdir, Path.replace
    if pending_work:
        blocked.write_bytes(b"blocked score")
        marker = pause_quarantine(blocked, blocked, monkeypatch)

    def fail_rename(source, target):
        if source == blocked:
            raise PermissionError(errno.EACCES, "pending rename fixture", source)
        return replace(source, target)

    def fail_listing(path):
        if (failure == "orphan-list" and path == scores) or (
            failure == "archive-list" and path == quarantine
        ):
            raise OSError(errno.EIO, "historical listing fixture", path)
        return iterdir(path)

    def busy(_directory):
        raise ScoreCoordinationTimeout("historical lock fixture")

    monkeypatch.setattr(Path, "iterdir", fail_listing)
    monkeypatch.setattr(Path, "replace", fail_rename)
    if failure == "contention":
        monkeypatch.setattr(score_quarantine, "score_write_lock", busy)
    if pending_work:
        if failure == "contention":
            with pytest.raises(
                ScoreCoordinationTimeout, match="historical lock fixture"
            ):
                recover_score_quarantine(scores)
        else:
            with pytest.raises(OSError, match="pending rename fixture") as caught:
                recover_score_quarantine(scores)
            assert str(caught.value).count(str(marker)) == 1
        assert marker.exists()
    else:
        recover_score_quarantine(scores)
    warnings = capsys.readouterr().err
    if failure != "contention":
        assert "historical listing fixture" in warnings
    elif not pending_work:
        assert "historical lock fixture" in warnings
    assert ("deferred historical repair for 1 score receipt(s)" in warnings) is (
        failure == "archive-list"
    )
    assert receipt.is_file()


def test_pending_marker_arriving_during_orphan_lock_contention(pair, monkeypatch):
    score, _ = pair
    score.unlink()
    pending = score.parent / "quarantine" / ".pending"
    pending.mkdir(parents=True)

    def busy(_directory):
        (pending / f"{score.name}.json").write_text("in progress")
        raise ScoreCoordinationTimeout("pending work appeared")

    monkeypatch.setattr(score_quarantine, "score_write_lock", busy)
    with pytest.raises(ScoreCoordinationTimeout, match="pending work appeared"):
        recover_score_quarantine(score.parent)


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory sync")
@pytest.mark.parametrize(
    "failure",
    ["archive-open", "shared-open", "archive-sync", "marker-sync", "partial-move"],
)
def test_recovery_classifies_durability_failures(pair, monkeypatch, failure):
    score, receipt = pair
    scores = score.parent
    later = score.with_name(score.name.replace(EVALUATION, "0" * 15 + "2"))
    later.write_bytes(b"second score")
    marker = pause_quarantine(score, score, monkeypatch)
    later_marker = pause_quarantine(later, later, monkeypatch)
    archive = marker.parent.parent / json.loads(marker.read_text())["archive"]
    real_open, real_sync = os.open, score_quarantine._sync_fd
    real_replace = Path.replace
    target = marker if failure == "marker-sync" else archive
    identity = target.stat()
    transitions = []

    def open_directory(path, flags, *args, **kwargs):
        if path in (archive, scores):
            transitions.append(path)
        if (failure in ("archive-open", "partial-move") and path == archive) or (
            failure == "shared-open" and path == marker.parent
        ):
            raise PermissionError(errno.EACCES, "directory open fixture", path)
        return real_open(path, flags, *args, **kwargs)

    def sync(fd):
        actual = os.fstat(fd)
        if failure.endswith("-sync") and (actual.st_dev, actual.st_ino) == (
            identity.st_dev,
            identity.st_ino,
        ):
            raise OSError(errno.EIO, "sync fixture")
        real_sync(fd)

    def replace_path(source, destination):
        if failure == "partial-move" and source == receipt:
            raise PermissionError(
                errno.EACCES, "fixture receipt rename failed", receipt
            )
        return real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", open_directory)
        patch.setattr(score_quarantine, "_sync_fd", sync)
        patch.setattr(Path, "replace", replace_path)
        with pytest.raises(OSError, match="fixture") as caught:
            recover_score_quarantine(scores)

    error = caught.value
    detail = " | ".join((str(error), *getattr(error, "__notes__", ())))
    assert detail.count(str(marker)) == 1
    assert isinstance(error, score_quarantine._QuarantineSyncError)
    assert later_marker.exists() and later.is_file()
    assert str(marker.parent if failure == "shared-open" else target) in detail
    if failure in ("archive-open", "archive-sync", "partial-move"):
        assert transitions == [scores, archive]
        assert (archive / score.name).is_file()
        assert not score.exists()
    if failure == "partial-move":
        assert receipt.is_file()
        assert "fixture receipt rename failed" in detail
    assert marker.exists()
    recover_score_quarantine(scores)
    assert not list(marker.parent.iterdir())


@pytest.mark.parametrize("changed", [False, True])
def test_recreated_archive_reuses_only_verified_file_signature(
    pair, monkeypatch, changed
):
    score, receipt = pair
    marker = pause_quarantine(score, score, monkeypatch)
    archive = marker.parent.parent / json.loads(marker.read_text())["archive"]
    archive.rmdir()
    initial = score.stat()
    original_digest = score_quarantine._file_digest
    original_signature = score_quarantine._signature
    original_recreate = score_quarantine._recreate_archive
    hashed = []
    rewritten = False

    def digest(path, signature):
        hashed.append(path)
        return original_digest(path, signature)

    def signature(info):
        actual = original_signature(info)
        if (
            rewritten
            and actual.inode == initial.st_ino
            and actual.device == initial.st_dev
        ):
            return actual._replace(ctime_ns=initial.st_ctime_ns + 1)
        return actual

    def recreate(*args, **kwargs):
        nonlocal rewritten
        result = original_recreate(*args, **kwargs)
        if changed:
            score.write_bytes(b"changed score")
            os.utime(score, ns=(initial.st_atime_ns, initial.st_mtime_ns))
            rewritten = True
        return result

    monkeypatch.setattr(score_quarantine, "_file_digest", digest)
    monkeypatch.setattr(score_quarantine, "_signature", signature)
    monkeypatch.setattr(storage, "file_signature", signature)
    monkeypatch.setattr(score_quarantine, "_recreate_archive", recreate)
    if changed:
        with pytest.raises(OSError, match="quarantine file contents changed"):
            recover_score_quarantine(score.parent)
        assert hashed == [score, score]
        assert marker.exists() and score.read_bytes() == b"changed score"
    else:
        recover_score_quarantine(score.parent)
        assert hashed == [score, receipt]
        assert not marker.exists()
        assert (archive / score.name).read_bytes() == b"damaged score"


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
    "state",
    [
        "unique",
        "duplicate",
        "distinct-tokens",
        "one-unreadable",
        "replacement",
        "occupied",
        "wrong-id",
        "wrong-token",
        "missing-token",
        "unreadable",
    ],
)
def test_historical_orphan_repair_requires_an_unambiguous_pair(pair, capsys, state):
    score, receipt = pair
    quarantine = score.parent / "quarantine"
    archive = quarantine / "corrupt-original"
    score.unlink()
    write_historical_pair(score, archive)
    archived = archive / score.name
    destination = receipt_path(archived)
    stage = archive / ".receipt-abandoned.tmp"
    stage.touch()
    unrelated = quarantine / "corrupt-unrelated"
    unrelated.mkdir()
    unrelated_stage = unrelated / stage.name
    unrelated_stage.touch()
    if state in ("duplicate", "distinct-tokens"):
        second = quarantine / "unreadable-legacy-second"
        original = receipt.read_bytes()
        write_historical_pair(
            score, second, token=TOKEN if state == "duplicate" else "other-token"
        )
        receipt.write_bytes(original)
    if state == "one-unreadable":
        second = quarantine / "unreadable-legacy-second"
        second.mkdir()
        (second / score.name).write_bytes(b"unreadable footer")
    if state == "unreadable":
        archived.write_bytes(b"unreadable footer")
    if state in ("wrong-token", "missing-token", "wrong-id"):
        raw = json.loads(receipt.read_text())
        if state == "wrong-token":
            raw["token"] = "other-token"
        if state == "missing-token":
            del raw["token"]
        if state == "wrong-id":
            raw["evaluation_id"] = "other"
        receipt.write_text(json.dumps(raw))
    if state == "replacement":
        score.write_bytes(b"active replacement")
    if state == "occupied":
        destination.write_text("existing receipt")
    expected = receipt.read_bytes()

    recover_score_quarantine(score.parent)
    output = capsys.readouterr()
    assert unrelated_stage.is_file()
    if state in ("unique", "distinct-tokens", "one-unreadable"):
        assert "repaired historical score receipt" in output.out
        assert destination.read_bytes() == expected
        assert not receipt.exists()
        assert not stage.exists()
    else:
        assert receipt.read_bytes() == expected
        assert ("warning:" in output.err) is (state != "replacement")
        if state == "occupied":
            assert destination.read_text() == "existing receipt"
        else:
            assert not destination.exists()


def test_incomplete_archive_discovery_defers_repair_only(pair, monkeypatch, capsys):
    score, receipt = pair
    scores = score.parent
    quarantine = scores / "quarantine"
    first = quarantine / "corrupt-first"
    second = quarantine / "corrupt-second"
    score.unlink()
    write_historical_pair(score, first)
    write_historical_pair(score, second)
    payload = receipt.read_bytes()
    unique = score.with_name(score.name.replace(EVALUATION, "f" * 16))
    write_historical_pair(unique, first)
    unique_receipt = receipt_path(unique)
    unique_payload = unique_receipt.read_bytes()
    symlink, directory, vanished, unreadable = (
        receipt_path(score.with_name(score.name.replace(EVALUATION, f"{index:016x}")))
        for index in (2, 3, 4, 5)
    )
    if os.name == "posix":
        symlink.symlink_to(receipt)
    directory.mkdir()
    vanished.write_bytes(payload)
    unreadable.write_bytes(payload)
    stage = first / ".receipt-abandoned.tmp"
    stage.write_bytes(b"abandoned stage")
    real_lstat = Path.lstat

    def lstat(path, *args, **kwargs):
        if path == second:
            raise OSError(errno.EIO, "fixture archive inspection failed", path)
        if path == vanished:
            raise FileNotFoundError(errno.ENOENT, "fixture receipt disappeared", path)
        if path == unreadable:
            raise PermissionError(
                errno.EACCES, "fixture receipt inspection denied", path
            )
        return real_lstat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", lstat)
        recover_score_quarantine(scores)
        warnings = capsys.readouterr().err
        assert "fixture archive inspection failed" in warnings
        assert "fixture receipt inspection denied" in warnings
        assert "fixture receipt disappeared" not in warnings
        assert "deferred historical repair for 2 score receipt(s)" in warnings
        assert receipt.read_bytes() == payload and stage.is_file()
        assert unique_receipt.read_bytes() == unique_payload
        assert not (first / unique_receipt.name).exists()
        sweep = cleanup_historical_receipt_stages(scores, dry_run=False)

    assert sweep.deleted == (stage,)
    assert any("fixture archive inspection failed" in note for note in sweep.skipped)
    assert not stage.exists()
    assert receipt.read_bytes() == payload
    assert not any((archive / receipt.name).exists() for archive in (first, second))

    recover_score_quarantine(scores)
    assert "expected one archived score with the receipt token, found 2" in (
        capsys.readouterr().err
    )
    assert receipt.read_bytes() == payload
    assert not any((archive / receipt.name).exists() for archive in (first, second))
    assert not unique_receipt.exists()
    assert (first / unique_receipt.name).read_bytes() == unique_payload


@pytest.mark.parametrize("scans", [1, 2])
def test_historical_receipt_inspection_warns_once(pair, monkeypatch, capsys, scans):
    score, receipt = pair
    scores = score.parent
    quarantine = scores / "quarantine"
    quarantine.mkdir()
    score.unlink()
    if scans == 2:
        other = score.with_name(score.name.replace(EVALUATION, "f" * 16))
        write_historical_pair(other, quarantine / "corrupt-second")
    real_lstat = Path.lstat
    inspections: list[Path] = []

    def lstat(path, *args, **kwargs):
        if path == receipt:
            inspections.append(path)
            raise PermissionError(
                errno.EACCES, "fixture receipt inspection denied", path
            )
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat)
    recover_score_quarantine(scores)
    assert inspections == [receipt] * scans
    (warning,) = capsys.readouterr().err.splitlines()
    assert warning == (
        f"warning: could not inspect historical receipt {receipt} "
        f"[Errno {errno.EACCES}]: fixture receipt inspection denied"
    )


@pytest.mark.parametrize("operation", ["inspect", "read"])
def test_marker_load_errors_include_operation_and_errno(pair, monkeypatch, operation):
    score, receipt = pair
    marker = pause_quarantine(score, score, monkeypatch)
    error = PermissionError(errno.EACCES, "fixture marker access denied", marker)

    def deny_lstat(path):
        if path == marker:
            raise error
        return original_lstat(path)

    def deny_read(_path, _signature):
        raise error

    original_lstat = Path.lstat
    with monkeypatch.context() as patch:
        if operation == "inspect":
            patch.setattr(Path, "lstat", deny_lstat)
        else:
            patch.setattr(score_quarantine, "read_regular_bytes", deny_read)
        with pytest.raises(OSError) as caught:
            recover_score_quarantine(score.parent)
    detail = str(caught.value)
    assert detail.count(str(marker)) == 1
    assert f"could not {operation} quarantine record [Errno {errno.EACCES}]" in detail
    assert "fixture marker access denied" in detail
    assert marker.exists()
    assert score.exists()
    assert receipt.exists()
    recover_score_quarantine(score.parent)
    assert not marker.exists()


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_nonregular_pending_marker_has_a_direct_diagnostic(pair, monkeypatch, kind):
    score, receipt = pair
    marker = pause_quarantine(score, score, monkeypatch)
    marker.unlink()
    if kind == "directory":
        marker.mkdir()
    else:
        marker.symlink_to(receipt)
    with pytest.raises(OSError, match="expected an existing regular file") as caught:
        recover_score_quarantine(score.parent)
    assert "could not inspect" not in str(caught.value)
    assert marker.exists()
    assert score.exists()
    assert receipt.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory sync")
@pytest.mark.parametrize("unreadable", [False, True])
@pytest.mark.parametrize("denied", [False, True])
def test_previous_archive_synced_before_earlier_marker_replays(
    pair, monkeypatch, unreadable, denied
):
    first, _ = pair
    scores = first.parent
    second = first.with_name(first.name.replace(EVALUATION, "0000000000000002"))
    second.write_bytes(b"second score")
    first_marker = pause_quarantine(first, first, monkeypatch)
    second_marker = pause_quarantine(second, second, monkeypatch)
    archive = (
        second_marker.parent.parent / json.loads(second_marker.read_text())["archive"]
    )
    # Simulate a prior process exiting right after the rename of the later score.
    second.replace(archive / second.name)
    if unreadable:
        second_marker.write_text("broken marker")
        (archive.parent / "corrupt-stray").write_text("stray file")
        (archive.parent / "unreadable-legacy-alias").symlink_to(
            archive, target_is_directory=True
        )
    opens = []
    real_open = os.open

    def observe_open(path, flags, *args, **kwargs):
        if path in (scores, archive):
            opens.append(path)
        if path == archive and denied:
            raise PermissionError(errno.EACCES, "inaccessible archive", path)
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", observe_open)
        if denied or unreadable:
            with pytest.raises(OSError) as caught:
                recover_score_quarantine(scores)
            detail = " | ".join(
                (str(caught.value), *getattr(caught.value, "__notes__", ()))
            )
            assert detail.count(str(second_marker)) == 1
            if denied:
                assert str(archive) in detail
        else:
            recover_score_quarantine(scores)

    if denied:
        assert opens == [archive]
        assert first_marker.exists() and first.exists() and second_marker.exists()
        if unreadable:
            return
        recover_score_quarantine(scores)
    else:
        assert opens.index(archive) < opens.index(scores)
    assert not first_marker.exists() and not first.exists()
    assert second_marker.exists() is unreadable
    assert (archive / second.name).read_bytes() == b"second score"


@pytest.mark.parametrize("block_receipt", [False, True])
def test_recovery_continues_after_local_move_error(pair, monkeypatch, block_receipt):
    first, receipt = pair
    scores = first.parent
    second = first.with_name(first.name.replace(EVALUATION, "0000000000000002"))
    second.write_bytes(b"second score")
    first_marker = pause_quarantine(first, first, monkeypatch)
    second_marker = pause_quarantine(second, second, monkeypatch)
    archive = (
        first_marker.parent.parent / json.loads(first_marker.read_text())["archive"]
    )
    blocked = receipt if block_receipt else first
    events = []
    real_replace, real_sync = Path.replace, score_quarantine._sync_directory

    def replace(source, destination):
        if source == blocked:
            events.append("rename blocked")
            raise PermissionError(errno.EACCES, "fixture move blocked", source)
        return real_replace(source, destination)

    def sync(path, **kwargs):
        events.append(path)
        real_sync(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", replace)
        patch.setattr(score_quarantine, "_sync_directory", sync)
        with pytest.raises(OSError, match="fixture move blocked"):
            recover_score_quarantine(scores)

    assert first_marker.exists() and receipt.exists()
    assert not second_marker.exists() and not second.exists()
    assert (archive / first.name).exists() is block_receipt
    after_error = events[events.index("rename blocked") + 1 :]
    if block_receipt:
        assert after_error.index(archive) < after_error.index(scores)
    else:
        assert archive not in after_error
    recover_score_quarantine(scores)
    assert not first_marker.exists()


@pytest.mark.parametrize("failure", ["score-gone", "already-pending", "marker-sync"])
def test_unstaged_optional_receipt_has_no_warning(pair, monkeypatch, capsys, failure):
    score, receipt = pair
    signature = regular_signature(score)
    assert signature is not None
    receipt.unlink()
    receipt.mkdir()

    def missing(*args):
        raise FileNotFoundError(errno.ENOENT, "score disappeared", score)

    def bad_sync(*args):
        raise OSError(errno.EIO, "marker sync failed")

    if failure == "score-gone":
        monkeypatch.setattr(score_quarantine, "_file_digest", missing)
        quarantine_score(score, signature, kind="corrupt", detail="test")
    else:
        if failure == "already-pending":
            pending = score.parent / "quarantine" / ".pending"
            pending.mkdir(parents=True)
            (pending / f"{score.name}.json").touch()
        else:
            monkeypatch.setattr(score_quarantine, "_sync_file", bad_sync)
        with pytest.raises(OSError, match="already pending|marker sync failed"):
            quarantine_score(score, signature, kind="corrupt", detail="test")

    assert capsys.readouterr().err == ""
    assert score.is_file()


@pytest.mark.parametrize("decoder_error", [ValueError, IndexError])
def test_archive_decoder_exception_does_not_hide_readable_match(
    pair, monkeypatch, decoder_error
):
    score, receipt = pair
    score.unlink()
    quarantine = score.parent / "quarantine"
    bad, good = quarantine / "corrupt-older", quarantine / "unreadable-legacy-match"
    write_historical_pair(score, bad, token="other-token")
    write_historical_pair(score, good)
    real_read_metadata = pq.read_metadata

    def read_metadata(stream):
        if Path(stream.name).parent == bad:
            raise decoder_error("fixture metadata error")
        if getattr(os, "O_NONBLOCK", 0):
            assert os.get_blocking(stream.fileno())
        return real_read_metadata(stream)

    monkeypatch.setattr(pq, "read_metadata", read_metadata)
    recover_score_quarantine(score.parent)
    assert not receipt.exists()
    assert receipt_path(good / score.name).is_file()
    assert not receipt_path(bad / score.name).exists()


@pytest.mark.parametrize(
    "failure",
    ["stage-sync", "link", "conflicting-link", "archive-sync", "unlink", "scores-sync"],
)
def test_historical_receipt_is_safe_to_retry(pair, monkeypatch, capsys, failure):
    score, receipt = pair
    scores = score.parent
    score.unlink()
    archive = scores / "quarantine" / "corrupt-historical"
    write_historical_pair(score, archive)
    destination = receipt_path(archive / score.name)
    # A byte-for-byte copy keeps even insignificant whitespace and line endings.
    payload = receipt.read_bytes() + b" \r\n"
    receipt.write_bytes(payload)
    receipt.chmod(0o640)
    events = []
    real_sync_fd = score_quarantine._sync_fd
    real_sync_directory = score_quarantine._sync_directory
    real_link, real_unlink = os.link, Path.unlink

    def fail():
        raise OSError(errno.EIO, f"injected {failure}")

    def sync_fd(fd):
        if failure == "stage-sync":
            fail()
        real_sync_fd(fd)

    def link(source, target):
        if failure == "link":
            fail()
        if failure == "conflicting-link":
            destination.write_bytes(b"competing receipt")
        real_link(source, target)

    def sync_directory(path, **kwargs):
        if path == archive:
            assert kwargs["follow_symlinks"] is False
            assert receipt.read_bytes() == payload
            assert destination.read_bytes() == payload
            events.append("archive")
            if failure == "archive-sync":
                fail()
        elif path == scores:
            assert not receipt.exists()
            events.append("scores")
            if failure == "scores-sync":
                fail()
        real_sync_directory(path, **kwargs)

    def unlink(path, *args, **kwargs):
        if path == receipt:
            assert events == ["archive"]
            events.append("unlink")
            if failure == "unlink":
                fail()
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(score_quarantine, "_sync_fd", sync_fd)
        patch.setattr(score_quarantine, "_sync_directory", sync_directory)
        patch.setattr(os, "link", link)
        patch.setattr(Path, "unlink", unlink)
        recover_score_quarantine(scores)

    assert "could not repair historical receipt" in capsys.readouterr().err
    assert not list(archive.glob(".receipt-*.tmp"))
    if failure == "conflicting-link":
        recover_score_quarantine(scores)
        assert receipt.read_bytes() == payload
        assert destination.read_bytes() == b"competing receipt"
        return
    if failure in ("stage-sync", "link"):
        assert events == [] and not destination.exists()
    elif failure == "archive-sync":
        assert events == ["archive"]
    elif failure == "unlink":
        assert events == ["archive", "unlink"]
    else:
        assert events == ["archive", "unlink", "scores"]
    if failure == "scores-sync":
        assert not receipt.exists() and destination.read_bytes() == payload
    else:
        assert receipt.read_bytes() == payload

    recover_score_quarantine(scores)
    assert not receipt.exists()
    assert destination.read_bytes() == payload
    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


@pytest.mark.skipif(
    sys.platform not in ("darwin", "linux"), reason="native POSIX rename"
)
@pytest.mark.parametrize(
    "scenario", ["unsupported-link", "permission", "conflict", "neither"]
)
def test_historical_receipt_link_fallback(pair, monkeypatch, capsys, scenario):
    score, receipt = pair
    score.unlink()
    archive = score.parent / "quarantine" / "corrupt-historical"
    write_historical_pair(score, archive)
    destination = receipt_path(archive / score.name)
    payload = receipt.read_bytes()

    def fail_link(staged, target):
        assert staged.parent == archive and target == destination
        assert staged.read_bytes() == payload
        if scenario == "conflict":
            target.write_bytes(b"competing receipt")
        code = errno.EACCES if scenario == "permission" else errno.EOPNOTSUPP
        raise OSError(code, "injected link failure", target)

    def unsupported_rename(staged, target):
        raise OSError(errno.ENOTSUP, "injected exclusive rename unavailable", target)

    monkeypatch.setattr(os, "link", fail_link)
    if scenario == "neither":
        monkeypatch.setattr(
            score_quarantine, "_rename_historical_receipt", unsupported_rename
        )
    recover_score_quarantine(score.parent)

    output = capsys.readouterr()
    assert not list(archive.glob(".receipt-*.tmp"))
    if scenario in ("permission", "unsupported-link"):
        assert not receipt.exists()
        assert destination.read_bytes() == payload
        assert "repaired historical score receipt" in output.out
        assert output.err == ""
    else:
        assert receipt.read_bytes() == payload
        assert "could not repair historical receipt" in output.err
        if scenario == "conflict":
            assert destination.read_bytes() == b"competing receipt"
        else:
            assert not destination.exists()
            assert "exclusive rename unavailable" in output.err


@pytest.mark.parametrize("sync_fails", [False, True])
def test_existing_historical_receipt_uses_writable_sync_descriptor(
    pair, monkeypatch, capsys, sync_fails
):
    score, receipt = pair
    score.unlink()
    archive = score.parent / "quarantine" / "corrupt-historical"
    write_historical_pair(score, archive)
    destination = receipt_path(archive / score.name)
    payload = receipt.read_bytes()
    destination.write_bytes(payload)
    real_open = storage.open_regular_file
    writable_fds = []

    @contextmanager
    def observed_open(path, signature, **kwargs):
        with real_open(path, signature, **kwargs) as stream:
            if path == destination:
                assert stream.writable()
                writable_fds.append(stream.fileno())
            yield stream

    def sync_fd(fd):
        assert writable_fds == [fd] and receipt.read_bytes() == payload
        if sync_fails:
            raise OSError(errno.EIO, "injected archived receipt sync failure")
        os.fsync(fd)

    if os.name != "nt":
        monkeypatch.setattr(score_quarantine, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(score_quarantine, "open_regular_file", observed_open)
    monkeypatch.setattr(score_quarantine, "_sync_fd", sync_fd)
    recover_score_quarantine(score.parent)

    assert writable_fds and destination.read_bytes() == payload
    if sync_fails:
        assert receipt.read_bytes() == payload
        assert "injected archived receipt sync failure" in capsys.readouterr().err
    else:
        assert not receipt.exists()


def test_idle_recovery_skips_archive_listing_and_lock(pair, monkeypatch, capsys):
    score, _ = pair
    quarantine = score.parent / "quarantine"
    archive = quarantine / "corrupt-historical"
    archive.mkdir(parents=True)
    stage = archive / ".receipt-abcdefgh.tmp"
    stage.touch()
    real_iterdir = Path.iterdir

    def iterdir(path):
        assert path not in (quarantine, archive)
        return real_iterdir(path)

    def unexpected_lock(*args, **kwargs):
        pytest.fail("idle recovery acquired the score write lock")

    monkeypatch.setattr(Path, "iterdir", iterdir)
    monkeypatch.setattr(score_quarantine, "score_write_lock", unexpected_lock)
    recover_score_quarantine(score.parent)
    assert capsys.readouterr().err == "" and stage.is_file()


@pytest.mark.skipif(os.name != "posix", reason="fixture uses symlinks")
@pytest.mark.parametrize("failure", [None, "busy", "unlink", "changed", "preview"])
def test_abandoned_receipt_cleanup_without_orphans(pair, monkeypatch, failure):
    score, receipt = pair
    scores = score.parent
    quarantine = scores / "quarantine"
    archive = quarantine / "corrupt-historical"
    archive.mkdir(parents=True)
    stage = archive / ".receipt-abcdefgh.tmp"
    stage.write_bytes(b"abandoned stage")
    unrelated = archive / ".receipt-not.ours.tmp"
    unrelated.touch()
    archived_receipt = archive / receipt.name
    archived_receipt.touch()
    (archive / ".receipt-directory.tmp").mkdir()
    (archive / ".receipt-symlink.tmp").symlink_to(unrelated)
    alias_target = scores / "outside"
    alias_target.mkdir()
    outside_stage = alias_target / stage.name
    outside_stage.touch()
    (quarantine / "unreadable-legacy-alias").symlink_to(alias_target)
    pending = quarantine / ".pending"
    pending.mkdir()
    marker = pending / f"{score.name}.json"
    marker.touch()

    real_lock, real_unlink = score_quarantine.score_write_lock, Path.unlink
    in_lock = False

    @contextmanager
    def lock(directory, *, timeout):
        nonlocal in_lock
        assert directory == scores and timeout == 0
        if failure == "busy":
            raise ScoreCoordinationTimeout("stage cleanup fixture")
        with real_lock(directory, timeout=timeout):
            if failure == "changed":
                stage.write_bytes(b"a different stage identity")
            in_lock = True
            yield
            in_lock = False

    def unlink(path, *args, **kwargs):
        assert path == stage and in_lock
        if failure == "unlink":
            raise PermissionError(errno.EACCES, "stage cleanup fixture", path)
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(score_quarantine, "score_write_lock", lock)
        patch.setattr(Path, "unlink", unlink)
        result = cleanup_historical_receipt_stages(scores, dry_run=failure == "preview")

    assert any("stage cleanup fixture" in note for note in result.skipped) is (
        failure in ("busy", "unlink")
    )
    assert result.deleted == ((stage,) if failure in (None, "preview") else ())
    assert stage.exists() is (failure is not None)
    cleanup_historical_receipt_stages(scores, dry_run=False)
    assert not stage.exists()
    assert (
        unrelated.is_file() and archived_receipt.is_file() and outside_stage.is_file()
    )
    assert (archive / ".receipt-directory.tmp").is_dir()
    assert (archive / ".receipt-symlink.tmp").is_symlink()
    assert score.is_file() and receipt.is_file() and marker.is_file()


def test_empty_archive_cleanup_warning_does_not_fail_retired_record(
    pair, monkeypatch, capsys
):
    score, receipt = pair
    marker = pause_quarantine(score, score, monkeypatch)
    archive = marker.parent.parent / json.loads(marker.read_text())["archive"]
    score.unlink()
    receipt.unlink()
    real_iterdir = Path.iterdir

    def iterdir(path):
        if path == archive:
            raise PermissionError(errno.EACCES, "injected cleanup error", path)
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    recover_score_quarantine(score.parent)
    assert not marker.exists()
    output = capsys.readouterr().err
    assert "retired quarantine record" in output
    assert f"could not clean up empty quarantine archive {archive}" in output
    assert "injected cleanup error" in output


def test_published_receipt_warning_precedes_failed_directory_sync(
    pair, monkeypatch, capsys
):
    score, receipt = pair
    receipt.unlink()
    receipt.mkdir()
    pending = score.parent / "quarantine" / ".pending"
    real_sync = score_quarantine._sync_directory

    def sync(path, **kwargs):
        if path == pending:
            raise OSError(errno.EIO, "injected pending directory sync error", path)
        return real_sync(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(score_quarantine, "_sync_directory", sync)
        with pytest.raises(OSError, match="injected pending directory sync error"):
            quarantine_score(
                score, regular_signature(score), kind="corrupt", detail="test"
            )

    (marker,) = pending.glob("*.json")
    assert marker.is_file() and score.is_file()
    assert f"leaving nonregular score receipt at {receipt}" in capsys.readouterr().err
    recover_score_quarantine(score.parent)
    assert not marker.exists() and not score.exists()
    assert receipt.is_dir()
    assert "leaving nonregular score receipt" not in capsys.readouterr().err


@pytest.mark.skipif(os.name != "posix", reason="POSIX nonblocking and no-follow flags")
@pytest.mark.parametrize("reader", ["receipt", "historical"])
@pytest.mark.parametrize("kind", ["fifo", "symlink"])
@pytest.mark.parametrize("swap", [False, True])
def test_nonregular_receipt_reads_are_bounded(pair, reader, kind, swap):
    score, receipt = pair
    if reader == "historical":
        score.unlink()
        archive = score.parent / "quarantine" / "corrupt-original"
        write_historical_pair(score, archive)
    data = json.loads(receipt.read_bytes())
    data.update(published_at="2026-02-02T00:00:00+00:00", truth={})
    receipt.write_text(json.dumps(data))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from pathlib import Path

from grounded_weather_forecast.backtest.score_quarantine import recover_score_quarantine
from grounded_weather_forecast.backtest.score_receipt import read_receipt, receipt_path

score, reader, kind, swap, token = sys.argv[1:]
score, swap = Path(score), swap == "True"
receipt = receipt_path(score)
backup = receipt.with_suffix(".original")
real_open = os.open
swapped = False

def replace_receipt():
    receipt.rename(backup)
    if kind == "fifo":
        os.mkfifo(receipt)
    else:
        receipt.symlink_to(backup)

def observed_open(path, flags, *args, **kwargs):
    global swapped
    if Path(path) == receipt and not swapped:
        assert swap
        assert flags & os.O_NONBLOCK
        assert flags & os.O_NOFOLLOW
        replace_receipt()
        swapped = True
    return real_open(path, flags, *args, **kwargs)

if not swap:
    replace_receipt()
os.open = observed_open
if reader == "historical":
    recover_score_quarantine(score.parent)
    archived = score.parent / "quarantine" / "corrupt-original" / score.name
    assert not receipt_path(archived).exists()
elif swap:
    assert read_receipt(score, parquet_token=token.encode(), strict_io=True) is None
else:
    try:
        read_receipt(score, parquet_token=token.encode(), strict_io=True)
    except (OSError,) as error:
        assert "expected a regular score receipt" in str(error)
    else:
        raise AssertionError("strict receipt reader accepted a nonregular path")
if reader == "receipt":
    assert read_receipt(score, parquet_token=token.encode()) is None
assert swapped == swap
assert receipt.is_symlink() if kind == "symlink" else receipt.exists()
""",
            str(score),
            reader,
            kind,
            str(swap),
            TOKEN,
        ],
        check=True,
        timeout=10,
    )
