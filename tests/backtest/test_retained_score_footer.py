"""Retained score evidence distinguishes damaged bytes from reader failures."""

import errno
import hashlib
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from score_fixtures import scores

from grounded_weather_forecast.backtest import score_quarantine, skip
from grounded_weather_forecast.backtest.score_receipt import receipt_path


@pytest.fixture
def retained_score(tmp_path):
    evaluation = "00a1b234c567890d"
    path = tmp_path / f"scores_hourly_live_expanding_{evaluation}.parquet"
    pq.write_table(
        pa.table(
            {
                "evaluation_id": [evaluation],
                "product": ["hourly"],
                "source_kind": ["live"],
                "y": [1.0],
            }
        ),
        path,
        store_schema=False,
        write_page_checksum=True,
    )
    return path, skip.RetainedScore("hourly", path.name, evaluation, None)


def test_retained_score_validation_accepts_legacy_file_without_overflow(tmp_path):
    evaluation = "00a1b234c567890d"
    path = tmp_path / f"scores_hourly_live_expanding_{evaluation}.parquet"
    scores(evaluation).drop("prediction_overflow").write_parquet(path)
    retained = skip.RetainedScore("hourly", path.name, evaluation, None)
    original = path.read_bytes()
    with path.open("rb") as stream:
        assert skip._validate_score(stream, retained, read_all=True) == (True, None)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("fixture", "message"),
    [
        ("malformed-schema", "Malformed schema"),
        ("invalid-column-metadata", "Invalid column metadata"),
    ],
)
def test_proven_footer_damage_is_quarantined_without_a_digest(
    retained_score, fixture, message
):
    path, score = retained_score
    # The fixtures preserve the malformed footer bytes across writer versions.
    damaged = (
        Path(__file__).with_name("fixtures") / f"retained-score-{fixture}.parquet"
    ).read_bytes()
    path.write_bytes(damaged)
    with pytest.raises(OSError, match=message):
        with pq.ParquetFile(path) as parquet:
            _ = parquet.schema_arrow.names
            list(parquet.iter_batches())

    assert not skip._verify_score(path.parent, score)
    assert not path.exists()
    quarantined = next((path.parent / "quarantine").glob(f"corrupt-*/{path.name}"))
    assert quarantined.read_bytes() == damaged


@pytest.mark.parametrize("digest", ["changed", "matching", "legacy"])
@pytest.mark.parametrize(
    "decoder_error", [OSError, pa.ArrowTypeError, pa.ArrowNotImplementedError]
)
def test_ambiguous_decoder_error_uses_digest_evidence(
    retained_score, monkeypatch, digest, decoder_error
):
    path, score = retained_score
    if digest == "changed":
        score = replace(score, sha256=hashlib.sha256(b"old bytes").hexdigest())
    elif digest == "matching":
        score = replace(score, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def unavailable(*_args, **_kwargs):
        raise decoder_error("reader rejected the file")

    monkeypatch.setattr(skip, "_validate_score", unavailable)
    if digest != "matching":
        assert not skip._verify_score(path.parent, score)
        assert not path.exists()
        label = "corrupt" if digest == "changed" else "unreadable-legacy"
        assert next(
            (path.parent / "quarantine").glob(f"{label}-*/{path.name}")
        ).is_file()
    else:
        with pytest.raises(OSError, match="reader rejected the file"):
            skip._verify_score(path.parent, score)
        assert path.is_file()
        assert not (path.parent / "quarantine").exists()


@pytest.mark.parametrize("digest", [None, "changed"])
def test_parquet_stream_retains_errno_when_checksum_cannot_verify(
    retained_score, digest
):
    path, score = retained_score
    if digest == "changed":
        score = replace(score, sha256=hashlib.sha256(b"old bytes").hexdigest())

    class UnreadableStream(BytesIO):
        def read(self, size=-1):
            raise OSError(errno.EIO, "disk read failed")

    with (
        UnreadableStream(path.read_bytes()) as stream,
        pytest.raises(OSError, match="disk read failed") as failure,
    ):
        skip._inspect_score(stream, score, same_digest=False)
    assert failure.value.errno == errno.EIO


@pytest.mark.parametrize(
    ("failure", "file_local"),
    [
        (pa.ArrowKeyError, True),
        (pa.ArrowIndexError, True),
        (pa.ArrowSerializationError, True),
        (ValueError, True),
        (IndexError, True),
        (pa.ArrowMemoryError, False),
        (pa.ArrowCapacityError, False),
        (pa.ArrowCancelled, False),
        (PermissionError, False),
    ],
)
def test_decoder_failure_scope(retained_score, monkeypatch, failure, file_local):
    path, score = retained_score
    config = SimpleNamespace(dataset=SimpleNamespace(dir=path.parent))
    scores = path.parent / "scores"
    scores.mkdir()
    path = path.replace(scores / path.name)
    record = skip.SkipRecord(None, (score, score))
    calls = 0

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise failure("decoder fixture")

    monkeypatch.setattr(skip, "_validate_score", fail)
    with pytest.raises(OSError, match="decoder fixture") as caught:
        skip.verify_retained_scores(config, record)
    assert calls == (2 if file_local else 1)
    if file_local:
        assert str(caught.value).count(path.name) == 2
        assert " | " in str(caught.value)
    assert path.is_file()
    assert not (scores / "quarantine").exists()


def test_quarantine_reuses_digest_of_the_verified_score(retained_score, monkeypatch):
    path, score = retained_score
    changed = b"not parquet"
    path.write_bytes(changed)
    score = replace(score, sha256=hashlib.sha256(b"original score").hexdigest())
    real_digest, real_lock = hashlib.file_digest, score_quarantine.score_write_lock
    locked = False
    hashes = []

    @contextmanager
    def lock(directory):
        nonlocal locked
        with real_lock(directory):
            locked = True
            try:
                yield
            finally:
                locked = False

    def digest(stream, method):
        if Path(stream.name) == path:
            hashes.append(locked)
        return real_digest(stream, method)

    monkeypatch.setattr(score_quarantine, "score_write_lock", lock)
    monkeypatch.setattr(hashlib, "file_digest", digest)

    assert not skip._verify_score(path.parent, score)
    assert hashes == [False]
    (archived,) = path.parent.glob(f"quarantine/corrupt-*/{path.name}")
    assert archived.read_bytes() == changed


@pytest.mark.parametrize("failure", [pa.ArrowKeyError, ValueError, IndexError])
@pytest.mark.parametrize("matching", [False, True])
def test_other_decoder_errors_use_recorded_digest(
    retained_score, monkeypatch, failure, matching
):
    path, score = retained_score
    score = replace(
        score,
        sha256=hashlib.sha256(
            path.read_bytes() if matching else b"old bytes"
        ).hexdigest(),
    )

    def unavailable(*_args, **_kwargs):
        raise failure("fixture")

    monkeypatch.setattr(skip, "_validate_score", unavailable)
    if matching:
        with pytest.raises(OSError, match="could not decode"):
            skip._verify_score(path.parent, score)
        assert path.is_file()
    else:
        assert not skip._verify_score(path.parent, score)
        assert not path.exists()
        assert list(path.parent.glob(f"quarantine/corrupt-*/{path.name}"))


@pytest.mark.parametrize("missing", ["score", "receipt", "destination"])
def test_quarantine_distinguishes_missing_sources_from_a_missing_destination(
    retained_score, monkeypatch, missing
):
    path, score = retained_score
    damaged = b"not parquet"
    path.write_bytes(damaged)
    receipt = receipt_path(path)
    receipt.write_text("{}")
    replace_path = Path.replace

    def disappear(source, destination):
        if (missing == "score" and source == path) or (
            missing == "receipt" and source == receipt
        ):
            source.unlink()
        if missing == "destination" and source == path:
            destination.parent.rmdir()
        return replace_path(source, destination)

    if missing == "destination":
        from grounded_weather_forecast.backtest.score_quarantine import (
            recover_score_quarantine,
        )

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", disappear)
            with pytest.raises(FileNotFoundError):
                skip._verify_score(path.parent, score)
        assert path.read_bytes() == damaged
        assert receipt.read_text() == "{}"
        recover_score_quarantine(path.parent)
        assert not path.exists()
        assert not receipt.exists()
        return

    monkeypatch.setattr(Path, "replace", disappear)
    assert not skip._verify_score(path.parent, score)
    assert not path.exists()
    archived = list((path.parent / "quarantine").glob(f"corrupt-*/{path.name}"))
    if missing == "score":
        assert not archived
        (archived_receipt,) = path.parent.glob(f"quarantine/corrupt-*/{receipt.name}")
        assert archived_receipt.read_text() == "{}"
        assert not receipt.exists()
    else:
        assert len(archived) == 1
        assert archived[0].read_bytes() == damaged
        assert not receipt.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX nonblocking and no-follow flags")
@pytest.mark.parametrize("reader", ["retained", "historical"])
@pytest.mark.parametrize("replacement", ["fifo", "symlink"])
def test_score_replacement_between_stat_and_open(retained_score, reader, replacement):
    path, _ = retained_score
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import sys
from pathlib import Path

from grounded_weather_forecast.backtest import score_quarantine as quarantine, skip

path, reader, replacement = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
stat_signature = quarantine.regular_signature
original = path.with_suffix(".original")
real_open = os.open
opened = False

def replace_after_stat(target):
    signature = stat_signature(target)
    target.replace(original)
    if replacement == "fifo":
        os.mkfifo(target)
    else:
        target.symlink_to(original)
    return signature

def checked_open(name, flags, *args, **kwargs):
    global opened
    if Path(name) == path:
        opened = True
        assert flags & os.O_NONBLOCK
        assert flags & os.O_NOFOLLOW
    return real_open(name, flags, *args, **kwargs)

os.open = checked_open
if reader == "retained":
    skip.regular_signature = replace_after_stat
    score = skip.RetainedScore("hourly", path.name, path.stem[-16:], None)
    assert skip._verify_score(path.parent, score) is False
else:
    signature = replace_after_stat(path)
    assert quarantine._archived_token(path, signature) is None
assert opened
""",
            str(path),
            reader,
            replacement,
        ],
        check=True,
        timeout=10,
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX nonblocking flags")
def test_score_hash_reads_in_blocking_mode(retained_score, monkeypatch):
    path, score = retained_score
    real_file_digest = hashlib.file_digest
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    score = replace(score, sha256=expected)
    calls = []

    def digest(stream, method):
        calls.append(Path(stream.name))
        assert os.get_blocking(stream.fileno())
        return real_file_digest(stream, method)

    monkeypatch.setattr(hashlib, "file_digest", digest)
    assert (
        score_quarantine._file_digest(path, score_quarantine.regular_signature(path))
        == expected
    )
    assert not skip._verify_score(path.parent, score)
    assert calls == [path, path]


@pytest.mark.parametrize("errno_value", [errno.EACCES, errno.EIO, errno.EOPNOTSUPP])
@pytest.mark.parametrize("recheck", ["same", "replaced", "failed"])
def test_open_error_keeps_errno_unless_path_changed(
    retained_score, monkeypatch, errno_value, recheck
):
    from grounded_weather_forecast import storage

    path, _ = retained_score
    signature = storage.regular_signature(path)
    assert signature is not None
    if recheck == "replaced":
        path.rename(path.with_suffix(".old"))
        path.write_bytes(b"replacement")
    failure = OSError(errno_value, "injected open failure", path)
    real_open = os.open

    def deny(name, flags, *args, **kwargs):
        if Path(name) == path:
            raise failure
        return real_open(name, flags, *args, **kwargs)

    def deny_stat(path):
        raise OSError(errno.EIO, "injected lstat failure", path)

    monkeypatch.setattr(os, "open", deny)
    if recheck == "failed":
        monkeypatch.setattr(storage, "regular_signature", deny_stat)
    error_type = storage.FileChangedError if recheck == "replaced" else OSError
    with pytest.raises(error_type) as caught:
        with storage.open_regular_file(path, signature):
            pytest.fail("unexpected open")
    if recheck == "replaced":
        assert caught.value.__cause__ is failure
    else:
        assert caught.value is failure
