"""Retained score evidence distinguishes damaged bytes from reader failures."""

import errno
import hashlib
from dataclasses import replace
from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from grounded_weather_forecast.backtest import skip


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


@pytest.mark.parametrize(
    ("offset", "message"),
    [(87, "Malformed schema"), (135, "Invalid column metadata")],
)
def test_proven_footer_damage_is_quarantined_without_a_digest(
    retained_score, offset, message
):
    path, score = retained_score
    damaged = bytearray(path.read_bytes())
    footer_start = len(damaged) - 8 - int.from_bytes(damaged[-8:-4], "little")
    # These offsets change structural fields of the small, fixed-schema footer.
    damaged[footer_start + offset] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(OSError, match=message):
        with pq.ParquetFile(path) as parquet:
            _ = parquet.schema_arrow.names
            list(parquet.iter_batches())

    assert not skip._verify_score(path.parent, score)
    assert not path.exists()
    quarantined = next((path.parent / "quarantine").glob(f"*/{path.name}"))
    assert quarantined.read_bytes() == damaged


@pytest.mark.parametrize("digest", ["changed", "matching", "legacy"])
@pytest.mark.parametrize(
    "decoder_error", [OSError, pa.ArrowTypeError, pa.ArrowNotImplementedError]
)
def test_ambiguous_decoder_error_requires_changed_bytes(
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
    if digest == "changed":
        assert not skip._verify_score(path.parent, score)
        assert not path.exists()
        assert next((path.parent / "quarantine").glob(f"*/{path.name}")).is_file()
    else:
        with pytest.raises(OSError, match="reader rejected the file"):
            skip._verify_score(path.parent, score)
        assert path.is_file()
        assert not (path.parent / "quarantine").exists()


def test_parquet_stream_retains_errno_when_digest_differs(retained_score):
    path, score = retained_score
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
