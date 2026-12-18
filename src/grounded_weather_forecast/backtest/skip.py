"""Reuse completed live backtests when their scientific inputs and scores agree."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal

import polars as pl

from grounded_weather_forecast.backtest.inputs import minute_truth_path
from grounded_weather_forecast.backtest.minutely import (
    _PATH_MAX_LEAD_HOURS,
    MINUTELY_SCORE_VARIABLES,
)
from grounded_weather_forecast.backtest.score_quarantine import (
    quarantine_score,
    score_identity,
)
from grounded_weather_forecast.backtest.score_receipt import (
    PUBLICATION_KEY,
    read_receipt,
)
from grounded_weather_forecast.backtest.score_storage import (
    ScoreCoordinationProbeError,
    ScoreCoordinationReleaseError,
)
from grounded_weather_forecast.backtest.scores import REQUIRED_SCORE_COLUMNS
from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.dataset.matrix import matrix_path
from grounded_weather_forecast.dataset.truth import truth_minute_grid
from grounded_weather_forecast.storage import (
    FileChangedError,
    FileSignature,
    atomic_write_text,
    open_file_signature,
    open_regular_file,
    regular_signature,
)

SKIP_RECORD = "backtest_skip.json"
_RECORD_VERSION = 2
_TRUTH_FILES = ("truth_minute", "truth_hourly", "truth_daily")
_HASH_BATCH_ROWS = 8192
# PyArrow reports these decoder failures as OSError without a filesystem errno.
_PARQUET_DECODER_ERRORS = (
    "couldn't deserialize thrift",
    "crc checksum verification failed",
    "unexpected end of stream",
    "corrupt snappy compressed data",
    "decompression failed",
    "failed to decompress",
    "invalid column metadata",
    "invalid flatbuffers message",
    "negative size (corrupt file?)",
    "malformed schema:",
    "malformed parquet schema:",
    "dictionary page must be before data page",
)

type BacktestInputs = dict[str, object]


@dataclass(frozen=True, slots=True)
class RetainedScore:
    product: str
    filename: str
    evaluation_id: str
    sha256: str | None


# dataset, product, variable, lead bucket, cause
type UndecidedEntry = tuple[str, str, str, str, str]


@dataclass(frozen=True, slots=True)
class SkipRecord:
    inputs: BacktestInputs | None
    scores: tuple[RetainedScore, ...]
    # ``evaluation.election_identity`` of the approvals these scores last
    # elected; ``None`` for a record written before it was tracked.
    election: str | None = None
    # What that election decided nothing for (``PromotionResult.undecided``:
    # dataset, product, variable, bucket, cause), warned about on every skip
    # with what serves it then; empty for a record written before it. Labels
    # rendered at the election went stale once another backtest approved
    # those slices (2026-12-17 review), so records hold only the slices.
    undecided: tuple[UndecidedEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class _ScoreArchive:
    kind: Literal["corrupt", "unreadable-legacy"]
    detail: str


class _RetainedScoreDecodeError(OSError):
    """An isolated decoder failure that leaves the score in place."""


def skip_record_path(config: Config) -> Path:
    return config.artifacts_dir / SKIP_RECORD


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _manifest_digest(files: Mapping[str, object], name: str) -> str:
    entry = files.get(name)
    digest = entry.get("sha256_16") if isinstance(entry, dict) else None
    if not isinstance(digest, str) or len(digest) != 16:
        raise ValueError(f"missing manifest digest for {name}")
    return digest


def _verified_matrix(
    config: Config, files: Mapping[str, object], product: str
) -> pl.LazyFrame:
    path = matrix_path(config.dataset.dir, product, "live")
    if _file_hash(path)[:16] != _manifest_digest(files, f"{product}_matrix"):
        raise ValueError(f"{product} matrix differs from its published manifest")
    return pl.scan_parquet(path, glob=False)


def _last_scoreable_minute(config: Config) -> datetime:
    minute = pl.read_parquet(minute_truth_path(config.dataset.dir), glob=False)
    grid = truth_minute_grid(minute, MINUTELY_SCORE_VARIABLES)
    if grid.is_empty():
        raise ValueError("minute truth grid is empty")
    finite = pl.any_horizontal(
        pl.col(name).is_finite() for name in MINUTELY_SCORE_VARIABLES
    )
    latest = grid.filter(finite)["valid_time"].max()
    if not isinstance(latest, datetime):
        raise ValueError("no scoreable minute truth")
    return latest


def _matrix_inputs(
    matrix: pl.LazyFrame,
    truth_columns: Sequence[str],
    *,
    last_minute: datetime | None = None,
) -> str:
    candidates = matrix
    if last_minute is None:
        rows = matrix.filter(
            pl.any_horizontal(pl.col(name).is_finite() for name in truth_columns)
        )
    else:
        # Every hourly row at these issues can affect a shorter path or its
        # hourly grounding fit. Later issues cannot train a scoreable fold.
        candidates = matrix.filter(pl.col("lead_hours") <= _PATH_MAX_LEAD_HOURS)
        rows = matrix.filter(pl.col("issue_time") < last_minute)
    anchor = candidates.select(pl.col("issue_time").min()).collect().item()
    digest = hashlib.sha256(
        repr((anchor, tuple(matrix.collect_schema().items()))).encode()
    )
    # Fixed logical batches keep the digest invariant to Parquet row-group
    # boundaries and streaming chunk sizes after a forecast-only append.
    buffer: list[pl.DataFrame] = []
    buffered = 0
    for frame in rows.collect_batches(chunk_size=_HASH_BATCH_ROWS, maintain_order=True):
        offset = 0
        while offset < frame.height:
            take = min(_HASH_BATCH_ROWS - buffered, frame.height - offset)
            buffer.append(frame.slice(offset, take))
            offset += take
            buffered += take
            if buffered == _HASH_BATCH_ROWS:
                _hash_frames(digest.update, buffer)
                buffered = 0
    if buffer:
        _hash_frames(digest.update, buffer)
    return digest.hexdigest()


def _hash_frames(
    update: Callable[[memoryview], None], buffer: list[pl.DataFrame]
) -> None:
    payload = pl.concat(buffer, rechunk=True).write_ipc(None)
    update(payload.getbuffer())
    buffer.clear()


def backtest_inputs(
    config: Config,
    request: Mapping[str, object],
    code_version: str,
    targets: Mapping[str, Sequence[str]],
) -> BacktestInputs | None:
    """Read one published generation while the caller holds the pipeline lock."""
    try:
        manifest = json.loads(
            (config.dataset.dir / "manifest.json").read_text(encoding="utf-8")
        )
        files = manifest.get("files") if isinstance(manifest, dict) else None
        if not isinstance(files, dict):
            return None
        truth = {name: _manifest_digest(files, name) for name in _TRUTH_FILES}
        for name, expected in truth.items():
            if _file_hash(config.dataset.dir / f"{name}.parquet")[:16] != expected:
                return None
        matrices = {
            product: _verified_matrix(config, files, product)
            for product in {
                "hourly" if product == "minutely" else product for product in targets
            }
        }
        signatures = {}
        for product, labels in targets.items():
            if product == "minutely":
                signatures[product] = _matrix_inputs(
                    matrices["hourly"], (), last_minute=_last_scoreable_minute(config)
                )
            else:
                signatures[product] = _matrix_inputs(matrices[product], labels)
    except (OSError, KeyError, TypeError, ValueError, pl.exceptions.PolarsError):
        return None
    return {
        "truth": truth,
        "code_version": code_version,
        "config_fingerprint": config_fingerprint(config),
        "matrices": signatures,
        "request": dict(request),
    }


def read_record(config: Config) -> SkipRecord | None:
    try:
        raw = json.loads(skip_record_path(config).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "version" not in raw:
            return _legacy_record(raw.get("score_files"))
        if raw["version"] != _RECORD_VERSION or not isinstance(raw["inputs"], dict):
            return None
        scores = tuple(RetainedScore(**score) for score in raw["score_files"])
        if not scores or not all(
            _valid_reference(score) and score.sha256 for score in scores
        ):
            return None
        election = raw.get("election")
        return SkipRecord(
            raw["inputs"],
            scores,
            election if isinstance(election, str) else None,
            _undecided_entries(raw.get("undecided")),
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None


def _legacy_record(paths: object) -> SkipRecord | None:
    """A legacy record can locate corrupt scores but cannot authorize reuse."""
    if not isinstance(paths, list):
        return None
    scores = []
    for entry in paths:
        if not isinstance(entry, str):
            continue
        filename = Path(entry).name
        if (identity := score_identity(filename)) is not None:
            product, evaluation_id = identity
            scores.append(RetainedScore(product, filename, evaluation_id, None))
    return SkipRecord(None, tuple(scores)) if scores else None


def _valid_reference(score: RetainedScore) -> bool:
    if not isinstance(score.filename, str):
        return False
    return score_identity(score.filename) == (score.product, score.evaluation_id) and (
        score.sha256 is None
        or (
            isinstance(score.sha256, str)
            and len(score.sha256) == 64
            and all(ch in "0123456789abcdef" for ch in score.sha256)
        )
    )


def _validate_score(
    stream: BinaryIO, expected: RetainedScore, *, read_all: bool
) -> tuple[bool, bytes | None]:
    import pyarrow.parquet as pq  # noqa: PLC0415

    with pq.ParquetFile(stream, page_checksum_verification=True) as parquet:
        has_schema = set(parquet.schema_arrow.names) >= REQUIRED_SCORE_COLUMNS
        if read_all:
            for _ in parquet.iter_batches():
                pass
        if not has_schema:
            return False, None
        columns = ["evaluation_id", "product", "source_kind"]
        first = next(parquet.iter_batches(batch_size=1, columns=columns), None)
        valid = first is not None and first.to_pylist() == [
            {
                "evaluation_id": expected.evaluation_id,
                "product": expected.product,
                "source_kind": "live",
            }
        ]
        token = (
            (parquet.metadata.metadata or {}).get(PUBLICATION_KEY.encode())
            if valid and expected.product in ("hourly", "daily")
            else None
        )
        return valid, token


def _inspect_score(
    stream: BinaryIO, score: RetainedScore, *, same_digest: bool
) -> tuple[bool, bytes | None] | _ScoreArchive:
    """Classify decoder failures separately from local filesystem errors."""
    from pyarrow import (  # noqa: PLC0415
        ArrowCancelled,
        ArrowCapacityError,
        ArrowException,
        ArrowInvalid,
        ArrowNotImplementedError,
        ArrowTypeError,
    )

    try:
        return _validate_score(stream, score, read_all=not same_digest)
    except (ArrowCancelled, ArrowCapacityError, MemoryError) as error:
        raise OSError(f"could not finish decoding {score.filename}: {error}") from error
    except (
        ArrowInvalid,
        ArrowNotImplementedError,
        ArrowTypeError,
        OSError,
        UnicodeDecodeError,
    ) as error:
        # The Python-backed stream preserves errno on local filesystem failures.
        if isinstance(error, OSError) and (
            type(error) is not OSError or error.errno is not None
        ):
            raise
        if same_digest:
            raise _RetainedScoreDecodeError(
                f"could not decode {score.filename} with matching SHA-256: {error}"
            ) from error
        detail = str(error)
        proven_damage = (
            score.sha256 is not None
            or isinstance(error, (ArrowInvalid, UnicodeDecodeError))
            or (
                isinstance(error, OSError)
                and any(marker in detail.lower() for marker in _PARQUET_DECODER_ERRORS)
            )
        )
        return _ScoreArchive(
            "corrupt" if proven_damage else "unreadable-legacy", detail
        )
    except (ArrowException, IndexError, ValueError) as error:
        if score.sha256 is not None and not same_digest:
            return _ScoreArchive("corrupt", str(error))
        raise _RetainedScoreDecodeError(
            f"could not decode {score.filename}: {error}"
        ) from error


def _verify_score(directory: Path, score: RetainedScore) -> FileSignature | None:
    """The file's signature when it is the recorded score, else ``None``."""
    path = directory / score.filename
    try:
        signature = regular_signature(path)
        if signature is None:
            return None
        with open_regular_file(path, signature) as stream:
            digest = None
            same_digest = False
            if score.sha256 is not None:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                same_digest = digest == score.sha256
                stream.seek(0)
            inspection = _inspect_score(stream, score, same_digest=same_digest)
            if (
                open_file_signature(stream) != signature
                or regular_signature(path) != signature
            ):
                return None
        if not isinstance(inspection, _ScoreArchive):
            valid, token = inspection
            if not valid or not same_digest:
                return None
            if score.product in ("hourly", "daily") and not _verified_receipt(
                path, score, token
            ):
                return None
            return signature if regular_signature(path) == signature else None
    except (FileNotFoundError, FileChangedError):
        return None
    quarantine_score(
        path,
        signature,
        kind=inspection.kind,
        detail=inspection.detail,
        verified_digest=digest,
    )
    return None


def _verified_receipt(path: Path, score: RetainedScore, token: bytes | None) -> bool:
    if token is None:
        return False
    receipt = read_receipt(path, parquet_token=token, strict_io=True)
    return (
        receipt is not None
        and receipt.product == score.product
        and receipt.evaluation_id == score.evaluation_id
    )


def verify_retained_scores(
    config: Config, record: SkipRecord
) -> dict[Path, FileSignature] | None:
    """Each retained score file's signature, or ``None`` if any is not verified.

    A re-election scans exactly these files at these signatures, so a later
    file sharing an evaluation id, or a stray one, never enters it.
    """
    directory = config.dataset.dir / "scores"
    verified: dict[Path, FileSignature] | None = {}
    failures: list[str] = []
    for score in record.scores:
        try:
            signature = _verify_score(directory, score)
            if signature is None:
                verified = None
            elif verified is not None:
                verified[directory / score.filename] = signature
        except (_RetainedScoreDecodeError,) as error:  # noqa: B013 -- check the remaining scores
            failures.append(str(error))
        except (
            OSError,
            ScoreCoordinationProbeError,
            ScoreCoordinationReleaseError,
        ) as error:
            for detail in failures:
                error.add_note(detail)
            raise
    if failures:
        raise OSError(" | ".join(failures))
    return verified


def record_evaluated_run(
    config: Config,
    inputs: BacktestInputs,
    score_files: Mapping[str, Path],
    *,
    election: str,
    undecided: tuple[UndecidedEntry, ...] = (),
) -> None:
    scores = tuple(
        RetainedScore(
            product, file.name, file.stem.rsplit("_", 1)[-1], _file_hash(file)
        )
        for product, file in sorted(score_files.items())
    )
    _write_record(config, SkipRecord(inputs, scores, election, undecided))


def record_election(
    config: Config,
    record: SkipRecord,
    election: str,
    undecided: tuple[UndecidedEntry, ...] = (),
) -> None:
    """Note that the retained scores have elected under ``election``."""
    _write_record(config, replace(record, election=election, undecided=undecided))


def _undecided_entries(raw: object) -> tuple[UndecidedEntry, ...]:
    """The record's undecided slices; rendered labels from older records are
    dropped, since what they said serves may no longer be true."""
    if not isinstance(raw, list):
        return ()
    entries: list[UndecidedEntry] = []
    for item in raw:
        match item:
            case [
                str() as dataset,
                str() as product,
                str() as variable,
                str() as bucket,
                str() as cause,
            ]:
                entries.append((dataset, product, variable, bucket, cause))
            case _:
                continue
    return tuple(entries)


def _write_record(config: Config, record: SkipRecord) -> None:
    path = skip_record_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _RECORD_VERSION,
        "recorded_at": datetime.now(UTC).isoformat(),
        "inputs": record.inputs,
        "score_files": [asdict(score) for score in record.scores],
        "election": record.election,
        "undecided": [list(entry) for entry in record.undecided],
    }
    atomic_write_text(json.dumps(payload, indent=2, sort_keys=True), path)


def retained_datasets(config: Config, record: SkipRecord) -> dict[str, set[str]] | None:
    """Products per dataset fingerprint stamped on the retained scores.

    Scores reused by a skip were evaluated on an earlier manifest than the one
    published now, so a re-election must ask for their own dataset. ``None``
    when a score does not carry one; call after ``verify_retained_scores``.
    A read error raises (``OSError`` or ``ValueError``): returning ``None``
    for it cleared the skip record before the file was classified, so a
    damaged one crashed the fresh run's promotion (2026-12-17 review).
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    directory = config.dataset.dir / "scores"
    datasets: dict[str, set[str]] = {}
    for score in record.scores:
        with pq.ParquetFile(directory / score.filename) as parquet:
            if "dataset_fingerprint" not in parquet.schema_arrow.names:
                return None
            first = next(
                parquet.iter_batches(batch_size=1, columns=["dataset_fingerprint"]),
                None,
            )
        rows = first.to_pylist() if first is not None else []
        dataset = rows[0].get("dataset_fingerprint") if rows else None
        if not isinstance(dataset, str) or not dataset:
            return None
        datasets.setdefault(dataset, set()).add(score.product)
    return datasets


def clear_record(config: Config) -> None:
    skip_record_path(config).unlink(missing_ok=True)
