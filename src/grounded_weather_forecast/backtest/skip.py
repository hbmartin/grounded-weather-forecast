"""Reuse completed live backtests when their scientific inputs and scores agree."""

import hashlib
import json
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

import polars as pl

from grounded_weather_forecast.backtest.minutely import (
    _PATH_MAX_LEAD_HOURS,
    MINUTELY_SCORE_VARIABLES,
)
from grounded_weather_forecast.backtest.score_receipt import read_receipt, receipt_path
from grounded_weather_forecast.backtest.score_storage import score_write_lock
from grounded_weather_forecast.backtest.scores import SCORES_SCHEMA
from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.dataset.matrix import matrix_path
from grounded_weather_forecast.dataset.truth import truth_minute_grid
from grounded_weather_forecast.storage import atomic_write_text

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
)

type BacktestInputs = dict[str, object]


@dataclass(frozen=True, slots=True)
class RetainedScore:
    product: str
    filename: str
    evaluation_id: str
    sha256: str | None


@dataclass(frozen=True, slots=True)
class SkipRecord:
    inputs: BacktestInputs | None
    scores: tuple[RetainedScore, ...]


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
    return pl.scan_parquet(path)


def _last_scoreable_minute(config: Config) -> datetime:
    minute = pl.read_parquet(config.dataset.dir / "truth_minute.parquet")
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
        return SkipRecord(raw["inputs"], scores)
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
        path = Path(entry)
        parts = path.stem.split("_")
        if len(parts) == 5:
            score = RetainedScore(parts[1], path.name, parts[-1], None)
            if _valid_reference(score):
                scores.append(score)
    return SkipRecord(None, tuple(scores)) if scores else None


def _valid_reference(score: RetainedScore) -> bool:
    if (
        score.product not in ("hourly", "daily", "minutely")
        or not isinstance(score.filename, str)
        or not isinstance(score.evaluation_id, str)
    ):
        return False
    return (
        Path(score.filename).name == score.filename
        and len(score.evaluation_id) == 16
        and all(ch in "0123456789abcdef" for ch in score.evaluation_id)
        and (
            score.sha256 is None
            or (
                isinstance(score.sha256, str)
                and len(score.sha256) == 64
                and all(ch in "0123456789abcdef" for ch in score.sha256)
            )
        )
        and score.filename
        in {
            f"scores_{score.product}_live_{window}_{score.evaluation_id}.parquet"
            for window in ("expanding", "rolling")
        }
    )


def _regular_signature(path: Path) -> tuple[int, ...] | None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _quarantine(path: Path, signature: tuple[int, ...]) -> None:
    with score_write_lock(path.parent):
        try:
            if _regular_signature(path) != signature:
                return
        except (FileNotFoundError,):  # noqa: B013 -- project exception style
            return
        quarantine = path.parent / "quarantine"
        quarantine.mkdir(exist_ok=True)
        directory = Path(mkdtemp(prefix="corrupt-", dir=quarantine))
        destination = path.replace(directory / path.name)
        receipt = receipt_path(path)
        if receipt.is_file():
            receipt.replace(directory / receipt.name)
        print(f"quarantined corrupt score file: {path.name} -> {destination}")


def _validate_score(path: Path, expected: RetainedScore, *, read_all: bool) -> bool:
    import pyarrow.parquet as pq  # noqa: PLC0415

    with pq.ParquetFile(path, page_checksum_verification=True) as parquet:
        has_schema = set(SCORES_SCHEMA) <= set(parquet.schema_arrow.names)
        if read_all:
            for _ in parquet.iter_batches():
                pass
        if not has_schema:
            return False
        columns = ["evaluation_id", "product", "source_kind"]
        first = next(parquet.iter_batches(batch_size=1, columns=columns), None)
        return first is not None and first.to_pylist() == [
            {
                "evaluation_id": expected.evaluation_id,
                "product": expected.product,
                "source_kind": "live",
            }
        ]


def _verify_score(directory: Path, score: RetainedScore) -> bool:
    from pyarrow import ArrowInvalid  # noqa: PLC0415

    path = directory / score.filename
    signature = None
    try:
        signature = _regular_signature(path)
        if signature is None:
            return False
        same_digest = score.sha256 is not None and _file_hash(path) == score.sha256
        try:
            valid = _validate_score(path, score, read_all=not same_digest)
        except (ArrowInvalid, OSError) as error:
            if isinstance(error, OSError) and (
                type(error) is not OSError
                or error.errno is not None
                or not any(
                    marker in str(error).lower() for marker in _PARQUET_DECODER_ERRORS
                )
            ):
                raise
            _quarantine(path, signature)
            return False
        if not valid or not same_digest:
            return False
        if score.product in {"hourly", "daily"}:
            receipt = read_receipt(path)
            if (
                receipt is None
                or receipt.product != score.product
                or receipt.evaluation_id != score.evaluation_id
            ):
                return False
        return _regular_signature(path) == signature
    except (FileNotFoundError,):  # noqa: B013 -- project exception style
        return False


def verify_retained_scores(config: Config, record: SkipRecord) -> bool:
    directory = config.dataset.dir / "scores"
    results = [_verify_score(directory, score) for score in record.scores]
    return all(results)


def record_evaluated_run(
    config: Config, inputs: BacktestInputs, score_files: Mapping[str, Path]
) -> None:
    path = skip_record_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = [
        RetainedScore(
            product, file.name, file.stem.rsplit("_", 1)[-1], _file_hash(file)
        )
        for product, file in sorted(score_files.items())
    ]
    payload = {
        "version": _RECORD_VERSION,
        "recorded_at": datetime.now(UTC).isoformat(),
        "inputs": inputs,
        "score_files": [asdict(score) for score in scores],
    }
    atomic_write_text(json.dumps(payload, indent=2, sort_keys=True), path)


def clear_record(config: Config) -> None:
    skip_record_path(config).unlink(missing_ok=True)
