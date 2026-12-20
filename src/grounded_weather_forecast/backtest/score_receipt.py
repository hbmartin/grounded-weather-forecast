"""Publication and truth provenance for live calibration scores."""

import hashlib
import io
import json
import math
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from grounded_weather_forecast.backtest.access import storage_operation
from grounded_weather_forecast.contracts import TruthSemantics, VariableSpec
from grounded_weather_forecast.dataset.matrix import truth_column_for
from grounded_weather_forecast.storage import (
    FileChangedError,
    atomic_write_text,
    file_signature,
    read_regular_bytes,
)

PUBLICATION_KEY = "grounded_score_publication_token"


@dataclass(frozen=True, slots=True)
class TruthPrefix:
    through: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ScoreReceipt:
    evaluation_id: str
    product: str
    published_at: datetime
    prefixes: Mapping[str, TruthPrefix]


def receipt_path(path: Path) -> Path:
    return path.with_suffix(".receipt.json")


def truth_prefix(
    truth: pl.DataFrame, *, daily: bool, column: str, through: str
) -> TruthPrefix | None:
    key = "date_local" if daily else "valid_hour"
    if not {key, column} <= set(truth.columns):
        return None
    try:
        cutoff = (
            date.fromisoformat(through) if daily else datetime.fromisoformat(through)
        )
    except (ValueError,):  # noqa: B013 -- project exception style
        return None
    if isinstance(cutoff, datetime) and cutoff.utcoffset() is None:
        return None
    prefix = truth.filter(pl.col(key) <= cutoff).select(key, column).sort(key)
    if prefix.is_empty() or prefix[key].n_unique() != prefix.height:
        return None
    digest = hashlib.sha256()
    for moment, value in prefix.iter_rows():
        numeric = float(value) if value is not None else math.nan
        label = float(numeric).hex() if math.isfinite(numeric) else "null"
        digest.update(f"{moment.isoformat()} {label}\n".encode())
    return TruthPrefix(through, digest.hexdigest())


def evaluation_truth_prefixes(
    matrix: pl.DataFrame,
    truth: pl.DataFrame,
    variables: Sequence[VariableSpec],
    semantics: Mapping[str, TruthSemantics],
    *,
    daily: bool,
) -> dict[str, TruthPrefix]:
    key = "forecast_date" if daily else "valid_time"
    columns = [
        column
        for variable in variables
        if (column := truth_column_for(variable, semantics[variable.name]))
        in matrix.columns
    ]
    if not columns:
        return {}
    ends = matrix.select(
        pl.col(key).filter(pl.col(column).is_finite()).max().alias(column)
        for column in columns
    )
    prefixes = {}
    for column, end in ends.row(0, named=True).items():
        if (
            end is not None
            and (
                prefix := truth_prefix(
                    truth, daily=daily, column=column, through=end.isoformat()
                )
            )
            is not None
        ):
            prefixes[column] = prefix
    return prefixes


def read_published_truth(
    directory: Path, product: str, *, strict_access: bool = False
) -> pl.DataFrame:
    """Unverified truth cannot certify a score file's dataset compatibility."""
    name = f"truth_{product}"
    manifest_path = directory / "manifest.json"
    truth_path = directory / f"{name}.parquet"
    try:
        with storage_operation(
            "read dataset manifest for score receipt", manifest_path
        ):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest["files"][name]["sha256_16"]
        with storage_operation("read truth for score receipt", truth_path):
            data = truth_path.read_bytes()
        if hashlib.sha256(data).hexdigest()[:16] == expected:
            return pl.read_parquet(io.BytesIO(data))
    except (PermissionError,) as error:  # noqa: B013 -- managed jobs report access loss
        if strict_access:
            raise error
    except (OSError, KeyError, TypeError, ValueError, pl.exceptions.PolarsError):
        pass
    return pl.DataFrame()


def write_receipt(
    path: Path,
    token: str,
    evaluation_id: str,
    product: str,
    prefixes: Mapping[str, TruthPrefix],
) -> None:
    payload = {
        "version": 1,
        "token": token,
        "evaluation_id": evaluation_id,
        "product": product,
        "published_at": datetime.now(UTC).isoformat(),
        "truth": {
            column: {"through": prefix.through, "sha256": prefix.sha256}
            for column, prefix in prefixes.items()
        },
    }
    atomic_write_text(json.dumps(payload, sort_keys=True), receipt_path(path))


def _read_receipt_bytes(receipt: Path) -> bytes:
    info = receipt.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"expected a regular score receipt at {receipt}")
    return read_regular_bytes(receipt, file_signature(info))


def read_receipt(
    path: Path,
    *,
    parquet_token: bytes | None = None,
    strict_io: bool = False,
    allow_minutely: bool = False,
) -> ScoreReceipt | None:
    """Read matching evidence, reusing an already verified token when supplied."""
    from pyarrow.parquet import read_metadata  # noqa: PLC0415

    try:
        receipt = receipt_path(path)
        try:
            payload = _read_receipt_bytes(receipt)
        except (FileChangedError,):  # noqa: B013 -- retry only the serving read
            if strict_io:
                return None
            payload = _read_receipt_bytes(receipt)
        raw = json.loads(payload.decode("utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != 1:
            return None
        token = raw["token"]
        if not isinstance(token, str) or not token:
            return None
        if parquet_token is None:
            parquet_token = (read_metadata(path).metadata or {}).get(
                PUBLICATION_KEY.encode()
            )
        if parquet_token != token.encode():
            return None
        when = datetime.fromisoformat(raw["published_at"])
        if when.utcoffset() is None:
            return None
        prefixes = _read_prefixes(raw["truth"])
        evaluation_id, product = raw["evaluation_id"], raw["product"]
        if (
            not isinstance(evaluation_id, str)
            or not evaluation_id
            or (
                product not in ("hourly", "daily")
                and not (allow_minutely and product == "minutely")
            )
        ):
            return None
        return ScoreReceipt(evaluation_id, product, when, prefixes)
    except (FileNotFoundError, FileChangedError, KeyError, TypeError, ValueError):
        return None
    except (OSError,):  # noqa: B013 -- project exception style
        if strict_io:
            raise
        return None


def _read_prefixes(raw: object) -> dict[str, TruthPrefix]:
    if not isinstance(raw, dict):
        raise ValueError("invalid truth prefix map")
    prefixes = {}
    for column, value in raw.items():
        if not isinstance(column, str):
            raise ValueError("invalid truth prefix")
        match value:
            case {"through": str(through), "sha256": str(digest)}:
                prefixes[column] = TruthPrefix(through, digest)
            case _:
                raise ValueError("invalid truth prefix")
    return prefixes
