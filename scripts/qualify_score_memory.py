"""Compare managed fold publication with a materialized control in fresh workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    import polars as pl

    from grounded_weather_forecast.fold_catalog import ProductRun
    from grounded_weather_forecast.journal import Journal


_TRAIN_DAYS = 7
_STEP_DAYS = 3
_LEADS = 48
_VARIABLES = ("temp_c", "humidity_pct")
_METHODS = (
    "equal_weight",
    "best_provider",
    "persistence",
    "climatology",
    "grounded_equal_weight",
)
_CONFIG = f"""
[station]
db_path = "generated.db"
timezone = "UTC"
latitude = 40.0
longitude = -90.0
elevation_m = 100.0
[forecasts]
db_path = "generated.sqlite"
sources = ["alpha", "beta"]
[dataset]
dir = "data"
[backtest]
initial_train_days = {_TRAIN_DAYS}
rolling_window_days = {_TRAIN_DAYS}
step_days = {_STEP_DAYS}
"""


def _fixture(folds: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    import polars as pl  # noqa: PLC0415

    from grounded_weather_forecast.leads import hourly_bucket_expr  # noqa: PLC0415

    start = datetime(2025, 1, 1, tzinfo=UTC)
    end = start + timedelta(days=_TRAIN_DAYS + _STEP_DAYS * folds)
    issues = pl.datetime_range(start, end, "1h", eager=True)
    leads = pl.DataFrame({"lead_hours": range(1, _LEADS + 1)})
    frame = (
        pl.DataFrame({"issue_time": issues})
        .join(leads, how="cross")
        .with_columns(
            (pl.col("issue_time") + pl.duration(hours=pl.col("lead_hours"))).alias(
                "valid_time"
            ),
            pl.col("lead_hours").cast(pl.Float64),
            hourly_bucket_expr(pl.col("lead_hours")).alias("lead_bucket"),
            pl.lit("live").alias("source_kind"),
            pl.lit(0.25).alias("age__alpha"),
            pl.lit(0.75).alias("age__beta"),
        )
    )
    valid = pl.col("valid_time")
    frame = frame.with_columns(
        valid.dt.hour().alias("valid_hour_local"),
        valid.dt.month().alias("valid_month"),
    )
    for name, mean, scale in (("temp_c", 16, 7), ("humidity_pct", 60, -15)):
        truth = mean + scale * (valid.dt.hour() * 0.26).sin()
        observed = mean + scale * (pl.col("issue_time").dt.hour() * 0.26).sin()
        frame = frame.with_columns(
            truth.alias(f"t__{name}__inst"),
            observed.alias(f"obs__{name}"),
            (truth + pl.col("lead_hours") / 20).alias(f"fx__alpha__{name}"),
            (truth - pl.col("lead_hours") / 25).alias(f"fx__beta__{name}"),
        )
    truth_frame = frame.select(valid.alias("valid_hour"), pl.col("^t__.*$")).unique(
        "valid_hour"
    )
    return frame, truth_frame


def _verify(path: Path, expected: int) -> dict[str, Any]:
    """Check schema, ordered cases, and all score columns except per-run stamps."""
    import polars as pl  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    parquet = pq.ParquetFile(path)
    schema_digest = hashlib.sha256(
        str(parquet.schema_arrow.remove_metadata()).encode()
    ).hexdigest()
    cases = hashlib.sha256()
    scores = hashlib.sha256()
    count = 0
    for batch in parquet.iter_batches(batch_size=8192, use_threads=False):
        frame = pl.DataFrame(batch)
        count += frame.height
        cases.update(
            frame.select("variable", "method_id", "issue_time", "valid_time")
            .write_csv(include_header=False)
            .encode()
        )
        scores.update(
            frame.drop("evaluation_id", "evaluation_created_at")
            .write_csv(include_header=False)
            .encode()
        )
    if count != expected:
        raise ValueError(f"published {count} of {expected} cases")
    return {
        "rows": count,
        "schema_sha256": schema_digest,
        "case_sha256": cases.hexdigest(),
        "score_sha256": scores.hexdigest(),
    }


def _peak_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def _worker(
    root: Path, folds: int, *, materialized: bool, reuse: bool
) -> dict[str, Any]:
    import polars as pl  # noqa: PLC0415
    import pyarrow as pa  # noqa: PLC0415

    from grounded_weather_forecast import fold_catalog, lab_catalog  # noqa: PLC0415
    from grounded_weather_forecast.backtest.engine import (  # noqa: PLC0415
        BacktestRequest,
    )
    from grounded_weather_forecast.config import load_config  # noqa: PLC0415
    from grounded_weather_forecast.contracts import hourly_variable  # noqa: PLC0415
    from grounded_weather_forecast.journal import Journal  # noqa: PLC0415

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if pl.thread_pool_size() != 1:
        raise ValueError("expected a single Polars thread")
    config = load_config(Path("config.toml"))
    binding = root / "lab.json"
    if reuse:
        lab = Journal.bound(binding, "lab", "lab")
    else:
        root.mkdir()
        lab = Journal.create(root / "lab.sqlite", "lab", "generated")
        binding.write_text(json.dumps(lab.binding("lab")), encoding="utf-8")
        lab_catalog.dataset(
            lab, {"fingerprint": "unknown", "files": {"hourly_matrix": "generated"}}
        )
    frame, truth = _fixture(folds)
    request = BacktestRequest(
        tuple(hourly_variable(v) for v in _VARIABLES), _METHODS, window="rolling"
    )
    read = fold_catalog._read_product
    publish = fold_catalog.publish_product
    register = lab_catalog.Evaluation.register
    peaks: dict[str, int] = {}

    def measure_publication(*args: Any, **kwargs: Any) -> Any:
        peaks["pre_publication_peak_rss_bytes"] = _peak_bytes()
        return publish(*args, **kwargs)

    def measure_registration(*args: Any, **kwargs: Any) -> Any:
        peaks["pre_registration_peak_rss_bytes"] = _peak_bytes()
        return register(*args, **kwargs)

    def full(
        store: Journal, product: ProductRun, *, compact: bool = False
    ) -> Iterator[pl.DataFrame]:
        yield pl.concat(list(read(store, product, compact=compact)))

    control = (
        patch.object(fold_catalog, "_read_product", full)
        if materialized
        else nullcontext()
    )
    started = time.perf_counter()
    with (
        control,
        patch.object(fold_catalog, "publish_product", measure_publication),
        patch.object(lab_catalog.Evaluation, "register", measure_registration),
    ):
        result = fold_catalog.evaluate_product(lab, frame, request, config, truth=truth)
    elapsed = time.perf_counter() - started
    # Inspect the export only after recording the process high-water mark.
    peak = _peak_bytes()
    if result.reused != (folds if reuse else 0):
        raise ValueError(f"unexpected reused fold count {result.reused}")
    event = lab.get("evaluation/" + result.evaluation.evaluation_id)
    if event is None:
        raise ValueError("missing managed evaluation")
    obj = lab_catalog.Artifact(**event.data()["scores"]).local(lab)
    obj.verify()
    expected = folds * _STEP_DAYS * 24 * _LEADS * len(_VARIABLES) * len(_METHODS)
    return {
        "mode": "materialized" if materialized else "streamed",
        "reused": result.reused,
        **peaks,
        "peak_rss_bytes": peak,
        "seconds": elapsed,
        "parquet_bytes": obj.size,
        "matrix_rows": frame.height,
        "polars": pl.__version__,
        "pyarrow": pa.__version__,
        **_verify(Path(obj.path), expected),
    }


def qualify(folds: int, *, max_streamed_ratio: float | None = None) -> dict[str, Any]:
    """Use distinct generated catalogs and processes, with the same relative config."""
    threads = {
        **dict.fromkeys(
            (
                "POLARS_MAX_THREADS",
                "RAYON_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
        "TZ": "UTC",
    }
    trials: list[dict[str, Any]] = []
    with TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ, threads):
        Path("config.toml").write_text(_CONFIG, encoding="utf-8")
        for full in (False, True):
            root = Path(tmp).resolve() / ("control" if full else "managed")
            for reuse in (False, True):
                with ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn")
                ) as executor:
                    trial = executor.submit(
                        _worker, root, folds, materialized=full, reuse=reuse
                    ).result()
                trials.append(trial)
                if any(
                    trial[field] != trials[0][field]
                    for field in ("schema_sha256", "case_sha256", "score_sha256")
                ):
                    raise ValueError("managed and materialized publications disagree")
    streamed_reuse = next(t for t in trials if t["mode"] == "streamed" and t["reused"])
    control_reuse = next(
        t for t in trials if t["mode"] == "materialized" and t["reused"]
    )
    ratio = streamed_reuse["peak_rss_bytes"] / control_reuse["peak_rss_bytes"]
    if max_streamed_ratio is not None and ratio > max_streamed_ratio:
        raise ValueError(
            f"streamed reuse peak RSS ratio {ratio:.3f} exceeded limit {max_streamed_ratio:.3f}"
        )
    return {
        "folds": folds,
        "step_days": _STEP_DAYS,
        "leads": _LEADS,
        "variables": _VARIABLES,
        "methods": _METHODS,
        "streamed_to_materialized_reuse_ratio": round(ratio, 4),
        "trials": trials,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=30)
    parser.add_argument("--max-streamed-ratio", type=float)
    args = parser.parse_args()
    if args.folds < 1:
        parser.error("--folds must be positive")
    try:
        print(
            json.dumps(
                qualify(args.folds, max_streamed_ratio=args.max_streamed_ratio),
                indent=2,
            )
        )
    except (Exception,) as exc:  # noqa: B013 -- emit clean failure diagnostic
        print(
            f"Score memory experiment failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
