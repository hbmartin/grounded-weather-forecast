"""Skip a scheduled backtest whose inputs have not changed since it last ran.

While the station is down, every daily rebuild still rotates the dataset
fingerprint (forecasts keep arriving), yet the live backtest re-scores exactly
the same truth: the November 2026 outage re-ran a 3.5 h backtest daily over
identical rows. The skip compares what decides the scores — the three truth
tables' content hashes from the dataset manifest, the code and config
identities, each product's source and feature signature, and the request — with
the record left by the last run that evaluated and promoted successfully. The
record is written only after such a run, so a pending or failed run is retried.

Opt-in (``backtest --skip-if-truth-unchanged``) and passed only by scheduled
maintenance, so a manual targeted run never suppresses the next full one.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from grounded_weather_forecast.config import Config, config_fingerprint
from grounded_weather_forecast.dataset.signatures import product_signatures
from grounded_weather_forecast.storage import atomic_write_text

SKIP_RECORD = "backtest_skip.json"
_TRUTH_FILES = ("truth_minute", "truth_hourly", "truth_daily")

type BacktestInputs = dict[str, object]


def skip_record_path(config: Config) -> Path:
    return config.artifacts_dir / SKIP_RECORD


def backtest_inputs(
    config: Config, request: Mapping[str, object], code_version: str
) -> BacktestInputs | None:
    """Everything that decides the scores, or ``None`` if it cannot be read."""
    try:
        manifest = json.loads(
            (config.dataset.dir / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return None
    truth: dict[str, str] = {}
    for name in _TRUTH_FILES:
        entry = files.get(name)
        digest = entry.get("sha256_16") if isinstance(entry, dict) else None
        if not isinstance(digest, str) or not digest:
            return None
        truth[name] = digest
    signatures = {
        product: [sorted(sources), list(features)]
        for product, (sources, features) in sorted(product_signatures(config).items())
    }
    return {
        "truth": truth,
        "code_version": code_version,
        "config_fingerprint": config_fingerprint(config),
        "signatures": signatures,
        "request": dict(request),
    }


def unchanged_since_last_run(config: Config, inputs: BacktestInputs) -> bool:
    """True when the last evaluated run saw these inputs and its scores remain."""
    try:
        record = json.loads(skip_record_path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get("inputs") != inputs:
        return False
    score_files = record.get("score_files")
    return (
        isinstance(score_files, list)
        and bool(score_files)
        and all(isinstance(path, str) and Path(path).exists() for path in score_files)
    )


def record_evaluated_run(
    config: Config, inputs: BacktestInputs, score_files: Sequence[Path]
) -> Path:
    path = skip_record_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recorded_at": datetime.now(tz=UTC).isoformat(),
        "inputs": inputs,
        "score_files": [str(score_file) for score_file in score_files],
    }
    atomic_write_text(json.dumps(payload, indent=2, sort_keys=True), path)
    return path


def clear_record(config: Config) -> None:
    """Forget the last run, so a pending or failed run cannot be skipped next."""
    skip_record_path(config).unlink(missing_ok=True)
