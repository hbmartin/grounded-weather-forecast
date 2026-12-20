"""Offline B1 worker. Executed under -I with a private source tree and cwd."""

import base64
import hashlib
import inspect
import json
import random
import resource
import sqlite3
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

# ruff: noqa: PLC0415
ISSUE = datetime(2026, 2, 15, 12, 5, tzinfo=UTC)
EVALUATED = ISSUE - timedelta(minutes=4)
_STATION_DB_COLUMNS = (
    "outTemp",
    "outHumi",
    "windir",
    "avgwind",
    "gustspeed",
    "eventrain",
    "AbsPress",
)
_FORECAST_DB_SCHEMA = """
CREATE TABLE forecast_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    latitude REAL NOT NULL, longitude REAL NOT NULL,
    granularity TEXT NOT NULL DEFAULT '["hourly", "daily"]',
    language TEXT NOT NULL DEFAULT 'en',
    completed_at TEXT NOT NULL,
    total_latency_ms REAL NOT NULL DEFAULT 0,
    total_results INTEGER NOT NULL DEFAULT 0,
    succeeded INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE provider_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    fetched_at TEXT,
    fetched_at_unix INTEGER,
    run_cycle TEXT,
    latency_ms REAL NOT NULL DEFAULT 0
);
CREATE TABLE source_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_result_id INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL
);
CREATE TABLE hourly_points (
    source_forecast_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL DEFAULT '',
    timestamp_unix INTEGER NOT NULL,
    horizon_hours REAL,
    temperature REAL, humidity REAL, dew_point REAL,
    wind_speed REAL, wind_gust REAL, pressure_sea REAL,
    precipitation REAL, precipitation_probability REAL
);
CREATE TABLE daily_points (
    source_forecast_id INTEGER NOT NULL,
    forecast_date TEXT NOT NULL,
    temperature_max REAL, temperature_min REAL,
    precipitation_sum REAL, precipitation_probability_max REAL
);
CREATE TABLE minutely_points (
    source_forecast_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL DEFAULT '',
    timestamp_unix INTEGER NOT NULL,
    precipitation_intensity REAL, precipitation_probability REAL
);
"""


class Clock(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        if tz is None:
            return EVALUATED.replace(tzinfo=None)
        return EVALUATED.astimezone(tz)


def offline(event: str, _args: tuple[object, ...]) -> None:
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.sendmsg",
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.exec",
        "os.fork",
    }:
        raise RuntimeError(f"offline qualification blocked {event}")


def _make_station_db(path: Path, rows: list[tuple[str, dict[str, float]]]) -> Path:
    connection = sqlite3.connect(path)
    try:
        columns_sql = ", ".join(f'"{c}" REAL' for c in _STATION_DB_COLUMNS)
        connection.execute(
            "CREATE TABLE observations (ts TIMESTAMP DEFAULT "
            f"(STRFTIME('%Y-%m-%d %H:%M:%f', 'now')), {columns_sql})"
        )
        connection.execute(
            "CREATE UNIQUE INDEX idx_observations_ts ON observations(ts)"
        )
        for ts, values in rows:
            cols = ["ts", *values.keys()]
            placeholders = ", ".join("?" for _ in cols)
            connection.execute(
                f"INSERT INTO observations ({', '.join(cols)}) VALUES ({placeholders})",
                [ts, *values.values()],
            )
        connection.commit()
    finally:
        connection.close()
    return path


def _make_forecast_db(path: Path, runs: list[dict[str, Any]]) -> Path:
    connection = sqlite3.connect(path)
    try:
        connection.executescript(_FORECAST_DB_SCHEMA)
        for run_row in runs:
            run_cursor = connection.execute(
                "INSERT INTO forecast_runs (latitude, longitude, completed_at)"
                " VALUES (?, ?, ?)",
                (
                    run_row.get("latitude", 34.2768),
                    run_row.get("longitude", -117.1692),
                    run_row["completed_at"],
                ),
            )
            run_id = run_cursor.lastrowid
            for result in run_row.get("results", []):
                pr_cursor = connection.execute(
                    "INSERT INTO provider_results (run_id, provider, status,"
                    " fetched_at, fetched_at_unix, latency_ms)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        result["provider"],
                        result.get("status", "success"),
                        result.get("fetched_at"),
                        result.get("fetched_at_unix"),
                        result.get("latency_ms", 0),
                    ),
                )
                sf_cursor = connection.execute(
                    "INSERT INTO source_forecasts (provider_result_id, provider,"
                    " model) VALUES (?, ?, ?)",
                    (
                        pr_cursor.lastrowid,
                        result["provider"],
                        result.get("model", result["provider"]),
                    ),
                )
                sf_id = sf_cursor.lastrowid
                for valid_dt, fields in result.get("hourly", []):
                    columns = ["source_forecast_id", "timestamp_unix"]
                    values: list[object] = [sf_id, int(valid_dt.timestamp())]
                    for field, value in fields.items():
                        columns.append(field)
                        values.append(value)
                    connection.execute(
                        f"INSERT INTO hourly_points ({', '.join(columns)})"
                        f" VALUES ({', '.join('?' for _ in values)})",
                        values,
                    )
                for date_str, fields in result.get("daily", []):
                    columns = ["source_forecast_id", "forecast_date"]
                    values = [sf_id, date_str]
                    for field, value in fields.items():
                        columns.append(field)
                        values.append(value)
                    connection.execute(
                        f"INSERT INTO daily_points ({', '.join(columns)})"
                        f" VALUES ({', '.join('?' for _ in values)})",
                        values,
                    )
        connection.commit()
    finally:
        connection.close()
    return path


def _write_fixture_config(folder: Path) -> None:
    text = f"""
[station]
db_path = "{folder / "station.db"}"
timezone = "America/Los_Angeles"
latitude = 34.2768
longitude = -117.1692
elevation_m = 1400.0
immutable = true

[forecasts]
db_path = "{folder / "fx.sqlite"}"
sources = []

[dataset]
dir = "{folder / "data"}"
min_hour_coverage = 0.05
min_day_coverage = 0.05

[reports]
dir = "{folder / "reports"}"

[artifacts]
dir = "{folder / "artifacts"}"
[backtest]
initial_train_days = 5
step_days = 3
"""
    (folder / "config.toml").write_text(text, encoding="utf-8")


def fixtures() -> None:
    start = datetime(2026, 2, 1, tzinfo=UTC)
    hours = [start + timedelta(hours=i) for i in range(15 * 24)]
    _make_station_db(
        Path("station.db"),
        [
            (
                stamp.strftime("%Y-%m-%d %H:%M:%S"),
                {"outTemp": 50 + hour.hour, "outHumi": 50.0},
            )
            for hour in hours
            for offset in (-8, -4, -2, 0, 2, 4, 8)
            if start <= (stamp := hour + timedelta(minutes=offset)) <= EVALUATED
        ],
    )
    runs = []
    for day in range(15):
        issued = start + timedelta(days=day, hours=12)
        valid = [issued + timedelta(hours=i) for i in range(1, 37)]
        results = [
            {
                "provider": provider,
                "fetched_at": (issued - timedelta(minutes=20)).isoformat(),
                "hourly": [
                    (t, {"temperature": (18 + t.hour) * 5 / 9 + bias}) for t in valid
                ],
                "daily": [
                    (
                        (issued.date() + timedelta(days=1)).isoformat(),
                        {"temperature_max": 20.0 + bias},
                    )
                ],
            }
            for provider, bias in (("nws", 0.0), ("open_meteo", 4.0))
        ]
        runs.append({"completed_at": issued.isoformat(), "results": results})
    _make_forecast_db(Path("fx.sqlite"), runs)
    _write_fixture_config(Path())


def build() -> dict[str, int]:
    from grounded_weather_forecast import evaluation
    from grounded_weather_forecast.backtest import score_receipt, scores
    from grounded_weather_forecast.cli import main
    from grounded_weather_forecast.dataset import matrix
    from grounded_weather_forecast.serve import approvals

    # Only pin clocks that become part of the scientific records.
    with (
        patch.object(evaluation, "datetime", Clock),
        patch.object(matrix, "datetime", Clock),
        patch.object(scores, "uuid4", return_value=UUID(int=1)),
        patch.object(approvals, "datetime", Clock),
        patch.object(score_receipt, "datetime", Clock),
    ):
        result = {}
        for args in (
            ["build-dataset"],
            [
                "backtest",
                "--methods",
                "equal_weight,best_provider,climatology,damped_grounded_equal_weight,grounded_equal_weight",
                "--hourly-variables",
                "temp_c",
                "--products",
                "hourly",
            ],
        ):
            code = main(["--config", "config.toml", *args])
            if code:
                raise RuntimeError(f"{args[0]} returned {code}")
            result[args[0]] = code
        return result


def mock_delivery(document: Any, local: bytes) -> dict[str, Any]:
    """Exercise the real public archive reader against a deterministic publisher double."""
    from grounded_weather_forecast.config import PublicationArchiveConfig
    from grounded_weather_forecast.serve.publications import (
        archive_publisher_receipt,
        scan_publications,
    )
    from grounded_weather_forecast.shadow_artifacts import BINDING

    published = ISSUE + timedelta(minutes=2)
    common = {
        "issued_at": document.issued_at,
        "published_at": published.isoformat(),
        "publisher_version": "offline-v1",
    }
    payload = json.dumps(
        {
            **common,
            "schema_version": 2,
            "release_ids": document.release_ids,
            "status": document.status,
            "units": {"temp_f": "F"},
            "hourly": [
                {"valid_time": point.valid_time, "temp_f": round(value * 1.8 + 32, 1)}
                for point in document.hourly
                if (value := point.values.get("temp_c")) is not None
            ],
        },
        sort_keys=True,
        allow_nan=False,
    ).encode()
    config = PublicationArchiveConfig(Path("public").absolute(), "offline", "data")
    receipt = {
        **common,
        "schema_version": 1,
        "public_schema_version": 2,
        "commit_binding": BINDING,
        "remote": config.remote,
        "branch": config.branch,
        "commit": "a" * 40,
        "source_sha256": hashlib.sha256(local).hexdigest(),
        "forecast_sha256": hashlib.sha256(payload).hexdigest(),
        "forecast_base64": base64.b64encode(payload).decode("ascii"),
    }
    archive_publisher_receipt(config, receipt)
    scan = scan_publications(config, now=published)
    records = list(
        scan.publications(
            ISSUE, published, selected=[], rejected=[], rebuild_on_mismatch=False
        )
    )
    if (
        len(records) != 1
        or records[0].payload != payload
        or not records[0].document["hourly"]
    ):
        raise ValueError("missing public evidence")
    Path("public.json").write_bytes(records[0].payload)
    return receipt


def frame_schema(frame: Any) -> list[list[str]]:
    """Preserve column order and types before JSON coerces temporal values."""
    return [[name, repr(dtype)] for name, dtype in frame.schema.items()]


def physical_schema(path: Path) -> list[list[str]]:
    """Retain file types before a reader casts history or combines partitions."""
    import polars as pl

    return [[name, repr(dtype)] for name, dtype in pl.read_parquet_schema(path).items()]


def reissues() -> list[dict[str, Any]]:
    """Deliberate corrections and repeated content at the same issue instant."""
    from grounded_weather_forecast.serve.history import (
        append_history,
        load_history,
        read_station_history,
    )
    from grounded_weather_forecast.serve.schema import (
        SCHEMA_VERSION,
        Forecast,
        HourlyPoint,
    )

    path = Path("corrections/history.parquet")
    trace = []
    for build, temp in enumerate((10.0, 11.0, 10.0, 12.0), start=1):
        point = HourlyPoint(
            valid_time=(ISSUE + timedelta(hours=1)).isoformat(),
            lead_hours=1.0,
            lead_bucket="1-3h",
            values={"temp_c": temp},
            methods={"temp_c": "equal_weight"},
            quantiles={"temp_c": {"0.05": temp - 2, "0.95": temp + 2}},
        )
        doc = Forecast(
            schema_version=SCHEMA_VERSION,
            issued_at=ISSUE.isoformat(),
            latitude=34.0,
            longitude=-117.0,
            dataset_fingerprint="correction",
            sources=["nws"],
            observation_at=None,
            hourly=[point],
            daily=[],
            minutely=[],
        )
        added = append_history(doc, path, serving_build=f"build-{build}")
        stored = physical_schema(path)
        station = read_station_history(path)
        local = load_history(path)
        trace.append(
            {
                "added": added,
                "station": station.to_dicts(),
                "physical_schemas": {"local": stored},
                "schemas": {
                    "local": frame_schema(local),
                    "station": frame_schema(station),
                },
                "rows": local.height,
            }
        )
    return trace


def prediction_modes(path: Path) -> dict[str, Any]:
    """Prove the two fresh calls actually reach the predictor."""
    from grounded_weather_forecast.cli import main
    from grounded_weather_forecast.serve import predict
    from grounded_weather_forecast.serve.history import load_archived_forecast

    fresh = ISSUE + timedelta(minutes=1)
    if load_archived_forecast(path, fresh.isoformat()) is not None:
        raise ValueError("fresh issue already archived")
    before = path.read_bytes()
    outputs = {}
    for mode, issue, flags in (
        ("archived", ISSUE, []),
        ("no-history", fresh, ["--no-history"]),
        ("forced", fresh, ["--method", "equal_weight", "--no-history"]),
    ):
        out = Path(mode + ".json")
        with patch.object(
            predict, "hourly_product", wraps=predict.hourly_product
        ) as hourly:
            result = main(
                [
                    "--config",
                    "config.toml",
                    "predict",
                    "--now",
                    issue.isoformat(),
                    "--out",
                    str(out),
                    *flags,
                ]
            )
        if (
            result
            or before != path.read_bytes()
            or load_archived_forecast(path, fresh.isoformat()) is not None
        ):
            raise ValueError(f"prediction mode affected evidence: {mode}")
        raw = out.read_bytes()
        document = json.loads(raw)
        hourly_signature = inspect.signature(predict.hourly_product)
        outputs[mode] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "issued_at": document["issued_at"],
            "calls": [
                hourly_signature.bind(*call.args, **call.kwargs).arguments.get(
                    "force_method"
                )
                for call in hourly.call_args_list
            ],
            "methods": sorted(
                {
                    row["methods"]["temp_c"]
                    for row in document["hourly"]
                    if "temp_c" in row["methods"]
                }
            ),
        }
    return outputs


def replay() -> dict[str, Any]:
    import polars as pl

    from grounded_weather_forecast.config import load_config
    from grounded_weather_forecast.evaluation import (
        activate_served_document,
        serving_identity,
    )
    from grounded_weather_forecast.serve.assemble import forecast_document
    from grounded_weather_forecast.serve.attribution import (
        approved_slices,
        attribution_report,
        history_attribution,
        served_pins,
    )
    from grounded_weather_forecast.serve.history import (
        load_archived_forecast,
        load_history,
        read_station_history,
    )
    from grounded_weather_forecast.serve.publish import publish_document

    codes = build()
    config = load_config(Path("config.toml"))
    document = forecast_document(
        config, method="auto", semantics_flag="auto", now=ISSUE
    )
    output = Path("forecast.json")
    path = config.predict.history_path
    outcomes = []
    for candidate in (
        document,
        document,
        replace(document, status="degraded", status_reason="offline test"),
    ):
        outcome = publish_document(candidate, output, path, now=ISSUE)
        if outcome.history_error:
            raise ValueError(outcome.history_error)
        pointer = activate_served_document(
            config.artifacts_dir, outcome.served_document.release_ids, output
        )
        outcomes.append([outcome.action, outcome.history_rows])
    active = json.loads(pointer.read_bytes())
    if active["output_path"] != str(output.absolute()):
        raise ValueError("active pointer targets another document")
    active["output_path"] = str(output)
    raw = output.read_bytes()
    archived = load_archived_forecast(path, document.issued_at)
    if archived is None or archived.to_json().encode() != raw:
        raise ValueError("archive replay is incomplete")
    public = mock_delivery(document, raw)
    modes = prediction_modes(path)
    activate_served_document(config.artifacts_dir, document.release_ids, output)
    score_paths = sorted(Path("data/scores").glob("*_????????????????.parquet"))
    stored = {
        "local": physical_schema(path),
        "scores": {p.name: physical_schema(p) for p in score_paths},
    }
    scores = pl.read_parquet(score_paths)
    records = {
        str(p): json.loads(p.read_bytes())
        for p in sorted(Path("artifacts/releases").rglob("*.json"))
    }
    attribution = history_attribution(path, document, serving_identity())
    inventory = approved_slices(config)
    report = attribution_report(
        document,
        inventory.release_id,
        inventory.slices,
        attribution,
        approval_issues=inventory.issues,
        pins=served_pins(config),
    )
    score_receipts = [
        json.loads(p.read_bytes())
        for p in sorted(Path("data/scores").glob("*.receipt.json"))
    ]
    local = load_history(path)
    station = read_station_history(path)
    return {
        "physical_schemas": stored,
        "schemas": {
            "local": frame_schema(local),
            "station": frame_schema(station),
            "scores": frame_schema(scores),
        },
        "commands": codes,
        "modes": modes,
        "actions": outcomes,
        "receipt": public,
        "dataset": json.loads(Path("data/manifest.json").read_bytes()),
        "dataset_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("data").glob("*.parquet"))
            if p.name not in {"predict_history.parquet", "runs.parquet"}
        }
        | {
            "manifest.json": hashlib.sha256(
                Path("data/manifest.json").read_bytes()
            ).hexdigest()
        },
        "active": active,
        "scores": scores.to_dicts(),
        "approvals": records,
        "forecast": json.loads(raw),
        "local_sha256": hashlib.sha256(raw).hexdigest(),
        "build": serving_identity(),
        "attribution": asdict(report),
        "score_receipts": score_receipts,
        "corrections": reissues(),
        "local": local.to_dicts(),
        "station": station.to_dicts(),
    }


def verify_origins(source: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in {
            "grounded_weather_forecast",
            "omni_weather_forecast_apis",
        }:
            module_file = getattr(module, "__file__", None)
            if not isinstance(module_file, str) or not Path(
                module_file
            ).resolve().is_relative_to(source):
                raise RuntimeError(f"unexpected module origin: {name}")


def run() -> None:
    # Refuse a checkout or reused run directory even if called by hand.
    if sys.argv[1:] not in (["fixtures"], ["replay"]):
        raise SystemExit("Use scripts/qualify_baseline.py")
    allowed = {"src", "uv.lock", "source.tar", "fixtures.log"}
    if sys.argv[1] == "replay":
        allowed.update({"config.toml", "fx.sqlite", "station.db", "replay.log"})
    files = list(Path.cwd().iterdir())
    if (
        any(p.is_symlink() or p.name not in allowed for p in files)
        or not Path("source.tar").is_file()
        or not Path(f"{sys.argv[1]}.log").is_file()
    ):
        raise SystemExit("Expected an isolated qualification workspace")
    source = Path("src").resolve(strict=True)
    sys.path.insert(0, str(source))
    sys.addaudithook(offline)
    random.seed(0)
    if sys.argv[1] == "fixtures":
        fixtures()
        verify_origins(source)
        return
    import numpy as np
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    np.random.seed(0)  # noqa: NPY002 -- pin legacy numerical dependencies too
    facts = replay()
    verify_origins(source)
    Path("facts.json").write_text(
        json.dumps(facts, sort_keys=True, default=str, allow_nan=False),
        encoding="utf-8",
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path("peak_rss_bytes").write_text(
        str(peak if sys.platform == "darwin" else peak * 1024),
        encoding="utf-8",
    )


if __name__ == "__main__":
    run()
