"""Mixed-version ensemble archives must survive an older ingestion client."""

import io
import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from conftest import write_config
from polars.testing import assert_frame_equal

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.dataset import ensembles
from grounded_weather_forecast.dataset.ensembles import (
    EnsembleError,
    append_ensembles,
    parse_ensemble,
)


def member_payload():
    return {
        "hourly": {
            "time": ["2026-12-03T15:00"],
            "precipitation": [0.0],
            "precipitation_member01": [0.5],
        }
    }


def legacy_frame():
    return parse_ensemble(
        member_payload(), "gefs", datetime(2026, 12, 1, tzinfo=UTC), ("precip_mm",)
    )


def backfill_args(tmp_path):
    return [
        "--config",
        str(tmp_path / "config.toml"),
        "backfill",
        "--provider",
        "open_meteo_ensemble",
        "--start",
        "2026-12-01",
        "--end",
        "2026-12-02",
    ]


def test_ingest_cli_preserves_statistics_written_by_newer_runtime(
    tmp_path, monkeypatch, capsys
):
    config = write_config(
        tmp_path,
        extra_toml='[ensembles]\nmodels = ["gefs"]\nvariables = ["precip_mm"]\n',
    )
    path = config.dataset.dir / "ensembles.parquet"
    path.parent.mkdir(parents=True)
    # A newer writer archived its own exceedance value and a statistic this
    # client has no contract for. Ingest must keep both on the old row, compute
    # pexc for the new row from its members (1 of 2 at or above 0.254 mm), and
    # leave the unknown statistic null rather than synthesize it.
    existing = legacy_frame().with_columns(
        pl.lit(0.25).alias("pexc"), pl.lit(0.125).alias("p05")
    )
    existing.write_parquet(path)
    requests = []

    def fetch(url, **_kwargs):
        requests.append(url)
        return io.BytesIO(json.dumps(member_payload()).encode())

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    assert main(["--config", str(tmp_path / "config.toml"), "ingest-ensembles"]) == 0
    saved = pl.read_parquet(path).sort("fetched_at")
    assert len(requests) == 1
    assert saved.height == 2
    assert_frame_equal(saved.head(1), existing)
    assert saved["pexc"].to_list() == [0.25, 0.5]
    assert saved["p05"].to_list() == [0.125, None]
    assert saved.schema["pexc"] == pl.Float64
    assert saved["n_members"].to_list() == [2, 2]
    assert "ensembles store: +1 new rows, 2 total" in capsys.readouterr().out


@pytest.mark.parametrize("extension_on_existing", [True, False])
def test_append_unions_additive_schema_without_losing_values_or_duplicates(
    tmp_path, extension_on_existing
):
    path = tmp_path / "ensembles.parquet"
    old = legacy_frame()
    fresh = old.with_columns(pl.col("fetched_at") + timedelta(days=1))
    if extension_on_existing:
        old = old.with_columns(pl.lit(0.5).alias("pexc"))
    else:
        fresh = fresh.with_columns(pl.lit(0.5).alias("pexc"))
    old.write_parquet(path)
    assert append_ensembles(path, fresh) == (1, 2)
    saved = pl.read_parquet(path)
    assert saved["pexc"].to_list() == (
        [0.5, None] if extension_on_existing else [None, 0.5]
    )
    assert append_ensembles(path, fresh) == (0, 2)
    assert_frame_equal(pl.read_parquet(path), saved)


def test_shared_column_type_conflict_does_not_rewrite_archive(tmp_path):
    path = tmp_path / "ensembles.parquet"
    old = legacy_frame()
    old.write_parquet(path)
    before = path.read_bytes()
    invalid = old.with_columns(pl.col("mean").cast(pl.String))
    with pytest.raises(
        EnsembleError, match="incompatible ensemble store schema"
    ) as error:
        append_ensembles(path, invalid)
    assert isinstance(error.value.__cause__, pl.exceptions.SchemaError)
    assert path.read_bytes() == before


@pytest.mark.parametrize("command", ["ingest-ensembles", "backfill"])
def test_cli_reports_shared_column_type_conflict(
    tmp_path, monkeypatch, capsys, command
):
    config = write_config(tmp_path)
    store = ensembles.ensembles_path(config)
    store.parent.mkdir(parents=True)
    fresh = legacy_frame()
    fresh.with_columns(pl.col("mean").cast(pl.String)).write_parquet(store)
    before = store.read_bytes()
    args = ["--config", str(tmp_path / "config.toml"), command]
    if command == "backfill":
        monkeypatch.setattr(ensembles, "backfill_ensembles", lambda *_a, **_kw: fresh)
        args = backfill_args(tmp_path)
    else:
        polled = ensembles.EnsembleIngest(hourly=fresh, daily=daily_frame().clear())
        monkeypatch.setattr(ensembles, "ingest_ensembles", lambda _config: polled)
    assert main(args) == 1
    assert f"incompatible ensemble store schema at {store}" in capsys.readouterr().out
    assert store.read_bytes() == before


def daily_frame():
    return pl.DataFrame(
        {
            "model": ["gefs"],
            "fetched_at": [datetime(2026, 12, 1, tzinfo=UTC)],
            "forecast_date": [date(2026, 12, 2)],
            "variable": ["precip_sum_mm"],
            "mean": [1.0],
            "pexc": [0.5],
            "n_members": [2],
        },
        schema_overrides={"n_members": pl.Int32},
    )


@pytest.mark.parametrize(
    ("field", "wrong_type"), [("model", pl.Int64), ("fetched_at", pl.String)]
)
@pytest.mark.parametrize("change_during_fetch", [False, True])
def test_backfill_reports_store_path_for_pretrim_type_conflict(
    tmp_path, monkeypatch, capsys, field, wrong_type, change_during_fetch
):
    config = write_config(tmp_path)
    store = ensembles.ensembles_path(config)
    store.parent.mkdir(parents=True)
    fresh = legacy_frame()
    incompatible = fresh.with_columns(pl.lit(7).cast(wrong_type).alias(field))
    (fresh if change_during_fetch else incompatible).write_parquet(store)
    fetches = []

    def download(*_args, **_kwargs):
        fetches.append(1)
        if change_during_fetch:
            incompatible.write_parquet(store)
        return fresh

    monkeypatch.setattr(ensembles, "backfill_ensembles", download)
    assert main(backfill_args(tmp_path)) == 1
    assert len(fetches) == int(change_during_fetch)
    assert (
        f"incompatible ensemble store schema at {store}: {field}"
        in capsys.readouterr().out
    )
    assert_frame_equal(pl.read_parquet(store), incompatible)


def test_backfill_preflight_allows_additive_columns(tmp_path, monkeypatch):
    config = write_config(tmp_path)
    store = ensembles.ensembles_path(config)
    store.parent.mkdir(parents=True)
    existing = legacy_frame()
    existing.drop("pexc").with_columns(pl.lit(0.125).alias("p05")).write_parquet(store)
    fresh = existing.with_columns(
        pl.col("fetched_at") - timedelta(days=1),
        pl.lit(None, dtype=pl.Int32).alias("n_members"),
    )
    monkeypatch.setattr(ensembles, "backfill_ensembles", lambda *_a, **_kw: fresh)
    assert main(backfill_args(tmp_path)) == 0
    saved = pl.read_parquet(store).sort("fetched_at")
    assert saved["p05"].to_list() == [None, 0.125]
    assert saved["pexc"].is_null().all()


@pytest.mark.parametrize("existing", [False, True])
def test_backfill_treats_bracketed_store_path_as_literal(
    tmp_path, monkeypatch, existing
):
    config = write_config(tmp_path)
    path = tmp_path / "config.toml"
    bracketed = tmp_path / "data[1]"
    path.write_text(path.read_text().replace(str(config.dataset.dir), str(bracketed)))
    store = bracketed / "ensembles.parquet"
    decoy = tmp_path / "data1" / store.name
    decoy.parent.mkdir()
    pl.DataFrame({"model": [123]}).write_parquet(decoy)
    before = decoy.read_bytes()
    fresh = legacy_frame().with_columns(pl.lit(None, dtype=pl.Int32).alias("n_members"))
    if existing:
        store.parent.mkdir()
        old = fresh.with_columns(pl.col("fetched_at") - timedelta(days=1))
        old.write_parquet(store)
    monkeypatch.setattr(ensembles, "backfill_ensembles", lambda *_a, **_kw: fresh)
    assert main(backfill_args(tmp_path)) == 0
    assert pl.read_parquet(store, glob=False)["model"].to_list() == ["gefs"] * (
        1 + existing
    )
    assert decoy.read_bytes() == before


@pytest.mark.parametrize("command", ["ingest-ensembles", "backfill"])
def test_ensemble_cli_handles_truncated_response(
    tmp_path, capsys, truncated_http_response, command
):
    config = write_config(tmp_path)
    store = ensembles.ensembles_path(config)
    store.parent.mkdir(parents=True)
    legacy_frame().write_parquet(store)
    before = store.read_bytes()
    args = (
        backfill_args(tmp_path)
        if command == "backfill"
        else ["--config", str(tmp_path / "config.toml"), command]
    )
    assert main([*args, "--models", "gefs"]) == 1
    assert len(truncated_http_response) == 1
    assert "failed: HTTP response failed: IncompleteRead" in capsys.readouterr().out
    assert store.read_bytes() == before
    assert not ensembles.ensembles_daily_path(config).exists()


def test_ingest_cli_reports_daily_store_type_conflict(tmp_path, monkeypatch, capsys):
    config = write_config(tmp_path)
    daily_store = ensembles.ensembles_daily_path(config)
    daily_store.parent.mkdir(parents=True)
    daily = daily_frame()
    daily.with_columns(pl.col("mean").cast(pl.String)).write_parquet(daily_store)
    before = daily_store.read_bytes()
    polled = ensembles.EnsembleIngest(hourly=legacy_frame(), daily=daily)
    monkeypatch.setattr(ensembles, "ingest_ensembles", lambda _config: polled)
    assert main(["--config", str(tmp_path / "config.toml"), "ingest-ensembles"]) == 1
    output = capsys.readouterr().out
    assert f"incompatible ensemble store schema at {daily_store}" in output
    assert daily_store.read_bytes() == before
