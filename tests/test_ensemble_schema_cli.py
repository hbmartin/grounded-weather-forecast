"""Mixed-version ensemble archives must survive an older ingestion client."""

import io
import json
from datetime import UTC, datetime, timedelta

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


def test_ingest_cli_preserves_exceedance_written_by_newer_runtime(
    tmp_path, monkeypatch, capsys
):
    config = write_config(
        tmp_path,
        extra_toml='[ensembles]\nmodels = ["gefs"]\nvariables = ["precip_mm"]\n',
    )
    path = config.dataset.dir / "ensembles.parquet"
    path.parent.mkdir(parents=True)
    # A newer writer computed the fraction from members. The older CLI has
    # no exceedance contract and must not synthesize one from mean/spread.
    existing = legacy_frame().with_columns(pl.lit(0.5).alias("pexc"))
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
    assert saved["pexc"].to_list() == [0.5, None]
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
        args.extend(
            [
                "--provider",
                "open_meteo_ensemble",
                "--start",
                "2026-12-01",
                "--end",
                "2026-12-02",
            ]
        )
    else:
        monkeypatch.setattr(ensembles, "ingest_ensembles", lambda _config: fresh)
    assert main(args) == 1
    assert f"incompatible ensemble store schema at {store}" in capsys.readouterr().out
    assert store.read_bytes() == before
