import json
import os
import weakref
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from conftest import (
    make_forecast_db,
    make_station_db,
    synthetic_hourly_matrix,
    write_config,
)

from grounded_weather_forecast.dashboard import context
from grounded_weather_forecast.dashboard.context import collect_context
from grounded_weather_forecast.dashboard.derive import Derived, derive
from grounded_weather_forecast.dashboard.writer import write_dashboard
from grounded_weather_forecast.dashboard.zones import serving
from grounded_weather_forecast.dashboard.zones.liveness import _observation_lag
from grounded_weather_forecast.dataset.matrix import matrix_path
from grounded_weather_forecast.reports import verification as verification_module
from grounded_weather_forecast.reports.approval_report import approval_report
from grounded_weather_forecast.serve.approvals import read_approval_snapshot
from grounded_weather_forecast.serve.history import append_history, load_history
from grounded_weather_forecast.serve.schema import DailyPoint, Forecast, HourlyPoint

NOW = datetime(2026, 7, 18, 12, 0, tzinfo=UTC)


def test_score_archive_does_not_keep_decoded_frames_resident(tmp_path, monkeypatch):
    config = write_config(tmp_path)
    directory = config.dataset.dir / "scores"
    directory.mkdir(parents=True)
    for name in ("scores_old.parquet", "scores_new.parquet"):
        (directory / name).touch()
    decoded = []

    def load(path, **kwargs):
        frame = pl.DataFrame({"source_kind": ["live"], "path": [path.name]})
        decoded.append(weakref.ref(frame))
        return frame

    monkeypatch.setattr(context, "load_scores", load)
    frames, unreadable = context._score_summaries(config, [])

    assert len(frames) == 2
    assert unreadable == ()
    assert all(reference() is None for reference in decoded)
    assert frames["scores_new"].source_kinds == frozenset({"live"})


def test_bare_config_collects_all_absent_without_raising(tmp_path):
    ctx = collect_context(write_config(tmp_path), now=NOW)
    assert ctx.manifest is None
    assert ctx.truth_minute is None
    assert ctx.truth_hourly is None
    assert ctx.hourly_matrix is None
    assert ctx.score_summaries == {}
    assert ctx.history is None
    assert ctx.latest_forecast is None
    assert ctx.releases == ()
    assert ctx.alignment is None
    assert ctx.drift is None
    assert ctx.observability_states == ()
    assert ctx.observability_history.is_empty()
    assert ctx.runs.is_empty()


@pytest.mark.parametrize(
    ("minutes_since_start", "lag", "status"),
    [(-10, "35 min", "amber"), (20, "5 min", "ok")],
)
def test_dashboard_freshness_uses_its_own_clock_with_a_report_snapshot(
    tmp_path, monkeypatch, minutes_since_start, lag, status
):
    config = write_config(tmp_path)
    config.dataset.dir.mkdir()
    observed = NOW + timedelta(minutes=minutes_since_start)
    finished = NOW + timedelta(minutes=25)
    pl.DataFrame({"ts": [observed]}).write_parquet(
        config.dataset.dir / "truth_minute.parquet"
    )
    snapshot = read_approval_snapshot(
        config.artifacts_dir / "releases", as_of=NOW, mode="current"
    )
    approvals = approval_report(config, snapshot)

    class DashboardClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return finished.astimezone(tz)

    def unexpected_snapshot(*args, **kwargs):
        pytest.fail("dashboard must reuse the report's approval snapshot")

    monkeypatch.setattr(context, "datetime", DashboardClock)
    monkeypatch.setattr(context, "read_approval_snapshot", unexpected_snapshot)
    ctx = collect_context(config, approvals=approvals)
    panel = _observation_lag(ctx)
    assert snapshot.cutoff == NOW
    assert ctx.now == finished
    assert (panel.stats[1].value, panel.status) == (lag, status)
    assert (
        finished.isoformat() in write_dashboard(config, approvals=approvals).read_text()
    )
    assert collect_context(config, now=NOW, approvals=approvals).now == NOW


def test_corrupted_manifest_loads_as_none(tmp_path):
    config = write_config(tmp_path)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)
    (config.dataset.dir / "manifest.json").write_text("{not json", encoding="utf-8")
    assert collect_context(config, now=NOW).manifest is None


def test_populated_context_loads_matrix_and_manifest(tmp_path):
    config = write_config(tmp_path)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)
    matrix = synthetic_hourly_matrix(days=5)
    matrix.write_parquet(matrix_path(config.dataset.dir, "hourly", "live"))
    (config.dataset.dir / "manifest.json").write_text(
        json.dumps({"fingerprint": "abc", "sources": ["alpha", "beta"]}),
        encoding="utf-8",
    )
    ctx = collect_context(config, now=NOW)
    assert ctx.hourly_matrix is not None
    assert ctx.hourly_matrix.height == matrix.height
    assert ctx.manifest is not None
    assert ctx.manifest["fingerprint"] == "abc"


@pytest.mark.parametrize("with_decoy", [False, True])
def test_dashboard_reads_literal_matrix_path(tmp_path, with_decoy):
    config = write_config(tmp_path)
    literal = tmp_path / "data[1]"
    config = replace(config, dataset=replace(config.dataset, dir=literal))
    matrix = synthetic_hourly_matrix(days=2)
    literal.mkdir()
    matrix.write_parquet(matrix_path(literal, "hourly", "live"))
    if with_decoy:
        decoy = tmp_path / "data1"
        decoy.mkdir()
        matrix.head(1).write_parquet(matrix_path(decoy, "hourly", "live"))

    ctx = collect_context(config, now=NOW)
    assert ctx.hourly_matrix.equals(matrix)
    assert "dataset/hourly_matrix_live.parquet" not in ctx.unreadable_artifacts


def test_context_reads_actual_archive_location(tmp_path):
    config = write_config(tmp_path)
    make_forecast_db(
        config.forecasts.db_path,
        [
            {
                "completed_at": NOW.isoformat(),
                "latitude": 35.0,
                "longitude": -118.0,
                "results": [],
            }
        ],
    )

    assert collect_context(config, now=NOW).archive_location == (35.0, -118.0)


def test_qc_distinguishes_recovered_flatline_from_active_state(tmp_path):
    config = write_config(
        tmp_path,
        extra_toml="\n[qc.flatline_minutes]\ntemp = 2\n",
    )
    make_station_db(
        config.station.db_path,
        [
            ("2026-07-18 04:00:00", {"outTemp": 70.0}),
            ("2026-07-18 04:01:00", {"outTemp": 70.0}),
            ("2026-07-18 04:02:00", {"outTemp": 70.0}),
            ("2026-07-18 04:03:00", {"outTemp": 71.0}),
        ],
    )

    qc = collect_context(config, now=NOW).qc

    assert qc is not None
    temp = qc.filter(pl.col("channel") == "temp").row(0, named=True)
    assert temp["flatline"] > 0
    assert temp["active_flatline"] is False


def test_a_corrupt_artifact_is_distinguishable_from_a_missing_one(tmp_path):
    """Absence is a young archive; a corrupt file is a fault. Not the same."""
    from grounded_weather_forecast.dashboard.context import collect_context
    from grounded_weather_forecast.dataset.matrix import DatasetPaths

    config = write_config(tmp_path)
    paths = DatasetPaths.in_dir(config.dataset.dir)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)

    missing = collect_context(config, now=NOW)
    assert missing.truth_hourly is None
    assert missing.unreadable_artifacts == ()

    paths.truth_hourly.write_bytes(b"not a parquet file")
    corrupt = collect_context(config, now=NOW)
    assert corrupt.truth_hourly is None, "still unusable"
    assert f"dataset/{paths.truth_hourly.name}" in corrupt.unreadable_artifacts


def test_invalid_utf8_json_is_reported_without_aborting(tmp_path):
    config = write_config(tmp_path)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)
    (config.dataset.dir / "manifest.json").write_bytes(b"\xff")

    context = collect_context(config, now=NOW)

    assert context.manifest is None
    assert "dataset/manifest.json" in context.unreadable_artifacts


def test_every_swallowed_artifact_failure_is_reported(tmp_path):
    from grounded_weather_forecast.artifacts import ArtifactStore

    config = write_config(tmp_path)
    config.dataset.dir.mkdir(parents=True, exist_ok=True)

    served = config.predict.history_path.parent / "served_forecasts"
    served.mkdir(parents=True)
    (served / "2026-07-18T12-00-00+00-00.json").write_bytes(b"{broken")

    releases = config.artifacts_dir / "releases"
    releases.mkdir(parents=True)
    (releases / "broken.json").write_bytes(b"{broken")

    scores = config.dataset.dir / "scores"
    scores.mkdir(parents=True)
    (scores / "scores_hourly_live_broken.parquet").write_bytes(b"broken")
    (scores / "scores_hourly_synthetic_broken.parquet").write_bytes(b"broken")

    (config.dataset.dir / "runs.parquet").write_bytes(b"broken")
    observability = config.artifacts_dir / "observability"
    store = ArtifactStore(observability)
    slot = store.save(
        fingerprint="fp",
        method_id="gbm",
        product="hourly",
        variable="temp_c",
        state={},
    )
    (slot / "state.json").write_bytes(b"{broken")
    (observability / "history.parquet").write_bytes(b"broken")

    context = collect_context(config, now=NOW)

    failures = set(context.unreadable_artifacts)
    assert "predict/served_forecasts/2026-07-18T12-00-00+00-00.json" in failures
    assert "artifacts/releases/broken.json" in failures
    assert "dataset/scores/scores_hourly_live_broken.parquet" in failures
    assert "dataset/scores/scores_hourly_synthetic_broken.parquet" in failures
    assert "dataset/runs.parquet" in failures
    assert "artifacts/observability/history.parquet" in failures
    assert any(
        failure.startswith("artifacts/observability/fp/gbm/hourly.temp_c")
        for failure in failures
    )


class TestEvidenceHistory:
    def test_bare_config_has_all_five_empty_ledgers(self, tmp_path):
        from grounded_weather_forecast.reports.evidence import LEDGERS

        ctx = collect_context(write_config(tmp_path))
        assert set(ctx.evidence_history) == set(LEDGERS)
        for name, spec in LEDGERS.items():
            frame = ctx.evidence_history[name]
            assert frame.is_empty()
            assert frame.schema == spec.schema

    def test_corrupt_ledger_is_labeled_unreadable(self, tmp_path):
        config = write_config(tmp_path)
        history = config.artifacts_dir / "history"
        history.mkdir(parents=True)
        (history / "quality.parquet").write_text("not parquet")
        ctx = collect_context(config)
        assert "artifacts/history/quality.parquet" in ctx.unreadable_artifacts
        assert ctx.evidence_history["quality"].is_empty()

    def test_seeded_ledger_loads(self, tmp_path):
        from datetime import UTC, datetime

        from grounded_weather_forecast.reports.evidence import (
            VERDICTS_LEDGER,
            append_ledger,
            ledger_path,
        )

        config = write_config(tmp_path)
        frame = pl.DataFrame(
            [
                {
                    "recorded_at": datetime(2026, 8, 6, tzinfo=UTC),
                    "evaluation_id": "eval1",
                    "product": "hourly",
                    "source_kind": "live",
                    "name": "gate_agree_rate",
                    "value": 1.0,
                    "code_version": "code1",
                    "config_fingerprint": "cfg1",
                    "dataset_fingerprint": "ds1",
                }
            ],
            schema_overrides=dict(VERDICTS_LEDGER.schema),
        ).select(VERDICTS_LEDGER.schema.names())
        append_ledger(frame, ledger_path(config, VERDICTS_LEDGER), VERDICTS_LEDGER)
        ctx = collect_context(config)
        assert ctx.evidence_history["verdicts"].height == 1


def _served(temp_c: float) -> Forecast:
    issued = (NOW - timedelta(hours=1)).isoformat()
    return Forecast(
        schema_version=1,
        issued_at=issued,
        latitude=34.28,
        longitude=-117.17,
        dataset_fingerprint="abc123",
        sources=["nws"],
        observation_at=issued,
        minutely=[],
        hourly=[
            HourlyPoint(
                valid_time=NOW.isoformat(),
                lead_hours=1.0,
                lead_bucket="1-3h",
                values={"temp_c": temp_c},
                methods={"temp_c": "emos"},
                selection_reasons={"temp_c": "winner: emos"},
            )
        ],
        daily=[
            DailyPoint(
                date_local="2026-07-19",
                lead_days=1,
                values={"temp_max_c": 30.0},
                methods={"temp_max_c": "equal_weight"},
                selection_reasons={"temp_max_c": "degraded fallback: no evidence"},
            )
        ],
        timezone="UTC",
    )


def test_revisions_do_not_repeat_unchanged_rows_in_the_degraded_share(tmp_path):
    """Revisions are appended whole, so a second hourly version repeated the
    unchanged degraded daily row and the panel read 50%, red, for a 33%,
    amber issue (2026-12-17 review). The loader counts each row once."""
    config = write_config(tmp_path)
    append_history(_served(20.0), config.predict.history_path)
    append_history(_served(21.0), config.predict.history_path)
    assert load_history(config.predict.history_path).height == 4
    ctx = collect_context(config, now=NOW)
    assert ctx.history is not None
    assert ctx.history.height == 3
    panel = next(p for p in serving.build(ctx, Derived()).panels if p.panel_id == "f2")
    shares = {stat.label: stat.value for stat in panel.stats}
    assert shares["degraded share (last 1d)"] == "33%"
    assert panel.status == "amber"


def test_verification_scores_the_history_the_context_read(tmp_path, monkeypatch):
    """Verification reread and collapsed the history the context already
    held, doubling the work, and could score a different snapshot from the
    other panels (2026-12-17 review)."""
    config = write_config(tmp_path)
    append_history(_served(20.0), config.predict.history_path)
    ctx = collect_context(config, now=NOW)
    ctx = replace(
        ctx,
        truth_hourly=pl.DataFrame(
            {"valid_hour": [NOW], "t__temp_c": [20.5]},
            schema={"valid_hour": pl.Datetime("us", "UTC"), "t__temp_c": pl.Float64},
        ),
    )
    reads = []
    monkeypatch.setattr(
        verification_module, "load_history", lambda path: reads.append(path)
    )
    derive(ctx)
    assert reads == []


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs POSIX permissions enforced for this user",
)
def test_an_unreadable_archive_directory_is_named(tmp_path):
    """``Path.glob`` swallowed the listing error, so an unreadable
    served_forecasts directory left the forecast panel empty without naming
    it (2026-12-17 review)."""
    config = write_config(tmp_path)
    served = config.predict.history_path.parent / "served_forecasts"
    served.mkdir(parents=True)
    (served / "2026-07-18T11-00-00+00-00.json").write_text(_served(20.0).to_json())
    served.chmod(0)
    try:
        ctx = collect_context(config, now=NOW)
    finally:
        served.chmod(0o755)
    assert ctx.latest_forecast is None
    assert "predict/served_forecasts" in ctx.unreadable_artifacts
