"""Dashboard derivations that read more than one score summary."""

from datetime import UTC, datetime

import polars as pl
from conftest import write_config

from grounded_weather_forecast.dashboard import derive as derive_module
from grounded_weather_forecast.dashboard.context import DashboardContext
from grounded_weather_forecast.dashboard.score_summary import ScoreSummary

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)


def board(product: str, variable: str, bucket: str, loss: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "product": [product],
            "variable": [variable],
            "lead_bucket": [bucket],
            "method_id": ["equal_weight"],
            "n": [100],
            "mae": [loss],
            "loss": [loss],
        }
    )


def release(release_id: str, **selections: tuple[str, float]) -> dict[str, object]:
    """A release record: slice key -> (method, promised loss)."""
    return {
        "release_id": release_id,
        "selections": {
            key.replace("__", "."): {
                "method_id": method,
                "mae": loss,
                "loss": loss,
                "truth_semantics": "inst",
            }
            for key, (method, loss) in selections.items()
        },
    }


def verified(ctx_releases, live, monkeypatch, tmp_path, boards):
    monkeypatch.setattr(derive_module, "verify_history", lambda *_a, **_k: live)
    ctx = DashboardContext(
        config=write_config(tmp_path),
        now=NOW,
        history=pl.DataFrame({"issued_at": [NOW]}),
        truth_hourly=pl.DataFrame({"timestamp": [NOW]}),
        score_summaries={
            stem: ScoreSummary(frozenset({"live"}), frozenset(), board=frame)
            for stem, frame in boards.items()
        },
        releases=ctx_releases,
    )
    return derive_module.derive(ctx).verification


def live_rows(*rows: tuple[str, str, str, str, str]) -> pl.DataFrame:
    """Rows of (product, variable, bucket, method, release)."""
    return pl.DataFrame(
        [
            {
                "product": product,
                "variable": variable,
                "truth_semantics": "inst",
                "lead_bucket": bucket,
                "method_id": method,
                "release_id": release_id,
                "n": 30,
                "live_mae": 0.3,
                "live_rmse": 0.4,
            }
            for product, variable, bucket, method, release_id in rows
        ]
    )


def test_each_cohort_is_compared_to_its_own_release(tmp_path, monkeypatch):
    """Every product's cohorts get their promise, from the release that served
    them rather than from whichever boards are on disk."""
    live = live_rows(
        ("hourly", "pop", "1-3h", "equal_weight", "r1"),
        ("daily", "temp_max_c", "D1", "equal_weight", "r1"),
        ("hourly", "pop", "1-3h", "equal_weight", "r2"),
        ("hourly", "pop", "1-3h", "gbm", "r1"),  # served, not approved
    )
    releases = (
        release(
            "r1",
            **{
                "hourly__pop__1-3h": ("equal_weight", 0.1),
                "daily__temp_max_c__D1": ("equal_weight", 1.0),
            },
        ),
        release("r2", **{"hourly__pop__1-3h": ("equal_weight", 0.12)}),
    )
    verification = verified(releases, live, monkeypatch, tmp_path, {})
    promised = {
        (row["product"], row["method_id"], row["release_id"]): row["backtest_loss"]
        for row in verification.iter_rows(named=True)
    }
    assert promised == {
        ("hourly", "equal_weight", "r1"): 0.1,
        ("daily", "equal_weight", "r1"): 1.0,
        ("hourly", "equal_weight", "r2"): 0.12,
        ("hourly", "gbm", "r1"): None,
    }


def test_an_archived_board_does_not_move_the_promise(tmp_path, monkeypatch):
    """32 archived live boards were n-weighted into every promise
    (2026-12-17 review)."""
    live = live_rows(("hourly", "pop", "1-3h", "equal_weight", "r1"))
    releases = (release("r1", **{"hourly__pop__1-3h": ("equal_weight", 0.1)}),)
    boards = {
        "scores_hourly_live": board("hourly", "pop", "1-3h", 0.1),
        "scores_hourly_live_archived": board("hourly", "pop", "1-3h", 0.30),
    }
    verification = verified(releases, live, monkeypatch, tmp_path, boards)
    assert verification["backtest_loss"].to_list() == [0.1]


def test_a_legacy_release_promises_only_its_own_truth_target(tmp_path, monkeypatch):
    """A legacy release records the truth target only in its evaluation
    context; the join took the missing per-selection field as a wildcard and
    gave a mean promise to an inst cohort (2026-12-17 review)."""
    legacy = release("r1", **{"hourly__pop__1-3h": ("equal_weight", 0.1)})
    selected = legacy["selections"]["hourly.pop.1-3h"]
    del selected["truth_semantics"]
    selected["evaluation_id"] = "e1"
    legacy["evaluation_contexts"] = [
        {"evaluation_id": "e1", "semantics": {"pop": "mean"}}
    ]
    live = live_rows(("hourly", "pop", "1-3h", "equal_weight", "r1"))
    as_mean = live.with_columns(pl.lit("mean").alias("truth_semantics"))
    assert verified((legacy,), live, monkeypatch, tmp_path, {})[
        "backtest_loss"
    ].to_list() == [None]
    assert verified((legacy,), as_mean, monkeypatch, tmp_path, {})[
        "backtest_loss"
    ].to_list() == [0.1]


def test_the_gate_alert_reads_station_truth(tmp_path, monkeypatch):
    """The alert judged the dataset's saved truth while promotion rebuilt it
    from the station: 10 failures against 13 on one cutoff (2026-12-17
    review)."""
    from grounded_weather_forecast.reports import approval_report  # noqa: PLC0415
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    seen = []

    def evidence(_config, _now, *, truth=None):
        seen.append(truth)
        return selection.LiveEvidence(pl.DataFrame(), pl.DataFrame())

    monkeypatch.setattr(approval_report, "live_evidence", evidence)
    saved = pl.DataFrame({"timestamp": [NOW]})
    ctx = DashboardContext(
        config=write_config(tmp_path),
        now=NOW,
        truth_minute=saved,
        truth_hourly=saved,
        truth_daily=saved,
        approval_snapshot=selection.read_approval_snapshot(tmp_path / "releases"),
    )
    review, fault = derive_module._live_gate(ctx)
    assert fault is None
    assert review is not None
    assert seen == [None]


def test_a_malformed_station_database_is_a_gate_fault(tmp_path, monkeypatch):
    import sqlite3  # noqa: PLC0415

    from grounded_weather_forecast.reports import approval_report  # noqa: PLC0415
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    def malformed(*_args, **_kwargs):
        raise sqlite3.DatabaseError("file is not a database")

    monkeypatch.setattr(approval_report, "live_evidence", malformed)
    ctx = DashboardContext(
        config=write_config(tmp_path),
        now=NOW,
        approval_snapshot=selection.read_approval_snapshot(tmp_path / "releases"),
    )
    review, fault = derive_module._live_gate(ctx)
    assert review is None
    assert fault is not None
    assert "file is not a database" in fault
