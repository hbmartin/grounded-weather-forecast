"""Dashboard derivations that read more than one score summary."""

from datetime import UTC, datetime

import polars as pl
from conftest import write_config

from grounded_weather_forecast.dashboard import derive as derive_module
from grounded_weather_forecast.dashboard.context import DashboardContext
from grounded_weather_forecast.dashboard.score_summary import ScoreSummary
from grounded_weather_forecast.reports.verification import compare_to_backtest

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


def test_an_mae_slice_promises_its_mae_as_the_gate_reads_it(tmp_path, monkeypatch):
    """The dashboard preferred a release's recorded loss over its MAE, so an
    approval with ``mae: null`` and a finite loss compared green while the
    gate could not judge it (2026-12-17 review)."""
    legacy = release("r1", **{"daily__temp_max_c__D1": ("equal_weight", 1.0)})
    legacy["selections"]["daily.temp_max_c.D1"]["mae"] = None
    live = live_rows(("daily", "temp_max_c", "D1", "equal_weight", "r1"))
    verification = verified((legacy,), live, monkeypatch, tmp_path, {})
    assert verification["backtest_loss"].to_list() == [None]
    boards = {"scores_daily_live_archived": board("daily", "temp_max_c", "D1", 1.0)}
    promised = boards["scores_daily_live_archived"].with_columns(
        pl.lit(None, dtype=pl.Float64).alias("mae")
    )
    assert compare_to_backtest(live, promised)["backtest_loss"].to_list() == [None]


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


def _one_approval(monkeypatch):
    """One approved hourly temp_c slice, so the review has something to gate."""
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    choice = selection._ApprovedChoice(
        selection.Selection("equal_weight", "test", mae=1.0, release_id="r1"), None
    )
    monkeypatch.setattr(
        selection,
        "_approved_choices",
        lambda *_a, **_k: {("hourly", "temp_c", "0-1h"): choice},
    )


def test_the_gate_alert_reads_station_truth(tmp_path, monkeypatch):
    """The alert judged the dataset's saved truth while promotion rebuilt it
    from the station: 10 failures against 13 on one cutoff (2026-12-17
    review)."""
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    seen = []

    def evidence(_config, _now, *, truth=None):
        seen.append(truth)
        return selection.LiveEvidence(pl.DataFrame(), pl.DataFrame())

    _one_approval(monkeypatch)
    monkeypatch.setattr(selection, "live_evidence", evidence)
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


def _malformed(*_args, **_kwargs):
    import sqlite3  # noqa: PLC0415

    raise sqlite3.DatabaseError("file is not a database")


def test_a_malformed_station_database_is_a_gate_fault(tmp_path, monkeypatch):
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    _one_approval(monkeypatch)
    monkeypatch.setattr(selection, "live_evidence", _malformed)
    ctx = DashboardContext(
        config=write_config(tmp_path),
        now=NOW,
        approval_snapshot=selection.read_approval_snapshot(tmp_path / "releases"),
    )
    review, fault = derive_module._live_gate(ctx)
    assert review is None
    assert fault is not None
    assert "file is not a database" in fault


def test_an_all_pinned_review_lists_its_pins_without_reading_evidence(
    tmp_path, monkeypatch
):
    """The dashboard read gate evidence before dropping pinned slices, so an
    evidence fault hid a review with nothing to judge (2026-12-17 review)."""
    from dataclasses import replace  # noqa: PLC0415

    from grounded_weather_forecast.reports import approval_report  # noqa: PLC0415
    from grounded_weather_forecast.serve import selection  # noqa: PLC0415

    _one_approval(monkeypatch)
    monkeypatch.setattr(selection, "live_evidence", _malformed)
    # Where the review used to read it, before knowing what was pinned.
    monkeypatch.setattr(approval_report, "live_evidence", _malformed, raising=False)
    config = write_config(tmp_path)
    config = replace(
        config,
        predict=replace(config.predict, methods={"hourly.temp_c": "equal_weight"}),
    )
    ctx = DashboardContext(
        config=config,
        now=NOW,
        approval_snapshot=selection.read_approval_snapshot(tmp_path / "releases"),
    )
    review, fault = derive_module._live_gate(ctx)
    assert fault is None
    assert review is not None
    assert review.pins == (("hourly", "temp_c"),)
    assert (review.approved, review.judged) == (0, 0)
