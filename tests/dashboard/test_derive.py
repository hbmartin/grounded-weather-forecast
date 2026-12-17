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


def test_every_product_is_compared_to_its_own_live_board(tmp_path, monkeypatch):
    """The daily board used to be the only promise when both boards existed,
    leaving every hourly row (hourly PoP included) without one."""
    live = pl.DataFrame(
        {
            "product": ["hourly", "daily"],
            "variable": ["pop", "temp_max_c"],
            "lead_bucket": ["1-3h", "D1"],
            "method_id": ["equal_weight", "equal_weight"],
            "release_id": ["r1", "r1"],
            "n": [30, 30],
            "live_mae": [0.3, 1.2],
            "live_rmse": [0.4, 1.5],
        }
    )
    monkeypatch.setattr(derive_module, "verify_history", lambda *_a, **_k: live)
    ctx = DashboardContext(
        config=write_config(tmp_path),
        now=NOW,
        history=pl.DataFrame({"issued_at": [NOW]}),
        truth_hourly=pl.DataFrame({"timestamp": [NOW]}),
        score_summaries={
            "scores_daily_live": ScoreSummary(
                frozenset({"live"}),
                frozenset(),
                board=board("daily", "temp_max_c", "D1", 1.0),
            ),
            "scores_hourly_live": ScoreSummary(
                frozenset({"live"}),
                frozenset(),
                board=board("hourly", "pop", "1-3h", 0.1),
            ),
        },
    )
    verification = derive_module.derive(ctx).verification
    promised = dict(
        zip(verification["product"], verification["backtest_loss"], strict=True)
    )
    assert promised == {"hourly": 0.1, "daily": 1.0}
