from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import utc, write_config

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.serve import attribution
from grounded_weather_forecast.serve.attribution import (
    approved_slices,
    attribution_report,
    history_attribution,
    servable,
)
from grounded_weather_forecast.serve.history import append_history
from grounded_weather_forecast.serve.rainfall import HOURLY_SUM
from grounded_weather_forecast.serve.schema import (
    DailyPoint,
    Forecast,
    HourlyPoint,
    MinutelyPoint,
)

ISSUED = utc(2026, 12, 17, 20, 45)
RELEASE = "r1"


def forecast(*, hourly=(), daily=(), minutely=()):
    return Forecast(
        schema_version=1,
        issued_at=ISSUED.isoformat(),
        latitude=34.28,
        longitude=-117.17,
        dataset_fingerprint="abc123",
        sources=["nws"],
        observation_at=ISSUED.isoformat(),
        minutely=list(minutely),
        hourly=list(hourly),
        daily=list(daily),
        timezone="America/Los_Angeles",
    )


def hour(
    lead, value=20.0, release: str | None = RELEASE, method="equal_weight", reason="mcs"
):
    return HourlyPoint(
        valid_time=utc(2026, 12, 17, 21).isoformat(),
        lead_hours=lead,
        values={"temp_c": value},
        methods={"temp_c": method},
        release_ids={"temp_c": release} if release else {},
        selection_reasons={"temp_c": reason},
    )


def day(lead_days, release: str | None = RELEASE, method="damped", reason="mcs"):
    return DailyPoint(
        date_local="2026-12-18",
        lead_days=lead_days,
        values={"precip_sum_mm": 1.0},
        methods={"precip_sum_mm": method},
        release_ids={"precip_sum_mm": release} if release else {},
        selection_reasons={"precip_sum_mm": reason},
    )


def problems(document, approved, release_id: str | None = RELEASE):
    return attribution_report(document, release_id, approved).problems


def test_a_reconciled_value_in_an_approved_slice_is_a_named_override():
    """D1 served one value under its release and one reconciled from the
    hourly path, which drops the release; the jq rule failed that slice
    (2026-12-17 review)."""
    document = forecast(daily=[day(0), day(1, release=None, method=HOURLY_SUM)])
    report = attribution_report(
        document, RELEASE, {("daily", "precip_sum_mm", "D1"): RELEASE}
    )
    (item,) = report.slices
    assert (item.served, item.attributed) == (2, 1)
    assert item.overrides == ((HOURLY_SUM, 1),)
    assert report.problems == ()


@pytest.mark.parametrize(
    ("key", "method", "expected"),
    [
        (("hourly", "temp_c", "48-96h"), "equal_weight", True),
        (("hourly", "temp_c", "96-168h"), "equal_weight", False),
        (("hourly", "temp_c", "240h+"), "equal_weight", False),
        (("daily", "temp_max_c", "D8-10"), "gbm", True),
        (("minutely", "temp_c", "0-5m"), "minutely_ramp", True),
        (("minutely", "temp_c", "0-5m"), "equal_weight", False),
    ],
)
def test_only_servable_approvals_are_expected(key, method, expected):
    """24 hourly approval keys beyond the 96-hour horizon could never be
    attributed, so a healthy rehearsal failed (2026-12-17 review)."""
    assert servable(key, method) is expected


def test_the_inventory_is_the_newest_approval_within_the_horizon(tmp_path, monkeypatch):
    release = {
        "release_id": RELEASE,
        "dataset_fingerprint": "abc123",
        "selections": {
            "hourly.temp_c.0-1h": {"method_id": "equal_weight", "reason": "mcs"},
            "hourly.temp_c.96-168h": {"method_id": "equal_weight", "reason": "mcs"},
        },
    }
    snapshot = SimpleNamespace(
        records=lambda: [SimpleNamespace(release=release)], diagnostics=()
    )
    monkeypatch.setattr(attribution, "read_approval_snapshot", lambda _: snapshot)
    assert approved_slices(write_config(tmp_path)) == (
        RELEASE,
        {("hourly", "temp_c", "0-1h"): RELEASE},
        (),
    )


def test_an_unreadable_approval_ledger_entry_fails(tmp_path):
    """The snapshot leaves unreadable entries out of its records, so the
    newest approval could be among them and the check passed against an
    older one (2026-12-17 review)."""
    config = write_config(tmp_path)
    releases = config.artifacts_dir / "releases"
    releases.mkdir(parents=True)
    (releases / "newest.json").write_text("{", encoding="utf-8")
    inventory = approved_slices(config)
    assert inventory.release_id is None
    assert len(inventory.issues) == 1
    assert "newest.json" in inventory.issues[0]
    report = attribution_report(
        forecast(hourly=[hour(0.5)]),
        RELEASE,
        {("hourly", "temp_c", "0-1h"): RELEASE},
        approval_issues=inventory.issues,
    )
    assert report.problems == (f"approval ledger: {inventory.issues[0]}",)


def test_an_approved_product_that_is_not_served_fails():
    """The summary started from emitted points, so removing the minutely
    product removed its rows and passed (2026-12-17 review)."""
    approved = {
        ("hourly", "temp_c", "0-1h"): RELEASE,
        ("minutely", "temp_c", "0-5m"): RELEASE,
    }
    assert problems(forecast(hourly=[hour(0.5)]), approved) == (
        "minutely.temp_c.0-5m: approved but not served",
    )


def test_another_release_id_is_not_attribution():
    """Any non-null release ID counted as attributed (2026-12-17 review)."""
    approved = {("hourly", "temp_c", "0-1h"): RELEASE}
    assert problems(forecast(hourly=[hour(0.5, release="r0")]), approved) == (
        "hourly.temp_c.0-1h: served without its approval: release r0 (1)",
    )


def test_a_fallback_in_an_approved_slice_fails():
    approved = {("hourly", "temp_c", "0-1h"): RELEASE}
    fallback = hour(
        0.5, release=None, method="degraded_mean", reason="no backtest evidence"
    )
    assert problems(forecast(hourly=[fallback]), approved) == (
        "hourly.temp_c.0-1h: served without its approval:"
        " degraded_mean: no backtest evidence (1)",
    )


def test_a_pin_and_an_unapproved_fallback_are_accounted_for():
    approved = {("hourly", "temp_c", "0-1h"): RELEASE}
    pinned = hour(0.5, release=None, method="gbm", reason="pinned in config")
    beyond = hour(30.0, release=None, method="degraded_mean", reason="none")
    report = attribution_report(forecast(hourly=[pinned, beyond]), RELEASE, approved)
    assert report.problems == ()
    assert [item.overrides for item in report.slices] == [
        (("pin", 1),),
        (("degraded_mean", 1),),
    ]


@pytest.mark.parametrize(
    ("product", "method", "reason", "override"),
    [
        (
            "daily",
            "grounded_equal_weight",
            "degraded fallback: daily_path_extreme gave no value for this row;"
            " served grounded_equal_weight",
            "row fallback",
        ),
        ("minutely", "anchored_hourly_blend", "", "anchored_hourly_blend"),
        ("minutely", "minutely_interp", "", "minutely_interp"),
    ],
)
def test_serving_safeguards_inside_an_approved_slice_are_named(
    product, method, reason, override
):
    """Seen on the live 2026-12-17 21:45 forecast: a row the approved method
    left empty, and minutely slices whose plan did not apply."""
    if product == "daily":
        document = forecast(daily=[day(3, release=None, method=method, reason=reason)])
        key = ("daily", "precip_sum_mm", "D3-4")
    else:
        document = forecast(
            minutely=[
                MinutelyPoint(
                    valid_time=ISSUED.isoformat(),
                    minutes_ahead=1,
                    temp_c=20.0,
                    methods={"temp_c": method},
                )
            ]
        )
        key = ("minutely", "temp_c", "0-5m")
    report = attribution_report(document, RELEASE, {key: RELEASE})
    assert report.problems == ()
    assert report.slices[0].overrides == ((override, 1),)


def test_a_slice_that_lost_its_approval_still_fails():
    """A whole slice on the degraded method is not a row fallback."""
    lost = day(
        0, release=None, method="mean", reason="no backtest evidence for this slice"
    )
    assert problems(
        forecast(daily=[lost]), {("daily", "precip_sum_mm", "D1"): RELEASE}
    ) == (
        "daily.precip_sum_mm.D1: served without its approval:"
        " mean: no backtest evidence for this slice (1)",
    )


def test_without_an_approval_the_check_fails():
    assert problems(forecast(hourly=[hour(0.5, release=None)]), {}, None) == (
        "no approved release",
    )


def test_a_null_value_is_not_served():
    """A null value that kept its method counted as served (2026-12-17 review)."""
    empty = hour(0.5, value=None)
    assert problems(
        forecast(hourly=[empty]), {("hourly", "temp_c", "0-1h"): RELEASE}
    ) == ("hourly.temp_c.0-1h: approved but not served",)


def test_values_take_the_canonical_lead_buckets():
    """Daily output carries lead_days, not D-buckets, and minutely merged its
    five approval buckets into one (2026-12-17 review)."""
    document = forecast(
        hourly=[hour(0.5)],
        daily=[day(0), day(1), day(2)],
        minutely=[
            MinutelyPoint(
                valid_time=ISSUED.isoformat(),
                minutes_ahead=minute,
                temp_c=20.0,
                release_ids={"temp_c": RELEASE},
            )
            for minute in (1, 10, 60)
        ],
    )
    report = attribution_report(document, RELEASE, {})
    assert {".".join(item.key): item.served for item in report.slices} == {
        "daily.precip_sum_mm.D1": 2,
        "daily.precip_sum_mm.D2": 1,
        "hourly.temp_c.0-1h": 1,
        "minutely.temp_c.0-5m": 1,
        "minutely.temp_c.5-15m": 1,
        "minutely.temp_c.45-60m": 1,
    }


def test_history_rows_must_come_from_this_build(tmp_path):
    """A replay or reissue appends nothing, and older rows carry no build, so
    the rehearsal needs rows for this issue from this build (2026-12-17
    review)."""
    path = tmp_path / "history.parquet"
    document = forecast(hourly=[hour(0.5)])
    assert history_attribution(path, document, "b1").problem == (
        f"no history rows for {ISSUED.isoformat()}"
    )
    append_history(document, path, serving_build="b0")
    assert history_attribution(path, document, "b1").problem == (
        "history rows served by b0, not b1"
    )
    assert history_attribution(path, document, "b0").problem is None


def test_the_command_exits_nonzero_on_a_problem(tmp_path, monkeypatch, capsys):
    config = write_config(tmp_path)
    config_path = tmp_path / "config.toml"
    release = {
        "release_id": RELEASE,
        "dataset_fingerprint": "abc123",
        "selections": {
            "hourly.temp_c.0-1h": {"method_id": "equal_weight", "reason": "mcs"}
        },
    }
    snapshot = SimpleNamespace(
        records=lambda: [SimpleNamespace(release=release)], diagnostics=()
    )
    monkeypatch.setattr(attribution, "read_approval_snapshot", lambda _: snapshot)
    monkeypatch.setattr(
        "grounded_weather_forecast.evaluation.serving_identity", lambda: "b1"
    )
    document = forecast(hourly=[hour(0.5)])
    path = Path(tmp_path / "forecast.json")
    path.write_text(document.to_json(), encoding="utf-8")
    argv = ["--config", str(config_path), "verify-attribution", "--forecast", str(path)]

    assert main(argv) == 1
    assert "no history rows" in capsys.readouterr().err
    append_history(document, config.predict.history_path, serving_build="b1")
    assert main(argv) == 0
    assert "hourly.temp_c.0-1h" in capsys.readouterr().out
    path.write_text("{}", encoding="utf-8")
    assert main(argv) == 1
    assert "cannot check" in capsys.readouterr().err
