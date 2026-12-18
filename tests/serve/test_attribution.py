import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import utc, write_config

from grounded_weather_forecast.cli import main
from grounded_weather_forecast.evaluation import ModelRelease
from grounded_weather_forecast.serve import attribution
from grounded_weather_forecast.serve import history as history_module
from grounded_weather_forecast.serve.approvals import (
    publish_approval,
    read_approval_snapshot,
)
from grounded_weather_forecast.serve.attribution import (
    approved_slices,
    attribution_report,
    history_attribution,
    servable,
    served_values,
)
from grounded_weather_forecast.serve.history import append_history, load_history
from grounded_weather_forecast.serve.rainfall import ACCUMULATION_FLOOR, HOURLY_SUM
from grounded_weather_forecast.serve.schema import (
    DailyPoint,
    Forecast,
    HourlyPoint,
    MinutelyPoint,
)
from grounded_weather_forecast.storage import locked_path

ISSUED = utc(2026, 12, 17, 20, 45)
RELEASE = "r1"
PINNED = {("hourly", "temp_c"): "gbm", ("daily", "precip_sum_mm"): "gbm"}
REPINNED = dict.fromkeys(PINNED, "equal_weight")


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


def day(
    lead_days,
    release: str | None = RELEASE,
    method="damped",
    reason="mcs",
    replaced: str | None = None,
):
    return DailyPoint(
        date_local="2026-12-18",
        lead_days=lead_days,
        values={"precip_sum_mm": 1.0},
        methods={"precip_sum_mm": method},
        release_ids={"precip_sum_mm": release} if release else {},
        selection_reasons={"precip_sum_mm": reason},
        replaced_release_ids={"precip_sum_mm": replaced} if replaced else {},
    )


def snapshot_of(release):
    return SimpleNamespace(
        records=lambda: [SimpleNamespace(release=release, approval_id="a1")],
        diagnostics=(),
        events=(),
    )


def problems(document, approved, release_id: str | None = RELEASE):
    return attribution_report(document, release_id, approved).problems


def test_a_reconciled_value_in_an_approved_slice_is_a_named_override():
    """D1 served one value under its release and one reconciled from the
    hourly path, which drops the release; the jq rule failed that slice
    (2026-12-17 review)."""
    reconciled = day(1, release=None, method=HOURLY_SUM, replaced=RELEASE)
    document = forecast(daily=[day(0), reconciled])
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
    snapshot = snapshot_of(release)
    monkeypatch.setattr(attribution, "read_approval_snapshot", lambda _: snapshot)
    assert approved_slices(write_config(tmp_path)) == (
        RELEASE,
        {("hourly", "temp_c", "0-1h"): RELEASE},
        (),
    )


def approve(directory, selections, hour):
    """Commit one approval to a real ledger; its release ID."""
    model = ModelRelease.create(
        dataset="abc123",
        configuration="config",
        evaluation_ids=(f"e{hour}",),
        evaluation_contexts=(),
        training_cutoff=None,
        selections=selections,
        promoted_at=datetime(2026, 12, 1, hour, tzinfo=UTC),
    )
    with locked_path(directory / ".approval-ledger"):
        existing = read_approval_snapshot(directory).records()
        publish_approval(model, directory, existing[0] if existing else None)
    return model.release_id


def release_file(directory, release_id):
    return next(
        path
        for path in directory.glob("*.json")
        if json.loads(path.read_text())["release_id"] == release_id
    )


GOOD = {"hourly.temp_c.0-1h": {"method_id": "equal_weight", "reason": "mcs"}}


@pytest.mark.parametrize("damage", ["corrupt", "missing", "malformed", "empty"])
def test_the_newest_approval_must_be_readable_and_whole(tmp_path, damage):
    """Records skip an event whose release is missing or unreadable, and
    selections skip malformed entries, so the check compared against an
    older or partial approval and passed (2026-12-17 review)."""
    config = write_config(tmp_path)
    directory = config.artifacts_dir / "releases"
    older = approve(directory, GOOD, 1)
    newest_selections = {
        "malformed": {**GOOD, "hourly.temp_c.1-3h": {"method_id": 5}},
        "empty": {"hourly.temp_c.1-3h": {"method_id": 5}},
    }.get(damage, {"hourly.temp_c.1-3h": {"method_id": "gbm", "reason": "mcs"}})
    newest = approve(directory, newest_selections, 2)
    match damage:
        case "corrupt":
            release_file(directory, newest).write_text("{", encoding="utf-8")
        case "missing":
            release_file(directory, newest).unlink()
    inventory = approved_slices(config)
    expected = {
        "corrupt": (older, "which the ledger cannot supply"),
        "missing": (older, "which the ledger cannot supply"),
        "malformed": (newest, "1 of 2 selections cannot be read"),
        "empty": (newest, "has no readable selections"),
    }[damage]
    assert inventory.release_id == expected[0]
    assert any(expected[1] in issue for issue in inventory.issues)


def test_an_intact_ledger_has_no_issues(tmp_path):
    config = write_config(tmp_path)
    directory = config.artifacts_dir / "releases"
    approve(directory, GOOD, 1)
    newest = approve(
        directory, {**GOOD, "hourly.temp_c.1-3h": GOOD["hourly.temp_c.0-1h"]}, 2
    )
    inventory = approved_slices(config)
    assert inventory.release_id == newest
    assert inventory.issues == ()
    assert set(inventory.slices) == {
        ("hourly", "temp_c", "0-1h"),
        ("hourly", "temp_c", "1-3h"),
    }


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
    report = attribution_report(
        forecast(hourly=[pinned, beyond]), RELEASE, approved, pins=PINNED
    )
    assert report.problems == ()
    assert [item.overrides for item in report.slices] == [
        (("pin", 1),),
        (("degraded_mean", 1),),
    ]


SAFEGUARDS = [
    (
        "daily",
        "grounded_equal_weight",
        "degraded fallback: daily_path_extreme gave no value for this row;"
        " served grounded_equal_weight",
        "row fallback",
    ),
    (
        "daily",
        "climatology",
        "rainfall fallback: 2 wet local days in D3-4; need 5; climatology;"
        " original selection: gbm: mcs",
        "rainfall safeguard",
    ),
    ("daily", HOURLY_SUM, "sum of complete local-day hourly path", HOURLY_SUM),
    (
        "minutely",
        "anchored_hourly_blend",
        "approved minutely plan minutely_anchor_full not applied: the hourly"
        " path is already anchored, so the minutes only interpolate it",
        "anchored_hourly_blend",
    ),
    (
        "minutely",
        "minutely_interp",
        "approved minutely plan minutely_anchor_full not applied: no"
        " observation is fresh enough, so the minutes only interpolate",
        "minutely_interp",
    ),
]


def safeguarded(product, method, reason, replaced):
    if product == "daily":
        point = day(3, release=None, method=method, reason=reason, replaced=replaced)
        return forecast(daily=[point]), ("daily", "precip_sum_mm", "D3-4")
    minute = MinutelyPoint(
        valid_time=ISSUED.isoformat(),
        minutes_ahead=1,
        temp_c=20.0,
        methods={"temp_c": method},
        selection_reasons={"temp_c": reason},
        replaced_release_ids={"temp_c": replaced} if replaced else {},
    )
    return forecast(minutely=[minute]), ("minutely", "temp_c", "0-5m")


@pytest.mark.parametrize(("product", "method", "reason", "override"), SAFEGUARDS)
def test_serving_safeguards_inside_an_approved_slice_are_named(
    product, method, reason, override
):
    """Seen on the live 2026-12-17 21:45 forecast: a row the approved method
    left empty, and minutely slices whose plan did not apply. Each names
    the release it stood in for."""
    document, key = safeguarded(product, method, reason, RELEASE)
    report = attribution_report(document, RELEASE, {key: RELEASE})
    assert report.problems == ()
    assert report.slices[0].overrides == ((override, 1),)


@pytest.mark.parametrize(("product", "method", "reason", "override"), SAFEGUARDS)
def test_a_safeguard_without_the_approved_release_fails(
    product, method, reason, override
):
    """A row fallback, safeguard or skipped plan is also what serves a slice
    whose approval was lost (or whose minutely plan never loaded), so the
    reason alone passed it (2026-12-17 review). Without the replaced release,
    or with another one, the slice fails."""
    approved = {safeguarded(product, method, reason, None)[1]: RELEASE}
    for replaced, shown in ((None, f"{override}: {reason}"), ("r0", None)):
        document, key = safeguarded(product, method, reason, replaced)
        (problem,) = attribution_report(document, RELEASE, approved).problems
        assert problem.startswith(f"{'.'.join(key)}: served without its approval:")
        assert (shown or f"{override} replacing release r0") in problem


def test_a_pinned_fallback_is_a_pin():
    pinned = hour(
        0.5,
        release=None,
        method="equal_weight",
        reason="degraded fallback: gbm (pinned) gave no value for this row;"
        " served equal_weight",
    )
    report = attribution_report(
        forecast(hourly=[pinned]),
        RELEASE,
        {("hourly", "temp_c", "0-1h"): RELEASE},
        pins=PINNED,
    )
    assert report.problems == ()
    assert report.slices[0].overrides == (("pin", 1),)


def test_an_unknown_method_naming_the_release_is_not_an_override():
    """A replaced release alone let any method through, with no reason at
    all (2026-12-18 review); it must be an override serving names."""
    unknown = hour(0.5, release=None, method="mystery", reason="")
    unknown.replaced_release_ids["temp_c"] = RELEASE
    assert problems(
        forecast(hourly=[unknown]), {("hourly", "temp_c", "0-1h"): RELEASE}
    ) == (
        "hourly.temp_c.0-1h: served without its approval:"
        f" mystery replacing release {RELEASE} (1)",
    )


def test_a_reconciled_pinned_value_is_the_pin():
    """The observed-rain floor raised a pinned daily amount; the pin
    survives only inside the original selection, which failed the check
    (2026-12-18 review). Without the config pin it is not explained."""
    floored = day(
        1,
        release=None,
        method=ACCUMULATION_FLOOR,
        reason="observed rain floor; original selection: gbm: pinned in config",
    )
    approved = {("daily", "precip_sum_mm", "D1"): RELEASE}
    document = forecast(daily=[floored])
    report = attribution_report(document, RELEASE, approved, pins=PINNED)
    assert report.problems == ()
    assert report.slices[0].overrides == ((ACCUMULATION_FLOOR, 1),)
    (problem,) = attribution_report(document, RELEASE, approved).problems
    assert problem.startswith("daily.precip_sum_mm.D1: served without its approval")


CHANGED_PINS = [
    (
        "hourly",
        hour(0.5, release=None, method="gbm", reason="pinned in config"),
        "hourly.temp_c.0-1h: served without its approval:"
        " pin: pinned gbm, config pins equal_weight (1)",
    ),
    (
        "hourly",
        hour(
            0.5,
            release=None,
            method="equal_weight",
            reason="degraded fallback: gbm (pinned) gave no value for this row;"
            " served equal_weight",
        ),
        "hourly.temp_c.0-1h: served without its approval:"
        " row fallback: pinned gbm, config pins equal_weight (1)",
    ),
    (
        "daily",
        day(
            1,
            release=None,
            method=ACCUMULATION_FLOOR,
            reason="observed rain floor; original selection: gbm: pinned in config",
        ),
        "daily.precip_sum_mm.D1: served without its approval:"
        f" {ACCUMULATION_FLOOR}: pinned gbm, config pins equal_weight (1)",
    ),
]


@pytest.mark.parametrize(("product", "point", "problem"), CHANGED_PINS)
def test_a_value_another_pin_chose_fails(product, point, problem):
    """Only the configured pairs were checked, not their methods: a document
    served under a ``gbm`` pin passed after the pin moved to another method
    (2026-12-18 review), directly, through a fallback, or reconciled."""
    document = forecast(**{product: [point]})
    approved = {served.key: RELEASE for served in served_values(document)}
    assert attribution_report(document, RELEASE, approved, pins=PINNED).problems == ()
    assert attribution_report(document, RELEASE, approved, pins=REPINNED).problems == (
        problem,
    )


def test_a_reconciled_value_without_its_original_method_is_not_a_pin():
    """Reconciliations before the method was kept recorded only the pin's
    reason, which cannot say which pin chose the value."""
    floored = day(
        1,
        release=None,
        method=ACCUMULATION_FLOOR,
        reason="observed rain floor; original selection: pinned in config",
    )
    document = forecast(daily=[floored])
    approved = {("daily", "precip_sum_mm", "D1"): RELEASE}
    (problem,) = attribution_report(document, RELEASE, approved, pins=PINNED).problems
    assert problem.startswith("daily.precip_sum_mm.D1: served without its approval")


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
        f"no revision of {ISSUED.isoformat()} by b1 holds exactly the document's 1 rows"
    )
    assert history_attribution(path, document, "b0").problem is None


def test_every_document_row_must_be_recorded(tmp_path):
    """Counting the issue's rows and their builds passed a history holding 8
    of 33 rows, and one holding another document's rows (2026-12-17
    review)."""
    path = tmp_path / "history.parquet"
    full = forecast(hourly=[hour(lead) for lead in (0.5, 2.0, 4.0, 8.0)])
    append_history(forecast(hourly=full.hourly[:1]), path, serving_build="b1")
    partial = history_attribution(path, full, "b1")
    assert (partial.document_rows, partial.revision) == (4, None)
    assert partial.problem == (
        f"no revision of {ISSUED.isoformat()} by b1 holds exactly the document's 4 rows"
    )
    changed = forecast(hourly=[hour(0.5, value=25.0)])
    assert history_attribution(path, changed, "b1").revision is None


def test_rows_of_two_revisions_do_not_make_a_document(tmp_path):
    """[10, 20] and [30, 40] recorded as two revisions certified [10, 40],
    which neither served (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    for first, second in ((10.0, 20.0), (30.0, 40.0)):
        served = forecast(hourly=[hour(0.5, value=first), hour(2.0, value=second)])
        append_history(served, path, serving_build="b1")
    mixed = forecast(hourly=[hour(0.5, value=10.0), hour(2.0, value=40.0)])
    checked = history_attribution(path, mixed, "b1")
    assert checked.problem == (
        f"no revision of {ISSUED.isoformat()} by b1 holds exactly the document's 2 rows"
    )
    assert checked.revision is None


def test_rows_written_before_revisions_prove_nothing(tmp_path):
    path = tmp_path / "history.parquet"
    document = forecast(hourly=[hour(0.5)])
    append_history(document, path, serving_build="b1")
    load_history(path).with_columns(revision=None).write_parquet(path)
    assert history_attribution(path, document, "b1").problem == (
        f"the document's rows for {ISSUED.isoformat()} are recorded only in rows"
        " written before revisions were numbered"
    )


def test_the_archive_must_hold_the_document_and_its_provenance(tmp_path):
    """History rows do not carry ``replaced_release_ids``; only the archived
    text proves the override provenance was kept (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    plain = forecast(daily=[day(1, release=None, method=HOURLY_SUM)])
    append_history(plain, path, serving_build="b1")
    overridden = forecast(
        daily=[day(1, release=None, method=HOURLY_SUM, replaced=RELEASE)]
    )
    checked = history_attribution(path, overridden, "b1")
    assert checked.problem == (
        f"the archive for {ISSUED.isoformat()} holds a different document"
    )
    assert checked.revision == 1
    for archive in (tmp_path / "served_forecasts").iterdir():
        archive.unlink()
    assert history_attribution(path, plain, "b1").problem == (
        f"no archive for {ISSUED.isoformat()}"
    )


def test_an_archive_only_reissue_borrows_no_attribution(tmp_path):
    """Build b2 served b1's rows again with a replaced release: no rows were
    added, the archive was replaced, and b1's revision vouched for b2's
    document (2026-12-18 review)."""
    path = tmp_path / "history.parquet"
    plain = forecast(daily=[day(1, release=None, method=HOURLY_SUM)])
    append_history(plain, path, serving_build="b1")
    overridden = forecast(
        daily=[day(1, release=None, method=HOURLY_SUM, replaced=RELEASE)]
    )
    assert append_history(overridden, path, serving_build="b2") == 0
    checked = history_attribution(path, overridden, "b1")
    assert checked.revision == 1
    assert checked.problem == (
        f"the archive for {ISSUED.isoformat()} holds a document that no revision"
        " by b1 recorded"
    )
    assert history_attribution(path, overridden, "b2").problem == (
        f"no revision of {ISSUED.isoformat()} by b2 holds exactly the document's 1 rows"
    )
    # Served again, b1's own text is the one its revision recorded.
    append_history(plain, path, serving_build="b1")
    assert history_attribution(path, plain, "b1").problem is None


def test_the_archive_is_digested_and_compared_from_one_read(tmp_path, monkeypatch):
    """Read twice, a publish in between let the digest match the recorded
    document and the comparison the one served after it (2026-12-18
    review)."""
    path = tmp_path / "history.parquet"
    plain = forecast(daily=[day(1, release=None, method=HOURLY_SUM)])
    append_history(plain, path, serving_build="b1")
    overridden = forecast(
        daily=[day(1, release=None, method=HOURLY_SUM, replaced=RELEASE)]
    )
    (archive,) = (tmp_path / "served_forecasts").iterdir()
    real_read = history_module.read_regular_bytes

    def publish_after_reading(target, signature):
        payload = real_read(target, signature)
        if target == archive:
            archive.write_text(overridden.to_json())  # another build publishes
        return payload

    monkeypatch.setattr(history_module, "read_regular_bytes", publish_after_reading)
    assert history_attribution(path, overridden, "b1").problem == (
        f"the archive for {ISSUED.isoformat()} holds a different document"
    )


@pytest.mark.parametrize("dropped", [False, True])
def test_a_revision_without_a_digest_proves_nothing(tmp_path, dropped):
    """Rows numbered before revisions recorded their document's digest
    cannot say which text they served."""
    path = tmp_path / "history.parquet"
    document = forecast(hourly=[hour(0.5)])
    append_history(document, path, serving_build="b1")
    history = load_history(path)
    rewritten = (
        history.drop("document_sha256")
        if dropped
        else history.with_columns(document_sha256=None)
    )
    rewritten.write_parquet(path)
    assert history_attribution(path, document, "b1").problem == (
        f"revision 1 of {ISSUED.isoformat()} records no document digest"
    )


def test_a_complete_revision_passes_beside_another_build(tmp_path):
    """An older revision of the issue by another build is not this
    document's problem, once this build recorded every row of it."""
    path = tmp_path / "history.parquet"
    append_history(forecast(hourly=[hour(0.5, value=18.0)]), path, serving_build="b0")
    document = forecast(hourly=[hour(0.5)])
    append_history(document, path, serving_build="b1")
    checked = history_attribution(path, document, "b1")
    assert checked.builds == ("b0", "b1")
    assert checked.problem is None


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
    snapshot = snapshot_of(release)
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
    # A point whose values are not an object escaped as a traceback from
    # the report (2026-12-17 review).
    payload = json.loads(document.to_json())
    payload["hourly"][0]["values"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert main(argv) == 1
    assert "cannot check" in capsys.readouterr().err
    # A read-only check wrote the run ledger (2026-12-17 review).
    assert not (config.dataset.dir / "runs.parquet").exists()
