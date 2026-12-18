"""The rain cutover checker decides on every served hourly slice."""

import importlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import write_config

HOURLY = ("0-1h", "1-3h", "3-6h", "6-12h", "12-24h", "24-48h", "48-96h")


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_precip_cutover")


def key(label, product="hourly"):
    return (product, "precip_mm" if product == "hourly" else "precip_sum_mm", label)


def result(checker, label, *, moved=False, product="hourly", **changes):
    served = "damped" if moved else "equal_weight"
    maes = (0.20, 0.21 if moved else 0.20, 100)
    fields = {
        "key": key(label, product),
        "residual": ("equal_weight", "mcs_not_separated"),
        "served": (served, "mcs_not_separated"),
        "maes": maes,
    } | changes
    return checker.SliceResult(**fields)


def hourly(checker, labels=HOURLY, *, moved=("48-96h",), **changes):
    return {
        key(label): result(checker, label, moved=label in moved, **changes)
        for label in labels
    }


def test_the_required_hourly_slices_are_the_served_buckets(checker):
    assert checker.required_slices("hourly") == tuple(key(label) for label in HOURLY)


def test_one_bucket_alone_is_not_a_check(checker):
    """The union of emitted slices passed a run holding 48-96 h alone
    (2026-12-18 review)."""
    decision = checker.verdict({"hourly": hourly(checker, ("48-96h",))})
    assert not decision.proceed
    assert decision.vetoes == (
        "hourly.precip_mm.48-96h: equal_weight 0.2000 -> damped 0.2100",
    )
    assert decision.problems == tuple(
        f"hourly.precip_mm.{label}: missing from the residual fit"
        for label in HOURLY[:-1]
    )
    assert decision.summary.startswith("STOP: hourly.precip_mm.0-1h: missing")


def test_every_bucket_and_a_veto_proceeds(checker):
    decision = checker.verdict({"hourly": hourly(checker)})
    assert decision.proceed
    assert decision.summary.startswith("PROCEED")


def test_a_fit_that_skips_a_bucket_stops(checker):
    slices = hourly(checker)
    slices[key("24-48h")] = result(checker, "24-48h", served=None)
    decision = checker.verdict({"hourly": slices})
    assert decision.problems == (
        "hourly.precip_mm.24-48h: missing from the served fit",
    )
    assert not decision.proceed


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"residual": (None, None)}, "the residual fit elected nothing"),
        ({"maes": None}, "no shared cases"),
    ],
)
def test_an_unusable_slice_stops(checker, changes, problem):
    slices = hourly(checker)
    slices[key("3-6h")] = result(checker, "3-6h", **changes)
    decision = checker.verdict({"hourly": slices})
    assert decision.problems == (f"hourly.precip_mm.3-6h: {problem}",)


def test_no_moved_election_stops(checker):
    decision = checker.verdict({"hourly": hourly(checker, moved=())})
    assert decision.summary == "STOP: no hourly election moved to a higher MAE"


def test_daily_never_decides(checker):
    daily = {key("D2", "daily"): result(checker, "D2", product="daily", moved=True)}
    decision = checker.verdict({"hourly": hourly(checker), "daily": daily})
    assert decision.proceed
    assert decision.notes[0] == "daily.precip_sum_mm.D1: missing from the residual fit"
    assert "daily.precip_sum_mm.D2: equal_weight 0.2000 -> damped 0.2100" in (
        decision.notes
    )
    only_daily = checker.verdict({"daily": daily})
    assert only_daily.problems == ("the hourly product was not checked",)


def test_other_identities_stop(checker):
    decision = checker.verdict(
        {"hourly": hourly(checker)}, identity_problem="identities changed"
    )
    assert decision.problems == ("identities changed",)


def scores(method, buckets, error):
    start = datetime(2026, 12, 1, tzinfo=UTC)
    rows = []
    for bucket in buckets:
        for case in range(3):
            rows.append(
                {
                    "fold_origin": start,
                    "issue_time": start + timedelta(hours=case),
                    "valid_time": start + timedelta(hours=case + 1),
                    "lead_hours": 1.0,
                    "product": "hourly",
                    "variable": "precip_mm",
                    "lead_bucket": bucket,
                    "method_id": method,
                    "y_pred": 1.0 + error(bucket),
                    "y_true": 1.0,
                }
            )
    return pl.DataFrame(rows)


def only_method(frame, _config):
    return {
        (row["product"], row["variable"], row["lead_bucket"]): (row["method_id"], "mcs")
        for row in frame.unique(["lead_bucket"]).iter_rows(named=True)
    }


@pytest.mark.parametrize(
    ("buckets", "code", "verdict_line"),
    [
        (HOURLY, 0, "PROCEED"),
        (("48-96h",), 1, "STOP: hourly.precip_mm.0-1h: missing from the residual fit"),
    ],
)
def test_saved_scores_are_re_elected_without_writing(
    tmp_path, monkeypatch, capsys, checker, buckets, code, verdict_line
):
    write_config(tmp_path)
    saved = tmp_path / "saved"
    saved.mkdir()
    scores("equal_weight", buckets, lambda _: 0.2).write_parquet(
        saved / "elect_fits_hourly_residual.parquet"
    )
    scores(
        "damped", buckets, lambda bucket: 0.3 if bucket == "48-96h" else 0.2
    ).write_parquet(saved / "elect_fits_hourly_served.parquet")
    before = sorted(saved.iterdir())
    monkeypatch.setattr(checker, "identities", lambda _config: {"code": "x"})
    monkeypatch.setattr(checker, "elect", only_method)
    monkeypatch.chdir(tmp_path)
    argv = ["--config", str(tmp_path / "config.toml"), "--scores", str(saved)]
    assert checker.main([*argv, "hourly"]) == code
    out = capsys.readouterr().out
    assert out.splitlines()[-1].startswith(verdict_line)
    table = [
        line.split(" | ")[0] for line in out.splitlines() if line.startswith("| hourly")
    ]
    assert table == [f"| hourly.precip_mm.{label}" for label in HOURLY]
    assert "carry no elect_fits_identities.json" in out
    assert sorted(saved.iterdir()) == before


def test_saved_scores_from_other_identities_stop(tmp_path, monkeypatch, checker):
    write_config(tmp_path)
    saved = tmp_path / "saved"
    saved.mkdir()
    scores("equal_weight", HOURLY, lambda _: 0.2).write_parquet(
        saved / "elect_fits_hourly_residual.parquet"
    )
    scores(
        "damped", HOURLY, lambda bucket: 0.3 if bucket == "48-96h" else 0.2
    ).write_parquet(saved / "elect_fits_hourly_served.parquet")
    (saved / "elect_fits_identities.json").write_text('{"code": "old"}')
    monkeypatch.setattr(checker, "identities", lambda _config: {"code": "new"})
    monkeypatch.setattr(checker, "elect", only_method)
    monkeypatch.chdir(tmp_path)
    argv = ["--config", str(tmp_path / "config.toml"), "--scores", str(saved)]
    assert checker.main([*argv, "hourly"]) == 1


def test_a_destination_or_saved_scores_is_required(checker, capsys):
    with pytest.raises(SystemExit):
        checker.parse_args(["--config", "config.toml"])
    assert "one of the arguments --out --scores is required" in capsys.readouterr().err
    args = checker.parse_args(["--config", "config.toml", "--out", "scores"])
    assert args.products == ["hourly", "daily"]
