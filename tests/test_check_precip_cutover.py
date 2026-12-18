"""The rain cutover checker decides on every served hourly slice."""

import importlib
import json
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
        {"hourly": hourly(checker)}, problems=("identities changed",)
    )
    assert decision.problems == ("identities changed",)
    assert decision.exit_code == 1


def test_scores_of_unknown_identities_are_unchecked(checker):
    """A saved-score run without a receipt passed as PROCEED, though nothing
    said which dataset produced the scores (2026-12-18 review)."""
    decision = checker.verdict({"hourly": hourly(checker)}, unchecked="no receipt")
    assert (decision.holds, decision.proceed, decision.exit_code) == (True, False, 2)
    assert decision.summary.startswith(
        "UNCHECKED: the rule would proceed, but no receipt"
    )
    stopped = checker.verdict(
        {"hourly": hourly(checker, moved=())}, unchecked="no receipt"
    )
    assert stopped.exit_code == 1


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
        (HOURLY, 2, "UNCHECKED"),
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


def save(directory, buckets=HOURLY):
    directory.mkdir()
    scores("equal_weight", buckets, lambda _: 0.2).write_parquet(
        directory / "elect_fits_hourly_residual.parquet"
    )
    scores(
        "damped", buckets, lambda bucket: 0.3 if bucket == "48-96h" else 0.2
    ).write_parquet(directory / "elect_fits_hourly_served.parquet")


def run(checker, monkeypatch, tmp_path, *args, code="new"):
    write_config(tmp_path)
    monkeypatch.setattr(checker, "identities", lambda _config: {"code": code})
    monkeypatch.setattr(checker, "elect", only_method)
    monkeypatch.chdir(tmp_path)
    return checker.main(["--config", str(tmp_path / "config.toml"), *args])


@pytest.mark.parametrize(
    ("receipt", "code"),
    [
        ({"code": "new", "products": ["hourly"]}, 0),
        ({"code": "old", "products": ["hourly"]}, 1),
        ({"code": "new", "products": ["daily"]}, 1),
    ],
)
def test_saved_scores_stand_only_under_their_receipt(
    tmp_path, monkeypatch, checker, receipt, code
):
    saved = tmp_path / "saved"
    save(saved)
    (saved / "elect_fits_identities.json").write_text(json.dumps(receipt))
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == code


def test_missing_saved_scores_stop(tmp_path, monkeypatch, checker, capsys):
    saved = tmp_path / "saved"
    save(saved)
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "daily") == 1
    out = capsys.readouterr().out
    assert f"problem: no saved daily scores in {saved}" in out


def test_new_scores_need_an_empty_destination(tmp_path, monkeypatch, checker, capsys):
    """A receipt written into a directory of older scores labelled them with
    the new identities (2026-12-18 review)."""
    old = tmp_path / "old"
    save(old)
    before = sorted(old.iterdir())
    assert run(checker, monkeypatch, tmp_path, "--out", str(old), "hourly") == 1
    assert "is not an empty directory" in capsys.readouterr().err
    assert sorted(old.iterdir()) == before


def test_the_receipt_is_written_last(tmp_path, monkeypatch, checker):
    saved = tmp_path / "saved"
    save(saved)
    fresh = tmp_path / "fresh"

    def backtest(_config, product, out):
        if product == "daily":
            raise OSError("matrix unreadable")
        for fit in ("residual", "served"):
            name = f"elect_fits_{product}_{fit}.parquet"
            (out / name).write_bytes((saved / name).read_bytes())
        return checker.saved_scores(out, product)

    monkeypatch.setattr(checker, "backtest_scores", backtest)
    with pytest.raises(OSError, match="matrix unreadable"):
        run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly", "daily")
    assert not (fresh / "elect_fits_identities.json").exists()
    complete = tmp_path / "complete"
    assert run(checker, monkeypatch, tmp_path, "--out", str(complete), "hourly") == 0
    assert json.loads((complete / "elect_fits_identities.json").read_text()) == {
        "code": "new",
        "products": ["hourly"],
    }


def test_a_destination_or_saved_scores_is_required(checker, capsys):
    with pytest.raises(SystemExit):
        checker.parse_args(["--config", "config.toml"])
    assert "one of the arguments --out --scores is required" in capsys.readouterr().err
    args = checker.parse_args(["--config", "config.toml", "--out", "scores"])
    assert args.products == ["hourly", "daily"]
