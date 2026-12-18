"""The rain cutover checker decides on every served hourly slice."""

import dataclasses
import hashlib
import importlib
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from conftest import write_config
from filelock import FileLock, Timeout

from grounded_weather_forecast.dataset.matrix import DatasetPaths, _publish_dataset

HOURLY = ("0-1h", "1-3h", "3-6h", "6-12h", "12-24h", "24-48h", "48-96h")
CURRENT = {"dataset": "d", "config": "c", "code": "new"}
STALE = {"dataset": "441d550d10bcbc32", "config": "c", "code": "new"}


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


def scores(method, buckets, error, identity=CURRENT):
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
                    "dataset_fingerprint": identity["dataset"],
                    "config_fingerprint": identity["config"],
                    "code_version": identity["code"],
                }
            )
    return pl.DataFrame(rows)


def fits(buckets=HOURLY, identity=CURRENT):
    return (
        scores("equal_weight", buckets, lambda _: 0.2, identity),
        scores(
            "damped",
            buckets,
            lambda bucket: 0.3 if bucket == "48-96h" else 0.2,
            identity,
        ),
    )


def only_method(frame, _config):
    return {
        (row["product"], row["variable"], row["lead_bucket"]): (row["method_id"], "mcs")
        for row in frame.unique(["lead_bucket"]).iter_rows(named=True)
    }


def save(directory, buckets=HOURLY, identity=CURRENT):
    directory.mkdir()
    residual, served = fits(buckets, identity)
    residual.write_parquet(directory / "elect_fits_hourly_residual.parquet")
    served.write_parquet(directory / "elect_fits_hourly_served.parquet")


def snapshot(checker, fingerprint="d"):
    empty = pl.DataFrame()
    return checker.LiveDatasetSnapshot(fingerprint, empty, empty, empty)


def held(fingerprint):
    @contextmanager
    def held_live_dataset(_config):
        yield fingerprint

    return held_live_dataset


def run(
    checker,
    monkeypatch,
    tmp_path,
    *args,
    code="new",
    start="d",
    live="d",
    real_identities=False,
    config="config.toml",
):
    """``start`` is the dataset the run verifies first, ``live`` the one it
    verifies at the end (``None``: the real one under ``tmp_path/data``)."""
    write_config(tmp_path)
    monkeypatch.setattr(
        checker, "verified_inputs", lambda _config: snapshot(checker, start)
    )
    if live is not None:
        monkeypatch.setattr(checker, "held_live_dataset", held(live))
    if not real_identities:
        monkeypatch.setattr(
            checker,
            "identities",
            lambda _config, dataset: {"dataset": dataset, "config": "c", "code": code},
        )
    monkeypatch.setattr(checker, "elect", only_method)
    monkeypatch.chdir(tmp_path)
    return checker.main(["--config", str(tmp_path / config), *args])


def backtest_from(identity=CURRENT, failing=()):
    def backtest(_config, product, _matrix):
        if product in failing:
            raise OSError("matrix unreadable")
        return fits(identity=identity)

    return backtest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    saved = tmp_path / "saved"
    save(saved, buckets)
    before = sorted(saved.iterdir())
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == code
    out = capsys.readouterr().out
    assert out.splitlines()[-1].startswith(verdict_line)
    table = [
        line.split(" | ")[0] for line in out.splitlines() if line.startswith("| hourly")
    ]
    assert table == [f"| hourly.precip_mm.{label}" for label in HOURLY]
    assert "carry no elect_fits_identities.json" in out
    assert sorted(saved.iterdir()) == before


def written(checker, monkeypatch, tmp_path, name="fresh"):
    """A complete new run's directory, receipt included."""
    monkeypatch.setattr(checker, "backtest_scores", backtest_from())
    fresh = tmp_path / name
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly") == 0
    return fresh


@pytest.mark.parametrize(
    ("change", "code", "problem"),
    [
        ({}, 0, None),
        ({"identities": STALE}, 1, "the saved scores ran under other identities"),
        ({"products": ["daily"]}, 1, "the saved scores' receipt does not cover hourly"),
        ({"checker": "0" * 64}, 1, "another version of this checker wrote"),
    ],
)
def test_saved_scores_stand_only_under_their_receipt(
    tmp_path, monkeypatch, capsys, checker, change, code, problem
):
    saved = written(checker, monkeypatch, tmp_path)
    receipt = saved / "elect_fits_identities.json"
    receipt.write_text(json.dumps(json.loads(receipt.read_text()) | change))
    capsys.readouterr()
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == code
    out = capsys.readouterr().out
    assert problem is None or f"problem: {problem}" in out


def test_another_checker_version_stops(tmp_path, monkeypatch, capsys, checker):
    """The served-expression fit is this script's code, which the package
    identity leaves out (2026-12-18 review)."""
    saved = written(checker, monkeypatch, tmp_path)
    monkeypatch.setattr(checker, "checker_digest", lambda: "edited")
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == 1
    assert "another version of this checker" in capsys.readouterr().out


def test_a_replaced_score_file_stops(tmp_path, monkeypatch, capsys, checker):
    """Replacing one score file after the receipt turned the receipt into a
    false PROCEED for other scores (2026-12-18 review)."""
    saved = written(checker, monkeypatch, tmp_path)
    served = saved / "elect_fits_hourly_served.parquet"
    # The same scores in other bytes: only the receipt can tell them apart.
    fits()[1].write_parquet(served, compression="uncompressed")
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == 1
    out = capsys.readouterr().out
    assert (
        "problem: elect_fits_hourly_served.parquet differs from the bytes its"
        " receipt recorded"
    ) in out


def test_an_earlier_receipt_format_stops(tmp_path, monkeypatch, capsys, checker):
    saved = tmp_path / "saved"
    save(saved)
    (saved / "elect_fits_identities.json").write_text(
        json.dumps({**CURRENT, "products": ["hourly"]})
    )
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == 1
    assert "is not a receipt this checker writes" in capsys.readouterr().out


@pytest.mark.parametrize("receipt", [False, True])
def test_rows_of_another_dataset_stop(tmp_path, monkeypatch, capsys, checker, receipt):
    """Saved rows name the dataset they scored; scores from the 2026-12-17
    dataset passed against today's (2026-12-18 review)."""
    saved = tmp_path / "saved"
    save(saved, identity=STALE)
    if receipt:
        (saved / "elect_fits_identities.json").write_text(
            json.dumps(
                {
                    "identities": CURRENT,
                    "checker": checker.checker_digest(),
                    "products": ["hourly"],
                    "files": {path.name: digest(path) for path in saved.iterdir()},
                }
            )
        )
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "hourly") == 1
    out = capsys.readouterr().out
    assert (
        "problem: elect_fits_hourly_residual.parquet ran under dataset_fingerprint"
        " 441d550d10bcbc32, not d"
    ) in out


def test_new_rows_of_another_identity_get_no_receipt(
    tmp_path, monkeypatch, capsys, checker
):
    monkeypatch.setattr(checker, "backtest_scores", backtest_from(STALE))
    fresh = tmp_path / "fresh"
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly") == 1
    assert "ran under dataset_fingerprint 441d550d10bcbc32" in capsys.readouterr().out
    assert not (fresh / "elect_fits_identities.json").exists()


def test_a_product_without_scores_names_no_identity(tmp_path, monkeypatch, checker):
    """Zero daily rows carry no stale identity: they failed the identity
    check and withheld the receipt of a run whose hourly fits passed
    (2026-12-18 review). Daily never decides."""

    def backtest(_config, product, _matrix):
        if product == "daily":
            empty = fits()[0].clear()
            return empty, empty
        return fits()

    monkeypatch.setattr(checker, "backtest_scores", backtest)
    fresh = tmp_path / "fresh"
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh)) == 0
    assert (fresh / "elect_fits_identities.json").exists()
    assert checker.row_problems(fits()[0].clear(), CURRENT, "daily") == []


@pytest.mark.parametrize("reuse", [False, True])
def test_a_dataset_rebuilt_during_the_run_stops(
    tmp_path, monkeypatch, capsys, checker, reuse
):
    """A rebuild after the snapshot left every row naming the superseded
    dataset, and the run said PROCEED for it (2026-12-18 review)."""
    if reuse:
        source = ["--scores", str(written(checker, monkeypatch, tmp_path))]
    else:
        monkeypatch.setattr(checker, "backtest_scores", backtest_from())
        source = ["--out", str(tmp_path / "fresh")]
    capsys.readouterr()
    assert run(checker, monkeypatch, tmp_path, *source, "hourly", live="e") == 1
    out = capsys.readouterr().out
    assert (
        "problem: the live dataset changed during the run: d is no longer live (e is)"
        in out
    )
    assert out.splitlines()[-1].startswith("STOP: ")
    assert reuse or not (tmp_path / "fresh" / "elect_fits_identities.json").exists()


def publish(directory, value=1):
    """A complete live dataset, published by the real publisher."""
    paths = DatasetPaths.in_dir(directory)
    frames = {
        field.name: (getattr(paths, field.name), pl.DataFrame({"x": [value]}))
        for field in dataclasses.fields(DatasetPaths)
        if field.name != "manifest"
    }
    return _publish_dataset(
        frames, paths.manifest, sources=("nws",), snapshots=1
    ).fingerprint


def on_the_live_dataset(checker, monkeypatch, tmp_path):
    """A run that verifies the real dataset under ``tmp_path/data`` at the
    end; returns its fingerprint, which the run's rows carry."""
    fingerprint = publish(tmp_path / "data")
    monkeypatch.setattr(
        checker, "backtest_scores", backtest_from({**CURRENT, "dataset": fingerprint})
    )
    return fingerprint


def test_a_half_published_dataset_at_the_end_stops(
    tmp_path, monkeypatch, capsys, checker
):
    """A publication that replaced a member file and failed before the
    manifest kept the fingerprint, so the run said PROCEED (2026-12-18
    review). Every file is checked against the manifest again."""
    start = on_the_live_dataset(checker, monkeypatch, tmp_path)
    pl.DataFrame({"x": [2]}).write_parquet(
        DatasetPaths.in_dir(tmp_path / "data").hourly_matrix
    )
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    assert run(checker, monkeypatch, tmp_path, *args, start=start, live=None) == 1
    assert (
        "problem: the live dataset could not be verified again: hourly_matrix"
        " differs from the published manifest"
    ) in capsys.readouterr().out
    assert not (fresh / "elect_fits_identities.json").exists()


def test_the_receipt_is_written_under_the_publication_lock(
    tmp_path, monkeypatch, checker
):
    """Released before the receipt, the lock let a newer dataset publish in
    between, and the receipt named the old one (2026-12-18 review)."""
    start = on_the_live_dataset(checker, monkeypatch, tmp_path)
    held: list[bool] = []
    write = checker.write_receipt

    def under_the_lock(directory, receipt):
        try:
            FileLock(tmp_path / "data" / "dataset.lock", timeout=0).acquire()
        except (Timeout,):  # noqa: B013 -- project convention
            held.append(True)
        else:
            held.append(False)
        write(directory, receipt)

    monkeypatch.setattr(checker, "write_receipt", under_the_lock)
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    assert run(checker, monkeypatch, tmp_path, *args, start=start, live=None) == 0
    assert held == [True]
    assert (fresh / "elect_fits_identities.json").exists()


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (
            lambda data: (data / "manifest.json").write_text("[]"),
            "the live dataset could not be verified again: invalid live dataset"
            " manifest",
        ),
        (
            lambda data: (data / "manifest.json").unlink(),
            "the live dataset could not be verified again: live dataset files"
            " exist without a manifest",
        ),
    ],
)
def test_a_manifest_damaged_by_the_end_is_a_reason(
    tmp_path, monkeypatch, capsys, checker, damage, problem
):
    """A manifest replaced with other JSON raised a traceback, not the
    documented STOP (2026-12-18 review)."""
    start = on_the_live_dataset(checker, monkeypatch, tmp_path)
    real_backtest = checker.backtest_scores

    def then_damaged(*args):
        damage(tmp_path / "data")
        return real_backtest(*args)

    monkeypatch.setattr(checker, "backtest_scores", then_damaged)
    args = ("--out", str(tmp_path / "fresh"), "hourly")
    assert run(checker, monkeypatch, tmp_path, *args, start=start, live=None) == 1
    out = capsys.readouterr().out
    assert f"problem: {problem}" in out
    assert out.splitlines()[-1].startswith("STOP: ")


def test_a_checker_removed_before_the_end_is_a_reason(
    tmp_path, monkeypatch, capsys, checker
):
    digests = iter(["ran"])

    def removed():
        if (digest := next(digests, None)) is None:
            raise FileNotFoundError(2, "No such file or directory")
        return digest

    monkeypatch.setattr(checker, "checker_digest", removed)
    monkeypatch.setattr(checker, "backtest_scores", backtest_from())
    fresh = tmp_path / "fresh"
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly") == 1
    assert (
        "problem: this checker's source could not be read again: [Errno 2] No such"
        " file or directory"
    ) in capsys.readouterr().out
    assert not (fresh / "elect_fits_identities.json").exists()


@pytest.mark.parametrize(
    ("before", "after", "identity"),
    [
        ("min_hour_coverage = 0.8", "min_hour_coverage = 0.7", "config"),
        ("[dataset]", "[promotion]\nalpha = 0.2\n\n[dataset]", "election"),
        (
            "[dataset]",
            '[promotion]\nrule = "seq_mcs"\n\n[dataset]',
            "deployed_election",
        ),
    ],
)
def test_a_config_changed_during_the_run_stops(
    tmp_path, monkeypatch, capsys, checker, before, after, identity
):
    """A config replaced during the fits left a PROCEED and a receipt for
    settings no longer deployed; the score identity leaves ``[promotion]``
    out, so an election-only edit needs the election identity, and the
    experiment's fixed ``mcs`` hid a change of the deployed rule, which
    needs the deployed one (2026-12-18 review)."""
    write_config(tmp_path)
    config = tmp_path / "config.toml"
    monkeypatch.chdir(tmp_path)
    current = checker.run_identities(checker.load_config(config), "d")

    def edited_meanwhile(_config, _product, _matrix):
        text = config.read_text()
        assert text.count(before) == 1
        config.write_text(text.replace(before, after))
        return fits(identity=current)

    monkeypatch.setattr(checker, "backtest_scores", edited_meanwhile)
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    assert run(checker, monkeypatch, tmp_path, *args, real_identities=True) == 1
    out = capsys.readouterr().out
    assert f"problem: the {identity} identity changed during the run" in out
    assert not (fresh / "elect_fits_identities.json").exists()


def test_a_config_link_moved_to_another_checkout_stops(
    tmp_path, monkeypatch, capsys, checker
):
    """Two checkouts with the same config and different datasets: the link
    moved to the second during the fits, and the run approved the first's
    dataset, because both configs read alike (2026-12-18 review). A config
    path that names another file at the end stops the run."""
    start = on_the_live_dataset(checker, monkeypatch, tmp_path)
    write_config(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.toml").write_text((tmp_path / "config.toml").read_text())
    assert publish(other / "data", value=2) != start
    link = tmp_path / "link.toml"
    link.symlink_to(tmp_path / "config.toml")
    backtest = checker.backtest_scores

    def moved_meanwhile(config, product, matrix):
        staged = tmp_path / "link.staged"
        staged.symlink_to(other / "config.toml")
        staged.replace(link)
        return backtest(config, product, matrix)

    monkeypatch.setattr(checker, "backtest_scores", moved_meanwhile)
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    code = run(
        checker,
        monkeypatch,
        tmp_path,
        *args,
        start=start,
        live=None,
        config="link.toml",
    )
    out = capsys.readouterr().out
    assert code == 1, out
    assert f"config   {link} -> {tmp_path / 'config.toml'}" in out
    assert (
        f"problem: the config path {link} now names {other / 'config.toml'},"
        f" not {tmp_path / 'config.toml'}"
    ) in out
    assert not (fresh / "elect_fits_identities.json").exists()


@pytest.mark.parametrize("alike", [True, False])
def test_a_config_link_moved_just_before_the_reread_stops(
    tmp_path, monkeypatch, capsys, checker, alike
):
    """Moved after the target check and before the final read, the link
    passed: only the first target was read, and it had not changed
    (2026-12-18 review). Both paths are read, and the target is checked
    again after the reads, which a config that reads alike needs."""
    start = on_the_live_dataset(checker, monkeypatch, tmp_path)
    write_config(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    text = (tmp_path / "config.toml").read_text()
    if not alike:
        text = text.replace("[dataset]", "[promotion]\nalpha = 0.2\n\n[dataset]")
    (other / "config.toml").write_text(text)
    publish(other / "data", value=2)
    link = tmp_path / "link.toml"
    link.symlink_to(tmp_path / "config.toml")
    monkeypatch.chdir(tmp_path)
    current = checker.run_identities(checker.load_config(link), start)
    monkeypatch.setattr(checker, "backtest_scores", backtest_from(current))
    load = checker.load_config
    reads: list[Path] = []

    def moved_before_the_reread(path):
        reads.append(Path(path))
        if len(reads) == 2:  # the first read after the fits
            staged = tmp_path / "link.staged"
            staged.symlink_to(other / "config.toml")
            staged.replace(link)
        return load(path)

    monkeypatch.setattr(checker, "load_config", moved_before_the_reread)
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    code = run(
        checker,
        monkeypatch,
        tmp_path,
        *args,
        start=start,
        live=None,
        config="link.toml",
        real_identities=True,
    )
    out = capsys.readouterr().out
    assert code == 1, out
    assert link in reads[1:]
    problems = [line for line in out.splitlines() if line.startswith("problem:")]
    if alike:
        assert problems == [
            f"problem: the config path {link} now names {other / 'config.toml'},"
            f" not {tmp_path / 'config.toml'}, whose checkout's dataset the run"
            " verified"
        ]
    else:
        assert problems, out
        assert all(f"changed during the run at {link}:" in line for line in problems)
        assert any("the election identity" in line for line in problems)
    assert not (fresh / "elect_fits_identities.json").exists()


def test_the_receipt_names_the_election_settings(tmp_path, monkeypatch, checker):
    write_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    current = checker.run_identities(checker.load_config(tmp_path / "config.toml"), "d")
    monkeypatch.setattr(checker, "backtest_scores", backtest_from(current))
    fresh = tmp_path / "fresh"
    args = ("--out", str(fresh), "hourly")
    assert run(checker, monkeypatch, tmp_path, *args, real_identities=True) == 0
    receipt = json.loads((fresh / "elect_fits_identities.json").read_text())
    assert receipt["identities"] == current
    assert set(current) == {
        "dataset",
        "config",
        "election",
        "code",
        "deployed_election",
    }


def test_a_receipt_that_cannot_be_written_is_a_reason(
    tmp_path, monkeypatch, capsys, checker
):
    """A full disk at the receipt raised a traceback after the fits, not the
    documented STOP (2026-12-18 review)."""

    def full(_directory, _receipt):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checker, "write_receipt", full)
    monkeypatch.setattr(checker, "backtest_scores", backtest_from())
    fresh = tmp_path / "fresh"
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly") == 1
    out = capsys.readouterr().out
    assert (
        "problem: the receipt could not be written: [Errno 28] No space left on device"
    ) in out
    assert out.splitlines()[-1].startswith("STOP: ")


def test_the_digest_names_the_bytes_that_run(tmp_path, checker):
    """Python loaded the script before ``main`` read it, so a replacement in
    between was named in a receipt the original code wrote (2026-12-18
    review): the bytes digested are the bytes executed."""
    script = tmp_path / "stand_in.py"
    script.write_text(
        "def main(argv, *, checker):\n    return list(argv), checker, 'stand-in'\n"
    )
    assert checker.run_pinned(script, ["--x"]) == (
        ["--x"],
        hashlib.sha256(script.read_bytes()).hexdigest(),
        "stand-in",
    )


def test_the_script_runs_pinned_from_the_command_line():
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_precip_cutover.py"
    done = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "--scores" in done.stdout


def test_the_receipt_names_the_checker_that_ran(tmp_path, monkeypatch, capsys, checker):
    """The digest was read again for the receipt, so replacing the script
    during a fit named the replacement, which the process never ran
    (2026-12-18 review). The run stops instead."""
    digests = iter(["ran", "replaced"])
    monkeypatch.setattr(checker, "checker_digest", lambda: next(digests, "replaced"))
    monkeypatch.setattr(checker, "backtest_scores", backtest_from())
    fresh = tmp_path / "fresh"
    assert run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly") == 1
    out = capsys.readouterr().out
    assert "checker  ran" in out
    assert "problem: this checker's source changed during the run" in out
    assert not (fresh / "elect_fits_identities.json").exists()


def test_missing_saved_scores_stop(tmp_path, monkeypatch, checker, capsys):
    saved = tmp_path / "saved"
    save(saved)
    assert run(checker, monkeypatch, tmp_path, "--scores", str(saved), "daily") == 1
    out = capsys.readouterr().out
    assert f"problem: no saved daily scores in {saved}" in out


@pytest.mark.parametrize("held", [False, True])
def test_new_scores_need_a_new_destination(
    tmp_path, monkeypatch, checker, capsys, held
):
    """A receipt written into a directory of older scores labelled them with
    the new identities (2026-12-18 review); an empty directory is no
    exclusive claim either."""
    old = tmp_path / "old"
    if held:
        save(old)
    else:
        old.mkdir()
    before = sorted(old.iterdir())
    assert run(checker, monkeypatch, tmp_path, "--out", str(old), "hourly") == 1
    assert "already exists; give a new directory" in capsys.readouterr().err
    assert sorted(old.iterdir()) == before


def test_a_destination_claimed_meanwhile_is_refused(
    tmp_path, monkeypatch, checker, capsys
):
    fresh = tmp_path / "fresh"

    def claimed(_config):
        fresh.mkdir()
        return snapshot(checker)

    write_config(tmp_path)
    monkeypatch.setattr(checker, "verified_inputs", claimed)
    monkeypatch.chdir(tmp_path)
    argv = ["--config", str(tmp_path / "config.toml"), "--out", str(fresh)]
    assert checker.main(argv) == 1
    assert "already exists" in capsys.readouterr().err
    assert list(fresh.iterdir()) == []


def test_the_receipt_is_written_last_and_atomically(tmp_path, monkeypatch, checker):
    fresh = tmp_path / "fresh"
    monkeypatch.setattr(checker, "backtest_scores", backtest_from(failing=("daily",)))
    with pytest.raises(OSError, match="matrix unreadable"):
        run(checker, monkeypatch, tmp_path, "--out", str(fresh), "hourly", "daily")
    assert not (fresh / "elect_fits_identities.json").exists()
    writes = []
    publish = checker.atomic_write_text

    def atomic(text, path):
        writes.append(sorted(item.name for item in path.parent.iterdir()))
        publish(text, path)

    monkeypatch.setattr(checker, "atomic_write_text", atomic)
    complete = written(checker, monkeypatch, tmp_path, "complete")
    names = ["elect_fits_hourly_residual.parquet", "elect_fits_hourly_served.parquet"]
    assert writes == [names]
    deployed = checker.election_identity(checker.load_config(tmp_path / "config.toml"))
    assert json.loads((complete / "elect_fits_identities.json").read_text()) == {
        "identities": {**CURRENT, "deployed_election": deployed},
        "checker": checker.checker_digest(),
        "products": ["hourly"],
        "files": {name: digest(complete / name) for name in names},
    }


@pytest.mark.parametrize(
    ("dataset", "reason"),
    [
        ({}, "the live dataset has no manifest"),
        (
            {"hourly_matrix_live.parquet": b"PAR1"},
            "live dataset files exist without a manifest",
        ),
    ],
)
def test_an_unverified_dataset_stops_before_scoring(
    tmp_path, monkeypatch, capsys, checker, dataset, reason
):
    """Matrices read apart from the manifest, or with none, let a receipt
    name a dataset other than the one scored (2026-12-18 review)."""
    write_config(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for name, blob in dataset.items():
        (data / name).write_bytes(blob)
    monkeypatch.setattr(checker, "backtest_scores", backtest_from())
    monkeypatch.chdir(tmp_path)
    fresh = tmp_path / "fresh"
    argv = ["--config", str(tmp_path / "config.toml"), "--out", str(fresh)]
    assert checker.main(argv) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[-1].startswith("STOP: ")
    assert reason in out
    assert not fresh.exists()


def test_a_destination_or_saved_scores_is_required(checker, capsys):
    with pytest.raises(SystemExit):
        checker.parse_args(["--config", "config.toml"])
    assert "one of the arguments --out --scores is required" in capsys.readouterr().err
    args = checker.parse_args(["--config", "config.toml", "--out", "scores"])
    assert args.products == ["hourly", "daily"]
