"""Cutover check: elect precipitation under each damped alpha fit (read-only).

The damped precipitation blend keeps its residual alpha fit because, on the
2026-12-16 replay, fitting the served expression instead moved a served
election to a method with a higher MAE (hourly 48-96 h). That replay used the
pre-cutover providers, so the runbook (docs/launchd/runtime-cutover.md)
re-runs it on the rebuilt dataset:

    nice -n 10 env POLARS_MAX_THREADS=4 uv run python \\
      scripts/check_precip_cutover.py --config <workspace>/config.toml \\
      --out <new scratch dir> [hourly] [daily]

It reads the live matrices once, under the dataset lock, and only when every
file matches the one manifest that names the dataset (a dataset without a
manifest names nothing, so it stops). For each product it backtests the rain
amount (precip_mm / precip_sum_mm) with every registered method, once as
built (residual fit) and once with the damped blend fitted to the served
expression, and writes both score sets into --out, a directory this run
creates. Every score row must carry the current dataset, config and code
identities. Only then does it write ``elect_fits_identities.json``, last and
atomically: those identities, this script's own digest, the products, and
the SHA-256 of every score file it wrote. ``--scores DIR`` re-elects from an
earlier run's files, without backtesting, reading each file's bytes once and
parsing exactly the bytes it checked against the receipt. It elects every
slice under ``mcs`` with the configured references and prints the
identities, the elected method and gate reason per slice (fallbacks
included), each choice's MAE on the cases both fits scored, and the verdict:

  PROCEED  every served hourly rain slice (each hourly bucket starting
           before HOURLY_HORIZON_HOURS) was elected by both fits on shared
           cases, and the served-expression fit moves at least one of them
           to a method with a higher shared-case MAE (the agreed veto holds);
  STOP     the live dataset is unverified, a served hourly slice is missing
           from either fit, a fit elects nothing for it, the fits share no
           cases for it, a score row or the receipt names other identities,
           a score file differs from the bytes its receipt recorded, another
           version of this script wrote the scores, the receipt does not
           cover a product, or no hourly election moved (exit 1).
  UNCHECKED  the rule passes on saved scores that carry no receipt, so
           nothing binds the files to this script's fit (exit 2); only a
           run with --out, or saved scores whose receipt matches, can
           PROCEED (exit 0).

Iterating only the slices the fits emitted passed a run holding 48-96 h
alone (2026-12-18 review), so the served hourly set is required. Daily slices
are printed for the record and never decide: they score raw daily amounts,
while readers receive amounts reconciled with the hourly path
(docs/methods/combination.md).

Writes only under --out (and takes the dataset's lock file); --scores writes
nothing there.
"""

import argparse
import dataclasses
import hashlib
import io
import json
import os
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple, Self
from unittest.mock import patch

import numpy as np
import polars as pl

from grounded_weather_forecast.backtest.engine import BacktestRequest, run_backtest
from grounded_weather_forecast.blenders import damped
from grounded_weather_forecast.blenders.combine import GroundedEqualWeight
from grounded_weather_forecast.blenders.damped import DampedBlend
from grounded_weather_forecast.blenders.orographic import OROGRAPHIC_METHOD_ID
from grounded_weather_forecast.blenders.registry import available_methods
from grounded_weather_forecast.config import Config, config_fingerprint, load_config
from grounded_weather_forecast.contracts import (
    DAILY_VARIABLES,
    HOURLY_VARIABLES,
    SupervisedSlice,
)
from grounded_weather_forecast.evaluation import code_identity, election_identity
from grounded_weather_forecast.leads import (
    DAILY_BUCKETS,
    HOURLY_BUCKETS,
    HOURLY_HORIZON_HOURS,
)
from grounded_weather_forecast.reports.leaderboard import (
    leaderboard,
    slice_winners,
    union_references,
)
from grounded_weather_forecast.serve.dataset_snapshot import (
    DatasetIntegrityError,
    LiveDatasetSnapshot,
    held_live_dataset,
    load_live_snapshot,
)
from grounded_weather_forecast.serve.selection import _pool_sibling_scores
from grounded_weather_forecast.storage import atomic_write_text

DAMPED = "damped_grounded_equal_weight"
KEY = ["fold_origin", "issue_time", "valid_time", "lead_hours"]
AMOUNT = {"hourly": "precip_mm", "daily": "precip_sum_mm"}
FITS = ("residual", "served")
IDENTITIES = "elect_fits_identities.json"
# The identity each score row carries, by the name the receipt gives it.
ROW_IDENTITIES = {
    "dataset": "dataset_fingerprint",
    "config": "config_fingerprint",
    "code": "code_version",
}

type SliceKey = tuple[str, str, str]
type Election = tuple[str | None, str | None]
type Fits = tuple[pl.DataFrame, pl.DataFrame]


class SliceResult(NamedTuple):
    """One slice as each fit elected it, and the choices' shared-case MAE."""

    key: SliceKey
    residual: Election | None
    served: Election | None
    maes: tuple[float, float, int] | None


@dataclasses.dataclass(frozen=True, slots=True)
class Verdict:
    """``unchecked`` says why the scores' identities could not be compared
    with the current ones; the rule alone then cannot ``PROCEED``."""

    vetoes: tuple[str, ...]
    problems: tuple[str, ...]
    notes: tuple[str, ...]
    unchecked: str | None = None

    @property
    def holds(self) -> bool:
        """Whether the rule passes on these scores."""
        return not self.problems and bool(self.vetoes)

    @property
    def proceed(self) -> bool:
        return self.holds and self.unchecked is None

    @property
    def exit_code(self) -> int:
        """0 ``PROCEED``, 1 ``STOP``, 2 ``UNCHECKED``."""
        if self.proceed:
            return 0
        return 2 if self.holds else 1

    @property
    def summary(self) -> str:
        if self.proceed:
            return (
                "PROCEED: the served-expression fit worsens at least one hourly"
                " election; keep the residual fit"
            )
        if self.holds:
            return (
                "UNCHECKED: the rule would proceed, but"
                f" {self.unchecked}; run the check with --out"
            )
        reasons = self.problems or ("no hourly election moved to a higher MAE",)
        return "STOP: " + "; ".join(reasons)


def required_slices(product: str) -> tuple[SliceKey, ...]:
    """The rain slices serving elects for ``product``."""
    if product == "hourly":
        buckets = [b for b in HOURLY_BUCKETS if b.lo < HOURLY_HORIZON_HOURS]
    else:
        buckets = list(DAILY_BUCKETS)
    return tuple((product, AMOUNT[product], bucket.label) for bucket in buckets)


def _slice_problem(result: SliceResult) -> str | None:
    label = ".".join(result.key)
    for fit, election in zip(FITS, (result.residual, result.served), strict=True):
        if election is None:
            return f"{label}: missing from the {fit} fit"
        if election[0] is None:
            return f"{label}: the {fit} fit elected nothing"
    if result.maes is None:
        return f"{label}: no shared cases"
    return None


def _moved(result: SliceResult) -> str | None:
    """The election the served fit moved to a higher shared-case MAE."""
    if result.residual is None or result.served is None or result.maes is None:
        return None
    (left, _), (right, _) = result.residual, result.served
    before, after, _ = result.maes
    if left != right and after > before + 1e-12:
        return f"{'.'.join(result.key)}: {left} {before:.4f} -> {right} {after:.4f}"
    return None


def verdict(
    results: Mapping[str, Mapping[SliceKey, SliceResult]],
    *,
    problems: Sequence[str] = (),
    unchecked: str | None = None,
) -> Verdict:
    """The decision, from each checked product's slices; only hourly decides.

    ``problems`` come from outside the slices (identities, missing files).
    """
    vetoes: list[str] = []
    found_problems: list[str] = []
    notes: list[str] = []
    if "hourly" not in results:
        found_problems.append("the hourly product was not checked")
    for product, slices in results.items():
        found = found_problems if product == "hourly" else notes
        moved = vetoes if product == "hourly" else notes
        for key in required_slices(product):
            result = slices.get(key, SliceResult(key, None, None, None))
            if (problem := _slice_problem(result)) is not None:
                found.append(problem)
            elif (change := _moved(result)) is not None:
                moved.append(change)
    return Verdict(tuple(vetoes), (*found_problems, *problems), tuple(notes), unchecked)


def served_losses(
    base: np.ndarray, climatology: np.ndarray, truth: np.ndarray
) -> list[float]:
    return [
        float(
            np.mean(np.abs(damped._damp(a, base, climatology, keep_zero=True) - truth))
        )
        for a in damped._ALPHA_GRID
    ]


class ServedExpression(DampedBlend):
    def fit(self, train: SupervisedSlice) -> Self:
        with patch.object(damped, "_residual_losses", served_losses):
            return super().fit(train)


def identities(config: Config, dataset: str) -> dict[str, str]:
    """``dataset`` is the fingerprint of the snapshot the run verified.
    ``config`` names what scores a row; ``election`` what elects from the
    scores (``[promotion]``, the pins and the selection code), which the
    score identity leaves out by design (2026-12-18 review)."""
    return {
        "dataset": dataset,
        "config": config_fingerprint(config),
        "election": election_identity(config),
        "code": code_identity(),
    }


def cutover(config: Config) -> Config:
    """``config`` electing under ``mcs``, as the cutover experiment does."""
    return dataclasses.replace(
        config, promotion=dataclasses.replace(config.promotion, rule="mcs")
    )


def run_identities(deployed: Config, dataset: str) -> dict[str, str]:
    """The run's identities: those of the experiment (``identities`` of the
    config electing under ``mcs``), and the election identity of the config
    as deployed, whose rule production selection reads. Forcing ``mcs``
    before both hid an edit of the deployed rule (2026-12-18 review)."""
    return {
        **identities(cutover(deployed), dataset),
        "deployed_election": election_identity(deployed),
    }


def checker_digest() -> str:
    """This script's own bytes: the served-expression fit lives here, outside
    the package that ``code_identity`` names (2026-12-18 review)."""
    return _digest(Path(__file__).read_bytes())


def committed(
    config: Config,
    config_paths: tuple[Path, Path],
    current: Mapping[str, str],
    checker: str,
    commit: Callable[[], None],
) -> list[str]:
    """What changed while the run fitted; ``commit`` runs only when nothing
    did, under the publication lock.

    The verdict and the receipt stand only for the dataset still live and
    the code that ran. Without this, a rebuild during the fits left every
    row naming the superseded snapshot and the run said PROCEED for it
    (2026-12-18 review). The dataset is verified file by file against its
    manifest, as at the start, and the lock is held through the commit: a
    fingerprint read alone passed a half-published dataset, and a release
    before the receipt let a newer one publish in between (2026-12-18
    review). The config is read again too (``config_changes``). Every
    failure is a reason to stop, never a traceback, a receipt that cannot
    be written included (2026-12-18 review).
    """
    with ExitStack() as held:
        try:
            live = held.enter_context(held_live_dataset(config))
        except (DatasetIntegrityError, OSError) as error:
            return [f"the live dataset could not be verified again: {error}"]
        problems = [
            *changes(current, live, checker),
            *config_changes(config_paths, current),
        ]
        if not problems:
            try:
                commit()
            except OSError as error:
                problems.append(f"the receipt could not be written: {error}")
        return problems


def config_changes(
    config_paths: tuple[Path, Path], current: Mapping[str, str]
) -> list[str]:
    """How the config now differs from the one the run checked:
    ``config_paths`` is the ``--config`` path as given and the file it named
    at the start, whose checkout's dataset was verified.

    Replaced during the fits, the config left a PROCEED and a receipt for
    settings no longer deployed (2026-12-18 review). A symlink retargeted
    during them names another checkout, whose dataset the run never
    verified, even when its config reads the same: comparing identities
    alone approved the first checkout's dataset after the link named the
    second (2026-12-18 review), so a changed target is itself a reason.
    Both are read again, the path as given too: reading only the first
    target missed a switch made just before it (2026-12-18 review).
    """
    given, resolved = config_paths
    if problems := retargeted(given, resolved):
        return problems
    for path in dict.fromkeys((given, resolved)):
        try:
            reread = run_identities(load_config(path), current["dataset"])
        except (OSError, ValueError, TypeError, KeyError) as error:
            problems.append(f"the config at {path} could not be read again: {error}")
            continue
        problems.extend(
            f"the {name} identity changed during the run at {path}:"
            f" {current.get(name)} is no longer the config's ({reread.get(name)} is)"
            for name in ("config", "election", "deployed_election")
            if reread.get(name) != current.get(name)
        )
    # Where the path leads is checked again after the reads: switched just
    # before them, to a config that reads alike, the run passed (2026-12-18
    # review). A switch after this check, before the receipt, is not seen.
    return problems or retargeted(given, resolved)


def retargeted(given: Path, resolved: Path) -> list[str]:
    """Why ``given`` no longer names ``resolved``, if it does not."""
    try:
        if (named := given.resolve(strict=True)) != resolved:
            return [
                f"the config path {given} now names {named}, not {resolved},"
                " whose checkout's dataset the run verified"
            ]
    except (OSError, RuntimeError) as error:
        return [f"the config path {given} could not be resolved again: {error}"]
    return []


def changes(current: Mapping[str, str], live: str, checker: str) -> list[str]:
    """How the live dataset and this script differ from the run's."""
    problems: list[str] = []
    if live != current["dataset"]:
        problems.append(
            f"the live dataset changed during the run: {current['dataset']}"
            f" is no longer live ({live} is)"
        )
    try:
        unchanged = checker_digest() == checker
    except OSError as error:
        problems.append(f"this checker's source could not be read again: {error}")
    else:
        if not unchanged:
            problems.append("this checker's source changed during the run")
    return problems


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def verified_inputs(config: Config) -> LiveDatasetSnapshot | str:
    """The live matrices, read under the dataset lock and matched to one
    manifest, or why they cannot stand for a named dataset.

    Reading the matrices and the manifest apart let a run score one dataset
    and name another, and a missing manifest named ``unknown``
    (2026-12-18 review).
    """
    try:
        snapshot = load_live_snapshot(config)
    except (DatasetIntegrityError, OSError) as error:
        return f"the live dataset could not be verified: {error}"
    if snapshot.fingerprint == "unknown":
        return "the live dataset has no manifest, so nothing names what is scored"
    return snapshot


def score_name(product: str, fit: str) -> str:
    return f"elect_fits_{product}_{fit}.parquet"


def backtest_scores(config: Config, product: str, matrix: pl.DataFrame) -> Fits:
    daily = product == "daily"
    spec = next(
        v
        for v in (DAILY_VARIABLES if daily else HOURLY_VARIABLES)
        if v.name == AMOUNT[product]
    )
    methods = tuple(
        m
        for m in available_methods()
        if m != OROGRAPHIC_METHOD_ID or config.orographic_prior is not None
    )
    residual = run_backtest(
        matrix, BacktestRequest(variables=(spec,), methods=methods, daily=daily), config
    )
    served_damped = run_backtest(
        matrix,
        BacktestRequest(variables=(spec,), methods=(DAMPED,), daily=daily),
        config,
        factories={DAMPED: lambda: ServedExpression(GroundedEqualWeight, DAMPED)},
    )
    served = pl.concat(
        [
            residual.filter(pl.col("method_id") != DAMPED),
            served_damped.select(residual.columns),
        ]
    )
    return residual, served


def write_scores(scores: pl.DataFrame, path: Path) -> str:
    """Write ``scores`` as a new file; the digest of exactly those bytes."""
    buffer = io.BytesIO()
    scores.write_parquet(buffer)
    blob = buffer.getvalue()
    with path.open("xb") as handle:
        handle.write(blob)
    return _digest(blob)


def row_problems(
    scores: pl.DataFrame, current: Mapping[str, str], label: str
) -> list[str]:
    """Each score row names the dataset, config and code that produced it;
    a saved file from another dataset passed on its receipt alone
    (2026-12-18 review)."""
    if scores.is_empty():
        return []  # nothing to reject; missing hourly slices stop the run
    problems: list[str] = []
    for name, column in ROW_IDENTITIES.items():
        if column not in scores.columns:
            problems.append(f"{label} carries no {column}")
            continue
        found = sorted(str(value) for value in scores[column].unique().to_list())
        if found != [current[name]]:
            problems.append(
                f"{label} ran under {column} {', '.join(found) or 'none'},"
                f" not {current[name]}"
            )
    return problems


def elect(scores: pl.DataFrame, config: Config) -> dict[SliceKey, Election]:
    references = union_references(config.promotion)
    slices: dict[SliceKey, pl.DataFrame] = {
        (str(key[0]), str(key[1]), str(key[2])): frame
        for key, frame in scores.partition_by(
            ["product", "variable", "lead_bucket"], as_dict=True
        ).items()
    }
    elected: dict[SliceKey, Election] = {}
    for key, frame in sorted(slices.items()):
        winners = slice_winners(
            leaderboard(frame, references=references),
            scores=_pool_sibling_scores(key, frame, slices),
            rule="mcs",
            alpha=config.promotion.alpha,
            promotion=config.promotion,
        )
        row = winners.row(0, named=True) if not winners.is_empty() else {}
        elected[key] = (row.get("method_id"), row.get("gate"))
    return elected


def shared_mae(
    residual: pl.DataFrame, served: pl.DataFrame, key: SliceKey, left: str, right: str
) -> tuple[float, float, int] | None:
    def rows(scores: pl.DataFrame, method: str) -> pl.DataFrame:
        return scores.filter(
            (pl.col("lead_bucket") == key[2])
            & (pl.col("method_id") == method)
            & pl.col("y_pred").is_finite()
            & pl.col("y_true").is_finite()
        ).select(*KEY, "y_pred", "y_true")

    joined = rows(residual, left).join(rows(served, right), on=KEY, suffix="_served")
    if joined.is_empty():
        return None
    left_mae = (joined["y_pred"] - joined["y_true"]).abs().mean()
    right_mae = (joined["y_pred_served"] - joined["y_true_served"]).abs().mean()
    if not isinstance(left_mae, (int, float)) or not isinstance(
        right_mae, (int, float)
    ):
        return None
    return float(left_mae), float(right_mae), joined.height


def compare(
    residual: pl.DataFrame, served: pl.DataFrame, config: Config, product: str
) -> dict[SliceKey, SliceResult]:
    """Every required or elected slice of ``product``, under both fits."""
    fits = {"residual": elect(residual, config), "served": elect(served, config)}
    # Lead order for the served slices, then any other the fits elected.
    order = {key: place for place, key in enumerate(required_slices(product))}
    keys = {*order, *fits["residual"], *fits["served"]}
    results: dict[SliceKey, SliceResult] = {}
    for key in sorted(keys, key=lambda key: (order.get(key, len(order)), key)):
        left, right = fits["residual"].get(key), fits["served"].get(key)
        maes = None
        if left is not None and right is not None and None not in (left[0], right[0]):
            maes = shared_mae(residual, served, key, str(left[0]), str(right[0]))
        results[key] = SliceResult(key, left, right, maes)
    return results


def _cell(election: Election | None) -> str:
    return "missing" if election is None else f"{election[0]} ({election[1]})"


def print_table(product: str, results: Mapping[SliceKey, SliceResult]) -> None:
    print(f"\n## {product} (rule mcs, configured references)")
    print(
        "| slice | residual fit elects (gate) | served fit elects (gate)"
        " | shared-case MAE residual → served | n |"
    )
    print("|---|---|---|---|---|")
    for key, result in results.items():
        mae, n = "—", 0
        if result.maes is not None:
            mae, n = f"{result.maes[0]:.4f} → {result.maes[1]:.4f}", result.maes[2]
        print(
            f"| {'.'.join(key)} | {_cell(result.residual)} | {_cell(result.served)}"
            f" | {mae} | {n} |"
        )


class Receipt(NamedTuple):
    """What a run with ``--out`` recorded beside its scores, written last."""

    identities: dict[str, str]
    checker: str
    products: tuple[str, ...]
    files: dict[str, str]


def write_receipt(directory: Path, receipt: Receipt) -> None:
    payload = {
        "identities": receipt.identities,
        "checker": receipt.checker,
        "products": list(receipt.products),
        "files": receipt.files,
    }
    atomic_write_text(json.dumps(payload, indent=2) + "\n", directory / IDENTITIES)


def read_receipt(directory: Path) -> Receipt | None:
    """The receipt, ``None`` without one; ``ValueError`` for anything this
    script did not write, earlier formats included."""
    path = directory / IDENTITIES
    try:
        payload = json.loads(path.read_bytes())
    except (FileNotFoundError,):  # noqa: B013 -- project convention
        return None
    try:
        return Receipt(
            identities={str(k): str(v) for k, v in payload["identities"].items()},
            checker=str(payload["checker"]),
            products=tuple(str(product) for product in payload["products"]),
            files={str(k): str(v) for k, v in payload["files"].items()},
        )
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path} is not a receipt this checker writes") from error


def receipt_problems(
    directory: Path,
    products: Sequence[str],
    current: Mapping[str, str],
    checker: str,
) -> tuple[Receipt | None, list[str], str | None]:
    """The receipt, what keeps it from standing for the current run, and why
    the scores are unchecked when there is none."""
    try:
        receipt = read_receipt(directory)
    except (OSError, ValueError) as error:
        return None, [f"unreadable receipt: {error}"], None
    if receipt is None:
        return None, [], f"the saved scores carry no {IDENTITIES}"
    problems: list[str] = []
    if receipt.identities != dict(current):
        problems.append(
            f"the saved scores ran under other identities: {receipt.identities}"
        )
    if receipt.checker != checker:
        problems.append("another version of this checker wrote the saved scores")
    problems.extend(
        f"the saved scores' receipt does not cover {product}"
        for product in products
        if product not in receipt.products
    )
    return receipt, problems, None


def saved_fits(
    directory: Path, product: str, receipt: Receipt | None, problems: list[str]
) -> Fits | None:
    """Both fits' saved scores, each parsed from the bytes checked against
    the receipt: replacing a file after the receipt was written turned it
    into a different run's evidence (2026-12-18 review)."""
    frames: list[pl.DataFrame] = []
    for fit in FITS:
        name = score_name(product, fit)
        try:
            blob = (directory / name).read_bytes()
        except (FileNotFoundError,):  # noqa: B013 -- project convention
            problems.append(f"no saved {product} scores in {directory}")
            return None
        if receipt is not None and receipt.files.get(name) != _digest(blob):
            problems.append(f"{name} differs from the bytes its receipt recorded")
            return None
        frames.append(pl.read_parquet(io.BytesIO(blob)))
    return frames[0], frames[1]


def new_fits(
    config: Config,
    snapshot: LiveDatasetSnapshot,
    product: str,
    out: Path,
    files: dict[str, str],
) -> Fits:
    """Both fits' scores on the verified matrix, written into ``out``; each
    file's digest goes into ``files``."""
    matrix = snapshot.daily if product == "daily" else snapshot.hourly
    fits = backtest_scores(config, product, matrix)
    for fit, scores in zip(FITS, fits, strict=True):
        files[score_name(product, fit)] = write_scores(
            scores, out / score_name(product, fit)
        )
    return fits


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--out", type=Path, help="write score files here")
    source.add_argument("--scores", type=Path, help="re-elect saved score files")
    # A list default is checked against ``choices`` as one value, so the
    # default is filled in after parsing.
    parser.add_argument("products", nargs="*", choices=sorted(AMOUNT))
    args = parser.parse_args(argv)
    args.products = args.products or ["hourly", "daily"]
    return args


def checked_scores(
    config: Config,
    current: Mapping[str, str],
    products: Sequence[str],
    source: Path,
    snapshot: LiveDatasetSnapshot | None,
    checker: str,
    config_paths: tuple[Path, Path],
) -> tuple[dict[str, dict[SliceKey, SliceResult]], list[str], str | None]:
    """Elect every product's slices from new scores (with ``snapshot``) or
    saved ones (without). ``checker`` is this script's digest, taken before
    the fits. The receipt is written only for new scores whose every row
    names the current identities, and only while those identities and the
    checker are still current (``committed``)."""
    receipt, problems, unchecked = (
        receipt_problems(source, products, current, checker)
        if snapshot is None
        else (None, [], None)
    )
    files: dict[str, str] = {}
    results: dict[str, dict[SliceKey, SliceResult]] = {}
    for product in products:
        fits = (
            saved_fits(source, product, receipt, problems)
            if snapshot is None
            else new_fits(config, snapshot, product, source, files)
        )
        if fits is None:
            continue
        for fit, scores in zip(FITS, fits, strict=True):
            problems.extend(row_problems(scores, current, score_name(product, fit)))
        results[product] = compare(*fits, config, product)
        print_table(product, results[product])

    def commit() -> None:
        if snapshot is not None and not problems:
            write_receipt(
                source, Receipt(dict(current), checker, tuple(products), files)
            )

    problems.extend(committed(config, config_paths, current, checker, commit))
    return results, problems, unchecked


def _claim(directory: Path) -> str | None:
    """Create ``directory`` for this run alone, or say why it cannot: a
    receipt must never describe files another run put there."""
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except (FileExistsError,):  # noqa: B013 -- project convention
        return f"{directory} already exists; give a new directory"
    return None


def run_pinned(script: Path, argv: Sequence[str]) -> int:
    """Run ``script``'s exact bytes, naming their digest.

    Python loaded the file before ``main`` could read it, so a replacement
    in between was named in a receipt the original code wrote (2026-12-18
    review). Everything but this function runs from the bytes digested.
    """
    blob = script.read_bytes()
    module = types.ModuleType(f"{script.stem}_pinned")
    module.__file__ = str(script)
    sys.modules[module.__name__] = module
    exec(compile(blob, str(script), "exec"), module.__dict__)  # noqa: S102 -- this script's own digested bytes
    return module.main(argv, checker=_digest(blob))


def main(argv: Sequence[str] | None = None, *, checker: str | None = None) -> int:
    """``checker`` is the digest of the bytes running (``run_pinned``);
    without one, the file's, read now."""
    args = parse_args(argv)
    checker = checker or checker_digest()
    # The path as given, and the file it names now: a symlink can be
    # retargeted, so both are read again at the end.
    given = args.config.absolute()
    config_path = given.resolve()
    reuse = args.scores is not None
    source: Path = (args.scores if reuse else args.out).resolve()
    if not reuse and source.exists():
        print(
            f"refused: {source} already exists; give a new directory", file=sys.stderr
        )
        return 1
    # Config paths are relative to the checkout, where the jobs run.
    os.chdir(config_path.parent)
    deployed = load_config(config_path)
    config = cutover(deployed)
    match verified_inputs(config):
        case str() as refusal:
            print(f"STOP: {refusal}")
            return 1
        case snapshot:
            pass
    current = run_identities(deployed, snapshot.fingerprint)
    # Saved scores need only the verified fingerprint; holding the matrices
    # too took --scores from 3.2 to 5.5 GB.
    inputs = None if reuse else snapshot
    del snapshot
    print(f"config   {given}" + (f" -> {config_path}" if config_path != given else ""))
    for name, value in current.items():
        print(f"{name:<8} {value}", flush=True)
    print(f"checker  {checker}")
    print(f"scores   {source} ({'re-elected' if reuse else 'written'})")
    if not reuse and (refusal := _claim(source)) is not None:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    results, problems, unchecked = checked_scores(
        config,
        current,
        list(dict.fromkeys(args.products)),
        source,
        inputs,
        checker,
        (given, config_path),
    )
    decision = verdict(results, problems=problems, unchecked=unchecked)
    print()
    for veto in decision.vetoes:
        print(f"veto: {veto}")
    for note in decision.notes:
        print(f"daily, informational: {note}")
    for problem in decision.problems:
        print(f"problem: {problem}")
    if decision.unchecked is not None:
        print(f"unchecked: {decision.unchecked}")
    print(decision.summary)
    return decision.exit_code


if __name__ == "__main__":
    sys.exit(run_pinned(Path(__file__), sys.argv[1:]))
