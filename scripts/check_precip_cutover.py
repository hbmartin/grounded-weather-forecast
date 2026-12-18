"""Cutover check: elect precipitation under each damped alpha fit (read-only).

The damped precipitation blend keeps its residual alpha fit because, on the
2026-12-16 replay, fitting the served expression instead moved a served
election to a method with a higher MAE (hourly 48-96 h). That replay used the
pre-cutover providers, so the runbook (docs/launchd/runtime-cutover.md)
re-runs it on the rebuilt dataset:

    nice -n 10 env POLARS_MAX_THREADS=4 uv run python \\
      scripts/check_precip_cutover.py --config <workspace>/config.toml \\
      --out <scratch dir> [hourly] [daily]

For each product it backtests the rain amount (precip_mm / precip_sum_mm)
with every registered method, once as built (residual fit) and once with the
damped blend fitted to the served expression, writes both score sets to
--out (a new or empty directory), then elects every slice under ``mcs`` with
the configured references. Once every product's scores are written under
unchanged identities, it records those identities and products last, in
``elect_fits_identities.json``. ``--scores DIR`` re-elects from score files
an earlier run wrote, without backtesting. It prints the identities, the
elected method and gate reason per slice (fallbacks included), each choice's
MAE on the cases both fits scored, and the verdict:

  PROCEED  every served hourly rain slice (each hourly bucket starting
           before HOURLY_HORIZON_HOURS) was elected by both fits on shared
           cases, and the served-expression fit moves at least one of them
           to a method with a higher shared-case MAE (the agreed veto holds);
  STOP     a served hourly slice is missing from either fit, a fit elects
           nothing for it, the fits share no cases for it, the two fits ran
           under different identities, saved scores ran under other
           identities or their receipt does not cover a product, or no
           hourly election moved (exit 1).
  UNCHECKED  the rule passes on saved scores that carry no receipt, so
           nothing says which dataset, config or code produced them
           (exit 2); only a run with --out, or saved scores whose receipt
           matches, can PROCEED (exit 0).

Iterating only the slices the fits emitted passed a run holding 48-96 h
alone (2026-12-18 review), so the served hourly set is required. Daily slices
are printed for the record and never decide: they score raw daily amounts,
while readers receive amounts reconciled with the hourly path
(docs/methods/combination.md).

Writes only under --out; --scores writes nothing.
"""

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Mapping, Sequence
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
from grounded_weather_forecast.dataset.matrix import matrix_path
from grounded_weather_forecast.evaluation import code_identity, dataset_fingerprint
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
from grounded_weather_forecast.serve.selection import _pool_sibling_scores

DAMPED = "damped_grounded_equal_weight"
KEY = ["fold_origin", "issue_time", "valid_time", "lead_hours"]
AMOUNT = {"hourly": "precip_mm", "daily": "precip_sum_mm"}
FITS = ("residual", "served")
IDENTITIES = "elect_fits_identities.json"

type SliceKey = tuple[str, str, str]
type Election = tuple[str | None, str | None]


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


def identities(config: Config) -> dict[str, str]:
    return {
        "dataset": dataset_fingerprint(config),
        "config": config_fingerprint(config),
        "code": code_identity(),
    }


def _score_path(directory: Path, product: str, fit: str) -> Path:
    return directory / f"elect_fits_{product}_{fit}.parquet"


def backtest_scores(
    config: Config, product: str, out: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    daily = product == "daily"
    spec = next(
        v
        for v in (DAILY_VARIABLES if daily else HOURLY_VARIABLES)
        if v.name == AMOUNT[product]
    )
    matrix = pl.read_parquet(matrix_path(config.dataset.dir, product, "live"))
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
    residual.write_parquet(_score_path(out, product, "residual"))
    served.write_parquet(_score_path(out, product, "served"))
    return residual, served


def _has_scores(directory: Path, product: str) -> bool:
    return all(_score_path(directory, product, fit).is_file() for fit in FITS)


def saved_scores(directory: Path, product: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    return (
        pl.read_parquet(_score_path(directory, product, "residual")),
        pl.read_parquet(_score_path(directory, product, "served")),
    )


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
    return (
        float((joined["y_pred"] - joined["y_true"]).abs().mean()),
        float((joined["y_pred_served"] - joined["y_true_served"]).abs().mean()),
        joined.height,
    )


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
    products: tuple[str, ...]


def write_receipt(directory: Path, receipt: Receipt) -> None:
    payload = {**receipt.identities, "products": list(receipt.products)}
    (directory / IDENTITIES).write_text(json.dumps(payload, indent=2) + "\n")


def read_receipt(directory: Path) -> Receipt | None:
    path = directory / IDENTITIES
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    products = tuple(payload.pop("products", ()))
    return Receipt({str(k): str(v) for k, v in payload.items()}, products)


def saved_problems(
    directory: Path, products: Sequence[str], current: Mapping[str, str]
) -> tuple[list[str], str | None]:
    """What keeps saved scores from standing for the current identities:
    the problems, and why their identities are unchecked."""
    problems = [
        f"no saved {product} scores in {directory}"
        for product in products
        if not _has_scores(directory, product)
    ]
    receipt = read_receipt(directory)
    if receipt is None:
        return problems, f"the saved scores carry no {IDENTITIES}"
    if receipt.identities != dict(current):
        problems.append(
            f"the saved scores ran under other identities: {receipt.identities}"
        )
    problems.extend(
        f"the saved scores' receipt does not cover {product}"
        for product in products
        if product not in receipt.products
    )
    return problems, None


def empty_destination(directory: Path) -> str | None:
    """Why ``directory`` cannot take a new run's scores: a receipt must never
    describe score files an earlier run left there."""
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        return f"{directory} is not an empty directory; give a new one"
    return None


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


def _checked_scores(
    config: Config,
    current: Mapping[str, str],
    products: Sequence[str],
    source: Path,
    *,
    reuse: bool,
) -> tuple[dict[str, dict[SliceKey, SliceResult]], list[str], str | None]:
    """Elect every product's slices from saved or new scores."""
    problems: list[str] = []
    unchecked = None
    if reuse:
        problems, unchecked = saved_problems(source, products, current)
    results: dict[str, dict[SliceKey, SliceResult]] = {}
    for product in products:
        if reuse and not _has_scores(source, product):
            continue
        residual, served = (
            saved_scores(source, product)
            if reuse
            else backtest_scores(config, product, source)
        )
        results[product] = compare(residual, served, config, product)
        print_table(product, results[product])
    if identities(config) != current:
        problems.append("identities changed between the fits")
    elif not reuse:
        write_receipt(source, Receipt(dict(current), tuple(products)))
    return results, problems, unchecked


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config.resolve()
    reuse = args.scores is not None
    source: Path = (args.scores if reuse else args.out).resolve()
    if not reuse and (refusal := empty_destination(source)) is not None:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    # Config paths are relative to the checkout, where the jobs run.
    os.chdir(config_path.parent)
    config = load_config(config_path)
    config = dataclasses.replace(
        config, promotion=dataclasses.replace(config.promotion, rule="mcs")
    )
    current = identities(config)
    print(f"config   {config_path}")
    for name, value in current.items():
        print(f"{name:<8} {value}", flush=True)
    print(f"scores   {source} ({'re-elected' if reuse else 'written'})")
    if not reuse:
        source.mkdir(parents=True, exist_ok=True)
    results, problems, unchecked = _checked_scores(
        config, current, list(dict.fromkeys(args.products)), source, reuse=reuse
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
    sys.exit(main())
