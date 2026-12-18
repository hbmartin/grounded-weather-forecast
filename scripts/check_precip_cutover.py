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
damped blend fitted to the served expression, writes both score sets and the
identities they ran under to --out, then elects every slice under ``mcs``
with the configured references. ``--scores DIR`` re-elects from score files
an earlier run wrote, without backtesting. It prints the identities, the
elected method and gate reason per slice (fallbacks included), each choice's
MAE on the cases both fits scored, and the verdict:

  PROCEED  every served hourly rain slice (each hourly bucket starting
           before HOURLY_HORIZON_HOURS) was elected by both fits on shared
           cases, and the served-expression fit moves at least one of them
           to a method with a higher shared-case MAE (the agreed veto holds);
  STOP     a served hourly slice is missing from either fit, a fit elects
           nothing for it, the fits share no cases for it, the two fits ran
           under different identities, or no hourly election moved.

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
    vetoes: tuple[str, ...]
    problems: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def proceed(self) -> bool:
        return not self.problems and bool(self.vetoes)

    @property
    def summary(self) -> str:
        if self.proceed:
            return (
                "PROCEED: the served-expression fit worsens at least one hourly"
                " election; keep the residual fit"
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
    identity_problem: str | None = None,
) -> Verdict:
    """The decision, from each checked product's slices; only hourly decides."""
    vetoes: list[str] = []
    problems: list[str] = []
    notes: list[str] = []
    if "hourly" not in results:
        problems.append("the hourly product was not checked")
    for product, slices in results.items():
        found = problems if product == "hourly" else notes
        moved = vetoes if product == "hourly" else notes
        for key in required_slices(product):
            result = slices.get(key, SliceResult(key, None, None, None))
            if (problem := _slice_problem(result)) is not None:
                found.append(problem)
            elif (change := _moved(result)) is not None:
                moved.append(change)
    if identity_problem is not None:
        problems.append(identity_problem)
    return Verdict(tuple(vetoes), tuple(problems), tuple(notes))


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


def _saved_identity_problem(directory: Path, current: Mapping[str, str]) -> str | None:
    path = directory / IDENTITIES
    if not path.is_file():
        print(f"saved scores carry no {IDENTITIES}; their identities are unchecked")
        return None
    saved = json.loads(path.read_text())
    if saved != dict(current):
        return f"the saved scores ran under other identities: {saved}"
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


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config.resolve()
    reuse = args.scores is not None
    source: Path = (args.scores if reuse else args.out).resolve()
    # Config paths are relative to the checkout, where the jobs run.
    os.chdir(config_path.parent)
    config = load_config(config_path)
    config = dataclasses.replace(
        config, promotion=dataclasses.replace(config.promotion, rule="mcs")
    )
    before = identities(config)
    print(f"config   {config_path}")
    for name, value in before.items():
        print(f"{name:<8} {value}", flush=True)
    print(f"scores   {source} ({'re-elected' if reuse else 'written'})")
    identity_problem = None
    if reuse:
        identity_problem = _saved_identity_problem(source, before)
    else:
        source.mkdir(parents=True, exist_ok=True)
        (source / IDENTITIES).write_text(json.dumps(before, indent=2) + "\n")
    results: dict[str, dict[SliceKey, SliceResult]] = {}
    for product in dict.fromkeys(args.products):
        residual, served = (
            saved_scores(source, product)
            if reuse
            else backtest_scores(config, product, source)
        )
        results[product] = compare(residual, served, config, product)
        print_table(product, results[product])
    if identity_problem is None and identities(config) != before:
        identity_problem = "identities changed between the fits"
    decision = verdict(results, identity_problem=identity_problem)
    print()
    for veto in decision.vetoes:
        print(f"veto: {veto}")
    for note in decision.notes:
        print(f"daily, informational: {note}")
    for problem in decision.problems:
        print(f"problem: {problem}")
    print(decision.summary)
    return 0 if decision.proceed else 1


if __name__ == "__main__":
    sys.exit(main())
