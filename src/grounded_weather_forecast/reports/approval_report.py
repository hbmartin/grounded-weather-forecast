"""Current approvals and their scores on a particular evidence board."""

from dataclasses import dataclass
from datetime import datetime

import polars as pl

from grounded_weather_forecast.artifact_labels import artifact_label
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import HOURLY_VARIABLES
from grounded_weather_forecast.dataset.alignment import semantics_by_variable
from grounded_weather_forecast.evaluation import dataset_fingerprint
from grounded_weather_forecast.selection_decisions import without_recorded_overflow
from grounded_weather_forecast.serve.approvals import ApprovalSnapshot
from grounded_weather_forecast.serve.selection import (
    LiveGateReview,
    SelectionMap,
    Truth,
    live_evidence,
    live_gate_review,
    load_approved_selections,
)
from grounded_weather_forecast.verification_text import (
    public_explanation,
    reason_for_error,
)

_SLICE = ("product", "variable", "truth_semantics", "lead_bucket")
_APPROVAL = ("approved_method_id", "approved_evaluation_id")
_APPROVAL_SCHEMA = dict.fromkeys((*_SLICE, *_APPROVAL), pl.String())
_GAP_SCHEMA = {
    **_APPROVAL_SCHEMA,
    "approved_mae": pl.Float64(),
    "best_board_mae": pl.Float64(),
    "approved_mae_gap": pl.Float64(),
    "approved_gap_ratio": pl.Float64(),
}


@dataclass(frozen=True, slots=True)
class ApprovalReportFault:
    """Public diagnostic for an unavailable approval lookup."""

    artifact: str
    reason: str

    def message(self) -> str:
        return f"Current approvals unavailable ({self.artifact}). {self.reason}"


@dataclass(frozen=True, slots=True)
class ApprovalReport:
    """One cutoff and resolved method table shared by Markdown and dashboard."""

    snapshot: ApprovalSnapshot
    methods: pl.DataFrame
    semantics_flag: str = "auto"
    fault: ApprovalReportFault | None = None


def approval_report(
    config: Config, snapshot: ApprovalSnapshot, *, semantics_flag: str = "auto"
) -> ApprovalReport:
    """Resolve approvals as automatic serving would, using this ledger snapshot."""
    selections: SelectionMap = {}
    fault = None
    if snapshot.records():
        path = config.artifacts_dir / "alignment.json"
        reason = "Hourly truth semantics could not be read or validated."
        try:
            semantics = semantics_by_variable(path, semantics_flag, HOURLY_VARIABLES)
            path = config.dataset.dir / "manifest.json"
            reason = "Dataset identity could not be read or validated."
            dataset_id = dataset_fingerprint(config)
            path = config.artifacts_dir / "releases"
            reason = "Approval compatibility could not be checked."
            selections = load_approved_selections(
                config, semantics=semantics, dataset_id=dataset_id, snapshot=snapshot
            )
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            if (code := reason_for_error(exc)) is not None:
                reason = public_explanation(reason_code=code)
            fault = ApprovalReportFault(artifact_label(path, config), reason)
    methods = pl.DataFrame(
        [
            (
                product,
                variable,
                choice.truth_semantics,
                bucket,
                choice.method_id,
                choice.evaluation_id,
            )
            for (product, variable, bucket), choice in selections.items()
        ],
        schema=_APPROVAL_SCHEMA,
        orient="row",
    )
    return ApprovalReport(snapshot, methods, semantics_flag, fault)


def approval_gate_review(
    config: Config,
    snapshot: ApprovalSnapshot,
    *,
    now: datetime,
    truth: Truth | None = None,
    semantics_flag: str = "auto",
) -> LiveGateReview:
    """The live gate's verdict on the approvals ``approval_report`` resolves.

    Resolves truth semantics and the dataset identity the same way, then
    runs ``serve.selection.live_gate_review``. Without ``truth`` it rebuilds
    truth from the station database, as promotion's gate does; the
    dataset's saved truth tables can lag or differ from it. Raises what
    reading the alignment, manifest, history or station database raises.
    """
    semantics = semantics_by_variable(
        config.artifacts_dir / "alignment.json", semantics_flag, HOURLY_VARIABLES
    )
    return live_gate_review(
        config,
        now,
        semantics=semantics,
        dataset_id=dataset_fingerprint(config),
        snapshot=snapshot,
        evidence=live_evidence(config, now, truth=truth),
    )


def approved_board_scores(board: pl.DataFrame, methods: pl.DataFrame) -> pl.DataFrame:
    """Compare approvals with the clean minimum on the same fine-bucket board."""
    if board.is_empty() or methods.is_empty():
        return pl.DataFrame(schema=_GAP_SCHEMA)
    approvals = board.select(*_SLICE).unique().join(methods, on=_SLICE, how="inner")
    scored = without_recorded_overflow(board).filter(
        pl.col("mae").is_finite() & (pl.col("n") > 0)
    )
    best = scored.group_by(*_SLICE).agg(pl.col("mae").min().alias("best_board_mae"))
    approved = scored.select(
        *_SLICE,
        pl.col("method_id").alias("approved_method_id"),
        pl.col("mae").alias("approved_mae"),
    )
    return (
        approvals.join(approved, on=(*_SLICE, "approved_method_id"), how="left")
        .join(best, on=_SLICE, how="left")
        .with_columns(
            (pl.col("approved_mae") - pl.col("best_board_mae")).alias(
                "approved_mae_gap"
            )
        )
        .with_columns(
            pl.when(pl.col("best_board_mae") > 0)
            .then(pl.col("approved_mae_gap") / pl.col("best_board_mae"))
            .alias("approved_gap_ratio")
        )
    )


def approved_gaps(scores: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Measured approval gaps above threshold, including a positive gap over zero."""
    return scores.filter(
        (pl.col("approved_gap_ratio") > threshold)
        | ((pl.col("best_board_mae") == 0) & (pl.col("approved_mae_gap") > 0))
    ).sort("approved_gap_ratio", "approved_mae_gap", descending=True, nulls_last=False)


def gate_results(winners: pl.DataFrame, approved: pl.DataFrame | None) -> pl.DataFrame:
    """Render board decisions alongside current approvals when evidence is live."""
    labeled = winners.rename(
        {
            "method_id": "gate_method_id",
            "n": "gate_n",
            "mae": "gate_mae",
            "mae_gap": "gate_mae_gap",
            "gap_ratio": "gate_gap_ratio",
        },
        strict=False,
    )
    if approved is None or "truth_semantics" not in labeled.columns:
        return labeled
    return labeled.join(
        approved.drop("best_board_mae"), on=_SLICE, how="full", coalesce=True
    ).sort(*_SLICE)
