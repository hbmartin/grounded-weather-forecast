"""Decision semantics shared by reports and serving consumers."""

from collections.abc import Mapping

import polars as pl

ELIGIBILITY = "eligibility"
REFERENCE_OVERFLOW = "reference_overflow"
POOLED_SCOPE = "pooled_D3-10"
SLICE_SCOPE = "slice"
EXCLUSION_REASON = "board minimum excluded by eligibility requirements"


def without_recorded_overflow(board: pl.DataFrame) -> pl.DataFrame:
    """Keep rows with no overflow recorded, including older summaries."""
    if "n_overflow" not in board.columns:
        return board
    return board.filter(pl.col("n_overflow").fill_null(0) == 0)


def decision_gate(row: Mapping[str, object]) -> str | None:
    value = row.get("decision_gate")
    if value is None:
        value = row.get("gate")
    return (
        value
        if (isinstance(value, str) and bool(value)) or value is None
        else "invalid_selection_decision"
    )


def argmin_selected(row: Mapping[str, object]) -> bool:
    return (
        decision_gate(row) in (None, ELIGIBILITY)
        and row.get("evidence_scope", SLICE_SCOPE) == SLICE_SCOPE
    )
