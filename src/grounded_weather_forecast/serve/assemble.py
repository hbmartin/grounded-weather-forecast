"""Assemble the forecast document ``predict`` serves, inside the serving closure.

Serving depends on more than ``predict``: the request time, the truth target
per variable, and the approved selections with the dataset snapshot they are
judged against. That glue lives here rather than in the CLI, so a change to
it rotates the serving identity (ADR 0007) and is re-qualified like any other
serving change. Collaborators are looked up on their modules at call time,
the seams the CLI exposed when it imported them lazily.
"""

from datetime import UTC, datetime
from pathlib import Path

import grounded_weather_forecast.serve.dataset_snapshot as dataset_snapshot
import grounded_weather_forecast.serve.predict as predict_module
import grounded_weather_forecast.serve.selection as selection
from grounded_weather_forecast.config import Config
from grounded_weather_forecast.contracts import HOURLY_VARIABLES, TruthSemantics
from grounded_weather_forecast.dataset.alignment import (
    alignment_artifact_path,
    semantics_by_variable,
)
from grounded_weather_forecast.serve.schema import Forecast


def serving_semantics(config: Config, flag: str) -> dict[str, TruthSemantics]:
    """The truth target each hourly variable is served and judged against."""
    return semantics_by_variable(
        alignment_artifact_path(config.artifacts_dir), flag, HOURLY_VARIABLES
    )


def forecast_document(
    config: Config,
    *,
    method: str,
    semantics_flag: str,
    now: datetime | None,
    lock_timeout: float | None = None,
    shadow_capture: Path | None = None,
) -> Forecast:
    """The document ``predict`` builds for this request.

    ``method`` other than ``auto`` forces one method and skips approvals. A
    naive ``now`` is read as UTC.
    """
    forced = None if method == "auto" else method
    if now is not None and now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    semantics = serving_semantics(config, semantics_flag)
    dataset = dataset_snapshot.load_live_snapshot(config, lock_timeout=lock_timeout)
    selections = (
        selection.load_approved_selections(
            config,
            as_of=now,
            semantics=semantics,
            dataset_id=dataset.fingerprint,
            matrices={"hourly": dataset.hourly, "daily": dataset.daily},
        )
        if not forced
        else {}
    )
    return predict_module.predict(
        config,
        selections,
        now=now,
        semantics=semantics,
        force_method=forced,
        dataset_snapshot=dataset,
        approved_release_loaded=bool(selections),
        shadow_capture=shadow_capture,
    )
