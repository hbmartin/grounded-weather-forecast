"""Operator progress for backtests owned by the scheduled maintenance wrapper."""

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

from grounded_weather_forecast.storage import atomic_write_text


@dataclass(slots=True)
class BacktestProgress:
    """Maintain one snapshot under the wrapper's existing maintenance lock."""

    path: Path
    runtime: Path
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=monotonic)
    product: str | None = None
    fold: int | None = None
    folds: int | None = None
    completed_folds: int = 0
    variable: str | None = None
    method: str | None = None
    reported_write_error: bool = False
    # Runs at every fold start; raising aborts the backtest. The scheduler
    # passes the shared-storage probe, so storage lost mid-run fails within
    # one fold instead of after the whole product (2026-12-14: 6.4 h).
    fold_guard: Callable[[], None] | None = None
    _last_method_log: float | None = None

    def update(
        self, state: str, detail: str | None = None, *, log: bool = True
    ) -> None:
        elapsed = round(monotonic() - self.started, 1)
        now = datetime.now(UTC).isoformat()
        snapshot = {
            "schema_version": 1,
            "run_id": self.run_id,
            "pid": os.getpid(),
            "state": state,
            "product": self.product,
            "fold": self.fold,
            "folds": self.folds,
            "completed_folds": self.completed_folds,
            "variable": self.variable,
            "method": self.method,
            "elapsed_seconds": elapsed,
            "updated_at": now,
            "detail": detail,
        }
        if log:
            print(
                f"{now} BACKTEST_PROGRESS {state} product={self.product or '-'} "
                f"fold={self.fold or '-'}/{self.folds if self.folds is not None else '-'} "
                f"completed_folds={self.completed_folds} variable={self.variable or '-'} "
                f"method={self.method or '-'} elapsed_s={elapsed}"
                + (f" detail={detail}" if detail else ""),
                flush=True,
            )
        try:
            if not self.path.parent.resolve().is_relative_to(
                self.runtime.resolve(strict=True)
            ):
                raise OSError("progress directory is outside the configured runtime")
            self.path.parent.mkdir(exist_ok=True)
            atomic_write_text(json.dumps(snapshot, indent=2) + "\n", self.path)
        except (OSError,) as error:  # noqa: B013 -- telemetry cannot fail scoring
            if not self.reported_write_error:
                print(
                    f"backtest progress unavailable at {self.path}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                self.reported_write_error = True

    def start_product(self, product: str) -> None:
        self.product = product
        self.fold = self.folds = None
        self.completed_folds = 0
        self.variable = self.method = None
        self._last_method_log = None
        self.update("running", "product started")

    def planned(self, total: int) -> None:
        self.folds = total
        self.update("running", "folds planned")

    def start_fold(self, index: int) -> None:
        self.fold = index
        self.variable = self.method = None
        self.update("running", "fold started")
        if self.fold_guard is not None:
            self.fold_guard()

    def start_method(self, variable: str, method: str) -> None:
        self.variable, self.method = variable, method
        now = monotonic()
        log = self._last_method_log is None or now - self._last_method_log >= 60
        if log:
            self._last_method_log = now
        self.update("running", "method started", log=log)

    def finish_fold(self) -> None:
        self.completed_folds += 1
        self.variable = self.method = None
        self.update("running", "fold completed")
