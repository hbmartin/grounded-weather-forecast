"""Probe and identify storage operations in managed live backtests."""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import polars as pl


class BacktestStorageError(RuntimeError):
    """A required shared directory cannot safely accept new evidence."""

    def __init__(self, cause: OSError) -> None:
        super().__init__(str(cause))
        for note in getattr(cause, "__notes__", ()):
            self.add_note(note)


@contextmanager
def storage_operation(operation: str, path: Path) -> Iterator[None]:
    try:
        yield
    except (OSError, pl.exceptions.PolarsError) as error:
        error.add_note(f"{operation}: {path.absolute()}")
        raise


def probe_directory(directory: Path) -> None:
    """Exercise write, flush, rename and unlink on unique disposable siblings."""
    targets: tuple[Path, ...] = ()
    primary: BaseException | None = None
    try:
        with storage_operation("create access probe", directory):
            stream = tempfile.NamedTemporaryFile(  # noqa: SIM115 -- operation-specific errors
                dir=directory, prefix=".gwf-access-", delete=False
            )
        original = Path(stream.name)
        renamed = original.with_suffix(".renamed")
        targets = (original, renamed)
        with storage_operation("write and sync access probe", original), stream:
            stream.write(b"gwf\n")
            stream.flush()
            os.fsync(stream.fileno())
        with storage_operation("rename access probe", original):
            original.replace(renamed)
        with storage_operation("remove access probe", renamed):
            renamed.unlink()
    except BaseException as error:
        primary = error
        raise
    finally:
        if primary is not None:
            for target in targets:
                try:
                    target.unlink(missing_ok=True)
                except (OSError,) as error:  # noqa: B013 -- preserve the primary failure
                    primary.add_note(
                        f"remove access probe {target.absolute()}: {error}"
                    )
