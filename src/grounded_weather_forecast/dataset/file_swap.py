"""Replace a set of files under one lock so readers see all of them or none.

A placeholder manifest that vouches for no file goes in first, then each staged
file, then the manifest that commits them. Any failure in between, an
interruption included, rolls back while the lock is still held. A second copy
of the placeholder goes back over the manifest before any file is touched,
because the committing rename may already have happened. Then each replaced
file is put back, and the previous manifest only once every file is back, since
removing the placeholder over a mix would let a reader take the mix for an
older generation. A file that cannot be put back keeps a hard-linked copy of
its previous bytes, and so does the manifest, which then stays the placeholder
until the next publication. Once the committing rename has returned, the
publication stands: a later error, from releasing the lock, is reported rather
than raised. Cleanup never raises: what it cannot remove is reported instead.
"""

import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from grounded_weather_forecast.storage import dataset_lock, stage_text


@dataclass(frozen=True, slots=True)
class SwapResult:
    """A committed swap: what cleanup left behind, and any error after the commit."""

    leftovers: tuple[Path, ...] = ()
    after_commit: str | None = None


@dataclass(frozen=True, slots=True)
class Rollback:
    """What a rollback could not put back, and whether readers now refuse it.

    ``refused`` is false only when even the placeholder could not go back: the
    rollback then touched nothing, and since each step of a publication leaves
    a consistent state, the manifest vouches for the previous files, for none,
    or for the complete new set.
    """

    unrestored: tuple[Path, ...]
    copies: tuple[Path, ...]
    refused: bool = True


class FileSwapError(Exception):
    """A swap failed after it started replacing files; says what was put back."""

    def __init__(self, cause: Exception, rollback: Rollback) -> None:
        self.cause = cause
        self.rollback = rollback
        super().__init__(describe_rollback(cause, rollback))


def describe_rollback(cause: BaseException, rollback: Rollback) -> str:
    """What a failed swap left behind, for a warning or an exception note."""
    if not rollback.unrestored:
        return f"{cause}; the previous files are back in place"
    copies = ", ".join(map(str, rollback.copies))
    kept = f"; their previous copies are kept: {copies}" if copies else ""
    if not rollback.refused:
        return (
            f"{cause}; nothing was put back, since the placeholder manifest could "
            "not go back first, so the manifest still vouches for the previous "
            f"files, for none, or for the complete new set{kept}"
        )
    names = ", ".join(path.name for path in rollback.unrestored)
    return (
        f"{cause}; {names} could not be put back, so readers refuse these files "
        f"until the next publication{kept}"
    )


def _link_previous(path: Path) -> Path | None:
    """A hard link to the file's current bytes, or ``None`` if there is none."""
    link = path.with_name(f".{path.name}.{secrets.token_hex(8)}.keep")
    try:
        os.link(path, link)
    except (FileNotFoundError,):  # noqa: B013 -- no previous file to keep
        return None
    return link


def _put_back(path: Path, previous: Path | None) -> bool:
    """Restore the previous bytes, or remove a file that had none."""
    try:
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            previous.replace(path)
    except (OSError,):  # noqa: B013 -- the caller keeps the copy instead
        return False
    return True


def _no_check() -> None:
    return None


class FileSwap:
    """Files staged beside their destinations, replaced together by ``commit``."""

    def __init__(self, manifest: Path) -> None:
        self._manifest = manifest
        self._staged: dict[Path, Path] = {}
        self._temporaries: list[Path] = []
        self._previous: dict[Path, Path | None] = {}
        self._kept: frozenset[Path] = frozenset()
        self._committed = False

    def add(self, destination: Path, temporary: Path) -> Path:
        """Take a file staged for ``destination``; it is replaced in order of adding."""
        self._staged[destination] = temporary
        self._temporaries.append(temporary)
        return temporary

    def commit(
        self,
        manifest_text: str,
        placeholder_text: str,
        *,
        check: Callable[[], None] = _no_check,
    ) -> SwapResult:
        """Publish every added file.

        ``check`` runs under the lock before anything is replaced, so its
        failure changes nothing. An error after the committing rename, from
        releasing the lock, comes back in ``after_commit``.
        """
        try:
            commit = self._stage_text(manifest_text)
            placeholder = self._stage_text(placeholder_text)
            spare = self._stage_text(placeholder_text)
            with dataset_lock(self._manifest.parent, timeout=-1):
                check()
                self._link_previous()
                self._replace(placeholder, commit, spare)
        except BaseException as exc:
            if self._committed and isinstance(exc, Exception):
                return SwapResult(
                    self.discard(), f"releasing the dataset lock failed: {exc}"
                )
            if self._committed:
                exc.add_note("the new files were published before this interruption")
            if leftovers := self.discard():
                exc.add_note(f"could not remove {', '.join(map(str, leftovers))}")
            raise
        return SwapResult(self.discard())

    def discard(self) -> tuple[Path, ...]:
        """Remove the staged files and every copy no longer needed; return the rest."""
        no_longer_needed = (
            link
            for path, link in self._previous.items()
            if link is not None and path not in self._kept
        )
        leftovers: list[Path] = []
        for path in (*self._temporaries, *no_longer_needed):
            try:
                path.unlink(missing_ok=True)
            except (OSError,):  # noqa: B013 -- reported, never raised
                leftovers.append(path)
        return tuple(leftovers)

    def _stage_text(self, text: str) -> Path:
        temporary = stage_text(text, self._manifest)
        self._temporaries.append(temporary)
        return temporary

    def _link_previous(self) -> None:
        for path in (*self._staged, self._manifest):
            self._previous[path] = _link_previous(path)

    def _replace(self, placeholder: Path, commit: Path, spare: Path) -> None:
        # Until the outcome is known every copy stays, so an interruption of
        # the rollback itself still leaves the previous bytes on disk.
        self._kept = frozenset(self._previous)
        # A path is recorded before its replacement: putting back one that was
        # never replaced restores the bytes it already has.
        placed: list[Path] = [self._manifest]
        try:
            placeholder.replace(self._manifest)
            for destination, temporary in self._staged.items():
                placed.append(destination)
                temporary.replace(destination)
            commit.replace(self._manifest)
            self._committed = True
        except BaseException as exc:
            self._committed = False
            rollback = self._roll_back(placed[1:], spare)
            self._kept = frozenset(rollback.unrestored)
            if isinstance(exc, Exception):
                raise FileSwapError(exc, rollback) from exc
            if rollback.unrestored:
                exc.add_note(describe_rollback(exc, rollback))
            raise
        self._kept = frozenset()

    def _roll_back(self, files: list[Path], spare: Path) -> Rollback:
        """Refuse readers first, then put back each replaced file and the manifest."""
        if not _put_back(self._manifest, spare):
            return self._rollback((*reversed(files), self._manifest), refused=False)
        unrestored: list[Path] = []
        for path in reversed(files):
            if not _put_back(path, self._previous[path]):
                unrestored.append(path)
        if unrestored or not _put_back(self._manifest, self._previous[self._manifest]):
            unrestored.append(self._manifest)
        return self._rollback(tuple(unrestored))

    def _rollback(
        self, unrestored: tuple[Path, ...], *, refused: bool = True
    ) -> Rollback:
        copies = tuple(
            link for path in unrestored if (link := self._previous[path]) is not None
        )
        return Rollback(unrestored, copies, refused=refused)
