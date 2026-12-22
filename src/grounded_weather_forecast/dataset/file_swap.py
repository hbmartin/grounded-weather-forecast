"""Replace a set of files under one lock so readers see all of them or none.

A placeholder manifest that vouches for no file goes in first, then each staged
file, then the manifest that commits them. Any failure in between, an
interruption included, puts every replaced file back while the lock is still
held: the manifest last, and only once every file is back, since removing the
placeholder over a mix would let a reader take the mix for an older generation.
A file that cannot be put back keeps a hard-linked copy of its previous bytes,
and so does the manifest, which then stays the placeholder until the next
publication. Cleanup never raises: what it cannot remove is reported instead.
"""

import os
import secrets
from collections.abc import Callable
from pathlib import Path

from grounded_weather_forecast.storage import dataset_lock, stage_text


class FileSwapError(Exception):
    """A swap failed after it started replacing files; says what was put back."""

    def __init__(
        self, cause: Exception, unrestored: tuple[Path, ...], copies: tuple[Path, ...]
    ) -> None:
        self.cause = cause
        self.unrestored = unrestored
        self.copies = copies
        super().__init__(describe_rollback(cause, unrestored, copies))


def describe_rollback(
    cause: BaseException, unrestored: tuple[Path, ...], copies: tuple[Path, ...]
) -> str:
    """What a failed swap left behind, for a warning or an exception note."""
    if not unrestored:
        return f"{cause}; the previous files are back in place"
    names = ", ".join(path.name for path in unrestored)
    kept = f"; their previous copies are kept: {', '.join(map(str, copies))}"
    return (
        f"{cause}; {names} could not be put back, so readers refuse these files "
        f"until the next publication{kept if copies else ''}"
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
    ) -> tuple[Path, ...]:
        """Publish every added file; return the files cleanup could not remove.

        ``check`` runs under the lock before anything is replaced, so its
        failure changes nothing.
        """
        try:
            commit = self._stage_text(manifest_text)
            placeholder = self._stage_text(placeholder_text)
            with dataset_lock(self._manifest.parent, timeout=-1):
                check()
                self._link_previous()
                self._replace(placeholder, commit)
        except BaseException as exc:
            if leftovers := self.discard():
                exc.add_note(f"could not remove {', '.join(map(str, leftovers))}")
            raise
        return self.discard()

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

    def _replace(self, placeholder: Path, commit: Path) -> None:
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
        except BaseException as exc:
            unrestored = self._roll_back(placed[1:])
            self._kept = frozenset(unrestored)
            copies = tuple(
                link
                for path in unrestored
                if (link := self._previous[path]) is not None
            )
            if isinstance(exc, Exception):
                raise FileSwapError(exc, unrestored, copies) from exc
            if unrestored:
                exc.add_note(describe_rollback(exc, unrestored, copies))
            raise
        self._kept = frozenset()

    def _roll_back(self, files: list[Path]) -> tuple[Path, ...]:
        """Put back each replaced file, then the manifest; return what stayed new."""
        unrestored: list[Path] = []
        for path in reversed(files):
            if not _put_back(path, self._previous[path]):
                unrestored.append(path)
        if unrestored or not _put_back(self._manifest, self._previous[self._manifest]):
            unrestored.append(self._manifest)
        return tuple(unrestored)
