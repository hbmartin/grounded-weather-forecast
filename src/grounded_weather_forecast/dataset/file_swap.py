"""Replace a set of files under one lock so readers see all of them or none.

Only regular files are replaced: every entry is checked before its copy is
linked, and anything else, a dangling symbolic link included, stops the swap
with nothing replaced. A placeholder manifest that vouches for no file goes in
first, then each staged file, then the manifest that commits them. Any failure in between, an
interruption included, rolls back while the lock is still held. A second copy
of the placeholder goes back over the manifest before any file is touched,
because the committing rename may already have happened. Then each replaced
file is put back, and the previous manifest only once every file is back, since
removing the placeholder over a mix would let a reader take the mix for an
older generation. A file that cannot be put back keeps a hard-linked copy of
its previous bytes, and so does the manifest, which then stays the placeholder
until the next publication; a copy that cannot be checked is kept too, and
reported as one that may remain. Whether a rename or removal took effect is judged
by the file in place, not by the call's error, since a call can report a
failure after it has happened: against the identity each copy had when it was
linked, because a rename that lands takes the copy's name with it. The previous
manifest goes back last; if its rename reports a failure and the manifest in
place cannot be identified, it is looked at again, and if that fails too, the
failure says readers see the previous files or a refusal. The manifest in place
is read before anything is replaced, by a predicate that must not block: if it
is the placeholder of an earlier publication that never committed, putting
everything back restores that refusal, and the failure says so rather than
claiming a generation is back.

If even the placeholder cannot go back, the rollback touches nothing and
checks which manifest is in place, by file identity: every forward step leaves
a consistent state, so that manifest says whether readers see the previous
files, a refusal or the complete new set. A committed manifest means the
publication stands. Once the committing rename has returned, a later error,
from releasing the lock, is reported rather than raised; before it, the swap's
own failure is kept and an ordinary release error becomes a note on it. An
interruption always propagates: one while releasing takes precedence over an
ordinary failure, which becomes a note on it. Cleanup never raises: what it
cannot remove is reported instead.
"""

import os
import secrets
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from grounded_weather_forecast.storage import dataset_lock, stage_text

PUBLISHED_NOTE = "the new files were published before this interruption"

type FileId = tuple[int, int]
type ManifestState = Literal["previous", "placeholder", "committed", "unknown"]


@dataclass(frozen=True, slots=True)
class SwapResult:
    """A committed swap: what cleanup left behind, and any error after the commit."""

    leftovers: tuple[Path, ...] = ()
    after_commit: str | None = None


@dataclass(frozen=True, slots=True)
class Rollback:
    """What a rollback could not put back, and whether its outcome is known.

    ``outcome_known`` is false only when the placeholder could not go back and
    the manifest in place could not be identified either. ``previous_incomplete``
    is true when the manifest before this swap was itself the placeholder of a
    publication that never committed, so restoring it restores a refusal.
    ``manifest_unverified`` is true when every file is back but the previous
    manifest's rename failed and the manifest in place could not be identified:
    it is the previous manifest or the placeholder, so readers see the previous
    files or a refusal. ``copies`` are the unrestored files' previous copies
    still in place; ``unverified_copies`` are those that could not be checked,
    kept as well since they may remain.
    """

    unrestored: tuple[Path, ...]
    copies: tuple[Path, ...]
    outcome_known: bool = True
    previous_incomplete: bool = False
    manifest_unverified: bool = False
    unverified_copies: tuple[Path, ...] = ()


class FileSwapError(Exception):
    """A swap failed after it started replacing files; says what was put back."""

    def __init__(self, cause: Exception, rollback: Rollback) -> None:
        self.cause = cause
        self.rollback = rollback
        super().__init__(describe_rollback(cause, rollback))


def describe_rollback(cause: BaseException, rollback: Rollback) -> str:
    """What a failed swap left behind, for a warning or an exception note."""
    kept = _copies_note(rollback)
    if not rollback.outcome_known:
        return (
            f"{cause}; the placeholder manifest could not go back and the manifest "
            "in place could not be identified, so whether readers see the previous "
            f"files, a refusal or the complete new set is unknown{kept}"
        )
    if rollback.previous_incomplete and (
        rollback.manifest_unverified or not rollback.unrestored
    ):
        return (
            f"{cause}; the files are still as an earlier publication that never "
            "committed left them, so readers refuse them until the next "
            f"publication{kept}"
        )
    if rollback.manifest_unverified:
        return (
            f"{cause}; the previous files are back, but their manifest could not "
            f"be verified, so readers see either them or a refusal{kept}"
        )
    if not rollback.unrestored:
        return f"{cause}; the previous files are back in place"
    names = ", ".join(path.name for path in rollback.unrestored)
    return (
        f"{cause}; {names} could not be put back, so readers refuse these files "
        f"until the next publication{kept}"
    )


def _copies_note(rollback: Rollback) -> str:
    """The copies a failed swap leaves, confirmed ones apart from unchecked ones."""
    note = ""
    if kept := ", ".join(map(str, rollback.copies)):
        note += f"; their previous copies are kept: {kept}"
    if unverified := ", ".join(map(str, rollback.unverified_copies)):
        note += f"; these copies could not be verified and may remain: {unverified}"
    return note


def _describe(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _file_id(path: Path) -> FileId:
    """What a rename carries along: the file's device and inode."""
    status = path.stat()
    return status.st_dev, status.st_ino


def _identity(path: Path) -> FileId | None:
    """The file's identity, or ``None`` if it cannot be read."""
    try:
        return _file_id(path)
    except (OSError,):  # noqa: B013 -- an unidentifiable file matches nothing
        return None


def _is_file(path: Path, file_id: FileId) -> bool:
    return _identity(path) == file_id


def _link_previous(path: Path) -> Path | None:
    """A hard link to the file's current bytes, or ``None`` if there is none.

    The entry is checked first, since ``os.link`` follows a symbolic link on
    some platforms: a dangling one would pass for no file at all.
    """
    try:
        info = path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- no previous file to keep
        return None
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"expected a regular file at {path}")
    link = path.with_name(f".{path.name}.{secrets.token_hex(8)}.keep")
    os.link(path, link)
    return link


def _put_back(path: Path, previous: Path | None, previous_id: FileId | None) -> bool:
    """Restore the previous bytes, or remove a file that had none.

    A rename that reports a failure after taking effect still counts: the file
    in place, not the error, says whether the previous bytes are back, by the
    identity ``previous_id`` the copy had before the rename.
    """
    if previous is None:
        return _remove(path)
    try:
        previous.replace(path)
    except (OSError,):  # noqa: B013 -- the caller keeps the copy unless it landed
        return previous_id is not None and _is_file(path, previous_id)
    return True


def _remove(path: Path) -> bool:
    """Remove a file that had no previous version; true once it is gone."""
    try:
        path.unlink(missing_ok=True)
    except (OSError,):  # noqa: B013 -- removed only if it is no longer there
        return _is_gone(path)
    return True


def _is_gone(path: Path) -> bool:
    try:
        path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- the removal took effect
        return True
    except (OSError,):  # noqa: B013 -- an unverifiable file is still there
        return False
    return False


def _still_there(path: Path) -> bool | None:
    """Whether ``path`` exists; ``None`` when that cannot be checked."""
    try:
        path.lstat()
    except (FileNotFoundError,):  # noqa: B013 -- a landed rename took it
        return False
    except (OSError,):  # noqa: B013 -- it may still be there
        return None
    return True


def _no_check() -> None:
    return None


@dataclass(frozen=True, slots=True)
class _Manifests:
    """The staged manifests, with identities taken before any rename."""

    placeholder: Path
    commit: Path
    spare: Path
    placeholder_id: FileId
    commit_id: FileId
    spare_id: FileId


class FileSwap:
    """Files staged beside their destinations, replaced together by ``commit``."""

    def __init__(
        self, manifest: Path, *, is_placeholder: Callable[[Path], bool]
    ) -> None:
        """``is_placeholder`` tells a manifest an unfinished publication left.

        It reads the manifest in place under the lock before anything is
        replaced; an error from it stops the swap with nothing changed.
        """
        self._manifest = manifest
        self._is_placeholder = is_placeholder
        self._staged: dict[Path, Path] = {}
        self._temporaries: list[Path] = []
        self._previous: dict[Path, Path | None] = {}
        # Each copy's identity, taken when it is linked: a rename that puts it
        # back takes the copy's name away, but the identity stays with the file.
        self._previous_ids: dict[Path, FileId] = {}
        self._previous_incomplete = False
        self._kept: frozenset[Path] = frozenset()
        self._committed = False
        self._after_commit: list[str] = []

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
        failure changes nothing. An error once the publication has committed,
        from releasing the lock, comes back in ``after_commit``; an
        interruption from then on, cleanup included, carries ``PUBLISHED_NOTE``.
        """
        try:
            self._commit_locked(manifest_text, placeholder_text, check)
            leftovers = self.discard()
        except BaseException as exc:
            if self._committed:
                exc.add_note(PUBLISHED_NOTE)
            if leftovers := self.discard():
                exc.add_note(f"could not remove {', '.join(map(str, leftovers))}")
            raise
        return SwapResult(leftovers, "; ".join(self._after_commit) or None)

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

    def _stage_manifests(self, manifest_text: str, placeholder_text: str) -> _Manifests:
        placeholder = self._stage_text(placeholder_text)
        commit = self._stage_text(manifest_text)
        spare = self._stage_text(placeholder_text)
        return _Manifests(
            placeholder=placeholder,
            commit=commit,
            spare=spare,
            placeholder_id=_file_id(placeholder),
            commit_id=_file_id(commit),
            spare_id=_file_id(spare),
        )

    def _commit_locked(
        self, manifest_text: str, placeholder_text: str, check: Callable[[], None]
    ) -> None:
        """Replace the files under the lock; releasing it never hides a failure."""
        manifests = self._stage_manifests(manifest_text, placeholder_text)
        failure: BaseException | None = None
        try:
            with dataset_lock(self._manifest.parent, timeout=-1):
                try:
                    check()
                    self._link_previous()
                    self._replace(manifests)
                except BaseException as exc:  # raised once the lock is released
                    failure = exc
        except BaseException as lock_error:
            failure = self._after_lock_error(failure, lock_error)
        if failure is not None:
            raise failure

    def _after_lock_error(
        self, failure: BaseException | None, lock_error: BaseException
    ) -> BaseException | None:
        """What to raise when taking or releasing the lock failed; ``None`` if published.

        An interruption wins; otherwise the swap's own failure stands, with
        the release error as a note on it.
        """
        if failure is None:
            if self._committed and isinstance(lock_error, Exception):
                self._after_commit.append(
                    f"releasing the dataset lock failed: {lock_error}"
                )
                return None
            return lock_error
        if isinstance(lock_error, Exception) or not isinstance(failure, Exception):
            failure.add_note(
                f"releasing the dataset lock also failed: {_describe(lock_error)}"
            )
            return failure
        lock_error.add_note(f"the swap had already failed: {failure}")
        return lock_error

    def _link_previous(self) -> None:
        for path in (*self._staged, self._manifest):
            link = self._previous[path] = _link_previous(path)
            if link is not None:
                self._previous_ids[path] = _file_id(link)
        if self._previous[self._manifest] is not None:
            self._previous_incomplete = self._is_placeholder(self._manifest)

    def _replace(self, manifests: _Manifests) -> None:
        # Until the outcome is known every copy stays, so an interruption of
        # the rollback itself still leaves the previous bytes on disk.
        self._kept = frozenset(self._previous)
        # A path is recorded before its replacement: putting back one that was
        # never replaced restores the bytes it already has.
        placed: list[Path] = [self._manifest]
        try:
            manifests.placeholder.replace(self._manifest)
            for destination, temporary in self._staged.items():
                placed.append(destination)
                temporary.replace(destination)
            manifests.commit.replace(self._manifest)
            self._committed = True
        except BaseException as exc:
            self._committed = False
            self._settle(exc, placed[1:], manifests)
        self._kept = frozenset()

    def _settle(
        self, exc: BaseException, files: list[Path], manifests: _Manifests
    ) -> None:
        """Roll back and raise, unless the publication turns out to have committed."""
        rollback = self._roll_back(files, manifests)
        if rollback is None:
            self._committed = True
            self._kept = frozenset()
            if not isinstance(exc, Exception):
                raise exc
            self._after_commit.append(
                f"{exc}; the placeholder manifest could not go back, so the new "
                "files stand"
            )
            return
        self._kept = frozenset(rollback.unrestored)
        if isinstance(exc, Exception):
            raise FileSwapError(exc, rollback) from exc
        if rollback.unrestored or rollback.previous_incomplete:
            exc.add_note(describe_rollback(exc, rollback))
        raise exc

    def _roll_back(self, files: list[Path], manifests: _Manifests) -> Rollback | None:
        """Refuse readers first, then put back each replaced file and the manifest.

        ``None`` means the committing rename took effect and nothing could
        refuse readers, so the publication stands.
        """
        if not _put_back(self._manifest, manifests.spare, manifests.spare_id):
            return self._untouched(files, manifests)
        unrestored = [
            path
            for path in reversed(files)
            if not _put_back(path, self._previous[path], self._previous_ids.get(path))
        ]
        if unrestored:
            return self._rollback((*unrestored, self._manifest))
        return self._restore_manifest(manifests)

    def _restore_manifest(self, manifests: _Manifests) -> Rollback:
        """Put the previous manifest back, then look again if that seemed to fail."""
        manifest = self._manifest
        previous_id = self._previous_ids.get(manifest)
        if _put_back(manifest, self._previous[manifest], previous_id):
            return self._rollback(())
        match self._manifest_state(manifests):
            case "previous":
                return self._rollback(())
            case "placeholder":
                return self._rollback((manifest,))
            case _:  # the previous manifest or the spare, but which is unknown
                return self._rollback((manifest,), manifest_unverified=True)

    def _untouched(self, files: list[Path], manifests: _Manifests) -> Rollback | None:
        """A rollback that could not refuse readers: what the manifest in place says."""
        everything = (*reversed(files), self._manifest)
        match self._manifest_state(manifests):
            case "committed":
                return None
            case "previous":
                return self._rollback(())
            case "placeholder":
                return self._rollback(everything)
            case "unknown":
                return self._rollback(everything, outcome_known=False)

    def _manifest_state(self, manifests: _Manifests) -> ManifestState:
        """Which manifest is in place, told apart by the identity a rename keeps."""
        previous = self._previous[self._manifest]
        try:
            current = _file_id(self._manifest)
        except (FileNotFoundError,):  # noqa: B013 -- no manifest is in place
            return "previous" if previous is None else "unknown"
        except (OSError,):  # noqa: B013 -- the outcome cannot be checked
            return "unknown"
        if current == manifests.commit_id:
            return "committed"
        if current in (manifests.placeholder_id, manifests.spare_id):
            return "placeholder"
        if current == self._previous_ids.get(self._manifest):
            return "previous"
        return "unknown"

    def _rollback(
        self,
        unrestored: tuple[Path, ...],
        *,
        outcome_known: bool = True,
        manifest_unverified: bool = False,
    ) -> Rollback:
        # A rename that went through before reporting its error took the copy;
        # one that cannot be checked is listed apart, as one that may remain.
        checked = [
            (link, _still_there(link))
            for path in unrestored
            if (link := self._previous[path]) is not None
        ]
        return Rollback(
            unrestored,
            tuple(link for link, there in checked if there),
            outcome_known=outcome_known,
            previous_incomplete=self._previous_incomplete,
            manifest_unverified=manifest_unverified,
            unverified_copies=tuple(link for link, there in checked if there is None),
        )
