"""Files replaced together: readers see the new set, the old set, or a refusal."""

import json
import os
import re
import stat
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import unblocked_pipe

from grounded_weather_forecast.dataset import file_swap
from grounded_weather_forecast.dataset.file_swap import (
    PUBLISHED_NOTE,
    FileSwap,
    FileSwapError,
    SwapResult,
)
from grounded_weather_forecast.storage import stage_text

PLACEHOLDER = json.dumps({"incomplete": True})


@pytest.fixture
def generation(tmp_path):
    """Two files and their manifest, as a previous publication left them."""
    files = {name: tmp_path / name for name in ("first.txt", "second.txt")}
    for name, path in files.items():
        path.write_text(f"old {name}")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("old manifest")
    return files, manifest


def left_unfinished(manifest):
    """The test's placeholder, as an earlier publication that failed left it."""
    return manifest.read_text() == PLACEHOLDER


def swap_for(files, manifest, *, is_placeholder=left_unfinished):
    swap = FileSwap(manifest, is_placeholder=is_placeholder)
    for name, path in files.items():
        swap.add(path, stage_text(f"new {name}", path))
    return swap


def contents(tmp_path):
    return {
        path.name: path.read_text()
        for path in sorted(tmp_path.iterdir())
        if not path.name.endswith(".lock")
    }


def fail_replacing(monkeypatch, target, error):
    replace = Path.replace

    def failing(source, destination):
        if Path(destination) == target and source.name.endswith(".tmp"):
            raise error
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", failing)


def test_commit_publishes_every_file_and_leaves_nothing_behind(tmp_path, generation):
    files, manifest = generation

    assert swap_for(files, manifest).commit("new manifest", PLACEHOLDER) == SwapResult()

    assert contents(tmp_path) == {
        "first.txt": "new first.txt",
        "manifest.json": "new manifest",
        "second.txt": "new second.txt",
    }


def test_a_failed_check_changes_nothing(tmp_path, generation):
    files, manifest = generation
    before = contents(tmp_path)

    def changed():
        raise ValueError("archive changed")

    swap = swap_for(files, manifest)
    with pytest.raises(ValueError, match="archive changed"):
        swap.commit("new manifest", PLACEHOLDER, check=changed)

    assert contents(tmp_path) == before


def test_a_failure_puts_every_replaced_file_back(tmp_path, generation, monkeypatch):
    files, manifest = generation
    before = contents(tmp_path)
    fail_replacing(monkeypatch, files["second.txt"], OSError("disk full"))

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert raised.value.rollback.unrestored == ()
    assert str(raised.value) == "disk full; the previous files are back in place"
    assert contents(tmp_path) == before


def test_files_without_a_previous_version_are_removed_again(tmp_path, monkeypatch):
    files = {"first.txt": tmp_path / "first.txt", "second.txt": tmp_path / "second.txt"}
    manifest = tmp_path / "manifest.json"
    fail_replacing(monkeypatch, files["second.txt"], OSError("disk full"))

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError):
        swap.commit("new manifest", PLACEHOLDER)

    assert contents(tmp_path) == {}


def test_an_interrupted_rollback_keeps_every_previous_copy(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    replace = Path.replace

    def interrupt_rollback(source, destination):
        if Path(destination) == files["second.txt"] and source.name.endswith(".tmp"):
            raise OSError("disk full")
        if source.name.endswith(".keep"):
            raise KeyboardInterrupt
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", interrupt_rollback)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt):
        swap.commit("new manifest", PLACEHOLDER)

    copies = sorted(path.read_text() for path in tmp_path.glob(".*.keep"))
    assert copies == ["old first.txt", "old manifest", "old second.txt"]
    assert manifest.read_text() == PLACEHOLDER


def test_an_interruption_names_the_files_it_could_not_put_back(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    replace = Path.replace

    def interrupt(source, destination):
        if Path(destination) == files["second.txt"] and source.name.endswith(".tmp"):
            raise KeyboardInterrupt
        if Path(destination) == files["first.txt"] and source.name.endswith(".keep"):
            raise OSError("read-only")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", interrupt)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    (note,) = raised.value.__notes__
    assert "first.txt, manifest.json could not be put back" in note
    assert files["first.txt"].read_text() == "new first.txt"
    assert files["second.txt"].read_text() == "old second.txt"
    assert manifest.read_text() == PLACEHOLDER
    copies = sorted(path.read_text() for path in tmp_path.glob(".*.keep"))
    assert copies == ["old first.txt", "old manifest"]


def test_cleanup_failures_are_returned_not_raised(generation, monkeypatch):
    files, manifest = generation
    unlink = Path.unlink

    def stuck(path, missing_ok=False):
        if path.name.endswith(".keep"):
            raise PermissionError("Operation not permitted")
        return unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)

    leftovers = swap_for(files, manifest).commit("new manifest", PLACEHOLDER).leftovers

    assert len(leftovers) == 3
    assert all(path.name.endswith(".keep") for path in leftovers)
    assert manifest.read_text() == "new manifest"


@contextmanager
def failing_release(_directory, timeout=None):
    """A dataset lock whose release always fails."""
    try:
        yield
    finally:
        raise OSError("lock release failed")


def commit_then(monkeypatch, error, *, restore_fails=(), spare_fails=False):
    """The committing rename takes effect, then ``error`` is raised."""
    replace = Path.replace

    def renamed(source, destination):
        is_text = source.name.endswith(".tmp") and source.exists()
        text = source.read_text() if is_text else None
        if source.name.endswith(".keep") and Path(destination).name in restore_fails:
            raise OSError("read-only")
        if spare_fails and text == PLACEHOLDER and renamed.committed:
            raise OSError("read-only")
        result = replace(source, destination)
        if text == "new manifest":
            renamed.committed = True
            raise error
        return result

    renamed.committed = False
    monkeypatch.setattr(Path, "replace", renamed)


def test_an_interrupt_after_the_commit_still_refuses_a_mix(generation, monkeypatch):
    """The committed manifest vouched for a file the rollback left new."""
    files, manifest = generation
    commit_then(monkeypatch, KeyboardInterrupt(), restore_fails=("first.txt",))

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert manifest.read_text() == PLACEHOLDER
    assert files["first.txt"].read_text() == "new first.txt"
    assert files["second.txt"].read_text() == "old second.txt"
    (note,) = raised.value.__notes__
    assert "so readers refuse these files" in note


@dataclass(frozen=True)
class Landed:
    """A rename or removal that takes effect, then reports ``error``."""

    error: BaseException


def fail_renames(monkeypatch, *failures):
    """Raise ``error`` on the ``nth`` rename onto ``name`` (counted from 1).

    A ``Landed`` error is raised after the rename has taken effect.
    """
    replace = Path.replace
    rules = {(name, nth): error for name, nth, error in failures}
    seen: Counter[str] = Counter()

    def renaming(source, destination):
        name = Path(destination).name
        seen[name] += 1
        match rules.get((name, seen[name])):
            case Landed(error):
                replace(source, destination)
                raise error
            case BaseException() as error:
                raise error
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", renaming)


def visible(tmp_path):
    return {k: v for k, v in contents(tmp_path).items() if not k.startswith(".")}


NEW_GENERATION = {
    "first.txt": "new first.txt",
    "manifest.json": "new manifest",
    "second.txt": "new second.txt",
}
# Renames onto the manifest: 1 the placeholder, 2 the commit, or the spare
# placeholder when the swap fails before it commits, then 3 the previous
# manifest once every file is back.
SPARE_FAILS = ("manifest.json", 2, OSError("read-only"))
SPARE_LANDS = ("manifest.json", 2, Landed(OSError("read-only")))
SECOND_FAILS = ("second.txt", 1, OSError("disk vanished"))
STILL_UNFINISHED = (
    "the files are still as an earlier publication that never committed left "
    "them, so readers refuse them until the next publication"
)
PREVIOUS_MANIFEST_LANDS = ("manifest.json", 3, Landed(OSError("read-only")))
UNVERIFIED = (
    "the previous files are back, but their manifest could not be verified, so "
    "readers see either them or a refusal"
)


def test_a_commit_that_cannot_be_undone_stands(tmp_path, generation, monkeypatch):
    files, manifest = generation
    commit_then(monkeypatch, OSError("disk vanished"), spare_fails=True)

    result = swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert result.after_commit == (
        "disk vanished; the placeholder manifest could not go back, so the new "
        "files stand"
    )
    assert contents(tmp_path) == NEW_GENERATION


def test_an_interrupted_commit_that_cannot_be_undone_says_it_published(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    commit_then(monkeypatch, KeyboardInterrupt(), spare_fails=True)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert raised.value.__notes__ == [PUBLISHED_NOTE]
    assert contents(tmp_path) == NEW_GENERATION


def test_a_rollback_that_cannot_refuse_reports_the_placeholder_in_place(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, SPARE_FAILS)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert visible(tmp_path) == {
        "first.txt": "new first.txt",
        "manifest.json": PLACEHOLDER,
        "second.txt": "old second.txt",
    }
    assert raised.value.rollback.outcome_known
    assert "so readers refuse these files" in str(raised.value)
    copies = sorted(path.read_text() for path in tmp_path.glob(".*.keep"))
    assert copies == ["old first.txt", "old manifest", "old second.txt"]


def test_a_rollback_that_cannot_refuse_reports_the_previous_manifest(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    before = contents(tmp_path)
    fail_renames(
        monkeypatch, ("manifest.json", 1, OSError("disk vanished")), SPARE_FAILS
    )

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == "disk vanished; the previous files are back in place"
    assert contents(tmp_path) == before


def test_an_unidentifiable_manifest_makes_the_outcome_unknown(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, SPARE_FAILS)
    identify = file_swap._file_id

    def unreadable(path):
        if path == manifest:
            raise PermissionError("Operation not permitted")
        return identify(path)

    monkeypatch.setattr(file_swap, "_file_id", unreadable)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert not raised.value.rollback.outcome_known
    assert "is unknown" in str(raised.value)
    assert len(list(tmp_path.glob(".*.keep"))) == 3


def test_a_lock_release_error_after_the_commit_is_reported(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    monkeypatch.setattr(file_swap, "dataset_lock", failing_release)

    result = swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert (
        result.after_commit == "releasing the dataset lock failed: lock release failed"
    )
    assert contents(tmp_path) == NEW_GENERATION


def test_a_lock_release_error_never_replaces_the_failure(
    tmp_path, generation, monkeypatch
):
    """A failed rollback must not be reported as a plain, harmless OSError."""
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, ("first.txt", 2, OSError("read-only")))
    monkeypatch.setattr(file_swap, "dataset_lock", failing_release)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert "first.txt, manifest.json could not be put back" in str(raised.value)
    assert raised.value.__notes__ == [
        "releasing the dataset lock also failed: lock release failed"
    ]
    assert visible(tmp_path)["manifest.json"] == PLACEHOLDER


def test_a_lock_release_error_never_swallows_an_interruption(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    before = contents(tmp_path)
    fail_renames(monkeypatch, ("second.txt", 1, KeyboardInterrupt()))
    monkeypatch.setattr(file_swap, "dataset_lock", failing_release)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert raised.value.__notes__ == [
        "releasing the dataset lock also failed: lock release failed"
    ]
    assert contents(tmp_path) == before


def test_an_interrupted_release_still_propagates(tmp_path, generation, monkeypatch):
    files, manifest = generation
    before = contents(tmp_path)

    @contextmanager
    def interrupted_release(_directory, timeout=None):
        try:
            yield
        finally:
            raise KeyboardInterrupt

    def changed():
        raise ValueError("archive changed")

    monkeypatch.setattr(file_swap, "dataset_lock", interrupted_release)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER, check=changed)

    assert raised.value.__notes__ == ["the swap had already failed: archive changed"]
    assert contents(tmp_path) == before


def test_a_lock_release_error_before_the_commit_keeps_the_failure(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    before = contents(tmp_path)

    def changed():
        raise ValueError("archive changed")

    monkeypatch.setattr(file_swap, "dataset_lock", failing_release)

    swap = swap_for(files, manifest)
    with pytest.raises(ValueError, match="archive changed") as raised:
        swap.commit("new manifest", PLACEHOLDER, check=changed)

    assert raised.value.__notes__ == [
        "releasing the dataset lock also failed: lock release failed"
    ]
    assert contents(tmp_path) == before


def test_a_lock_that_cannot_be_taken_changes_nothing(tmp_path, generation, monkeypatch):
    files, manifest = generation
    before = contents(tmp_path)

    @contextmanager
    def unavailable(_directory, timeout=None):
        raise OSError("lock unavailable")
        yield

    monkeypatch.setattr(file_swap, "dataset_lock", unavailable)

    swap = swap_for(files, manifest)
    with pytest.raises(OSError, match="lock unavailable"):
        swap.commit("new manifest", PLACEHOLDER)

    assert contents(tmp_path) == before


def test_an_interrupt_during_cleanup_says_it_published(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    unlink = Path.unlink
    interrupted = []

    def interrupt_once(path, missing_ok=False):  # noqa: FBT002 -- Path.unlink's own
        if path.name.endswith(".keep") and not interrupted:
            interrupted.append(path)
            raise KeyboardInterrupt
        return unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", interrupt_once)

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert raised.value.__notes__ == [PUBLISHED_NOTE]
    assert contents(tmp_path) == NEW_GENERATION


@pytest.mark.parametrize(
    "landed",
    [
        SPARE_LANDS,
        ("first.txt", 2, Landed(OSError("read-only"))),
        ("manifest.json", 3, Landed(OSError("read-only"))),
    ],
    ids=["spare placeholder", "previous file", "previous manifest"],
)
def test_a_put_back_that_lands_before_its_error_counts(
    tmp_path, generation, monkeypatch, landed
):
    """What is in place, not the rename's error, says whether it went back."""
    files, manifest = generation
    before = contents(tmp_path)
    fail_renames(monkeypatch, SECOND_FAILS, landed)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == "disk vanished; the previous files are back in place"
    assert contents(tmp_path) == before


@pytest.mark.parametrize("removal", ["lands", "fails", "cannot be checked"])
def test_a_removal_counts_only_once_the_file_is_gone(tmp_path, monkeypatch, removal):
    files = {"first.txt": tmp_path / "first.txt", "second.txt": tmp_path / "second.txt"}
    manifest = tmp_path / "manifest.json"
    fail_renames(monkeypatch, SECOND_FAILS)
    unlink, lstat = Path.unlink, Path.lstat
    attempted = []

    def removing(path, missing_ok=False):  # noqa: FBT002 -- Path.unlink's own
        if path.name != "first.txt":
            return unlink(path, missing_ok=missing_ok)
        attempted.append(path)
        if removal == "lands":
            unlink(path)
        raise OSError("read-only")

    def checking(path, **kwargs):
        """Only the check after the removal fails: the one before linking works."""
        if path.name == "first.txt" and removal == "cannot be checked" and attempted:
            raise PermissionError("Operation not permitted")
        return lstat(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", removing)
    monkeypatch.setattr(Path, "lstat", checking)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    if removal == "lands":
        assert (
            str(raised.value) == "disk vanished; the previous files are back in place"
        )
        assert contents(tmp_path) == {}
    else:
        assert "first.txt, manifest.json could not be put back" in str(raised.value)
        assert visible(tmp_path) == {
            "first.txt": "new first.txt",
            "manifest.json": PLACEHOLDER,
        }


def unidentifiable(monkeypatch, manifest, failures=None):
    """The first ``failures`` identity checks of ``manifest`` fail; all if ``None``."""
    identify = file_swap._file_id
    checks = []

    def flaky(path):
        if path == manifest:
            checks.append(path)
            if failures is None or len(checks) <= failures:
                raise OSError("stale file handle")
        return identify(path)

    monkeypatch.setattr(file_swap, "_file_id", flaky)


def test_a_landed_spare_is_known_even_when_its_first_check_fails(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, SPARE_LANDS)
    unidentifiable(monkeypatch, manifest, failures=1)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert raised.value.rollback.outcome_known
    assert "so readers refuse these files" in str(raised.value)
    assert manifest.read_text() == PLACEHOLDER


def test_a_restored_manifest_is_checked_again_before_it_counts_as_unrestored(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    before = contents(tmp_path)
    fail_renames(monkeypatch, SECOND_FAILS, PREVIOUS_MANIFEST_LANDS)
    unidentifiable(monkeypatch, manifest, failures=1)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == "disk vanished; the previous files are back in place"
    assert contents(tmp_path) == before


def test_a_landed_manifest_that_cannot_be_identified_is_unverified(
    tmp_path, generation, monkeypatch
):
    """Its copy went with the rename, so none is listed as kept."""
    files, manifest = generation
    before = contents(tmp_path)
    fail_renames(monkeypatch, SECOND_FAILS, PREVIOUS_MANIFEST_LANDS)
    unidentifiable(monkeypatch, manifest)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == f"disk vanished; {UNVERIFIED}"
    rollback = raised.value.rollback
    assert rollback.outcome_known
    assert rollback.manifest_unverified
    assert rollback.copies == ()
    assert contents(tmp_path) == before


def test_a_failed_manifest_restore_that_cannot_be_identified_keeps_its_copy(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, ("manifest.json", 3, OSError("read-only")))
    unidentifiable(monkeypatch, manifest)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    (copy,) = raised.value.rollback.copies
    assert str(raised.value) == (
        f"disk vanished; {UNVERIFIED}; their previous copies are kept: {copy}"
    )
    assert copy.read_text() == "old manifest"
    assert visible(tmp_path) == {
        "first.txt": "old first.txt",
        "manifest.json": PLACEHOLDER,
        "second.txt": "old second.txt",
    }


def test_a_manifest_that_cannot_go_back_keeps_its_copy(
    tmp_path, generation, monkeypatch
):
    """The second look finds the placeholder still in place: a known refusal."""
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, ("manifest.json", 3, OSError("read-only")))

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    (copy,) = raised.value.rollback.copies
    assert str(raised.value) == (
        "disk vanished; manifest.json could not be put back, so readers refuse "
        f"these files until the next publication; their previous copies are kept: {copy}"
    )
    assert not raised.value.rollback.manifest_unverified
    assert copy.read_text() == "old manifest"
    assert visible(tmp_path) == {
        "first.txt": "old first.txt",
        "manifest.json": PLACEHOLDER,
        "second.txt": "old second.txt",
    }


@pytest.mark.parametrize("lands", [True, False], ids=["landed", "did not land"])
def test_a_copy_that_cannot_be_checked_is_kept_as_one_that_may_remain(
    generation, monkeypatch, lands
):
    files, manifest = generation
    restore = PREVIOUS_MANIFEST_LANDS if lands else ("manifest.json", 3, OSError("ro"))
    fail_renames(monkeypatch, SECOND_FAILS, restore)
    unidentifiable(monkeypatch, manifest)
    lstat = Path.lstat

    def checking(path, **kwargs):
        if path.name.startswith(".manifest.json.") and path.suffix == ".keep":
            raise PermissionError("Operation not permitted")
        return lstat(path, **kwargs)

    monkeypatch.setattr(Path, "lstat", checking)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    rollback = raised.value.rollback
    (copy,) = rollback.unverified_copies
    assert rollback.copies == ()
    assert str(raised.value) == (
        f"disk vanished; {UNVERIFIED}; these copies could not be verified and may "
        f"remain: {copy}"
    )
    monkeypatch.undo()
    if lands:
        assert not copy.exists()
        assert manifest.read_text() == "old manifest"
    else:
        assert copy.read_text() == "old manifest"
        assert manifest.read_text() == PLACEHOLDER


def a_dangling_link(path):
    path.unlink()
    path.symlink_to(path.with_name("missing-target"))


def a_link_to_a_file(path):
    target = path.with_name("elsewhere.txt")
    target.write_text(path.read_text())
    path.unlink()
    path.symlink_to(target)


def a_named_pipe(path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes on this platform")
    path.unlink()
    os.mkfifo(path)


@pytest.mark.parametrize(
    ("entry", "make"),
    [
        ("manifest.json", a_dangling_link),
        ("first.txt", a_link_to_a_file),
        ("manifest.json", a_named_pipe),
    ],
    ids=["dangling link at the manifest", "link at a file", "pipe at the manifest"],
)
def test_anything_but_a_regular_file_stops_the_swap_unchanged(
    tmp_path, generation, entry, make
):
    """The entry is checked before its copy is linked, on every platform."""
    files, manifest = generation
    target = tmp_path / entry
    make(target)
    others = [path for path in (*files.values(), manifest) if path != target]
    before = {path.name: path.read_text() for path in others}

    swap = swap_for(files, manifest)
    with (
        unblocked_pipe(target) as opened,
        pytest.raises(
            OSError, match=f"expected a regular file at {re.escape(str(target))}"
        ),
    ):
        swap.commit("new manifest", PLACEHOLDER)

    assert not opened.is_set()
    mode = target.lstat().st_mode
    assert stat.S_ISFIFO(mode) if make is a_named_pipe else stat.S_ISLNK(mode)
    assert {path.name: path.read_text() for path in others} == before
    assert not list(tmp_path.glob(".*.keep"))
    assert not list(tmp_path.glob("*.tmp"))


@pytest.fixture
def unfinished(generation):
    """An earlier publication failed partway and left its placeholder."""
    files, manifest = generation
    manifest.write_text(PLACEHOLDER)
    return files, manifest


@pytest.mark.parametrize("retry", ["puts everything back", "replaces nothing"])
def test_a_retry_over_an_unfinished_publication_says_readers_still_refuse(
    tmp_path, unfinished, monkeypatch, retry
):
    files, manifest = unfinished
    before = contents(tmp_path)
    if retry == "puts everything back":
        fail_renames(monkeypatch, SECOND_FAILS)
    else:
        fail_renames(
            monkeypatch, ("manifest.json", 1, OSError("disk vanished")), SPARE_FAILS
        )

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == f"disk vanished; {STILL_UNFINISHED}"
    assert raised.value.rollback.previous_incomplete
    assert contents(tmp_path) == before


def test_an_unverified_retry_over_an_unfinished_publication_still_refuses(
    tmp_path, unfinished, monkeypatch
):
    """Either manifest it can be is a placeholder, so readers refuse either way."""
    files, manifest = unfinished
    before = contents(tmp_path)
    fail_renames(monkeypatch, SECOND_FAILS, PREVIOUS_MANIFEST_LANDS)
    unidentifiable(monkeypatch, manifest)

    swap = swap_for(files, manifest)
    with pytest.raises(FileSwapError) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    assert str(raised.value) == f"disk vanished; {STILL_UNFINISHED}"
    assert raised.value.rollback.manifest_unverified
    assert contents(tmp_path) == before


def test_an_interrupted_retry_over_an_unfinished_publication_says_so(
    unfinished, monkeypatch
):
    files, manifest = unfinished
    fail_renames(monkeypatch, ("second.txt", 1, KeyboardInterrupt()))

    swap = swap_for(files, manifest)
    with pytest.raises(KeyboardInterrupt) as raised:
        swap.commit("new manifest", PLACEHOLDER)

    (note,) = raised.value.__notes__
    assert note.endswith(STILL_UNFINISHED)
    assert manifest.read_text() == PLACEHOLDER


def test_a_commit_replaces_an_unfinished_publication(tmp_path, unfinished):
    files, manifest = unfinished

    assert swap_for(files, manifest).commit("new manifest", PLACEHOLDER) == SwapResult()

    assert contents(tmp_path) == NEW_GENERATION


def test_a_manifest_that_cannot_be_read_stops_the_swap_unchanged(tmp_path, generation):
    files, manifest = generation
    before = contents(tmp_path)

    def unreadable(_manifest):
        raise PermissionError("Operation not permitted")

    swap = swap_for(files, manifest, is_placeholder=unreadable)
    with pytest.raises(PermissionError, match="Operation not permitted"):
        swap.commit("new manifest", PLACEHOLDER)

    assert contents(tmp_path) == before
