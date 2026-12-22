"""Files replaced together: readers see the new set, the old set, or a refusal."""

import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest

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


def swap_for(files, manifest):
    swap = FileSwap(manifest)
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

    with pytest.raises(ValueError, match="archive changed"):
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER, check=changed)

    assert contents(tmp_path) == before


def test_a_failure_puts_every_replaced_file_back(tmp_path, generation, monkeypatch):
    files, manifest = generation
    before = contents(tmp_path)
    fail_replacing(monkeypatch, files["second.txt"], OSError("disk full"))

    with pytest.raises(FileSwapError) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert raised.value.rollback.unrestored == ()
    assert str(raised.value) == "disk full; the previous files are back in place"
    assert contents(tmp_path) == before


def test_files_without_a_previous_version_are_removed_again(tmp_path, monkeypatch):
    files = {"first.txt": tmp_path / "first.txt", "second.txt": tmp_path / "second.txt"}
    manifest = tmp_path / "manifest.json"
    fail_replacing(monkeypatch, files["second.txt"], OSError("disk full"))

    with pytest.raises(FileSwapError):
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt):
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert manifest.read_text() == PLACEHOLDER
    assert files["first.txt"].read_text() == "new first.txt"
    assert files["second.txt"].read_text() == "old second.txt"
    (note,) = raised.value.__notes__
    assert "so readers refuse these files" in note


def fail_renames(monkeypatch, *failures):
    """Raise ``error`` on the ``nth`` rename onto ``name`` (counted from 1)."""
    replace = Path.replace
    rules = {(name, nth): error for name, nth, error in failures}
    seen: Counter[str] = Counter()

    def renaming(source, destination):
        name = Path(destination).name
        seen[name] += 1
        if (error := rules.get((name, seen[name]))) is not None:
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
# placeholder when the swap fails before it commits.
SPARE_FAILS = ("manifest.json", 2, OSError("read-only"))
SECOND_FAILS = ("second.txt", 1, OSError("disk vanished"))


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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert raised.value.__notes__ == [PUBLISHED_NOTE]
    assert contents(tmp_path) == NEW_GENERATION


def test_a_rollback_that_cannot_refuse_reports_the_placeholder_in_place(
    tmp_path, generation, monkeypatch
):
    files, manifest = generation
    fail_renames(monkeypatch, SECOND_FAILS, SPARE_FAILS)

    with pytest.raises(FileSwapError) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(FileSwapError) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(FileSwapError) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(FileSwapError) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER, check=changed)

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

    with pytest.raises(ValueError, match="archive changed") as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER, check=changed)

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

    with pytest.raises(OSError, match="lock unavailable"):
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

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

    with pytest.raises(KeyboardInterrupt) as raised:
        swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert raised.value.__notes__ == [PUBLISHED_NOTE]
    assert contents(tmp_path) == NEW_GENERATION
