"""Files replaced together: readers see the new set, the old set, or a refusal."""

import json
from pathlib import Path

import pytest

from grounded_weather_forecast.dataset.file_swap import FileSwap, FileSwapError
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

    assert swap_for(files, manifest).commit("new manifest", PLACEHOLDER) == ()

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

    assert raised.value.unrestored == ()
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

    leftovers = swap_for(files, manifest).commit("new manifest", PLACEHOLDER)

    assert len(leftovers) == 3
    assert all(path.name.endswith(".keep") for path in leftovers)
    assert manifest.read_text() == "new manifest"
