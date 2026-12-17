import errno
import os
import stat
from pathlib import Path

import polars as pl
import pytest

from grounded_weather_forecast.storage import atomic_write_parquet, atomic_write_text
from grounded_weather_forecast.storage import stage_text


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode semantics")
def test_new_atomic_outputs_follow_umask(tmp_path):
    previous = os.umask(0o022)
    try:
        parquet = tmp_path / "scores.parquet"
        text = tmp_path / "state.json"
        atomic_write_parquet(pl.DataFrame({"x": [1]}), parquet)
        atomic_write_text("{}", text)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(parquet.stat().st_mode) == 0o644
    assert stat.S_IMODE(text.stat().st_mode) == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode semantics")
def test_atomic_replacement_preserves_existing_mode(tmp_path):
    parquet = tmp_path / "scores.parquet"
    text = tmp_path / "state.json"
    pl.DataFrame({"x": [0]}).write_parquet(parquet)
    text.write_text("old", encoding="utf-8")
    parquet.chmod(0o640)
    text.chmod(0o660)

    atomic_write_parquet(pl.DataFrame({"x": [1]}), parquet)
    atomic_write_text("new", text)

    assert stat.S_IMODE(parquet.stat().st_mode) == 0o640
    assert stat.S_IMODE(text.stat().st_mode) == 0o660
    assert pl.read_parquet(parquet)["x"].to_list() == [1]
    assert text.read_text(encoding="utf-8") == "new"


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode semantics")
@pytest.mark.parametrize("durable", [False, True])
def test_read_only_destination_is_replaced_and_keeps_mode(tmp_path, durable):
    path = tmp_path / "read-only.json"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o444)
    atomic_write_text("new", path, durable=durable)
    assert path.read_text(encoding="utf-8") == "new"
    assert stat.S_IMODE(path.stat().st_mode) == 0o444


def test_interrupted_stage_cleans_temporary_file(tmp_path, monkeypatch):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(type(tmp_path), "open", interrupted)
    with pytest.raises(KeyboardInterrupt):
        stage_text("new", tmp_path / "state.json")
    assert not list(tmp_path.glob("*.tmp"))


def test_durable_write_preserves_original_if_file_sync_fails(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("original")

    def fail_sync(_descriptor):
        raise OSError("fixture sync failure")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="fixture sync failure"):
        atomic_write_text("new", path, durable=True)
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]


def staged_unlink_fails(monkeypatch):
    """EIO from any unlink of a staged ``.tmp`` sibling."""
    unlink = Path.unlink

    def failing(self, *args, **kwargs):
        if self.name.endswith(".tmp"):
            raise OSError(errno.EIO, "fixture unlink failure")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing)


@pytest.mark.parametrize("kind", ["parquet", "text"])
def test_a_cleanup_fault_after_the_replace_is_not_a_failed_write(
    tmp_path, monkeypatch, kind
):
    """The stage was unlinked in ``finally`` even after a successful rename,
    so its EIO reported a published file as unwritten (2026-12-17 review)."""
    path = tmp_path / f"state.{kind}"
    staged_unlink_fails(monkeypatch)
    if kind == "parquet":
        atomic_write_parquet(pl.DataFrame({"x": [1]}), path)
        assert pl.read_parquet(path)["x"].to_list() == [1]
    else:
        atomic_write_text("new", path)
        assert path.read_text() == "new"
    assert list(tmp_path.iterdir()) == [path]


def test_a_failed_replace_raises_and_removes_the_stage(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("original")

    def refuse(_self, _target):
        raise OSError(errno.EXDEV, "fixture replace failure")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="fixture replace failure"):
        atomic_write_text("new", path)
    assert path.read_text() == "original"
    assert list(tmp_path.iterdir()) == [path]
