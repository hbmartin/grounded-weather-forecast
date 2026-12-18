"""The rollback runbook's save and restore scripts, run as an operator pastes
them: their text comes from the runbook itself."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

RUNBOOK = Path(__file__).parents[1] / "docs/launchd/runtime-cutover.md"
SHELLS = [shell for shell in ("zsh", "bash", "sh") if shutil.which(shell)]
HISTORY_NAME = "predict history.parquet"  # a space must not split the set

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="POSIX shell scripts"),
    pytest.mark.skipif(shutil.which("shasum") is None, reason="needs shasum"),
]


def _scripts() -> tuple[str, str]:
    text = RUNBOOK.read_text()
    section = text[
        text.index("## Keep history across a rollback") : text.index(
            "## Recover an interrupted prediction"
        )
    ]
    blocks = [
        "\n".join(line.removeprefix("   ") for line in block.splitlines()) + "\n"
        for block in re.findall(r"```sh\n(.*?)```", section, re.DOTALL)
        if block.lstrip().startswith("sh -eu -s --")
    ]
    save, restore = blocks
    return save, restore


def _run(shell, script, tmp_path, **env):
    """``script`` pasted into ``shell``, without the user's startup files."""
    flags = (
        ["-f"]
        if shell == "zsh"
        else ["--norc", "--noprofile"]
        if shell == "bash"
        else []
    )
    return subprocess.run(  # noqa: S603 -- the runbook's own text, a known shell
        [shell, *flags, "-c", script],
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _runtime(root: Path) -> Path:
    """A runtime as bf1547e leaves it: no repair queue, no notes file."""
    data = root / "data"
    (data / "served_forecasts").mkdir(parents=True)
    (data / HISTORY_NAME).write_text("history before")
    (data / "predict history.surrogate-issues.json").write_text("[]")
    (data / "served_forecasts" / "a.json").write_text("20")
    return data / HISTORY_NAME


def _tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): path.read_text()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("shell", SHELLS)
def test_a_rollback_restores_the_set_and_its_absences(tmp_path, shell):
    """Pasted into zsh, ``for name in $SET`` was one word, and the scripts
    saved and restored nothing (2026-12-18 review)."""
    save, restore = _scripts()
    history = _runtime(tmp_path)
    data = history.parent
    before = _tree(data)
    env = {
        "HISTORY": str(history),
        "SNAP": str(tmp_path / "snap"),
        "AWAY": str(tmp_path / "away"),
    }
    saved = _run(shell, save, tmp_path, **env)
    assert saved.returncode == 0, saved.stderr
    assert (tmp_path / "snap" / "absent.txt").read_text().splitlines() == [
        "history_repairs",
        "history_repairs.notes.json",
    ]
    # The rollback period: an older writer, and a queue and notes file.
    history.write_text("history during")
    (data / "served_forecasts" / "b.json").write_text("21")
    (data / "history_repairs").mkdir()
    (data / "history_repairs" / "e.json").write_text("{}")
    (data / "history_repairs.notes.json").write_text("{}")
    restored = _run(shell, restore, tmp_path, **env)
    assert restored.returncode == 0, restored.stderr
    assert _tree(data) == before
    assert not (data / "history_repairs").exists()
    assert (tmp_path / "away" / "served_forecasts" / "b.json").exists()
    assert (tmp_path / "away" / "history_repairs.notes.json").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_a_copy_that_fails_stops_the_save(tmp_path):
    """A failed copy left ``served_forecasts/`` out of both the snapshot and
    ``absent.txt``, and the script still exited 0 (2026-12-18 review)."""
    save, _ = _scripts()
    history = _runtime(tmp_path)
    unreadable = history.parent / "served_forecasts" / "a.json"
    unreadable.chmod(0)
    try:
        saved = _run(
            SHELLS[0], save, tmp_path, HISTORY=str(history), SNAP=str(tmp_path / "s")
        )
    finally:
        unreadable.chmod(0o600)
    assert saved.returncode != 0
    assert "saved" not in saved.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_a_move_that_fails_restores_nothing(tmp_path):
    """A failed move let the next command copy saved archives into the
    still-live directory, mixing the two, and the script exited 0
    (2026-12-18 review). Every move finishes before any restore."""
    save, restore = _scripts()
    history = _runtime(tmp_path)
    data = history.parent
    env = {
        "HISTORY": str(history),
        "SNAP": str(tmp_path / "snap"),
        "AWAY": str(tmp_path / "away"),
    }
    assert _run(SHELLS[0], save, tmp_path, **env).returncode == 0
    (data / "served_forecasts" / "b.json").write_text("21")
    during = _tree(data)
    data.chmod(0o500)  # nothing can leave the live directory
    try:
        restored = _run(SHELLS[0], restore, tmp_path, **env)
    finally:
        data.chmod(0o700)
    assert restored.returncode != 0
    assert _tree(data) == during


def test_a_snapshot_that_does_not_account_for_a_member_restores_nothing(tmp_path):
    save, restore = _scripts()
    history = _runtime(tmp_path)
    env = {
        "HISTORY": str(history),
        "SNAP": str(tmp_path / "snap"),
        "AWAY": str(tmp_path / "away"),
    }
    assert _run(SHELLS[0], save, tmp_path, **env).returncode == 0
    shutil.rmtree(tmp_path / "snap" / "served_forecasts")
    restored = _run(SHELLS[0], restore, tmp_path, **env)
    assert restored.returncode != 0
    assert "does not account for served_forecasts" in restored.stderr
    assert not (tmp_path / "away").exists()
    assert (history.parent / "served_forecasts" / "a.json").exists()
