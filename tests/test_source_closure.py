import re
from pathlib import Path

import pytest

from grounded_weather_forecast import evaluation
from grounded_weather_forecast.config import config_fingerprint, load_config
from grounded_weather_forecast.evaluation import (
    EVIDENCE_BOUNDARY,
    EVIDENCE_ROOTS,
    code_identity,
)
from grounded_weather_forecast.source_closure import (
    import_closure,
    module_files,
    source_digest,
)

PACKAGE_FILES = {
    "__init__.py": "",
    "a.py": (
        "from pkg import b\n"
        "import pkg.edge\n\n"
        "def later():\n"
        "    from .c import value\n"
        "    return value\n"
    ),
    "b.py": "import json\n",
    "c.py": "from pkg.d import CONSTANT as value\n",
    "d.py": "CONSTANT = 1\n",
    "edge.py": "from pkg import behind_edge\n",
    "behind_edge.py": "",
    "unused.py": "from pkg import b\n",
    "sub/__init__.py": "",
    "sub/e.py": "from .. import b\nfrom . import f\n",
    "sub/f.py": "",
}


@pytest.fixture
def package(tmp_path: Path) -> Path:
    root = tmp_path / "pkg"
    for name, text in PACKAGE_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_closure_follows_absolute_relative_and_local_imports(package):
    modules = module_files(package)
    assert import_closure(modules, ["pkg.a"]) == (
        "pkg",
        "pkg.a",
        "pkg.b",
        "pkg.behind_edge",
        "pkg.c",
        "pkg.d",
        "pkg.edge",
    )


def test_relative_imports_resolve_against_the_parent_package(package):
    modules = module_files(package)
    assert import_closure(modules, ["pkg.sub.e"]) == (
        "pkg",
        "pkg.b",
        "pkg.sub",
        "pkg.sub.e",
        "pkg.sub.f",
    )


def test_boundary_modules_are_neither_included_nor_entered(package):
    modules = module_files(package)
    closure = import_closure(modules, ["pkg.a"], boundary={"pkg.edge"})
    assert "pkg.edge" not in closure
    assert "pkg.behind_edge" not in closure


def test_unknown_roots_are_refused(package):
    with pytest.raises(ValueError, match="pkg.missing"):
        import_closure(module_files(package), ["pkg.missing"])


def test_digest_rotates_only_on_reachable_source(package):
    modules = module_files(package)
    closure = import_closure(modules, ["pkg.a"])
    before = source_digest(modules, closure)
    (package / "unused.py").write_text("CHANGED = True\n", encoding="utf-8")
    assert source_digest(modules, closure) == before
    (package / "d.py").write_text("CONSTANT = 2\n", encoding="utf-8")
    assert source_digest(modules, closure) != before


def test_evidence_closure_covers_the_code_that_writes_scores():
    package = Path(evaluation.__file__).parent
    closure = set(
        import_closure(module_files(package), EVIDENCE_ROOTS, EVIDENCE_BOUNDARY)
    )
    prefix = "grounded_weather_forecast."
    assert {
        f"{prefix}{name}"
        for name in (
            "backtest.engine",
            "backtest.splits",
            "blenders.grounding",
            "blenders.analog",
            "config",
            "dataset.truth",
            "units",
        )
    } <= closure
    assert (
        not {
            f"{prefix}{name}"
            for name in (
                "cli",
                "dashboard.html",
                "reports.drift",
                "reports.leaderboard",
                "serve.predict",
                "serve.selection",
                "runs",
                "backtest.progress",
            )
        }
        & closure
    )


def test_code_identity_labels_version_and_digest():
    assert re.fullmatch(r".+\+[0-9a-f]{12}", code_identity())


def test_code_identity_is_deterministic():
    first = code_identity()
    code_identity.cache_clear()
    assert code_identity() == first


def test_eprocess_identity_also_covers_its_betting_rule():
    rule = "grounded_weather_forecast.reports.eprocess"
    assert code_identity(rule) != code_identity()


MINIMAL = """
[station]
db_path = "obs.db"
latitude = 34.28
longitude = -117.17
elevation_m = 1400.0

[forecasts]
db_path = "fx.sqlite"
"""


def _fingerprint(tmp_path: Path, extra: str) -> str:
    path = tmp_path / "config.toml"
    path.write_text(MINIMAL + extra, encoding="utf-8")
    return config_fingerprint(load_config(path))


@pytest.mark.parametrize(
    "extra",
    [
        '\n[promotion]\nrule = "legacy"\n',
        '\n[artifacts]\ndir = "elsewhere"\n',
        '\n[reports]\ndir = "elsewhere"\n',
    ],
)
def test_selection_and_output_settings_keep_the_fingerprint(tmp_path, extra):
    assert _fingerprint(tmp_path, extra) == _fingerprint(tmp_path, "")


def test_evaluation_settings_rotate_the_fingerprint(tmp_path):
    rotated = _fingerprint(tmp_path, "\n[backtest]\nstep_days = 14\n")
    assert rotated != _fingerprint(tmp_path, "")
