import hashlib
import inspect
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
            "backtest.inputs",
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


def test_the_betting_rule_source_is_pinned():
    """Any byte of ``reports/eprocess.py`` keys every product's persisted
    wealth, so an edit there resets it all: a scratch-store helper added
    there did (2026-12-17 review). Update this digest only for a change that
    is meant to reset the wealth, and say so in the changelog."""
    source = Path(evaluation.__file__).parent / "reports" / "eprocess.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == (
        "15847bba559825086438a10a0d7d7a5030d23308ad3f8399d22b90a26c366a8f"
    ), "editing reports/eprocess.py resets every product's e-process wealth"


def test_election_plumbing_never_resets_eprocess_wealth():
    """The persisted wealth is keyed on this closure, so code a scoped
    election needs lives outside it: a scratch-store constructor added to
    ``reports/eprocess.py`` reset every product's wealth (2026-12-17
    review)."""
    package = Path(evaluation.__file__).parent
    closure = set(
        import_closure(
            module_files(package),
            (*EVIDENCE_ROOTS, "grounded_weather_forecast.reports.eprocess"),
            EVIDENCE_BOUNDARY,
        )
    )
    prefix = "grounded_weather_forecast."
    assert (
        not {
            f"{prefix}{name}"
            for name in ("cli", "serve.history", "serve.score_scan", "serve.selection")
        }
        & closure
    )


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


def test_score_input_preparation_is_hashed_outside_the_cli():
    """The minute truth grid and each product's request decide score rows
    (2026-12-16 review); they must rotate the identity, while CLI edits do not."""
    from grounded_weather_forecast.backtest import inputs  # noqa: PLC0415

    package = Path(evaluation.__file__).parent
    closure = set(
        import_closure(module_files(package), EVIDENCE_ROOTS, EVIDENCE_BOUNDARY)
    )
    assert inputs.__name__ in closure
    assert "grounded_weather_forecast.cli" not in closure
    cli_source = (package / "cli.py").read_text(encoding="utf-8")
    for preparation in ("truth_minute_grid(", "BacktestRequest(", "MinutelyRequest("):
        assert preparation not in cli_source


def test_the_minute_truth_the_backtest_reads_is_named_inside_the_closure():
    """The minute truth path was spelled out in cli.py and backtest/skip.py,
    outside the evidence closure (2026-12-16 review)."""
    from grounded_weather_forecast.backtest.inputs import (  # noqa: PLC0415
        minute_truth_path,
    )
    from grounded_weather_forecast.dataset.matrix import DatasetPaths  # noqa: PLC0415

    package = Path(evaluation.__file__).parent
    for module in ("cli.py", "backtest/skip.py"):
        assert "truth_minute.parquet" not in (package / module).read_text(
            encoding="utf-8"
        )
    directory = Path("dataset")
    assert minute_truth_path(directory) == DatasetPaths.in_dir(directory).truth_minute


def test_document_assembly_is_part_of_the_serving_identity():
    """The glue between approvals and predict (the request time, truth
    semantics, selections and snapshot) lived in cli.py, outside every
    identity (2026-12-16 review)."""
    from grounded_weather_forecast.evaluation import SERVING_ROOTS  # noqa: PLC0415

    package = Path(evaluation.__file__).parent
    serving = set(
        import_closure(module_files(package), SERVING_ROOTS, EVIDENCE_BOUNDARY)
    )
    assert "grounded_weather_forecast.serve.assemble" in serving
    assert "grounded_weather_forecast.dataset.alignment" in serving
    from grounded_weather_forecast import cli  # noqa: PLC0415

    seam = inspect.getsource(cli._forecast_document)
    for glue in (
        "load_approved_selections(",
        "load_live_snapshot(",
        "approved_release_loaded=",
        "tzinfo",
    ):
        assert glue not in seam


def test_serving_and_election_identities_cover_their_own_code():
    """Selection and serving sit outside the evidence closure, so each needs
    its own identity (2026-12-16 review)."""
    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        SELECTION_ROOTS,
        SERVING_ROOTS,
    )

    package = Path(evaluation.__file__).parent
    modules = module_files(package)
    evidence = set(import_closure(modules, EVIDENCE_ROOTS, EVIDENCE_BOUNDARY))
    election = set(import_closure(modules, SELECTION_ROOTS, EVIDENCE_BOUNDARY))
    serving = set(import_closure(modules, SERVING_ROOTS, EVIDENCE_BOUNDARY))
    prefix = "grounded_weather_forecast."
    assert f"{prefix}serve.predict" not in evidence | election
    assert {f"{prefix}serve.predict", f"{prefix}serve.publish"} <= serving
    assert evidence <= election <= serving
    assert f"{prefix}cli" not in serving


def test_rehearsal_modules_stay_out_of_the_production_serving_identity():
    """Managed issuance has its own identity. Rooting ``policy_inputs`` in
    SERVING_ROOTS pulled the journal and Lab catalog into the production
    ``serving_build`` that the live gate's current-build cohort filters on
    (2026-12-20 review of #263)."""
    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        MANAGED_SERVING_ROOTS,
        SERVING_ROOTS,
        managed_serving_identity,
        serving_identity,
    )

    package = Path(evaluation.__file__).parent
    modules = module_files(package)
    serving = set(import_closure(modules, SERVING_ROOTS, EVIDENCE_BOUNDARY))
    managed = set(import_closure(modules, MANAGED_SERVING_ROOTS, EVIDENCE_BOUNDARY))
    prefix = "grounded_weather_forecast."
    rehearsal = {
        f"{prefix}{name}" for name in ("policy_inputs", "journal", "lab_catalog")
    }
    assert not rehearsal & serving
    assert rehearsal <= managed
    assert serving < managed
    assert managed_serving_identity() != serving_identity()


def test_a_promotion_edit_rotates_only_the_election_identity(tmp_path):
    from dataclasses import replace  # noqa: PLC0415

    from conftest import write_config  # noqa: PLC0415

    from grounded_weather_forecast.evaluation import (  # noqa: PLC0415
        config_fingerprint,
        election_identity,
    )

    config = write_config(tmp_path)
    edited = replace(config, promotion=replace(config.promotion, rule="legacy"))
    assert config_fingerprint(edited) == config_fingerprint(config)
    assert election_identity(edited) != election_identity(config)
