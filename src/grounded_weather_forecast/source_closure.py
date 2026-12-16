"""The first-party source a computation can import, and a digest of it.

A static walk of ``import`` statements, at any depth in a module, including
function-local and ``TYPE_CHECKING`` imports: over-inclusion only costs an
unnecessary identity rotation, while a missed module would let changed code
reuse stale evidence. The package does not import first-party modules by
string, so the walk sees every edge.
"""

import ast
import hashlib
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path


def module_files(package_dir: Path) -> dict[str, Path]:
    """Dotted name -> file for every Python module in ``package_dir``."""
    modules: dict[str, Path] = {}
    for path in sorted(package_dir.rglob("*.py")):
        parts = path.relative_to(package_dir.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = path
    return modules


def _imported_names(tree: ast.AST, package: str) -> Iterator[str]:
    """Dotted names a module's imports may load, relative ones resolved."""
    anchor = package.split(".")
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=aliases):
                yield from (alias.name for alias in aliases)
            case ast.ImportFrom(module=module, names=aliases, level=level):
                base = anchor[: len(anchor) - level + 1] if level else []
                target = ".".join([*base, *([module] if module else [])])
                yield target
                yield from (f"{target}.{alias.name}" for alias in aliases)


def _with_parents(name: str, modules: Mapping[str, Path]) -> Iterator[str]:
    """The nearest real module for ``name`` and every package above it."""
    while name and name not in modules:
        name = name.rpartition(".")[0]
    parts = name.split(".") if name else []
    for index in range(1, len(parts) + 1):
        if (candidate := ".".join(parts[:index])) in modules:
            yield candidate


def imported_modules(name: str, modules: Mapping[str, Path]) -> frozenset[str]:
    """First-party modules that importing ``name`` executes directly."""
    path = modules[name]
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    root = name.split(".", maxsplit=1)[0]
    tree = ast.parse(path.read_bytes(), filename=str(path))
    return frozenset(
        found
        for imported in _imported_names(tree, package)
        if imported == root or imported.startswith(f"{root}.")
        for found in _with_parents(imported, modules)
    )


def import_closure(
    modules: Mapping[str, Path],
    roots: Iterable[str],
    boundary: Collection[str] = (),
) -> tuple[str, ...]:
    """Every module reachable from ``roots`` without entering ``boundary``."""
    seen: set[str] = set()
    pending = [root for root in roots if root not in boundary]
    unknown = [root for root in pending if root not in modules]
    if unknown:
        msg = f"unknown root modules: {', '.join(sorted(unknown))}"
        raise ValueError(msg)
    while pending:
        if (name := pending.pop()) in seen:
            continue
        seen.add(name)
        pending.extend(
            module
            for module in imported_modules(name, modules)
            if module not in seen and module not in boundary
        )
    return tuple(sorted(seen))


def source_digest(modules: Mapping[str, Path], names: Iterable[str]) -> str:
    """SHA-256 over each named module's dotted name and exact bytes."""
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(modules[name].read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
