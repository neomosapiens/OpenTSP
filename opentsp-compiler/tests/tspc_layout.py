"""Resolve candidate tspc and native source roots for source and installed layouts."""
from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import sysconfig


def is_source_root(root: Path) -> bool:
    """Return True when root is a backend source checkout or extracted sdist."""
    return (root / "tspc").is_dir() and (root / "pyproject.toml").is_file()


def _is_complete_backend(root: Path) -> bool:
    return (
        is_source_root(root)
        and (root / "compiler" / "CMakeLists.txt").is_file()
        and (root / "compiler" / "lib").is_dir()
        and (root / "compiler" / "tools").is_dir()
    )


def candidate_site_root(
    tests_dir: Path,
    *,
    resolve_empty_path_as: Path | None = None,
) -> Path:
    """Return the verified candidate site root containing tspc without importing tspc.

    Source layout binds to tests_dir.parent when both tspc/ and pyproject.toml
    exist. Installed tests-only layout binds strictly to the active interpreter
    sysconfig purelib and fails closed if tspc is missing, shadowed, or resolves
    outside purelib.
    """
    root = tests_dir.resolve().parent
    if is_source_root(root):
        return root
    purelib_raw = sysconfig.get_path("purelib")
    if not purelib_raw:
        raise RuntimeError("cannot determine active interpreter purelib path")
    purelib = Path(purelib_raw).resolve()
    expected_pkg = purelib / "tspc"
    if not expected_pkg.is_dir() or not (expected_pkg / "__init__.py").is_file():
        raise RuntimeError(f"installed tspc package not found under purelib: {purelib}")
    if resolve_empty_path_as is None:
        spec = importlib.util.find_spec("tspc")
    else:
        empty_dir = str(resolve_empty_path_as.resolve())
        search_path = [empty_dir if entry == "" else entry for entry in sys.path]
        spec = importlib.machinery.PathFinder.find_spec("tspc", search_path)
    if spec is None or not spec.origin:
        raise RuntimeError(f"tspc module spec not found (expected under {purelib})")
    origin = Path(spec.origin).resolve()
    if not origin.is_relative_to(expected_pkg):
        raise RuntimeError(f"tspc is shadowed outside active purelib ({expected_pkg}): {origin}")
    return purelib


def native_source_root(tests_dir: Path) -> Path:
    """Return the verified backend root containing native compiler sources.

    Supports exactly two layouts without arbitrary ancestor searching:
    1) source checkout or extracted sdist (tests_dir.parent), and
    2) installed WORK_DIR/run/tests paired with sibling WORK_DIR/backend.
    Raises RuntimeError with an actionable message if absent or incomplete.
    """
    root = tests_dir.resolve().parent
    if _is_complete_backend(root):
        return root
    sibling = root.parent / "backend"
    if root.name == "run" and _is_complete_backend(sibling):
        return sibling
    raise RuntimeError(
        f"native compiler source root not found for {tests_dir}: expected {root}/compiler "
        f"or sibling {sibling}/compiler with pyproject.toml, compiler/CMakeLists.txt, "
        "compiler/lib, compiler/tools, and tspc; run from backend/tests or a WORK_DIR "
        "containing run/tests and backend"
    )
