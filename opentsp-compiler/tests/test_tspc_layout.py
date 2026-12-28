"""Regression tests for source and installed test layout resolution."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import unittest
import venv

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from tspc_layout import candidate_site_root, is_source_root, native_source_root  # noqa: E402

SUBPROCESS_TIMEOUT_S = 15


def _symlink_relative(link_path: Path, target: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(os.path.relpath(target, link_path.parent))


def _link_complete_backend(dst: Path, source_backend: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    _symlink_relative(dst / "pyproject.toml", source_backend / "pyproject.toml")
    _symlink_relative(dst / "tspc", source_backend / "tspc")
    _symlink_relative(dst / "compiler" / "CMakeLists.txt", source_backend / "compiler" / "CMakeLists.txt")
    _symlink_relative(dst / "compiler" / "lib", source_backend / "compiler" / "lib")
    _symlink_relative(dst / "compiler" / "tools", source_backend / "compiler" / "tools")
    (dst / "tests").mkdir(parents=True, exist_ok=True)


def _create_empty_venv(venv_dir: Path) -> tuple[Path, Path]:
    venv.EnvBuilder(with_pip=False).create(venv_dir)
    py = venv_dir / "bin" / "python"
    proc = subprocess.run(
        [str(py), "-P", "-u", "-B", "-c", "import sysconfig; print(sysconfig.get_path(\"purelib\"))"],
        cwd=venv_dir,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=True,
    )
    purelib = Path(proc.stdout.strip()).resolve()
    return py, purelib


def _run_py(py: Path, code: str, *, cwd: Path, pythonpath: str) -> subprocess.CompletedProcess[str]:
    cmd = [str(py), "-P", "-u", "-B", "-c", code]
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": pythonpath,
    }
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
    )


class TspcLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.real_backend = native_source_root(TESTS)

    def test_source_and_missing_pyproject(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td) / "backend"
            _link_complete_backend(root, self.real_backend)
            self.assertTrue(is_source_root(root))
            self.assertEqual(candidate_site_root(root / "tests"), root.resolve())
            self.assertEqual(native_source_root(root / "tests"), root.resolve())
            (root / "pyproject.toml").unlink()
            self.assertFalse(is_source_root(root))
            with self.assertRaisesRegex(RuntimeError, "native compiler source root not found"):
                native_source_root(root / "tests")

    def test_workdir_run_tests_pairs_with_sibling_backend_only(self) -> None:
        with TemporaryDirectory() as td:
            work = Path(td) / "work"
            backend = work / "backend"
            run_tests = work / "run" / "tests"
            _link_complete_backend(backend, self.real_backend)
            run_tests.mkdir(parents=True)
            self.assertEqual(native_source_root(run_tests), backend.resolve())

            deep = work / "other" / "nested" / "tests"
            deep.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "native compiler source root not found"):
                native_source_root(deep)

            (backend / "compiler" / "lib").unlink()
            with self.assertRaisesRegex(RuntimeError, "native compiler source root not found"):
                native_source_root(run_tests)

    def test_installed_site_rejects_shadowed_and_missing_purelib(self) -> None:
        with TemporaryDirectory() as td:
            td_path = Path(td).resolve()
            run_tests = td_path / "run" / "tests"
            neutral = td_path / "neutral"
            run_tests.mkdir(parents=True)
            neutral.mkdir()

            rogue = td_path / "rogue"
            _symlink_relative(rogue / "tspc", self.real_backend / "tspc")

            empty_py, empty_purelib = _create_empty_venv(td_path / "empty_venv")
            self.assertFalse((empty_purelib / "tspc").exists())
            miss_code = (
                "from pathlib import Path; "
                f"import tspc_layout as tl; tl.candidate_site_root(Path({str(run_tests)!r}))"
            )
            miss_res = _run_py(empty_py, miss_code, cwd=neutral, pythonpath=str(TESTS))
            self.assertNotEqual(miss_res.returncode, 0)
            self.assertIn("not found under purelib", miss_res.stderr)
            self.assertIn(str(empty_purelib), miss_res.stderr)

            active_purelib = Path(sysconfig.get_path("purelib") or "").resolve()
            if (active_purelib / "tspc" / "__init__.py").is_file():
                check_py = Path(sys.executable)
                check_purelib = active_purelib
            else:
                check_py, check_purelib = _create_empty_venv(td_path / "fixture_venv")
                shutil.copytree(self.real_backend / "tspc", check_purelib / "tspc")

            ok_code = (
                "from pathlib import Path; "
                f"import tspc_layout as tl; print(tl.candidate_site_root(Path({str(run_tests)!r})))"
            )
            ok_res = _run_py(check_py, ok_code, cwd=rogue, pythonpath=str(TESTS))
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
            self.assertEqual(Path(ok_res.stdout.strip()).resolve(), check_purelib)

            shadow_res = _run_py(
                check_py,
                miss_code,
                cwd=neutral,
                pythonpath=str(rogue) + os.pathsep + str(TESTS),
            )
            self.assertNotEqual(shadow_res.returncode, 0)
            self.assertIn("shadowed", shadow_res.stderr)
            self.assertIn(str((self.real_backend / "tspc").resolve()), shadow_res.stderr)

            empty_entry_code = (
                "from pathlib import Path; import sys; "
                "sys.path.insert(0, \"\"); "
                f"import tspc_layout as tl; "
                f"tl.candidate_site_root(Path({str(run_tests)!r}), resolve_empty_path_as=Path({str(rogue)!r}))"
            )
            empty_entry_res = _run_py(check_py, empty_entry_code, cwd=neutral, pythonpath=str(TESTS))
            self.assertNotEqual(empty_entry_res.returncode, 0)
            self.assertIn("shadowed", empty_entry_res.stderr)
            self.assertIn(str((self.real_backend / "tspc").resolve()), empty_entry_res.stderr)


if __name__ == "__main__":
    unittest.main()
