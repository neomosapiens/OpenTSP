"""Public regression tests for OTS_ASM bare/absolute/relative/invalid path resolution.

Exercises the shipped public compile_onnx -> load -> invoke API against real ISS
using the approved ots-asm executable (no mocks, no skips, no reference overrides).
"""
import hashlib
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _resolve_approved_asm() -> Path:
    raw = os.environ["OTS_ASM"]
    found = shutil.which(raw) if "/" not in raw else raw
    if not found or not Path(found).is_file():
        raise FileNotFoundError(f"approved OTS_ASM executable not found: {raw!r}")
    return Path(found).resolve()


def _sha256(path: Path) -> str:
    h_obj = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h_obj.update(chunk)
    return h_obj.hexdigest()


def _make_add_model() -> onnx.ModelProto:
    m = h.make_model(
        h.make_graph(
            [h.make_node("Add", ["x", "y"], ["z"])],
            "asm_path_add",
            [
                h.make_tensor_value_info("x", T.FLOAT, [4]),
                h.make_tensor_value_info("y", T.FLOAT, [4]),
            ],
            [h.make_tensor_value_info("z", T.FLOAT, [4])],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=9,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _run_compile_and_invoke(model_bytes: bytes, x: np.ndarray, y: np.ndarray,
                            profile: str, asm_val: str, path_val: str, cwd: Path) -> bytes:
    old_asm = os.environ.get("OTS_ASM")
    old_path = os.environ.get("PATH")
    old_cwd = Path.cwd()
    try:
        os.environ["OTS_ASM"] = asm_val
        os.environ["PATH"] = path_val
        os.chdir(cwd)
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "model.onnx"
            mp.write_bytes(model_bytes)
            with load(compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile=profile))) as run:
                got = np.asarray(next(iter(run.invoke({"x": x, "y": y}).outputs.values())))
                return got.tobytes()
    finally:
        os.chdir(old_cwd)
        if old_asm is None:
            os.environ.pop("OTS_ASM", None)
        else:
            os.environ["OTS_ASM"] = old_asm
        if old_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old_path


class TestAssemblerProgramPath(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._old_hook = sys.unraisablehook
        sys.unraisablehook = self._unraisables.append
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.asm_src = _resolve_approved_asm()
        self.asm_sha = _sha256(self.asm_src)
        self.pathbin = self.root / "pathbin"
        self.pathbin.mkdir()
        self.asm_copy = self.pathbin / "ots-asm"
        shutil.copy2(self.asm_src, self.asm_copy)
        self.assertEqual(_sha256(self.asm_copy), self.asm_sha)
        self.unrelated_cwd = self.root / "unrelated_cwd"
        self.unrelated_cwd.mkdir()
        self.model_bytes = _make_add_model().SerializeToString()
        self.x = np.array([1.0, -0.0, 2.5, 4.0], dtype=np.float32)
        self.y = np.array([10.0, 0.0, 0.5, 32.0], dtype=np.float32)
        self.want_bytes = (self.x + self.y).astype(np.float32).tobytes()

    def tearDown(self):
        sys.unraisablehook = self._old_hook
        self._td.cleanup()
        self.assertEqual(self._unraisables, [])

    def test_bare_absolute_and_relative_match_iss_bits(self):
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                got_abs = _run_compile_and_invoke(
                    self.model_bytes, self.x, self.y, profile,
                    str(self.asm_src), "/usr/bin:/bin", self.unrelated_cwd,
                )
                got_bare = _run_compile_and_invoke(
                    self.model_bytes, self.x, self.y, profile,
                    "ots-asm", f"{self.pathbin}:/usr/bin:/bin", self.unrelated_cwd,
                )
                got_rel = _run_compile_and_invoke(
                    self.model_bytes, self.x, self.y, profile,
                    "./ots-asm", "/usr/bin:/bin", self.pathbin,
                )
                self.assertEqual(got_abs, self.want_bytes)
                self.assertEqual(got_bare, self.want_bytes)
                self.assertEqual(got_rel, self.want_bytes)
                self.assertEqual(got_bare, got_abs)
                self.assertEqual(got_rel, got_abs)

    def test_missing_bare_and_no_implicit_cwd_fallback(self):
        # Put approved ots-asm in cwd, but keep PATH free of cwd (including empty entry test).
        with self.subTest(case="missing_bare"):
            with self.assertRaises((CompilationError, FileNotFoundError)) as ctx:
                _run_compile_and_invoke(
                    self.model_bytes, self.x, self.y, "mini",
                    "ots-asm", "/usr/bin:/bin", self.unrelated_cwd,
                )
            self.assertRegex(str(ctx.exception), r"(No such file|not found|ots-asm)")

        with self.subTest(case="no_cwd_search_on_empty_path_entry"):
            with self.assertRaises((CompilationError, FileNotFoundError)):
                _run_compile_and_invoke(
                    self.model_bytes, self.x, self.y, "mini",
                    "ots-asm", ":/usr/bin:/bin", self.pathbin,
                )

    def test_invalid_explicit_paths_do_not_fall_back_to_path(self):
        missing_abs = self.root / "does-not-exist" / "ots-asm"
        nonexec = self.root / "nonexec-ots-asm"
        nonexec.write_text("#!/bin/sh\nexit 0\n")
        nonexec.chmod(stat.S_IRUSR | stat.S_IWUSR)
        good_path = f"{self.pathbin}:/usr/bin:/bin"

        for label, bad_val in (
            ("missing_abs", str(missing_abs)),
            ("missing_rel", "./no-such-ots-asm"),
            ("nonexec_abs", str(nonexec)),
        ):
            with self.subTest(case=label):
                with self.assertRaises((CompilationError, FileNotFoundError, PermissionError, OSError)):
                    _run_compile_and_invoke(
                        self.model_bytes, self.x, self.y, "mini",
                        bad_val, good_path, self.unrelated_cwd,
                    )


if __name__ == "__main__":
    unittest.main()
