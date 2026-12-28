"""Build and release selection must preserve the pinned source authority."""
import argparse
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BuildInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="source pins ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_wrong_onnx_build_under_optimization(self):
        values = {}
        for line in (Path(args.driver).absolute().parents[1] / "CMakeCache.txt").read_text().splitlines():
            if not line or line.startswith(("#", "//")):
                continue
            key, _, value = line.partition("=")
            values[key.split(":")[0]] = value
        folder = self.root / "metadata"
        folder.mkdir()
        (folder / "onnx").symlink_to(distribution("onnx").locate_file("onnx"), target_is_directory=True)
        wrong = folder / "onnx-1.23.1.dist-info"
        wrong.mkdir()
        (wrong / "METADATA").write_text("Metadata-Version: 2.1\nName: onnx\nVersion: 1.23.1\n")
        env = {**os.environ, "PYTHONOPTIMIZE": "1",
               "PYTHONPATH": str(folder) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        version = subprocess.check_output(
            [sys.executable, "-c", "import importlib.metadata as m; print(m.version('onnx'))"], env=env)
        self.assertEqual(version.strip(), b"1.23.1")
        config = subprocess.run([values["CMAKE_COMMAND"], "-S", ROOT / "compiler", "-B", self.root / "wrong",
                                 "-GNinja", f"-DPython3_EXECUTABLE={sys.executable}",
                                 *(f"-D{k}={values[k]}" for k in ("MLIR_DIR", "STABLEHLO_BUILD", "STABLEHLO_SRC"))],
                                capture_output=True, env=env)
        self.assertNotEqual(config.returncode, 0, "configured against a different source inventory with -O")
        self.assertIn(b"1.23.2", config.stderr)
        self.assertIn(b"1.23.1", config.stderr)

    def test_release_environment_selects_installed_importer(self):
        script = (ROOT / "tools/release.sh").read_text()
        # Exercise the release writer itself, not the later test-env.sh
        # override that deliberately selects the build-tree tools.
        writer = '} > "$work/env.sh"'
        end = script.index(writer) + len(writer)
        start = script.rindex("\n{\n", 0, end) + 1
        release = self.root / "installed"
        env = {**os.environ, "work": str(self.root), "prefix": str(release),
               "norm_ld_library_path": "", "OPENTSP_ROOT": str(self.root), "OTS_SPEC_DIR": str(self.root / "spec"),
               "TSPC_IMPORT": "/stale/compiler/tspc-import"}
        subprocess.run(["bash", "-e", "-c", script[start:end]], check=True, env=env)
        activate = self.root / "venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.touch()
        output = subprocess.check_output(
            ["bash", "-e", "-c", 'source "$work/env.sh"; printenv TSPC_IMPORT TSPC_OPT TSPC_SCHED'], env=env)
        self.assertEqual(output.decode().splitlines(),
                         [str(release / "bin" / ("tspc-" + tool)) for tool in ("import", "opt", "sched")])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BuildInputs)
    expected = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    args.report.write_text(json.dumps(dict(expected=expected, ran=result.testsRun,
                                           failures=[t.id() for t, _ in result.failures+result.errors])) + "\n")
    sys.exit(not result.wasSuccessful())
