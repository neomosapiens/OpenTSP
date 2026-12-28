"""The IR runner must reject an altered population, even if every remaining test passes."""

import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


class Population(unittest.TestCase):
    def execute(self, mutate, reason=None):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "IR"
            report = Path(work) / "result.json"
            shutil.copytree(args.test_dir, source)
            mutate(source)
            p = subprocess.run([sys.executable, Path(__file__).with_name("compiler_ir_check.py"),
                                "--tspc-opt", args.tspc_opt, "--filecheck", args.filecheck,
                                "--test-dir", source], capture_output=True, text=True, env={
                                    **os.environ, "TSPC_IR_INVENTORY": str(args.inventory),
                                    "TSPC_IR_REPORT": str(report)})
            if reason:
                self.assertEqual(p.returncode, 1, "altered population passed or crashed")
                self.assertIn(reason, p.stderr)
            else:
                self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(report.is_file(), "missing case comparison")
            data = json.loads(report.read_text())
            self.assertEqual(data["passed"], reason is None)
            self.assertEqual(bool(data["differences"]), bool(reason))
            if not reason:
                self.assertEqual(data["expected"], data["observed"])
                self.assertGreaterEqual(len(data["expected"]), 34)

    def test_missing_suite(self):
        self.execute(lambda d: (d / "ports-invalid.mlir").unlink(), "missing")

    def test_missing_one_diagnostic_and_its_input(self):
        def drop(root):
            path = root / "ports-invalid.mlir"
            path.write_text(path.read_text().rsplit("// -----", 1)[0])
        self.execute(drop, "missing")

    def test_duplicate(self):
        def duplicate(root):
            path = root / "ports.mlir"
            path.write_text(path.read_text().splitlines()[0] + "\n" + path.read_text())
        self.execute(duplicate, "duplicate")

    def test_unplanned_case(self):
        self.execute(lambda d: shutil.copyfile(d / "graph.mlir", d / "extra.mlir"), "extra")

    def test_complete(self):
        self.execute(lambda d: None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--tspc-opt", required=True)
    parser.add_argument("--filecheck", required=True)
    args, rest = parser.parse_known_args()
    unittest.main(argv=[__file__, *rest])
