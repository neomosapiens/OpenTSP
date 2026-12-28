"""Adverse controls for gate process exit codes; no SDK or native tools needed."""
import os
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent


class ConformanceReportTest(unittest.TestCase):
    def test_failed_full_rerun_invalidates_previous_success(self):
        # Execute the real entry point with a failing unit runner. Native/model
        # imports are unrelated to report publication and remain outside this control.
        source = HERE / 'opentsp_contract_check.py'
        tree = ast.parse(source.read_text())
        entry = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                                 and node.name in ('_argument_parser', 'main')], type_ignores=[])
        suite = SimpleNamespace(addTests=lambda *_: None, countTestCases=lambda: 1)
        loader = SimpleNamespace(loadTestsFromModule=lambda *_: suite, discover=lambda *_args, **_kw: suite,
                                 loadTestsFromName=lambda *_: suite)
        runner = SimpleNamespace(run=lambda *_: SimpleNamespace(wasSuccessful=lambda: False, skipped=[]))
        namespace = {'__name__': __name__, '__file__': str(source), 'argparse': argparse,
                     'os': os, 'shutil': shutil, 'sys': sys, 'Path': Path, 'json': json,
                     'unittest': SimpleNamespace(TestLoader=lambda: loader, TextTestRunner=lambda **_: runner)}
        exec(compile(entry, str(source), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / 'qualification.json'
            report.write_text(json.dumps({'passed': True, 'stale': True}))
            tools = dict.fromkeys(('TSPC_OPT', 'TSPC_SCHED', 'OTS_ASM', 'TSP_ISS'), sys.executable)
            with patch.object(sys, 'argv', ['check', '--full', '--work', temp]), patch.dict(os.environ, tools):
                self.assertEqual(namespace['main'](), 1)
            current = json.loads(report.read_text())
            self.assertFalse(current['passed'])
            self.assertNotIn('stale', current)


class GateExitTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.name = "gate-control-" + uuid.uuid4().hex
        self.env = dict(os.environ, TSPC_TEST_WORK_ROOT=str(self.root / "work"),
                        TSPC_TEST_CPUSET="", CONTROL="same")
        # The old scripts invoke taskset unconditionally. Route its command to the
        # fixture so controls also reproduce the original exit-code bugs on CI.
        self.executable("taskset", '#!/bin/bash\nshift 2\nexec "$@"\n')
        fixture = '''#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
baseline = "baseline" in sys.argv[0]
mode = os.environ["CONTROL"]
if mode == ("baseline_failure" if baseline else "candidate_failure"):
    sys.exit(7)
prefix = pathlib.Path(args[args.index("-o") + 1])
manifest = pathlib.Path(args[args.index("--manifest") + 1])
manifest.write_text(json.dumps({"chips": 1, "chip": [{"id": int(mode == "manifest" and not baseline)}]}))
if mode != "empty":
    prefix.with_name(prefix.name + ".chip0.ots").write_text("bad" if mode == "program" and not baseline else "same")
if mode == "extra" and not baseline:
    prefix.with_name(prefix.name + ".chip1.ots").write_text("unexpected")
'''
        baseline = self.executable("baseline-tspc-sched", fixture)
        candidate = self.executable("candidate-tspc-sched", fixture)
        # Rewrite only the historical hardcoded baseline default, leaving the
        # script's command execution and comparison behavior intact for the red run.
        old = HERE.joinpath("regress_sched.sh").read_text()
        self.regress = self.root / "regress_sched.sh"
        self.regress.write_text(old.replace("B=${TSPC_BASELINE_SCHED:-}", f"B=${{TSPC_BASELINE_SCHED:-{baseline}}}"))
        config = self.root / "env.sh"
        config.write_text(f'export TSPC_SCHED="{candidate}"\nexport OTS_ASM="{candidate}"\n'
                          f'export TSPC_OPT="{candidate}"\nexport P="{HERE.parents[2]}"\n')
        self.env.update(PORBEAGLE_ENV=str(config), TSPC_BASELINE_SCHED=str(baseline),
                        PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        self.l1 = self.root / "input.mlir"
        self.l1.touch()

    def executable(self, name, contents):
        path = self.root / name
        path.write_text(contents)
        path.chmod(0o755)
        return path

    def regress_run(self, mode):
        return subprocess.run(["bash", str(self.regress), self.name, str(self.l1)],
                              env=dict(self.env, CONTROL=mode), capture_output=True, text=True)

    def test_schedule_identity_succeeds(self):
        result = self.regress_run("same")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_schedule_adverse_controls_fail(self):
        for mode in ("manifest", "program", "empty", "extra", "baseline_failure", "candidate_failure"):
            with self.subTest(mode=mode):
                result = self.regress_run(mode)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_tool_fails(self):
        self.env["TSPC_BASELINE_SCHED"] = str(self.root / "missing")
        result = self.regress_run("same")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_profile_check_propagates_failure(self):
        self.executable("taskset", '#!/bin/bash\necho "intentional system check failure"\nexit 7\n')
        # Future portable script invokes python directly when no affinity was requested.
        self.executable("python3", '#!/bin/bash\necho "intentional system check failure"\nexit 7\n')
        result = subprocess.run(["bash", str(HERE / "profile_check.sh"), "model", "ref", "16"],
                                env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tile_runner_checks_all_pipeline_statuses_and_nonempty_selection(self):
        fixtures = self.root / "Tile"
        fixtures.mkdir()
        source = fixtures / "ops.mlir"
        source.write_text("// RUN: tspc-opt %s | tspc-opt | FileCheck %s\nmodule {}\n")
        good = self.executable("good", '#!/bin/bash\ncat\n')
        bad = self.executable("bad", '#!/bin/bash\nexit 7\n')
        runner = HERE / "compiler_ir_check.py"
        def run(opt, check):
            return subprocess.run([sys.executable, str(runner), "--tspc-opt", str(opt),
                                   "--filecheck", str(check), "--test-dir", str(fixtures)],
                                  capture_output=True, text=True)
        result = run(good, good)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for opt, check in ((bad, good), (good, bad), (self.root / "missing", good)):
            result = run(opt, check)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        source.unlink()
        result = run(good, good)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
