"""Adverse numerical gate controls, with hardware/model dependencies replaced at their boundary."""
import importlib.util
import ast
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent


def load_fixture(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    tile = SimpleNamespace(VL=320, add=np.add)
    import tspc
    with patch.object(tspc, "tile_ref", tile, create=True), patch.object(tspc, "iss", SimpleNamespace(), create=True):
        spec.loader.exec_module(module)
    return module


class NumericalGateControls(unittest.TestCase):
    def test_profile_failure_replaces_stale_success_with_partial_evidence(self):
        import profile_matrix_check as matrix
        supported = [{'profile': f'p{i}'} for i in range(24)]
        rejected = [{'profile': f'r{i}'} for i in range(6)]
        def check(info, *_):
            if info['profile'] == 'p1':
                raise RuntimeError('native resource failure')
            return {'profile': info['profile'], 'passed': True}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report.json'
            output.write_text(json.dumps({'passed': True, 'stale': True}))
            argv = ['matrix', '--full', '--work', temp, '--out', str(output),
                    '--tspc-opt', sys.executable, '--tspc-sched', sys.executable, '--asm', sys.executable]
            with patch.object(sys, 'argv', argv), patch.object(matrix, '_discover_profiles',
                    return_value=(supported, rejected)), patch.object(matrix, '_test_supported_profile', check):
                with self.assertRaisesRegex(RuntimeError, 'native resource failure'):
                    matrix.main()
            report = json.loads(output.read_text())
            self.assertFalse(report['passed'])
            self.assertNotIn('stale', report)
            self.assertEqual(report['supported_tested'], 1)
            self.assertEqual(report['failure']['profile'], 'p1')

    def test_generalization_rejects_nonfinite_and_partial_comparisons(self):
        # Load the numerical helpers alone: importing the campaign would require
        # PyTorch and model packages unrelated to these scalar acceptance rules.
        tree = ast.parse((HERE / "generalization_check.py").read_text())
        helpers = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                                   and node.name in ("_cos_sim", "_verify_case_numerics")], type_ignores=[])
        namespace = {"np": np}
        exec(compile(helpers, "generalization_check.py", "exec"), namespace)
        verify = namespace["_verify_case_numerics"]
        valid = [np.array([[1., 2.]], np.float32)]
        for actual, expected in (([np.array([[np.nan, 2.]], np.float32)], valid),
                                 (valid * 2, valid), ([], []),
                                 ([np.array([1., 2.], np.float32)], valid)):
            with self.subTest(actual=actual, expected=expected):
                result = {"passed": True}
                verify(result, actual, expected, "f16")
                self.assertFalse(result["passed"], result)

    def test_iss_micro_rejects_wrong_output(self):
        fixture = load_fixture("iss_micro")
        class Machine:
            def write_vec(self, *args):
                pass
            def run(self, *args):
                return ("done", 1)
            def read_vec(self, *args):
                return np.zeros(320, np.float32)
        fixture.iss = SimpleNamespace(assemble=lambda *args: b"elf", Machine=Machine)
        with patch.object(sys, "argv", ["iss_micro.py", sys.executable]):
            with self.assertRaises(AssertionError):
                fixture.main()

    def test_iss_micro_rejects_diagnostics_even_with_correct_output(self):
        fixture = load_fixture("iss_micro")
        class Machine:
            def __init__(self):
                self.values = []
            def write_vec(self, slices, address, value):
                self.values.append(value)
            def run(self, *args):
                return (b"", 1, ["intentional device diagnostic"])
            def read_vec(self, *args):
                return np.add(*self.values)
        fixture.iss = SimpleNamespace(assemble=lambda *args: b"elf", Machine=Machine)
        with patch.object(sys, "argv", ["iss_micro.py", sys.executable]):
            with self.assertRaises(AssertionError):
                fixture.main()

    def test_tile_twin_rejects_bad_nonfinite_and_empty_results(self):
        fixture = load_fixture("tile_twin_check")
        good = {"tokens": 2, "argmax_agree": "2/2", "max_abs_logit_diff": 0.01,
                "max_abs_hidden_diff_per_layer": [0.01]}
        fixture.check_result(good, 0.05, 0.05, 1.0)
        for key, value in (("tokens", 0), ("argmax_agree", "1/2"),
                           ("max_abs_logit_diff", 0.1), ("max_abs_logit_diff", float("nan")),
                           ("max_abs_hidden_diff_per_layer", [float("inf")]),
                           ("max_abs_hidden_diff_per_layer", [])):
            with self.subTest(key=key, value=value), self.assertRaises((ValueError, AssertionError)):
                fixture.check_result(dict(good, **{key: value}), 0.05, 0.05, 1.0)


if __name__ == "__main__":
    unittest.main()
