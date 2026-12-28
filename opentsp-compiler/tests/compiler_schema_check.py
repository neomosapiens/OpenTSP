"""External ONNX schema census and exact native declaration comparison.

Run with --driver historical to measure the prior public contract. That mode
is a negative control and must fail when the historical surface is narrower.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import unittest

import onnx
from onnx import defs


def parameters(items):
    return [{"slot": slot, "name": p.name, "variable": p.type_str, "allowed": sorted(p.types),
             "presence": p.option.name, "homogeneous": p.is_homogeneous, "minimum": p.min_arity}
            for slot, p in enumerate(items)]


def declaration(s):
    return {
        "domain": s.domain, "name": s.name, "overload": "", "since": s.since_version,
        "deprecated": s.deprecated, "determinism": s.node_determinism.value,
        "inputs": parameters(s.inputs), "outputs": parameters(s.outputs),
        "input_bounds": [s.min_input, s.max_input], "output_bounds": [s.min_output, s.max_output],
        "attributes": {
            name: {"type": a.type.value, "required": a.required,
                   "default": a.default_value.SerializeToString(deterministic=True).hex()}
            for name, a in sorted(s.attributes.items())},
        "variables": {p.type_param_str: sorted(p.allowed_type_strs) for p in s.type_constraints},
        "functions": sorted(s.function_opset_versions),
        "context_functions": sorted(s.context_dependent_function_opset_versions),
        "shape_inference": s.has_type_and_shape_inference_function,
        "data_propagation": s.has_data_propagation_function,
    }


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def key(r):
    return (r["domain"], r["name"], r["since"], r["overload"])


class Schemas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if onnx.__version__ != "1.23.2":
            raise RuntimeError("the independent source inventory requires ONNX 1.23.2")
        cls.history = list(defs.get_all_schemas_with_history())
        cls.report = {"version": onnx.__version__, "queries": []}

    @classmethod
    def tearDownClass(cls):
        args.report.write_text(json.dumps(cls.report, indent=2) + "\n")

    def query(self, opset):
        if args.driver == "historical":
            from tspc.onnx_contract import signatures
            try:
                rows = signatures(opset if isinstance(opset, int) else 18)["operators"]
            except onnx.onnx_cpp2py_export.defs.SchemaError as exc:
                self.report.setdefault("baseline_errors", {})[opset] = str(exc)
                return []
            return [dict(domain="", name=name, since=sig["since"], overload="") for name, sig in rows.items()]
        run = subprocess.run([args.driver, f"--onnx-schemas={opset}"], check=False, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def test_history_and_effective_versions(self):
        for opset, count in (("history", 659), (18, 186), (21, 193), (28, None), (11, None), (1, None)):
            with self.subTest(opset=opset):
                pool = self.history
                if opset != "history":
                    # Build the expected name set from the entire upstream
                    # registry and use its individual lookup API for each.
                    names = {s.name for s in pool if not s.domain and s.since_version <= opset}
                    pool = [defs.get_schema(n, opset, "") for n in sorted(names)]
                expected = sorted(map(declaration, pool), key=key)
                if count is not None:
                    self.assertEqual(len(expected), count)
                observed = sorted(self.query(opset), key=key)
                exp, got = Counter(map(key, expected)), Counter(map(key, observed))
                changes = []
                required = {key(r): r for r in expected}
                for row in observed:
                    if key(row) in required and required[key(row)] != row:
                        other = required[key(row)]
                        changes.append([key(row), sorted(k for k in set(other) | set(row) if other.get(k) != row.get(k))])
                record = {"opset": opset, "expected": len(expected), "observed": len(observed),
                          "expected_sha256": fingerprint(expected), "observed_sha256": fingerprint(observed),
                          "missing": list((exp - got).elements()), "extra": list((got - exp).elements()),
                          "changed": changes}
                self.report["queries"].append(record)
                self.assertEqual(exp, got, f"missing={sum((exp-got).values())} extra={sum((got-exp).values())}")
                self.assertFalse(changes, changes[:3])
                self.assertEqual(expected, observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args, rest = parser.parse_known_args()
    unittest.main(argv=[__file__, *rest])
