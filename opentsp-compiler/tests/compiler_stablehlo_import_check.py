"""Ordinary StableHLO sources, pinned external declarations and portable artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import unittest

from mlir.dialects import stablehlo

PLAIN = """module {
  func.func @score(%x: tensor<321xf32>, %y: tensor<321xf32>)
       -> (tensor<321xf32>, tensor<321xf32>) {
    %s = stablehlo.add %x, %y : tensor<321xf32>
    %d = stablehlo.subtract %s, %y : tensor<321xf32>
    return %d, %s : tensor<321xf32>, tensor<321xf32>
  }
}"""
ANNOTATED = """module {
  func.func @main(%x: tensor<?x3xf32> {opentsp.name = "x", opentsp.role = "runtime"},
                  %w: tensor<?x3xf32> {porbeagle.name = "weight.0", porbeagle.role = "weight"},
                  %s: tensor<0xi64> {opentsp.name = "old", opentsp.role = "state"})
                  -> (tensor<?x3xf32>, tensor<0xi64> {opentsp.name = "new", opentsp.role = "state"}) {
    %y = stablehlo.multiply %x, %w : tensor<?x3xf32>
    return %y, %s : tensor<?x3xf32>, tensor<0xi64>
  }
}"""
COMPOSITE = """module {
  func.func private @body(%x: tensor<2x1xf32>) -> tensor<2x1xf32> {
    %y = stablehlo.constant dense<1.0> : tensor<2x1xf32>
    return %y : tensor<2x1xf32>
  }
  func.func @main(%x: tensor<2x1xf32>) -> tensor<2x1xf32> {
    %y = "stablehlo.composite"(%x) {name = "opentsp.topk_mask", version = 1 : i32,
      composite_attributes = {k = 1 : i64}, decomposition = @body} : (tensor<2x1xf32>) -> tensor<2x1xf32>
    return %y : tensor<2x1xf32>
  }
}"""
SERVING = {
    "read_rows": 2, "kv_write": 3, "state_read": 2, "state_write": 3, "topk_mask": 1,
    "paged_attention": 5, "paged_attention_masked": 6, "attn_pool_sink": 5, "dual_attn_pool_sink": 6,
    "rope": 3, "rope_partial": 3, "rope_interleaved": 3, "vocab_argmax": 1, "moe_ffn": 4,
    "quantized_linear": 4, "quantized_linear_dynamic": 3, "quantized_linear_groupwise": 3,
}


class Stable(unittest.TestCase):
    def source(self, code, bad=None, entry=None):
        raw = code.encode() if isinstance(code, str) else code
        cmd = [args.opt] if args.historical else [args.driver, "--format=stablehlo"]
        if entry and not args.historical:
            cmd += ["--entry", entry]
        p = subprocess.run(cmd, input=raw, capture_output=True)
        self.assertEqual(p.returncode, 1 if bad else 0, p.stderr[:220])
        if bad:
            self.assertFalse(p.stdout)
            self.assertRegex(p.stderr.decode(errors="replace"), bad)
            return
        self.assertIn(hashlib.sha256(raw).hexdigest().encode(), p.stdout)
        self.assertIn(b"tsp.signature", p.stdout)
        self.assertIn(b"tsp.graph", p.stdout)
        binary = subprocess.check_output([args.opt, "--emit-bytecode"], input=p.stdout)
        return subprocess.check_output([args.opt], input=binary).decode()

    def test_text_and_physical_consumer(self):
        ir = self.source(PLAIN)
        self.assertIn("entry = @score", ir)
        self.assertIn('version = "1.27.1"', ir)
        result = subprocess.check_output([args.opt, "--tsp-compile"], input=ir.encode())
        self.assertIn(b"level = 4 : i64", result)
        self.assertIn(b"tsp.schedule", result)

    def test_versioned_portable_source(self):
        for version in ["1.0.0", "1.27.1"]:
            with self.subTest(version=version):
                blob = stablehlo.serialize_portable_artifact_str(PLAIN, version)
                text = self.source(blob)
                self.assertIn("stablehlo.subtract", text)
                self.assertIn(f'version = "{version}"', text)
                self.assertNotIn("vhlo.", text)
                self.source(blob.replace(b"StableHLO_v1.", b"StableHLO_v9.", 1), bad="portable.*version")

    def test_metadata_and_policy(self):
        text = self.source(ANNOTATED)
        for name, role, ordinal in [("x", "data", 0), ("weight.0", "weight", 1),
                                    ("old", "state", 2), ("new", "state", 1)]:
            self.assertIn(f'name = "{name}", ordinal = {ordinal} : i64, role = "{role}"', text)
        self.source(ANNOTATED.replace('opentsp.name = "x"', 'opentsp.name = "x", porbeagle.name = "wrong"'),
                    bad="conflicting.*name")
        self.source(ANNOTATED.replace('"state"', '"mutable"'), bad="role")

    def test_ambiguous_and_invalid_call(self):
        many = PLAIN.replace("module {", "module { func.func @other() { return }")
        self.source(many, bad="ambiguous.*entry")
        self.assertIn("entry = @score", self.source(many, entry="score"))
        self.source(PLAIN, entry="wrong", bad="entry")
        custom = PLAIN.replace("stablehlo.add %x, %y : tensor<321xf32>",
            'stablehlo.custom_call @host(%x, %y) : (tensor<321xf32>, tensor<321xf32>) -> tensor<321xf32>')
        self.source(custom, bad="custom_call")

    def test_composite_contract(self):
        for prefix in ("opentsp", "porbeagle"):
            text = self.source(COMPOSITE.replace("opentsp", prefix))
            self.assertIn('stablehlo.composite "opentsp.topk_mask"', text)
            self.assertIn("decomposition = @body", text)
        self.source(COMPOSITE.replace("topk_mask", "other"), bad="unknown composite")
        self.source(COMPOSITE.replace("version = 1", "version = 2"), bad="composite version")
        self.source(COMPOSITE.replace("k = 1", "k = 2"), bad="topk_mask.*k")

    def test_inventory(self):
        names = sorted({op.OPERATION_NAME for op in vars(stablehlo).values()
                        if getattr(op, "OPERATION_NAME", "").startswith("stablehlo.")})
        self.assertEqual(len(names), 121)
        expected = [{"name": "opentsp." + name, "version": 1, "arguments": arity, "results": 1}
                    for name, arity in sorted(SERVING.items())]
        if args.historical:
            actual = {"operations": [], "composites": []}
        else:
            actual = json.loads(subprocess.check_output([args.driver, "--stablehlo-schemas"]))
        observations.update(expected=dict(operations=names, composites=expected), actual=actual)
        self.assertEqual(actual["operations"], names)
        self.assertEqual(actual["composites"], expected)
        self.assertEqual(actual["version"], stablehlo.get_current_version())
        self.assertEqual(actual["minimum"], stablehlo.get_minimum_version())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    observations = {}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Stable)
    observations["cases"] = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    observations.update(ran=result.testsRun, failures=[case.id() for case, _ in result.failures + result.errors])
    args.report.write_text(json.dumps(observations, indent=2) + "\n")
    raise SystemExit(not result.wasSuccessful())
