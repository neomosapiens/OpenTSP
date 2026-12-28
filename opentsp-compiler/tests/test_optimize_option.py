"""The public `optimize` option: the form with fewer cycles is published, and the results do not change."""

import json
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, digest
from tspc.deployment import load
from tspc.pipeline import compile_onnx, compile_stablehlo

F = np.float32
RNG = np.random.default_rng(3)


def graph(nodes, shape, constants=()):
    made = [h.make_node(op, i.split(","), [o], **k) for op, i, o, k in nodes]
    port = lambda name: h.make_tensor_value_info(name, T.FLOAT, shape)
    return h.make_model(h.make_graph(made, "g", [port("x")], [port("y")], [nh.from_array(v, k) for k, v in constants]),
                        opset_imports=[h.make_opsetid("", 21)], ir_version=10)


TURN = dict(perm=[1, 0])
# Two transposes cancel, and then both Exp are the same.
REDUNDANT = graph([("Transpose", "x", "t", TURN), ("Transpose", "t", "u", TURN), ("Exp", "x", "p", {}),
                   ("Exp", "u", "q", {}), ("Mul", "p,q", "y", {})], (8, 16))
# Fusion shortens each pair by itself and lengthens this whole program on `mini`.
CHAIN = graph([("Mul", "x,x", "a", {}), ("Add", "a,x", "b", {}), ("Tanh", "b", "c", {}), ("Sub", "c,x", "d", {}),
               ("Exp", "d", "y", {})], (8, 40))
MLP = graph([("MatMul", "x,w1", "a", {}), ("Add", "a,b", "c", {}), ("Relu", "c", "d", {}), ("MatMul", "d,w2", "y", {})],
            (4, 16), [("w1", RNG.normal(size=(16, 32)).astype(F)), ("b", RNG.normal(size=32).astype(F)),
                      ("w2", RNG.normal(size=(32, 16)).astype(F))])
STABLE = """func.func @main(%x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
  %u = stablehlo.transpose %t, dims = [1, 0] : (tensor<16x8xf32>) -> tensor<8x16xf32>
  %p = stablehlo.exponential %x : tensor<8x16xf32>
  %q = stablehlo.exponential %u : tensor<8x16xf32>
  %y = stablehlo.multiply %p, %q : tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}"""


def record(bundle):
    return json.loads(Path(bundle.path).read_text())


class OptimizeOption(unittest.TestCase):
    def compare(self, compiler, source, shape, profile="mini", **config):
        """Cycles of the default and the optimized program, after a check that they give the same bytes."""
        x = RNG.normal(size=shape).astype(F)
        cycles, results = [], []
        for optimize in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                bundle = compiler(source, work_dir=folder,
                                  config=DeploymentConfig(profile=profile, optimize=optimize, **config))
                written = record(bundle)
                attempts = [a["cycles"] for a in written["attempts"] if "cycles" in a]
                self.assertEqual(bundle.cycles, min(attempts))
                self.assertEqual(len(attempts), 1 + optimize)
                with load(bundle) as program:
                    result = program.invoke({written["inputs"][0]["name"]: x})
            self.assertEqual(result.cycles, bundle.cycles)
            cycles.append(result.cycles)
            results.append([v.tobytes() for v in result.outputs.values()])
        self.assertEqual(*results)
        return cycles

    def test_redundant_work_is_removed(self):
        for profile in ("mini", "ref"):
            with self.subTest(profile):
                plain, optimized = self.compare(compile_onnx, REDUNDANT, (8, 16), profile)
                self.assertLess(optimized * 2, plain)

    def test_stablehlo(self):
        plain, optimized = self.compare(compile_stablehlo, STABLE, (8, 16))
        self.assertLess(optimized * 2, plain)

    def test_a_longer_form_is_not_published(self):
        plain, optimized = self.compare(compile_onnx, CHAIN, (8, 40))
        self.assertLessEqual(optimized, plain)

    def test_ordinary_program_on_two_chips(self):
        plain, optimized = self.compare(compile_onnx, MLP, (4, 16), "ref", ranks=2)
        self.assertLessEqual(optimized, plain)

    def test_refused_where_it_has_no_effect(self):
        with self.assertRaisesRegex(ValueError, "owners"):
            DeploymentConfig(ranks=2, owners=(0, 1), optimize=True)
        with self.assertRaisesRegex(ValueError, "bool"):
            DeploymentConfig(optimize=1)
        add = graph([("Add", "x,x", "y", {})], (2, 4))
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(CompilationError, "optimize needs the native pipeline"):
                compile_onnx(add, work_dir=folder, config=DeploymentConfig(route="reference", optimize=True))

    def test_bundle_from_before_the_option(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_onnx(CHAIN, work_dir=folder)
            old = record(bundle)
            del old["config"]["optimize"]
            old["plan"]["config"] = digest(old["config"])
            old["provenance"]["build"] = build_seal(old)
            payload = canonical(old)
            identity = sha256(payload).hexdigest()
            path = Path(folder) / (identity + ".json")
            path.write_bytes(payload)
            x = RNG.normal(size=(8, 40)).astype(F)
            with load(replace(bundle, path=path, identity=identity, plan=digest(old["plan"]))) as program:
                self.assertEqual(program.invoke({"x": x}).outputs["y"].shape, x.shape)


if __name__ == "__main__":
    unittest.main()
