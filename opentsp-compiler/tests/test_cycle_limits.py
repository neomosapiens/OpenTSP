"""Ceilings on the cycles of default programs, through the public API.

Correct results do not show whether a program became slower. Each ceiling is about a tenth above the measured cycles.
Lower a ceiling after an improvement. A higher one needs a documented justification.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig, decode
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def program(op, shapes, result, constants=(), dtype=T.FLOAT, **attributes):
    names = [f"x{i}" for i in range(len(shapes))]
    consts = [nh.from_array(np.asarray(v), f"c{i}") for i, v in enumerate(constants)]
    node = h.make_node(op, names + [c.name for c in consts], ["y"], **attributes)
    return h.make_model(h.make_graph(
        [node], "limit", [h.make_tensor_value_info(n, T.FLOAT, s) for n, s in zip(names, shapes)],
        [h.make_tensor_value_info("y", dtype, result)], consts), opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def add(r, c):
    return program("Add", [[r, c], [r, c]], [r, c])


def sqrt(r, c):
    return program("Sqrt", [[r, c]], [r, c])


def reduce_sum(r, c):
    return program("ReduceSum", [[r, c]], [r, 1], [np.array([-1])])


def matmul(r, c):
    return program("MatMul", [[r, c], [c, r]], [r, r])


def transpose(r, c):
    return program("Transpose", [[r, c]], [c, r], perm=[1, 0])


def argmax(r, c):
    return program("ArgMax", [[r, c]], [r, 1], dtype=T.INT64, axis=-1)


def layer_norm(r, c):
    return program("LayerNormalization", [[r, c]], [r, c], [np.ones(c, np.float32)])


def softmax(r, c):
    return program("Softmax", [[r, c]], [r, c], axis=-1)


def divide(r, c):
    return program("Div", [[r, c], [r, 1]], [r, c])


def attention(r, c):
    model = program("Attention", [[1, 2, r, c]] * 3, [1, 2, r, c])
    model.opset_import[0].version = 23
    return model


def mlp(r, c):
    rng = np.random.default_rng(1)
    weights = [nh.from_array((rng.normal(size=s) / 4).astype(np.float32), n) for n, s in (("a", (c, 4 * c)), ("b", (4 * c, c)))]
    nodes = [h.make_node("MatMul", ["x", "a"], ["p"]), h.make_node("Relu", ["p"], ["q"]),
             h.make_node("MatMul", ["q", "b"], ["y"])]
    ports = [[h.make_tensor_value_info(n, T.FLOAT, [r, c])] for n in "xy"]
    return h.make_model(h.make_graph(nodes, "limit", *ports, weights), opset_imports=[h.make_opsetid("", 21)], ir_version=10)


class CycleLimits(unittest.TestCase):
    def check(self, profile, graph, r, c, limit, ranks=1, images=None, size=None):
        model = graph(r, c)
        rng = np.random.default_rng(0)
        feeds = {v.name: np.abs(rng.normal(size=[d.dim_value for d in v.type.tensor_type.shape.dim])).astype(np.float32)
                 + np.float32(.1) for v in model.graph.input}
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile, ranks=ranks))
            record = decode(Path(bundle.path).read_bytes())
            with load(bundle) as program:
                run = program.invoke(feeds)
        for name, actual, most in (("images", len(record["objects"]), images), ("bytes", record["image_bytes"], size)):
            with self.subTest(name, profile=profile, graph=graph.__name__, actual=actual):
                self.assertLessEqual(actual, actual if most is None else most)
        want, = ReferenceEvaluator(model).run(None, feeds)
        np.testing.assert_allclose(run.outputs["y"], want, rtol=2e-5, atol=2e-5)
        with self.subTest(profile=profile, graph=graph.__name__, cycles=run.cycles):
            self.assertLessEqual(run.cycles, limit)

    def test_01_one_image(self):
        self.check("mini", add, 8, 32, 130)
        self.check("ref", add, 32, 320, 142)
        self.check("mini", reduce_sum, 8, 32, 515)

    def test_02_long_images(self):
        self.check("mini", sqrt, 8, 32, 1345)
        self.check("ref", sqrt, 32, 320, 1555)
        self.check("mini", transpose, 16, 32, 1095)
        self.check("ref", argmax, 32, 64, 3765)

    def test_03_contractions(self):
        self.check("mini", matmul, 16, 32, 6155)
        self.check("ref", matmul, 32, 64, 5865)

    def test_04_layer_normalization(self):
        self.check("mini", layer_norm, 4, 32, 7430)
        self.check("ref", layer_norm, 32, 64, 10175)

    def test_05_two_chips(self):
        self.check("mini", mlp, 2, 8, 2165, ranks=2)
        self.check("mini", mlp, 4, 16, 4070, ranks=2)

    def test_06_two_full_chips_are_refused_soon(self):
        """No placement helps once the instructions need more memory than all chips have."""
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(CompilationError, "program memory") as caught:
            compile_onnx(mlp(32, 32), work_dir=folder, config=DeploymentConfig(profile="mini", ranks=2, search_limit=8))
        self.assertEqual(len(caught.exception.evidence["attempts"]), 1)

    def test_07_rows_and_columns_move_in_blocks(self):
        self.check("mini", transpose, 16, 32, 415)
        self.check("ref", transpose, 300, 8, 7870)  # more rows than the largest power of two in a vector
        self.check("mini", matmul, 16, 32, 2150)
        self.check("ref", matmul, 32, 64, 2375)
        self.check("mini", layer_norm, 4, 32, 7215)
        self.check("ref", layer_norm, 32, 64, 8030)

    def test_08_softmax_and_division(self):
        """The size is what the host loads for all images, and the images show how often it stops for that."""
        self.check("mini", divide, 16, 32, 2885, images=4, size=105000)
        self.check("ref", divide, 32, 320, 2100, images=1, size=22700)
        self.check("mini", softmax, 4, 16, 1225, images=1, size=20500)
        self.check("mini", softmax, 16, 32, 7225, images=12, size=107200)
        self.check("ref", softmax, 32, 320, 8110, images=1, size=37000)

    def test_09_attention(self):
        self.check("mini", attention, 4, 8, 2695, images=4, size=48100)
        self.check("ref", attention, 16, 16, 4250, images=1, size=32150)

    def test_10_image_sizes(self):
        self.check("mini", matmul, 16, 32, 2150, images=3, size=71600)
        self.check("mini", layer_norm, 8, 16, 2100, images=1, size=17900)

    def test_11_equal_values_are_computed_once(self):
        """Limits on the tile operations, and on the vectors that an image leaves in SRAM for the next one."""
        passes = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"]
        for graph, r, c, operations, constants, vectors in ((softmax, 16, 32, 4950, 1340, 53), (divide, 16, 32, 4200, 1310, 55)):
            with self.subTest(graph=graph.__name__), tempfile.TemporaryDirectory() as folder:
                source = Path(folder, "graph.onnx")
                source.write_bytes(graph(r, c).SerializeToString())
                imported = subprocess.run([os.environ["TSPC_IMPORT"], "--format=onnx", source], capture_output=True, check=True)
                tile, schedule = (subprocess.run([os.environ["TSPC_OPT"], *options], input=imported.stdout, capture_output=True,
                                                 check=True).stdout.decode() for options in (passes, [*passes, "--tsp-schedule"]))
                self.assertLessEqual(len(re.findall(r"^    %", tile, re.M)), operations)
                self.assertLessEqual(tile.count("arith.constant"), constants)
                waiting = [m.count("array<i64") for m in re.findall(r"live_out = \[(.*?)\], ", schedule)]
                self.assertGreater(len(waiting), 1)
                self.assertLessEqual(max(waiting), vectors)

    def test_12_rows_are_reduced_inside_their_vectors(self):
        self.check("ref", reduce_sum, 32, 320, 920)
        self.check("ref", argmax, 32, 64, 1220)
        self.check("ref", softmax, 32, 320, 4330)
        self.check("mini", softmax, 16, 32, 4500, images=6)
        self.check("mini", layer_norm, 8, 16, 2015)
        self.check("ref", layer_norm, 32, 64, 3055)
