"""Reductions along rows: the device gives the bits of the documented tree, whichever way it moves the elements.

A reduction either gathers one member of every cell into a vector, or combines neighbors inside the vectors of a row.
The shapes reach both routes: cells shorter and longer than a vector, odd lengths, few and many cells. Every expected
value comes from the tree below or from the ONNX evaluator, not from the compiler.
"""
import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

SHAPES = {
    "mini": ((5, 2), (4, 16), (16, 32), (3, 64), (2, 130), (33, 7), (9, 33), (1, 100)),
    "ref": ((5, 2), (4, 32), (32, 320), (5, 300), (3, 700), (320, 16), (33, 33)),
}


def tree(x):
    """Neighbors are added in F32, and a last value without a neighbor goes to the next level."""
    while x.shape[-1] > 1:
        pairs = x[..., : x.shape[-1] // 2 * 2]
        x = np.concatenate([pairs[..., ::2] + pairs[..., 1::2], x[..., pairs.shape[-1]:]], axis=-1)
    return np.float32(0) + x


class FoldRoutes(unittest.TestCase):
    def run_rows(self, op, profile, x, result, *, axes=False, dtype=T.FLOAT, **attributes):
        """The device's result, and the evaluator's."""
        constants = [nh.from_array(np.array([-1]), "axes")] if axes else []
        node = h.make_node(op, ["x"] + ["axes"] * axes, ["y"], **attributes)
        model = h.make_model(
            h.make_graph([node], "rows", [h.make_tensor_value_info("x", T.FLOAT, x.shape)],
                         [h.make_tensor_value_info("y", dtype, result)], constants),
            opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile))) as program:
                got = program.invoke({"x": x}).outputs["y"]
        return got, ReferenceEvaluator(model).run(None, {"x": x})[0]

    def each(self, check):
        rng = np.random.default_rng(12)
        for profile, shapes in SHAPES.items():
            for shape in shapes:
                with self.subTest(profile=profile, shape=shape):
                    check(profile, *shape, rng.normal(size=shape).astype(np.float32) * np.float32(1000))

    def test_01_sum_has_the_bits_of_the_tree(self):
        def check(profile, r, c, x):
            got, _ = self.run_rows("ReduceSum", profile, x, [r, 1], axes=True)
            self.assertEqual(got.tobytes(), tree(x).tobytes())

        self.each(check)

    def test_02_maximum_and_its_position(self):
        """Equal values and a NaN decide the position."""
        def check(profile, r, c, x):
            x = np.round(x / 500)
            x[-1, c // 2] = np.nan
            got, want = self.run_rows("ArgMax", profile, x, [r, 1], dtype=T.INT64, axis=-1)
            self.assertEqual(got.tobytes(), want.astype(np.int64).tobytes())
            x = np.nan_to_num(x)
            got, _ = self.run_rows("ArgMax", profile, x, [r, 1], dtype=T.INT64, axis=-1, select_last_index=1)
            self.assertEqual(got.tobytes(), (c - 1 - np.argmax(x[:, ::-1], axis=1))[:, None].tobytes())

        self.each(check)

    def test_03_softmax_takes_the_peak_of_its_own_row(self):
        def check(profile, r, c, x):
            got, want = self.run_rows("Softmax", profile, x / 200, x.shape, axis=-1)
            np.testing.assert_allclose(got, want, rtol=2e-6, atol=1e-7)

        self.each(check)


if __name__ == "__main__":
    unittest.main()
