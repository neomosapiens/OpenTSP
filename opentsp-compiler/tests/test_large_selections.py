"""NonZero, Compress and Unique over more elements than a comparison of all pairs can handle."""

import tempfile
import unittest

import numpy as np
from onnx import helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx

SEED = 20261224
CYCLES = 40_000     # comparing all pairs needs 13,478 for 1,280 elements and grows with the square


def unique(x, ordered):
    """The four outputs of Unique without an axis. NumPy sorts by value, the operator may also keep the first-seen order."""
    _, first, inverse, counts = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    if not ordered:
        order = np.argsort(first)
        place = np.empty_like(order)
        place[order] = np.arange(len(order))
        first, inverse, counts = first[order], place[inverse], counts[order]
    return x[first], first, inverse, counts


class LargeSelections(unittest.TestCase):
    def check(self, node, inputs, wants):
        info = lambda name, value, shape: h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(value.dtype), shape)
        graph = h.make_graph([node], "g", [info(k, v, v.shape) for k, v in inputs.items()],
                             [info(k, v, [None] * v.ndim) for k, v in wants.items()])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=8)
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile="ref"))) as run:
                result = run.invoke(inputs)
        for name, want in wants.items():
            got = result.outputs[name]
            self.assertEqual((name, got.dtype, got.shape, got.tobytes()), (name, want.dtype, want.shape, want.tobytes()))
        self.assertLess(result.cycles, CYCLES)

    def test_nonzero(self):
        random = np.random.default_rng(SEED)
        for shape in ((2561,), (7, 319)):
            with self.subTest(shape):
                x = random.random(shape) < 0.4
                self.check(h.make_node("NonZero", ["x"], ["y"]), dict(x=x), dict(y=np.array(np.nonzero(x))))

    def test_compress(self):
        random = np.random.default_rng(SEED)
        x, keep = random.normal(size=(7, 400)).astype(np.float32), random.random(2561) < 0.6
        self.check(h.make_node("Compress", ["x", "c"], ["y"]), dict(x=x, c=keep), dict(y=np.compress(keep, x)))

    def test_unique(self):
        x = np.random.default_rng(SEED).integers(-200, 200, 700).astype(np.float32)
        for ordered in (1, 0):
            with self.subTest(sorted=ordered):
                wants = dict(zip("yfic", unique(x, ordered)))
                self.check(h.make_node("Unique", ["x"], list(wants), sorted=ordered), dict(x=x), wants)


if __name__ == "__main__":
    unittest.main()
