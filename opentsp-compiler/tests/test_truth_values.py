"""What counts as true, and how BOOL values add: the rules that a word-by-word reading of a value gets wrong."""

import tempfile
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_fx, compile_onnx

VALUES = [0., -0., 1., -2., float("nan"), float("inf"), 2.**-14, -5.]


class TruthValues(unittest.TestCase):
    def onnx(self, nodes, inputs, output, constants=(), profile="mini"):
        kinds = {np.dtype(np.float64): T.DOUBLE, np.dtype(np.float32): T.FLOAT}
        ports = [h.make_tensor_value_info(k, kinds[v.dtype], v.shape) for k, v in inputs.items()]
        graph = h.make_graph(nodes, "g", ports, [output], [nh.from_array(v, k) for k, v in constants])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile))
            with load(bundle) as run:
                got = run.invoke(inputs).outputs[output.name]
        want = ReferenceEvaluator(model).run(None, inputs)[0]
        self.assertEqual((got.dtype, got.shape, got.tobytes()), (want.dtype, want.shape, want.tobytes()))

    def torch(self, function, *inputs, profile="mini"):
        import torch

        class Program(torch.nn.Module):
            def forward(self, *values):
                return function(*values)

        names = {torch.bool: "i1", torch.float64: "f64", torch.float32: "f32", torch.float16: "f16"}
        ports = [(f"x{i}", list(x.shape), names[x.dtype], "data") for i, x in enumerate(inputs)]
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_fx(Program(), ports, inputs, work_dir=folder, config=DeploymentConfig(profile=profile))
            with load(bundle) as run:
                got, = run.invoke({f"x{i}": x.numpy() for i, x in enumerate(inputs)}).outputs.values()
        want = function(*inputs).numpy()
        self.assertEqual((got.dtype, got.shape, got.tobytes()), (want.dtype, want.shape, want.tobytes()))

    def test_01_nonzero_of_negative_zero(self):
        for kind in (np.float64, np.float32):
            for profile in ("mini", "ref"):
                with self.subTest(kind.__name__, profile=profile):
                    self.onnx([h.make_node("NonZero", ["x"], ["y"])], {"x": np.array(VALUES, kind)},
                              h.make_tensor_value_info("y", T.INT64, [1, None]), profile=profile)

    def test_02_logical_not_of_negative_zero(self):
        import torch

        for kind in (torch.float64, torch.float32, torch.float16):
            for profile in ("mini", "ref"):
                with self.subTest(kind, profile=profile):
                    self.torch(torch.logical_not, torch.tensor(VALUES, dtype=kind), profile=profile)

    def test_03_bool_addition(self):
        import torch

        x, y = torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])
        for name, function in {
            "add": lambda a, b: a + b,
            "add_": lambda a, b: a.clone().add_(b),
            "alpha true": lambda a, b: torch.add(a, b, alpha=True),
            "alpha false": lambda a, b: torch.add(a, b, alpha=False),
            "number": lambda a, b: a + True,
            "sum": lambda a, b: (a + b).sum(),
            "product": lambda a, b: a * b,
            "branch": lambda a, b: torch.where(a + b, 1., 0.),
        }.items():
            for profile in ("mini", "ref"):
                with self.subTest(name, profile=profile):
                    self.torch(function, x, y, profile=profile)

    def test_04_true_is_one_in_an_extent(self):
        nodes = [h.make_node("Greater", ["x", "zero"], ["m"]), h.make_node("Compress", ["x", "m"], ["v"], axis=0),
                 h.make_node("Shape", ["v"], ["n"]), h.make_node("Cast", ["yes"], ["one"], to=T.INT64),
                 h.make_node("Mul", ["n", "one"], ["s"]), h.make_node("ConstantOfShape", ["s"], ["y"])]
        constants = [("zero", np.float32(0)), ("yes", np.array([True]))]
        for x in ([1, 2, 3, 4], [1, -1, 2, -1], [-1, -1, -1, -1]):
            with self.subTest(x):
                self.onnx(nodes, {"x": np.array(x, np.float32)}, h.make_tensor_value_info("y", T.FLOAT, [None]), constants)


if __name__ == "__main__":
    unittest.main()
