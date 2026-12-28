"""ONNX programs that were read wrongly or refused for a wrong reason, run on the ISS."""

import tempfile
import unittest

import numpy as np
from onnx import TensorProto, TensorProto as T, checker, helper as h
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def model(nodes, inputs, outputs, initializers=(), opset=21):
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info(*v) for v in inputs],
                         [h.make_tensor_value_info(*v) for v in outputs], list(initializers))
    return h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)


def run(program, feeds, profile="mini"):
    with tempfile.TemporaryDirectory() as folder:
        with load(compile_onnx(program, work_dir=folder, config=DeploymentConfig(profile=profile))) as device:
            return [np.asarray(v) for v in device.invoke(feeds).outputs.values()]


class SourceChecks(unittest.TestCase):
    def refused(self, program):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(CompilationError) as caught:
            compile_onnx(program, work_dir=folder, config=DeploymentConfig(profile="mini"))
        self.assertEqual(caught.exception.verdict, "PlanningUnresolved")
        return caught.exception.reason

    def test_initializer_with_more_values_than_its_shape(self):
        """Seven values for a shape of 6 were read as the first 6; ONNX's reference refuses the tensor."""
        weight = TensorProto(name="w", data_type=T.FLOAT, dims=[2, 3])  # the helper refuses to build it
        weight.float_data.extend([-1., 1., 3., 5., 7., 9., 11.])
        program = model([h.make_node("Add", ["x", "w"], ["y"])], [("x", T.FLOAT, [2, 3])], [("y", T.FLOAT, [2, 3])],
                        [weight])
        checker.check_model(program, full_check=True)  # the checker accepts it, so tspc must count
        self.assertIn("initializer w stores 7 values for a shape of 6 elements", self.refused(program))
        raw = TensorProto(name="w", data_type=T.FLOAT, dims=[2, 3], raw_data=np.zeros(7, np.float32).tobytes())
        program = model([h.make_node("Add", ["x", "w"], ["y"])], [("x", T.FLOAT, [2, 3])], [("y", T.FLOAT, [2, 3])],
                        [raw])
        self.assertIn("initializer w stores 28 bytes for a shape of 6 elements", self.refused(program))

    def test_unknown_future_opset(self):
        """Opset 99 was compiled with older definitions."""
        program = model([h.make_node("Relu", ["x"], ["y"])], [("x", T.FLOAT, [4])], [("y", T.FLOAT, [4])], opset=99)
        self.assertIn("ONNX opset 99 of domain '' is newer than the newest this compiler knows", self.refused(program))

    def test_split_with_an_omitted_output(self):
        """An omitted variadic output still takes its part; it was refused with an internal message."""
        x = np.arange(12, dtype=np.float32).reshape(4, 3)
        for outputs in (["a", ""], ["", "a"], ["", "a", ""]):
            with self.subTest(outputs=outputs):
                program = model([h.make_node("Split", ["x"], outputs, axis=0, num_outputs=len(outputs)),
                                 h.make_node("Identity", ["a"], ["y"])],
                                [("x", T.FLOAT, [4, 3])], [("y", T.FLOAT, [2, 3])])
                want = ReferenceEvaluator(program).run(None, {"x": x})[0]
                (got,) = run(program, {"x": x})
                np.testing.assert_array_equal(got, want)

    def test_load_takes_a_compiled_deployment(self):
        """A path raised AttributeError deep inside the loader."""
        with self.assertRaisesRegex(TypeError, "expected the CompiledDeployment that a compile function returned"):
            load("/nonexistent/bundle")

    def test_bitcast_to_bfloat16(self):
        """A negative INT16 bit-cast to BFLOAT16 left its sign extension in the device word, which the runtime refused."""
        words = np.array([0x8001, 0xBF80, 0xFF80, 0x7FC0, 0x0001, 0x8000, 0x3F80, 0xC120], np.uint16).view(np.int16)
        program = model([h.make_node("BitCast", ["x"], ["y"], to=T.BFLOAT16)], [("x", T.INT16, [8])],
                        [("y", T.BFLOAT16, [8])], opset=26)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                (got,) = run(program, {"x": words}, profile)
                self.assertEqual(got.view(np.uint16).tobytes(), words.view(np.uint16).tobytes())

    def test_relu_bits(self):
        """Relu to native compares: NaN keeps its bits, -0.0 and negatives give +0.0."""
        for code, dtype, word, values in (
            (T.FLOAT, np.float32, np.uint32,
             [0x80000000, 0x7FC00001, 0xFFC12345, 0x7F800000, 0xFF800000, 0x00000001, 0x80000001, 0x3F800000]),
            (T.FLOAT16, np.float16, np.uint16, [0x8000, 0x7E01, 0xFE23, 0x7C00, 0xFC00, 0x0001, 0x8001, 0x3C00]),
        ):
            x = np.resize(np.array(values, word), 40).view(dtype).reshape(2, 20)
            program = model([h.make_node("Relu", ["x"], ["y"])], [("x", code, [2, 20])], [("y", code, [2, 20])])
            want = np.where(np.isnan(x), x, np.where(x > 0, x, np.zeros_like(x)))
            for profile in ("mini", "ref"):
                with self.subTest(dtype=dtype.__name__, profile=profile):
                    (got,) = run(program, {"x": x}, profile)
                    self.assertEqual(got.view(word).tobytes(), want.view(word).tobytes())


if __name__ == "__main__":
    unittest.main()
