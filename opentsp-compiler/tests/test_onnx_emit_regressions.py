"""Offline CPU regression tests for ONNX->StableHLO emission bugs in `tspc.onnx`."""
from pathlib import Path
import sys
import unittest

import onnx
from onnx import TensorProto as T, helper as h

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import onnx as tspc_onnx  # noqa: E402


class OnnxEmitRegressionsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_bool_literal_uses_version_independent_elements_not_packbits_splat(self):
        for shape, vals in (
            ([5], [True, False, True, False, True]),
            ([9], [k % 2 == 0 for k in range(9)]),
            ([2, 3], [True, False, True, False, True, False]),
            ([0], []),
            ([], [False]),
        ):
            with self.subTest(shape=shape):
                nodes = [
                    h.make_node("Constant", [], ["p"], value=h.make_tensor("pt", T.BOOL, shape, vals)),
                ]
                outs = [h.make_tensor_value_info("p", T.BOOL, shape)]
                if shape:
                    nodes.append(h.make_node("Where", ["p", "a", "b"], ["y"]))
                    ins = [
                        h.make_tensor_value_info("a", T.FLOAT, shape),
                        h.make_tensor_value_info("b", T.FLOAT, shape),
                    ]
                    outs = [h.make_tensor_value_info("y", T.FLOAT, shape)]
                else:
                    ins = [h.make_tensor_value_info("a", T.FLOAT, [1])]
                model = h.make_model(
                    h.make_graph(nodes, "bool_lit", ins, outs),
                    opset_imports=[h.make_opsetid("", 18)],
                    ir_version=10,
                )
                onnx.checker.check_model(model, full_check=True)
                prog = tspc_onnx.import_onnx(model)
                if shape == [0]:
                    self.assertIn('dense<"0x"> : tensor<0xi1>', prog.source)
                elif shape == []:
                    self.assertIn("dense<false> : tensor<i1>", prog.source)
                elif shape == [5]:
                    self.assertIn("dense<[true, false, true, false, true]> : tensor<5xi1>", prog.source)
                elif shape == [9]:
                    expected = ", ".join("true" if v else "false" for v in vals)
                    self.assertIn(f"dense<[{expected}]> : tensor<9xi1>", prog.source)
                elif shape == [2, 3]:
                    self.assertIn(
                        "dense<[[true, false, true], [false, true, false]]> : tensor<2x3xi1>",
                        prog.source,
                    )

    def test_pad_nonfinite_attribute_emits_hex_literal_in_opset_10(self):
        for val, expected in (
            (float("-inf"), "0xFF800000"),
            (float("+inf"), "0x7F800000"),
            (float("nan"), "0x7FC00000"),
        ):
            with self.subTest(value=val):
                model = h.make_model(
                    h.make_graph(
                        [h.make_node("Pad", ["x"], ["y"], pads=[1, 1, 1, 1], value=val, mode="constant")],
                        "pad_nonfinite",
                        [h.make_tensor_value_info("x", T.FLOAT, [2, 2])],
                        [h.make_tensor_value_info("y", T.FLOAT, [4, 4])],
                    ),
                    opset_imports=[h.make_opsetid("", 10)],
                    ir_version=7,
                )
                onnx.checker.check_model(model, full_check=True)
                prog = tspc_onnx.import_onnx(model)
                self.assertIn(f"dense<{expected}> : tensor<f32>", prog.source)

    def test_reduce_mean_zero_extent_float_divides_by_zero_and_int_raises_value_error(self):
        for dt, mlir_dt in ((T.FLOAT, "f32"), (T.FLOAT16, "f16")):
            with self.subTest(dtype=mlir_dt):
                model = h.make_model(
                    h.make_graph(
                        [h.make_node("ReduceMean", ["a", "ax"], ["y"], keepdims=0)],
                        "empty_mean",
                        [h.make_tensor_value_info("a", dt, [0, 3])],
                        [h.make_tensor_value_info("y", dt, [3])],
                        [h.make_tensor("ax", T.INT64, [1], [0])],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                    ir_version=10,
                )
                onnx.checker.check_model(model, full_check=True)
                prog = tspc_onnx.import_onnx(model)
                self.assertIn("stablehlo.divide", prog.source)

        model_i32 = h.make_model(
            h.make_graph(
                [h.make_node("ReduceMean", ["a", "ax"], ["y"], keepdims=0)],
                "empty_mean_i32",
                [h.make_tensor_value_info("a", T.INT32, [0, 3])],
                [h.make_tensor_value_info("y", T.INT32, [3])],
                [h.make_tensor("ax", T.INT64, [1], [0])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        # Note: ONNX checker accepts int32 ReduceMean or rejects depending on opset; test import_onnx directly.
        with self.assertRaisesRegex(ValueError, "empty integer axis"):
            tspc_onnx.import_onnx(model_i32)


if __name__ == "__main__":
    unittest.main()
