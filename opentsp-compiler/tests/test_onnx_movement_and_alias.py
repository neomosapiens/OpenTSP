"""Offline CPU regression tests for ONNX Pad payloads, zero-volume ops, empty domain alias, and composite no-op reductions."""
from pathlib import Path
import re
import struct
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import onnx as tspc_onnx  # noqa: E402


def _eval_with_stablehlo(prog, feed):
    """Evaluate emitted StableHLO strictly if supplemental MLIR runtime is present."""
    try:
        from mlir import ir
        from mlir.dialects import stablehlo
    except ImportError:
        return None
    np_to_mlir = {
        np.dtype("float32"): "f32",
        np.dtype("float16"): "f16",
        np.dtype("int8"): "i8",
        np.dtype("int32"): "i32",
        np.dtype("int64"): "i64",
        np.dtype("bool"): "i1",
    }

    def make_attr(arr, ctx):
        raw = np.asarray(arr)
        orig_shape = raw.shape
        a = np.ascontiguousarray(raw).reshape(orig_shape)
        dt = np_to_mlir[a.dtype]
        if dt == "i1":
            return ir.DenseElementsAttr.get(a.astype(np.bool_, copy=False), context=ctx)
        elem_ty = {
            "f32": ir.F32Type.get(ctx),
            "f16": ir.F16Type.get(ctx),
            "i8": ir.IntegerType.get_signless(8, ctx),
            "i32": ir.IntegerType.get_signless(32, ctx),
            "i64": ir.IntegerType.get_signless(64, ctx),
        }[dt]
        if a.ndim == 0:
            with ir.Location.unknown(ctx):
                return ir.DenseElementsAttr.get(
                    a.tobytes(), type=ir.RankedTensorType.get((), elem_ty), context=ctx
                )
        return ir.DenseElementsAttr.get(a, context=ctx)

    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = False
        stablehlo.register_dialect(ctx, load=True)
        mod = ir.Module.parse(prog.source, ctx)
        if not mod.operation.verify():
            raise AssertionError("emitted StableHLO failed verify()")
        full_feed = dict(feed)
        full_feed.update(prog.weights)
        header = prog.source.split("func.func @main(", 1)[1].split(") ->", 1)[0]
        arg_names = [m.group(1) for m in re.finditer(r'opentsp\.name = "([^"]+)"', header)]
        attrs = [make_attr(full_feed[n], ctx) for n in arg_names]
        return [np.array(o, copy=True) for o in stablehlo.eval_module(mod, attrs)]


class OnnxMovementAndAliasTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _assert_bytes(self, got, expected, label):
        expected = np.asarray(expected)
        self.assertEqual(got.shape, expected.shape, f"{label}: shape")
        self.assertEqual(got.dtype, expected.dtype, f"{label}: dtype")
        self.assertEqual(
            got.tobytes(),
            expected.tobytes(),
            f"{label}: {got.tobytes().hex()} != {expected.tobytes().hex()}",
        )

    def test_pad_opset10_preserves_f32_nan_payload_and_neg_zero(self):
        for bits, expected_hex in (
            (0xFFC00001, "FFC00001"),
            (0x7FC00005, "7FC00005"),
            (0x80000000, "80000000"),
            (0xFF800000, "FF800000"),
            (0x7F800000, "7F800000"),
        ):
            with self.subTest(bits=hex(bits)):
                val = struct.unpack("<f", struct.pack("<I", bits))[0]
                m = h.make_model(
                    h.make_graph(
                        [h.make_node("Pad", ["x"], ["y"], pads=[1, 0], value=val, mode="constant")],
                        "g",
                        [h.make_tensor_value_info("x", T.FLOAT, [1])],
                        [h.make_tensor_value_info("y", T.FLOAT, [2])],
                    ),
                    opset_imports=[h.make_opsetid("", 10)],
                    ir_version=7,
                )
                onnx.checker.check_model(m, full_check=True)
                prog = tspc_onnx.import_onnx(m)
                self.assertIn(f"dense<0x{expected_hex}> : tensor<f32>", prog.source)
                outs = _eval_with_stablehlo(prog, {"x": np.array([-0.0], np.float32)})
                if outs is not None:
                    exp = np.array([bits, 0x80000000], np.uint32).view(np.float32)
                    self._assert_bytes(outs[0], exp, hex(bits))

    def test_pad_opset10_f16_halfway_rounds_ties_to_even(self):
        halfway = 0.2503662109375  # exact midpoint between f16 0x3401 and 0x3402 -> RNE 0x3402
        m = h.make_model(
            h.make_graph(
                [h.make_node("Pad", ["x"], ["y"], pads=[1, 0], value=halfway, mode="constant")],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT16, [1])],
                [h.make_tensor_value_info("y", T.FLOAT16, [2])],
            ),
            opset_imports=[h.make_opsetid("", 10)],
            ir_version=7,
        )
        onnx.checker.check_model(m, full_check=True)
        prog = tspc_onnx.import_onnx(m)
        self.assertIn("dense<0x3402> : tensor<f16>", prog.source)
        outs = _eval_with_stablehlo(prog, {"x": np.array([0.0], np.float16)})
        if outs is not None:
            exp = np.array([0x3402, 0x0000], np.uint16).view(np.float16)
            self._assert_bytes(outs[0], exp, "pad-f16-halfway")

    def test_empty_domain_node_resolves_ai_onnx_opset_import(self):
        m = h.make_model(
            h.make_graph(
                [h.make_node("Identity", ["x"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [2])],
                [h.make_tensor_value_info("y", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("ai.onnx", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m, full_check=True)
        prog = tspc_onnx.import_onnx(m)
        self.assertEqual(prog.nodes[0]["opset"], 18)
        x = np.array([1.5, -2.5], np.float32)
        outs = _eval_with_stablehlo(prog, {"x": x})
        if outs is not None:
            self._assert_bytes(outs[0], x, "empty-domain-identity")

    def test_empty_domain_softmax_opset11_uses_alias_version(self):
        z122 = np.zeros((1, 2, 2), np.float32)
        exp = np.full((1, 2, 2), 0.25, np.float32)
        m = h.make_model(
            h.make_graph(
                [
                    h.make_node("Constant", [], ["c"], value=nh.from_array(z122, "ct")),
                    h.make_node("Softmax", ["c"], ["p"], axis=1),
                    h.make_node("Add", ["p", "x"], ["y"]),
                ],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 2])],
                [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 2])],
            ),
            opset_imports=[h.make_opsetid("ai.onnx", 11)],
            ir_version=7,
        )
        onnx.checker.check_model(m, full_check=True)
        prog = tspc_onnx.import_onnx(m)
        self.assertEqual(prog.nodes[1]["opset"], 11)
        outs = _eval_with_stablehlo(prog, {"x": z122})
        if outs is not None:
            self._assert_bytes(outs[0], exp, "empty-domain-o11-softmax")

    def test_zero_volume_expand_pad_reduce_mean_and_global_avg_pool(self):
        # Expand scalar -> [0, 3]
        m_exp = h.make_model(
            h.make_graph(
                [h.make_node("Expand", ["x", "s"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [])],
                [h.make_tensor_value_info("y", T.FLOAT, [0, 3])],
                [nh.from_array(np.array([0, 3], np.int64), "s")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m_exp, full_check=True)
        prog_exp = tspc_onnx.import_onnx(m_exp)
        outs_exp = _eval_with_stablehlo(prog_exp, {"x": np.array(5.0, np.float32)})
        if outs_exp is not None:
            self._assert_bytes(outs_exp[0], np.empty((0, 3), np.float32), "expand-0x3")

        # Pad [0, 2] with zero pads -> [0, 2]
        m_pad = h.make_model(
            h.make_graph(
                [h.make_node("Pad", ["x", "p"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [0, 2])],
                [h.make_tensor_value_info("y", T.FLOAT, [0, 2])],
                [nh.from_array(np.array([0, 0, 0, 0], np.int64), "p")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m_pad, full_check=True)
        prog_pad = tspc_onnx.import_onnx(m_pad)
        outs_pad = _eval_with_stablehlo(prog_pad, {"x": np.empty((0, 2), np.float32)})
        if outs_pad is not None:
            self._assert_bytes(outs_pad[0], np.empty((0, 2), np.float32), "pad-0x2")

        # ReduceMean int32 [0, 0] axes=[0] keepdims=0 -> empty [0] (no undefined element materialized)
        m_rm00 = h.make_model(
            h.make_graph(
                [h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                "g",
                [h.make_tensor_value_info("x", T.INT32, [0, 0])],
                [h.make_tensor_value_info("y", T.INT32, [0])],
                [nh.from_array(np.array([0], np.int64), "ax")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m_rm00, full_check=True)
        prog_rm00 = tspc_onnx.import_onnx(m_rm00)
        outs_rm00 = _eval_with_stablehlo(prog_rm00, {"x": np.empty((0, 0), np.int32)})
        if outs_rm00 is not None:
            self._assert_bytes(outs_rm00[0], np.empty((0,), np.int32), "rm-i32-0x0")

        # Non-empty destination integer empty-axis ReduceMean still raises
        m_rm03 = h.make_model(
            h.make_graph(
                [h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                "g",
                [h.make_tensor_value_info("x", T.INT32, [0, 3])],
                [h.make_tensor_value_info("y", T.INT32, [3])],
                [nh.from_array(np.array([0], np.int64), "ax")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        with self.assertRaisesRegex(ValueError, "empty integer axis"):
            tspc_onnx.import_onnx(m_rm03)

        # GlobalAveragePool [1, 1, 0] -> [1, 1, 1] NaN (no ZeroDivisionError)
        m_gap = h.make_model(
            h.make_graph(
                [h.make_node("GlobalAveragePool", ["x"], ["y"])],
                "g",
                [h.make_tensor_value_info("x", T.FLOAT, [1, 1, 0])],
                [h.make_tensor_value_info("y", T.FLOAT, [1, 1, 1])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(m_gap, full_check=True)
        prog_gap = tspc_onnx.import_onnx(m_gap)
        self.assertIn("stablehlo.divide", prog_gap.source)
        outs_gap = _eval_with_stablehlo(prog_gap, {"x": np.empty((1, 1, 0), np.float32)})
        if outs_gap is not None:
            self.assertEqual(outs_gap[0].shape, (1, 1, 1))
            self.assertTrue(np.isnan(outs_gap[0]).all())

    def test_composite_reductions_preserve_elementwise_preprocessing_on_noop(self):
        xf = np.array([-2.0, 3.0], np.float32)
        for op, expected in (
            ("ReduceL1", np.array([2.0, 3.0], np.float32)),
            ("ReduceL2", np.array([2.0, 3.0], np.float32)),
            ("ReduceSumSquare", np.array([4.0, 9.0], np.float32)),
        ):
            with self.subTest(op=op):
                m = h.make_model(
                    h.make_graph(
                        [h.make_node(op, ["x"], ["y"], noop_with_empty_axes=1)],
                        "g",
                        [h.make_tensor_value_info("x", T.FLOAT, [2])],
                        [h.make_tensor_value_info("y", T.FLOAT, [2])],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                    ir_version=10,
                )
                onnx.checker.check_model(m, full_check=True)
                prog = tspc_onnx.import_onnx(m)
                outs = _eval_with_stablehlo(prog, {"x": xf})
                if outs is not None:
                    self._assert_bytes(outs[0], expected, op)


if __name__ == "__main__":
    unittest.main()
