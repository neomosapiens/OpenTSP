"""Offline CPU regression tests for ONNX folding and reduction semantics in `tspc.onnx`.

Covers:
1. Opset 11 vs 13+ Softmax constant folding, initializer input, and runtime parity
   (explicit, default, and negative axes; independent exact oracle — does NOT rely on
   onnx.reference.ReferenceEvaluator which ignores opsets for NodeProto in 1.23.2).
2. No-op reduction identity (`noop_with_empty_axes=1`) across all four primitive
   reductions (ReduceMean, ReduceSum, ReduceMax, ReduceMin) and types including
   int64 `2**53 + 1` controlling Equal/Where, f32/f16 +/-0.0 and noncanonical NaN payloads,
   i32, and bool.
3. Multi-axis f16 ReduceSum single F32 accumulation (cancellation and overflow recovery)
   across runtime and all-known constant folding, with keepdims=0/1, positive/negative/omitted axes.
"""
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import onnx as tspc_onnx  # noqa: E402


def _make_model(inputs, nodes, outputs, inits=(), opset=18):
    return h.make_model(
        h.make_graph(nodes, "g", inputs, outputs, list(inits)),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=7 if opset < 13 else 10,
    )


def _eval_with_stablehlo(prog, feed):
    """Evaluate emitted StableHLO strictly if the supplemental MLIR runtime is present."""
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
        a = np.ascontiguousarray(arr)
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


class OnnxFoldRegressionsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _assert_bytes(self, got, expected, label):
        expected = np.asarray(expected)
        self.assertEqual(got.shape, expected.shape, f"{label}: shape mismatch")
        self.assertEqual(got.dtype, expected.dtype, f"{label}: dtype mismatch")
        self.assertEqual(
            got.tobytes(),
            expected.tobytes(),
            f"{label}: raw bytes {got.tobytes().hex()} != {expected.tobytes().hex()}",
        )

    def test_softmax_opset11_vs_opset13_fold_init_and_runtime(self):
        z122 = np.zeros((1, 2, 2), np.float32)
        exp_025 = np.full((1, 2, 2), 0.25, np.float32)
        exp_050 = np.full((1, 2, 2), 0.50, np.float32)
        for opset, attrs, expected in (
            (11, {"axis": 1}, exp_025),
            (11, {}, exp_025),
            (11, {"axis": -2}, exp_025),
            (13, {"axis": 1}, exp_050),
            (13, {}, exp_050),
            (13, {"axis": -2}, exp_050),
        ):
            for mode in ("const", "init", "runtime"):
                with self.subTest(opset=opset, attrs=attrs, mode=mode):
                    if mode == "const":
                        model = _make_model(
                            [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 2])],
                            [
                                h.make_node("Constant", [], ["c"], value=nh.from_array(z122, "ct")),
                                h.make_node("Softmax", ["c"], ["p"], **attrs),
                                h.make_node("Add", ["p", "x"], ["y"]),
                            ],
                            [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 2])],
                            opset=opset,
                        )
                    elif mode == "init":
                        model = _make_model(
                            [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 2])],
                            [
                                h.make_node("Softmax", ["c"], ["p"], **attrs),
                                h.make_node("Add", ["p", "x"], ["y"]),
                            ],
                            [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 2])],
                            inits=[nh.from_array(z122, "c")],
                            opset=opset,
                        )
                    else:
                        model = _make_model(
                            [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 2])],
                            [h.make_node("Softmax", ["x"], ["y"], **attrs)],
                            [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 2])],
                            opset=opset,
                        )
                    onnx.checker.check_model(model, full_check=True)
                    prog = tspc_onnx.import_onnx(model)
                    if mode in ("const", "init"):
                        hex_bytes = expected.tobytes().hex()
                        self.assertIn(f'dense<"0x{hex_bytes}"> : tensor<1x2x2xf32>', prog.source)
                    outs = _eval_with_stablehlo(prog, {"x": z122})
                    if outs is not None:
                        self._assert_bytes(outs[0], expected, f"{mode}-o{opset}-{attrs}")

    def test_softmax_opset11_axis0_flattens_whole_tensor(self):
        # Also guards against op_softmax.py's `axis = axis or self.axis` truthiness bug.
        x = np.zeros((2, 2, 3), np.float32)
        expected = np.full((2, 2, 3), 1.0 / 12.0, np.float32)
        model = _make_model(
            [h.make_tensor_value_info("dummy", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(x, "ct")),
                h.make_node("Softmax", ["c"], ["y"], axis=0),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 2, 3])],
            opset=11,
        )
        onnx.checker.check_model(model, full_check=True)
        prog = tspc_onnx.import_onnx(model)
        outs = _eval_with_stablehlo(prog, {"dummy": np.zeros(1, np.float32)})
        if outs is not None:
            self._assert_bytes(outs[0], expected, "softmax-o11-axis0")
        else:
            self.assertIn(f'dense<"0x{expected.tobytes().hex()}">', prog.source)

    def test_noop_reduction_preserves_int64_2p53_plus_1_controlling_where(self):
        big = np.array([9007199254740993], np.int64)  # 2**53 + 1
        a = np.array([7.0], np.float32)
        b = np.array([-3.0], np.float32)
        for op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"):
            for ax_kind in ("omit", "empty"):
                with self.subTest(op=op, ax_kind=ax_kind):
                    nodes = [h.make_node("Constant", [], ["c"], value=nh.from_array(big, "ct"))]
                    inps = ["c"]
                    if ax_kind == "empty":
                        nodes.append(
                            h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([], np.int64), "at"))
                        )
                        inps.append("ax")
                    nodes += [
                        h.make_node(op, inps, ["m"], noop_with_empty_axes=1),
                        h.make_node("Equal", ["m", "c"], ["p"]),
                        h.make_node("Where", ["p", "a", "b"], ["y"]),
                    ]
                    model = _make_model(
                        [
                            h.make_tensor_value_info("a", T.FLOAT, [1]),
                            h.make_tensor_value_info("b", T.FLOAT, [1]),
                        ],
                        nodes,
                        [h.make_tensor_value_info("y", T.FLOAT, [1])],
                        opset=18,
                    )
                    onnx.checker.check_model(model, full_check=True)
                    prog = tspc_onnx.import_onnx(model)
                    self.assertIn(f'dense<"0x{big.tobytes().hex()}"> : tensor<1xi64>', prog.source)
                    outs = _eval_with_stablehlo(prog, {"a": a, "b": b})
                    if outs is not None:
                        self._assert_bytes(outs[0], a, f"{op}-{ax_kind}")

    def test_noop_reduction_preserves_signed_zero_and_nan_payloads(self):
        f32_vals = np.array([0x80000000, 0x00000000, 0x7FC00001, 0xFFC00002], np.uint32).view(np.float32)
        f16_vals = np.array([0x8000, 0x0000, 0x7E01, 0xFE02], np.uint16).view(np.float16)
        i32_vals = np.array([-2147483648, 0, 2147483647], np.int32)
        b_vals = np.array([False, True, False], np.bool_)
        cases = [
            ("f32", T.FLOAT, f32_vals, ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin")),
            ("f16", T.FLOAT16, f16_vals, ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin")),
            ("i32", T.INT32, i32_vals, ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin")),
            ("bool", T.BOOL, b_vals, ("ReduceMax", "ReduceMin")),
        ]
        for label, onnx_dt, vals, ops in cases:
            for op in ops:
                for ax_kind in ("omit", "empty"):
                    with self.subTest(dtype=label, op=op, ax_kind=ax_kind):
                        nodes = [h.make_node("Constant", [], ["c"], value=nh.from_array(vals, "ct"))]
                        inps = ["c"]
                        if ax_kind == "empty":
                            nodes.append(
                                h.make_node(
                                    "Constant", [], ["ax"], value=nh.from_array(np.array([], np.int64), "at")
                                )
                            )
                            inps.append("ax")
                        nodes.append(h.make_node(op, inps, ["m"], noop_with_empty_axes=1))
                        model = _make_model(
                            [h.make_tensor_value_info("dummy", T.FLOAT, [1])],
                            nodes,
                            [h.make_tensor_value_info("m", onnx_dt, list(vals.shape))],
                            opset=20 if label == "bool" else 18,
                        )
                        onnx.checker.check_model(model, full_check=True)
                        prog = tspc_onnx.import_onnx(model)
                        outs = _eval_with_stablehlo(prog, {"dummy": np.zeros(1, np.float32)})
                        if outs is not None:
                            self._assert_bytes(outs[0], vals, f"{label}-{op}-{ax_kind}")
                        elif label != "bool":
                            self.assertEqual(prog.source.count(f'dense<"0x{vals.tobytes().hex()}">'), 2)

    def test_f16_reduce_sum_multi_axis_accumulates_once_in_f32(self):
        x_cancel = np.array([[2048.0, 1.0], [-2048.0, 1.0]], np.float16)
        x_ovf = np.array([[65504.0, 65504.0], [-65504.0, -65504.0]], np.float16)
        for name, arr, exp_s in (("cancel", x_cancel, np.float16(2.0)), ("ovf", x_ovf, np.float16(0.0))):
            for ax_tag, axes_arr, kd, exp_arr in (
                ("01_kd0", np.array([0, 1], np.int64), 0, np.array(exp_s, np.float16)),
                ("neg_kd0", np.array([-1, -2], np.int64), 0, np.array(exp_s, np.float16)),
                ("01_kd1", np.array([0, 1], np.int64), 1, np.array([[exp_s]], np.float16)),
                ("omit_kd0", None, 0, np.array(exp_s, np.float16)),
            ):
                for mode in ("runtime", "const"):
                    with self.subTest(case=name, axes=ax_tag, mode=mode):
                        if mode == "runtime":
                            inps = ["x"]
                            inits = []
                            if axes_arr is not None:
                                inps.append("ax")
                                inits.append(nh.from_array(axes_arr, "ax"))
                            model = _make_model(
                                [h.make_tensor_value_info("x", T.FLOAT16, [2, 2])],
                                [h.make_node("ReduceSum", inps, ["y"], keepdims=kd)],
                                [h.make_tensor_value_info("y", T.FLOAT16, list(exp_arr.shape))],
                                inits=inits,
                                opset=18,
                            )
                            feed = {"x": arr}
                        else:
                            nodes = [h.make_node("Constant", [], ["c"], value=nh.from_array(arr, "ct"))]
                            cinps = ["c"]
                            if axes_arr is not None:
                                nodes.append(h.make_node("Constant", [], ["ax"], value=nh.from_array(axes_arr, "at")))
                                cinps.append("ax")
                            nodes.append(h.make_node("ReduceSum", cinps, ["y"], keepdims=kd))
                            model = _make_model(
                                [h.make_tensor_value_info("dummy", T.FLOAT, [1])],
                                nodes,
                                [h.make_tensor_value_info("y", T.FLOAT16, list(exp_arr.shape))],
                                opset=18,
                            )
                            feed = {"dummy": np.zeros(1, np.float32)}
                        onnx.checker.check_model(model, full_check=True)
                        prog = tspc_onnx.import_onnx(model)
                        if mode == "runtime":
                            self.assertIn("stablehlo.convert", prog.source)
                            self.assertIn(") -> tensor<2x2xf32>", prog.source)
                            self.assertEqual(prog.source.count("stablehlo.convert"), 2)
                        outs = _eval_with_stablehlo(prog, feed)
                        if outs is not None:
                            self._assert_bytes(outs[0], exp_arr, f"{mode}-{name}-{ax_tag}")


if __name__ == "__main__":
    unittest.main()
