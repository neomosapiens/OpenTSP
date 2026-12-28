"""Offline CPU regression tests for bounded i64 no-op reductions and exact integer ReduceMean edges."""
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


def _eval_strict(prog, feed):
    from mlir import ir
    from mlir.dialects import stablehlo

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


def _mk(inputs, nodes, outputs, inits=(), opset=18):
    m = h.make_model(
        h.make_graph(nodes, "g", inputs, outputs, list(inits)),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class OnnxIntAndBoundedNoopTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _assert_bytes(self, got, exp, label):
        exp = np.asarray(exp)
        self.assertEqual(got.shape, exp.shape, f"{label}: shape")
        self.assertEqual(got.dtype, exp.dtype, f"{label}: dtype")
        self.assertEqual(
            got.tobytes(),
            exp.tobytes(),
            f"{label}: {got.tobytes().hex()} != {exp.tobytes().hex()}",
        )

    def test_bounded_argmax_noop_reduction_preserves_range_and_transport(self):
        x = np.array([[1.0, 9.0, 3.0, 2.0, 0.0],
                      [5.0, 1.0, 2.0, 8.0, 4.0],
                      [7.0, 6.0, 5.0, 4.0, 3.0]], np.float32)
        exp_idx = np.array([[1], [3], [0]], np.int32)
        for op in ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin"):
            for ax_mode in ("omit", "empty"):
                with self.subTest(op=op, ax_mode=ax_mode):
                    inps = ["idx"]
                    inits = []
                    if ax_mode == "empty":
                        inps.append("ax")
                        inits.append(nh.from_array(np.array([], np.int64), "ax"))
                    m = _mk(
                        [h.make_tensor_value_info("x", T.FLOAT, [3, 5])],
                        [
                            h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                            h.make_node(op, inps, ["y"], noop_with_empty_axes=1),
                        ],
                        [h.make_tensor_value_info("y", T.INT64, [3, 1])],
                        inits=inits,
                    )
                    prog = tspc_onnx.import_onnx(m)
                    self.assertEqual(prog.index_outputs, ("y",))
                    got = _eval_strict(prog, {"x": x})[0]
                    self._assert_bytes(got, exp_idx, f"argmax-{op}-{ax_mode}")

        # Chained data-dependent Where with bounded constant arm succeeds; wide arm fails.
        p = np.array([[True], [False], [True]], np.bool_)
        m_ok = _mk(
            [h.make_tensor_value_info("x", T.FLOAT, [3, 5]),
             h.make_tensor_value_info("p", T.BOOL, [3, 1])],
            [
                h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                h.make_node("ReduceSum", ["idx"], ["n"], noop_with_empty_axes=1),
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.array([[4]], np.int64), "ct")),
                h.make_node("Where", ["p", "n", "c"], ["y"]),
            ],
            [h.make_tensor_value_info("y", T.INT64, [3, 1])],
        )
        prog_ok = tspc_onnx.import_onnx(m_ok)
        self.assertEqual(prog_ok.index_outputs, ("y",))
        self._assert_bytes(_eval_strict(prog_ok, {"x": x, "p": p})[0], np.array([[1], [4], [0]], np.int32), "where-ok")

        m_wide = _mk(
            [h.make_tensor_value_info("x", T.FLOAT, [3, 5]),
             h.make_tensor_value_info("p", T.BOOL, [3, 1])],
            [
                h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                h.make_node("ReduceSum", ["idx"], ["n"], noop_with_empty_axes=1),
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.array([[2**40]], np.int64), "ct")),
                h.make_node("Where", ["p", "n", "c"], ["y"]),
            ],
            [h.make_tensor_value_info("y", T.INT64, [3, 1])],
        )
        with self.assertRaisesRegex(ValueError, "bounded I64 indices"):
            tspc_onnx.import_onnx(m_wide)

    def test_bounded_noop_negative_controls_stay_rejected(self):
        # noop=0 or non-empty axes or downstream arithmetic MUST stay rejected.
        m_no_noop = _mk(
            [h.make_tensor_value_info("x", T.FLOAT, [3, 5])],
            [
                h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                h.make_node("ReduceSum", ["idx"], ["y"], keepdims=0, noop_with_empty_axes=0),
            ],
            [h.make_tensor_value_info("y", T.INT64, [])],
        )
        with self.assertRaisesRegex(ValueError, "bounded I64 indices"):
            tspc_onnx.import_onnx(m_no_noop)

        m_nonempty_ax = _mk(
            [h.make_tensor_value_info("x", T.FLOAT, [3, 5])],
            [
                h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                h.make_node("ReduceSum", ["idx", "ax"], ["y"], keepdims=0, noop_with_empty_axes=1),
            ],
            [h.make_tensor_value_info("y", T.INT64, [1])],
            inits=[nh.from_array(np.array([0], np.int64), "ax")],
        )
        with self.assertRaisesRegex(ValueError, "bounded I64 indices"):
            tspc_onnx.import_onnx(m_nonempty_ax)

        m_arith = _mk(
            [h.make_tensor_value_info("x", T.FLOAT, [3, 5])],
            [
                h.make_node("ArgMax", ["x"], ["idx"], axis=-1, keepdims=1),
                h.make_node("ReduceSum", ["idx"], ["n"], noop_with_empty_axes=1),
                h.make_node("Constant", [], ["one"], value=nh.from_array(np.array([[1]], np.int64), "ot")),
                h.make_node("Add", ["n", "one"], ["y"]),
            ],
            [h.make_tensor_value_info("y", T.INT64, [3, 1])],
        )
        with self.assertRaisesRegex(ValueError, "bounded I64 indices"):
            tspc_onnx.import_onnx(m_arith)

        # Unbounded runtime int64 graph input is NOT narrowed by noop reduction.
        m_unb = _mk(
            [h.make_tensor_value_info("x", T.INT64, [2])],
            [h.make_node("ReduceSum", ["x"], ["y"], noop_with_empty_axes=1)],
            [h.make_tensor_value_info("y", T.INT64, [2])],
        )
        prog_unb = tspc_onnx.import_onnx(m_unb)
        self.assertEqual(prog_unb.index_outputs, ())
        vals = np.array([9007199254740993, -9007199254740993], np.int64)
        self._assert_bytes(_eval_strict(prog_unb, {"x": vals})[0], vals, "unbounded-i64-noop")

    def test_int64_reduce_mean_signed_ties_2p53_and_wrap_contract(self):
        a = np.array([7.0], np.float32)
        b = np.array([-3.0], np.float32)
        i64_max = np.int64(np.iinfo(np.int64).max)
        i64_min = np.int64(np.iinfo(np.int64).min)
        for label, vals, exp in (
            ("2p53p1_pos", np.array([9007199254740993], np.int64), np.array([9007199254740993], np.int64)),
            ("2p53p1_neg", np.array([-9007199254740993], np.int64), np.array([-9007199254740993], np.int64)),
            ("neg_trunc_toward_zero", np.array([-3, 0], np.int64), np.array([-1], np.int64)),
            ("pos_trunc_toward_zero", np.array([3, 0], np.int64), np.array([1], np.int64)),
            ("wrap_max_pair", np.array([i64_max, i64_max], np.int64), np.array([-1], np.int64)),
            ("wrap_min_pair", np.array([i64_min, i64_min], np.int64), np.array([0], np.int64)),
        ):
            with self.subTest(case=label):
                m = _mk(
                    [h.make_tensor_value_info("a", T.FLOAT, [1]),
                     h.make_tensor_value_info("b", T.FLOAT, [1])],
                    [
                        h.make_node("Constant", [], ["c"], value=nh.from_array(vals, "ct")),
                        h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                        h.make_node("Constant", [], ["e"], value=nh.from_array(exp, "et")),
                        h.make_node("ReduceMean", ["c", "ax"], ["m"], keepdims=1),
                        h.make_node("Equal", ["m", "e"], ["p"]),
                        h.make_node("Where", ["p", "a", "b"], ["y"]),
                    ],
                    [h.make_tensor_value_info("y", T.FLOAT, [1])],
                )
                self._assert_bytes(_eval_strict(tspc_onnx.import_onnx(m), {"a": a, "b": b})[0], a, label)

        # Empty-destination vs undefined non-empty destination for int64.
        m_e00 = _mk(
            [h.make_tensor_value_info("d", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.empty((0, 0), np.int64), "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("ReduceMean", ["c", "ax"], ["y"], keepdims=0),
            ],
            [h.make_tensor_value_info("y", T.INT64, [0])],
        )
        prog_e00 = tspc_onnx.import_onnx(m_e00)
        self._assert_bytes(_eval_strict(prog_e00, {"d": np.zeros(1, np.float32)})[0], np.empty((0,), np.int32), "e00-i64-bounded")

        m_e03 = _mk(
            [h.make_tensor_value_info("d", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.empty((0, 3), np.int64), "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("ReduceMean", ["c", "ax"], ["y"], keepdims=0),
            ],
            [h.make_tensor_value_info("y", T.INT64, [3])],
        )
        with self.assertRaisesRegex(ValueError, "empty integer axis"):
            tspc_onnx.import_onnx(m_e03)


if __name__ == "__main__":
    unittest.main()
