"""Supplemental MLIR + stablehlo.eval_module rounding edge tests for tspc.onnx.

Covers exact rounding boundaries matching DeviceProbability.cpp:115-161,
Reference/Reduction.cpp:66-82, DeviceFold.cpp:166-207,377-419, and tspc/docs/pipeline/README.md:168-171.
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
        ir_version=7 if opset < 13 else 10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class OnnxHalfRoundingEdgesTests(unittest.TestCase):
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

    def test_f16_softmax_rounds_intermediate_boundaries_and_matches_where_decision(self):
        x = np.array([[0.0, -8.0]], np.float16)
        one = np.array([[1.0, 0.0]], np.float16)
        # Expected: exp(-8) ~ 0.00033546 < 2^-11; f16 denominator rounds to 1.0 -> first element 0x3C00!
        a = np.array([[7.0, 7.0]], np.float32)
        b = np.array([[-3.0, -3.0]], np.float32)
        # Compare first lane == 1.0 (second lane != 0.0) -> Where yields [7.0, -3.0]
        exp_dec = np.array([[7.0, -3.0]], np.float32)
        for opset in (11, 13, 18):
            for mode in ("const", "init", "runtime"):
                with self.subTest(opset=opset, mode=mode):
                    inits = [nh.from_array(one, "one")]
                    ins = [h.make_tensor_value_info("a", T.FLOAT, [1, 2]),
                           h.make_tensor_value_info("b", T.FLOAT, [1, 2])]
                    nodes = []
                    if mode == "const":
                        nodes.append(h.make_node("Constant", [], ["x"], value=nh.from_array(x, "xt")))
                        feed = {"a": a, "b": b}
                    elif mode == "init":
                        inits.append(nh.from_array(x, "x"))
                        feed = {"a": a, "b": b}
                    else:
                        ins.append(h.make_tensor_value_info("x", T.FLOAT16, [1, 2]))
                        feed = {"x": x, "a": a, "b": b}
                    nodes += [
                        h.make_node("Softmax", ["x"], ["p"], axis=1),
                        h.make_node("Equal", ["p", "one"], ["eq"]),
                        h.make_node("Where", ["eq", "a", "b"], ["y"]),
                    ]
                    m = _mk(ins, nodes, [h.make_tensor_value_info("y", T.FLOAT, [1, 2])], inits=inits, opset=opset)
                    got = _eval_strict(tspc_onnx.import_onnx(m), feed)[0]
                    self._assert_bytes(got, exp_dec, f"f16-softmax-o{opset}-{mode}")

        # Verify opset 11 vs 13+ flattening on f16 zeros [1, 2, 2] axis=1
        z122 = np.zeros((1, 2, 2), np.float16)
        for opset, exp_val in ((11, np.full((1, 2, 2), 0.25, np.float16)),
                               (13, np.full((1, 2, 2), 0.50, np.float16))):
            for mode in ("const", "runtime"):
                with self.subTest(flatten_opset=opset, mode=mode):
                    if mode == "const":
                        m = _mk(
                            [h.make_tensor_value_info("d", T.FLOAT, [1])],
                            [h.make_node("Constant", [], ["x"], value=nh.from_array(z122, "xt")),
                             h.make_node("Softmax", ["x"], ["y"], axis=1)],
                            [h.make_tensor_value_info("y", T.FLOAT16, [1, 2, 2])],
                            opset=opset,
                        )
                        feed = {"d": np.zeros(1, np.float32)}
                    else:
                        m = _mk(
                            [h.make_tensor_value_info("x", T.FLOAT16, [1, 2, 2])],
                            [h.make_node("Softmax", ["x"], ["y"], axis=1)],
                            [h.make_tensor_value_info("y", T.FLOAT16, [1, 2, 2])],
                            opset=opset,
                        )
                        feed = {"x": z122}
                    got = _eval_strict(tspc_onnx.import_onnx(m), feed)[0]
                    self._assert_bytes(got, exp_val, f"f16-sm-flat-o{opset}-{mode}")

    def test_f16_single_axis_and_rank1_reduce_sum_accumulate_in_f32_with_live_zero(self):
        arr = np.array([[2048.0, 1.0, -2048.0], [65504.0, 65504.0, -65504.0]], np.float16)
        exp = np.array([1.0, 65504.0], np.float16)  # 003cff7b LE
        for mode in ("runtime", "const"):
            for kd in (0, 1):
                with self.subTest(mode=mode, keepdims=kd):
                    e = exp.reshape(2, 1) if kd else exp
                    if mode == "runtime":
                        m = _mk(
                            [h.make_tensor_value_info("x", T.FLOAT16, [2, 3])],
                            [h.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=kd)],
                            [h.make_tensor_value_info("y", T.FLOAT16, list(e.shape))],
                            inits=[nh.from_array(np.array([1], np.int64), "ax")],
                        )
                        feed = {"x": arr}
                    else:
                        m = _mk(
                            [h.make_tensor_value_info("d", T.FLOAT, [1])],
                            [h.make_node("Constant", [], ["x"], value=nh.from_array(arr, "xt")),
                             h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([1], np.int64), "at")),
                             h.make_node("ReduceSum", ["x", "ax"], ["y"], keepdims=kd)],
                            [h.make_tensor_value_info("y", T.FLOAT16, list(e.shape))],
                        )
                        feed = {"d": np.zeros(1, np.float32)}
                    prog = tspc_onnx.import_onnx(m)
                    if mode == "runtime":
                        # Verify source-typed zero is genuinely used (not dead) as converted init.
                        self.assertIn("stablehlo.constant dense<0.0> : tensor<f16>", prog.source)
                        mt = re.search(r"(%v\d+) = stablehlo\.constant dense<0\.0> : tensor<f16>", prog.source)
                        self.assertIsNotNone(mt)
                        z_ssa = mt.group(1)
                        self.assertIn(f"stablehlo.convert {z_ssa} : (tensor<f16>) -> tensor<f32>", prog.source)
                    got = _eval_strict(prog, feed)[0]
                    self._assert_bytes(got, e, f"rsum-1ax-{mode}-kd{kd}")

        # Rank-1 omitted axes
        arr1 = np.array([2048.0, 1.0, -2048.0], np.float16)
        m1 = _mk(
            [h.make_tensor_value_info("x", T.FLOAT16, [3])],
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
            [h.make_tensor_value_info("y", T.FLOAT16, [])],
        )
        got1 = _eval_strict(tspc_onnx.import_onnx(m1), {"x": arr1})[0]
        self._assert_bytes(got1, np.array(1.0, np.float16), "rsum-rank1-omit")

        # Scalar rank-0: noop=0 seeds +0.0 accumulator (+0.0 + -0.0 == +0.0 per
        # DeviceFold.cpp:445,454 and Reference/Reduction.cpp:139-140,174-184),
        # while explicit noop_with_empty_axes=1 preserves exact -0.0 bits.
        nz = np.array(-0.0, np.float16)
        m0 = _mk(
            [h.make_tensor_value_info("x", T.FLOAT16, [])],
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
            [h.make_tensor_value_info("y", T.FLOAT16, [])],
        )
        got0 = _eval_strict(tspc_onnx.import_onnx(m0), {"x": nz})[0]
        self._assert_bytes(got0, np.array(0.0, np.float16), "rsum-rank0-negzero-noop0")

        m0_noop = _mk(
            [h.make_tensor_value_info("x", T.FLOAT16, [])],
            [h.make_node("ReduceSum", ["x"], ["y"], keepdims=0, noop_with_empty_axes=1)],
            [h.make_tensor_value_info("y", T.FLOAT16, [])],
        )
        got0_noop = _eval_strict(tspc_onnx.import_onnx(m0_noop), {"x": nz})[0]
        self._assert_bytes(got0_noop, nz, "rsum-rank0-negzero-noop1")

    def test_reduce_mean_uses_division_not_reciprocal_multiply(self):
        # f16 tie / 7: exact sum 10.50341796875; /7 = 3073/2048 -> RNE 1.5 (0x3E00), NOT 0x3E01!
        x16 = np.array([10.5, 7.0 / 2048.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.float16)
        exp16 = np.array(0x3E00, np.uint16).view(np.float16)
        for mode in ("runtime", "const"):
            with self.subTest(dtype="f16", mode=mode):
                if mode == "runtime":
                    m = _mk(
                        [h.make_tensor_value_info("x", T.FLOAT16, [7])],
                        [h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                        [h.make_tensor_value_info("y", T.FLOAT16, [])],
                        inits=[nh.from_array(np.array([0], np.int64), "ax")],
                    )
                    feed = {"x": x16}
                else:
                    m = _mk(
                        [h.make_tensor_value_info("d", T.FLOAT, [1])],
                        [h.make_node("Constant", [], ["x"], value=nh.from_array(x16, "xt")),
                         h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                         h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                        [h.make_tensor_value_info("y", T.FLOAT16, [])],
                    )
                    feed = {"d": np.zeros(1, np.float32)}
                prog = tspc_onnx.import_onnx(m)
                if mode == "runtime":
                    self.assertIn("stablehlo.divide", prog.source)
                got = _eval_strict(prog, feed)[0]
                self._assert_bytes(got, exp16, f"rmean-f16-tie7-{mode}")

        # f32 [5, 0, 0] / 3 -> 0x3FD55555, NOT 0x3FD55556
        x32 = np.array([5.0, 0.0, 0.0], np.float32)
        exp32 = np.array(0x3FD55555, np.uint32).view(np.float32)
        for mode in ("runtime", "const"):
            with self.subTest(dtype="f32", mode=mode):
                if mode == "runtime":
                    m = _mk(
                        [h.make_tensor_value_info("x", T.FLOAT, [3])],
                        [h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                        [h.make_tensor_value_info("y", T.FLOAT, [])],
                        inits=[nh.from_array(np.array([0], np.int64), "ax")],
                    )
                    feed = {"x": x32}
                else:
                    m = _mk(
                        [h.make_tensor_value_info("d", T.FLOAT, [1])],
                        [h.make_node("Constant", [], ["x"], value=nh.from_array(x32, "xt")),
                         h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                         h.make_node("ReduceMean", ["x", "ax"], ["y"], keepdims=0)],
                        [h.make_tensor_value_info("y", T.FLOAT, [])],
                    )
                    feed = {"d": np.zeros(1, np.float32)}
                prog = tspc_onnx.import_onnx(m)
                if mode == "runtime":
                    self.assertIn("stablehlo.divide", prog.source)
                got = _eval_strict(prog, feed)[0]
                self._assert_bytes(got, exp32, f"rmean-f32-5d3-{mode}")

    def test_int64_reduce_mean_exact_without_float64_rounding_and_wrapped_sum(self):
        big = np.array([9007199254740993], np.int64)  # 2**53 + 1
        a = np.array([7.0], np.float32)
        b = np.array([-3.0], np.float32)
        m_big = _mk(
            [h.make_tensor_value_info("a", T.FLOAT, [1]), h.make_tensor_value_info("b", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(big, "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("ReduceMean", ["c", "ax"], ["m"], keepdims=1),
                h.make_node("Equal", ["m", "c"], ["p"]),
                h.make_node("Where", ["p", "a", "b"], ["y"]),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        )
        got_big = _eval_strict(tspc_onnx.import_onnx(m_big), {"a": a, "b": b})[0]
        self._assert_bytes(got_big, a, "rmean-i64-2p53p1-explicit-axis")

        # Per test_operator_types.py:222-262 & DeviceFold.cpp:166-207: wrap at 64 bits then trunc toward 0.
        i64_max = np.int64(np.iinfo(np.int64).max)
        pair = np.array([i64_max, i64_max], np.int64)
        exp_wrap = np.array([-1], np.int64)
        m_wrap = _mk(
            [h.make_tensor_value_info("a", T.FLOAT, [1]), h.make_tensor_value_info("b", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(pair, "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("Constant", [], ["e"], value=nh.from_array(exp_wrap, "et")),
                h.make_node("ReduceMean", ["c", "ax"], ["m"], keepdims=1),
                h.make_node("Equal", ["m", "e"], ["p"]),
                h.make_node("Where", ["p", "a", "b"], ["y"]),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        )
        got_wrap = _eval_strict(tspc_onnx.import_onnx(m_wrap), {"a": a, "b": b})[0]
        self._assert_bytes(got_wrap, a, "rmean-i64-wrap-max-pair")

        # Empty-destination int32/int64 constant fold returns empty, non-empty raises ValueError.
        m_e00 = _mk(
            [h.make_tensor_value_info("d", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.empty((0, 0), np.int32), "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("ReduceMean", ["c", "ax"], ["y"], keepdims=0),
            ],
            [h.make_tensor_value_info("y", T.INT32, [0])],
        )
        got_e00 = _eval_strict(tspc_onnx.import_onnx(m_e00), {"d": np.zeros(1, np.float32)})[0]
        self._assert_bytes(got_e00, np.empty((0,), np.int32), "rmean-const-i32-0x0")

        m_e03 = _mk(
            [h.make_tensor_value_info("d", T.FLOAT, [1])],
            [
                h.make_node("Constant", [], ["c"], value=nh.from_array(np.empty((0, 3), np.int32), "ct")),
                h.make_node("Constant", [], ["ax"], value=nh.from_array(np.array([0], np.int64), "at")),
                h.make_node("ReduceMean", ["c", "ax"], ["y"], keepdims=0),
            ],
            [h.make_tensor_value_info("y", T.INT32, [3])],
        )
        with self.assertRaisesRegex(ValueError, "empty integer axis"):
            tspc_onnx.import_onnx(m_e03)


if __name__ == "__main__":
    unittest.main()
