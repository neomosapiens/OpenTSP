"""Regression suite verifying If ranked join preserves per-axis bounds."""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _make_model(nodes, name, inputs, outputs, initializers=None, opset=21):
    graph = h.make_graph(nodes, name, inputs, outputs, initializers or [])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _if_two(name, a_sh, b_sh, r_sh, post_nodes, extra_in, extra_out, extra_init=None, dtype=T.INT32):
    then_g = h.make_graph([h.make_node("Identity", ["a"], ["ta"])], "then", [], [h.make_tensor_value_info("ta", dtype, a_sh)])
    else_g = h.make_graph([h.make_node("Identity", ["b"], ["eb"])], "else", [], [h.make_tensor_value_info("eb", dtype, b_sh)])
    nodes = [h.make_node("If", ["c"], ["r"], then_branch=then_g, else_branch=else_g)] + post_nodes
    ins = [
        h.make_tensor_value_info("c", T.BOOL, []),
        h.make_tensor_value_info("a", dtype, a_sh),
        h.make_tensor_value_info("b", dtype, b_sh),
    ] + extra_in
    return _make_model(nodes, name, ins, extra_out, extra_init)


def _assert_bytes(test, outputs, expected, label):
    test.assertEqual(set(outputs.keys()), set(expected.keys()), f"{label}: output keys mismatch")
    for k, want in expected.items():
        got = outputs[k]
        test.assertEqual(got.dtype, want.dtype, f"{label}/{k}: dtype mismatch")
        test.assertEqual(got.shape, want.shape, f"{label}/{k}: shape mismatch")
        test.assertEqual(got.tobytes(), want.tobytes(), f"{label}/{k}: raw bytes mismatch ({got} vs {want})")


class IfAxisBoundsTest(unittest.TestCase):
    def test_zero_volume_if_shape_reshape_allowzero_roundtrip(self):
        model = _if_two(
            "g8_zero_if_reshape", [0, 2], [0, 3], [0, "w"],
            [
                h.make_node("Shape", ["r"], ["s"]),
                h.make_node("Reshape", ["z", "s"], ["q"], allowzero=1),
                h.make_node("Shape", ["q"], ["t"]),
            ],
            [h.make_tensor_value_info("z", T.INT32, [0])],
            [h.make_tensor_value_info("s", T.INT64, [2]), h.make_tensor_value_info("t", T.INT64, [2])],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    with load(job) as handle:
                        for cv, want in ((True, [0, 2]), (False, [0, 3]), (True, [0, 2])):
                            res = handle.invoke({
                                "c": np.array(cv, dtype=bool),
                                "a": np.zeros((0, 2), np.int32),
                                "b": np.zeros((0, 3), np.int32),
                                "z": np.zeros((0,), np.int32),
                            })
                            w = np.array(want, dtype=np.int64)
                            _assert_bytes(self, res.outputs, {"s": w, "t": w}, f"s2a/{profile}/opt={opt}/c={cv}")

    def test_zero_volume_if_reducesum_axis0(self):
        model = _if_two(
            "g8_zero_if_rsum", [0, 2], [0, 3], [0, "w"],
            [
                h.make_node("ReduceSum", ["r", "ax"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            [],
            [h.make_tensor_value_info("y", T.INT32, ["w"]), h.make_tensor_value_info("sy", T.INT64, [1])],
            [h.make_tensor("ax", T.INT64, [1], [0])],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    with load(job) as handle:
                        for cv, wn in ((True, 2), (False, 3)):
                            res = handle.invoke({
                                "c": np.array(cv, dtype=bool),
                                "a": np.zeros((0, 2), np.int32),
                                "b": np.zeros((0, 3), np.int32),
                            })
                            _assert_bytes(
                                self,
                                res.outputs,
                                {"y": np.zeros((wn,), np.int32), "sy": np.array([wn], np.int64)},
                                f"s2b/{profile}/opt={opt}/c={cv}",
                            )

    def test_zero_volume_if_three_way_nested_and_zero_width_arm(self):
        inner_then = h.make_graph([h.make_node("Identity", ["a"], ["ta"])], "it", [], [h.make_tensor_value_info("ta", T.INT32, [0, 0])])
        inner_else = h.make_graph([h.make_node("Identity", ["b"], ["eb"])], "ie", [], [h.make_tensor_value_info("eb", T.INT32, [0, 3])])
        outer_then = h.make_graph(
            [h.make_node("If", ["c2"], ["ir"], then_branch=inner_then, else_branch=inner_else)],
            "ot", [], [h.make_tensor_value_info("ir", T.INT32, [0, "iw"])],
        )
        outer_else = h.make_graph([h.make_node("Identity", ["d"], ["ed"])], "oe", [], [h.make_tensor_value_info("ed", T.INT32, [0, 5])])
        model = _make_model(
            [
                h.make_node("If", ["c1"], ["r"], then_branch=outer_then, else_branch=outer_else),
                h.make_node("Shape", ["r"], ["s"]),
                h.make_node("Reshape", ["z", "s"], ["q"], allowzero=1),
                h.make_node("Shape", ["q"], ["t"]),
                h.make_node("ReduceSum", ["r", "ax"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "g8_nested3_zero_if",
            [
                h.make_tensor_value_info("c1", T.BOOL, []),
                h.make_tensor_value_info("c2", T.BOOL, []),
                h.make_tensor_value_info("a", T.INT32, [0, 0]),
                h.make_tensor_value_info("b", T.INT32, [0, 3]),
                h.make_tensor_value_info("d", T.INT32, [0, 5]),
                h.make_tensor_value_info("z", T.INT32, [0]),
            ],
            [
                h.make_tensor_value_info("s", T.INT64, [2]),
                h.make_tensor_value_info("t", T.INT64, [2]),
                h.make_tensor_value_info("y", T.INT32, ["w"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
            ],
            [h.make_tensor("ax", T.INT64, [1], [0])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True))
                with load(job) as handle:
                    for c1, c2, wn in ((True, True, 0), (True, False, 3), (False, False, 5)):
                        res = handle.invoke({
                            "c1": np.array(c1, bool),
                            "c2": np.array(c2, bool),
                            "a": np.zeros((0, 0), np.int32),
                            "b": np.zeros((0, 3), np.int32),
                            "d": np.zeros((0, 5), np.int32),
                            "z": np.zeros((0,), np.int32),
                        })
                        w = np.array([0, wn], np.int64)
                        _assert_bytes(
                            self,
                            res.outputs,
                            {"s": w, "t": w, "y": np.zeros((wn,), np.int32), "sy": np.array([wn], np.int64)},
                            f"nested3/{profile}/{c1}/{c2}",
                        )

    def test_positive_if_8x8_vs_4x16_reducemax_axis1(self):
        model = _if_two(
            "g8_pos_if_rmax", [8, 8], [4, 16], ["m", "n"],
            [
                h.make_node("ReduceMax", ["r", "ax"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            [],
            [h.make_tensor_value_info("y", T.INT32, ["m"]), h.make_tensor_value_info("sy", T.INT64, [1])],
            [h.make_tensor("ax", T.INT64, [1], [1])],
        )
        a = np.arange(64, dtype=np.int32).reshape(8, 8)
        b = np.arange(64, dtype=np.int32).reshape(4, 16)
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt))
                    with load(job) as handle:
                        for cv, want in ((True, a.max(axis=1)), (False, b.max(axis=1))):
                            res = handle.invoke({"c": np.array(cv, bool), "a": a, "b": b})
                            _assert_bytes(
                                self,
                                res.outputs,
                                {"y": want, "sy": np.array([len(want)], np.int64)},
                                f"s2c/{profile}/opt={opt}/c={cv}",
                            )

    def test_mixed_zero_and_positive_if_one_handle(self):
        model = _if_two(
            "g8_mixed_if_handle", [0, 2], [1, 3], ["m", "w"],
            [
                h.make_node("Shape", ["r"], ["s"]),
                h.make_node("ReduceSum", ["r", "ax"], ["y"], keepdims=0),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            [],
            [
                h.make_tensor_value_info("s", T.INT64, [2]),
                h.make_tensor_value_info("y", T.INT32, ["w"]),
                h.make_tensor_value_info("sy", T.INT64, [1]),
            ],
            [h.make_tensor("ax", T.INT64, [1], [0])],
        )
        a = np.zeros((0, 2), np.int32)
        b = np.array([[5, 6, 7]], np.int32)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True))
                with load(job) as handle:
                    for cv, ws, wy in ((True, [0, 2], [0, 0]), (False, [1, 3], [5, 6, 7]), (True, [0, 2], [0, 0])):
                        res = handle.invoke({"c": np.array(cv, bool), "a": a, "b": b})
                        _assert_bytes(
                            self,
                            res.outputs,
                            {"s": np.array(ws, np.int64), "y": np.array(wy, np.int32), "sy": np.array([len(wy)], np.int64)},
                            f"mixed/{profile}/c={cv}",
                        )

    def test_differing_axes_zero_if_string_control(self):
        model = _if_two(
            "g8_zero_if_string", [0, 2], [0, 3], [0, "w"],
            [
                h.make_node("Shape", ["r"], ["s"]),
            ],
            [],
            [h.make_tensor_value_info("s", T.INT64, [2])],
            dtype=T.STRING,
        )
        a = np.empty((0, 2), dtype=object)
        b = np.empty((0, 3), dtype=object)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=False))
                with load(job) as handle:
                    for cv, ws in ((True, [0, 2]), (False, [0, 3])):
                        res = handle.invoke({"c": np.array(cv, bool), "a": a, "b": b})
                        _assert_bytes(self, res.outputs, {"s": np.array(ws, np.int64)}, f"str/{profile}/c={cv}")


if __name__ == "__main__":
    unittest.main()
