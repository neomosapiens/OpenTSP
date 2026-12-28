"""Portable CPU tests for top-level-only overridable initializer stripping in tspc.semantic."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import semantic  # noqa: E402


def _digest(model):
    return sha256(model.SerializeToString(deterministic=True)).hexdigest()


class ShapeGuardOverridableTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_ir3_opset7_if_preserves_local_scalar_initializers(self):
        tb = h.make_graph(
            [h.make_node("Identity", ["local_s"], ["out_t"])],
            "then_b",
            [h.make_tensor_value_info("local_s", T.FLOAT, [])],
            [h.make_tensor_value_info("out_t", T.FLOAT, [])],
            [nh.from_array(np.array(1.0, np.float32), "local_s")],
        )
        eb = h.make_graph(
            [h.make_node("Identity", ["local_s"], ["out_e"])],
            "else_b",
            [h.make_tensor_value_info("local_s", T.FLOAT, [])],
            [h.make_tensor_value_info("out_e", T.FLOAT, [])],
            [nh.from_array(np.array(2.0, np.float32), "local_s")],
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("If", ["cond"], ["y"], then_branch=tb, else_branch=eb)],
                "g",
                [h.make_tensor_value_info("cond", T.BOOL, [])],
                [h.make_tensor_value_info("y", T.FLOAT, [])],
            ),
            opset_imports=[h.make_opsetid("", 7)],
            ir_version=3,
        )
        onnx.checker.check_model(m, full_check=True)
        before = _digest(m)
        inf = semantic._infer_shapes_with_collectives(m, {"": 7}, strict_mode=True, data_prop=True)
        self.assertEqual(_digest(m), before)
        self.assertEqual([i.name for i in inf.graph.node[0].attribute[0].g.initializer], ["local_s"])
        self.assertEqual([i.name for i in inf.graph.node[0].attribute[1].g.initializer], ["local_s"])

    def test_ir10_loop_formal_initializer_collision_still_rejected(self):
        body = h.make_graph(
            [h.make_node("Identity", ["cond_in"], ["cond_out"]),
             h.make_node("Identity", ["v_in"], ["v_out"])],
            "loop_body",
            [h.make_tensor_value_info("iter", T.INT64, []),
             h.make_tensor_value_info("cond_in", T.BOOL, []),
             h.make_tensor_value_info("v_in", T.FLOAT, [2])],
            [h.make_tensor_value_info("cond_out", T.BOOL, []),
             h.make_tensor_value_info("v_out", T.FLOAT, [2])],
            [nh.from_array(np.array([1.0, 2.0], np.float32), "v_in")],
        )
        m = h.make_model(
            h.make_graph(
                [h.make_node("Loop", ["M", "cond", "v_init"], ["v_final"], body=body)],
                "g",
                [h.make_tensor_value_info("M", T.INT64, []),
                 h.make_tensor_value_info("cond", T.BOOL, []),
                 h.make_tensor_value_info("v_init", T.FLOAT, [2])],
                [h.make_tensor_value_info("v_final", T.FLOAT, [2])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        with self.assertRaises(onnx.shape_inference.InferenceError):
            semantic._infer_shapes_with_collectives(m, {"": 18}, strict_mode=True, data_prop=True)

    def test_top_level_default_type_shape_rank_conflicts_rejected(self):
        for label, init_arr in (
            ("dtype_i64_vs_f32", np.array([1, 2], np.int64)),
            ("dim_3_vs_2", np.array([1.0, 2.0, 3.0], np.float32)),
            ("rank_2x1_vs_2", np.array([[1.0], [2.0]], np.float32)),
        ):
            with self.subTest(case=label):
                m = h.make_model(
                    h.make_graph(
                        [h.make_node("Identity", ["x"], ["y"])],
                        "g",
                        [h.make_tensor_value_info("x", T.FLOAT, [2])],
                        [h.make_tensor_value_info("y", T.FLOAT, [2])],
                        [nh.from_array(init_arr, "x")],
                    ),
                    opset_imports=[h.make_opsetid("", 18)],
                    ir_version=10,
                )
                with self.assertRaises(onnx.shape_inference.InferenceError):
                    semantic._infer_shapes_with_collectives(m, {"": 18}, strict_mode=True, data_prop=True)
                with self.assertRaises(onnx.shape_inference.InferenceError):
                    semantic.import_program(m)

    def test_interleaved_defaults_order_external_metadata_and_dynamic_dim(self):
        c0 = nh.from_array(np.array([1.0, 2.0], np.float32), "c0")
        d1 = nh.from_array(np.array([0], np.int64), "ax")
        d2 = onnx.TensorProto(name="s", data_type=T.INT64, dims=[1], data_location=T.EXTERNAL)
        d2.external_data.append(onnx.StringStringEntryProto(key="location", value="s.bin"))
        c3 = nh.from_array(np.array([3.0, 4.0], np.float32), "c3")
        m = h.make_model(
            h.make_graph(
                [h.make_node("Add", ["c0", "c3"], ["tmp"]),
                 h.make_node("ReduceSum", ["tmp", "ax"], ["y"], keepdims=0)],
                "g",
                [h.make_tensor_value_info("ax", T.INT64, ["A"]),
                 h.make_tensor_value_info("s", T.INT64, [1])],
                [h.make_tensor_value_info("y", T.FLOAT, [None])],
                [c0, d1, d2, c3],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=6,
        )
        before = _digest(m)
        inf = semantic._infer_shapes_with_collectives(m, {"": 18}, strict_mode=True, data_prop=True)
        self.assertEqual(_digest(m), before)
        self.assertEqual([i.name for i in inf.graph.initializer], ["c0", "ax", "s", "c3"])
        self.assertEqual(inf.graph.initializer[1].SerializeToString(deterministic=True),
                         d1.SerializeToString(deterministic=True))
        self.assertEqual(inf.graph.initializer[2].external_data[0].value, "s.bin")
        # Output stays dynamic (not falsely specialized to default axes=[0]).
        out_dim = inf.graph.output[0].type.tensor_type.shape.dim[0]
        self.assertFalse(out_dim.HasField("dim_value"))


if __name__ == "__main__":
    unittest.main()
