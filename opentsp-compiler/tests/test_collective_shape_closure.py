"""Targeted CPU tests for `colcheck55` #3 & #4 collective shape closure, data_prop, and contradictions."""
import sys
import unittest

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper

from tspc import pipeline, semantic


def _tv(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, shape)


def _mk(name, ins, nodes, outs, inits=(), vi=(), chk=True):
    g = h.make_graph(nodes, name, ins, outs, list(inits), value_info=list(vi))
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)], ir_version=10)
    if chk:
        checker.check_model(m, full_check=True)
    return m


def _assert_both_ok(tc, model, expected_outputs):
    before = model.SerializeToString(deterministic=True)
    prog, _ = semantic.import_program(model)
    sp = pipeline._try_extract_static_program(model)
    tc.assertIsNotNone(prog)
    tc.assertIsNotNone(sp)
    tc.assertEqual([(t.name, t.shape, t.dtype) for t in prog.outputs], expected_outputs)
    tc.assertEqual([(t.name, t.shape, t.dtype) for t in sp.outputs], expected_outputs)
    tc.assertEqual(model.SerializeToString(deterministic=True), before)


class CollectiveShapeClosureTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_stale_partial_vi_and_scalar_initializer_resolved(self):
        ins = [_tv("x0", [2, 2]), _tv("x1", [2, 2])]

        # 1. Add(x0, t0) -> m (initially unranked f32) + Identity(m) -> y
        _assert_both_ok(
            self,
            _mk("stale_add_x0_t0", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Add", ["x0", "t0"], ["m"]),
                h.make_node("Identity", ["m"], ["y"]),
            ], [_tv("y", [2, 2]), _tv("t1", [2, 2])]),
            [("y", (2, 2), "float32"), ("t1", (2, 2), "float32")],
        )

        # 2. Identity(t0) -> y declared partial [?, 2] refined to [2, 2]
        _assert_both_ok(
            self,
            _mk("stale_partial_vi", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Identity", ["t0"], ["y"]),
            ], [_tv("y", [None, 2]), _tv("t1", [2, 2])]),
            [("y", (2, 2), "float32"), ("t1", (2, 2), "float32")],
        )

        # 3. Shape(t0) -> s (initially unranked) + Identity(s) -> out
        _assert_both_ok(
            self,
            _mk("stale_shape_t0", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Shape", ["t0"], ["s"]),
                h.make_node("Identity", ["s"], ["out"]),
            ], [_tv("out", [2], T.INT64), _tv("t1", [2, 2])]),
            [("out", (2,), "int64"), ("t1", (2, 2), "float32")],
        )

        # 4. Partial collective value_info [?, 2] refined to [2, 2]
        _assert_both_ok(
            self,
            _mk("partial_collective_vi", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Identity", ["t0"], ["y"]),
            ], [_tv("y", [2, 2]), _tv("t1", [2, 2])], vi=[_tv("t0", [None, 2])]),
            [("y", (2, 2), "float32"), ("t1", (2, 2), "float32")],
        )

        # 5. Scalar initializer c=f32[] 2.0 + Add(t0, c) -> m + Identity(m) -> y
        _assert_both_ok(
            self,
            _mk("scalar_init_add", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Add", ["t0", "c"], ["m"]),
                h.make_node("Identity", ["m"], ["y"]),
            ], [_tv("y", [2, 2]), _tv("t1", [2, 2])], inits=[
                numpy_helper.from_array(np.array(2.0, np.float32), "c"),
            ]),
            [("y", (2, 2), "float32"), ("t1", (2, 2), "float32")],
        )

    def test_computed_shape_data_prop_across_collectives(self):
        ins = [_tv("x0", [2, 2]), _tv("x1", [2, 2])]

        # 1. Shape(x0) -> s, AR, Reshape(t0, s), Reshape(t1, s), AR
        _assert_both_ok(
            self,
            _mk("shape_x0_reshape", ins, [
                h.make_node("Shape", ["x0"], ["s"]),
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Reshape", ["t0", "s"], ["r0"]),
                h.make_node("Reshape", ["t1", "s"], ["r1"]),
                h.make_node("AllReduce", ["r0", "r1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1]),
            ], [_tv("y0", [2, 2]), _tv("y1", [2, 2])]),
            [("y0", (2, 2), "float32"), ("y1", (2, 2), "float32")],
        )

        # 2. AR -> Shape(t0) -> s -> Reshape(t0, s), Reshape(t1, s) -> AR
        _assert_both_ok(
            self,
            _mk("shape_t0_reshape", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Shape", ["t0"], ["s"]),
                h.make_node("Reshape", ["t0", "s"], ["r0"]),
                h.make_node("Reshape", ["t1", "s"], ["r1"]),
                h.make_node("AllReduce", ["r0", "r1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1]),
            ], [_tv("y0", [2, 2]), _tv("y1", [2, 2])]),
            [("y0", (2, 2), "float32"), ("y1", (2, 2), "float32")],
        )

        # 3. AR -> Shape -> Gather/Gather -> Concat -> Reshape -> AR
        _assert_both_ok(
            self,
            _mk("shape_gather_concat_reshape", ins, [
                h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Shape", ["t0"], ["sh"]),
                h.make_node("Gather", ["sh", "i0"], ["d0"], axis=0),
                h.make_node("Gather", ["sh", "i1"], ["d1"], axis=0),
                h.make_node("Concat", ["d0", "d1"], ["s2"], axis=0),
                h.make_node("Reshape", ["t0", "s2"], ["r0"]),
                h.make_node("Reshape", ["t1", "s2"], ["r1"]),
                h.make_node("AllReduce", ["r0", "r1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1]),
            ], [_tv("y0", [2, 2]), _tv("y1", [2, 2])], inits=[
                numpy_helper.from_array(np.array([0], np.int64), "i0"),
                numpy_helper.from_array(np.array([1], np.int64), "i1"),
            ]),
            [("y0", (2, 2), "float32"), ("y1", (2, 2), "float32")],
        )

        # 4. Repeated SSA operands on AR(x0, x0) -> (t0, t1) + Add(x0, t0)
        _assert_both_ok(
            self,
            _mk("repeated_ssa_ar", [_tv("x0", [2, 2])], [
                h.make_node("AllReduce", ["x0", "x0"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                h.make_node("Add", ["x0", "t0"], ["y"]),
            ], [_tv("y", [2, 2]), _tv("t1", [2, 2])]),
            [("y", (2, 2), "float32"), ("t1", (2, 2), "float32")],
        )

    def test_ordinary_contradictions_and_partial_conflicts_refused(self):
        # 1. colcheck55 #4.1: Identity(t0:[2,2]) -> u declared f32[3] in value_info, then AR(u, w)->v, z [3]
        m_ord_contra = _mk("ordinary_contra_3", [_tv("x0", [2, 2]), _tv("x1", [2, 2]), _tv("w", [3])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t0"], ["u"]),
            h.make_node("AllReduce", ["u", "w"], ["v", "z"], domain="org.opentsp", ranks=[0, 1]),
        ], [_tv("v", [3]), _tv("z", [3]), _tv("t1", [2, 2])], vi=[_tv("u", [3])], chk=False)
        with self.assertRaisesRegex(ValueError, "contradicts declared value_info"):
            semantic.import_program(m_ord_contra)
        self.assertIsNone(pipeline._try_extract_static_program(m_ord_contra))

        # 2. Partial collective VI contradicting concrete dim ([?, 3] vs [2, 2])
        m_part_bad = _mk("partial_contra", [_tv("x0", [2, 2]), _tv("x1", [2, 2])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t0"], ["y"]),
        ], [_tv("y", [2, 2]), _tv("t1", [2, 2])], vi=[_tv("t0", [None, 3])])
        with self.assertRaisesRegex(ValueError, "contradicts declared value_info"):
            semantic.import_program(m_part_bad)
        self.assertIsNone(pipeline._try_extract_static_program(m_part_bad))

        # 3. Repeated output where one occurrence is [?, 2] and the other is [2, 3]
        m_rep_bad = _mk("rep_out_contra", [_tv("x0", [2, 2]), _tv("x1", [2, 2])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t0"], ["y"]),
        ], [_tv("y", [None, 2]), _tv("y", [2, 3]), _tv("t1", [2, 2])], chk=False)
        with self.assertRaisesRegex(ValueError, "contradicts declared value_info"):
            semantic.import_program(m_rep_bad)
        self.assertIsNone(pipeline._try_extract_static_program(m_rep_bad))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
