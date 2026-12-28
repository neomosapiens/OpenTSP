"""Targeted CPU tests for arbitrary-depth alternating collective + standard-op inference (no round cap)."""
import sys
import time
import unittest

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper

from tspc import contracts, distribution, pipeline, semantic


def _tv(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, shape)


def _alternating_model(waves, kind="id", width=16, *, shape_override=None, repeat_last=False):
    sh = list(shape_override) if shape_override is not None else [width]
    ins = [_tv("x0", sh), _tv("x1", sh)]
    nodes = []
    c0, c1 = "x0", "x1"
    for w in range(waves):
        t0, t1 = f"ar_{w}_0", f"ar_{w}_1"
        nodes.append(h.make_node("AllReduce", [c0, c1], [t0, t1], domain="org.opentsp", ranks=[0, 1]))
        n0, n1 = f"op_{w}_0", f"op_{w}_1"
        if kind == "id":
            nodes.append(h.make_node("Identity", [t0], [n0]))
            nodes.append(h.make_node("Identity", [t1], [n1]))
        elif kind == "add":
            nodes.append(h.make_node("Add", [t0, "x0"], [n0]))
            nodes.append(h.make_node("Add", [t1, "x1"], [n1]))
        else:
            op_k = ("Identity", "Relu", "Neg", "Abs")[w % 4]
            if w % 5 == 0:
                nodes.append(h.make_node("Add", [t0, "x0"], [n0]))
                nodes.append(h.make_node("Add", [t1, "x1"], [n1]))
            else:
                nodes.append(h.make_node(op_k, [t0], [n0]))
                nodes.append(h.make_node(op_k, [t1], [n1]))
        c0, c1 = n0, n1
    outs = [_tv(c0, sh), _tv(c1, sh)]
    if repeat_last:
        outs.append(_tv(c0, sh))
    g = h.make_graph(nodes, f"alt_{kind}_{waves}", ins, outs)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)], ir_version=10)
    checker.check_model(m, full_check=True)
    return m


class CollectiveChainDepthTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_deep_alternating_chains_no_ceiling_mini_and_ref(self):
        for waves, kind, profile, width in (
            (9, "id", "mini", 16),
            (17, "add", "mini", 16),
            (17, "add", "ref", 320),
            (64, "mixed", "mini", 16),
            (72, "mixed", "mini", 16),
        ):
            with self.subTest(waves=waves, kind=kind, profile=profile, width=width):
                m = _alternating_model(waves, kind, width)
                before = m.SerializeToString(deterministic=True)
                t0 = time.monotonic()
                prog, _ = semantic.import_program(m)
                sp = pipeline._try_extract_static_program(m)
                dt = time.monotonic() - t0
                self.assertIsNotNone(prog)
                self.assertIsNotNone(sp)
                self.assertEqual(m.SerializeToString(deterministic=True), before)
                self.assertEqual([(t.shape, t.dtype) for t in sp.outputs], [((width,), "float32"), ((width,), "float32")])
                self.assertLess(dt, 5.0)
                if waves <= 17:
                    cfg = contracts.DeploymentConfig(profile=profile, ranks=2, stages=1)
                    pl = distribution.partition(sp, cfg)
                    distribution.verify_plan(sp, cfg, pl)

    def test_data_prop_reshape_zero_extent_and_repeated_outputs_in_deep_chain(self):
        # 1. Constant shape data_prop across collective -> Reshape -> collective -> Identity
        shape_t = numpy_helper.from_array(np.array([2, 8], dtype=np.int64), name="new_sh")
        m_dp = h.make_model(
            h.make_graph(
                [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Constant", [], ["c_sh"], value=shape_t),
                    h.make_node("Reshape", ["t0", "c_sh"], ["r0"]),
                    h.make_node("Reshape", ["t1", "c_sh"], ["r1"]),
                    h.make_node("AllReduce", ["r0", "r1"], ["u0", "u1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["u0"], ["y0"]),
                    h.make_node("Identity", ["u1"], ["y1"]),
                ],
                "dp_ar_reshape",
                [_tv("x0", [16]), _tv("x1", [16])],
                [_tv("y0", [2, 8]), _tv("y1", [2, 8])],
            ),
            opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        checker.check_model(m_dp, full_check=True)
        prog_dp, _ = semantic.import_program(m_dp)
        sp_dp = pipeline._try_extract_static_program(m_dp)
        self.assertEqual([(t.shape, t.dtype) for t in prog_dp.outputs], [((2, 8), "float32"), ((2, 8), "float32")])
        self.assertEqual([(t.shape, t.dtype) for t in sp_dp.outputs], [((2, 8), "float32"), ((2, 8), "float32")])

        # 2. Zero-extent 12-wave chain + repeated output preserved raw
        m_zero = _alternating_model(12, "id", shape_override=[0, 16], repeat_last=True)
        sp_zero = pipeline._try_extract_static_program(m_zero)
        self.assertIsNotNone(sp_zero)
        self.assertEqual([t.shape for t in sp_zero.outputs], [(0, 16), (0, 16), (0, 16)])
        self.assertEqual(
            pipeline._project_onnx_output_names([t.name for t in sp_zero.outputs]),
            ["op_11_0", "op_11_1", "output_2"],
        )

    def test_deep_chain_negative_controls_remain_rejected(self):
        # 1. Contradicting value_info deep inside chain (wave 10 declared f16 while inputs f32)
        m_bad_deep = _alternating_model(12, "id", 16)
        m_bad_deep.graph.value_info.append(_tv("ar_10_0", [16], T.FLOAT16))
        with self.assertRaisesRegex(ValueError, "contradicts declared value_info"):
            semantic.import_program(m_bad_deep)
        self.assertIsNone(pipeline._try_extract_static_program(m_bad_deep))

        # 2. An illegal 1-input AllReduce(ranks=[0,1]) + Identity remains rejected
        m_ill = h.make_model(
            h.make_graph(
                [
                    h.make_node("AllReduce", ["x"], ["t"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["t"], ["y"]),
                ],
                "dgraph51_illegal_arity1",
                [_tv("x", [16])],
                [_tv("y", [16])],
            ),
            opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
            ir_version=10,
        )
        checker.check_model(m_ill, full_check=True)
        with self.assertRaises(contracts.CompilationError):
            semantic.import_program(m_ill)
        self.assertIsNone(pipeline._try_extract_static_program(m_ill))

        # 3. Dynamic shape deep chain stays deferred/rejected
        m_dyn = _alternating_model(10, "id", shape_override=["N", 16])
        with self.assertRaises(contracts.CompilationError):
            semantic.import_program(m_dyn)
        self.assertIsNone(pipeline._try_extract_static_program(m_dyn))
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
