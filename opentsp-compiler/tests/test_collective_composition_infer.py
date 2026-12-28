"""Targeted CPU tests for legal `org.opentsp` collective composition shape/type propagation."""
import sys
import unittest

from onnx import TensorProto as T, checker, helper as h, shape_inference

from tspc import contracts, distribution, pipeline, semantic


def _tv(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, shape)


def _mk(name, ins, nodes, outs, *, value_info=(), check=True):
    g = h.make_graph(list(nodes), name, list(ins), list(outs), value_info=list(value_info))
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)], ir_version=10)
    if check:
        checker.check_model(m, full_check=True)
    return m


def _check_all(tc, model, cfg=None, *, expect_static=True, expect_sem=True, expect_gplace=True):
    before = model.SerializeToString(deterministic=True)
    if expect_sem:
        prog, _ = semantic.import_program(model)
        tc.assertIsNotNone(prog)
    else:
        with tc.assertRaises((contracts.CompilationError, ValueError, shape_inference.InferenceError)):
            semantic.import_program(model)
    sp = pipeline._try_extract_static_program(model)
    if expect_static:
        tc.assertIsNotNone(sp)
        if cfg is not None:
            sel = pipeline._select_native_onnx_program(
                model, input_shapes=None, config=cfg, target=pipeline._target(cfg), extents=[], state=[]
            )
            tc.assertIsNotNone(sel)
            if expect_gplace:
                pl = distribution.partition(sp, cfg)
                distribution.verify_plan(sp, cfg, pl)
            else:
                with tc.assertRaises(contracts.CompilationError):
                    distribution.partition(sp, cfg)
    else:
        tc.assertIsNone(sp)
    # Caller ModelProto must never be mutated.
    tc.assertEqual(model.SerializeToString(deterministic=True), before)
    return sp


class CollectiveCompositionInferTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_legal_allreduce_variants_16_and_320_mini_and_ref(self):
        for profile, width in (("mini", 16), ("ref", 320)):
            cfg = contracts.DeploymentConfig(profile=profile, ranks=2, stages=1)
            with self.subTest(profile=profile, width=width):
                ins = [_tv("x0", [width]), _tv("x1", [width])]
                outs = [_tv("y0", [width]), _tv("y1", [width])]

                # orig
                _check_all(self, _mk("ar_orig", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1]),
                ], outs), cfg)

                # rename
                _check_all(self, _mk("ar_ren", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["y0", "y1"], name="ar_renamed", domain="org.opentsp", ranks=[0, 1]),
                ], outs), cfg)

                # identity view after AllReduce
                sp_id = _check_all(self, _mk("ar_id", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["t0"], ["y0"]),
                    h.make_node("Identity", ["t1"], ["y1"]),
                ], outs), cfg)
                self.assertEqual([(t.name, t.shape, t.dtype) for t in sp_id.outputs],
                                 [("y0", (width,), "float32"), ("y1", (width,), "float32")])

                # post-reduce residual Add
                _check_all(self, _mk("ar_add", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Add", ["t0", "x0"], ["y0"]),
                    h.make_node("Add", ["t1", "x1"], ["y1"]),
                ], outs), cfg)

                # chained collectives: AllReduce -> Add -> AllReduce -> Identity
                _check_all(self, _mk("ar_chain_mid", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Add", ["t0", "x0"], ["m0"]),
                    h.make_node("Add", ["t1", "x1"], ["m1"]),
                    h.make_node("AllReduce", ["m0", "m1"], ["u0", "u1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["u0"], ["y0"]),
                    h.make_node("Identity", ["u1"], ["y1"]),
                ], outs), cfg)

                # repeated public output [y0, y1, y0] preserved raw
                sp_rep = _check_all(self, _mk("ar_rep", ins, [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["t0"], ["y0"]),
                    h.make_node("Identity", ["t1"], ["y1"]),
                ], [_tv("y0", [width]), _tv("y1", [width]), _tv("y0", [width])]), cfg)
                self.assertEqual([t.name for t in sp_rep.outputs], ["y0", "y1", "y0"])
                self.assertEqual(
                    pipeline._project_onnx_output_names([t.name for t in sp_rep.outputs]),
                    ["y0", "y1", "output_2"],
                )

    def test_reduce_scatter_all_gather_all_to_all_and_zero_extents(self):
        cfg = contracts.DeploymentConfig(profile="mini", ranks=2, stages=1)

        # ReduceScatter(counts=[1, 0]) -> AllGather(counts=[1, 0])
        _check_all(self, _mk("rs_ag", [_tv("x0", [16]), _tv("x1", [16])], [
            h.make_node("ReduceScatter", ["x0", "x1"], ["r0"], domain="org.opentsp", ranks=[0, 1], counts=[1, 0]),
            h.make_node("AllGather", ["r0"], ["y0", "y1"], domain="org.opentsp", ranks=[0, 1], counts=[1, 0]),
        ], [_tv("y0", [16]), _tv("y1", [16])]), cfg)

        # AllToAll explicit counts=[0, 1, 1, 0] with distinct types f32/f16 swapped across ranks
        sp_a2a = _check_all(self, _mk("a2a_mix", [_tv("a", [16], T.FLOAT), _tv("b", [16], T.FLOAT16)], [
            h.make_node("AllToAll", ["a", "b"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1], counts=[0, 1, 1, 0]),
            h.make_node("Identity", ["t0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", [16], T.FLOAT16), _tv("y1", [16], T.FLOAT)]), cfg)
        self.assertEqual([(t.dtype, t.shape) for t in sp_a2a.outputs], [("float16", (16,)), ("float32", (16,))])

        # Uniform AllToAll on 2 ranks (4 vectors) + Identity
        _check_all(self, _mk("a2a_unif", [_tv(f"x{i}", [16], T.INT8) for i in range(4)], [
            h.make_node("AllToAll", [f"x{i}" for i in range(4)], [f"t{i}" for i in range(4)], domain="org.opentsp", ranks=[0, 1]),
            *[h.make_node("Identity", [f"t{i}"], [f"y{i}"]) for i in range(4)],
        ], [_tv(f"y{i}", [16], T.INT8) for i in range(4)]), cfg)

        # Zero-extent static AllReduce [0, 16] + Identity
        _check_all(self, _mk("ar_zero", [_tv("x0", [0, 16]), _tv("x1", [0, 16])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", [0, 16]), _tv("y1", [0, 16])]), cfg)

    def test_invalid_collectives_contradictions_and_dynamic_not_widened(self):
        # 1. Illegal arity AllReduce(x) -> (t) -> Identity(y) with ranks=[0, 1] stays rejected!
        m_bad_arity = _mk("bad_arity", [_tv("x", [16])], [
            h.make_node("AllReduce", ["x"], ["t"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t"], ["y"]),
        ], [_tv("y", [16])])
        _check_all(self, m_bad_arity, expect_static=False, expect_sem=False)

        # 2. Disallowed dtype on AllReduce (f64 / i8) stays rejected!
        for dt in (T.DOUBLE, T.INT8):
            with self.subTest(bad_dtype=dt):
                m_bad_dt = _mk("bad_dt", [_tv("x0", [16], dt), _tv("x1", [16], dt)], [
                    h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
                    h.make_node("Identity", ["t0"], ["y0"]),
                    h.make_node("Identity", ["t1"], ["y1"]),
                ], [_tv("y0", [16], dt), _tv("y1", [16], dt)])
                _check_all(self, m_bad_dt, expect_static=False, expect_sem=False)

        # 3. Duplicate ranks [0, 0] stays rejected!
        m_dup_r = _mk("dup_ranks", [_tv("x0", [16]), _tv("x1", [16])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 0]),
            h.make_node("Identity", ["t0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", [16]), _tv("y1", [16])])
        _check_all(self, m_dup_r, expect_static=False, expect_sem=False)

        # 4. Dynamic shape ["N", 16] stays rejected/deferred!
        m_dyn = _mk("dyn_ar", [_tv("x0", ["N", 16]), _tv("x1", ["N", 16])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Identity", ["t0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", ["N", 16]), _tv("y1", ["N", 16])])
        _check_all(self, m_dyn, expect_static=False, expect_sem=False)

        # 5. Contradicting explicit value_info (t0 declared f16 while inputs f32) NOT overwritten!
        m_contra = _mk("contra_vi", [_tv("x0", [16], T.FLOAT), _tv("x1", [16], T.FLOAT)], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1]),
            h.make_node("Add", ["t0", "x0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", [16], T.FLOAT), _tv("y1", [16], T.FLOAT)], value_info=[_tv("t0", [16], T.FLOAT16)], check=False)
        _check_all(self, m_contra, expect_static=False, expect_sem=False)

        # 6. Unknown attr on collective stays rejected!
        m_bad_attr = _mk("bad_attr", [_tv("x0", [16]), _tv("x1", [16])], [
            h.make_node("AllReduce", ["x0", "x1"], ["t0", "t1"], domain="org.opentsp", ranks=[0, 1], bogus=1),
            h.make_node("Identity", ["t0"], ["y0"]),
            h.make_node("Identity", ["t1"], ["y1"]),
        ], [_tv("y0", [16]), _tv("y1", [16])])
        _check_all(self, m_bad_attr, expect_static=False, expect_sem=False)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
