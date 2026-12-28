"""CPU tests for repeated ONNX output type consistency in static extraction/selection."""

import sys
import unittest

import onnx
from onnx import TensorProto as T, helper as h, shape_inference

from tspc import contracts, distribution, pipeline


def _tv(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, shape)


def _mk_model(inputs, nodes, outputs, inits=(), opset=18, ir_version=10):
    return h.make_model(
        h.make_graph(nodes, "g", list(inputs), list(outputs), list(inits)),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=ir_version,
    )


def _select(model, *, input_shapes=None, profile="mini", ranks=1, stages=1):
    cfg = contracts.DeploymentConfig(profile=profile, ranks=ranks, stages=stages)
    return pipeline._select_native_onnx_program(
        model,
        input_shapes=input_shapes,
        config=cfg,
        target=None,
        extents=None,
        state=None,
    )


def _assert_immutable(testcase, model, fn):
    before = model.SerializeToString(deterministic=True)
    result = fn()
    after = model.SerializeToString(deterministic=True)
    testcase.assertEqual(before, after, "caller ONNX ModelProto must not be mutated")
    return result


class RepeatedOutputTypeConsistencyTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])
        self.assertNotIn("torch", sys.modules)

    def test_checker_accepted_conflicts_blocked_before_semantic_program(self):
        cases = [
            (
                "direct_shape",
                _mk_model([_tv("x", [2, 5])], [], [_tv("x", [2, 5]), _tv("x", [3, 5])]),
            ),
            (
                "direct_shape_reversed",
                _mk_model([_tv("x", [2, 5])], [], [_tv("x", [3, 5]), _tv("x", [2, 5])]),
            ),
            (
                "direct_dtype",
                _mk_model([_tv("x", [2])], [], [_tv("x", [2], T.FLOAT), _tv("x", [2], T.FLOAT16)]),
            ),
            (
                "direct_rank",
                _mk_model([_tv("x", [2])], [], [_tv("x", [2]), _tv("x", [2, 1])]),
            ),
            (
                "producer_first_out_shape",
                _mk_model(
                    [_tv("x", [2, 5])],
                    [h.make_node("Abs", ["x"], ["y"])],
                    [_tv("y", [3, 5]), _tv("y", [2, 5])],
                ),
            ),
            (
                "producer_first_out_dtype",
                _mk_model(
                    [_tv("x", [2])],
                    [h.make_node("Abs", ["x"], ["y"])],
                    [_tv("y", [2], T.FLOAT16), _tv("y", [2], T.FLOAT)],
                ),
            ),
            (
                "producer_first_out_rank",
                _mk_model(
                    [_tv("x", [2])],
                    [h.make_node("Abs", ["x"], ["y"])],
                    [_tv("y", [2, 1]), _tv("y", [2])],
                ),
            ),
        ]
        for label, model in cases:
            with self.subTest(case=label):
                onnx.checker.check_model(model, full_check=True)
                inferred = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
                self.assertEqual(len(inferred.graph.output), 2)
                self.assertIsNone(_assert_immutable(self, model, lambda m=model: pipeline._try_extract_static_program(m)))
                self.assertIsNone(_assert_immutable(self, model, lambda m=model: _select(m, profile="mini")))
                self.assertIsNone(_assert_immutable(self, model, lambda m=model: _select(m, profile="ref")))

    def test_value_info_and_kind_conflicts_rejected(self):
        m_vi = _mk_model(
            [_tv("x", [2, 5])],
            [h.make_node("Abs", ["x"], ["y"])],
            [_tv("y", [2, 5]), _tv("y", [2, 5])],
        )
        m_vi.graph.value_info.append(_tv("y", [3, 5]))
        self.assertIsNone(_assert_immutable(self, m_vi, lambda: pipeline._try_extract_static_program(m_vi)))

        seq_x = h.make_tensor_sequence_value_info("x", T.FLOAT, [2])
        m_kind = _mk_model([_tv("x", [2])], [], [_tv("x", [2]), seq_x])
        self.assertIsNone(_assert_immutable(self, m_kind, lambda: pipeline._try_extract_static_program(m_kind)))

    def test_anonymous_partial_reversed_and_dynamic_producer_defer(self):
        cases = [
            ("abs_2d_two_unk", _mk_model([_tv("x", [2, 3])], [h.make_node("Abs", ["x"], ["y"])], [_tv("y", [None, None]), _tv("y", [None, None])])),
            ("direct_unk_then_known", _mk_model([_tv("x", [2])], [], [_tv("x", [None]), _tv("x", [2])])),
            ("direct_known_then_unk", _mk_model([_tv("x", [2])], [], [_tv("x", [2]), _tv("x", [None])])),
            ("partial_abs_3x5", _mk_model([_tv("x", [3, 5])], [h.make_node("Abs", ["x"], ["y"])], [_tv("y", [None, 5]), _tv("y", [3, None])])),
            ("partial_direct_3x5", _mk_model([_tv("x", [3, 5])], [], [_tv("x", [None, 5]), _tv("x", [3, None])])),
            ("producer_unk_second_narrows", _mk_model([_tv("x", [None, 5])], [h.make_node("Abs", ["x"], ["y"])], [_tv("y", [None, 5]), _tv("y", [3, 5])])),
            ("producer_unk_first_narrows", _mk_model([_tv("x", [None, 5])], [h.make_node("Abs", ["x"], ["y"])], [_tv("y", [3, 5]), _tv("y", [None, 5])])),
            ("direct_dyn_second_narrows", _mk_model([_tv("x", [None, 5])], [], [_tv("x", [None, 5]), _tv("x", [3, 5])])),
            ("direct_dyn_first_narrows", _mk_model([_tv("x", [None, 5])], [], [_tv("x", [3, 5]), _tv("x", [None, 5])])),
        ]
        for label, model in cases:
            with self.subTest(case=label):
                onnx.checker.check_model(model, full_check=True)
                self.assertIsNone(_assert_immutable(self, model, lambda m=model: pipeline._try_extract_static_program(m)))
                self.assertIsNone(_assert_immutable(self, model, lambda m=model: _select(m)))

    def test_true_zero_dim_vs_wildcard_and_conflict(self):
        # Valid static repeated zero-extent output works on both mini and ref.
        m_zero_static = _mk_model(
            [_tv("x", [0, 5])],
            [h.make_node("Abs", ["x"], ["y"])],
            [_tv("y", [0, 5]), _tv("y", [0, 5])],
        )
        onnx.checker.check_model(m_zero_static, full_check=True)
        for profile in ("mini", "ref"):
            prog = _assert_immutable(self, m_zero_static, lambda p=profile: _select(m_zero_static, profile=p))
            self.assertIsNotNone(prog)
            self.assertEqual([(o.name, o.shape, o.dtype) for o in prog.outputs], [("y", (0, 5), "float32"), ("y", (0, 5), "float32")])

        # Zero-extent vs wildcard defers safely.
        m_zero_unk = _mk_model(
            [_tv("x", [0, 5])],
            [h.make_node("Abs", ["x"], ["y"])],
            [_tv("y", [None, 5]), _tv("y", [0, None])],
        )
        onnx.checker.check_model(m_zero_unk, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_zero_unk))

        # True zero dimension vs nonzero dimension MUST be rejected (not treated as wildcard!).
        for outs in ([_tv("x", [0, 5]), _tv("x", [3, 5])], [_tv("x", [3, 5]), _tv("x", [0, 5])]):
            m_zero_conflict = _mk_model([_tv("x", [0, 5])], [], outs)
            onnx.checker.check_model(m_zero_conflict, full_check=True)
            self.assertIsNone(pipeline._try_extract_static_program(m_zero_conflict))

        c_zero = h.make_tensor("c", T.FLOAT, [0, 5], [])
        m_init_zero_conflict = _mk_model([_tv("x", [1])], [], [_tv("c", [None, 5]), _tv("c", [3, 5])], inits=[c_zero])
        self.assertIsNone(pipeline._try_extract_static_program(m_init_zero_conflict))

    def test_cast_repeated_outputs_consistent_and_conflicting(self):
        m_cast_bad = _mk_model(
            [_tv("x", [2], T.FLOAT)],
            [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT16)],
            [_tv("y", [2], T.FLOAT), _tv("y", [2], T.FLOAT16)],
        )
        onnx.checker.check_model(m_cast_bad, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_cast_bad))

        # First output wrong dtype, second output UNDEFINED (caught post-inference!).
        m_cast_undef = _mk_model(
            [_tv("x", [2], T.FLOAT)],
            [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT16)],
            [_tv("y", [2], T.FLOAT), _tv("y", [2], T.UNDEFINED)],
        )
        self.assertIsNone(pipeline._try_extract_static_program(m_cast_undef))

        m_cast_ok = _mk_model(
            [_tv("x", [2], T.FLOAT)],
            [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT16)],
            [_tv("y", [2], T.FLOAT16), _tv("y", [2], T.FLOAT16)],
        )
        onnx.checker.check_model(m_cast_ok, full_check=True)
        prog = _assert_immutable(self, m_cast_ok, lambda: pipeline._try_extract_static_program(m_cast_ok))
        self.assertIsNotNone(prog)
        self.assertEqual([(o.name, o.shape, o.dtype) for o in prog.outputs], [("y", (2,), "float16"), ("y", (2,), "float16")])

    def test_direct_inputs_initializers_and_constant_node_checks(self):
        m_in_ok = _mk_model([_tv("x", [2])], [], [_tv("x", [2]), _tv("x", [2])])
        onnx.checker.check_model(m_in_ok, full_check=True)
        prog_in = pipeline._try_extract_static_program(m_in_ok)
        self.assertIsNotNone(prog_in)
        self.assertEqual([(o.name, o.shape, o.dtype) for o in prog_in.outputs], [("x", (2,), "float32"), ("x", (2,), "float32")])

        c_init = h.make_tensor("c", T.FLOAT, [2], [1.5, -2.5])
        m_init_ok = _mk_model([_tv("x", [2])], [], [_tv("c", [2]), _tv("c", [2])], inits=[c_init])
        onnx.checker.check_model(m_init_ok, full_check=True)
        prog_init = pipeline._try_extract_static_program(m_init_ok)
        self.assertIsNotNone(prog_init)
        self.assertEqual([(o.name, o.shape, o.dtype) for o in prog_init.outputs], [("c", (2,), "float32"), ("c", (2,), "float32")])

        m_init_bad_shape = _mk_model([_tv("x", [2])], [], [_tv("c", [2]), _tv("c", [3])], inits=[c_init])
        self.assertIsNone(pipeline._try_extract_static_program(m_init_bad_shape))
        m_init_bad_dtype = _mk_model([_tv("x", [2])], [], [_tv("c", [2], T.FLOAT), _tv("c", [2], T.INT32)], inits=[c_init])
        self.assertIsNone(pipeline._try_extract_static_program(m_init_bad_dtype))
        m_init_unk = _mk_model([_tv("x", [2])], [], [_tv("c", [None]), _tv("c", [2])], inits=[c_init])
        onnx.checker.check_model(m_init_unk, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_init_unk))

        const_t = h.make_tensor("val", T.FLOAT, [2], [1.0, 2.0])
        m_const_bad = _mk_model(
            [_tv("x", [2])],
            [h.make_node("Constant", [], ["k"], value=const_t)],
            [_tv("k", [3]), _tv("k", [2])],
        )
        self.assertIsNone(pipeline._try_extract_static_program(m_const_bad))

        m_const_single_bad = _mk_model(
            [_tv("x", [2])],
            [h.make_node("Constant", [], ["k"], value=const_t)],
            [_tv("k", [3])],
        )
        self.assertIsNone(pipeline._try_extract_static_program(m_const_single_bad))

    def test_bound_symbols_preserve_equalities_and_reject_conflicts(self):
        # Single bound symbol N=3 with peer M narrowed by infer_shapes succeeds consistently.
        m_bind_ok = _mk_model(
            [_tv("x", ["N", 5])],
            [h.make_node("Abs", ["x"], ["y"])],
            [_tv("y", ["N", 5]), _tv("y", ["M", 5])],
        )
        onnx.checker.check_model(m_bind_ok, full_check=True)
        prog = _assert_immutable(
            self,
            m_bind_ok,
            lambda: pipeline._try_extract_static_program(m_bind_ok, input_shapes={"x": [3, 5]}),
        )
        self.assertIsNotNone(prog)
        self.assertEqual([(o.name, o.shape, o.dtype) for o in prog.outputs], [("y", (3, 5), "float32"), ("y", (3, 5), "float32")])

        # Unbound two symbols defer.
        self.assertIsNone(pipeline._try_extract_static_program(m_bind_ok))

        # Bound symbol conflict across distinct inputs: N=3 vs M=4 MUST be rejected.
        m_bind_conflict = _mk_model(
            [_tv("x", ["N", 5]), _tv("z", ["M", 5])],
            [h.make_node("Abs", ["x"], ["y"])],
            [_tv("y", ["N", 5]), _tv("y", ["M", 5])],
        )
        self.assertIsNone(
            _assert_immutable(
                self,
                m_bind_conflict,
                lambda: pipeline._try_extract_static_program(
                    m_bind_conflict, input_shapes={"x": [3, 5], "z": [4, 5]}
                ),
            )
        )

        # Matching bound symbols N=3, M=3 succeed cleanly.
        prog_eq = _assert_immutable(
            self,
            m_bind_conflict,
            lambda: pipeline._try_extract_static_program(
                m_bind_conflict, input_shapes={"x": [3, 5], "z": [3, 5]}
            ),
        )
        self.assertIsNotNone(prog_eq)
        self.assertEqual([(o.name, o.shape, o.dtype) for o in prog_eq.outputs], [("y", (3, 5), "float32"), ("y", (3, 5), "float32")])

    def test_dependent_add_sub_repeated_outputs_mini_ref_and_conflicts(self):
        x = _tv("x", [2, 3])
        z = _tv("z", [2, 3])
        nodes = [
            h.make_node("Add", ["x", "x"], ["a"]),
            h.make_node("Sub", ["a", "z"], ["b"]),
        ]
        for out_spec in ([_tv("a", [2, 3]), _tv("b", [2, 3]), _tv("a", [2, 3])], [_tv("a", [2, 3]), _tv("b", [2, 3]), _tv("b", [2, 3])]):
            m = _mk_model([x, z], nodes, out_spec)
            onnx.checker.check_model(m, full_check=True)
            for profile in ("mini", "ref"):
                for ranks, stages in ((1, 1), (2, 2)):
                    cfg = contracts.DeploymentConfig(profile=profile, ranks=ranks, stages=stages)
                    prog = _assert_immutable(self, m, lambda m=m, p=profile, r=ranks, s=stages: _select(m, profile=p, ranks=r, stages=s))
                    self.assertIsNotNone(prog)
                    expected = [(v.name, (2, 3), "float32") for v in out_spec]
                    self.assertEqual([(o.name, o.shape, o.dtype) for o in prog.outputs], expected)
                    plan = distribution.partition(prog, cfg)
                    distribution.verify_plan(prog, cfg, plan)

        # Checker-accepted conflict on earlier `a` occurrence MUST be rejected.
        m_aba_bad = _mk_model(
            [x, z],
            nodes,
            [_tv("a", [3, 3]), _tv("b", [2, 3]), _tv("a", [2, 3])],
        )
        onnx.checker.check_model(m_aba_bad, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_aba_bad))
        self.assertIsNone(_select(m_aba_bad, profile="mini"))
        self.assertIsNone(_select(m_aba_bad, profile="ref"))

        m_abb_bad = _mk_model(
            [x, z],
            nodes,
            [_tv("a", [2, 3]), _tv("b", [2, 3], T.FLOAT16), _tv("b", [2, 3], T.FLOAT)],
        )
        onnx.checker.check_model(m_abb_bad, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_abb_bad))

    def test_opaque_if_and_container_repeats_defer_cleanly(self):
        # Opaque `If` subgraph defers to native C++ compiler.
        then_g = h.make_graph([h.make_node("Abs", ["x"], ["t"])], "then", [], [_tv("t", [2])])
        else_g = h.make_graph([h.make_node("Neg", ["x"], ["e"])], "else", [], [_tv("e", [2])])
        m_if = _mk_model(
            [_tv("c", [], T.BOOL), _tv("x", [2])],
            [h.make_node("If", ["c"], ["y"], then_branch=then_g, else_branch=else_g)],
            [_tv("y", [2]), _tv("y", [2])],
        )
        onnx.checker.check_model(m_if, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_if))

        # Sequence and Optional repeated outputs defer cleanly.
        seq_unk = h.make_tensor_sequence_value_info("sq", T.FLOAT, [None])
        seq_2 = h.make_tensor_sequence_value_info("sq", T.FLOAT, [2])
        m_seq = _mk_model([_tv("x", [2])], [h.make_node("SequenceConstruct", ["x"], ["sq"])], [seq_unk, seq_2])
        onnx.checker.check_model(m_seq, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_seq))

        opt_unk = h.make_value_info("op", h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, [None])))
        opt_2 = h.make_value_info("op", h.make_optional_type_proto(h.make_tensor_type_proto(T.FLOAT, [2])))
        m_opt = _mk_model([_tv("x", [2])], [h.make_node("Optional", ["x"], ["op"])], [opt_unk, opt_2])
        onnx.checker.check_model(m_opt, full_check=True)
        self.assertIsNone(pipeline._try_extract_static_program(m_opt))

    def test_state_options_from_returnstate46_preserved(self):
        cfg_onnx = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_1_1"), ("z", "output_3"))
        )
        self.assertEqual(
            pipeline._onnx_state_options(cfg_onnx, ["x", "z"], ["x", "x", "output_1", "x"]),
            ["--state=0:1", "--state=1:3"],
        )
        cfg_hlo = contracts.DeploymentConfig(
            profile="mini", policy="device-resident", state=(("x", "output_0"),)
        )
        self.assertEqual(pipeline._state_options(cfg_hlo, ["x"], ["output_0", "output_0"]), ["--state=0:0"])


if __name__ == "__main__":
    unittest.main()
