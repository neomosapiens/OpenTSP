"""Offline CPU regression tests for collective default counts and vector inference in tspc.distribution.

Mirrors compiler/lib/Source/Collective.cpp:154-175 and tspc/_collective_proof.py:249-277
through reachable pipeline._select_native_onnx_program -> partition/candidates/verify_plan.
"""
from pathlib import Path
import sys
import unittest

import onnx
from onnx import TensorProto as T, helper as h

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc.contracts import CompilationError, DeploymentConfig, Operation, SemanticProgram, Tensor  # noqa: E402
from tspc.distribution import candidates, partition, verify_plan  # noqa: E402
from tspc.pipeline import _select_native_onnx_program  # noqa: E402

N = h.make_node


def _vi(name, shape, dt=T.FLOAT):
    return h.make_tensor_value_info(name, dt, list(shape))


def _with_identities(coll_node, in_specs, out_specs):
    nodes = [coll_node]
    vis, outs = [], []
    for i, (nm, sh, dt) in enumerate(out_specs):
        onm = f"y{i}"
        nodes.append(N("Identity", [nm], [onm]))
        vis.append(_vi(nm, sh, dt))
        outs.append(_vi(onm, sh, dt))
    m = h.make_model(
        h.make_graph(nodes, "dist_defaults", [_vi(*s) for s in in_specs], outs, value_info=vis),
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class DistributionCollectiveDefaultsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def _assert_legal_both_profiles(self, model, exp_in, exp_out):
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                cfg = DeploymentConfig(profile=profile, ranks=2, stages=1)
                prog = _select_native_onnx_program(
                    model, input_shapes=None, config=cfg, target=None, extents={}, state={}
                )
                self.assertIsNotNone(prog)
                plan = partition(prog, cfg)
                verify_plan(prog, cfg, plan)
                self.assertEqual(plan.operand_ranks[0], exp_in)
                self.assertEqual(plan.result_ranks[0], exp_out)
                cands = list(candidates(prog, cfg))
                self.assertGreaterEqual(len(cands), 1)
                for cand, _ in cands:
                    verify_plan(prog, cfg, cand)

    def test_all_gather_and_reduce_scatter_default_counts_and_remainder_order(self):
        # AllGather(x0) -> (a, b): omitted vectors & counts -> vectors=1, counts=(1, 0)
        m_ag1 = _with_identities(
            N("AllGather", ["x0"], ["a", "b"], domain="org.opentsp", ranks=[0, 1]),
            [("x0", [2, 2], T.FLOAT)],
            [("a", [2, 2], T.FLOAT), ("b", [2, 2], T.FLOAT)],
        )
        self._assert_legal_both_profiles(m_ag1, (0,), (0, 1))

        # ReduceScatter(x0, x1) -> (a,): omitted vectors & counts -> vectors=1, counts=(1, 0)
        m_rs1 = _with_identities(
            N("ReduceScatter", ["x0", "x1"], ["a"], domain="org.opentsp", ranks=[0, 1]),
            [("x0", [2, 2], T.FLOAT), ("x1", [2, 2], T.FLOAT)],
            [("a", [2, 2], T.FLOAT)],
        )
        self._assert_legal_both_profiles(m_rs1, (0, 1), (0,))

        # AllGather(x0, x1, x2) -> 6 outputs: omitted vectors & counts -> vectors=3, counts=(2, 1)
        m_ag3 = _with_identities(
            N("AllGather", [f"x{i}" for i in range(3)], [f"t{i}" for i in range(6)],
              domain="org.opentsp", ranks=[0, 1]),
            [(f"x{i}", [2, 2], T.FLOAT) for i in range(3)],
            [(f"t{i}", [2, 2], T.FLOAT) for i in range(6)],
        )
        self._assert_legal_both_profiles(m_ag3, (0, 0, 1), (0, 0, 0, 1, 1, 1))

        # ReduceScatter(x0..x5) -> 3 outputs: omitted vectors & counts -> vectors=3, counts=(2, 1)
        m_rs3 = _with_identities(
            N("ReduceScatter", [f"x{i}" for i in range(6)], [f"t{i}" for i in range(3)],
              domain="org.opentsp", ranks=[0, 1]),
            [(f"x{i}", [2, 2], T.FLOAT) for i in range(6)],
            [(f"t{i}", [2, 2], T.FLOAT) for i in range(3)],
        )
        self._assert_legal_both_profiles(m_rs3, (0, 0, 0, 1, 1, 1), (0, 0, 1))

    def test_inferred_vectors_for_all_gather_mixed_all_reduce_and_uniform_all_to_all(self):
        # AllGather with explicit counts=[1, 1], omitted vectors -> vectors=2
        m_ag2 = _with_identities(
            N("AllGather", ["x0", "x1"], ["a", "b", "c", "d"],
              domain="org.opentsp", ranks=[0, 1], counts=[1, 1]),
            [("x0", [2, 2], T.FLOAT), ("x1", [2, 2], T.FLOAT)],
            [(c, [2, 2], T.FLOAT) for c in ("a", "b", "c", "d")],
        )
        self._assert_legal_both_profiles(m_ag2, (0, 1), (0, 0, 1, 1))

        # Mixed-type AllReduce(x0:f32, p:f16, x1:f32, q:f16), omitted vectors -> vectors=2
        m_ar2 = _with_identities(
            N("AllReduce", ["x0", "p", "x1", "q"], ["t0", "t1", "t2", "t3"],
              domain="org.opentsp", ranks=[0, 1]),
            [("x0", [2, 2], T.FLOAT), ("p", [1], T.FLOAT16), ("x1", [2, 2], T.FLOAT), ("q", [1], T.FLOAT16)],
            [("t0", [2, 2], T.FLOAT), ("t1", [1], T.FLOAT16), ("t2", [2, 2], T.FLOAT), ("t3", [1], T.FLOAT16)],
        )
        self._assert_legal_both_profiles(m_ar2, (0, 0, 1, 1), (0, 0, 1, 1))

        # Uniform 2-rank AllToAll with 8 inputs, omitted vectors & counts -> vectors=2
        m_a2a2 = _with_identities(
            N("AllToAll", [f"x{i}" for i in range(8)], [f"t{i}" for i in range(8)],
              domain="org.opentsp", ranks=[0, 1]),
            [(f"x{i}", [2, 2], T.FLOAT) for i in range(8)],
            [(f"t{i}", [2, 2], T.FLOAT) for i in range(8)],
        )
        self._assert_legal_both_profiles(
            m_a2a2, (0, 0, 0, 0, 1, 1, 1, 1), (0, 0, 0, 0, 1, 1, 1, 1)
        )

    def test_explicit_asymmetric_and_zero_counts(self):
        # Asymmetric AllGather counts=[0, 2]
        m_ag02 = _with_identities(
            N("AllGather", ["x0", "x1"], ["t0", "t1", "t2", "t3"],
              domain="org.opentsp", ranks=[0, 1], counts=[0, 2]),
            [("x0", [2, 2], T.FLOAT), ("x1", [2, 2], T.FLOAT)],
            [(f"t{i}", [2, 2], T.FLOAT) for i in range(4)],
        )
        self._assert_legal_both_profiles(m_ag02, (1, 1), (0, 0, 1, 1))

        # Asymmetric ReduceScatter counts=[2, 0]
        m_rs20 = _with_identities(
            N("ReduceScatter", [f"x{i}" for i in range(4)], ["t0", "t1"],
              domain="org.opentsp", ranks=[0, 1], counts=[2, 0]),
            [(f"x{i}", [2, 2], T.FLOAT) for i in range(4)],
            [("t0", [2, 2], T.FLOAT), ("t1", [2, 2], T.FLOAT)],
        )
        self._assert_legal_both_profiles(m_rs20, (0, 0, 1, 1), (0, 0))

        # Asymmetric mixed-dtype AllToAll counts=[0, 2, 1, 0]
        m_a2a = _with_identities(
            N("AllToAll", ["x0", "x1", "x2"], ["t0", "t1", "t2"],
              domain="org.opentsp", ranks=[0, 1], counts=[0, 2, 1, 0]),
            [("x0", [2], T.FLOAT), ("x1", [0], T.INT8), ("x2", [1], T.FLOAT16)],
            [("t0", [1], T.FLOAT16), ("t1", [2], T.FLOAT), ("t2", [0], T.INT8)],
        )
        self._assert_legal_both_profiles(m_a2a, (0, 0, 1), (0, 1, 1))

    def test_negative_controls_preserve_strict_rejection(self):
        cfg = DeploymentConfig(ranks=2, stages=1)

        def make_prog(kind, n_in, n_out, attrs):
            return SemanticProgram(
                revision="neg",
                opset=21,
                inputs=tuple(Tensor(f"x{i}", (2,), "float32") for i in range(n_in)),
                outputs=tuple(Tensor(f"y{i}", (2,), "float32") for i in range(n_out)),
                values=(),
                nodes=(Operation(kind, tuple(f"x{i}" for i in range(n_in)), tuple(f"y{i}" for i in range(n_out)), attrs, 0),),
                weights=(),
            )

        # Duplicate ranks
        with self.assertRaises(CompilationError):
            partition(make_prog("all_gather", 1, 2, (("ranks", (0, 0)),)), cfg)
        # Unsupported or non-string algorithms
        for bad_alg in ("bogus", 123, True):
            with self.subTest(bad_alg=bad_alg):
                with self.assertRaises(CompilationError):
                    partition(make_prog("all_gather", 1, 2, (("ranks", (0, 1)), ("algorithm", bad_alg))), cfg)
        # Nonpositive / bool / float vectors
        for bad_vec in (0, -1, True, False, 1.0):
            with self.subTest(bad_vec=bad_vec):
                with self.assertRaises(CompilationError):
                    partition(make_prog("all_gather", 1, 2, (("ranks", (0, 1)), ("vectors", bad_vec))), cfg)
        # Non-divisible uniform AllToAll and wrong AllGather arity
        with self.assertRaises(CompilationError):
            partition(make_prog("all_to_all", 5, 5, (("ranks", (0, 1)),)), cfg)
        with self.assertRaises(CompilationError):
            partition(make_prog("all_gather", 1, 2, (("ranks", (0, 1)), ("vectors", 2))), cfg)
        # Explicit counts=None rejected
        with self.assertRaises(CompilationError):
            partition(make_prog("all_gather", 1, 2, (("ranks", (0, 1)), ("counts", None))), cfg)
        with self.assertRaises(CompilationError):
            partition(make_prog("all_to_all", 1, 1, (("ranks", (0, 1)), ("counts", None))), cfg)
        # Self-only diagonal AllToAll counts carry no peer traffic
        with self.assertRaises(CompilationError):
            partition(make_prog("all_to_all", 2, 2, (("ranks", (0, 1)), ("counts", (1, 0, 0, 1)))), cfg)
        # Bool/negative counts rejected by describe
        with self.assertRaises(ValueError):
            partition(make_prog("all_gather", 1, 2, (("ranks", (0, 1)), ("counts", (True, False)))), cfg)
        with self.assertRaises(ValueError):
            partition(make_prog("reduce_scatter", 2, 1, (("ranks", (0, 1)), ("counts", (-1, 2)))), cfg)


if __name__ == "__main__":
    unittest.main()
