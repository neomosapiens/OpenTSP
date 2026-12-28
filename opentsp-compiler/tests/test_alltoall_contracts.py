"""Offline CPU regression tests for explicit AllToAll algorithm & peer-participation contracts."""
from pathlib import Path
import sys
import unittest

import onnx
from onnx import TensorProto as T
from onnx import helper as h

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc import collectives, contracts, distribution, machine, pipeline  # noqa: E402


def _make_a2a_onnx(counts, width, *, ranks=(0, 1, 2), algorithm=None, extra_add=False, vectors=None):
    tv = lambda name: h.make_tensor_value_info(name, T.FLOAT, [width])
    total = sum(counts)
    in_names = [f"x{i}" for i in range(total)]
    out_names = [f"y{i}" for i in range(total)]
    attrs = {"domain": "org.opentsp", "ranks": list(ranks), "counts": list(counts)}
    if algorithm is not None:
        attrs["algorithm"] = algorithm
    if vectors is not None:
        attrs["vectors"] = vectors
    nodes = [h.make_node("AllToAll", in_names, out_names, **attrs)]
    ins = [tv(n) for n in in_names]
    outs = [tv(n) for n in out_names]
    if extra_add:
        nodes.append(h.make_node("Add", ["p", "q"], ["z"]))
        ins.extend([tv("p"), tv("q")])
        outs.append(tv("z"))
    return h.make_model(
        h.make_graph(nodes, "g", ins, outs),
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)],
        ir_version=10,
    )


def _extract(model, cfg):
    prog = pipeline._select_native_onnx_program(
        model,
        input_shapes=None,
        config=cfg,
        target=machine.load(cfg.profile),
        extents=[],
        state=[],
    )
    assert prog is not None, "expected static native program extraction"
    return prog


class AllToAllContractsTests(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_explicit_counts_all_to_all_validates_algorithm_and_vectors_across_profiles(self):
        for profile in ("mini", "ref"):
            width = machine.load(profile).vlanes
            cfg = contracts.DeploymentConfig(profile=profile, ranks=3, stages=1)

            # Valid algorithms (omitted, "auto", "direct") succeed with productive Add on rank 2.
            for algo in (None, "auto", "direct"):
                with self.subTest(profile=profile, good_algo=algo):
                    m = _make_a2a_onnx([0, 1, 0, 1, 0, 0, 0, 0, 0], width, algorithm=algo, extra_add=True)
                    onnx.checker.check_model(m, full_check=False)
                    prog = _extract(m, cfg)
                    plan = distribution.partition(prog, cfg)
                    distribution.verify_plan(prog, cfg, plan)
                    self.assertEqual(plan.owners, (0, 2))
                    self.assertEqual(plan.operand_ranks[0], (0, 1))
                    self.assertEqual(plan.result_ranks[0], (0, 1))

            # Invalid algorithms must be rejected on explicit-counts all_to_all (matches Source/Collective.cpp).
            for bad_algo in ("tree", "one_shot", "two_phase", "bogus", "", 123):
                with self.subTest(profile=profile, bad_algo=bad_algo):
                    m = _make_a2a_onnx([0, 1, 0, 1, 0, 0, 0, 0, 0], width, algorithm=bad_algo, extra_add=True)
                    prog = _extract(m, cfg)
                    with self.assertRaisesRegex(contracts.CompilationError, "invalid collective algorithm"):
                        distribution.partition(prog, cfg)

            # Nonpositive/non-int vectors attribute alongside counts is rejected.
            for bad_vec in (0, -2, True, "1"):
                with self.subTest(profile=profile, bad_vectors=bad_vec):
                    p = contracts.SemanticProgram(
                        "rev",
                        21,
                        (contracts.Tensor("x0", (width,), "float32"), contracts.Tensor("x1", (width,), "float32")),
                        (contracts.Tensor("y0", (width,), "float32"), contracts.Tensor("y1", (width,), "float32")),
                        (),
                        (
                            contracts.Operation(
                                "all_to_all",
                                ("x0", "x1"),
                                ("y0", "y1"),
                                (("ranks", (0, 1, 2)), ("counts", (0, 1, 0, 1, 0, 0, 0, 0, 0)), ("vectors", bad_vec)),
                                0,
                            ),
                        ),
                        (),
                    )
                    with self.assertRaises(contracts.CompilationError):
                        distribution.partition(p, cfg)

    def test_zero_row_col_and_self_only_rank_participation(self):
        for profile in ("mini", "ref"):
            width = machine.load(profile).vlanes
            cfg3 = contracts.DeploymentConfig(profile=profile, ranks=3, stages=1)
            cfg2 = contracts.DeploymentConfig(profile=profile, ranks=2, stages=1)

            # Self-only rank 2 WITHOUT productive other work must be rejected (matches _collective_proof).
            m_self = _make_a2a_onnx([0, 1, 0, 1, 0, 0, 0, 0, 1], width, algorithm="direct", extra_add=False)
            with self.assertRaisesRegex(contracts.CompilationError, "all ranks active"):
                distribution.partition(_extract(m_self, cfg3), cfg3)

            # Self-only rank 2 WITH productive Add on rank 2 succeeds on owners=(0, 2).
            m_self_add = _make_a2a_onnx([0, 1, 0, 1, 0, 0, 0, 0, 1], width, algorithm="direct", extra_add=True)
            prog_sa = _extract(m_self_add, cfg3)
            plan_sa = distribution.partition(prog_sa, cfg3)
            distribution.verify_plan(prog_sa, cfg3, plan_sa)
            self.assertEqual(plan_sa.owners, (0, 2))
            self.assertEqual(plan_sa.operand_ranks[0], (0, 1, 2))
            self.assertEqual(plan_sa.result_ranks[0], (0, 1, 2))

            # Zero row/col rank 2 without other work rejected; with Add succeeds.
            m_zero = _make_a2a_onnx([0, 1, 0, 1, 0, 0, 0, 0, 0], width, algorithm="direct", extra_add=False)
            with self.assertRaisesRegex(contracts.CompilationError, "all ranks active"):
                distribution.partition(_extract(m_zero, cfg3), cfg3)

            # 2-rank pure diagonal self-only [1, 0, 0, 1] must be rejected.
            m_diag2 = _make_a2a_onnx([1, 0, 0, 1], width, ranks=(0, 1), algorithm="direct", extra_add=False)
            with self.assertRaisesRegex(contracts.CompilationError, "all ranks active"):
                distribution.partition(_extract(m_diag2, cfg2), cfg2)

            # collectives.describe agrees on algorithm vocabulary and fixed-equal-count API.
            for algo in ("auto", "direct"):
                _, ins, outs = collectives.describe("all_to_all", (0, 1), 1, width, "f32", algorithm=algo)
                self.assertEqual((ins, outs), (4, 4))
            with self.assertRaises(ValueError):
                collectives.describe("all_to_all", (0, 1), 1, width, "f32", algorithm="tree")


if __name__ == "__main__":
    unittest.main()
