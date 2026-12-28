"""Focused CPU-only regressions for placement and backtracking invariants.

Uses real _select_native_onnx_program (ONNX IR 10 opset 21, org.opentsp v1) and
distribution.{_plan,proposals,plans,candidates,verify_plan}. Pure CPU: no native
tools, no torch, or ISS simulation. Logical admission is distinct from full native feasibility.
"""
import itertools
import unittest

import onnx
from onnx import TensorProto as T, helper as h

from tspc import distribution as dist, machine
from tspc.contracts import CompilationError, DeploymentConfig, Operation, SemanticProgram, Tensor
from tspc.pipeline import _select_native_onnx_program

N = h.make_node
V = h.make_tensor_value_info
O21 = [h.make_opsetid("", 21)]
OT = [h.make_opsetid("", 21), h.make_opsetid("org.opentsp", 1)]


def _model(nodes, ins, outs, vi=(), coll=False):
    m = h.make_model(
        h.make_graph(list(nodes), "placement_backtracking_case", list(ins), list(outs), value_info=list(vi)),
        opset_imports=OT if coll else O21,
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _select(model, cfg):
    prog = _select_native_onnx_program(
        model, input_shapes=None, config=cfg, target=machine.load(cfg.profile), extents=False, state=False
    )
    assert prog is not None
    return prog


class PlacementBacktrackingCpuTests(unittest.TestCase):
    def _verify_explicit(self, prog, cfg, owners):
        ecfg = DeploymentConfig(
            profile=cfg.profile, ranks=cfg.ranks, stages=cfg.stages, owners=owners,
            binding=tuple(range(cfg.ranks)), sram_words=cfg.sram_words, search_limit=cfg.search_limit,
        )
        plan = dist._plan(prog, ecfg, owners)
        dist.verify_plan(prog, ecfg, plan)
        return plan

    def _exhaustive_legal(self, prog, cfg):
        out = []
        for ow in itertools.product(range(cfg.ranks), repeat=len(prog.nodes)):
            try:
                p = dist._plan(prog, cfg, ow)
                dist.verify_plan(prog, cfg, p)
                out.append(ow)
            except CompilationError:
                pass
        return out

    def test_case1_allreduce_chain_y_only_and_control(self):
        F = T.FLOAT
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
            cfg = DeploymentConfig(profile=prof, ranks=4, stages=2, binding=(0, 1, 2, 3), search_limit=64)
            m = _model(
                [
                    N("AllReduce", ["x0", "x1"], ["u", "v"], domain="org.opentsp",
                      ranks=[0, 1], vectors=1, kind="add", tree="balanced", algorithm="one_shot"),
                    N("Add", ["u", "v"], ["a"]),
                    N("Sub", ["a", "z"], ["y"]),
                ],
                [V("x0", F, [L]), V("x1", F, [L]), V("z", F, [L])],
                [V("y", F, [L])],
                [V("u", F, [L]), V("v", F, [L]), V("a", F, [L])],
                coll=True,
            )
            prog = _select(m, cfg)
            with self.subTest(profile=prof, variant="y_only"):
                legal = self._exhaustive_legal(prog, cfg)
                self.assertIn((0, 2, 3), legal)
                pls = list(dist.plans(prog, cfg))
                self.assertIn((0, 2, 3), [p.owners for p in pls])
                self.assertIn((0, 2, 3), [p.owners for p, _ in dist.candidates(prog, cfg)])
                for p in pls:
                    dist.verify_plan(prog, cfg, p)
                    self.assertIn(p.owners, legal)

            m_ay = _model(
                m.graph.node, m.graph.input, [V("a", F, [L]), V("y", F, [L])],
                [V("u", F, [L]), V("v", F, [L])], coll=True,
            )
            prog_ay = _select(m_ay, cfg)
            with self.subTest(profile=prof, variant="ay_ctrl"):
                self.assertIn((0, 2, 3), [p.owners for p in dist.plans(prog_ay, cfg)])

    def test_case2_alltoall_zero_and_self_vector_with_add(self):
        F = T.FLOAT
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
            cfg = DeploymentConfig(profile=prof, ranks=3, stages=1, binding=(0, 1, 2), search_limit=64)
            for tag, counts, arity in (
                ("zero_row_col", [0, 1, 0, 1, 0, 0, 0, 0, 0], 2),
                ("self_vec_r2", [0, 1, 0, 1, 0, 0, 0, 0, 1], 3),
            ):
                with self.subTest(profile=prof, tag=tag):
                    xs = [f"x{i}" for i in range(arity)]
                    ys = [f"y{i}" for i in range(arity)]
                    m = _model(
                        [
                            N("AllToAll", xs, ys, domain="org.opentsp",
                              ranks=[0, 1, 2], counts=counts, algorithm="direct"),
                            N("Add", ["p", "q"], ["z"]),
                        ],
                        [V(x, F, [L]) for x in xs] + [V("p", F, [L]), V("q", F, [L])],
                        [V(y, F, [L]) for y in ys] + [V("z", F, [L])],
                        coll=True,
                    )
                    prog = _select(m, cfg)
                    legal = self._exhaustive_legal(prog, cfg)
                    self.assertIn((0, 2), legal)
                    pls = list(dist.plans(prog, cfg))
                    self.assertIn((0, 2), [p.owners for p in pls])
                    self.assertIn((0, 2), [p.owners for p, _ in dist.candidates(prog, cfg)])
                    # Verify peer contribution counts only off-diagonal ranks.
                    _, _, fixed_used = dist._collective_group_info(prog, 3, 1)
                    self.assertEqual(fixed_used, {0, 1})
                    for p in pls:
                        dist.verify_plan(prog, cfg, p)

            # Pure idle zero-row+col AllToAll alone must still fail logical rank coverage.
            m_idle = _model(
                [N("AllToAll", ["x0", "x1"], ["y0", "y1"], domain="org.opentsp",
                   ranks=[0, 1, 2], counts=[0, 1, 0, 1, 0, 0, 0, 0, 0], algorithm="direct")],
                [V("x0", F, [L]), V("x1", F, [L])],
                [V("y0", F, [L]), V("y1", F, [L])],
                coll=True,
            )
            with self.assertRaises(CompilationError) as ctx:
                list(dist.plans(_select(m_idle, cfg), cfg))
            self.assertEqual(ctx.exception.verdict, "ConflictingConstraints")

            # Self-only rank 2 in AllToAll alone is NOT credited in fixed_used.
            m_self = _model(
                [N("AllToAll", ["x0", "x1", "x2"], ["y0", "y1", "y2"], domain="org.opentsp",
                   ranks=[0, 1, 2], counts=[0, 1, 0, 1, 0, 0, 0, 0, 1], algorithm="direct")],
                [V("x0", F, [L]), V("x1", F, [L]), V("x2", F, [L])],
                [V("y0", F, [L]), V("y1", F, [L]), V("y2", F, [L])],
                coll=True,
            )
            _, _, self_used = dist._collective_group_info(_select(m_self, cfg), 3, 1)
            self.assertEqual(self_used, {0, 1})

    def test_case3_weighted_disconnected_adds(self):
        I = T.INT32
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
            cfg = DeploymentConfig(profile=prof, ranks=2, stages=1, binding=(0, 1), sram_words=4, search_limit=64)
            for tag, mults, want in (
                ("1223", (1, 2, 2, 3), {(0, 1, 1, 0), (1, 0, 0, 1)}),
                ("1322", (1, 3, 2, 2), {(0, 0, 1, 1), (1, 1, 0, 0)}),
                ("2312", (2, 3, 1, 2), {(0, 1, 1, 0), (1, 0, 0, 1)}),
            ):
                with self.subTest(profile=prof, tag=tag):
                    sizes = tuple(k * L for k in mults)
                    m = _model(
                        [N("Add", [f"x{i}_0", f"x{i}_1"], [f"y{i}"]) for i in range(4)],
                        [V(f"x{i}_{s}", I, [w]) for i, w in enumerate(sizes) for s in (0, 1)],
                        [V(f"y{i}", I, [w]) for i, w in enumerate(sizes)],
                    )
                    prog = _select(m, cfg)
                    for w in want:
                        self._verify_explicit(prog, cfg, w)
                    got = {p.owners for p in dist.plans(prog, cfg)}
                    self.assertTrue(got & want, f"{tag}: {got} missing {want}")
                    for ow in got:
                        dist.verify_plan(prog, cfg, dist._plan(prog, cfg, ow))

    def test_shape32_witnesses_and_unpinned_bindings(self):
        I = T.INT32
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
            cfg = DeploymentConfig(profile=prof, ranks=2, stages=1, sram_words=2, search_limit=64)
            for order, witnesses in (
                ("ABC", {(0, 1, 0), (1, 0, 1)}),
                ("ACB", {(0, 0, 1), (1, 1, 0)}),
                ("BAC", {(0, 1, 1), (1, 0, 0)}),
            ):
                ops = {
                    "A": N("Add", ["x", "k"], ["a"]),
                    "B": N("Sub", ["y", "z"], ["b"]),
                    "C": N("Add", ["a", "k"], ["c"]),
                }
                m = _model(
                    [ops[ch] for ch in order],
                    [V("x", I, [L]), V("k", I, [L]), V("y", I, [2 * L]), V("z", I, [2 * L])],
                    [V("a", I, [L]), V("b", I, [2 * L]), V("c", I, [L])],
                )
                prog = _select(m, cfg)
                with self.subTest(profile=prof, order=order):
                    cands = list(dist.candidates(prog, cfg))
                    cand_pairs = {(p.owners, b) for p, b in cands}
                    for w in witnesses:
                        self._verify_explicit(prog, cfg, w)
                        self.assertIn((w, (0, 1)), cand_pairs)
                        self.assertIn((w, (1, 0)), cand_pairs)

    def test_case4_budget_prefix_honestly_documented(self):
        # Verify explicit legality and reachability with larger search_limit without altering limits.
        L = machine.load("mini").vlanes
        I = T.INT32
        m = _model(
            [
                N("Add", ["a0", "b0"], ["o0"]),
                N("Identity", ["a1"], ["o1"]),
                N("Sub", ["a2", "b2"], ["o2"]),
                N("Identity", ["a3"], ["o3"]),
                N("Identity", ["a4"], ["o4"]),
            ],
            [V(f"a{i}", I, [L]) for i in range(5)] + [V("b0", I, [L]), V("b2", I, [L])],
            [V(f"o{i}", I, [L]) for i in range(5)],
        )
        cfg_lim2 = DeploymentConfig(profile="mini", ranks=2, stages=1, binding=(0, 1), search_limit=2)
        prog = _select(m, cfg_lim2)
        self._verify_explicit(prog, cfg_lim2, (0, 1, 1, 1, 1))
        self.assertNotIn((0, 1, 1, 1, 1), [p.owners for p in dist.plans(prog, cfg_lim2)])
        cfg_lim8 = DeploymentConfig(profile="mini", ranks=2, stages=1, binding=(0, 1), search_limit=8)
        self.assertIn((0, 1, 1, 1, 1), [p.owners for p in dist.plans(prog, cfg_lim8)])

    def test_repeated_inputs_and_deep_chain_no_recursion(self):
        F = T.FLOAT
        L = machine.load("mini").vlanes
        # Repeated input Add(u, u) after AllReduce in 2-stage 4-rank graph.
        cfg = DeploymentConfig(profile="mini", ranks=4, stages=2, binding=(0, 1, 2, 3), search_limit=64)
        m_dup = _model(
            [
                N("AllReduce", ["x0", "x1"], ["u", "v"], domain="org.opentsp",
                  ranks=[0, 1], vectors=1, kind="add", tree="balanced", algorithm="one_shot"),
                N("Add", ["u", "u"], ["a"]),
                N("Sub", ["a", "a"], ["y"]),
            ],
            [V("x0", F, [L]), V("x1", F, [L])],
            [V("y", F, [L])],
            [V("u", F, [L]), V("v", F, [L]), V("a", F, [L])],
            coll=True,
        )
        prog_dup = _select(m_dup, cfg)
        pls = list(dist.plans(prog_dup, cfg))
        self.assertTrue(pls)
        for p in pls:
            dist.verify_plan(prog_dup, cfg, p)

        # Deep 1052-node chain with stage-0 collective: must terminate cleanly without RecursionError.
        n = 1052
        vals = [Tensor("x0", (1,), "f32"), Tensor("x1", (1,), "f32"), Tensor("v1", (1,), "f32")]
        nodes = [
            Operation(
                "all_reduce", ("x0", "x1"), ("v0", "v1"),
                (("ranks", (0, 1)), ("vectors", 1), ("kind", "add"), ("tree", "balanced"), ("algorithm", "one_shot")),
                0,
            )
        ]
        prev = "v0"
        for i in range(1, n):
            nxt = f"h{i}"
            vals.append(Tensor(nxt, (1,), "f32"))
            nodes.append(Operation("add", (prev, prev), (nxt,), (), i))
            prev = nxt
        prog_deep = SemanticProgram(
            "deep", 21, (Tensor("x0", (1,), "f32"), Tensor("x1", (1,), "f32")),
            (Tensor(prev, (1,), "f32"),), tuple(vals), tuple(nodes), (),
        )
        plan_deep = dist.partition(prog_deep, cfg)
        dist.verify_plan(prog_deep, cfg, plan_deep)


if __name__ == "__main__":
    unittest.main()
