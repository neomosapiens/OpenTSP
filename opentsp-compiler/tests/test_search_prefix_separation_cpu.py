"""Focused CPU-only regressions for Case 4 productive-op separation within fixed search_limit.

Uses real _select_native_onnx_program (ONNX IR 10 opset 21) and distribution.{plans,candidates,verify_plan}.
Pure CPU test requiring no native tools, torch, or ISS simulation. Logical admission is distinct from full native feasibility.
"""
import unittest

import onnx
from onnx import TensorProto as T, helper as h

from tspc import distribution as dist, machine
from tspc.contracts import DeploymentConfig, Operation, SemanticProgram, Tensor
from tspc.pipeline import _select_native_onnx_program

N = h.make_node
V = h.make_tensor_value_info
O21 = [h.make_opsetid("", 21)]


def _model(nodes, ins, outs, vi=()):
    m = h.make_model(
        h.make_graph(list(nodes), "prefix38", list(ins), list(outs), value_info=list(vi)),
        opset_imports=O21,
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


def _productive_ranks(prog, owners):
    return {owners[i] for i, op in enumerate(prog.nodes) if op.kind.lower() != "identity"}


class SearchPrefixSeparationCpuTests(unittest.TestCase):
    def test_5node_search_limit_2_separates_productive_ops(self):
        I = T.INT32
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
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
            for binding in ((0, 1), ()):
                with self.subTest(profile=prof, binding=binding):
                    cfg = DeploymentConfig(profile=prof, ranks=2, stages=1, binding=binding, search_limit=2)
                    prog = _select(m, cfg)
                    cands = list(dist.candidates(prog, cfg))
                    self.assertLessEqual(len(cands), 2)
                    for plan, _ in cands:
                        dist.verify_plan(prog, cfg, plan)
                    sep = [plan.owners for plan, _ in cands if _productive_ranks(prog, plan.owners) == {0, 1}]
                    self.assertTrue(sep, f"no productive separation in {cands}")
                    # Distinct from (0,1,1,1,1) so test_placement_backtracking_cpu's observation remains intact.
                    self.assertNotIn((0, 1, 1, 1, 1), [plan.owners for plan, _ in cands])

    def test_128node_search_limit_64_and_2_separates_61_and_63(self):
        I = T.INT32
        for prof in ("mini", "ref"):
            L = machine.load(prof).vlanes
            nodes, ins, outs = [], [], []
            for i in range(128):
                ins.append(V(f"a{i}", I, [L]))
                outs.append(V(f"o{i}", I, [L]))
                if i in (61, 63):
                    ins.append(V(f"b{i}", I, [L]))
                    nodes.append(N("Add" if i == 61 else "Sub", [f"a{i}", f"b{i}"], [f"o{i}"]))
                else:
                    nodes.append(N("Identity", [f"a{i}"], [f"o{i}"]))
            m = _model(nodes, ins, outs)
            for lim in (2, 64):
                with self.subTest(profile=prof, search_limit=lim):
                    cfg = DeploymentConfig(profile=prof, ranks=2, stages=1, binding=(0, 1), search_limit=lim)
                    prog = _select(m, cfg)
                    cands = list(dist.candidates(prog, cfg))
                    self.assertLessEqual(len(cands), lim)
                    self.assertTrue(
                        any(plan.owners[61] != plan.owners[63] for plan, _ in cands),
                        f"indices 61 and 63 never separated in limit={lim}",
                    )
                    for plan, _ in cands:
                        dist.verify_plan(prog, cfg, plan)

    def test_connected_identity_kept_local_and_fewer_productive_than_ranks(self):
        I = T.INT32
        L = machine.load("mini").vlanes
        # Connected Identity->Add stays in one component; Sub in another; two isolated Identities.
        m = _model(
            [
                N("Identity", ["x0"], ["t0"]),
                N("Add", ["t0", "y0"], ["o0"]),
                N("Identity", ["x1"], ["o1"]),
                N("Sub", ["x2", "y2"], ["o2"]),
                N("Identity", ["x3"], ["o3"]),
            ],
            [V("x0", I, [L]), V("y0", I, [L]), V("x1", I, [L]), V("x2", I, [L]), V("y2", I, [L]), V("x3", I, [L])],
            [V("o0", I, [L]), V("o1", I, [L]), V("o2", I, [L]), V("o3", I, [L])],
        )
        cfg = DeploymentConfig(profile="mini", ranks=2, stages=1, binding=(0, 1), search_limit=2)
        prog = _select(m, cfg)
        cands = list(dist.candidates(prog, cfg))
        sep = [p for p, _ in cands if _productive_ranks(prog, p.owners) == {0, 1}]
        self.assertTrue(sep)
        # Connected Identity->Add produces zero internal transfers in the productive-balanced plan.
        self.assertEqual(sep[0].owners[0], sep[0].owners[1])
        self.assertEqual(sep[0].transfers, ())
        for p, _ in cands:
            dist.verify_plan(prog, cfg, p)

        # Fewer productive ops than ranks (1 Add + 3 Identity on 3 ranks) still yields legal plans.
        m_few = _model(
            [
                N("Add", ["a0", "b0"], ["o0"]),
                N("Identity", ["a1"], ["o1"]),
                N("Identity", ["a2"], ["o2"]),
                N("Identity", ["a3"], ["o3"]),
            ],
            [V(f"a{i}", I, [L]) for i in range(4)] + [V("b0", I, [L])],
            [V(f"o{i}", I, [L]) for i in range(4)],
        )
        cfg3 = DeploymentConfig(profile="mini", ranks=3, stages=1, binding=(0, 1, 2), search_limit=2)
        prog_few = _select(m_few, cfg3)
        plan_few = dist.partition(prog_few, cfg3)
        dist.verify_plan(prog_few, cfg3, plan_few)

    def test_lowercase_semantic_and_multirank_scale_1200_isolated(self):
        # Lowercase SemanticProgram with 1200 isolated components, 2/4 productive ops buried at tail.
        n = 1200
        for ranks, prod_indices in ((2, (1197, 1199)), (4, (1193, 1195, 1197, 1199))):
            with self.subTest(ranks=ranks):
                ins, outs, vals, ops = [], [], [], []
                prod_set = set(prod_indices)
                for i in range(n):
                    a = Tensor(f"a{i}", (1,), "i32")
                    o = Tensor(f"o{i}", (1,), "i32")
                    ins.append(a)
                    outs.append(o)
                    vals.extend((a, o))
                    if i in prod_set:
                        b = Tensor(f"b{i}", (1,), "i32")
                        ins.append(b)
                        vals.append(b)
                        ops.append(Operation("add", (f"a{i}", f"b{i}"), (f"o{i}",), (), i))
                    else:
                        ops.append(Operation("identity", (f"a{i}",), (f"o{i}",), (), i))
                prog = SemanticProgram(f"sc{ranks}", 21, tuple(ins), tuple(outs), tuple(vals), tuple(ops), ())
                cfg = DeploymentConfig(profile="mini", ranks=ranks, stages=1, binding=tuple(range(ranks)), search_limit=2)
                cands = list(dist.candidates(prog, cfg))
                self.assertEqual(len(cands), 2)
                self.assertTrue(
                    any(_productive_ranks(prog, p.owners) == set(range(ranks)) for p, _ in cands),
                    f"ranks={ranks} not all given productive ops in limit=2",
                )
                for p, _ in cands:
                    dist.verify_plan(prog, cfg, p)

        # Deep 1052-node chain (Identity + Add) terminates cleanly with no RecursionError.
        vals = [Tensor("x0", (1,), "i32")]
        ops = []
        prev = "x0"
        for i in range(1052):
            nxt = f"h{i}"
            vals.append(Tensor(nxt, (1,), "i32"))
            if i == 1051:
                ops.append(Operation("add", (prev, prev), (nxt,), (), i))
            else:
                ops.append(Operation("identity", (prev,), (nxt,), (), i))
            prev = nxt
        prog_chain = SemanticProgram("ch1052", 21, (vals[0],), (vals[-1],), tuple(vals), tuple(ops), ())
        cfg_c = DeploymentConfig(profile="mini", ranks=2, stages=1, binding=(0, 1), search_limit=4)
        pls = list(dist.plans(prog_chain, cfg_c))
        self.assertTrue(pls)
        self.assertLessEqual(len(pls), 4)
        for p in pls:
            dist.verify_plan(prog_chain, cfg_c, p)


if __name__ == "__main__":
    unittest.main()
