"""Focused CPU-only tests for logical placement & communication search in tspc.distribution.

Uses production import_program, distribution.{partition,plans,proposals,verify_plan,candidates,_plan},
and tiny generated ONNX graphs. Requires no native tools or ISS simulation.
"""
import itertools
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import CompilationError, DeploymentConfig, Operation, SemanticProgram, Tensor
from tspc.distribution import _plan, candidates, partition, proposals, verify_plan
from tspc.semantic import import_program

N = h.make_node


def _port(name, shape=(1,), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, list(shape))


def _model(nodes, ins, outs, inits=(), extra_opsets=(), vi=()):
    m = h.make_model(
        h.make_graph(list(nodes), "dist_cpu", list(ins), list(outs), list(inits), value_info=list(vi)),
        opset_imports=[h.make_opsetid("", 18), *extra_opsets],
        ir_version=10,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class DistributionSearchCpuTest(unittest.TestCase):
    def _assert_legal(self, prog, cfg, plan):
        verify_plan(prog, cfg, plan)
        self.assertEqual(len(plan.owners), len(prog.nodes))
        if cfg.owners:
            self.assertEqual(plan.owners, cfg.owners)
        used = {r for pair in (*plan.operand_ranks, *plan.result_ranks) for r in pair}
        if prog.nodes:
            self.assertEqual(used, set(range(cfg.ranks)))

    def test_collective_stage_aligned_late_stage0(self):
        # H1b: initial=(0,1,2,3) puts AllReduce([0,1]) on rank 2 (stage 1). Legal witness: (0,1,0,2).
        m = _model(
            [
                N("Add", ["x0", "x1"], ["t0"]),
                N("Add", ["x2", "x3"], ["t1"]),
                N("AllReduce", ["t0", "t1"], ["a0", "a1"], domain="org.opentsp", ranks=[0, 1], vectors=1),
                N("AllReduce", ["a0", "a1"], ["y0", "y1"], domain="org.opentsp", ranks=[2, 3], vectors=1),
            ],
            [_port(f"x{i}", [16]) for i in range(4)],
            [_port("y0", [16]), _port("y1", [16])],
            extra_opsets=[h.make_opsetid("org.opentsp", 1)],
            vi=[_port("a0", [16]), _port("a1", [16])],
        )
        prog, _ = import_program(m)
        for profile in ("mini", "ref"):
            cfg = DeploymentConfig(profile=profile, ranks=4, stages=2)
            # Confirm witness is legal and partition succeeds without early ConflictingConstraints.
            self._assert_legal(prog, cfg, _plan(prog, cfg, (0, 1, 0, 2)))
            got = partition(prog, cfg)
            self._assert_legal(prog, cfg, got)
            self.assertEqual(got.stage[2], 0)
            self.assertEqual(got.stage[3], 1)

    def test_collective_n_lt_ranks_stage_aligned(self):
        # H1c: n=3 < ranks=4, stages=2. initial=(0,1,2) puts AllReduce([2,3]) on rank 1 (stage 0).
        m = _model(
            [
                N("AllReduce", ["x0", "x1"], ["a0", "a1"], domain="org.opentsp", ranks=[0, 1], vectors=1),
                N("AllReduce", ["a0", "a1"], ["b0", "b1"], domain="org.opentsp", ranks=[2, 3], vectors=1),
                N("Add", ["b0", "b1"], ["y"]),
            ],
            [_port("x0", [16]), _port("x1", [16])],
            [_port("y", [16])],
            extra_opsets=[h.make_opsetid("org.opentsp", 1)],
            vi=[_port("a0", [16]), _port("a1", [16]), _port("b0", [16]), _port("b1", [16])],
        )
        prog, _ = import_program(m)
        cfg = DeploymentConfig(ranks=4, stages=2)
        self._assert_legal(prog, cfg, _plan(prog, cfg, (0, 2, 2)))
        got = partition(prog, cfg)
        self._assert_legal(prog, cfg, got)
        self.assertEqual(got.stage, (0, 1, 1))

    def test_collective_unused_rank_stages1(self):
        # n=2, ranks=3, stages=1: initial=(0,1) leaves rank 2 unused; witness=(0,2) covers {0,1,2}.
        prog = SemanticProgram(
            revision="coll-unused-r2",
            opset=18,
            inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32"), Tensor("x2", (16,), "float32")),
            outputs=(Tensor("y0", (16,), "float32"), Tensor("y1", (16,), "float32"), Tensor("y2", (16,), "float32")),
            values=(),
            nodes=(
                Operation("all_reduce", ("x0", "x1"), ("y0", "y1"), (("ranks", (0, 1)), ("vectors", 1)), 0),
                Operation("Add", ("x2", "x2"), ("y2",), (), 1),
            ),
            weights=(),
        )
        cfg = DeploymentConfig(ranks=3, stages=1)
        self._assert_legal(prog, cfg, _plan(prog, cfg, (0, 2)))
        got = partition(prog, cfg)
        self._assert_legal(prog, cfg, got)

    def test_collective_duplicate_ranks_with_counts_rejected(self):
        for ranks_attr, counts_attr, nranks in (
            ((0, 0), (0, 1, 1, 0), 1),
            ((0, 0, 1), (0, 0, 1, 0, 0, 0, 1, 0, 0), 2),
        ):
            prog = SemanticProgram(
                revision="dup-a2a",
                opset=18,
                inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32")),
                outputs=(Tensor("y0", (16,), "float32"), Tensor("y1", (16,), "float32")),
                values=(),
                nodes=(Operation("all_to_all", ("x0", "x1"), ("y0", "y1"), (("ranks", ranks_attr), ("counts", counts_attr)), 0),),
                weights=(),
            )
            with self.subTest(ranks=ranks_attr):
                with self.assertRaises(CompilationError):
                    partition(prog, DeploymentConfig(ranks=nranks))

    def test_collective_cross_stage_group_still_rejected(self):
        prog = SemanticProgram(
            revision="bad-cross-stage",
            opset=18,
            inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32")),
            outputs=(Tensor("y0", (16,), "float32"), Tensor("y1", (16,), "float32")),
            values=(),
            nodes=(Operation("all_reduce", ("x0", "x1"), ("y0", "y1"), (("ranks", (0, 2)), ("vectors", 1)), 0),),
            weights=(),
        )
        with self.assertRaises(CompilationError) as ctx:
            partition(prog, DeploymentConfig(ranks=4, stages=2))
        self.assertEqual(ctx.exception.verdict, "ConflictingConstraints")

    def test_nonmonotone_4r_2s_exhaustive_witness(self):
        # No monotone cut (c1,c2,c3) can put op 1 on stage 1; exhaustive search finds 8 legal plans.
        m = _model(
            [
                N("Add", ["x", "x"], ["a"]),
                N("Add", ["a", "a"], ["y"]),
                N("Add", ["z0", "z0"], ["o0"]),
                N("Add", ["z1", "z1"], ["o1"]),
            ],
            [_port("x"), _port("z0"), _port("z1")],
            [_port("y"), _port("o0"), _port("o1")],
        )
        prog, _ = import_program(m)
        cfg = DeploymentConfig(ranks=4, stages=2)
        legal = set()
        for o in itertools.product(range(4), repeat=4):
            try:
                p = _plan(prog, cfg, o)
                verify_plan(prog, cfg, p)
                legal.add(o)
            except CompilationError:
                pass
        self.assertEqual(len(legal), 8)
        self.assertIn((0, 2, 1, 3), legal)
        got = partition(prog, cfg)
        self._assert_legal(prog, cfg, got)
        self.assertIn(got.owners, legal)

    def test_nonmonotone_late_2op_4r_2s(self):
        # H2c: 10 independent ops + 2-op chain returning y, ranks=4, stages=2, search_limit=64.
        xs = [f"x{i}" for i in range(10)]
        m = _model(
            [N("Add", [k, k], [k + "o"]) for k in xs]
            + [N("Add", ["x", "x"], ["a"]), N("Add", ["a", "a"], ["y"])],
            [_port("x"), *(_port(k) for k in xs)],
            [_port("y"), *(_port(k + "o") for k in xs)],
        )
        prog, _ = import_program(m)
        for profile in ("mini", "ref"):
            cfg = DeploymentConfig(profile=profile, ranks=4, stages=2)
            self._assert_legal(prog, cfg, _plan(prog, cfg, (0,) * 8 + (1, 3, 0, 2)))
            got = partition(prog, cfg)
            self._assert_legal(prog, cfg, got)
            self.assertLess(list(proposals(prog, cfg)).index(got.owners), cfg.search_limit)

    def test_late_chain_and_decoy_within_search_limit(self):
        m = _model(
            [
                N("Add", ["x", "x"], ["a"]),
                N("Add", ["a", "a"], ["b"]),
                N("Add", ["b", "b"], ["c"]),
                N("Add", ["c", "c"], ["d"]),
            ]
            + [N("Add", [f"z{i}", f"z{i}"], [f"zo{i}"]) for i in range(6)]
            + [N("Add", ["u", "u"], ["p"]), N("Mul", ["p", "p"], ["q"]), N("Add", ["q", "q"], ["y"])],
            [_port("x"), _port("u"), *(_port(f"z{i}") for i in range(6))],
            [_port("y"), *(_port(f"zo{i}") for i in range(6))],
        )
        prog, _ = import_program(m)
        cfg = DeploymentConfig(ranks=3, stages=3)
        got = partition(prog, cfg)
        self._assert_legal(prog, cfg, got)
        self.assertEqual(got.owners[-3:], (0, 1, 2))
        self.assertLess(list(proposals(prog, cfg)).index(got.owners), 64)

    def test_zero_length_shards_and_repeated_outputs_and_operands(self):
        # ReduceScatter & AllGather with zero-length shard on rank 0, AllToAll uneven unidirectional.
        for kind, attrs, n_in, n_out in (
            ("reduce_scatter", (("ranks", (0, 1)), ("vectors", 2), ("counts", (0, 2))), 4, 2),
            ("all_gather", (("ranks", (0, 1)), ("vectors", 2), ("counts", (0, 2))), 2, 4),
            ("all_to_all", (("ranks", (0, 1)), ("counts", (1, 2, 0, 1))), 4, 4),
        ):
            prog = SemanticProgram(
                revision=f"zero-{kind}",
                opset=18,
                inputs=tuple(Tensor(f"x{i}", (16,), "float32") for i in range(n_in)),
                outputs=tuple(Tensor(f"y{i}", (16,), "float32") for i in range(n_out)),
                values=(),
                nodes=(Operation(kind, tuple(f"x{i}" for i in range(n_in)), tuple(f"y{i}" for i in range(n_out)), attrs, 0),),
                weights=(),
            )
            cfg = DeploymentConfig(ranks=2)
            with self.subTest(kind=kind):
                self._assert_legal(prog, cfg, partition(prog, cfg))

        # Repeated outputs + repeated operand across stage boundary.
        m = _model([N("Add", ["x", "x"], ["a"]), N("Add", ["a", "a"], ["y"])], [_port("x")], [_port("y")])
        prog, _ = import_program(m)
        rep = SemanticProgram(
            revision="rep", opset=18, inputs=prog.inputs,
            outputs=(prog.outputs[0], prog.outputs[0]),
            values=prog.values, nodes=prog.nodes, weights=(),
        )
        cfg = DeploymentConfig(ranks=2, stages=2)
        p = partition(rep, cfg)
        self._assert_legal(rep, cfg, p)
        self.assertEqual(len(p.transfers), 2)

    def test_nested_if_expanded_with_collective_4r_2s(self):
        then_g = h.make_graph([N("Add", ["x", "x"], ["t"])], "then_g", [], [_port("t", [16])])
        else_g = h.make_graph([N("Mul", ["x", "x"], ["e"])], "else_g", [], [_port("e", [16])])
        m = _model(
            [
                N("If", ["c"], ["m"], then_branch=then_g, else_branch=else_g),
                N("AllReduce", ["m", "x2"], ["y0", "y1"], domain="org.opentsp", ranks=[2, 3], vectors=1),
                N("Add", ["x", "x2"], ["o0"]),
            ],
            [_port("c", (), T.BOOL), _port("x", [16]), _port("x2", [16])],
            [_port("y0", [16]), _port("y1", [16]), _port("o0", [16])],
            extra_opsets=[h.make_opsetid("org.opentsp", 1)],
            vi=[_port("m", [16])],
        )
        prog, _ = import_program(m)
        cfg = DeploymentConfig(ranks=4, stages=2)
        got = partition(prog, cfg)
        self._assert_legal(prog, cfg, got)
        self.assertEqual(got.stage[3], 1)

    def test_fixed_pins_and_search_limit_respected(self):
        m = _model(
            [N("Add", ["x", "x"], ["a"]), N("Add", ["a", "a"], ["y"])],
            [_port("x")], [_port("y")],
        )
        prog, _ = import_program(m)
        # Fixed pin that violates stage order still rejected.
        with self.assertRaises(CompilationError) as ctx:
            partition(prog, DeploymentConfig(ranks=2, stages=2, owners=(1, 0)))
        self.assertEqual(ctx.exception.verdict, "ConflictingConstraints")
        # search_limit caps yielded candidates.
        cfg = DeploymentConfig(ranks=2, search_limit=2)
        cands = list(candidates(prog, cfg))
        self.assertLessEqual(len(cands), 2)
        for p, b in cands:
            verify_plan(prog, cfg, p)
            self.assertEqual(sorted(b), [0, 1])

    def test_fuzz_witnesses_dual_chains_and_collective_trailing_rank(self):
        # Case 44: two independent 2-op chains on 4 ranks / 2 stages.
        prog44 = SemanticProgram(
            revision="fuzz-44",
            opset=18,
            inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32")),
            outputs=(Tensor("v3", (16,), "float32"), Tensor("v0", (16,), "float32")),
            values=(),
            nodes=(
                Operation("Add", ("x0", "x1"), ("v0",), (), 0),
                Operation("Add", ("x1", "v0"), ("v1",), (), 1),
                Operation("Add", ("x0", "x0"), ("v2",), (), 2),
                Operation("Add", ("x1", "v2"), ("v3",), (), 3),
            ),
            weights=(),
        )
        cfg44 = DeploymentConfig(ranks=4, stages=2)
        self._assert_legal(prog44, cfg44, _plan(prog44, cfg44, (0, 2, 1, 3)))
        self._assert_legal(prog44, cfg44, partition(prog44, cfg44))

        # Case 103: collective at tail whose group (0,1) masks initial[4]=2 on 3 ranks / 1 stage.
        prog103 = SemanticProgram(
            revision="fuzz-103",
            opset=18,
            inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32")),
            outputs=(Tensor("v4", (16,), "float32"),),
            values=(),
            nodes=(
                Operation("Add", ("x1", "x1"), ("v0",), (), 0),
                Operation("Add", ("x1", "x1"), ("v1",), (), 1),
                Operation("Add", ("v0", "x1"), ("v2",), (), 2),
                Operation("Add", ("x1", "x1"), ("v3",), (), 3),
                Operation("all_reduce", ("v1", "v0"), ("v4", "v4_r"), (("ranks", (0, 1)), ("vectors", 1)), 4),
            ),
            weights=(),
        )
        cfg103 = DeploymentConfig(ranks=3, stages=1)
        self._assert_legal(prog103, cfg103, _plan(prog103, cfg103, (0, 0, 0, 2, 0)))
        self._assert_legal(prog103, cfg103, partition(prog103, cfg103))

    def test_literal_view_import_unit(self):
        # Constant is stripped to weights; Identity remains in program.nodes.
        w = nh.from_array(np.array([2.0], np.float32), "w")
        m = _model(
            [N("Constant", [], ["wc"], value=w), N("Identity", ["wc"], ["wv"]), N("Add", ["x", "wv"], ["y"])],
            [_port("x")], [_port("y"), _port("wv")],
        )
        prog, _ = import_program(m)
        self.assertEqual([op.kind for op in prog.nodes], ["Identity", "Add"])
        cfg = DeploymentConfig(ranks=2)
        p = partition(prog, cfg)
        self._assert_legal(prog, cfg, p)

    def test_shape32_abc_separated_components_mini_ref(self):
        from itertools import islice
        from onnx.reference import ReferenceEvaluator

        def out_words(prog, plan, width):
            by_name = {t.name: (int(np.prod(t.shape)) + width - 1) // width for t in prog.outputs}
            producer = {
                v: plan.result_ranks[i][j]
                for i, op in enumerate(prog.nodes)
                for j, v in enumerate(op.results)
                if v
            }
            words = [0, 0]
            for out in prog.outputs:
                words[producer[out.name]] += by_name[out.name]
            return tuple(words)

        for profile in ("mini", "ref"):
            width = {"mini": 16, "ref": 320}[profile]
            k = (np.arange(width, dtype=np.int32) % 17) + 1
            feeds = {
                "x": np.arange(width, dtype=np.int32) - 5,
                "y": 3 * np.arange(2 * width, dtype=np.int32) + 7,
                "z": np.arange(2 * width, dtype=np.int32) - 2,
            }
            want = [feeds["x"] + k, feeds["y"] - feeds["z"], (feeds["x"] + k) + k]
            for literal in ("init", "constant"):
                for order in ("ABC", "ACB", "BAC"):
                    ops = {
                        "A": N("Add", ["x", "k"], ["a"]),
                        "B": N("Sub", ["y", "z"], ["b"]),
                        "C": N("Add", ["a", "k"], ["c"]),
                    }
                    nodes = [ops[ch] for ch in order]
                    inits = [nh.from_array(k, "k")]
                    if literal == "constant":
                        nodes.insert(0, N("Constant", [], ["k"], value=inits.pop()))
                    m = h.make_model(
                        h.make_graph(
                            nodes, f"shape32_{profile}_{literal}_{order}",
                            [_port(s, [len(a)], T.INT32) for s, a in feeds.items()],
                            [_port("a", [width], T.INT32), _port("b", [2 * width], T.INT32), _port("c", [width], T.INT32)],
                            initializer=inits,
                        ),
                        opset_imports=[h.make_opsetid("", 21)],
                        ir_version=10,
                    )
                    onnx.checker.check_model(m, full_check=True)
                    onnx.shape_inference.infer_shapes(m, check_type=True, strict_mode=True)
                    ref_out = ReferenceEvaluator(m).run(None, feeds)
                    for got_a, want_a in zip(ref_out, want, strict=True):
                        self.assertEqual((got_a.dtype, got_a.shape, got_a.tobytes()), (want_a.dtype, want_a.shape, want_a.tobytes()))
                    prog, _ = import_program(m)
                    cfg = DeploymentConfig(profile=profile, ranks=2, binding=(0, 1), stages=1, search_limit=64)
                    seen = list(islice(proposals(prog, cfg), 64))
                    # Exhaustive check over all 2**3 assignments.
                    exhaustive_legal = []
                    for o in itertools.product(range(2), repeat=3):
                        try:
                            pl = _plan(prog, cfg, o)
                            verify_plan(prog, cfg, pl)
                            exhaustive_legal.append(o)
                        except CompilationError:
                            pass
                    self.assertEqual(len(exhaustive_legal), 6)
                    witness = tuple(int(ch == "B") for ch in order)
                    self.assertIn(witness, seen)
                    wp = _plan(prog, cfg, witness)
                    self._assert_legal(prog, cfg, wp)
                    self.assertEqual(out_words(prog, wp, width), (2, 2))
                    self.assertEqual(len(wp.transfers), 0)
                    # Preserves exact default initial at index 0.
                    self.assertEqual(seen[0], (0, 0, 1))
                    # Explicit owners pin yields only that assignment.
                    pinned = DeploymentConfig(profile=profile, ranks=2, binding=(0, 1), stages=1, owners=witness)
                    self.assertEqual(list(proposals(prog, pinned)), [witness])

    def test_interleaved_components_3ranks_and_large_scale(self):
        from itertools import islice
        import time

        # 3 separated components interleaved: A0->A1, B, C -> (0,1,2,0)
        prog3 = SemanticProgram(
            "interleaved-3r", 21,
            (Tensor("x", (16,), "int32"), Tensor("y", (16,), "int32"), Tensor("z", (16,), "int32")),
            (Tensor("a1", (16,), "int32"), Tensor("b", (16,), "int32"), Tensor("c", (16,), "int32")),
            (),
            (
                Operation("Add", ("x", "x"), ("a0",), (), 0),
                Operation("Add", ("y", "y"), ("b",), (), 1),
                Operation("Add", ("z", "z"), ("c",), (), 2),
                Operation("Add", ("a0", "x"), ("a1",), (), 3),
            ),
            (),
        )
        cfg3 = DeploymentConfig(ranks=3, stages=1, search_limit=64)
        seen3 = list(islice(proposals(prog3, cfg3), 64))
        self.assertIn((0, 1, 2, 0), seen3)
        self._assert_legal(prog3, cfg3, _plan(prog3, cfg3, (0, 1, 2, 0)))

        # 1200-node multi-component single-stage graph stays linear and bounded.
        n = 1200
        nodes = tuple(
            Operation("Add", ("x", "x") if i % 3 == 0 else (f"v{i-1}", "x"), (f"v{i}",), (), i)
            for i in range(n)
        )
        prog_big = SemanticProgram(
            "big-comp-1200", 21, (Tensor("x", (16,), "int32"),), (Tensor(f"v{n-1}", (16,), "int32"),), (), nodes, ()
        )
        cfg_big = DeploymentConfig(ranks=2, stages=1, search_limit=8)
        t0 = time.monotonic()
        got_big = list(islice(proposals(prog_big, cfg_big), 8))
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertLessEqual(len(got_big), 8)
        for o in got_big:
            self._assert_legal(prog_big, cfg_big, _plan(prog_big, cfg_big, o))

    def test_deep_chain_iterative_dp_no_recursion_error(self):
        from itertools import islice
        import time

        # 1. Collective-pinned 1052-node chain (previously hit RecursionError in _find_chain).
        n_tail = 1050
        nodes = [
            Operation("all_reduce", ("x0", "x1"), ("a0", "a1"), (("ranks", (0, 1)), ("vectors", 1)), 0),
            Operation("all_reduce", ("a0", "a1"), ("v0", "v0_r"), (("ranks", (2, 3)), ("vectors", 1)), 1),
        ]
        for i in range(1, n_tail + 1):
            nodes.append(Operation("Add", (f"v{i-1}", "x0"), (f"v{i}",), (), i + 1))
        prog = SemanticProgram(
            "deep-pinned-1052", 21,
            (Tensor("x0", (16,), "int32"), Tensor("x1", (16,), "int32")),
            (Tensor(f"v{n_tail}", (16,), "int32"),),
            (), tuple(nodes), (),
        )
        cfg = DeploymentConfig(ranks=4, stages=2, search_limit=4)
        t0 = time.monotonic()
        got = partition(prog, cfg)
        self.assertLess(time.monotonic() - t0, 2.0)
        self._assert_legal(prog, cfg, got)
        self.assertEqual(got.stage[0], 0)
        self.assertEqual(got.stage[1], 1)

        # 2. Unmatched path on 1200-node chain pinned to stage 1 with no stage-0 ancestor terminates cleanly.
        nodes_unmatched = [
            Operation("all_reduce", ("x0", "x1"), ("v0", "v0_r"), (("ranks", (2, 3)), ("vectors", 1)), 0),
        ]
        for i in range(1, 1200):
            nodes_unmatched.append(Operation("Add", (f"v{i-1}", "x0"), (f"v{i}",), (), i))
        prog_un = SemanticProgram(
            "deep-unmatched-1200", 21,
            (Tensor("x0", (16,), "int32"), Tensor("x1", (16,), "int32")),
            (Tensor("v1199", (16,), "int32"),),
            (), tuple(nodes_unmatched), (),
        )
        t0 = time.monotonic()
        with self.assertRaises(CompilationError):
            partition(prog_un, DeploymentConfig(ranks=4, stages=2, search_limit=4))
        self.assertLess(time.monotonic() - t0, 2.0)

        # 3. 1200-node multi-output chain bounded cleanly by search_limit.
        nodes_mo = tuple(
            Operation("Add", ("x" if i == 0 else f"v{i-1}", "x"), (f"v{i}",), (), i)
            for i in range(1200)
        )
        outs_mo = tuple(Tensor(f"v{i}", (16,), "int32") for i in range(1200))
        prog_mo = SemanticProgram("deep-mo-1200", 21, (Tensor("x", (16,), "int32"),), outs_mo, (), nodes_mo, ())
        cfg_mo = DeploymentConfig(ranks=2, stages=2, search_limit=8)
        t0 = time.monotonic()
        got_mo = list(islice(proposals(prog_mo, cfg_mo), 8))
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(len(got_mo), 8)


if __name__ == "__main__":
    unittest.main()
