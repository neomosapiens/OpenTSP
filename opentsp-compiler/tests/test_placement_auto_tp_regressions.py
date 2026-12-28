"""Public regressions for ranks>ops auto TP, returned literal/Constant,
dependency-ordered pipeline cuts inside search_limit=64, and uneven & pure AllToAll.
"""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc import machine
from tspc.contracts import CompilationError, DeploymentConfig, Operation, SemanticProgram, Tensor
from tspc.deployment import load
from tspc.distribution import partition, proposals, verify_plan
from tspc.pipeline import _candidate_io_ranks, compile_onnx


N = h.make_node


def _port(name, shape=(1,), dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def _check_exact(got, want):
    if list(got) != list(want):
        raise AssertionError(f"output order {list(got)} != {list(want)}")
    for k, ref in want.items():
        actual = got[k]
        if (actual.shape, actual.dtype, actual.tobytes()) != (ref.shape, ref.dtype, ref.tobytes()):
            raise AssertionError(
                f"{k}: got ({actual.shape}, {actual.dtype}, {actual.tobytes().hex()}) "
                f"!= want ({ref.shape}, {ref.dtype}, {ref.tobytes().hex()})"
            )


class PlacementAutoTpRegressionsTest(unittest.TestCase):
    def test_one_op_matmul_ranks2_auto_tp(self):
        model = h.make_model(
            h.make_graph(
                [N("MatMul", ["x", "w"], ["y"])],
                "m3_cut",
                [_port("x", [2, 4]), _port("w", [4, 4])],
                [_port("y", [2, 4])],
            ),
            opset_imports=[h.make_opsetid("", 21)],
            ir_version=10,
        )
        onnx.checker.check_model(model, full_check=True)
        x = np.arange(8, dtype=np.float32).reshape(2, 4)
        w = np.arange(16, dtype=np.float32).reshape(4, 4)
        feed = {"x": x, "w": w}
        want = {"y": ReferenceEvaluator(model).run(None, feed)[0]}
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=2, optimize=optimize))
                    with load(dep) as prog:
                        _check_exact(prog.invoke(feed).outputs, want)

    def test_returned_literal_and_constant(self):
        # Unit check on _candidate_io_ranks for used and return-only weights.
        prog = SemanticProgram(
            revision="test-g3",
            opset=18,
            inputs=(Tensor("x", (1,), "float32"),),
            outputs=(Tensor("w", (1,), "float32"), Tensor("u", (1,), "float32"), Tensor("y", (1,), "float32"), Tensor("a", (1,), "float32")),
            values=(),
            nodes=(
                Operation("add", ("x", "w"), ("a",), (), 0),
                Operation("mul", ("a", "x"), ("y",), (), 1),
            ),
            weights=(("w", "deadbeef"), ("u", "cafebabe")),
        )
        cfg = DeploymentConfig(ranks=2)
        plan = partition(prog, cfg)
        verify_plan(prog, cfg, plan)
        in_ranks, out_ranks = _candidate_io_ranks(prog, plan, cfg)
        self.assertEqual(in_ranks, [0])
        self.assertEqual(out_ranks, [0, 0, 1, 0])

        # Public end-to-end ISS check for initializer, Constant, and return-only initializer.
        for case in ("literal", "constant", "return_only"):
            w = nh.from_array(np.array([2.0], np.float32), "w")
            if case == "return_only":
                nodes = [N("Add", ["x", "x"], ["a"]), N("Mul", ["a", "x"], ["y"])]
                inits = [w]
                outputs = [_port("w"), _port("y"), _port("a")]
            elif case == "constant":
                nodes = [N("Constant", [], ["w"], value=w), N("Add", ["x", "w"], ["a"]), N("Mul", ["a", "x"], ["y"])]
                inits = []
                outputs = [_port("w"), _port("y"), _port("a")]
            else:
                nodes = [N("Add", ["x", "w"], ["a"]), N("Mul", ["a", "x"], ["y"])]
                inits = [w]
                outputs = [_port("w"), _port("y"), _port("a")]
            model = h.make_model(
                h.make_graph(nodes, f"g3_{case}", [_port("x")], outputs, inits),
                opset_imports=[h.make_opsetid("", 18)],
                ir_version=10,
            )
            onnx.checker.check_model(model, full_check=True)
            feed = {"x": np.array([3.0], np.float32)}
            want = dict(zip((o.name for o in outputs), ReferenceEvaluator(model).run(None, feed), strict=True))
            for profile in ("mini", "ref"):
                for optimize in (False, True):
                    with self.subTest(case=case, profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                        dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=2, optimize=optimize))
                        with load(dep) as prog_h:
                            _check_exact(prog_h.invoke(feed).outputs, want)

    def test_late_chain_within_default_search_limit(self):
        xs = [f"x{i}" for i in range(10)]
        nodes = tuple(Operation("add", (k, k), (k + "o",), (), i) for i, k in enumerate(xs)) + (
            Operation("add", ("x", "x"), ("a",), (), 10),
            Operation("mul", ("a", "a"), ("b",), (), 11),
            Operation("add", ("b", "b"), ("y",), (), 12),
        )
        prog = SemanticProgram(
            revision="test-g4",
            opset=18,
            inputs=(Tensor("x", (1,), "float32"),) + tuple(Tensor(k, (1,), "float32") for k in xs),
            outputs=(Tensor("y", (1,), "float32"),) + tuple(Tensor(k + "o", (1,), "float32") for k in xs),
            values=(),
            nodes=nodes,
            weights=(),
        )
        cfg = DeploymentConfig(ranks=3, stages=3)
        self.assertEqual(cfg.search_limit, 64)
        # Dependency-informed cut must appear well inside default search_limit=64.
        plan = partition(prog, cfg)
        verify_plan(prog, cfg, plan)
        self.assertEqual(plan.owners[-3:], (0, 1, 2))
        seen = list(proposals(prog, cfg))
        self.assertLess(seen.index(plan.owners), 64)

        # Public end-to-end ISS check + negative late_pin with optimize=True.
        x = np.array([3.0], np.float32)
        feed = {"x": x, **{k: x + i for i, k in enumerate(xs)}}
        o_nodes = [N("Add", [k, k], [k + "o"]) for k in xs]
        chain = [N("Add", ["x", "x"], ["a"]), N("Mul", ["a", "a"], ["b"]), N("Add", ["b", "b"], ["y"])]
        outputs = [_port("y"), *(_port(k + "o") for k in xs)]
        model = h.make_model(
            h.make_graph(o_nodes + chain, "g4_late", [_port("x"), *(_port(k) for k in xs)], outputs),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(model, full_check=True)
        want = dict(zip((o.name for o in outputs), ReferenceEvaluator(model).run(None, feed), strict=True))
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=3, stages=3, optimize=optimize))
                    with load(dep) as prog_h:
                        _check_exact(prog_h.invoke(feed).outputs, want)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                compile_onnx(
                    model,
                    work_dir=td,
                    config=DeploymentConfig(profile="mini", ranks=3, stages=3, optimize=True, owners=(0,) * 4 + (1,) * 3 + (2,) * 3 + (0, 1, 2)),
                )

    def test_all_to_all_uneven_and_uniform(self):
        # Negative: malformed counts rejected.
        bad_prog = SemanticProgram(
            revision="test-g5-bad",
            opset=18,
            inputs=(Tensor("x0", (16,), "float32"), Tensor("x1", (16,), "float32")),
            outputs=(Tensor("y0", (16,), "float32"), Tensor("y1", (16,), "float32")),
            values=(),
            nodes=(Operation("all_to_all", ("x0", "x1"), ("y0", "y1"), (("ranks", (0, 1)), ("counts", (0, 1, 1))), 0),),
            weights=(),
        )
        with self.assertRaises(CompilationError):
            partition(bad_prog, DeploymentConfig(ranks=2))

        for case in ("a2a", "a2a_uniform"):
            for profile in ("mini", "ref"):
                width = machine.load(profile).vlanes
                extra = {"counts": [0, 1, 1, 0]} if case == "a2a" else {"vectors": 1}
                count = 2 if case == "a2a" else 4
                inputs = [_port(f"x{i}", [width]) for i in range(count)]
                outputs = [_port(f"y{i}", [width]) for i in range(count)]
                model = h.make_model(
                    h.make_graph(
                        [N("AllToAll", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1], **extra)],
                        f"g5_{case}",
                        inputs,
                        outputs,
                    ),
                    opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)],
                    ir_version=10,
                )
                onnx.checker.check_model(model, full_check=True)
                feed = {v.name: np.full(width, i + 1, np.float32) for i, v in enumerate(inputs)}
                order = [1, 0] if case == "a2a" else [0, 2, 1, 3]
                want = {v.name: feed[f"x{i}"] for i, v in zip(order, outputs)}
                for optimize in (False, True):
                    with self.subTest(case=case, profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                        dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=2, optimize=optimize))
                        with load(dep) as prog_h:
                            res = prog_h.invoke(feed)
                            _check_exact(res.outputs, want)
                            self.assertTrue(len(res.receives) > 0, "expected real C2C traffic for AllToAll")

    def test_unidirectional_counts_and_manifest_tampers(self):
        from copy import deepcopy
        from tspc.contracts import decode
        from tspc.coordinator import verify_collective_participation

        # Both legitimate unidirectional directions + uneven bidirectional must pass on mini/ref opt=F/T.
        cases = (
            ("fwd_1201", [1, 2, 0, 1], [0, 1, 2, 3]),
            ("rev_1021", [1, 0, 2, 1], [0, 1, 2, 3]),
            ("bi_1211", [1, 2, 1, 1], [0, 3, 1, 2, 4]),
        )
        sample_rec = None
        for tag, counts, order in cases:
            total = sum(counts)
            for profile in ("mini", "ref"):
                width = machine.load(profile).vlanes
                inputs = [_port(f"x{i}", [width]) for i in range(total)]
                outputs = [_port(f"y{i}", [width]) for i in range(total)]
                model = h.make_model(
                    h.make_graph(
                        [N("AllToAll", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1], counts=counts)],
                        f"g5_{tag}", inputs, outputs,
                    ),
                    opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
                )
                onnx.checker.check_model(model, full_check=True)
                feed = {v.name: np.full(width, i + 1, np.float32) for i, v in enumerate(inputs)}
                want = {f"y{i}": feed[f"x{src}"] for i, src in enumerate(order)}
                for optimize in (False, True):
                    with self.subTest(case=tag, profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                        dep = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=2, optimize=optimize))
                        rec = decode(dep.path.read_bytes())
                        sys_man = rec["system"]
                        self.assertIn("collective_participation", sys_man)
                        if sample_rec is None and tag == "fwd_1201" and profile == "mini" and not optimize:
                            sample_rec = rec
                        with load(dep) as prog_h:
                            res = prog_h.invoke(feed)
                            _check_exact(res.outputs, want)
                            self.assertTrue(len(res.receives) > 0)

        # Unproductive explicit zero / self-only AllToAll cases must be rejected.
        for bad_tag, bad_counts in (("zero_r1", [1, 0, 0, 0]), ("zero_r0", [0, 0, 0, 1]), ("self_only", [1, 0, 0, 1])):
            width = machine.load("mini").vlanes
            total = sum(bad_counts)
            inputs = [_port(f"x{i}", [width]) for i in range(total)]
            outputs = [_port(f"y{i}", [width]) for i in range(total)]
            model = h.make_model(
                h.make_graph(
                    [N("AllToAll", [v.name for v in inputs], [v.name for v in outputs], domain="org.opentsp", ranks=[0, 1], counts=bad_counts)],
                    f"g5_{bad_tag}", inputs, outputs,
                ),
                opset_imports=[h.make_opsetid("", 18), h.make_opsetid("org.opentsp", 1)], ir_version=10,
            )
            with self.subTest(bad=bad_tag), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(CompilationError):
                    compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", ranks=2))

        # Single-field manifest tamper negatives against a real emitted fwd_1201 manifest.
        self.assertIsNotNone(sample_rec)
        base_man = sample_rec["system"]
        base_rx = sample_rec["receives"]
        self.assertEqual(verify_collective_participation(base_man, 2, base_rx, ["", ""]), {0, 1})

        # 1. Tamper send_vectors
        t1 = deepcopy(base_man)
        t1["collective_participation"][0]["participants"][0]["send_vectors"] = 99
        with self.assertRaises(CompilationError):
            verify_collective_participation(t1, 2, base_rx, ["", ""])
        # 2. Tamper peer to self
        t2 = deepcopy(base_man)
        t2["collective_participation"][0]["participants"][0]["peers"] = [0]
        with self.assertRaises(CompilationError):
            verify_collective_participation(t2, 2, base_rx, ["", ""])
        # 3. Unbalanced volume (drop recv_vectors)
        t3 = deepcopy(base_man)
        t3["collective_participation"][0]["participants"][1]["recv_vectors"] = 1
        with self.assertRaises(CompilationError):
            verify_collective_participation(t3, 2, base_rx, ["", ""])
        # 4. Missing real C2C receives for claimed volume
        with self.assertRaises(CompilationError):
            verify_collective_participation(base_man, 2, [], ["", ""])
        # 5. Dropped collective_participation alone must fail closed when collective_ops > 0;
        # dropping both (legacy no-provenance manifest) leaves pure-collective rank unproductive.
        t5_only = deepcopy(base_man)
        t5_only.pop("collective_participation")
        with self.assertRaises(CompilationError):
            verify_collective_participation(t5_only, 2, base_rx, ["", ""])
        t5_legacy = deepcopy(t5_only)
        t5_legacy.pop("collective_ops", None)
        self.assertEqual(verify_collective_participation(t5_legacy, 2, base_rx, ["", ""]), set())


if __name__ == "__main__":
    unittest.main()
