"""Regression tests for placement and lowering invariants."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
for path_entry in (HERE, BASE):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from compiler_composite_check import capture, fixtures
from compiler_export_check import archive, replace_json
from compiler_ir_evaluation import tensor as pack
from compiler_onnx_import_check import model, tensor

torch.set_num_threads(1)


def _pack_torch(t):
    if t.dtype == torch.bfloat16:
        return {
            "dtype": "bfloat16",
            "shape": list(t.shape),
            "bytes": t.detach().contiguous().view(torch.uint16).numpy().tobytes().hex(),
        }
    return pack(t.detach().contiguous().numpy())


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


def _parse_args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--driver", type=Path, default=_tool("TSPC_IMPORT", "tspc-import"))
    p.add_argument("--opt", type=Path, default=_tool("TSPC_OPT", "tspc-opt"))
    p.add_argument("--evaluator", type=Path, default=_tool("TSPC_IR_CHECK", "tspc-ir-check"))
    p.add_argument("--binder", type=Path, default=_tool("TSPC_BINDINGS_CHECK", "tspc-bindings-check"))
    known, rest = p.parse_known_args()
    return known, [sys.argv[0], *rest]


ARGS, UNITTEST_ARGV = _parse_args()


def _lower_ir1(blob, *, fmt="onnx", emit_bytecode=True):
    ir0 = subprocess.check_output([str(ARGS.driver), f"--format={fmt}"], input=blob)
    args_opt = [str(ARGS.opt), "--tsp-semantics", "--tsp-structure"]
    if emit_bytecode:
        bc1 = subprocess.check_output([*args_opt, "--emit-bytecode"], input=ir0)
        txt1 = subprocess.check_output([str(ARGS.opt)], input=bc1).decode()
        return ir0, bc1, txt1
    txt1 = subprocess.check_output(args_opt, input=ir0).decode()
    return ir0, txt1


def _eval_ir0_ir1(onnx_model, feeds, tmp_dir, *, bind=None, env=None):
    blob = onnx_model.SerializeToString(deterministic=True)
    ir0 = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=blob)
    opt_sem = [str(ARGS.opt), "--tsp-semantics" + (f"=bind={bind}" if bind else ""), "--emit-bytecode"]
    bc0 = subprocess.check_output(opt_sem, input=ir0)
    bc1 = subprocess.check_output([str(ARGS.opt), "--tsp-structure", "--emit-bytecode"], input=bc0)
    fpath = Path(tmp_dir) / "feeds.json"
    fpath.write_text(json.dumps([pack(v) for v in feeds]))
    run_env = os.environ if env is None else {**os.environ, **env}
    p0 = subprocess.run([str(ARGS.evaluator), str(fpath), "."], input=bc0, capture_output=True, env=run_env)
    p1 = subprocess.run([str(ARGS.evaluator), str(fpath), "."], input=bc1, capture_output=True, env=run_env)
    if p0.returncode != 0:
        raise AssertionError(f"IR-0 eval failed ({p0.returncode}): {p0.stderr.decode(errors='replace')}")
    if p1.returncode != 0:
        raise AssertionError(f"IR-1 eval failed ({p1.returncode}): {p1.stderr.decode(errors='replace')}")
    return json.loads(p0.stdout), json.loads(p1.stdout)


class PlacementLoweringRegressionTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="tspc-place-low-")
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def test_01_port_closure_rejects_unrelated_family_and_leaf_and_verifies_opcodes(self):
        rep = self.tmp / "portclosure.json"
        res = subprocess.run(
            [sys.executable, str(HERE / "compiler_port_closure.py"),
             "--driver", str(ARGS.driver), "--opt", str(ARGS.opt),
             "--binder", str(ARGS.binder), "--report", str(rep)],
            capture_output=True, text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr[-1000:])
        data = json.loads(rep.read_text())
        import compiler_port_closure as pc
        mutated_all = [
            {**row, "family": "tsp_struct.unrelated", "leaf": "unrelated"} if row else row
            for row in data["actual"]
        ]
        self.assertEqual(len(pc.mismatches(data["expected"], mutated_all)), len(data["expected"]))

        # IR-1 verifier must reject unknown opcode `"unrelated"` and cross-family opcodes on tsp_struct.* ops.
        cases = [
            ("ReduceSum", model([h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
                                [tensor("x", [2, 3])], [tensor("y", [])]), 'opcode = "sum"', 'opcode = "unrelated"'),
            ("ReduceSumWrongFamily", model([h.make_node("ReduceSum", ["x"], ["y"], keepdims=0)],
                                           [tensor("x", [2, 3])], [tensor("y", [])]), 'opcode = "sum"', 'opcode = "batch_product"'),
            ("MatMul", model([h.make_node("MatMul", ["a", "b"], ["y"])],
                             [tensor("a", [2, 3]), tensor("b", [3, 4])], [tensor("y", [2, 4])]),
             'opcode = "batch_product"', 'opcode = "unrelated"'),
            ("MaxPool", model([h.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2])],
                              [tensor("x", [1, 1, 4, 4])], [tensor("y", [1, 1, 3, 3])]),
             'opcode = "window_max"', 'opcode = "unrelated"'),
            ("Reshape", model([h.make_node("Reshape", ["x", "s"], ["y"])],
                              [tensor("x", [2, 3])], [tensor("y", [3, 2])],
                              constants=[onnx.numpy_helper.from_array(np.array([3, 2], np.int64), "s")]),
             'opcode = "linear"', 'opcode = "unrelated"'),
        ]
        for label, g, old, new in cases:
            _, txt1 = _lower_ir1(g.SerializeToString(deterministic=True), emit_bytecode=False)
            self.assertIn(old, txt1, f"{label} missing expected opcode {old}")
            bad = subprocess.run([str(ARGS.opt)], input=txt1.replace(old, new, 1), capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0, f"verifier accepted bogus opcode mutation for {label} ({old} -> {new})")
            self.assertRegex(bad.stderr, r"'tsp_struct\.(fold|contract|window|reindex)' op",
                             f"op verifier let {label} ({old} -> {new}) pass to module check: {bad.stderr[:240]}")

        # AttentionOp region names and yield arity must also be verified (TensorProgram.cpp:393).
        score_body = h.make_graph(
            [h.make_node("Add", ["s", "s"], ["s_out"])],
            "score_mod", [tensor("s", [1, 1, 2, 2])], [tensor("s_out", [1, 1, 2, 2])],
        )
        g_flex = model(
            [h.make_node("FlexAttention", ["q", "k", "v"], ["y"], domain="ai.onnx.preview", score_mod=score_body)],
            [tensor("q", [1, 1, 2, 4]), tensor("k", [1, 1, 2, 4]), tensor("v", [1, 1, 2, 4])],
            [tensor("y", [1, 1, 2, 4])],
        )
        g_flex.opset_import.extend([h.make_opsetid("ai.onnx.preview", 1)])
        _, flex_txt = _lower_ir1(g_flex.SerializeToString(deterministic=True), emit_bytecode=False)
        self.assertIn('region_names = ["score_mod"]', flex_txt)
        bad_reg = subprocess.run(
            [str(ARGS.opt)], input=flex_txt.replace('region_names = ["score_mod"]', 'region_names = ["bogus_mod"]', 1),
            capture_output=True, text=True,
        )
        self.assertNotEqual(bad_reg.returncode, 0, "AttentionOp verifier accepted invalid region_names")
        self.assertIn("'tsp_struct.attention' op", bad_reg.stderr,
                      f"AttentionOp verifier let invalid region_names pass: {bad_reg.stderr[:240]}")
        bad_yield = re.sub(
            r'"tsp_struct\.yield"\((%[^)]+)\) : \((tensor<[^>]+>)\) -> \(\)',
            r'"tsp_struct.yield"(\1, \1) : (\2, \2) -> ()',
            flex_txt, count=1,
        )
        self.assertNotEqual(bad_yield, flex_txt)
        bad_y = subprocess.run([str(ARGS.opt)], input=bad_yield, capture_output=True, text=True)
        self.assertNotEqual(bad_y.returncode, 0, "AttentionOp verifier accepted wrong yield arity")
        self.assertIn("'tsp_struct.attention' op", bad_y.stderr,
                      f"AttentionOp verifier let wrong yield arity pass: {bad_y.stderr[:240]}")

    def test_02_closure_guard_complements_enforced(self):
        g = model(
            [h.make_node("Gather", ["x", "idx"], ["y"], axis=0)],
            [tensor("x", [4, 3]), tensor("idx", [2], T.INT64)],
            [tensor("y", [2, 3])],
        )
        _, txt1 = _lower_ir1(g.SerializeToString(deterministic=True), emit_bytecode=False)
        self.assertIn('"gather-index"', txt1)
        m = re.search(r'guards = \[(.*?)\]', txt1)
        self.assertIsNotNone(m)
        self.assertIn("gather-index", m.group(1))
        # The tsp_struct.indexed node closure must explicitly carry the guard and its trap complement.
        self.assertIn('"guard:gather-index"', txt1, "structured closure missing active guard alternative")
        self.assertIn('"complement:trap-gather-index"', txt1, "structured closure missing trap complement alternative")
        dropped = txt1.replace(', "complement:trap-gather-index"', "", 1)
        self.assertNotEqual(dropped, txt1)
        bad = subprocess.run([str(ARGS.opt)], input=dropped, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1, f"dropped guard complement was not rejected: {bad.stderr}")
        self.assertIn("structured closure", bad.stderr)

    def test_02b_every_guard_traps_in_execution(self):
        """Run each guarded alternative: an input that satisfies the guard, and one that takes its complement."""
        F, I = T.FLOAT, T.INT64

        def port(name, shape, kind=F):
            return h.make_tensor_value_info(name, kind, shape)

        def ones(*shape):
            return pack(np.ones(shape, np.float32))

        def ints(*values):
            return pack(np.array(values, np.int64))

        seq = h.make_tensor_sequence_value_info("s", F, None)
        maybe = h.make_value_info("o", h.make_optional_type_proto(h.make_tensor_type_proto(F, [2])))
        two = {"sequence": [ones(2), ones(2)]}
        # Only a runtime shape of unknown length leaves the rank open.
        shaped, shape = h.make_node("Reshape", ["flat", "s"], ["x"]), [port("flat", ["N"]), port("s", ["R"], I)]
        rank = {"gather-shape": 2, "equal-sequence-shapes": 2, "sequence-shape": 2, "topk-length": 2, "concat": 2,
                "reshape-product": 2, "gather-index": 2, "rank-axis": 2, "rank-nonempty": 2}
        cases = {
            "gather-index": ([h.make_node("Gather", ["x", "i"], ["y"])], [port("x", [4, 3]), port("i", [1], I)],
                             [ones(4, 3), ints(-4)], [ones(4, 3), ints(4)]),
            "gather-shape": ([shaped, h.make_node("Gather", ["x", "i"], ["y"], axis=1)], [*shape, port("i", [1], I)],
                             [ones(12), ints(4, 3), ints(2)], [ones(12), ints(12), ints(0)]),
            "topk-length": ([h.make_node("TopK", ["x", "k"], ["y", "z"])], [port("x", [2, 3]), port("k", [1], I)],
                            [ones(2, 3), ints(3)], [ones(2, 3), ints(4)]),
            "rank-axis": ([shaped, h.make_node("ArgMax", ["x"], ["y"], axis=1)], shape,
                          [ones(6), ints(2, 3)], [ones(6), ints(6)]),
            "rank-nonempty": ([h.make_node("ArgMax", ["x"], ["y"], axis=1)], [port("x", [2, "N"])],
                              [ones(2, 1)], [ones(2, 0)]),
            "broadcast": ([h.make_node("Add", ["x", "w"], ["y"])], [port("x", ["N"]), port("w", ["M"])],
                          [ones(3), ones(1)], [ones(3), ones(2)]),
            "concat": ([h.make_node("Concat", ["x", "w"], ["y"], axis=0)], [port("x", [1, "N"]), port("w", [2, "M"])],
                       [ones(1, 3), ones(2, 3)], [ones(1, 3), ones(2, 4)]),
            "equal-sequence-shapes": (
                [h.make_node("SequenceConstruct", ["x", "w"], ["q"]),
                 h.make_node("ConcatFromSequence", ["q"], ["y"], axis=0, new_axis=1)],
                [port("x", ["N"]), port("w", ["M"])], [ones(3), ones(3)], [ones(3), ones(4)]),
            "sequence-shape": ([h.make_node("ConcatFromSequence", ["s"], ["y"], axis=0, new_axis=1)], [seq],
                               [two], [{"sequence": [ones(2), ones(3)]}]),
            "sequence-position": ([h.make_node("SequenceAt", ["s", "i"], ["y"])], [seq, port("i", [], I)],
                                  [two, pack(np.int64(-2))], [two, pack(np.int64(2))]),
            "optional-present": ([h.make_node("OptionalGetElement", ["o"], ["y"])], [maybe],
                                 [{"optional": ones(2)}], [{"optional": None}]),
            "reshape-product": ([h.make_node("Reshape", ["x", "i"], ["y"])], [port("x", ["N"]), port("i", [2], I)],
                                [ones(6), ints(2, -1)], [ones(5), ints(2, -1)]),
        }
        path, wrong = self.tmp / "guard.json", []
        for rule, (nodes, ports, valid, invalid) in cases.items():
            dims = [f"D{i}" for i in range(rank.get(rule, 1))]
            outputs = [port("y", dims, I if nodes[-1].op_type == "ArgMax" else F)]
            if nodes[-1].op_type == "TopK":
                outputs.append(port("z", dims, I))
            blob = model(nodes, ports, outputs, version=18).SerializeToString(deterministic=True)
            _, bc1, text = _lower_ir1(blob)
            ir0 = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=blob)
            bc0 = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--emit-bytecode"], input=ir0)
            with self.subTest(rule=rule):
                self.assertIn(f'"guard:{rule}", "complement:trap-{rule}"', text)
                for level, code, mode in ((0, bc0, "mandatory"), (1, bc1, "mandatory"), (1, bc1, "selected")):
                    for feeds, good in ((valid, True), (invalid, False)):
                        path.write_text(json.dumps(feeds))
                        p = subprocess.run([str(ARGS.evaluator), str(path), "."], input=code, capture_output=True,
                                           env={**os.environ, "TSPC_CHECK_MODE": mode})
                        stopped = p.returncode == 1 and not p.stdout and p.stderr.strip()
                        if (p.returncode == 0) != good or (not good and not stopped):
                            wrong.append((rule, level, mode, good, p.returncode, p.stderr.decode()[:120]))
        self.assertEqual(wrong, [], "guards that do not decide the execution")

        # A reshape shares its storage or copies. Both are valid, and an update shows which one happened.
        class Update(torch.nn.Module):
            def forward(self, x):
                x.transpose(0, 1).reshape(-1).add_(1.0)
                return x + 0

        rows = torch.export.Dim("rows", min=1, max=9)
        program = torch.export.export(Update(), (torch.zeros(4, 3),), dynamic_shapes=({0: rows},), strict=False)
        _, bc1, text = _lower_ir1(archive(program), fmt="export")
        self.assertIn('"guard:reshape-storage", "complement:copy-reshape-storage"', text)
        for n in (1, 4):
            x = torch.arange(3.0 * n).reshape(n, 3)
            path.write_text(json.dumps([pack(x.numpy())]))
            p = subprocess.run([str(ARGS.evaluator), str(path), "."], input=bc1, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr.decode(errors="replace"))
            self.assertEqual(json.loads(p.stdout)["outputs"], [pack(Update()(x).numpy())], n)

    def test_03_recursive_provider_isolation_traps_child_decompositions(self):
        # 1. Softmax 4-step tsp_struct.fold decomposition must honor optional-provider isolation & trap under mandatory.
        g_sm = model([h.make_node("Softmax", ["x"], ["y"], axis=1)], [tensor("x", [2, 4])], [tensor("y", [2, 4])], version=21)
        x_sm = np.array([[1.0, 2.0, 0.5, -1.0], [0.0, 0.0, 0.0, 0.0]], np.float32)
        blob_sm = g_sm.SerializeToString(deterministic=True)
        _, bc1_sm, _ = _lower_ir1(blob_sm)
        f_sm = self.tmp / "sm.json"
        f_sm.write_text(json.dumps([pack(x_sm)]))

        p_sel = subprocess.run(
            [str(ARGS.evaluator), str(f_sm), "."], input=bc1_sm, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "selected", "TSPC_CHECK_TRAP": "0"},
        )
        self.assertEqual(p_sel.returncode, 0, p_sel.stderr.decode(errors="replace"))
        d_sel = json.loads(p_sel.stdout)
        self.assertTrue(any(r.get("optional") and r.get("provider") != "mandatory" for r in d_sel["dispatch"]),
                        f"Softmax selected mode never engaged an optional step provider: {d_sel['dispatch']}")

        p_trap = subprocess.run(
            [str(ARGS.evaluator), str(f_sm), "."], input=bc1_sm, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1", "TSPC_CHECK_FAULT": "optional:step:1"},
        )
        self.assertNotEqual(p_trap.returncode, 0, "mandatory trap failed to catch optional child step on Softmax")
        self.assertIn(b"disabled provider", p_trap.stderr)

        # The trap holds against a policy that allows optional providers, and only when one is requested.
        for code, want in ((bc1_sm, 1), (_lower_ir1(model(
                [h.make_node("Neg", ["x"], ["y"])], [tensor("x", [2, 4])], [tensor("y", [2, 4])], version=21,
        ).SerializeToString(deterministic=True))[1], 0)):
            p = subprocess.run([str(ARGS.evaluator), str(f_sm), "."], input=code, capture_output=True,
                               env={**os.environ, "TSPC_CHECK_MODE": "selected", "TSPC_CHECK_TRAP": "1"})
            self.assertEqual(p.returncode, want, p.stderr.decode(errors="replace"))
            self.assertEqual(b"disabled provider normalize-" in p.stderr, bool(want))
        # The optional implementations are separate code. They have to return the same bits, exceptional values too.
        special = np.array([[np.nan, 1, -0.0, 3], [np.inf, -np.inf, 2, 0], [88, -104, 1e-45, 7]], np.float32)
        for op, version, shape, axis in (("Softmax", 11, [3, 2, 2], 1), ("Softmax", 21, [3, 2, 2], 1),
                                         ("Softmax", 21, [3, 4], 0), ("LogSoftmax", 21, [3, 4], -1)):
            x = special.reshape(shape)
            _, code, _ = _lower_ir1(model([h.make_node(op, ["x"], ["y"], axis=axis)], [tensor("x", shape)],
                                          [tensor("y", shape)], version=version).SerializeToString(deterministic=True))
            f_sm.write_text(json.dumps([pack(x)]))
            seen = [json.loads(subprocess.run(
                [str(ARGS.evaluator), str(f_sm), "."], input=code, capture_output=True, check=True,
                env={**os.environ, "TSPC_CHECK_MODE": mode}).stdout) for mode in ("mandatory", "selected")]
            steps = [[{k: v for k, v in r.items() if k not in ("provider", "optional")} for r in d["dispatch"]]
                     for d in seen]
            self.assertEqual(steps[0], steps[1], (op, version, shape, axis))

        # 2. Serving composite (state_write) must trap optional stage attempt when mandatory.
        mod_sw, inps_sw = capture("opentsp", "state_write", fixtures()["state_write"])
        pt2_sw = self.tmp / "sw.pt2"
        pt2_sw.write_bytes(archive(torch.export.export(mod_sw, inps_sw, strict=False)))
        _, bc1_sw, _ = _lower_ir1(pt2_sw.read_bytes(), fmt="export")
        f_sw = self.tmp / "sw.json"
        f_sw.write_text(json.dumps([_pack_torch(t) for t in inps_sw]))
        p_sw_trap = subprocess.run(
            [str(ARGS.evaluator), str(f_sw), "."], input=bc1_sw, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1", "TSPC_CHECK_FAULT": "optional:stage:1"},
        )
        self.assertNotEqual(p_sw_trap.returncode, 0, "mandatory trap failed on ServingOp stage")
        self.assertIn(b"disabled provider", p_sw_trap.stderr)

        # 3. MapOp beyond add (Mul + Relu contiguous f32): selected engages optional provider and matches mandatory.
        g_map = model(
            [h.make_node("Mul", ["a", "b"], ["m"]), h.make_node("Relu", ["m"], ["y"])],
            [tensor("a", [4]), tensor("b", [4])], [tensor("y", [4])], version=18,
        )
        _, bc1_map, _ = _lower_ir1(g_map.SerializeToString(deterministic=True))
        f_map = self.tmp / "map.json"
        f_map.write_text(json.dumps([pack(np.array([-1.0, 2.0, -3.0, 4.0], np.float32)),
                                     pack(np.array([2.0, 3.0, 4.0, 5.0], np.float32))]))
        p_map_m = subprocess.run(
            [str(ARGS.evaluator), str(f_map), "."], input=bc1_map, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1"},
        )
        p_map_s = subprocess.run(
            [str(ARGS.evaluator), str(f_map), "."], input=bc1_map, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "selected", "TSPC_CHECK_TRAP": "0"},
        )
        self.assertEqual(p_map_m.returncode, 0)
        self.assertEqual(p_map_s.returncode, 0)
        dm, ds = json.loads(p_map_m.stdout), json.loads(p_map_s.stdout)
        self.assertEqual(dm["outputs"], ds["outputs"])
        self.assertTrue(any(r.get("optional") and r.get("provider") != "mandatory" for r in ds["dispatch"]),
                        f"Mul/Relu selected mode did not engage optional provider: {ds['dispatch']}")
        p_map_t = subprocess.run(
            [str(ARGS.evaluator), str(f_map), "."], input=bc1_map, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1", "TSPC_CHECK_FAULT": "optional:0"},
        )
        self.assertNotEqual(p_map_t.returncode, 0)
        self.assertIn(b"disabled provider", p_map_t.stderr)

        # 4. Recursive isolation through If-branch + local helper func.call containing Softmax.
        fn_sm = h.make_function(
            "test.local", "sm_helper", ["x"], ["y"],
            [h.make_node("Softmax", ["x"], ["y"], axis=1)],
            [h.make_opsetid("", 21)],
        )
        then_g = h.make_graph(
            [h.make_node("sm_helper", ["x"], ["y_t"], domain="test.local")],
            "then", [], [tensor("y_t", [2, 4])],
        )
        else_g = h.make_graph(
            [h.make_node("Identity", ["x"], ["y_e"])],
            "else", [], [tensor("y_e", [2, 4])],
        )
        g_rec = model(
            [h.make_node("If", ["cond"], ["out"], then_branch=then_g, else_branch=else_g)],
            [tensor("cond", [], T.BOOL), tensor("x", [2, 4])],
            [tensor("out", [2, 4])], version=21,
        )
        g_rec.functions.extend([fn_sm])
        g_rec.opset_import.extend([h.make_opsetid("test.local", 1)])
        _, bc1_rec, _ = _lower_ir1(g_rec.SerializeToString(deterministic=True))
        f_rec = self.tmp / "rec.json"
        f_rec.write_text(json.dumps([pack(np.array(True, np.bool_)), pack(x_sm)]))
        p_rec_ok = subprocess.run(
            [str(ARGS.evaluator), str(f_rec), "."], input=bc1_rec, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1"},
        )
        self.assertEqual(p_rec_ok.returncode, 0, p_rec_ok.stderr.decode(errors="replace"))
        p_rec_trap = subprocess.run(
            [str(ARGS.evaluator), str(f_rec), "."], input=bc1_rec, capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": "mandatory", "TSPC_CHECK_TRAP": "1", "TSPC_CHECK_FAULT": "optional:step:0"},
        )
        self.assertNotEqual(p_rec_trap.returncode, 0, "recursive mandatory trap missed nested func.call inside If")
        self.assertIn(b"disabled provider", p_rec_trap.stderr)

    def test_04_ir1_replay_rejects_duplicated_and_unbound_observations(self):
        import compiler_ir1_replay as replay
        fake_args = types.SimpleNamespace(driver="d", opt="o", evaluator="e")

        def make_sub(scenario):
            def fake_run(cmd, env=None, capture_output=True):
                work = Path(env["TSPC_IR1_OBSERVATIONS"])
                mode = env["TSPC_CHECK_MODE"]
                rep_idx = cmd.index("--report") + 1
                report_path = Path(cmd[rep_idx])
                report_path.write_text(json.dumps([
                    {"id": "A", "matched": True},
                    {"id": "B", "matched": True},
                ]))
                base_obs = {
                    "code": 0, "mode": mode,
                    "source": "a" * 64, "structured": "b" * 64, "feeds": "c" * 64,
                }
                if scenario == "empty-dup":
                    for i in range(2):
                        (work / f"{i}.json").write_text(json.dumps({**base_obs, "outputs": []}))
                elif scenario == "nonempty-dup":
                    full = {
                        **base_obs,
                        "outputs": [{"dtype": "float32", "shape": [1], "bytes": "0000803f"}],
                        "trace": [{"op": "Add", "results": [{"dtype": "float32", "shape": [1], "bytes": "0000803f"}]}],
                        "dispatch": [{"node": 0, "step": 0, "opcode": "add", "optional": False, "provider": "mandatory"}],
                    }
                    for i in range(2):
                        (work / f"{i}.json").write_text(json.dumps(full))
                elif scenario == "mandatory-optional":
                    for i in range(2):
                        full = {
                            **base_obs, "source": chr(97 + i) * 64,
                            "outputs": [{"dtype": "float32", "shape": [1], "bytes": "0000803f"}],
                            "trace": [{"op": "Add", "results": [{"dtype": "float32", "shape": [1], "bytes": "0000803f"}]}],
                            "dispatch": [{"node": 0, "step": 0, "opcode": "add",
                                          "optional": (mode == "mandatory"),
                                          "provider": "fast" if mode == "mandatory" else "mandatory"}],
                        }
                        (work / f"{i}.json").write_text(json.dumps(full))
                elif scenario == "cross-mode-diverge":
                    val = "0000803f" if mode == "mandatory" else "00000040"
                    for i in range(2):
                        full = {
                            **base_obs, "source": chr(97 + i) * 64,
                            "outputs": [{"dtype": "float32", "shape": [1], "bytes": val}],
                            "trace": [{"op": "Add", "results": [{"dtype": "float32", "shape": [1], "bytes": val}]}],
                            "dispatch": [{"node": 0, "step": 0, "opcode": "add", "optional": False, "provider": "mandatory"}],
                        }
                        (work / f"{i}.json").write_text(json.dumps(full))
                return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
            return fake_run

        for scen in ("empty-dup", "nonempty-dup", "mandatory-optional", "cross-mode-diverge"):
            with mock.patch.object(replay.subprocess, "run", side_effect=make_sub(scen)):
                row = replay.run("probe", "unused.py", 2, fake_args)
                self.assertFalse(row["matched"], f"replay wrapper accepted invalid scenario {scen}")

    def test_04b_ir1_replay_binds_the_real_ranking_executions(self):
        """Forged copies of the 28 real executions, beside the unchanged real report."""
        import compiler_ir1_replay as replay
        real_run, real = subprocess.run, {}
        args = types.SimpleNamespace(driver=ARGS.driver, opt=ARGS.opt, evaluator=ARGS.evaluator)

        def record(cmd, env=None, capture_output=True):
            result = real_run(cmd, env=env, capture_output=True)
            folder = Path(env["TSPC_IR1_OBSERVATIONS"])
            real[env["TSPC_CHECK_MODE"]] = (result, Path(cmd[cmd.index("--report") + 1]).read_text(),
                                            [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))])
            return result

        with mock.patch.object(replay.subprocess, "run", side_effect=record):
            self.assertTrue(replay.run("ranking", "compiler_ranking_check.py", 28, args)["matched"])

        def identity(text):
            return sha256(text.encode()).hexdigest()

        def forged(change):
            def run(cmd, env=None, capture_output=True):
                mode, folder = env["TSPC_CHECK_MODE"], Path(env["TSPC_IR1_OBSERVATIONS"])
                result, report, records = real[mode]
                Path(cmd[cmd.index("--report") + 1]).write_text(report)
                for i, item in enumerate(change(mode, json.loads(json.dumps(records)))):
                    (folder / f"{i:03}.json").write_text(json.dumps(item))
                return result
            with mock.patch.object(replay.subprocess, "run", side_effect=run):
                return replay.run("ranking", "compiler_ranking_check.py", 28, args)["matched"]

        def each(edit):
            return lambda mode, records: [r | edit(mode, i, r) for i, r in enumerate(records)]

        one = {"dtype": "float32", "shape": [], "bytes": "0000803f"}
        attacks = {
            "one execution 28 times": lambda mode, records: [
                records[0] | ({"structured": identity(str(i))} if i else {}) for i in range(28)],
            "other programs in each mode": each(lambda mode, i, r: {
                "source": identity(f"{mode}{i}s"), "structured": identity(f"{mode}{i}t")}),
            "other structured programs": each(lambda mode, i, r: {"structured": identity(f"{i}")}),
            "one output everywhere": each(lambda mode, i, r: {"outputs": [one]}),
            "a changed trace": each(lambda mode, i, r: {"trace": r["trace"][:-1] + [r["trace"][-1] | {"op": "Sort"}]}),
            "other inputs": each(lambda mode, i, r: {"feeds": identity(f"{i}")}),
            "a changed dispatch": each(lambda mode, i, r: {"dispatch": r["dispatch"] * 2}),
        }
        self.assertTrue(forged(lambda mode, records: records))
        accepted = [name for name, change in attacks.items() if forged(change)]
        self.assertEqual(accepted, [], "accepted forged replays")

    def test_05_f64_bf16_min_max_signed_zero_tie_matches_opentsp_spec(self):
        # OpenTSP-spec symmetric signed-zero total order (-0.0 < +0.0) across F16/BF16/F32/F64
        # (replaces prior NumPy 2.3.5 operand-order-dependent tie-first/tie-last expectation).
        for op, exp_z, exp_r in (
            ("Min", np.array([-0.0, -0.0], dtype=np.float64), np.array([-np.inf, -np.inf], dtype=np.float64)),
            ("Max", np.array([+0.0, +0.0], dtype=np.float64), np.array([+np.inf, +np.inf], dtype=np.float64)),
        ):
            x64 = np.array([-0.0, +0.0], dtype=np.float64)
            y64 = np.array([+0.0, -0.0], dtype=np.float64)
            g = model(
                [h.make_node(op, ["x", "y"], ["m"]), h.make_node("Reciprocal", ["m"], ["z"])],
                [tensor("x", [2], T.DOUBLE), tensor("y", [2], T.DOUBLE)],
                [tensor("m", [2], T.DOUBLE), tensor("z", [2], T.DOUBLE)],
                version=18,
            )
            onnx.checker.check_model(g, full_check=True)
            expected = [pack(exp_z), pack(exp_r)]
            o0, o1 = _eval_ir0_ir1(g, [x64, y64], self.tmp)
            self.assertEqual(o0["outputs"], expected, f"IR-0 {op}(f64) signed-zero tie mismatch")
            self.assertEqual(o1["outputs"], expected, f"IR-1 {op}(f64) signed-zero tie mismatch")

        for name, dt, code in [
            ("f16", np.float16, T.FLOAT16),
            ("bf16", ml_dtypes.bfloat16, T.BFLOAT16),
            ("f32", np.float32, T.FLOAT),
            ("f64", np.float64, T.DOUBLE),
        ]:
            x = np.array([-0.0, +0.0], dtype=dt)
            y = np.array([+0.0, -0.0], dtype=dt)
            for op, zval in (("Min", -0.0), ("Max", +0.0)):
                g = model(
                    [h.make_node(op, ["x", "y"], ["z"])],
                    [tensor("x", [2], code), tensor("y", [2], code)],
                    [tensor("z", [2], code)],
                    version=18,
                )
                expected = [pack(np.array([zval, zval], dtype=dt))]
                o0, o1 = _eval_ir0_ir1(g, [x, y], self.tmp)
                self.assertEqual(o0["outputs"], expected, f"IR-0 {op}({name}) signed-zero mismatch")
                self.assertEqual(o1["outputs"], expected, f"IR-1 {op}({name}) signed-zero mismatch")

    def test_06_nan_propagation_and_tie_break_semantics(self):
        # 1. Clip with NaN in lo or hi bound.
        for lo_val, hi_val in [(np.nan, 1.0), (0.0, np.nan)]:
            g = model(
                [h.make_node("Clip", ["x", "lo", "hi"], ["y"])],
                [tensor("x", [1]), tensor("lo", []), tensor("hi", [])],
                [tensor("y", [1])], version=18,
            )
            feeds = [np.array([0.5], np.float32), np.asarray(lo_val, np.float32), np.asarray(hi_val, np.float32)]
            ref = ReferenceEvaluator(g).run(None, dict(zip(["x", "lo", "hi"], feeds)))[0]
            o0, o1 = _eval_ir0_ir1(g, feeds, self.tmp)
            for tag, out in (("IR-0", o0), ("IR-1", o1)):
                got = np.frombuffer(bytes.fromhex(out["outputs"][0]["bytes"]), np.float32)
                self.assertTrue(np.all(np.isnan(got)) and np.all(np.isnan(ref)), f"{tag} Clip dropped NaN bound")

        # 2. ArgMax / ArgMin select_last_index with NaN.
        xnan = np.array([1.0, np.nan, 2.0, np.nan], dtype=np.float32)
        for op in ("ArgMax", "ArgMin"):
            for sel_last in (0, 1):
                g = model(
                    [h.make_node(op, ["x"], ["y"], axis=0, keepdims=0, select_last_index=sel_last)],
                    [tensor("x", [4])], [tensor("y", [], T.INT64)], version=18,
                )
                ref = ReferenceEvaluator(g).run(None, {"x": xnan})[0]
                o0, o1 = _eval_ir0_ir1(g, [xnan], self.tmp)
                self.assertEqual(o0["outputs"], [pack(ref)], f"IR-0 {op} last={sel_last}")
                self.assertEqual(o1["outputs"], [pack(ref)], f"IR-1 {op} last={sel_last}")

        # 3. Hardmax + Softmax with NaN.
        g_hm = model([h.make_node("Hardmax", ["x"], ["y"], axis=0)], [tensor("x", [4])], [tensor("y", [4])], version=18)
        ref_hm = ReferenceEvaluator(g_hm).run(None, {"x": xnan})[0]
        o0_hm, o1_hm = _eval_ir0_ir1(g_hm, [xnan], self.tmp)
        self.assertEqual(o0_hm["outputs"], [pack(ref_hm)])
        self.assertEqual(o1_hm["outputs"], [pack(ref_hm)])

        g_sm = model([h.make_node("Softmax", ["x"], ["y"], axis=0)], [tensor("x", [4])], [tensor("y", [4])], version=18)
        o0_sm, o1_sm = _eval_ir0_ir1(g_sm, [xnan], self.tmp)
        for tag, out in (("IR-0", o0_sm), ("IR-1", o1_sm)):
            arr = np.frombuffer(bytes.fromhex(out["outputs"][0]["bytes"]), np.float32)
            self.assertTrue(np.all(np.isnan(arr)), f"{tag} Softmax dropped NaN")
        step0 = o1_sm["dispatch"][0]
        self.assertEqual(step0["opcode"], "maximum")
        s0_arr = np.frombuffer(bytes.fromhex(step0["results"][0]["bytes"]), np.float32)
        self.assertTrue(np.all(np.isnan(s0_arr)), "Softmax maximum step dropped NaN")

        # 4. Attention / FlexAttention with NaN score must propagate NaN.
        score_body = h.make_graph(
            [h.make_node("Add", ["s", "s"], ["s_out"])],
            "score_mod", [tensor("s", [1, 1, 2, 2])], [tensor("s_out", [1, 1, 2, 2])],
        )
        g_fa = model(
            [h.make_node("FlexAttention", ["q", "k", "v"], ["y"], domain="ai.onnx.preview", score_mod=score_body)],
            [tensor("q", [1, 1, 2, 2]), tensor("k", [1, 1, 2, 2]), tensor("v", [1, 1, 2, 2])],
            [tensor("y", [1, 1, 2, 2])],
        )
        g_fa.opset_import.extend([h.make_opsetid("ai.onnx.preview", 1)])
        q_fa = np.array([[[[1.0, 0.0], [0.0, np.nan]]]], np.float32)
        k_fa = np.array([[[[1.0, 0.0], [0.0, 1.0]]]], np.float32)
        v_fa = np.ones((1, 1, 2, 2), np.float32)
        o0_fa, o1_fa = _eval_ir0_ir1(g_fa, [q_fa, k_fa, v_fa], self.tmp)
        for tag, out in (("IR-0", o0_fa), ("IR-1", o1_fa)):
            arr = np.frombuffer(bytes.fromhex(out["outputs"][0]["bytes"]), np.float32).reshape(1, 1, 2, 2)
            self.assertTrue(np.all(np.isnan(arr[:, :, 1, :])), f"{tag} FlexAttention dropped NaN score")

        g_att = model(
            [h.make_node("Attention", ["q", "k", "v"], ["y"], q_num_heads=1, kv_num_heads=1)],
            [tensor("q", [1, 2, 2]), tensor("k", [1, 2, 2]), tensor("v", [1, 2, 2])],
            [tensor("y", [1, 2, 2])], version=23,
        )
        o0_att, o1_att = _eval_ir0_ir1(g_att, [q_fa[0], k_fa[0], v_fa[0]], self.tmp)
        for tag, out in (("IR-0", o0_att), ("IR-1", o1_att)):
            arr = np.frombuffer(bytes.fromhex(out["outputs"][0]["bytes"]), np.float32).reshape(1, 2, 2)
            self.assertTrue(np.all(np.isnan(arr[:, 1, :])), f"{tag} Attention dropped NaN logit")

        # 5. Serving paged_attention_masked with NaN bias must propagate NaN.
        q_pa, pool_pa, _, page_pa, lens_pa, _, page_size = fixtures()["paged_attention_masked"]
        mask_nan = torch.zeros(1, 8, dtype=torch.float32)
        mask_nan[0, 4] = float("nan")
        mod_pam, inps_pam = capture(
            "opentsp", "paged_attention_masked", (q_pa, pool_pa, pool_pa, page_pa, lens_pa, mask_nan, page_size)
        )
        blob_pam = archive(torch.export.export(mod_pam, inps_pam, strict=False))
        ir0_pam, bc1_pam, _ = _lower_ir1(blob_pam, fmt="export")
        bc0_pam = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--emit-bytecode"], input=ir0_pam)
        f_pam = self.tmp / "pam_nan.json"
        f_pam.write_text(json.dumps([_pack_torch(t) for t in inps_pam]))
        p0_pam = subprocess.run([str(ARGS.evaluator), str(f_pam), "."], input=bc0_pam, capture_output=True)
        p1_pam = subprocess.run([str(ARGS.evaluator), str(f_pam), "."], input=bc1_pam, capture_output=True)
        self.assertEqual(p0_pam.returncode, 0, p0_pam.stderr.decode(errors="replace"))
        self.assertEqual(p1_pam.returncode, 0, p1_pam.stderr.decode(errors="replace"))
        for tag, proc in (("IR-0", p0_pam), ("IR-1", p1_pam)):
            arr = np.frombuffer(bytes.fromhex(json.loads(proc.stdout)["outputs"][0]["bytes"]), np.float32)
            self.assertTrue(np.all(np.isnan(arr)), f"{tag} paged_attention_masked dropped NaN bias: {arr}")

    def test_07_reference_exact_i64_f32_sum_and_serving_dtypes(self):
        # 1. Exact 64-bit integer arithmetic beyond 64-bit long double significand.
        int_cases = [
            ("Mul", T.INT64, np.array([(1 << 50) + 1, (1 << 31) + 3], np.int64),
             np.array([(1 << 50) + 3, (1 << 31) + 5], np.int64)),
            ("Add", T.UINT64, np.array([(1 << 63) + 1], np.uint64),
             np.array([(1 << 63)], np.uint64)),
        ]
        for op, dtype_code, a_val, b_val in int_cases:
            shape = list(a_val.shape)
            g = model(
                [h.make_node(op, ["a", "b"], ["y"])],
                [tensor("a", shape, dtype_code), tensor("b", shape, dtype_code)],
                [tensor("y", shape, dtype_code)], version=18,
            )
            with np.errstate(over="ignore"):
                ref = ReferenceEvaluator(g).run(None, {"a": a_val, "b": b_val})[0]
            o0, o1 = _eval_ir0_ir1(g, [a_val, b_val], self.tmp)
            self.assertEqual(o0["outputs"], [pack(ref)], f"IR-0 {op}({a_val.dtype}) lost 64-bit exactness")
            self.assertEqual(o1["outputs"], [pack(ref)], f"IR-1 {op}({a_val.dtype}) lost 64-bit exactness")

        # 2. 3-input float32 Sum: pairwise float32 (1.0 + 2^-24) + 2^-24 == 1.0 vs extended 1.0 + 2^-23 != 1.0.
        a = np.array([1.0], np.float32)
        b = np.array([2.0 ** -24], np.float32)
        c = np.array([2.0 ** -24], np.float32)
        g_sum = model(
            [h.make_node("Sum", ["a", "b", "c"], ["y"])],
            [tensor("a", [1]), tensor("b", [1]), tensor("c", [1])],
            [tensor("y", [1])], version=18,
        )
        o0_sum, o1_sum = _eval_ir0_ir1(g_sum, [a, b, c], self.tmp)
        self.assertEqual(o0_sum["outputs"], [pack(np.array([1.0], np.float32))], "IR-0 3-input Sum widened accumulator beyond float32")
        self.assertEqual(o0_sum["outputs"], o1_sum["outputs"], "IR-0 vs IR-1 3-input Sum diverged")

        # 3. Legal bfloat16 serving composites per Source/Composite.cpp (not hardcoded float32).
        q_bf = torch.tensor([[[0.5, 1.0, -1.0, 2.0]]], dtype=torch.float32)
        pool_bf16 = (torch.arange(32).reshape(8, 1, 4) / 32).to(torch.bfloat16)
        slots_bf = torch.tensor([2], dtype=torch.int32)
        page_bf = torch.tensor([[1]], dtype=torch.int32)
        lens_bf = torch.tensor([4], dtype=torch.int32)

        mod_sw_bf, inps_sw_bf = capture("opentsp", "state_write", (pool_bf16, slots_bf, q_bf))
        _, bc1_sw_bf, _ = _lower_ir1(archive(torch.export.export(mod_sw_bf, inps_sw_bf, strict=False)), fmt="export")
        f_sw_bf = self.tmp / "sw_bf16.json"
        f_sw_bf.write_text(json.dumps([_pack_torch(t) for t in inps_sw_bf]))
        p_sw_bf = subprocess.run([str(ARGS.evaluator), str(f_sw_bf), "."], input=bc1_sw_bf, capture_output=True)
        self.assertEqual(p_sw_bf.returncode, 0, f"state_write(bf16) failed: {p_sw_bf.stderr.decode(errors='replace')}")
        self.assertEqual(json.loads(p_sw_bf.stdout)["outputs"], [_pack_torch(mod_sw_bf(*inps_sw_bf))])

        mod_pa_bf, inps_pa_bf = capture("opentsp", "paged_attention", (q_bf, pool_bf16, pool_bf16, page_bf, lens_bf, 4))
        _, bc1_pa_bf, _ = _lower_ir1(archive(torch.export.export(mod_pa_bf, inps_pa_bf, strict=False)), fmt="export")
        f_pa_bf = self.tmp / "pa_bf16.json"
        f_pa_bf.write_text(json.dumps([_pack_torch(t) for t in inps_pa_bf]))
        p_pa_bf = subprocess.run([str(ARGS.evaluator), str(f_pa_bf), "."], input=bc1_pa_bf, capture_output=True)
        self.assertEqual(p_pa_bf.returncode, 0, f"paged_attention(bf16) failed: {p_pa_bf.stderr.decode(errors='replace')}")
        out_pa_bf = json.loads(p_pa_bf.stdout)["outputs"][0]
        got_pa_bf = np.frombuffer(bytes.fromhex(out_pa_bf["bytes"]), np.float32).reshape(out_pa_bf["shape"])
        self.assertTrue(np.allclose(got_pa_bf, mod_pa_bf(*inps_pa_bf).numpy(), rtol=1e-2, atol=1e-2))

        mod_moe_bf, inps_moe_bf = capture(
            "opentsp", "moe_ffn",
            (q_bf.reshape(1, 4), torch.tensor([[0.25, 0.75]]),
             torch.full((2, 4, 4), 0.25, dtype=torch.bfloat16), torch.ones(2, 4, 2, dtype=torch.bfloat16)),
        )
        _, bc1_moe_bf, _ = _lower_ir1(archive(torch.export.export(mod_moe_bf, inps_moe_bf, strict=False)), fmt="export")
        f_moe_bf = self.tmp / "moe_bf16.json"
        f_moe_bf.write_text(json.dumps([_pack_torch(t) for t in inps_moe_bf]))
        p_moe_bf = subprocess.run([str(ARGS.evaluator), str(f_moe_bf), "."], input=bc1_moe_bf, capture_output=True)
        self.assertEqual(p_moe_bf.returncode, 0, f"moe_ffn(bf16) failed: {p_moe_bf.stderr.decode(errors='replace')}")
        out_moe_bf = json.loads(p_moe_bf.stdout)["outputs"][0]
        got_moe_bf = np.frombuffer(bytes.fromhex(out_moe_bf["bytes"]), np.float32).reshape(out_moe_bf["shape"])
        self.assertTrue(np.allclose(got_moe_bf, mod_moe_bf(*inps_moe_bf).numpy(), rtol=1e-2, atol=1e-2))

        # 4. IR-1 dynamic shape enforcement: Add(dynamic) -> Reshape(shape=[2, 6]) must fail at SemanticFacts::infer on [5, 4].
        g_dyn = model(
            [h.make_node("Add", ["x", "x"], ["s"]), h.make_node("Reshape", ["s", "shp"], ["y"])],
            [tensor("x", [None, 4])],
            [tensor("y", [2, 6])],
            constants=[onnx.numpy_helper.from_array(np.array([2, 6], np.int64), "shp")],
            version=18,
        )
        ir0_dyn = subprocess.check_output([str(ARGS.driver), "--format=onnx"], input=g_dyn.SerializeToString(deterministic=True))
        bc0_dyn = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--emit-bytecode"], input=ir0_dyn)
        bc1_dyn = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], input=ir0_dyn)
        f_bad = self.tmp / "dyn_bad.json"
        f_bad.write_text(json.dumps([pack(np.ones((5, 4), np.float32))]))
        p0_dyn_bad = subprocess.run([str(ARGS.evaluator), str(f_bad), "."], input=bc0_dyn, capture_output=True)
        p1_dyn_bad = subprocess.run([str(ARGS.evaluator), str(f_bad), "."], input=bc1_dyn, capture_output=True)
        self.assertNotEqual(p0_dyn_bad.returncode, 0, "IR-0 evaluator accepted incompatible dynamic intermediate shape")
        self.assertIn(b"invalid invocation shapes", p0_dyn_bad.stderr)
        self.assertNotEqual(p1_dyn_bad.returncode, 0, "IR-1 evaluator accepted incompatible dynamic intermediate shape")
        self.assertIn(b"invalid invocation shapes", p1_dyn_bad.stderr)

    def test_08_torch_getitem_and_half_exp_real_compiler_run(self):
        # 1. `_operator.getitem` imported via PT2 and executed through IR-0 and IR-1.
        base_ep = torch.export.export(torch.nn.ReLU(), (torch.ones(2, 3),), strict=False)
        raw_pt2 = archive(base_ep)

        def _inject_getitem(m):
            gm = m["graph_module"]["graph"]
            gm["sym_int_values"] = {"s_pick": {"as_range": {"min_val": 0, "max_val": 100}}}
            gm["nodes"].append({
                "target": "_operator.getitem",
                "inputs": [
                    {"name": "a", "arg": {"as_ints": [11, 22, 33]}},
                    {"name": "b", "arg": {"as_int": 1}},
                ],
                "outputs": [{"as_sym_int": {"as_name": "s_pick"}}],
                "metadata": {},
            })
            old_out = gm["outputs"][0]
            gm["outputs"] = [old_out, {"as_sym_int": {"as_name": "s_pick"}}]
            m["graph_module"]["signature"]["output_specs"].append(
                {"user_output": {"arg": {"as_sym_int": {"as_name": "s_pick"}}}}
            )

        pt2_gi = self.tmp / "getitem.pt2"
        pt2_gi.write_bytes(replace_json(raw_pt2, _inject_getitem))
        ir0_gi, bc1_gi, _ = _lower_ir1(pt2_gi.read_bytes(), fmt="export")
        bc0_gi = subprocess.check_output([str(ARGS.opt), "--tsp-semantics", "--emit-bytecode"], input=ir0_gi)
        f_gi = self.tmp / "gi.json"
        f_gi.write_text(json.dumps([pack(np.ones((2, 3), np.float32))]))
        p0 = subprocess.run([str(ARGS.evaluator), str(f_gi), "."], input=bc0_gi, capture_output=True)
        p1 = subprocess.run([str(ARGS.evaluator), str(f_gi), "."], input=bc1_gi, capture_output=True)
        self.assertEqual(p0.returncode, 0, f"_operator.getitem failed on IR-0: {p0.stderr.decode(errors='replace')}")
        self.assertEqual(p1.returncode, 0, f"_operator.getitem failed on IR-1: {p1.stderr.decode(errors='replace')}")
        d0, d1 = json.loads(p0.stdout), json.loads(p1.stdout)
        self.assertEqual(d0["outputs"][1], pack(np.int64(22)))
        self.assertEqual(d1["outputs"], d0["outputs"])

        # 2. compiler_half_exp_check.py must invoke args.driver and args.opt AND match real compiler outputs.
        half_src = (HERE / "compiler_half_exp_check.py").read_text(encoding="utf-8")
        self.assertIn("subprocess", half_src)
        rep_half = self.tmp / "halfexp.json"
        r_half = subprocess.run(
            [sys.executable, str(HERE / "compiler_half_exp_check.py"),
             "--driver", str(ARGS.driver), "--opt", str(ARGS.opt), "--report", str(rep_half)],
            capture_output=True, text=True,
        )
        self.assertEqual(r_half.returncode, 0, r_half.stderr[-1000:])
        rows_half = json.loads(rep_half.read_text())
        self.assertIn("ir1_digest", rows_half[0])

        raw = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
        x = raw[np.isfinite(raw) & (raw <= 0)]
        exp = np.asarray([math.exp(float(v)) for v in x], np.float16)
        pairs = np.column_stack((np.zeros_like(x), x))
        terms = np.column_stack((np.ones_like(exp), exp))
        soft = terms / terms.sum(axis=1, keepdims=True)
        g_half = model(
            [h.make_node("Exp", ["x"], ["y"]), h.make_node("Softmax", ["p"], ["s"], axis=1)],
            [tensor("x", list(x.shape), T.FLOAT16), tensor("p", list(pairs.shape), T.FLOAT16)],
            [tensor("y", list(exp.shape), T.FLOAT16), tensor("s", list(soft.shape), T.FLOAT16)],
            version=21,
        )
        o0_h, o1_h = _eval_ir0_ir1(g_half, [x, pairs], self.tmp)
        self.assertEqual(o0_h["outputs"], [pack(exp), pack(soft)])
        self.assertEqual(o1_h["outputs"], o0_h["outputs"])

    def test_09_upstream_and_fx_tolerance_catches_f32_to_f16_narrowing(self):
        import compiler_upstream_execution as up
        x32 = np.array([1.0003, 0.33333334, 3.1415927], np.float32)
        f16_rounded = x32.astype(np.float16).astype(np.float32)
        self.assertFalse(up.numerical(pack(x32), pack(f16_rounded), False),
                         "upstream tolerance hid silent float32->float16 narrowing")
        x64 = np.array([1.000000123456, 3.141592653589793], np.float64)
        f32_rounded = x64.astype(np.float32).astype(np.float64)
        self.assertFalse(up.numerical(pack(x64), pack(f32_rounded), False),
                         "upstream tolerance hid silent float64->float32 narrowing")

    def test_10_deviation_is_bounded_by_the_operands_of_each_step(self):
        """A FLOAT rounding may move a later DOUBLE value, but only as far as its operator carries it."""
        import compiler_expanded_execution as expanded
        from compiler_ir_evaluation import source_trace
        g = model([h.make_node("Exp", ["x"], ["e"]), h.make_node("Cast", ["e"], ["d"], to=T.DOUBLE),
                   h.make_node("Cast", ["x"], ["w"], to=T.DOUBLE), h.make_node("Softmax", ["d"], ["s"], axis=0),
                   h.make_node("Softmax", ["w"], ["t"], axis=0)],
                  [tensor("x", [3])], [tensor("s", [3], T.DOUBLE), tensor("t", [3], T.DOUBLE)], version=21)
        x = np.array([0.3, 1.7, -0.4], np.float32)
        trace, _ = source_trace(g, {"x": x})

        def softmax(v):
            terms = np.exp(v - v.max())
            return terms / terms.sum()

        def verdict(e, scale_s=1.0, scale_t=1.0):
            values = [e, e.astype(np.float64), x.astype(np.float64), softmax(e.astype(np.float64)) * scale_s,
                      softmax(x.astype(np.float64)) * scale_t]
            steps = [dict(op=t["op"], results=[pack(v)]) for t, v in zip(trace, values, strict=True)]
            observed = dict(trace=steps)
            bound, _ = source_trace(g, {"x": x}, observed=steps)
            return ({d["step"] for d in expanded.verify_history(g, {"x": x}, trace, observed)},
                    {d["step"] for d in expanded.differences(trace, observed, bound=bound)})

        exact = np.exp(x)
        moved = np.nextafter(exact, np.float32(9))
        self.assertEqual(verdict(exact), (set(), set()))
        # One unit in the last place of FLOAT, carried through the DOUBLE Cast and Softmax by the source operators.
        self.assertEqual(verdict(moved), (set(), set()))
        # An error of the DOUBLE step itself, within the tolerance of FLOAT, beside equal and beside moved operands.
        self.assertEqual(verdict(exact, scale_t=1 + 1e-7), ({4}, {4}))
        self.assertEqual(verdict(moved, scale_t=1 + 1e-7), ({4}, {4}))
        self.assertEqual(verdict(moved, scale_s=1 + 1e-6), ({3}, {3}))


if __name__ == "__main__":
    unittest.main(argv=UNITTEST_ARGV)
