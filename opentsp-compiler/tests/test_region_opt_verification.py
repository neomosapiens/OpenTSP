"""Durable regressions for cloned region verification under --tsp-optimize=passes=none/all."""
import json
import os
import re
import subprocess
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _branch_model():
    def arm(kind, key):
        return h.make_graph([h.make_node(kind, ["x"], [key])], key, [], [h.make_tensor_value_info(key, T.FLOAT, [1])])

    model = h.make_model(
        h.make_graph(
            [h.make_node("If", ["flag"], ["y"], then_branch=arm("Neg", "neg"), else_branch=arm("Identity", "copy"))],
            "m4_branch",
            [h.make_tensor_value_info("flag", T.BOOL, []), h.make_tensor_value_info("x", T.FLOAT, [1])],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _branch_two_inputs_model():
    def arm(kind, key):
        return h.make_graph([h.make_node(kind, ["x"], [key])], key, [], [h.make_tensor_value_info(key, T.FLOAT, [1])])

    model = h.make_model(
        h.make_graph(
            [h.make_node("If", ["flag"], ["y"], then_branch=arm("Neg", "neg"), else_branch=arm("Identity", "copy"))],
            "m4_branch_two_inputs",
            [
                h.make_tensor_value_info("flag", T.BOOL, []),
                h.make_tensor_value_info("x", T.FLOAT, [1]),
                h.make_tensor_value_info("alt", T.FLOAT, [1]),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _scan_static_model():
    body = h.make_graph(
        [h.make_node("Add", ["carry", "item"], ["new"]), h.make_node("Identity", ["new"], ["sample"])],
        "scan_body",
        [h.make_tensor_value_info("carry", T.FLOAT, [1]), h.make_tensor_value_info("item", T.FLOAT, [1])],
        [h.make_tensor_value_info("new", T.FLOAT, [1]), h.make_tensor_value_info("sample", T.FLOAT, [1])],
    )
    model = h.make_model(
        h.make_graph(
            [h.make_node("Scan", ["s", "x"], ["s2", "y"], num_scan_inputs=1, body=body)],
            "m4_scan_static",
            [h.make_tensor_value_info("s", T.FLOAT, [1]), h.make_tensor_value_info("x", T.FLOAT, [2, 1])],
            [h.make_tensor_value_info("s2", T.FLOAT, [1]), h.make_tensor_value_info("y", T.FLOAT, [2, 1])],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _branch_two_inputs_swapped_model():
    def arm(kind, inp, key):
        return h.make_graph([h.make_node(kind, [inp], [key])], key, [], [h.make_tensor_value_info(key, T.FLOAT, [1])])

    model = h.make_model(
        h.make_graph(
            [h.make_node("If", ["flag"], ["y"], then_branch=arm("Neg", "alt", "neg"), else_branch=arm("Identity", "x", "copy"))],
            "m4_branch_two_inputs",
            [
                h.make_tensor_value_info("flag", T.BOOL, []),
                h.make_tensor_value_info("x", T.FLOAT, [1]),
                h.make_tensor_value_info("alt", T.FLOAT, [1]),
            ],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        ),
        opset_imports=[h.make_opsetid("", 21)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _scan_noncomm_model(swap=False):
    lhs, rhs = ("item", "carry") if swap else ("carry", "item")
    body = h.make_graph(
        [h.make_node("Sub", [lhs, rhs], ["new"]), h.make_node("Identity", ["new"], ["sample"])],
        "scan_body",
        [h.make_tensor_value_info("carry", T.FLOAT, [1]), h.make_tensor_value_info("item", T.FLOAT, [1])],
        [h.make_tensor_value_info("new", T.FLOAT, [1]), h.make_tensor_value_info("sample", T.FLOAT, [1])],
    )
    model = h.make_model(
        h.make_graph(
            [h.make_node("Scan", ["s", "x"], ["s2", "y"], num_scan_inputs=1, body=body)],
            "m4_scan_noncomm",
            [h.make_tensor_value_info("s", T.FLOAT, [1]), h.make_tensor_value_info("x", T.FLOAT, [2, 1])],
            [h.make_tensor_value_info("s2", T.FLOAT, [1]), h.make_tensor_value_info("y", T.FLOAT, [2, 1])],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def _extract_balanced(text, key):
    """Extract `<key> = <value>` up to the balanced closing brace/bracket/quote."""
    m = re.search(rf"\b{re.escape(key)}\s*=\s*", text)
    if not m:
        raise AssertionError(f"missing attribute {key}")
    i = m.end()
    start = i
    if text[i] in "{[":
        stack = [text[i]]
        i += 1
        in_str = False
        esc = False
        while i < len(text) and stack:
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack.append(ch)
                elif ch in "}]":
                    stack.pop()
            i += 1
        return start, i, text[start:i]
    if text[i] == '"':
        i += 1
        esc = False
        while i < len(text):
            ch = text[i]
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                i += 1
                break
            i += 1
        return start, i, text[start:i]
    raise AssertionError(f"unsupported attribute start for {key}: {text[i:i+20]!r}")


def _replace_attr(text, key, new_val):
    s, e, _ = _extract_balanced(text, key)
    return text[:s] + new_val + text[e:]


def _transplant_opt_parent(orig_ir1, swapped_ir1):
    """Keep swapped_ir1's body, tsp.graph, and tsp.lowering.closure while transplanting orig_ir1's
    tsp.program, tsp.opt_parent, tsp.opt_stats, tsp.lowering.parent, and tsp.lowering.contract."""
    _, _, orig_program = _extract_balanced(orig_ir1, "tsp.program")
    _, _, orig_opt_parent = _extract_balanced(orig_ir1, "tsp.opt_parent")
    _, _, orig_opt_stats = _extract_balanced(orig_ir1, "tsp.opt_stats")
    _, _, orig_low = _extract_balanced(orig_ir1, "tsp.lowering")
    _, _, orig_parent = _extract_balanced(orig_low, "parent")
    _, _, orig_contract = _extract_balanced(orig_low, "contract")

    out = _replace_attr(swapped_ir1, "tsp.program", orig_program)
    out = _replace_attr(out, "tsp.opt_parent", orig_opt_parent)
    out = _replace_attr(out, "tsp.opt_stats", orig_opt_stats)
    ls, le, cur_low = _extract_balanced(out, "tsp.lowering")
    new_low = _replace_attr(cur_low, "parent", orig_parent)
    new_low = _replace_attr(new_low, "contract", orig_contract)
    return out[:ls] + new_low + out[le:]


def _loop_static_model():
    body = h.make_graph(
        [
            h.make_node("Identity", ["c"], ["again"]),
            h.make_node("Add", ["carry", "carry"], ["new"]),
            h.make_node("Add", ["x", "x"], ["sample"]),
        ],
        "loop_body",
        [
            h.make_tensor_value_info("idx", T.INT64, []),
            h.make_tensor_value_info("c", T.BOOL, []),
            h.make_tensor_value_info("carry", T.FLOAT, [1]),
        ],
        [
            h.make_tensor_value_info("again", T.BOOL, []),
            h.make_tensor_value_info("new", T.FLOAT, [1]),
            h.make_tensor_value_info("sample", T.FLOAT, [2]),
        ],
    )
    model = h.make_model(
        h.make_graph(
            [h.make_node("Loop", ["M", "flag", "s"], ["s2", "y"], body=body)],
            "m4_loop_static",
            [h.make_tensor_value_info("s", T.FLOAT, [1]), h.make_tensor_value_info("x", T.FLOAT, [2])],
            [h.make_tensor_value_info("s2", T.FLOAT, [1]), h.make_tensor_value_info("y", T.FLOAT, [2, 2])],
            [nh.from_array(np.array(2, np.int64), "M"), nh.from_array(np.array(True), "flag")],
        ),
        opset_imports=[h.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


class RegionOptVerificationTest(unittest.TestCase):
    def _run_ir(self, model, profile, opt_mode):
        raw = model.SerializeToString(deterministic=True)
        ir0 = subprocess.run(
            [os.environ["TSPC_IMPORT"], "--format=onnx"],
            input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=15,
        ).stdout
        flags = [os.environ["TSPC_OPT"], f"--tspc-machine={profile}", "--tsp-semantics", "--tsp-structure"]
        if opt_mode is not None:
            flags.append(f"--tsp-optimize=passes={opt_mode}")
        flags.append("--mlir-print-op-generic")
        proc = subprocess.run(flags, input=ir0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        # Also round-trip verify emitted IR-1 with tspc-opt.
        chk = subprocess.run(
            [os.environ["TSPC_OPT"], f"--tspc-machine={profile}", "--verify-roundtrip"],
            input=proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr.decode("utf-8", "replace"))
        return proc.stdout.decode("utf-8", "replace")

    def test_public_branch_opt_frontier_and_exact_iss(self):
        model = _branch_model()
        evaluator = ReferenceEvaluator(model)
        feeds = [{"flag": np.asarray(p), "x": np.array([2.0], np.float32)} for p in (True, False)]
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    bundle = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, optimize=optimize))
                    attempts = json.loads(bundle.path.read_bytes()).get("attempts", [])
                    if optimize:
                        # Must not silently fall back due to PlanningUnresolved altered-body error.
                        bad = [a for a in attempts if "altered region operation body" in str(a.get("reason", ""))]
                        self.assertEqual(bad, [], f"unexpected region opt fallback: {attempts}")
                        chosen = [a for a in attempts if a.get("verdict") is None]
                        self.assertTrue(chosen, f"expected selected attempt in {attempts}")
                    with load(bundle) as program:
                        for feed in feeds:
                            want = evaluator.run(None, feed)[0]
                            got = program.invoke(feed).outputs["y"]
                            self.assertEqual((got.shape, got.dtype, got.tobytes()), (want.shape, want.dtype, want.tobytes()))

    def test_ir1_regions_pass_none_and_all(self):
        for name, builder in (("if", _branch_model), ("scan", _scan_static_model), ("loop", _loop_static_model)):
            model = builder()
            for profile in ("mini", "ref"):
                for opt_mode in ("none", "all"):
                    with self.subTest(region=name, profile=profile, opt_mode=opt_mode):
                        self._run_ir(model, profile, opt_mode)

    def test_negative_substituted_capture_rejected(self):
        ir1_orig = self._run_ir(_branch_two_inputs_model(), "mini", "none")
        # 1. Early metadata rejection: raw body swap without tsp.graph update fails graph-capture check.
        mutated_raw, count = re.subn(r'("tsp_struct\.map"\()%arg1(\))', r"\1%arg2\2", ir1_orig, count=1)
        self.assertEqual(count, 1, "expected branch capture operand to mutate")
        proc_raw = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
            input=mutated_raw.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertNotEqual(proc_raw.returncode, 0, "substituted same-typed capture must be rejected")
        self.assertIn("inconsistent graph captures", proc_raw.stderr.decode("utf-8", "replace"))

        # 2. Authentic semantic parent rejection: compile a legitimate source-swapped counterpart, keep its
        #    body + tsp.graph + closure, transplant orig tsp.opt_parent/parent/contract, and verify-roundtrip.
        ir1_swap = self._run_ir(_branch_two_inputs_swapped_model(), "mini", "none")
        transplanted = _transplant_opt_parent(ir1_orig, ir1_swap)
        proc_sem = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
            input=transplanted.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertNotEqual(proc_sem.returncode, 0, "source-swapped capture vs orig tsp.opt_parent must be rejected")
        err_sem = proc_sem.stderr.decode("utf-8", "replace")
        self.assertTrue(
            "optimization altered region operation body" in err_sem
            or "invalid structured closure" in err_sem,
            f"expected semantic opt_parent region rejection, got: {err_sem[:400]}",
        )

    def test_negative_permuted_scan_block_args_rejected(self):
        ir1_orig = self._run_ir(_scan_noncomm_model(swap=False), "mini", "none")
        # 1. Early metadata rejection: raw permutation of same-typed block args fails graph-use check.
        match = re.search(r'"tsp_struct\.map"\((%arg\d+),\s*(%arg\d+)\)', ir1_orig)
        self.assertIsNotNone(match, "expected two-operand map op inside scan body")
        a, b = match.group(1), match.group(2)
        self.assertNotEqual(a, b)
        mutated_raw = ir1_orig[:match.start()] + f'"tsp_struct.map"({b}, {a})' + ir1_orig[match.end():]
        proc_raw = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
            input=mutated_raw.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertNotEqual(proc_raw.returncode, 0, "permuted same-typed block args must be rejected")
        self.assertIn("inconsistent graph uses", proc_raw.stderr.decode("utf-8", "replace"))

        # 2. Authentic semantic parent rejection on noncommutative Sub(carry, item) vs Sub(item, carry).
        ir1_swap = self._run_ir(_scan_noncomm_model(swap=True), "mini", "none")
        transplanted = _transplant_opt_parent(ir1_orig, ir1_swap)
        proc_sem = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
            input=transplanted.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertNotEqual(proc_sem.returncode, 0, "noncommutative swapped scan args vs orig tsp.opt_parent must be rejected")
        err_sem = proc_sem.stderr.decode("utf-8", "replace")
        self.assertTrue(
            "optimization altered region operation body" in err_sem
            or "invalid structured closure" in err_sem,
            f"expected semantic opt_parent region rejection, got: {err_sem[:400]}",
        )

    def test_negative_forged_nested_contract_guard_rejected(self):
        # Verify nested Loop opToEffect guards (scan12) roundtrip cleanly under passes=all and
        # reject tampering of the nested broadcast guard node id.
        body = h.make_graph(
            [
                h.make_node("Identity", ["c"], ["again"]),
                h.make_node("Add", ["carry", "carry"], ["new"]),
                h.make_node("Add", ["x", "x"], ["sample"]),
            ],
            "body",
            [
                h.make_tensor_value_info("idx", T.INT64, []),
                h.make_tensor_value_info("c", T.BOOL, []),
                h.make_tensor_value_info("carry", T.FLOAT, [1]),
            ],
            [
                h.make_tensor_value_info("again", T.BOOL, []),
                h.make_tensor_value_info("new", T.FLOAT, [1]),
                h.make_tensor_value_info("sample", T.FLOAT, ["n"]),
            ],
        )
        model = h.make_model(
            h.make_graph(
                [h.make_node("Loop", ["M", "flag", "s"], ["s2", "y"], body=body)],
                "m4_loop_dyn_elem",
                [h.make_tensor_value_info("s", T.FLOAT, [1]), h.make_tensor_value_info("x", T.FLOAT, ["n"])],
                [h.make_tensor_value_info("s2", T.FLOAT, [1]), h.make_tensor_value_info("y", T.FLOAT, [2, "n"])],
                [nh.from_array(np.array(2, np.int64), "M"), nh.from_array(np.array(True), "flag")],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        raw = model.SerializeToString(deterministic=True)
        ir0 = subprocess.run(
            [os.environ["TSPC_IMPORT"], "--format=onnx", "--extent=1:3:1.0:n"],
            input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=15,
        ).stdout
        ir1 = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--tsp-semantics", "--tsp-structure",
             "--tsp-optimize=passes=all", "--mlir-print-op-generic"],
            input=ir0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30,
        ).stdout
        chk_ok = subprocess.run(
            [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
            input=ir1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
        self.assertEqual(chk_ok.returncode, 0, chk_ok.stderr.decode("utf-8", "replace"))
        txt = ir1.decode("utf-8")
        target = '{node = 5 : i64, rule = "broadcast"}'
        self.assertIn(target, txt, "expected nested broadcast guard node=5 in Loop IR-1")
        for bad_n in (4, 2, 0, 99):
            with self.subTest(bad_n=bad_n):
                mut = txt.replace(target, f'{{node = {bad_n} : i64, rule = "broadcast"}}', 1)
                chk = subprocess.run(
                    [os.environ["TSPC_OPT"], "--tspc-machine=mini", "--verify-roundtrip"],
                    input=mut.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                )
                self.assertNotEqual(chk.returncode, 0, f"tampered guard node 5->{bad_n} must be rejected")
                err = chk.stderr.decode("utf-8", "replace")
                self.assertIn("invalid structured closure", err)


if __name__ == "__main__":
    unittest.main()
