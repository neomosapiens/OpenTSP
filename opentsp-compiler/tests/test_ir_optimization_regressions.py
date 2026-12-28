"""Regression tests for IR legalization, structured ops, optimization, and evaluation.

Covers:
- opt_parent equivalence bypass & contract forgery (Legalization.cpp)
- --tsp-compile=optimize=true,merge=true compatibility
- Out-of-bounds node indexing in Structured.cpp Tokens without crash
- Malformed machine JSON error handling without hidden ref fallback
- Optimize.cpp IEEE signed-zero/NaN, INT_MIN/-1, dynamic shapes, map args=[1,0]
- Fusion, pattern-impl, and objective=latency vs sram selection
- evaluation.py E3/ISS, elapsed_span, and min-credit checks
- RegionCache region_id, parallel build concurrency, and memory budget
- Historical regression runner and non-existent commit rejection
- Graph.cpp literal constants digest & Facts.cpp tsp_struct.map dynamic equality
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import types
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

TESTS = Path(__file__).resolve().parent
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import compiler_device_execution as d  # noqa: E402
from compiler_onnx_import_check import model, tensor  # noqa: E402


def _tools():
    imp = os.environ.get("TSPC_IMPORT")
    opt = os.environ.get("TSPC_OPT")
    sched = os.environ.get("TSPC_SCHED")
    if not (imp and opt and sched):
        raise RuntimeError("Set TSPC_IMPORT, TSPC_OPT, and TSPC_SCHED to run native compiler tests")
    return argparse.Namespace(driver=imp, opt=opt, sched=sched)


def _find_balanced(text: str, start: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching close_ch for open_ch at `start`, respecting quotes and delimiters."""
    brace = bracket = paren = angle = 0
    in_str = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        if (
            i >= start
            and ch == close_ch
            and brace == 0
            and bracket == 0
            and paren == 0
            and angle == 0
        ):
            return i
        i += 1
    raise ValueError(f"Unclosed {open_ch!r} starting at {start}")


def _split_dict_entries(dict_body: str) -> list[tuple[str, int, int]]:
    """Split contents inside `{ ... }` into top-level `(key, eq_pos, end_pos)` slices."""
    entries: list[tuple[str, int, int]] = []
    brace = bracket = paren = angle = 0
    in_str = False
    n = len(dict_body)
    i = 0
    cur_start = 0
    while i <= n:
        ch = dict_body[i] if i < n else ","
        if i < n and in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if i < n and ch == '"':
            in_str = True
        elif i < n and ch == "{":
            brace += 1
        elif i < n and ch == "}":
            brace -= 1
        elif i < n and ch == "[":
            bracket += 1
        elif i < n and ch == "]":
            bracket -= 1
        elif i < n and ch == "(":
            paren += 1
        elif i < n and ch == ")":
            paren -= 1
        elif i < n and ch == "<":
            angle += 1
        elif i < n and ch == ">" and angle > 0:
            angle -= 1
        elif (i == n or ch == ",") and brace == 0 and bracket == 0 and paren == 0 and angle == 0:
            chunk = dict_body[cur_start:i].strip()
            if chunk:
                eq_idx = dict_body.find("=", cur_start, i)
                if eq_idx == -1:
                    raise ValueError(f"Missing '=' in dict entry: {chunk!r}")
                key = dict_body[cur_start:eq_idx].strip()
                val_start = eq_idx + 1
                while val_start < i and dict_body[val_start].isspace():
                    val_start += 1
                val_end = i
                while val_end > val_start and dict_body[val_end - 1].isspace():
                    val_end -= 1
                entries.append((key, val_start, val_end))
            cur_start = i + 1
        i += 1
    return entries


def _outer_attr_bounds(mlir_text: str) -> tuple[int, int]:
    m = re.search(r"\battributes\s*\{", mlir_text)
    if not m:
        raise ValueError("Missing module attributes block")
    open_idx = mlir_text.index("{", m.start())
    close_idx = _find_balanced(mlir_text, open_idx, "{", "}")
    return open_idx, close_idx


def _get_dict_entry(dict_text: str, key: str) -> str:
    assert dict_text.startswith("{") and dict_text.endswith("}")
    inner = dict_text[1:-1]
    for k, vs, ve in _split_dict_entries(inner):
        if k == key:
            return inner[vs:ve]
    raise KeyError(key)


def _set_dict_entry(dict_text: str, key: str, new_val: str) -> str:
    assert dict_text.startswith("{") and dict_text.endswith("}")
    inner = dict_text[1:-1]
    for k, vs, ve in _split_dict_entries(inner):
        if k == key:
            return "{" + inner[:vs] + new_val + inner[ve:] + "}"
    raise KeyError(key)


def _get_module_attr(mlir_text: str, key: str) -> str:
    oi, ci = _outer_attr_bounds(mlir_text)
    return _get_dict_entry(mlir_text[oi : ci + 1], key)


def _set_module_attr(mlir_text: str, key: str, new_val: str) -> str:
    oi, ci = _outer_attr_bounds(mlir_text)
    updated = _set_dict_entry(mlir_text[oi : ci + 1], key, new_val)
    return mlir_text[:oi] + updated + mlir_text[ci + 1 :]


class IrOptimizationRegressionTests(unittest.TestCase):
    def test_opt_parent_rejects_mutated_body_and_forged_contract(self):
        tools = _tools()
        sub_g = model(
            [h.make_node("Sub", ["x", "y"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT), tensor("y", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
        )
        add_g = model(
            [h.make_node("Add", ["x", "y"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT), tensor("y", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
        )
        sub_ir0 = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=sub_g.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout.decode()
        add_ir0 = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=add_g.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout.decode()

        sub_src = re.search(r'source = "([0-9a-f]{64})"', sub_ir0).group(1)
        add_ir0 = re.sub(r'source = "[0-9a-f]{64}"', f'source = "{sub_src}"', add_ir0, count=1)

        sub_opt = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"],
            input=sub_ir0,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        add_opt = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"],
            input=add_ir0,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

        # Attack A: graft Sub's tsp.opt_parent + tsp.opt_stats + tsp.lowering.parent onto Add's live body.
        sub_low = _get_module_attr(sub_opt, "tsp.lowering")
        add_low = _get_module_attr(add_opt, "tsp.lowering")
        grafted_low = _set_dict_entry(add_low, "parent", _get_dict_entry(sub_low, "parent"))
        grafted = _set_module_attr(add_opt, "tsp.lowering", grafted_low)
        grafted = _set_module_attr(grafted, "tsp.opt_parent", _get_module_attr(sub_opt, "tsp.opt_parent"))
        grafted = _set_module_attr(grafted, "tsp.opt_stats", _get_module_attr(sub_opt, "tsp.opt_stats"))

        chk_a = subprocess.run([tools.opt, "--verify-roundtrip"], input=grafted, text=True, capture_output=True)
        self.assertNotEqual(chk_a.returncode, 0, "opt_parent accepted a completely different body computation (Sub vs Add)!")

        # Attack B: forge tsp.lowering.contract inside valid sub_opt (flip sensitive = false -> true).
        forged_contract = _get_dict_entry(sub_low, "contract")
        self.assertIn("sensitive = false", forged_contract)
        forged_contract = forged_contract.replace("sensitive = false", "sensitive = true", 1)
        forged_low = _set_dict_entry(sub_low, "contract", forged_contract)
        forged = _set_module_attr(sub_opt, "tsp.lowering", forged_low)

        chk_b = subprocess.run([tools.opt, "--verify-roundtrip"], input=forged, text=True, capture_output=True)
        self.assertNotEqual(chk_b.returncode, 0, "opt_parent allowed forging tsp.lowering.contract precision sensitivity!")

    def test_compile_optimize_and_merge_together(self):
        tools = _tools()
        g = model(
            [
                h.make_node("Add", ["x", "y"], ["s1"]),
                h.make_node("Add", ["x", "y"], ["s2"]),
                h.make_node("Mul", ["s1", "s2"], ["out"]),
            ],
            [tensor("x", [1, 16], T.FLOAT), tensor("y", [1, 16], T.FLOAT)],
            [tensor("out", [1, 16], T.FLOAT)],
        )
        ir0 = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=g.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout
        comp = subprocess.run(
            [tools.opt, "--tspc-machine=mini", "--tsp-compile=optimize=true merge=true passes=canonicalize"],
            input=ir0,
            capture_output=True,
        )
        self.assertEqual(comp.returncode, 0, comp.stderr.decode(errors="replace"))
        out = comp.stdout.decode()
        self.assertIn("tsp.opt_parent", out)
        self.assertIn("tsp.transform", out)
        self.assertIn("tsp.schedule", out)

    def test_structured_tokens_oob_rejected_without_crash(self):
        tools = _tools()
        g = model(
            [h.make_node("Add", ["x", "y"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT), tensor("y", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
        )
        ir0 = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=g.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout
        ir1 = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all"],
            input=ir0,
            capture_output=True,
            check=True,
        ).stdout.decode()
        low = _get_module_attr(ir1, "tsp.lowering")
        contract = _get_dict_entry(low, "contract")
        bad_contract = _set_dict_entry(contract, "state_accesses", "[array<i64: 999999, 0, 0, 0, 0>]")
        tampered = _set_module_attr(ir1, "tsp.lowering", _set_dict_entry(low, "contract", bad_contract))

        chk = subprocess.run([tools.opt, "--verify-roundtrip"], input=tampered, text=True, capture_output=True)
        self.assertGreater(chk.returncode, 0, f"Expected clean exit code > 0, got {chk.returncode}: {chk.stderr}")

    def test_malformed_machine_json_fails_cleanly_no_abort(self):
        tools = _tools()
        native = native_source_root(TESTS)
        probe = (native / "compiler/test/IR/semantic.mlir").read_text()
        probe = "\n".join(line for line in probe.splitlines() if not line.startswith("//")) + "\n"
        mini_data = json.loads((native / "compiler/machines/mini.json").read_text())
        mini_data["timing"].pop("receive", None)

        with TemporaryDirectory(prefix="tspc-badmach-") as td:
            td_path = Path(td)
            bad_mach = td_path / "bad_mini.json"
            bad_mach.write_text(json.dumps(mini_data))
            p_bad = subprocess.run(
                [tools.opt, f"--tspc-machine={bad_mach}", "--verify-roundtrip"],
                input=probe,
                text=True,
                capture_output=True,
            )
            self.assertGreater(p_bad.returncode, 0, f"Expected clean error rc > 0, got {p_bad.returncode}: {p_bad.stderr}")
            self.assertNotIn("LLVM ERROR", p_bad.stderr)
            self.assertNotIn("fatal error", p_bad.stderr.lower())

            # Target-independent --tsp-optimize --report without --tspc-machine must not fall back to hidden ref.json.
            rep = td_path / "opt_report.json"
            env_nomach = dict(os.environ, TSPC_MACHINES_DIR=str(td_path / "nonexistent_machines_dir"))
            p_opt = subprocess.run(
                [tools.opt, "--tsp-structure", f"--tsp-optimize=passes=all report={rep}"],
                input=probe,
                text=True,
                env=env_nomach,
                capture_output=True,
            )
            self.assertEqual(p_opt.returncode, 0, p_opt.stderr)
            self.assertEqual(json.loads(rep.read_text())["target_sha256"], "target-independent")

    def test_optimize_preserves_signed_zero_nan_dynamic_shapes_and_map_args(self):
        tools = _tools()

        # 5a: IEEE-754 (-0.0) + (+0.0) == +0.0 on live ISS.
        g_sz = model(
            [h.make_node("Add", ["x", "pzero"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
            [nh.from_array(np.zeros((1, 16), dtype=np.float32), "pzero")],
        )
        elf, man, _ = d.compile_program(
            tools,
            "mini",
            "base",
            g_sz.SerializeToString(deterministic=True),
            opt_arg="passes=canonicalize",
        )
        x_nz = np.full((1, 16), -0.0, dtype=np.float32)
        exp_pz = np.zeros((1, 16), dtype=np.float32)

        def check_pos_zero(_, actual, expected):
            np.testing.assert_array_equal(actual, expected)
            if np.signbit(actual).any():
                raise AssertionError(f"Expected +0.0 sign bit, got -0.0: {actual}")

        d.execute("mini", elf, man, {"x": x_nz}, {"z": exp_pz}, comparator=check_pos_zero)

        # 5b: Dynamic-shape reshape/broadcast_in_dim (bounded StableHLO) and ONNX dynamic Reshape must NOT be erased.
        dyn_src = (
            'module attributes {tsp.program = {entry = @dyn, level = 0 : i64, revision = 0 : i64, '
            'source = "1111111111111111111111111111111111111111111111111111111111111111", version = 1 : i64}} {\n'
            '  func.func @dyn(%x: tensor<1x?xf32, #stablehlo.bounds<?, 16>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 16>> '
            'attributes {tsp.signature = {\n'
            '      inputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x?xf32, #stablehlo.bounds<?, 16>>}],\n'
            '      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x?xf32, #stablehlo.bounds<?, 16>>}]}} {\n'
            '    %r = stablehlo.reshape %x : (tensor<1x?xf32, #stablehlo.bounds<?, 16>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 16>>\n'
            '    %b = "stablehlo.broadcast_in_dim"(%r) <{broadcast_dimensions = array<i64: 0, 1>}> : '
            '(tensor<1x?xf32, #stablehlo.bounds<?, 16>>) -> tensor<1x?xf32, #stablehlo.bounds<?, 16>>\n'
            '    return %b : tensor<1x?xf32, #stablehlo.bounds<?, 16>>\n'
            '  }\n'
            '}\n'
        )
        p_dyn = subprocess.run(
            [tools.opt, "--tsp-structure", "--tsp-optimize=passes=canonicalize,layout-simplify"],
            input=dyn_src,
            text=True,
            capture_output=True,
        )
        self.assertEqual(p_dyn.returncode, 0, p_dyn.stderr)
        self.assertIn("stablehlo.reshape", p_dyn.stdout)
        self.assertIn("stablehlo.broadcast_in_dim", p_dyn.stdout)

        g_dyn_rsh = model(
            [h.make_node("Reshape", ["x", "shape"], ["z"])],
            [tensor("x", ["n", "m"], T.FLOAT), tensor("shape", [2], T.INT64)],
            [tensor("z", ["a", "b"], T.FLOAT)],
            version=18,
        )
        ir0_rsh = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=g_dyn_rsh.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout
        p_rsh = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=canonicalize,layout-simplify"],
            input=ir0_rsh,
            capture_output=True,
        )
        self.assertEqual(p_rsh.returncode, 0, p_rsh.stderr.decode(errors="replace"))
        self.assertIn("tsp_struct.reindex", p_rsh.stdout.decode())

        # 5c: const-prop must not fold INT_MIN / -1 signed overflow.
        sdiv_src = (
            'module attributes {tsp.program = {entry = @ovf, level = 0 : i64, revision = 0 : i64, '
            'source = "2222222222222222222222222222222222222222222222222222222222222222", version = 1 : i64}} {\n'
            '  func.func @ovf() -> tensor<4xi32> attributes {tsp.signature = {\n'
            '      inputs = [],\n'
            '      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<4xi32>}]}} {\n'
            '    %a = stablehlo.constant dense<-2147483648> : tensor<4xi32>\n'
            '    %b = stablehlo.constant dense<-1> : tensor<4xi32>\n'
            '    %q = stablehlo.divide %a, %b : tensor<4xi32>\n'
            '    return %q : tensor<4xi32>\n'
            '  }\n'
            '}\n'
        )
        p_sdiv = subprocess.run(
            [tools.opt, "--tsp-structure", "--tsp-optimize=passes=const-prop"],
            input=sdiv_src,
            text=True,
            capture_output=True,
        )
        self.assertEqual(p_sdiv.returncode, 0, p_sdiv.stderr)
        self.assertIn("stablehlo.divide", p_sdiv.stdout)

        # 5d: fuse must not turn floating sub(x, neg(y)) into add(x, y) (NaN sign bit).
        subneg_src = (
            'module attributes {tsp.program = {entry = @sn, level = 0 : i64, revision = 0 : i64, '
            'source = "3333333333333333333333333333333333333333333333333333333333333333", version = 1 : i64}} {\n'
            '  func.func @sn(%x: tensor<1x16xf32>, %y: tensor<1x16xf32>) -> tensor<1x16xf32> attributes {tsp.signature = {\n'
            '      inputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x16xf32>},\n'
            '                {ordinal = 1 : i64, role = "data", type = tensor<1x16xf32>}],\n'
            '      outputs = [{ordinal = 0 : i64, role = "data", type = tensor<1x16xf32>}]}} {\n'
            '    %ny = stablehlo.negate %y : tensor<1x16xf32>\n'
            '    %z = stablehlo.subtract %x, %ny : tensor<1x16xf32>\n'
            '    return %z : tensor<1x16xf32>\n'
            '  }\n'
            '}\n'
        )
        p_sn = subprocess.run(
            [tools.opt, "--tsp-structure", "--tsp-optimize=passes=fuse"],
            input=subneg_src,
            text=True,
            capture_output=True,
        )
        self.assertEqual(p_sn.returncode, 0, p_sn.stderr)
        self.assertIn("stablehlo.negate", p_sn.stdout)
        self.assertIn("stablehlo.subtract", p_sn.stdout)

        # 5e: Valid tsp_struct.map with swapped args=[1, 2] / args=[1, 0] computing (0.0 - x) and mul(sigmoid(x), x) must NOT mis-fold!
        g_sub = model(
            [h.make_node("Identity", ["x"], ["xi"]), h.make_node("Sub", ["zero", "xi"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
            [nh.from_array(np.zeros((1, 16), dtype=np.float32), "zero")],
        )
        raw_sub = g_sub.SerializeToString(deterministic=True)
        ir0_sub = subprocess.run([tools.driver, "--format=onnx"], input=raw_sub, capture_output=True, check=True).stdout
        ir1_swap = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=fuse", "--verify-roundtrip"],
            input=ir0_sub,
            capture_output=True,
            check=True,
        ).stdout.decode()
        self.assertIn("args = array<i64: 1, 2>", ir1_swap)
        x_val = np.full((1, 16), 3.0, dtype=np.float32)
        for opt_mode in ("passes=fuse", "passes=fuse,canonicalize"):
            elf_sw, man_sw, _ = d.compile_program(tools, "mini", "base", raw_sub, opt_arg=opt_mode)
            d.execute("mini", elf_sw, man_sw, {"x": x_val}, {"z": -x_val})

        g_sw_silu = model(
            [h.make_node("Sigmoid", ["x"], ["sig"]), h.make_node("Mul", ["sig", "x"], ["y"])],
            [tensor("x", [1, 16], T.FLOAT)],
            [tensor("y", [1, 16], T.FLOAT)],
        )
        raw_sw_s = g_sw_silu.SerializeToString(deterministic=True)
        ir0_sw_s = subprocess.run([tools.driver, "--format=onnx"], input=raw_sw_s, capture_output=True, check=True).stdout
        ir1_sw_s = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=pattern-impl,canonicalize", "--verify-roundtrip"],
            input=ir0_sw_s,
            capture_output=True,
            check=True,
        ).stdout.decode()
        self.assertIn("args = array<i64: 1, 0>", ir1_sw_s)
        elf_sws, man_sws, _ = d.compile_program(tools, "mini", "base", raw_sw_s, opt_arg="passes=pattern-impl,canonicalize")
        x_sws = np.linspace(-2.0, 2.0, 16, dtype=np.float32).reshape(1, 16)
        ref_sws = ReferenceEvaluator(g_sw_silu).run(None, {"x": x_sws})[0]
        d.execute(
            "mini",
            elf_sws,
            man_sws,
            {"x": x_sws},
            {"y": ref_sws},
            comparator=lambda _, a, r: np.testing.assert_allclose(a, r, rtol=1e-4, atol=1e-5),
        )

    def test_fusion_pattern_impl_and_objective_selection(self):
        tools = _tools()
        rng = np.random.default_rng(707)

        # 6a: fuse Add(Mul(x, y), z) into fewer tsp_struct.map ops, preserve multi-observer intermediates.
        g_chain = model(
            [
                h.make_node("Mul", ["x", "y"], ["xy"]),
                h.make_node("Add", ["xy", "z"], ["out"]),
            ],
            [tensor("x", [2, 37], T.FLOAT), tensor("y", [2, 37], T.FLOAT), tensor("z", [2, 37], T.FLOAT)],
            [tensor("out", [2, 37], T.FLOAT)],
        )
        raw_c = g_chain.SerializeToString(deterministic=True)
        ir0_c = subprocess.run([tools.driver, "--format=onnx"], input=raw_c, capture_output=True, check=True).stdout
        with TemporaryDirectory(prefix="tspc-fuse-") as td:
            rep = Path(td) / "fuse.json"
            base_ir1 = subprocess.run(
                [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=poison-optional=true"],
                input=ir0_c,
                capture_output=True,
                check=True,
            ).stdout.decode()
            fused_ir1 = subprocess.run(
                [tools.opt, "--tsp-semantics", "--tsp-structure", f"--tsp-optimize=passes=fuse report={rep}"],
                input=ir0_c,
                capture_output=True,
                check=True,
            ).stdout.decode()
            rep_j = json.loads(rep.read_text())
            self.assertIn("fuse", rep_j["passes_applied"])
            self.assertGreaterEqual(rep_j["fused_groups"], 1)
            self.assertLess(fused_ir1.count("tsp_struct.map"), base_ir1.count("tsp_struct.map"))

        feeds_c = {k: rng.normal(size=(2, 37)).astype(np.float32) for k in ("x", "y", "z")}
        elf_c, man_c, _ = d.compile_program(tools, "mini", "base", raw_c, opt_arg="passes=fuse")
        d.execute("mini", elf_c, man_c, feeds_c, {"out": (feeds_c["x"] * feeds_c["y"]) + feeds_c["z"]})

        # Multi-observer control: returning xy as well prevents fusing xy into Add.
        g_multi = model(
            [
                h.make_node("Mul", ["x", "y"], ["xy"]),
                h.make_node("Add", ["xy", "z"], ["out"]),
            ],
            [tensor("x", [2, 37], T.FLOAT), tensor("y", [2, 37], T.FLOAT), tensor("z", [2, 37], T.FLOAT)],
            [tensor("out", [2, 37], T.FLOAT), tensor("xy", [2, 37], T.FLOAT)],
        )
        raw_m = g_multi.SerializeToString(deterministic=True)
        ir0_m = subprocess.run([tools.driver, "--format=onnx"], input=raw_m, capture_output=True, check=True).stdout
        base_m_ir1 = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=poison-optional=true"],
            input=ir0_m,
            capture_output=True,
            check=True,
        ).stdout.decode()
        fused_m_ir1 = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=fuse"],
            input=ir0_m,
            capture_output=True,
            check=True,
        ).stdout.decode()
        self.assertEqual(fused_m_ir1.count("tsp_struct.map"), base_m_ir1.count("tsp_struct.map"))
        elf_m, man_m, _ = d.compile_program(tools, "mini", "base", raw_m, opt_arg="passes=fuse")
        d.execute(
            "mini",
            elf_m,
            man_m,
            feeds_c,
            {"out": (feeds_c["x"] * feeds_c["y"]) + feeds_c["z"], "xy": feeds_c["x"] * feeds_c["y"]},
        )

        # 6b: pattern-impl genuinely rewrites SiLU Mul(x, Sigmoid(x)) and decline-provider changes IR.
        g_silu = model(
            [h.make_node("Sigmoid", ["x"], ["sig"]), h.make_node("Mul", ["x", "sig"], ["y"])],
            [tensor("x", [2, 37], T.FLOAT)],
            [tensor("y", [2, 37], T.FLOAT)],
        )
        raw_s = g_silu.SerializeToString(deterministic=True)
        ir0_s = subprocess.run([tools.driver, "--format=onnx"], input=raw_s, capture_output=True, check=True).stdout
        with TemporaryDirectory(prefix="tspc-pat-") as td:
            rep_s = Path(td) / "pat.json"
            pat_ir1 = subprocess.run(
                [tools.opt, "--tsp-semantics", "--tsp-structure", f"--tsp-optimize=passes=pattern-impl report={rep_s}"],
                input=ir0_s,
                capture_output=True,
                check=True,
            ).stdout.decode()
            dec_ir1 = subprocess.run(
                [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=pattern-impl decline-provider=pattern-impl"],
                input=ir0_s,
                capture_output=True,
                check=True,
            ).stdout.decode()
            rep_sj = json.loads(rep_s.read_text())
            self.assertIn("pattern-impl", rep_sj["passes_applied"])
            self.assertGreaterEqual(rep_sj["patterns_matched"], 1)
            self.assertLess(pat_ir1.count("tsp_struct.map"), dec_ir1.count("tsp_struct.map"))

        x_s = rng.normal(0.0, 1.0, (2, 37)).astype(np.float32)
        ref_s = ReferenceEvaluator(g_silu).run(None, {"x": x_s})[0]
        cmp_f32 = lambda _, a, r: np.testing.assert_allclose(a, r, rtol=1e-4, atol=1e-5)
        elf_sp, man_sp, _ = d.compile_program(tools, "mini", "base", raw_s, opt_arg="passes=pattern-impl")
        elf_sd, man_sd, _ = d.compile_program(tools, "mini", "base", raw_s, opt_arg="passes=pattern-impl decline-provider=pattern-impl")
        d.execute("mini", elf_sp, man_sp, {"x": x_s}, {"y": ref_s}, comparator=cmp_f32)
        d.execute("mini", elf_sd, man_sd, {"x": x_s}, {"y": ref_s}, comparator=cmp_f32)

        # 6c: objective=latency vs objective=sram differentiates broadcast-producer fusion.
        g_obj = model(
            [
                h.make_node("Add", ["b", "c1"], ["p"]),
                h.make_node("Mul", ["x", "p"], ["out"]),
            ],
            [tensor("x", [2, 37], T.FLOAT), tensor("b", [1, 37], T.FLOAT), tensor("c1", [1], T.FLOAT)],
            [tensor("out", [2, 37], T.FLOAT)],
        )
        raw_o = g_obj.SerializeToString(deterministic=True)
        ir0_o = subprocess.run([tools.driver, "--format=onnx"], input=raw_o, capture_output=True, check=True).stdout
        lat_ir1 = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=fuse objective=latency"],
            input=ir0_o,
            capture_output=True,
            check=True,
        ).stdout.decode()
        sram_ir1 = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=fuse objective=sram"],
            input=ir0_o,
            capture_output=True,
            check=True,
        ).stdout.decode()
        self.assertLess(sram_ir1.count("tsp_struct.map"), lat_ir1.count("tsp_struct.map"))
        feeds_o = {
            "x": rng.normal(size=(2, 37)).astype(np.float32),
            "b": rng.normal(size=(1, 37)).astype(np.float32),
            "c1": np.array([1.5], dtype=np.float32),
        }
        exp_o = feeds_o["x"] * (feeds_o["b"] + feeds_o["c1"])
        elf_ol, man_ol, _ = d.compile_program(tools, "mini", "base", raw_o, opt_arg="passes=fuse objective=latency")
        elf_os, man_os, _ = d.compile_program(tools, "mini", "base", raw_o, opt_arg="passes=fuse objective=sram")
        d.execute("mini", elf_ol, man_ol, feeds_o, {"out": exp_o})
        d.execute("mini", elf_os, man_os, feeds_o, {"out": exp_o})

    def test_fusion_is_chosen_by_its_scheduled_price(self):
        """The optimizer prices both forms on the target and keeps the one that the ISS runs faster."""
        tools = _tools()
        rng = np.random.default_rng(33)
        for profile, first, wide, narrow in (
            ("mini", "Add", [16, 256], [16, 256]),
            ("mini", "Div", [2, 37], [1, 37]),
            ("mini", "Add", [2, 37], [1, 37]),
            ("ref", "Add", [8, 64], [1, 64]),
        ):
            with self.subTest(profile=profile, first=first, wide=wide, narrow=narrow):
                graph = model(
                    [h.make_node(first, ["b", "c"], ["p"]), h.make_node("Mul", ["x", "p"], ["out"])],
                    [tensor("x", wide, T.FLOAT), tensor("b", narrow, T.FLOAT), tensor("c", [1], T.FLOAT)],
                    [tensor("out", wide, T.FLOAT)],
                )
                raw = graph.SerializeToString(deterministic=True)
                feeds = {
                    "x": rng.normal(size=wide).astype(np.float32),
                    "b": rng.normal(size=narrow).astype(np.float32),
                    "c": np.array([1.5], dtype=np.float32),
                }
                expected = {"out": ReferenceEvaluator(graph).run(None, feeds)[0]}
                close = lambda _, a, r: np.testing.assert_allclose(a, r, rtol=1e-4, atol=1e-5)
                cycles = {}
                for label, passes in (("separate", "poison-optional=true"), ("combined", "passes=fuse objective=sram"),
                                      ("default", "passes=fuse")):
                    elf, manifest, _ = d.compile_program(tools, profile, "base", raw, opt_arg=passes)
                    cycles[label] = int(d.execute(profile, elf, manifest, feeds, expected, comparator=close)["cycles"])
                self.assertEqual(cycles["default"], min(cycles["separate"], cycles["combined"]), cycles)
                ir0 = subprocess.run([tools.driver, "--format=onnx"], input=raw, capture_output=True, check=True).stdout
                with TemporaryDirectory(prefix="tspc-price-") as td:
                    report = Path(td) / "price.json"
                    subprocess.run(
                        [tools.opt, f"--tspc-machine={profile}", "--tsp-semantics", "--tsp-structure",
                         f"--tsp-optimize=passes=fuse report={report}", "-o", "/dev/null"],
                        input=ir0, capture_output=True, check=True,
                    )
                    (choice,) = json.loads(report.read_text())["priced_choices"]
                self.assertEqual(choice["priced_by"], "schedule")
                for form in ("separate", "combined"):
                    self.assertLess(abs(choice[form]["cycles"] - cycles[form]) / cycles[form], 0.05, (form, cycles, choice))

    def test_poison_traps_a_provider_reached_later(self):
        """The poison mark stays on the program, so a provider that another pass or a later run reaches is caught."""
        tools = _tools()
        graph = model(
            [h.make_node("Mul", ["x", "y"], ["p"]), h.make_node("Add", ["p", "x"], ["out"])],
            [tensor("x", [2, 37], T.FLOAT), tensor("y", [2, 37], T.FLOAT)],
            [tensor("out", [2, 37], T.FLOAT)],
        )
        ir0 = subprocess.run([tools.driver, "--format=onnx"], input=graph.SerializeToString(deterministic=True),
                             capture_output=True, check=True).stdout
        for provider, later in (("merge", "--tsp-merge"), ("fuse", "--tsp-optimize=passes=fuse")):
            with self.subTest(provider=provider):
                run = subprocess.run(
                    [tools.opt, "--tsp-semantics", "--tsp-structure", "--tsp-optimize=poison-optional=true", later],
                    input=ir0, capture_output=True,
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(f"optional provider '{provider}' ran on a program compiled with optional providers poisoned",
                              run.stderr.decode())

    def test_evaluation_accounting_and_envelope_bounds(self):
        from tspc import evaluation as E

        req = E.EvaluationRequest(
            "a" * 64,
            {"profile": "mini"},
            "b" * 64,
            [E.Scenario("example")],
            requested_level="E3",
        )
        ev = E.evaluate_request(
            req,
            work_flops={"example": 1.0},
            required_bytes={"example": 1.0},
            peak_rate=1e6,
            peak_bw=1e6,
            group_costs=[E.GroupCost(0, 0, 100)],
            transfer_costs=[],
        )
        self.assertEqual(ev.attained_level, "E1")  # a hand-written cost; the next test reaches E2
        self.assertEqual(ev.evidence_domain, "scheduled")
        self.assertTrue(E.verify_evaluation_accounting(ev.to_dict()))

        bad_span = ev.to_dict()
        bad_span["elapsed_span_cycles"] = 1
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(bad_span)

        with self.assertRaises(ValueError):
            E.evaluate_request(
                req,
                work_flops={"example": 1.0},
                required_bytes={"example": 1.0},
                peak_rate=1e6,
                peak_bw=1e6,
                group_costs=[E.GroupCost(0, 0, 100)],
                transfer_costs=[],
                evidence_domain="ISS",
            )

        env = E.build_execution_envelope(
            program_identity="a" * 64,
            target_sha256="b" * 64,
            scheduler_policy="pipelined",
            credits={"stage0": 2, "stage1": 2},
            transfer_modes=("c2c",),
            variant_combination=("default",),
            population="xfer_bound",
            stage_durations=[12, 9],
            transfer_duration=20,
            independent_resources=True,
            max_inflight=2,
        )
        self.assertEqual(env.initiation_interval, 20)

        with self.assertRaises(ValueError):
            E.build_execution_envelope(
                program_identity="a" * 64,
                target_sha256="b" * 64,
                scheduler_policy="pipelined",
                credits={"stage0": 2, "stage1": 1},
                transfer_modes=("c2c",),
                variant_combination=("default",),
                population="mixed",
                stage_durations=[12, 9],
                transfer_duration=3,
                independent_resources=True,
                max_inflight=2,
                claim_proved_overlap=True,
            )

        bad_cred = ev.to_dict()
        bad_cred["envelope"] = E.build_execution_envelope(
            program_identity="a" * 64,
            target_sha256="b" * 64,
            scheduler_policy="pipelined",
            credits={"stage0": 2, "stage1": 1},
            transfer_modes=("c2c",),
            variant_combination=("default",),
            population="mixed",
            stage_durations=[12, 9],
            transfer_duration=3,
            independent_resources=True,
            max_inflight=2,
        ).to_dict()
        with self.assertRaises(ValueError):
            E.verify_evaluation_accounting(bad_cred)

    def test_level_e2_needs_the_compiled_program(self):
        from types import SimpleNamespace
        from tspc import evaluation as E
        from tspc.contracts import DeploymentConfig
        from tspc.pipeline import compile_onnx

        def compiled(op, ranks, folder):
            graph = model(
                [h.make_node(op, ["x", "y"], ["p"]), h.make_node("Add", ["p", "x"], ["out"])],
                [tensor("x", [2, 37], T.FLOAT), tensor("y", [2, 37], T.FLOAT)],
                [tensor("out", [2, 37], T.FLOAT)],
            )
            return compile_onnx(graph, work_dir=folder, config=DeploymentConfig(profile="mini", ranks=ranks))

        def estimate(facts, **options):
            request = E.EvaluationRequest(facts["source"], {"profile": "mini"}, facts["machine"], [E.Scenario("s")],
                                          requested_level=options.pop("level", "E3"))
            return E.evaluate_request(request, work_flops={"s": 1.0}, required_bytes={"s": 1.0}, peak_rate=1e6,
                                      peak_bw=1e6, **options).to_dict()

        with TemporaryDirectory(prefix="tspc-opt-") as td:
            other = compiled("Sub", 1, Path(td) / "other")
            for ranks in (1, 2):
                dep = compiled("Mul", ranks, Path(td) / f"mul{ranks}")
                facts = E.evaluate(dep)
                good = estimate(facts, deployment=dep)
                self.assertEqual((good["attained_level"], good["elapsed_span_cycles"]), ("E2", facts["cycles"]))
                self.assertEqual(good["group_costs"][0]["resources"], [f"chip{chip}" for chip in range(ranks)])
                self.assertTrue(E.verify_evaluation_accounting(json.loads(json.dumps(good)), deployment=dep))
                self.assertEqual(estimate(facts, deployment=dep, level="E1")["attained_level"], "E1")

                with self.assertRaisesRegex(ValueError, "supplies its own"):
                    estimate(facts, deployment=dep, group_costs=[E.GroupCost(0, 0, 1)])
                with self.assertRaisesRegex(ValueError, "another program"):
                    estimate(facts, deployment=other)
                with self.assertRaisesRegex(ValueError, "deployment changed"):
                    estimate(facts, deployment=SimpleNamespace(path=dep.path, identity="0" * 64))

                # A record that adds up in itself, but states another length than the program has.
                shorter = estimate(facts, group_costs=[E.GroupCost(0, 0, 1, tuple(good["group_costs"][0]["resources"]))])
                self.assertTrue(E.verify_evaluation_accounting(shorter))
                for name, record, artifact in (
                    ("no artifact", good, None),
                    ("another artifact", good, other),
                    ("hand-written cost", {**shorter, "attained_level": "E2"}, dep),
                    ("hand-written cost with the artifact's name",
                     {**shorter, "attained_level": "E2", "deployment": dep.identity}, dep),
                    ("another artifact's name", {**good, "deployment": other.identity}, other),
                    ("another program", {**good, "program_identity": "a" * 64}, dep),
                    ("another machine", {**good, "target_sha256": "b" * 64}, dep),
                    ("artifact name removed", {**good, "deployment": None}, dep),
                    ("another chip", {**good, "group_costs": [{**good["group_costs"][0], "resources": ["chip9"]}]}, dep),
                ):
                    with self.subTest(name, ranks=ranks), self.assertRaises(ValueError):
                        E.verify_evaluation_accounting(record, deployment=artifact)

    def test_estimates_cannot_claim_a_level_or_cost_they_do_not_support(self):
        from tspc import evaluation as E

        def estimate(level="E3", groups=(), domain="scheduled"):
            request = E.EvaluationRequest("a" * 64, {"profile": "mini"}, "b" * 64, [E.Scenario("s")], requested_level=level)
            return E.evaluate_request(
                request, work_flops={"s": 1.0}, required_bytes={"s": 1.0}, peak_rate=1e6, peak_bw=1e6,
                group_costs=list(groups), transfer_costs=[], evidence_domain=domain,
            ).to_dict()

        group = E.GroupCost(0, 0, 100)
        for name, record in {
            "analytical without groups": estimate(domain="analytical"),
            "analytical with a group": estimate(groups=[group], domain="analytical"),
            "scheduled without groups": estimate(),
        }.items():
            with self.subTest(name):
                self.assertEqual(record["attained_level"], "E1")
                self.assertTrue(E.verify_evaluation_accounting(record))
                with self.assertRaises(ValueError):
                    E.verify_evaluation_accounting({**record, "attained_level": "E2"})
        self.assertEqual(estimate("E0")["attained_level"], "E0")

        good = estimate(groups=[group])
        self.assertTrue(E.verify_evaluation_accounting(good))
        for name, change in {
            "groups dropped": {"group_costs": []},
            "groups and span dropped": {"group_costs": [], "elapsed_span_cycles": 0},
            "groups dropped below E2": {"group_costs": [], "elapsed_span_cycles": 0, "attained_level": "E1"},
            "one-cycle cost": {"scenario_costs": {"s": 1}},
            "relabelled E3": {"attained_level": "E3"},
            "relabelled ISS": {"attained_level": "E3", "evidence_domain": "ISS"},
            "level removed": {"attained_level": None},
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                E.verify_evaluation_accounting({**good, **change})

    def test_memory_budget_needs_an_estimate_for_every_region(self):
        from tspc.artifact_cache import BoundedRegionCompiler, CacheCapacityError, RegionCache

        with TemporaryDirectory(prefix="tspc-rcbudget-") as td:
            compiler = BoundedRegionCompiler(RegionCache(Path(td) / "cache"), max_memory_bytes=1)
            built = []
            for sizes in ((None, None), (1, None), (True, 1)):
                regions = [{"key": digit * 64, "memory_bytes": size} for digit, size in zip("ab", sizes)]
                with self.subTest(sizes), self.assertRaises(CacheCapacityError):
                    compiler.compile_regions(regions, lambda d, r: built.append(r), lambda p, r: None)
            self.assertEqual(built, [])

    def test_region_cache_key_region_id_and_parallel_builds(self):
        from tspc.artifact_cache import BoundedRegionCompiler, CacheCapacityError, RegionCache, region_cache_key

        base = dict(
            canonical_structure="sha256:s",
            ports=[("x", [1, 16], "f32", "data")],
            constants="sha256:c",
            numerical_policy="strict",
            guard="none",
            distribution="local",
            layout="row",
            provider="mandatory",
            toolchain="tc1",
            target_sha256="tgt1",
            timing_digest="tm1",
        )
        self.assertNotEqual(region_cache_key(**base, region_id="layer_0"), region_cache_key(**base, region_id="layer_1"))

        with TemporaryDirectory(prefix="tspc-rcpar-") as td:
            rc = RegionCache(Path(td) / "cache", max_entries=8)
            brc = BoundedRegionCompiler(rc, max_workers=2)
            regs = [{"key": region_cache_key(**base, region_id=f"r{i}"), "id": i} for i in range(2)]

            def slow_build(dpath, reg):
                time.sleep(0.25)
                (dpath / "region.json").write_text(json.dumps({"id": reg["id"]}))

            t0 = time.monotonic()
            brc.compile_regions(regs, slow_build, lambda p, r: None)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.45, f"Region builds serialized under lock: {elapsed:.3f}s")

            brc_mem = BoundedRegionCompiler(rc, max_workers=2, max_memory_bytes=100)
            with self.assertRaises((CacheCapacityError, ValueError)):
                brc_mem.compile_regions(
                    [{"key": region_cache_key(**base, region_id="big"), "memory_bytes": 200}],
                    slow_build,
                    lambda p, r: None,
                )

    def test_history_replay_executes_real_commits_and_rejects_invalid_revs(self):
        import optimization_history_check as h_mod

        repo_root = os.environ.get("TSPC_REPO_ROOT") or str(ROOT.parents[1])
        ns = types.SimpleNamespace(repo_root=repo_root, sched=os.environ.get("TSPC_SCHED"))
        if not h_mod._is_git_repo(Path(repo_root)):
            self.fail(f"Git repo with historical compiler commits required at {repo_root} (set TSPC_REPO_ROOT)")

        # 1. Nonexistent fix commits must NEVER report fix_verified_in_workspace=True.
        orig_defs = h_mod.HISTORICAL_DEFECTS
        try:
            h_mod.HISTORICAL_DEFECTS = [dict(x, fix_commit="nonexistent-revision-control") for x in orig_defs]
            bogus_res = h_mod.reproduce_from_git_commits(ns)
        finally:
            h_mod.HISTORICAL_DEFECTS = orig_defs
        self.assertTrue(bogus_res["git_available"])
        for rec in bogus_res["records"]:
            self.assertFalse(rec["fix_commit_resolved"], rec)
            self.assertFalse(rec["fix_verified_in_workspace"], rec)

        # 2. Real historical commits execute genuine tests and do not fake unbuilt C++ origin_bug_reproduced.
        real_res = h_mod.reproduce_from_git_commits(ns)
        by_id = {r["id"]: r for r in real_res["records"]}
        for py_id in ("hist-edge-contract-6d4f17c", "hist-topk-tie-suffix-8616a15"):
            rec = by_id[py_id]
            self.assertTrue(rec["origin_executed"], rec)
            self.assertTrue(rec["origin_bug_reproduced"], rec)
            self.assertTrue(rec["fix_executed"], rec)
            self.assertTrue(rec["fix_verified_in_workspace"], rec)
        for unbuilt_id in ("hist-repeated-return-449bad6", "hist-weightgroup-race-87c3cce", "hist-lastread-select-4aea5c1"):
            rec = by_id[unbuilt_id]
            self.assertTrue(rec["origin_commit_resolved"], rec)
            self.assertTrue(rec["fix_commit_resolved"], rec)
            self.assertFalse(rec["origin_executed"], rec)
            self.assertFalse(rec["origin_bug_reproduced"], rec)

    def test_history_replay_runs_pinned_pair_from_any_directory(self):
        """Replays import the archived package wherever they start, and an ancestor cannot pose as the fix."""
        import optimization_history_check as h_mod

        repo_root = os.environ.get("TSPC_REPO_ROOT") or str(ROOT.parents[1])
        ns = types.SimpleNamespace(repo_root=repo_root, sched=os.environ.get("TSPC_SCHED"))
        python_ids = {"hist-edge-contract-6d4f17c", "hist-topk-tie-suffix-8616a15"}
        original, start = h_mod.HISTORICAL_DEFECTS, os.getcwd()

        def replay(defects):
            h_mod.HISTORICAL_DEFECTS = defects
            try:
                return h_mod.reproduce_from_git_commits(ns)["records"]
            finally:
                h_mod.HISTORICAL_DEFECTS = original

        try:
            os.chdir(ROOT)  # holds the current tspc package
            for rec in replay([x for x in original if x["id"] in python_ids]):
                with self.subTest(rec["id"], cwd="package_root"):
                    self.assertTrue(rec["origin_bug_reproduced"] and rec["fix_verified_in_workspace"], rec)
        finally:
            os.chdir(start)
        for rec in replay([dict(x, fix_commit=x["origin_commit"] + "~1") for x in original]):
            with self.subTest(rec["id"], fix="ancestor of the origin"):
                self.assertTrue(rec["fix_commit_resolved"], rec)
                self.assertFalse(rec["fix_verified_in_workspace"], rec)

    def test_graph_literal_constants_and_facts_struct_map_shapes(self):
        tools = _tools()

        # Mutating tsp_source.literal / tsp_struct.literal payload caught by tsp.graph.constants.
        g_lit = model(
            [h.make_node("Add", ["x", "c"], ["z"])],
            [tensor("x", [1, 16], T.FLOAT)],
            [tensor("z", [1, 16], T.FLOAT)],
            [nh.from_array(np.ones((1, 16), dtype=np.float32), "c")],
        )
        ir0_lit = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=g_lit.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout.decode()
        idx_lit = subprocess.run(
            [tools.opt, "--tsp-index"],
            input=ir0_lit,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

        m_val = re.search(r'(tsp_source\.literal\b[^\n]*?value = ")((?:[^"\\]|\\.)+)(")', idx_lit)
        self.assertIsNotNone(m_val, idx_lit)
        raw_val = m_val.group(2)
        self.assertIn(r"\80?", raw_val, raw_val)
        flipped = raw_val.replace(r"\80?", r"\00@", 1)
        tampered_lit = idx_lit[: m_val.start(2)] + flipped + idx_lit[m_val.end(2) :]
        chk_lit = subprocess.run([tools.opt, "--verify-roundtrip"], input=tampered_lit, text=True, capture_output=True)
        self.assertNotEqual(chk_lit.returncode, 0, "Tampered tsp_source.literal payload was accepted by verifyGraph!")

        ir1_lit = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure"],
            input=ir0_lit,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        self.assertIn("constants = [", _get_module_attr(ir1_lit, "tsp.graph"))

        # 10b: Facts.cpp preserves dynamic shape equality across tsp_struct.map at IR-1.
        g_dyn = model(
            [h.make_node("Relu", ["x"], ["z"])],
            [tensor("x", ["batch", 3], T.FLOAT)],
            [tensor("z", ["batch", 3], T.FLOAT)],
        )
        ir0_dyn = subprocess.run(
            [tools.driver, "--format=onnx"],
            input=g_dyn.SerializeToString(deterministic=True),
            capture_output=True,
            check=True,
        ).stdout
        ir1_dyn = subprocess.run(
            [tools.opt, "--tsp-semantics", "--tsp-structure"],
            input=ir0_dyn,
            capture_output=True,
            check=True,
        ).stdout.decode()
        facts_str = _get_module_attr(ir1_dyn, "tsp.facts")
        dims = re.findall(r"array<i64:\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),", facts_str)
        self.assertGreaterEqual(len(dims), 2, facts_str)
        reps = {int(v): int(rep) for v, axis, rep in dims if int(axis) == 0}
        self.assertEqual(len(set(reps.values())), 1, f"Lost dynamic dim equality across tsp_struct.map: {facts_str}")
