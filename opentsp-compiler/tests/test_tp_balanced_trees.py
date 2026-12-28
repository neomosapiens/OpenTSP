"""Durable native ISS regressions for non-aligned BalancedFold TP reduction trees.

Verifies that non-aligned contraction splits where a uniform balanced all_reduce differs from
BalancedFold (K=5 tp:4 -> [1,1,2,1], K=6 tp:4 -> [1,1,2,2], K=8 tp:5 -> [1,1,2,2,2]) preserve
canonical BalancedFold grouping across rank boundaries,
exact raw IEEE bytes against both an independent Python BalancedFold oracle and the single-chip
(ranks=1) ISS execution, signed-zero parity, downstream Equal/Greater predicates, F32 all_reduce +
arith.truncf SSA wiring, and aligned single-all_reduce controls (K=5 tp:2 -> [4,1]).
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_device_distributed as dist
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _balanced_fold_dot(w_vals, v_vals, npdt):
    # Products are formed in npdt and accumulated in F32 via BalancedFold (matching DeviceTensor.h).
    stack = []
    for wv, vv in zip(w_vals, v_vals, strict=True):
        prod = np.float32(np.float32(npdt(wv)) * np.float32(npdt(vv)))
        weight = 1
        while stack and stack[-1][0] == weight:
            lw, lv = stack.pop()
            prod = np.float32(lv + prod)
            weight += lw
        stack.append((weight, prod))
    res = stack.pop()[1]
    while stack:
        res = np.float32(stack.pop()[1] + res)
    return npdt(res)


def _check_all_reduce_f32(phys, dtype, expect_chips=None):
    op_lines = [ln.strip() for ln in phys.splitlines() if not ln.lstrip().startswith("module attributes")]
    ar_lines = [ln for ln in op_lines if "tsp_part.all_reduce" in ln]
    assert ar_lines, "expected tsp_part.all_reduce op in physical IR"
    ar_results = set()
    for ln in ar_lines:
        m = re.match(
            r"^(%\S+)\s*=\s*tsp_part\.all_reduce\b.*?chips\s*\[([^\]]*)\].*?:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)\s*$",
            ln,
        )
        assert m is not None, f"unrecognized tsp_part.all_reduce op form: {ln[:240]}"
        lhs, chips_s, args_s, ress_s = m.groups()
        if expect_chips is not None:
            got_chips = [int(x.strip()) for x in chips_s.split(",") if x.strip()]
            assert got_chips == expect_chips, f"chips mismatch: got {got_chips} != {expect_chips} in {ln[:240]}"
        arg_types = [t.strip() for t in args_s.split(",") if t.strip()]
        res_types = [t.strip() for t in ress_s.split(",") if t.strip()]
        assert arg_types and arg_types == res_types, f"arg/res mismatch: {ln[:240]}"
        for t in arg_types:
            assert re.fullmatch(r"vector<\d+xf32>", t), f"non-f32 all_reduce type {t!r}: {ln[:240]}"
        if ":" in lhs:
            base, n_str = lhs.rsplit(":", 1)
            ar_results |= {f"{base.strip()}#{i}" for i in range(int(n_str))} | {base.strip()}
        else:
            ar_results.add(lhs.strip())
    if dtype == np.float16:
        trunc_uses = set()
        for ln in op_lines:
            if "arith.truncf" in ln and re.search(r"vector<\d+xf32>\s+to\s+vector<\d+xf16>", ln):
                rhs = ln.split("=", 1)[-1]
                for tok in re.findall(r"%[\w#]+", rhs):
                    trunc_uses.add(tok)
        assert ar_results & trunc_uses, f"expected arith.truncf consuming all_reduce result {sorted(ar_results)[:6]}"
    return len(ar_lines)


def _check_raw_bytes(got, want):
    for name, ref in want.items():
        actual = got[name].reshape(ref.shape)
        assert actual.dtype == ref.dtype, (name, actual.dtype, ref.dtype)
        assert actual.tobytes() == ref.tobytes(), (
            f"{name}: got {actual} ({actual.tobytes().hex()}) != want {ref} ({ref.tobytes().hex()})"
        )


def _model(name, odt, npdt, w_vals, v_vals, *, const_v=False, decide=True):
    k = len(w_vals)
    inputs = [h.make_tensor_value_info("x", odt, [1, 1]), h.make_tensor_value_info("w", odt, [1, k])]
    inits = []
    if const_v:
        inits.append(nh.from_array(np.array([[c] for c in v_vals], npdt), "v"))
    else:
        inputs.append(h.make_tensor_value_info("v", odt, [k, 1]))
    nodes = [h.make_node("MatMul", ["x", "w"], ["h"]), h.make_node("MatMul", ["h", "v"], ["y"])]
    outs = [h.make_tensor_value_info("y", odt, [1, 1])]
    if decide:
        inits.append(nh.from_array(np.array(1, dtype=npdt), "one"))
        inits.append(nh.from_array(np.array(0, dtype=npdt), "zero"))
        nodes.append(h.make_node("Equal", ["y", "one"], ["eq1"]))
        nodes.append(h.make_node("Greater", ["y", "zero"], ["gt0"]))
        outs.append(h.make_tensor_value_info("eq1", T.BOOL, [1, 1]))
        outs.append(h.make_tensor_value_info("gt0", T.BOOL, [1, 1]))
    m = h.make_model(h.make_graph(nodes, name, inputs, outs, inits), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _run_case(args, profile, mode, label, mesh, expect_chips, odt, npdt, w_vals, v_vals, *, const_v, decide=True, expect_ref_match=True):
    x = np.ones((1, 1), npdt)
    w = np.array([w_vals], npdt)
    feed = {"x": x, "w": w} if const_v else {"x": x, "w": w, "v": np.array([[c] for c in v_vals], npdt)}
    m = _model(label, odt, npdt, w_vals, v_vals, const_v=const_v, decide=decide)
    raw = m.SerializeToString(deterministic=True)

    # Independent BalancedFold oracle + real single-chip ISS baseline (exact plan-invariance contract).
    ref_eval = dict(zip([o.name for o in m.graph.output], ReferenceEvaluator(m).run(None, feed), strict=True))
    bf_y = np.array([[_balanced_fold_dot(w_vals, v_vals, npdt)]], npdt)
    want = {"y": bf_y} if decide else ref_eval
    if decide:
        want["eq1"] = np.array([[bf_y.item() == 1]], np.bool_)
        want["gt0"] = np.array([[bf_y.item() > 0]], np.bool_)
    if expect_ref_match:
        _check_raw_bytes(ref_eval, want)
    with tempfile.TemporaryDirectory() as td:
        dep1 = compile_onnx(m, work_dir=td, config=DeploymentConfig(profile=profile, ranks=1))
        with load(dep1) as s1:
            got1 = s1.invoke(feed).outputs
    _check_raw_bytes(got1, want)

    phys, manifest = dist.compile_dist_program(args, profile, mode, raw, dist_opts=f"mode=constrained mesh={mesh}")
    n_chips = int(mesh.split(":")[1])
    assert manifest["chips"] == n_chips, (label, profile, mode, manifest["chips"], n_chips)
    ar_count = _check_all_reduce_f32(phys, npdt, expect_chips=expect_chips)
    abi, vectors = dist.encode_abi_vectors(manifest, feed, want, dist.d.PROFILES[profile])
    cycles, bufs = dist.preload_and_run_system(profile, manifest, vectors, manifest["results"], want, abi, verify_c2c=True)
    got = {nm: bufs[i].reshape(ref.shape) for i, (nm, ref) in enumerate(want.items())}
    _check_raw_bytes(got, want)
    return {
        "id": f"{label}/{mesh}/{profile}/{mode}/cv{int(const_v)}",
        "chips": manifest["chips"],
        "hops": manifest["plane_hops"],
        "cycles": cycles,
        "all_reduce_count": ar_count,
    }


def _run_all(args):
    results = []
    # (label, mesh, exp_chips, odt, npdt, w_vals, v_vals, decide, expect_ref_match)
    specs = [
        # Non-aligned tp>=4: uniform balanced disagrees with BalancedFold (all match ReferenceEvaluator too).
        ("k5_tp4_f32", "tp:4", [0, 3], T.FLOAT, np.float32, [8192, 0, -8192, 0, 1], [8192, 1, 8192, 1, 1], True, True),
        ("k5_tp4_f16", "tp:4", [0, 3], T.FLOAT16, np.float16, [8192, 0, -8192, 0, 1], [8192, 1, 8192, 1, 1], True, True),
        ("k6_tp4_f32", "tp:4", [0, 3], T.FLOAT, np.float32, [8192, 0, -8192, 0, 1, 0], [8192, 1, 8192, 1, 1, 0], True, True),
        ("k6_tp4_f16", "tp:4", [0, 3], T.FLOAT16, np.float16, [8192, 0, -8192, 0, 1, 0], [8192, 1, 8192, 1, 1, 0], True, True),
        # K=8 tp=5 -> [1,1,2,2,2]: neither uniform balanced nor linear matches BalancedFold ((r0+r1)+r2)+(r3+r4).
        # ReferenceEvaluator uses left-to-right accumulation and disagrees with single-chip BalancedFold on a(f16) & b(f32).
        ("k8_tp5_f32_a", "tp:5", [0, 3], T.FLOAT, np.float32, [0, 0, 1, 0, 8192, 0, -8192, 0], [1, 1, 1, 1, 8192, 1, 8192, 1], True, True),
        ("k8_tp5_f16_a", "tp:5", [0, 3], T.FLOAT16, np.float16, [0, 0, 1, 0, 8192, 0, -8192, 0], [1, 1, 1, 1, 8192, 1, 8192, 1], True, False),
        ("k8_tp5_f32_b", "tp:5", [0, 3], T.FLOAT, np.float32, [0, 0, 8192, 0, -8192, 0, 1, 0], [1, 1, 8192, 1, 8192, 1, 1, 1], True, False),
        # Zero/signed-zero parity with single-chip BalancedFold (no dummy zero sums).
        ("k5_tp4_f32_neg0", "tp:4", [0, 3], T.FLOAT, np.float32, [-0.0] * 5, [1.0] * 5, False, True),
        ("k5_tp4_f16_neg0", "tp:4", [0, 3], T.FLOAT16, np.float16, [-0.0] * 5, [1.0] * 5, False, True),
        # Aligned control: K=5 tp:2 -> [4,1] keeps single 2-chip all_reduce.
        ("k5_tp2_f32_ctrl", "tp:2", [0, 1], T.FLOAT, np.float32, [0, 0, 8192, -8192, 1], [1, 1, 8192, 8192, 1], True, True),
    ]
    for profile in ("mini", "ref"):
        for mode in ("mandatory", "selected"):
            for label, mesh, exp_chips, odt, npdt, wv, vv, decide, exp_ref in specs:
                n_chips = int(mesh.split(":")[1])
                for cv in (False, True):
                    # F16 constant-weight cuts inside a single MXM block gather exact activation shards
                    # via a full-rank F32 all_reduce before the uncut matvec_const block.
                    chips_here = list(range(n_chips)) if (npdt == np.float16 and cv) else exp_chips
                    results.append(
                        _run_case(
                            args, profile, mode, label, mesh, chips_here, odt, npdt, wv, vv,
                            const_v=cv, decide=decide, expect_ref_match=exp_ref,
                        )
                    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--report", type=Path, default=None)
    ns = parser.parse_args()
    out = _run_all(ns)
    text = json.dumps({"m2_balanced_trees": out, "count": len(out)}, indent=2) + "\n"
    if ns.report:
        ns.report.write_text(text)
    print(text, end="")
