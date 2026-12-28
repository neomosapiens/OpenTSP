"""Durable native ISS regressions for single-MXM-block integrity under F16 constant-weight TP.

Verifies that when a TP cut falls inside an indivisible F16 MXM block (offset % lanes != 0) with a
dense constant second factor, lowering exchanges disjoint exact-F32 activation shards via a typed
F32 all_reduce (padded with IEEE -0.0 identity) and narrows once back to F16 before running the
uncut matvec_const block. Anchors raw IEEE bytes to real single-chip (ranks=1) ISS execution across
mini and ref, mandatory and selected, multi-row, tail, rank-remap, IEEE edges, and aligned controls.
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compiler_device_distributed as dist
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _check_all_reduce_f32_and_trunc(phys):
    op_lines = [ln.strip() for ln in phys.splitlines() if not ln.lstrip().startswith("module attributes")]
    ar_lines = [ln for ln in op_lines if "tsp_part.all_reduce" in ln]
    assert ar_lines, "expected tsp_part.all_reduce in physical IR"
    trunc_defs = {}
    mv_uses = set()
    for ln in op_lines:
        mt = re.match(r"^(%\S+)\s*=\s*arith\.truncf\b(.*?)\s*:\s*vector<\d+xf32>\s+to\s+vector<\d+xf16>", ln)
        if mt:
            trunc_defs[mt.group(1).strip()] = set(re.findall(r"%[\w#]+", mt.group(2)))
        if "tsp_tile.matvec_const" in ln:
            rhs = ln.split("=", 1)[-1]
            mv_uses.update(re.findall(r"%[\w#]+", rhs))
    all_trunc_srcs = set().union(*trunc_defs.values()) if trunc_defs else set()
    for ln in ar_lines:
        m = re.match(
            r"^(%\S+)\s*=\s*tsp_part\.all_reduce\b.*?chips\s*\[([^\]]*)\].*?:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)\s*$",
            ln,
        )
        assert m is not None, f"unrecognized all_reduce: {ln[:240]}"
        lhs, chips_s, args_s, ress_s = m.groups()
        chips = [int(x.strip()) for x in chips_s.split(",") if x.strip()]
        assert len(chips) >= 2 and len(set(chips)) == len(chips), f"invalid chips {chips}: {ln[:240]}"
        arg_types = [t.strip() for t in args_s.split(",") if t.strip()]
        res_types = [t.strip() for t in ress_s.split(",") if t.strip()]
        assert arg_types and arg_types == res_types, ln[:240]
        assert len(arg_types) % len(chips) == 0, f"arity not divisible by chips: {ln[:240]}"
        for t in arg_types:
            assert re.fullmatch(r"vector<\d+xf32>", t), f"non-f32 all_reduce {t}: {ln[:240]}"
        n_per_rank = len(arg_types) // len(chips)
        if ":" in lhs:
            base, n_str = lhs.rsplit(":", 1)
            assert int(n_str) == len(res_types), (lhs, len(res_types))
            owner_res = [f"{base.strip()}#{i}" for i in range(n_per_rank)]
        else:
            assert len(res_types) == 1
            owner_res = [lhs.strip()]
        # Every owner-0 all_reduce result vector must flow into arith.truncf f32->f16.
        for rv in owner_res:
            assert rv in all_trunc_srcs, f"owner result {rv} not consumed by arith.truncf in {ln[:240]}"
    mv_lines = [ln for ln in op_lines if "tsp_tile.matvec_const" in ln]
    return len(ar_lines), len(mv_lines)


def _check_raw_bytes(got, want):
    for name, ref in want.items():
        actual = got[name].reshape(ref.shape)
        assert actual.dtype == ref.dtype, (name, actual.dtype, ref.dtype)
        if ref.dtype.kind == "f" and np.isnan(ref).any():
            assert np.array_equal(np.isnan(actual), np.isnan(ref)), (name, actual, ref)
            fin = ~np.isnan(ref)
            assert actual[fin].tobytes() == ref[fin].tobytes(), (name, actual[fin], ref[fin])
        else:
            assert actual.tobytes() == ref.tobytes(), (
                f"{name}: got {actual} ({actual.tobytes().hex()}) != want {ref} ({ref.tobytes().hex()})"
            )


def _make_model(name, x_shape, w_shape, v_arr, *, decide=False):
    m_rows, x_k = x_shape
    _, k_inner = w_shape
    _, n_out = v_arr.shape
    inputs = [
        h.make_tensor_value_info("x", T.FLOAT16, [m_rows, x_k]),
        h.make_tensor_value_info("w", T.FLOAT16, [x_k, k_inner]),
    ]
    inits = [nh.from_array(v_arr, "v")]
    nodes = [h.make_node("MatMul", ["x", "w"], ["h"]), h.make_node("MatMul", ["h", "v"], ["y"])]
    outs = [h.make_tensor_value_info("y", T.FLOAT16, [m_rows, n_out])]
    if decide:
        inits.append(nh.from_array(np.array(1, np.float16), "one"))
        inits.append(nh.from_array(np.array(0, np.float16), "zero"))
        nodes.append(h.make_node("Equal", ["y", "one"], ["eq1"]))
        nodes.append(h.make_node("Greater", ["y", "zero"], ["gt0"]))
        outs.append(h.make_tensor_value_info("eq1", T.BOOL, [m_rows, n_out]))
        outs.append(h.make_tensor_value_info("gt0", T.BOOL, [m_rows, n_out]))
    m = h.make_model(h.make_graph(nodes, name, inputs, outs, inits), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _run_case(args, profile, mode, label, dist_opts, n_chips, m, feed, *, expect_single_mv=None, expect_y=None):
    with tempfile.TemporaryDirectory() as td:
        dep1 = compile_onnx(m, work_dir=td, config=DeploymentConfig(profile=profile, ranks=1))
        with load(dep1) as s1:
            want = s1.invoke(feed).outputs
    if expect_y is not None:
        assert want["y"].tobytes() == np.array(expect_y, np.float16).reshape(want["y"].shape).tobytes(), (label, want["y"])
        if "eq1" in want:
            assert bool(want["eq1"].item()) is True and bool(want["gt0"].item()) is True, (label, want)
    phys, manifest = dist.compile_dist_program(
        args, profile, mode, m.SerializeToString(deterministic=True), dist_opts=dist_opts
    )
    assert manifest["chips"] == n_chips, (label, manifest["chips"], n_chips)
    ar_n, mv_n = _check_all_reduce_f32_and_trunc(phys)
    if expect_single_mv is not None:
        assert mv_n == expect_single_mv, f"{label}: expected {expect_single_mv} matvec_const ops, got {mv_n}"
    abi, vectors = dist.encode_abi_vectors(manifest, feed, want, dist.d.PROFILES[profile])
    cycles, bufs = dist.preload_and_run_system(profile, manifest, vectors, manifest["results"], want, abi, verify_c2c=True)
    got = {nm: bufs[i].reshape(ref.shape) for i, (nm, ref) in enumerate(want.items())}
    _check_raw_bytes(got, want)
    return {"id": f"{label}/{profile}/{mode}", "chips": manifest["chips"], "cycles": cycles, "ar": ar_n, "mv": mv_n}


def _run_all(args):
    out = []
    v4 = np.array([[8192], [1], [8192], [1]], np.float16)
    m4 = _make_model("k4_f16_cv", (1, 1), (1, 4), v4, decide=True)
    f4 = {"x": np.ones((1, 1), np.float16), "w": np.array([[8192, 1, -8192, 0]], np.float16)}

    # Multi-row + tail columns (2 rows x 19 cols) with split K=4.
    v_mr = np.zeros((4, 19), np.float16)
    v_mr[:, 0] = [8192, 1, 8192, 1]
    v_mr[:, 18] = [8192, 1, 8192, 1]
    m_mr = _make_model("k4_mr_tail", (2, 1), (1, 4), v_mr)
    f_mr = {"x": np.ones((2, 1), np.float16), "w": np.array([[8192, 1, -8192, 0]], np.float16)}

    # IEEE edges on split K=4 const V.
    m_edge = _make_model("k4_edges", (1, 1), (1, 4), np.ones((4, 1), np.float16))
    edge_feeds = [
        ("neg0", {"x": np.ones((1, 1), np.float16), "w": np.array([[-0.0, -0.0, -0.0, -0.0]], np.float16)}),
        ("mix0", {"x": np.ones((1, 1), np.float16), "w": np.array([[-0.0, +0.0, -0.0, +0.0]], np.float16)}),
        ("inf", {"x": np.ones((1, 1), np.float16), "w": np.array([[np.inf, 1.0, 0.0, 0.0]], np.float16)}),
        ("nan", {"x": np.ones((1, 1), np.float16), "w": np.array([[np.inf, 0.0, -np.inf, 0.0]], np.float16)}),
    ]

    # Aligned K=32 on mini (lanes=16 -> [16,16] aligned -> 2 separate partial matvec_const ops, NO gather!).
    v32 = np.ones((32, 1), np.float16)
    m32 = _make_model("k32_aligned", (1, 1), (1, 32), v32)
    f32_in = {"x": np.ones((1, 1), np.float16), "w": np.arange(32, dtype=np.float16).reshape(1, 32)}

    for profile in ("mini", "ref"):
        for mode in ("mandatory", "selected"):
            # 1. Exact K=4 tp:2 single-MXM-block parity (tp:1=1.0/003c == tp:2=1.0/003c).
            out.append(_run_case(args, profile, mode, "k4_tp2_exact", "mode=constrained mesh=tp:2", 2, m4, f4, expect_single_mv=1, expect_y=[[1.0]]))
            # 2. Rank remap binding=1,0.
            out.append(_run_case(args, profile, mode, "k4_tp2_remap", "mode=constrained mesh=tp:2 binding=1,0", 2, m4, f4, expect_single_mv=1, expect_y=[[1.0]]))
            # 3. Multi-row + tail vector.
            out.append(_run_case(args, profile, mode, "k4_mr_tail", "mode=constrained mesh=tp:2", 2, m_mr, f_mr))
            # 4. IEEE edges.
            for tag, ef in edge_feeds:
                out.append(_run_case(args, profile, mode, f"k4_edge_{tag}", "mode=constrained mesh=tp:2", 2, m_edge, ef, expect_single_mv=1))
            # 5. Aligned block boundary control on mini (lanes=16 -> [16,16] stays split, 2 matvec_const).
            if profile == "mini":
                out.append(_run_case(args, profile, mode, "k32_aligned_no_gather", "mode=constrained mesh=tp:2", 2, m32, f32_in, expect_single_mv=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--report", type=Path, default=None)
    ns = parser.parse_args()
    res = _run_all(ns)
    text = json.dumps({"m2_mxm_block_integrity": res, "count": len(res)}, indent=2) + "\n"
    if ns.report:
        ns.report.write_text(text)
    print(text, end="")
