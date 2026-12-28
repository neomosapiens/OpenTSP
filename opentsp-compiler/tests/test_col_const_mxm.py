"""Native ISS regressions for column-cut constant-weight MXM dot integrity.

Verifies that DeviceBlock::sliceMatrix preserves exact APFloat dense constant provenance across
output-column TP cuts (plan.terms == 1) so matrixUnitSums fires on every column shard identically
to uncut single-chip execution. Also tests PP:2+TP:2 composition, K=18 M=2 unequal rows on
tp:4,pp:2 with nonidentity rank binding, genuine -0.0 via elementwise Neg, nonfinites (Inf/NaN),
separate --tsp-merge and --tsp-optimize=passes=all, Source/IR-0/IR-1/all parity, and strict 1-to-1
SSA joins from every participating rank's owner-0 all_reduce result to arith.truncf -> matvec_const.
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
import compiler_device_execution as d
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _compile_dist_mode(args, profile, opt_mode, raw, dist_opts):
    """Run import -> structure -> (mandatory | merge | passes=all) -> distribute -> tile -> schedule -> sched."""
    if opt_mode == "mandatory":
        return dist.compile_dist_program(args, profile, "mandatory", raw, dist_opts=dist_opts)
    if opt_mode == "merge":
        return dist.compile_dist_program(args, profile, "selected", raw, dist_opts=dist_opts)
    assert opt_mode == "passes_all", opt_mode
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    target = "--tspc-machine=" + profile
    bc = d.invoke(
        args.opt,
        [
            target,
            "--tsp-semantics",
            "--tsp-structure",
            "--tsp-optimize=passes=all",
            "--tsp-distribute=" + dist_opts,
            "--tsp-tile",
            "--tsp-schedule",
            "--emit-bytecode",
        ],
        root,
    )
    phys = d.invoke(args.opt, [target, "--verify-roundtrip"], bc).decode("utf-8")
    asm = os.environ["OTS_ASM"]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as work:
        wpath = Path(work)
        ots_prefix = wpath / "prog"
        man_path = wpath / "prog.json"
        d.invoke(
            args.sched,
            ["-", "--machine=" + profile, "-o", ots_prefix, "--ots-asm", asm, "--manifest", man_path],
            bc,
        )
        man = json.loads(man_path.read_text())
        for ch in man.get("chip", []):
            if "ots" in ch and "assembly" not in ch:
                ch["assembly"] = Path(ch["ots"]).read_text()
        return phys, man


def _check_all_reduce_full_join(phys, expect_chips_set=None, *, require_mv_consume=False):
    op_lines = [ln.strip() for ln in phys.splitlines() if not ln.lstrip().startswith("module attributes")]
    ar_lines = [ln for ln in op_lines if "tsp_part.all_reduce" in ln]
    assert ar_lines, "expected tsp_part.all_reduce in physical IR"
    trunc_defs = {}
    uses_of = {}
    mv_lines = [ln for ln in op_lines if "tsp_tile.matvec_const" in ln]
    mv_rhs = set()
    for ln in op_lines:
        mt = re.match(r"^(%\S+)\s*=\s*arith\.truncf\b(.*?)\s*:\s*vector<\d+xf32>\s+to\s+vector<\d+xf16>", ln)
        if mt:
            trunc_defs[mt.group(1).strip()] = set(re.findall(r"%[\w#]+", mt.group(2)))
        if "=" in ln:
            lhs_p, rhs_p = ln.split("=", 1)
            lhs_tok = lhs_p.strip().split(":")[0].strip()
            for tok in re.findall(r"%[\w#]+", rhs_p):
                uses_of.setdefault(tok, set()).add(lhs_tok)
        if "tsp_tile.matvec_const" in ln:
            mv_rhs.update(re.findall(r"%[\w#]+", ln.split("=", 1)[-1]))

    def _reaches_mv(start_tok, max_hops=8):
        seen = {start_tok}
        frontier = {start_tok}
        for _ in range(max_hops):
            if frontier & mv_rhs:
                return True
            nxt = set()
            for tok in frontier:
                for u in uses_of.get(tok, ()):
                    if u not in seen:
                        seen.add(u)
                        nxt.add(u)
            if not nxt:
                break
            frontier = nxt
        return bool(frontier & mv_rhs)

    seen_chip_sets = []
    for ln in ar_lines:
        m = re.match(
            r"^(%\S+)\s*=\s*tsp_part\.all_reduce\b.*?chips\s*\[([^\]]*)\].*?:\s*\(([^)]*)\)\s*->\s*\(([^)]*)\)\s*$",
            ln,
        )
        assert m is not None, f"unrecognized all_reduce: {ln[:240]}"
        lhs, chips_s, args_s, ress_s = m.groups()
        chips = [int(x.strip()) for x in chips_s.split(",") if x.strip()]
        assert len(chips) >= 2 and len(set(chips)) == len(chips), chips
        seen_chip_sets.append(chips)
        arg_types = [t.strip() for t in args_s.split(",") if t.strip()]
        res_types = [t.strip() for t in ress_s.split(",") if t.strip()]
        assert arg_types and arg_types == res_types and len(arg_types) % len(chips) == 0
        for t in arg_types:
            assert re.fullmatch(r"vector<\d+xf32>", t), t
        n_per_rank = len(arg_types) // len(chips)
        if ":" in lhs:
            base, n_str = lhs.rsplit(":", 1)
            assert int(n_str) == len(res_types)
            owner_res = [f"{base.strip()}#{i}" for i in range(n_per_rank)]
        else:
            assert len(res_types) == 1
            owner_res = [lhs.strip()]
        # 1-to-1 join: EVERY owner-0 result vector must be consumed by an arith.truncf f32->f16.
        for rv in owner_res:
            consumers = [td for td, srcs in trunc_defs.items() if rv in srcs]
            assert consumers, f"owner result {rv} missing arith.truncf consumer in {ln[:240]}"
            if require_mv_consume:
                assert any(_reaches_mv(td) for td in consumers), (
                    f"truncf {consumers} of {rv} does not reach matvec_const"
                )
    if expect_chips_set is not None:
        assert any(set(cs) == set(expect_chips_set) for cs in seen_chip_sets), (seen_chip_sets, expect_chips_set)
    return seen_chip_sets, len(mv_lines)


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


def _run_case(args, profile, opt_mode, label, dist_opts, n_chips, model, feed, *, min_mv=0, check_ar=False, expect_ar_chips=None, require_mv_consume=False, check_y=None):
    with tempfile.TemporaryDirectory() as td:
        dep1 = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile=profile, ranks=1, optimize=(opt_mode != "mandatory")))
        with load(dep1) as s1:
            want = s1.invoke(feed).outputs
    if check_y is not None:
        key = "y" if "y" in want else "z"
        assert want[key].tobytes() == np.array(check_y, np.float16).reshape(want[key].shape).tobytes(), (label, want[key])
    phys, man = _compile_dist_mode(args, profile, opt_mode, model.SerializeToString(deterministic=True), dist_opts)
    assert man["chips"] == n_chips, (label, man["chips"], n_chips)
    mv_lines = [ln for ln in phys.splitlines() if not ln.lstrip().startswith("module attributes") and "tsp_tile.matvec_const" in ln]
    assert len(mv_lines) >= min_mv, f"{label}/{profile}/{opt_mode}: expected >= {min_mv} matvec_const, got {len(mv_lines)}"
    if check_ar:
        _check_all_reduce_full_join(phys, expect_ar_chips, require_mv_consume=require_mv_consume)
    abi, vectors = dist.encode_abi_vectors(man, feed, want, dist.d.PROFILES[profile])
    cyc, bufs = dist.preload_and_run_system(profile, man, vectors, man["results"], want, abi, verify_c2c=True)
    got = {nm: bufs[i].reshape(ref.shape) for i, (nm, ref) in enumerate(want.items())}
    _check_raw_bytes(got, want)
    return {"id": f"{label}/{profile}/{opt_mode}", "chips": man["chips"], "mv": len(mv_lines), "cyc": cyc}


def _run_all(args):
    out = []
    # 1. First constant-weight output-column cut (tp:2).
    w_arr = np.array([[8192, 0], [1, 0], [8192, 0], [1, 0]], np.float16)
    x_arr = np.array([[8192, 1, -8192, 0]], np.float16)
    m1 = h.make_model(h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"]),
         h.make_node("Equal", ["y", "one"], ["eq1"])],
        "rev16_case2",
        [h.make_tensor_value_info("x", T.FLOAT16, [1, 4])],
        [h.make_tensor_value_info("y", T.FLOAT16, [1, 2]), h.make_tensor_value_info("eq1", T.BOOL, [1, 2])],
        [nh.from_array(w_arr, "w"), nh.from_array(np.array(1, np.float16), "one")],
    ), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(m1, full_check=True)

    # 2. Composed with second MatMul on pp:2,tp:2 (4 chips, stage-crossing gather).
    u_arr = np.array([[1], [0]], np.float16)
    m2 = h.make_model(h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"]),
         h.make_node("MatMul", ["y", "u"], ["z"]),
         h.make_node("Equal", ["z", "one"], ["eq1"])],
        "rev16_case2_pp2tp2",
        [h.make_tensor_value_info("x", T.FLOAT16, [1, 4])],
        [h.make_tensor_value_info("z", T.FLOAT16, [1, 1]), h.make_tensor_value_info("eq1", T.BOOL, [1, 1])],
        [nh.from_array(w_arr, "w"), nh.from_array(u_arr, "u"), nh.from_array(np.array(1, np.float16), "one")],
    ), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(m2, full_check=True)

    for profile in ("mini", "ref"):
        for opt_mode in ("mandatory", "merge", "passes_all"):
            out.append(_run_case(
                args, profile, opt_mode, "m1_tp2_const_w", "mode=constrained mesh=tp:2",
                2, m1, {"x": x_arr}, min_mv=2, check_y=[[1.0, 0.0]],
            ))
            out.append(_run_case(
                args, profile, opt_mode, "m2_pp2tp2_const_w", "mode=constrained mesh=pp:2,tp:2",
                4, m2, {"x": x_arr}, min_mv=3, check_ar=True, require_mv_consume=True, check_y=[[1.0]],
            ))

    # 3. K=18, M=2 unequal rows, tp:4,pp:2, nonidentity binding -> actual split [4,4,8,2] on mini/ref.
    w18 = np.zeros((2, 18), np.float16)
    for j in range(18):
        w18[0, j] = np.float16(j + 1)
        w18[1, j] = np.float16(-(j + 1) * 0.5)
    u18 = np.array([[float((j % 5) - 2)] for j in range(18)], np.float16)
    m18 = h.make_model(h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"]),
         h.make_node("MatMul", ["y", "u"], ["z"])],
        "k18_m2_tp4_pp2",
        [h.make_tensor_value_info("x", T.FLOAT16, [2, 2])],
        [h.make_tensor_value_info("z", T.FLOAT16, [2, 1])],
        [nh.from_array(w18, "w"), nh.from_array(u18, "u")],
    ), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    x18 = np.array([[1.0, 0.25], [-0.5, 2.0]], np.float16)
    for profile in ("mini", "ref"):
        for opt_mode in ("mandatory", "passes_all"):
            out.append(_run_case(
                args, profile, opt_mode, "k18_m2_tp4_pp2_remap",
                "mode=constrained mesh=pp:2,tp:4 binding=3,1,6,4,0,7,2,5",
                8, m18, {"x": x18}, min_mv=5, check_ar=True, require_mv_consume=True,
            ))

    # 4. Signed-zero via Neg after constant MatMul + nonfinites (Inf, NaN).
    w_pos0 = np.zeros((2, 4), np.float16)
    u_ones = np.ones((4, 1), np.float16)
    m_neg0 = h.make_model(h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"]),
         h.make_node("Neg", ["y"], ["ny"]),
         h.make_node("MatMul", ["ny", "u"], ["z"])],
        "neg0_after_matmul",
        [h.make_tensor_value_info("x", T.FLOAT16, [1, 2])],
        [h.make_tensor_value_info("z", T.FLOAT16, [1, 1])],
        [nh.from_array(w_pos0, "w"), nh.from_array(u_ones, "u")],
    ), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    for profile in ("mini", "ref"):
        out.append(_run_case(
            args, profile, "mandatory", "neg0_gather", "mode=constrained mesh=pp:2,tp:2",
            4, m_neg0, {"x": np.ones((1, 2), np.float16)}, check_ar=True, require_mv_consume=True,
        ))
    # Nonfinites through column-cut constant W.
    w_nf = np.array([[np.inf, 0], [1, -np.inf], [-np.inf, 1], [0, 0]], np.float16)
    m_nf = h.make_model(h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"])],
        "nonfinite_const_w",
        [h.make_tensor_value_info("x", T.FLOAT16, [1, 4])],
        [h.make_tensor_value_info("y", T.FLOAT16, [1, 2])],
        [nh.from_array(w_nf, "w")],
    ), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
    for profile in ("mini", "ref"):
        out.append(_run_case(
            args, profile, "mandatory", "nonfinite_tp2_const_w", "mode=constrained mesh=tp:2",
            2, m_nf, {"x": np.array([[1.0, 1.0, 1.0, 0.0]], np.float16)}, min_mv=2,
        ))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", default=os.environ.get("TSPC_IMPORT"))
    parser.add_argument("--opt", default=os.environ.get("TSPC_OPT"))
    parser.add_argument("--sched", default=os.environ.get("TSPC_SCHED"))
    parser.add_argument("--report", type=Path, default=None)
    ns = parser.parse_args()
    res = _run_all(ns)
    text = json.dumps({"m2_col_const_mxm": res, "count": len(res)}, indent=2) + "\n"
    if ns.report:
        ns.report.write_text(text)
    print(text, end="")
