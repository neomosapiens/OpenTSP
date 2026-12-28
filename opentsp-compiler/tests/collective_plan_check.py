"""Static collective verification suite: L1 collectives, collective algorithm comparison, global link-slot
ledger, chunked overlap, link-schedule safety checker, multi-profile collectives, and plan-IR regression.

Usage:
  python3 tests/collective_plan_check.py \
    --tspc-opt ... --tspc-sched ... --asm ... --baseline-sched ... \
    --work $TSPC_TEST_WORK_ROOT/collective_plan --out $TSPC_TEST_WORK_ROOT/collective_plan/summary.json
"""
import tempfile
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tspc import machine, runtime, tile_interp, timing  # noqa: E402


def run_cmd(cmd, stdin_text=None, expect_ok=True):
    p = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-1200:]}"
        )
    if not expect_ok and p.returncode == 0:
        raise RuntimeError(f"Command unexpectedly succeeded: {' '.join(cmd)}")
    return p


def system_options(spec):
    if spec.startswith("jitter:"):
        return dict(link_jitter_seed=int(spec.split(":")[1]))
    return dict(link_latency=int(spec))


def bit_eq(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    vt = np.uint16 if a.dtype == np.float16 else np.uint32
    return bool(np.array_equal(a.view(vt), b.view(vt)))


def _vtype(VL, dt):
    return f"vector<{VL}x{dt}>"


def _fmt_chips(chips):
    return "[" + ", ".join(str(c) for c in chips) + "]"


def build_all_reduce_mlir(VL, chips, V, dt="f16", kind="add", tree="balanced", algo="auto"):
    G = len(chips)
    vt = _vtype(VL, dt)
    n = G * V
    args_sig = ", ".join(f"%a{i}: {vt}" for i in range(n))
    ins = ", ".join(f"%a{i}" for i in range(n))
    outs = ", ".join(f"%r#{i}" for i in range(n)) if n > 1 else "%r"
    res_tys = ", ".join(vt for _ in range(n))
    algo_str = f' algo "{algo}"' if algo is not None else ""
    return (
        "module {\n"
        f"  func.func @tile({args_sig}) -> ({res_tys}) {{\n"
        f'    %r{f":{n}" if n > 1 else ""} = tsp_part.all_reduce {ins} chips {_fmt_chips(chips)} kind "{kind}" tree "{tree}"{algo_str} : ({res_tys}) -> ({res_tys})\n'
        f"    return {outs} : {res_tys}\n"
        "  }\n"
        "}\n"
    )


def build_reduce_scatter_mlir(VL, chips, V, dt="f16", kind="add", tree="balanced", counts=None, algo="auto"):
    G = len(chips)
    vt = _vtype(VL, dt)
    nin = G * V
    args_sig = ", ".join(f"%a{i}: {vt}" for i in range(nin))
    ins = ", ".join(f"%a{i}" for i in range(nin))
    outs = ", ".join(f"%r#{i}" for i in range(V)) if V > 1 else "%r"
    in_tys = ", ".join(vt for _ in range(nin))
    out_tys = ", ".join(vt for _ in range(V))
    cnt_str = f" counts {_fmt_chips(counts)}" if counts is not None else ""
    algo_str = f' algo "{algo}"' if algo is not None else ""
    return (
        "module {\n"
        f"  func.func @tile({args_sig}) -> ({out_tys}) {{\n"
        f'    %r{f":{V}" if V > 1 else ""} = tsp_part.reduce_scatter {ins} chips {_fmt_chips(chips)} kind "{kind}" tree "{tree}"{cnt_str}{algo_str} : ({in_tys}) -> ({out_tys})\n'
        f"    return {outs} : {out_tys}\n"
        "  }\n"
        "}\n"
    )


def build_all_gather_mlir(VL, chips, V, dt="f16", counts=None, algo="auto"):
    G = len(chips)
    vt = _vtype(VL, dt)
    nout = G * V
    args_sig = ", ".join(f"%a{i}: {vt}" for i in range(V))
    ins = ", ".join(f"%a{i}" for i in range(V))
    outs = ", ".join(f"%r#{i}" for i in range(nout)) if nout > 1 else "%r"
    in_tys = ", ".join(vt for _ in range(V))
    out_tys = ", ".join(vt for _ in range(nout))
    cnt_str = f" counts {_fmt_chips(counts)}" if counts is not None else ""
    algo_str = f' algo "{algo}"' if algo is not None else ""
    return (
        "module {\n"
        f"  func.func @tile({args_sig}) -> ({out_tys}) {{\n"
        f'    %r{f":{nout}" if nout > 1 else ""} = tsp_part.all_gather {ins} chips {_fmt_chips(chips)}{cnt_str}{algo_str} : ({in_tys}) -> ({out_tys})\n'
        f"    return {outs} : {out_tys}\n"
        "  }\n"
        "}\n"
    )


def build_all_to_all_mlir(VL, chips, K=1, dt="f16", algo="auto"):
    G = len(chips)
    vt = _vtype(VL, dt)
    n = G * G * K
    args_sig = ", ".join(f"%a{i}: {vt}" for i in range(n))
    ins = ", ".join(f"%a{i}" for i in range(n))
    outs = ", ".join(f"%r#{i}" for i in range(n)) if n > 1 else "%r"
    tys = ", ".join(vt for _ in range(n))
    algo_str = f' algo "{algo}"' if algo is not None else ""
    return (
        "module {\n"
        f"  func.func @tile({args_sig}) -> ({tys}) {{\n"
        f'    %r{f":{n}" if n > 1 else ""} = tsp_part.all_to_all {ins} chips {_fmt_chips(chips)}{algo_str} : ({tys}) -> ({tys})\n'
        f"    return {outs} : {tys}\n"
        "  }\n"
        "}\n"
    )


def build_chained_rs_ag_mlir(VL, chips, V, dt="f16", kind="add", tree="balanced"):
    G = len(chips)
    vt = _vtype(VL, dt)
    nin = G * V
    args_sig = ", ".join(f"%a{i}: {vt}" for i in range(nin))
    ins = ", ".join(f"%a{i}" for i in range(nin))
    in_tys = ", ".join(vt for _ in range(nin))
    rs_tys = ", ".join(vt for _ in range(V))
    rs_outs = ", ".join(f"%rs#{i}" for i in range(V)) if V > 1 else "%rs"
    ag_outs = ", ".join(f"%ag#{i}" for i in range(nin)) if nin > 1 else "%ag"
    return (
        "module {\n"
        f"  func.func @tile({args_sig}) -> ({in_tys}) {{\n"
        f'    %rs{f":{V}" if V > 1 else ""} = tsp_part.reduce_scatter {ins} chips {_fmt_chips(chips)} kind "{kind}" tree "{tree}" : ({in_tys}) -> ({rs_tys})\n'
        f'    %ag{f":{nin}" if nin > 1 else ""} = tsp_part.all_gather {rs_outs} chips {_fmt_chips(chips)} : ({rs_tys}) -> ({in_tys})\n'
        f"    return {ag_outs} : {in_tys}\n"
        "  }\n"
        "}\n"
    )


def compile_and_iss(mlir_text, residents, args, tspc_opt, tspc_sched, ots_asm, work_dir, profile="ref",
                    latencies=("209", "228", "jitter:7"), topology_path=None, runtime_slots=None):
    os.makedirs(work_dir, exist_ok=True)
    machine.use(profile)
    l1 = run_cmd([tspc_opt, f"--tspc-machine={profile}", "--mlir-print-op-generic"], stdin_text=mlir_text).stdout
    l1_path = os.path.join(work_dir, "prog.l1.mlir")
    man_path = os.path.join(work_dir, "prog.json")
    with open(l1_path, "w") as stream:
        stream.write(l1)

    sched_command = [
        tspc_sched, "--system", l1_path, "-o", os.path.join(work_dir, "prog"),
        "--manifest", man_path, "--ots-asm", ots_asm, f"--machine={profile}",
    ]
    if topology_path is not None:
        sched_command.append(f"--topology={topology_path}")
    run_cmd(sched_command)
    with open(man_path) as stream:
        man = json.load(stream)
    want = tile_interp.run(l1, {k: v.copy() for k, v in residents.items()}, list(args))

    slots = [None] * timing.rows_of(man) if runtime_slots is None else list(runtime_slots)
    cyc_by_lat = {}
    first_iss = None
    for spec in latencies:
        rt = runtime.Runtime(man, {k: v.copy() for k, v in residents.items()}, ots_asm, **system_options(spec))
        cal = timing.calibrate(rt)
        rt = runtime.Runtime(man, {k: v.copy() for k, v in residents.items()}, ots_asm, **system_options(spec))
        got, cyc = rt.step(args, slots)
        assert cyc == cal, f"cycle mismatch vs calibrate ({profile}, {spec}): {cyc} != {cal}"
        assert len(got) == len(want), (len(got), len(want))
        for idx, (g, w) in enumerate(zip(got, want)):
            assert bit_eq(g, w), f"ISS != tile_interp ({profile}, {spec}) output[{idx}]"
        cyc_by_lat[spec] = cyc
        if first_iss is None:
            first_iss = got

    assert len(set(cyc_by_lat.values())) == 1, f"cycles depend on latency: {cyc_by_lat}"
    iss_cyc = next(iter(cyc_by_lat.values()))
    sched_end = man["timing_table"]["schedule_end"]
    assert iss_cyc >= sched_end, f"ISS finished before schedule_end: {iss_cyc} < {sched_end}"
    return {
        "chips": man["chips"],
        "schedule_end": sched_end,
        "iss_cycles": iss_cyc,
        "transferred_planes": man["transferred_planes"],
        "plane_hops": man["plane_hops"],
        "want": want,
        "got": first_iss,
    }


def make_args(n, VL, dt, seed=11):
    rng = np.random.default_rng(seed)
    np_dt = np.float16 if dt == "f16" else np.float32
    return [(rng.standard_normal(VL) * 0.25).astype(np_dt) for _ in range(n)]


def check1_verifier(tspc_opt, tspc_sched, work):
    d = os.path.join(work, "check1_verifier")
    os.makedirs(d, exist_ok=True)
    m = machine.use("ref")
    VL = m.vlanes

    pos_cases = {
        "ar_4_f16": build_all_reduce_mlir(VL, [0, 1, 2, 3], 2, "f16", "add", "balanced", "two_phase"),
        "ar_1_f32": build_all_reduce_mlir(VL, [0], 1, "f32", "max", "linear", None),
        "rs_4_counts": build_reduce_scatter_mlir(VL, [0, 1, 2, 3], 6, "f16", "add", "balanced", [2, 1, 0, 3], "direct"),
        "ag_3_default": build_all_gather_mlir(VL, [0, 1, 2], 4, "f32", None, "tree"),
        "a2a_2_k2": build_all_to_all_mlir(VL, [0, 1], 2, "f16", "direct"),
    }
    for name, txt in pos_cases.items():
        gen = run_cmd([tspc_opt, "--tspc-machine=ref", "--mlir-print-op-generic"], stdin_text=txt).stdout
        assert "tsp_part." in gen, name

    vt16 = _vtype(VL, "f16")
    vt32 = _vtype(VL, "f32")
    neg_cases = {
        "empty_chips": f'module {{ func.func @tile(%a: {vt16}) -> {vt16} {{ %r = tsp_part.all_reduce %a chips [] kind "add" tree "balanced" : ({vt16}) -> ({vt16}) return %r : {vt16} }} }}\n',
        "dup_chips": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.all_reduce %a, %b chips [0, 0] kind "add" tree "balanced" : ({vt16}, {vt16}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "neg_chip": f'module {{ func.func @tile(%a: {vt16}) -> {vt16} {{ %r = tsp_part.all_reduce %a chips [-1] kind "add" tree "balanced" : ({vt16}) -> ({vt16}) return %r : {vt16} }} }}\n',
        "bad_kind": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "mul" tree "balanced" : ({vt16}, {vt16}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "bad_tree": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "ring" : ({vt16}, {vt16}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "bad_algo_ar": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "balanced" algo "direct" : ({vt16}, {vt16}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "bad_arity_ar": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}, %c: {vt16}) -> ({vt16}, {vt16}, {vt16}) {{ %r:3 = tsp_part.all_reduce %a, %b, %c chips [0, 1] kind "add" tree "balanced" : ({vt16}, {vt16}, {vt16}) -> ({vt16}, {vt16}, {vt16}) return %r#0, %r#1, %r#2 : {vt16}, {vt16}, {vt16} }} }}\n',
        "type_mismatch_ar": f'module {{ func.func @tile(%a: {vt16}, %b: {vt32}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.all_reduce %a, %b chips [0, 1] kind "add" tree "balanced" : ({vt16}, {vt32}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "bad_counts_sum": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}, %c: {vt16}, %d: {vt16}) -> ({vt16}, {vt16}) {{ %r:2 = tsp_part.reduce_scatter %a, %b, %c, %d chips [0, 1] kind "add" tree "balanced" counts [1, 2] : ({vt16}, {vt16}, {vt16}, {vt16}) -> ({vt16}, {vt16}) return %r#0, %r#1 : {vt16}, {vt16} }} }}\n',
        "bad_counts_len": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}) -> ({vt16}, {vt16}, {vt16}, {vt16}) {{ %r:4 = tsp_part.all_gather %a, %b chips [0, 1] counts [1] : ({vt16}, {vt16}) -> ({vt16}, {vt16}, {vt16}, {vt16}) return %r#0, %r#1, %r#2, %r#3 : {vt16}, {vt16}, {vt16}, {vt16} }} }}\n',
        "bad_a2a_transpose": f'module {{ func.func @tile(%a: {vt16}, %b: {vt16}, %c: {vt32}, %d: {vt32}) -> ({vt16}, {vt16}, {vt32}, {vt32}) {{ %r:4 = tsp_part.all_to_all %a, %b, %c, %d chips [0, 1] : ({vt16}, {vt16}, {vt32}, {vt32}) -> ({vt16}, {vt16}, {vt32}, {vt32}) return %r#0, %r#1, %r#2, %r#3 : {vt16}, {vt16}, {vt32}, {vt32} }} }}\n',
    }
    for name, src in neg_cases.items():
        p = run_cmd([tspc_opt, "--tspc-machine=ref"], stdin_text=src, expect_ok=False)
        assert p.returncode != 0, name

    # Reject non-collective op missing tsp_part.chip when a collective op is present.
    missing_chip_src = (
        "module {\n"
        f"  func.func @tile(%a: {vt32}, %b: {vt32}) -> ({vt32}, {vt32}) {{\n"
        f"    %s = arith.addf %a, %b : {vt32}\n"
        f'    %r:2 = tsp_part.all_reduce %s, %b chips [0, 1] kind "add" tree "balanced" : ({vt32}, {vt32}) -> ({vt32}, {vt32})\n'
        f"    return %r#0, %r#1 : {vt32}, {vt32}\n"
        "  }\n"
        "}\n"
    )
    mc_path = os.path.join(d, "missing_chip.mlir")
    open(mc_path, "w").write(missing_chip_src)
    p_mc = run_cmd([tspc_sched, "--system", "--cost-only", mc_path], expect_ok=False)
    assert "explicit tsp_part.chip" in p_mc.stderr, p_mc.stderr

    return {"positive": len(pos_cases), "negative": len(neg_cases), "missing_chip_rejected": True}


def check2_collectives(tspc_opt, tspc_sched, ots_asm, work):
    d = os.path.join(work, "check2_collectives")
    os.makedirs(d, exist_ok=True)
    m = machine.use("ref")
    VL = m.vlanes
    out = {"h2_8chip_v8_f16": {}, "h2_8chip_v8_f32": {}, "variants": {}, "other_ops": {}, "cross_node_16chip": {}}

    # Primary comparison: 8 chips, V=8 f16 vectors (16 planes = 5120 B) across one_shot, two_phase, tree, auto.
    chips8 = list(range(8))
    args_f16_v8 = make_args(64, VL, "f16", seed=101)
    algo_outputs_f16 = {}
    for algo in ("one_shot", "two_phase", "tree", "auto"):
        mlir_txt = build_all_reduce_mlir(VL, chips8, 8, "f16", "add", "balanced", algo)
        res = compile_and_iss(mlir_txt, {}, args_f16_v8, tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"h2_f16_{algo}"))
        algo_outputs_f16[algo] = res["got"]
        out["h2_8chip_v8_f16"][algo] = {
            "schedule_end": res["schedule_end"],
            "iss_cycles": res["iss_cycles"],
            "transferred_planes": res["transferred_planes"],
        }
    for algo in ("two_phase", "tree", "auto"):
        for i in range(64):
            assert bit_eq(algo_outputs_f16["one_shot"][i], algo_outputs_f16[algo][i]), f"f16 {algo} != one_shot at {i}"
    assert out["h2_8chip_v8_f16"]["auto"]["iss_cycles"] == out["h2_8chip_v8_f16"]["two_phase"]["iss_cycles"], (
        out["h2_8chip_v8_f16"]["auto"], out["h2_8chip_v8_f16"]["two_phase"]
    )
    assert out["h2_8chip_v8_f16"]["two_phase"]["iss_cycles"] < out["h2_8chip_v8_f16"]["one_shot"]["iss_cycles"], (
        "expected two_phase faster than one_shot at V=8 f16 on 8 chips"
    )

    # Secondary comparison: 8 chips, V=8 f32 vectors (32 planes = 10240 B) across all algos.
    args_f32_v8 = make_args(64, VL, "f32", seed=102)
    algo_outputs_f32 = {}
    for algo in ("one_shot", "two_phase", "tree", "auto"):
        mlir_txt = build_all_reduce_mlir(VL, chips8, 8, "f32", "add", "balanced", algo)
        res = compile_and_iss(mlir_txt, {}, args_f32_v8, tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"h2_f32_{algo}"))
        algo_outputs_f32[algo] = res["got"]
        out["h2_8chip_v8_f32"][algo] = {
            "schedule_end": res["schedule_end"],
            "iss_cycles": res["iss_cycles"],
            "transferred_planes": res["transferred_planes"],
        }
    for algo in ("two_phase", "tree", "auto"):
        for i in range(64):
            assert bit_eq(algo_outputs_f32["one_shot"][i], algo_outputs_f32[algo][i]), f"f32 {algo} != one_shot at {i}"
    assert out["h2_8chip_v8_f32"]["auto"]["iss_cycles"] == out["h2_8chip_v8_f32"]["two_phase"]["iss_cycles"]
    assert out["h2_8chip_v8_f32"]["two_phase"]["iss_cycles"] < out["h2_8chip_v8_f32"]["one_shot"]["iss_cycles"]

    # Small message V=2 on 8 chips: auto selects one_shot.
    args_f16_v2 = make_args(16, VL, "f16", seed=103)
    res_sm_os = compile_and_iss(build_all_reduce_mlir(VL, chips8, 2, "f16", "add", "balanced", "one_shot"),
                                {}, args_f16_v2, tspc_opt, tspc_sched, ots_asm, os.path.join(d, "small_os"))
    res_sm_au = compile_and_iss(build_all_reduce_mlir(VL, chips8, 2, "f16", "add", "balanced", "auto"),
                                {}, args_f16_v2, tspc_opt, tspc_sched, ots_asm, os.path.join(d, "small_au"))
    assert res_sm_au["iss_cycles"] == res_sm_os["iss_cycles"]
    out["variants"]["small_v2_auto_eq_one_shot"] = res_sm_au["iss_cycles"]

    # max/balanced and add/linear bit-identity across one_shot, two_phase, tree on 8 chips (V=8).
    for label, kind, tree, dt, args in [
        ("max_balanced_f16", "max", "balanced", "f16", args_f16_v8),
        ("add_linear_f16", "add", "linear", "f16", args_f16_v8),
        ("max_linear_f32", "max", "linear", "f32", args_f32_v8),
    ]:
        outs = {}
        cycs = {}
        for algo in ("one_shot", "two_phase", "tree"):
            r = compile_and_iss(build_all_reduce_mlir(VL, chips8, 8, dt, kind, tree, algo),
                                {}, args, tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"{label}_{algo}"))
            outs[algo] = r["got"]
            cycs[algo] = r["iss_cycles"]
        for algo in ("two_phase", "tree"):
            for i in range(len(args)):
                assert bit_eq(outs["one_shot"][i], outs[algo][i]), f"{label} {algo} != one_shot"
        out["variants"][label] = cycs

    # reduce_scatter, all_gather, all_to_all, G=1, and chained reduce_scatter->all_gather.
    for tag, mlir_txt, args in [
        ("rs_4_f16_bal", build_reduce_scatter_mlir(VL, [0, 1, 2, 3], 4, "f16", "add", "balanced", None, "direct"), make_args(16, VL, "f16", 201)),
        ("rs_4_f32_uneven", build_reduce_scatter_mlir(VL, [0, 1, 2, 3], 8, "f32", "max", "linear", [3, 1, 2, 2], "tree"), make_args(32, VL, "f32", 202)),
        ("rs_8_f16", build_reduce_scatter_mlir(VL, chips8, 8, "f16", "add", "balanced", None, "auto"), args_f16_v8),
        ("ag_4_f16_uneven", build_all_gather_mlir(VL, [0, 1, 2, 3], 8, "f16", [3, 1, 0, 4], "direct"), make_args(8, VL, "f16", 203)),
        ("ag_8_f32_tree", build_all_gather_mlir(VL, chips8, 8, "f32", None, "tree"), make_args(8, VL, "f32", 204)),
        ("a2a_4_k2_f16", build_all_to_all_mlir(VL, [0, 1, 2, 3], 2, "f16", "direct"), make_args(32, VL, "f16", 205)),
        ("a2a_8_k1_f32", build_all_to_all_mlir(VL, chips8, 1, "f32", "auto"), make_args(64, VL, "f32", 206)),
        ("g1_ar", build_all_reduce_mlir(VL, [0], 2, "f16", "add", "balanced", "auto"), make_args(2, VL, "f16", 207)),
        ("g1_rs", build_reduce_scatter_mlir(VL, [0], 2, "f32", "max", "balanced", None, "auto"), make_args(2, VL, "f32", 208)),
        ("g1_ag", build_all_gather_mlir(VL, [0], 2, "f16", None, "auto"), make_args(2, VL, "f16", 209)),
        ("g1_a2a", build_all_to_all_mlir(VL, [0], 2, "f32", "auto"), make_args(2, VL, "f32", 210)),
    ]:
        r = compile_and_iss(mlir_txt, {}, args, tspc_opt, tspc_sched, ots_asm, os.path.join(d, tag))
        out["other_ops"][tag] = {"chips": r["chips"], "schedule_end": r["schedule_end"], "iss_cycles": r["iss_cycles"]}

    # Chained reduce_scatter -> all_gather bit-identical to all_reduce.
    r_chain = compile_and_iss(build_chained_rs_ag_mlir(VL, chips8, 8, "f16", "add", "balanced"),
                              {}, args_f16_v8, tspc_opt, tspc_sched, ots_asm, os.path.join(d, "chained_rs_ag"))
    for i in range(64):
        assert bit_eq(r_chain["got"][i], algo_outputs_f16["one_shot"][i])
    out["other_ops"]["chained_rs_ag_8chip_f16"] = {
        "schedule_end": r_chain["schedule_end"],
        "iss_cycles": r_chain["iss_cycles"],
    }

    # 16-chip 2-node Dragonfly cross-node collectives (chips 0..15).
    chips16 = list(range(16))
    for tag, mlir_txt, args in [
        ("ar16_v2_f16_auto", build_all_reduce_mlir(VL, chips16, 2, "f16", "add", "balanced", "auto"), make_args(32, VL, "f16", 301)),
        ("ar16_v8_f16_tree_bal", build_all_reduce_mlir(VL, chips16, 8, "f16", "add", "balanced", "tree"), make_args(128, VL, "f16", 302)),
        ("ar16_v2_f32_max_lin", build_all_reduce_mlir(VL, chips16, 2, "f32", "max", "linear", "tree"), make_args(32, VL, "f32", 303)),
        ("rs16_v16_f16_auto", build_reduce_scatter_mlir(VL, chips16, 16, "f16", "add", "balanced", None, "auto"), make_args(256, VL, "f16", 304)),
        ("ag16_v16_f16_auto", build_all_gather_mlir(VL, chips16, 16, "f16", None, "auto"), make_args(16, VL, "f16", 305)),
    ]:
        r = compile_and_iss(mlir_txt, {}, args, tspc_opt, tspc_sched, ots_asm, os.path.join(d, tag))
        out["cross_node_16chip"][tag] = {
            "chips": r["chips"],
            "schedule_end": r["schedule_end"],
            "iss_cycles": r["iss_cycles"],
            "plane_hops": r["plane_hops"],
        }

    return out


def _first_send_cycle(ots_path):
    cur = None
    best = None
    for ln in open(ots_path):
        s = ln.strip()
        if s.startswith("bundle @cycle="):
            cur = int(s.split("=", 1)[1].split()[0])
        elif cur is not None and ": send " in s:
            best = cur if best is None else min(best, cur)
    assert best is not None, f"no send instruction found in {ots_path}"
    return best


def check3_chunked_overlap(tspc_opt, tspc_sched, ots_asm, work):
    d = os.path.join(work, "check3_overlap")
    os.makedirs(d, exist_ok=True)
    m = machine.use("ref")
    VL, BR = m.vlanes, m.f16_rows
    chips8 = list(range(8))
    rng = np.random.default_rng(42)

    def build_overlap_bench(V, dt_out, algo, fused=True):
        vt16 = _vtype(VL, "f16")
        vt32 = _vtype(VL, "f32")
        vt_out = _vtype(VL, dt_out)
        # V independent row-slice matvecs per chip (executing across waves on MXM planes,
        # modeling a Megatron row-parallel down-projection before all_reduce).
        w_rows = V * BR
        args_sig = ", ".join(f"%x{g}: {vt16}" for g in chips8)
        lines = [
            "module {",
            f'  tsp_tile.resident @W : tensor<{w_rows}x{VL}xf16> role "weight" arg 8',
            f"  func.func @tile({args_sig}) -> ({', '.join(vt_out for _ in chips8)}) {{",
        ]
        produced = {g: [] for g in chips8}
        for v in range(V):
            for g in chips8:
                row0 = v * BR
                lines.append(
                    f'    %m_{g}_{v} = tsp_tile.matvec @W [{row0} len {BR}, 0 len {VL}], %x{g} '
                    f'{{tsp_part.chip = {g} : i64}} : {vt16} -> {vt32}'
                )
                if dt_out == "f16":
                    lines.append(f"    %o_{g}_{v} = arith.truncf %m_{g}_{v} {{tsp_part.chip = {g} : i64}} : {vt32} to {vt16}")
                    produced[g].append(f"%o_{g}_{v}")
                else:
                    produced[g].append(f"%m_{g}_{v}")
        if not fused:
            outs = []
            for g in chips8:
                lines.append(f"    %post_{g} = arith.addf {produced[g][0]}, {produced[g][-1]} {{tsp_part.chip = {g} : i64}} : {vt_out}")
                outs.append(f"%post_{g}")
            lines.append(f"    return {', '.join(outs)} : {', '.join(vt_out for _ in chips8)}")
            lines.append("  }\n}")
            return "\n".join(lines) + "\n"

        ar_in = ", ".join(produced[g][v] for g in chips8 for v in range(V))
        ar_tys = ", ".join(vt_out for _ in range(8 * V))
        lines.append(
            f'    %ar:{8 * V} = tsp_part.all_reduce {ar_in} chips [0, 1, 2, 3, 4, 5, 6, 7] '
            f'kind "add" tree "balanced" algo "{algo}" : ({ar_tys}) -> ({ar_tys})'
        )
        final_outs = []
        for g in chips8:
            idx0 = g * V
            idx_last = g * V + (V - 1)
            lines.append(f"    %post_{g} = arith.addf %ar#{idx0}, %ar#{idx_last} {{tsp_part.chip = {g} : i64}} : {vt_out}")
            final_outs.append(f"%post_{g}")
        lines.append(f"    return {', '.join(final_outs)} : {', '.join(vt_out for _ in chips8)}")
        lines.append("  }\n}")
        return "\n".join(lines) + "\n"

    out = {}
    for V, dt in [(8, "f16"), (8, "f32"), (16, "f16"), (16, "f32")]:
        W = (rng.standard_normal((V * BR, VL)) * 0.05).astype(np.float16)
        x_args = make_args(8, VL, "f16", seed=400 + V)
        comp_res = compile_and_iss(build_overlap_bench(V, dt, "two_phase", fused=False), {"W": W}, x_args,
                                   tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"comp_v{V}_{dt}"))
        standalone_args = make_args(8 * V, VL, dt, seed=450 + V)
        for algo in ("two_phase", "one_shot"):
            comm_res = compile_and_iss(build_all_reduce_mlir(VL, chips8, V, dt, "add", "balanced", algo),
                                       {}, standalone_args, tspc_opt, tspc_sched, ots_asm,
                                       os.path.join(d, f"comm_v{V}_{dt}_{algo}"))
            fused_dir = os.path.join(d, f"fused_v{V}_{dt}_{algo}")
            fused_res = compile_and_iss(build_overlap_bench(V, dt, algo, fused=True), {"W": W}, x_args,
                                        tspc_opt, tspc_sched, ots_asm, fused_dir)
            t_comp = comp_res["iss_cycles"]
            t_comm = comm_res["iss_cycles"]
            t_fused = fused_res["iss_cycles"]
            saved = (t_comp + t_comm) - t_fused
            first_send = _first_send_cycle(os.path.join(fused_dir, "prog.chip0.ots"))
            assert first_send < t_comp, (
                f"expected early send overlap before compute end for V={V} {dt} {algo}: "
                f"first_send={first_send} >= comp={t_comp}"
            )
            if algo == "one_shot" or V >= 16:
                assert saved > 0, (
                    f"expected positive makespan savings for V={V} {dt} {algo}: "
                    f"fused={t_fused} vs comp={t_comp}+comm={t_comm}"
                )
            out[f"v{V}_{dt}_{algo}"] = {
                "compute_cycles": t_comp,
                "comm_cycles": t_comm,
                "unfused_sum": t_comp + t_comm,
                "fused_cycles": t_fused,
                "overlap_saved": saved,
                "first_send_cycle": first_send,
                "schedule_end": fused_res["schedule_end"],
            }
    return out


def check4_link_safety_checker(tspc_sched):
    p = run_cmd([tspc_sched, "--machine=ref", "--selftest-links"])
    assert "selftest-links: ALL 8 CHECKS PASSED" in p.stdout, p.stdout
    lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("selftest-links PASS")]
    assert len(lines) == 9, lines
    return {"selftest_checks": len(lines), "lines": lines}


def check5_profiles_and_plan_ir_regression(tspc_opt, tspc_sched, baseline_sched, ots_asm, work):
    d = os.path.join(work, "check5_profiles_regress")
    os.makedirs(d, exist_ok=True)
    if not os.environ.get("OTS_SPEC_DIR") and os.environ.get("OPENTSP_ROOT"):
        os.environ["OTS_SPEC_DIR"] = os.path.join(os.environ["OPENTSP_ROOT"], "opentsp-arch-spec")
    out = {"profiles": {}, "c1_regression": None}

    try:
        for prof, chips, V in [
            ("test/sl8", [0, 1, 2, 3], 4),
            ("test/sl32", [0, 1, 2, 3], 4),
            ("test/ref_slow", [0, 1, 2, 3], 4),
            ("mini", [0, 1], 4),
            ("mini", [0, 1, 2, 3], 4),
        ]:
            m = machine.use(prof)
            VL = m.vlanes
            for dt in ("f16", "f32"):
                args = make_args(len(chips) * V, VL, dt, seed=500 + len(chips))
                for algo in ("auto", "two_phase", "one_shot"):
                    tag = f"{prof.replace('/', '_')}_c{len(chips)}_{dt}_{algo}"
                    r = compile_and_iss(build_all_reduce_mlir(VL, chips, V, dt, "add", "balanced", algo),
                                        {}, args, tspc_opt, tspc_sched, ots_asm, os.path.join(d, tag), profile=prof)
                    out["profiles"][tag] = {"schedule_end": r["schedule_end"], "iss_cycles": r["iss_cycles"]}
    finally:
        machine.use("ref")

    # Re-run identity-plan regression against baseline binary to ensure zero regressions and LinkLedger passes on all schedules.
    c1_script = os.path.join(HERE, "plan_ir_check.py")
    c1_out = os.path.join(d, "plan_ir_reg.json")
    c1_work = os.path.join(work, "plan_ir_reg")
    run_cmd([
        sys.executable, c1_script,
        "--tspc-opt", tspc_opt,
        "--tspc-sched", tspc_sched,
        "--asm", ots_asm,
        "--baseline-sched", baseline_sched,
        "--work", c1_work,
        "--out", c1_out,
    ])
    c1_summary = json.load(open(c1_out))
    out["c1_regression"] = {
        "check1_verifier": c1_summary["check1_verifier"]["status"],
        "check2_interp": c1_summary["check2_tile_interp_transparency"]["status"],
        "check3_regress_models": {k: v["baseline_identical"] for k, v in c1_summary["check3_identity_regression"].items()},
        "check5_explicit_2chip": c1_summary["check5_explicit_and_multistage"]["explicit_2chip"]["iss_cycles"],
        "check6_cost_only_models": list(c1_summary["check6_cost_only"].keys()),
        "check7_floor_profiles": len(c1_summary["check7_profile_floor"]),
        "elapsed_s": c1_summary["elapsed_s"],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--baseline-sched", required=True)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "collective_plan"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    summary = {}
    for key, fn in [
        ("check1_verifier", lambda: check1_verifier(a.tspc_opt, a.tspc_sched, a.work)),
        ("check2_collectives_and_h2", lambda: check2_collectives(a.tspc_opt, a.tspc_sched, a.asm, a.work)),
        ("check3_chunked_overlap", lambda: check3_chunked_overlap(a.tspc_opt, a.tspc_sched, a.asm, a.work)),
        ("check4_link_safety_checker", lambda: check4_link_safety_checker(a.tspc_sched)),
        ("check5_profiles_and_c1_regression", lambda: check5_profiles_and_plan_ir_regression(a.tspc_opt, a.tspc_sched, a.baseline_sched, a.asm, a.work)),
    ]:
        ct0 = time.time()
        print(f"[c2] running {key}...", flush=True)
        summary[key] = fn()
        print(f"[c2] {key} passed ({time.time() - ct0:.1f}s)", flush=True)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
