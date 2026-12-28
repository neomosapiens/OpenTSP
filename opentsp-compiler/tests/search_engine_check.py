"""Search, DP placement, Dragonfly mapping, multi-profile full-model matrix & ISS
bit-exactness, engine integration (dense + hybrid Qwen3.5 StateSpec, simulator replay,
legacy lowering-pass removal), and plan/collective/tensor-parallel regressions.

Usage (with OTS_SPEC_DIR=$OTS_SPEC_DIR):
  python3 tests/search_engine_check.py \
    --tspc-opt ... --tspc-sched ... --asm ... --baseline-sched ... \
    --work $TSPC_TEST_WORK_ROOT/search_engine --out $TSPC_TEST_WORK_ROOT/search_engine/summary.json
"""
import tempfile
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
COMP_ROOT = os.path.normpath(os.path.join(HERE, ".."))
for p in (COMP_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import opentsp_models  # noqa: E402
from opentsp_models import weights  # noqa: E402
from tspc import machine, runtime, search, step_args, tile_interp, timing  # noqa: E402
from opentsp_models import qwen3_5 as Q  # noqa: E402
from opentsp_models import transformer as T  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402
from qwen35_check import TINY  # noqa: E402


def run_cmd(cmd, stdin_text=None, env=None, expect_ok=True):
    merged = None
    if env is not None:
        merged = dict(os.environ)
        merged.update(env)
    p = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, env=merged)
    if expect_ok and p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
        )
    if not expect_ok and p.returncode == 0:
        raise RuntimeError(f"Command unexpectedly succeeded: {' '.join(cmd)}")
    return p


def system_options(spec):
    if spec.startswith("jitter:"):
        return dict(link_jitter_seed=int(spec.split(":")[1]))
    return dict(link_latency=int(spec))


def _verify_mapper_invariants(analysis, max_chips):
    seen = set()
    stages = analysis["stages"]
    total = analysis["chips"]
    assert 1 <= total <= max_chips, f"chips {total} exceeds max_chips {max_chips}"
    N = (total + 7) // 8
    for st in stages:
        pcs = st["phys_chips"]
        assert len(pcs) == st["chips_used"] and len(pcs) > 0
        for c in pcs:
            assert 0 <= c < total, f"chip {c} >= {total}"
            assert c not in seen, f"duplicate chip {c}"
            seen.add(c)
        if st["chips_used"] <= 8 and st["mode"] == "explicit":
            assert len({c // 8 for c in pcs}) == 1, f"TP stage split across nodes: {pcs}"
    for idx in range(1, len(stages)):
        prev_st, cur_st = stages[idx - 1], stages[idx]
        m1, m2 = prev_st["phys_chips"][0] // 8, cur_st["phys_chips"][0] // 8
        if (
            m1 != m2 and N > 1
            and int(cur_st.get("ep", 1)) == 1 and int(cur_st.get("cp", 1)) == 1
            and int(cur_st.get("dp", 1)) == 1 and int(cur_st.get("tp", 1)) <= 8
        ):
            if total <= 264:
                p = (m2 - m1 - 1) % N
                if p < N - 1 and p < 32:
                    p2 = N - 2 - p
                    entry = 8 * m2 + p2 // 4
                    if entry in cur_st["phys_chips"]:
                        assert cur_st["phys_chips"][0] == entry, (
                            f"entry chip {cur_st['phys_chips'][0]} != gateway {entry}"
                        )
            elif (m1 // 32) == (m2 // 32):
                gbase = 32 * (m1 // 32)
                ng = min(32, N - gbase)
                lm1, lm2 = m1 - gbase, m2 - gbase
                p = (lm2 - lm1 - 1) % ng
                if p < ng - 1 and p < 32:
                    p2 = ng - 2 - p
                    entry = 8 * m2 + p2 // 4
                    if entry in cur_st["phys_chips"]:
                        assert cur_st["phys_chips"][0] == entry, (
                            f"entry chip {cur_st['phys_chips'][0]} != gateway {entry}"
                        )


# -------------------------------------------------------------------------------------- Search & Pareto
def check1_search(tspc_opt, tspc_sched, gpt2_dir, qwen35_dir, cache_dir, work):
    print("\n=== Search, CLI, Warm Cache, Dragonfly Mapper & Pareto ===")
    d = os.path.join(work, "check1_search")
    os.makedirs(d, exist_ok=True)
    cli = os.path.join(os.path.dirname(HERE), "tools", "tspc_plan.py")

    # 1a. CLI knobs on gpt2 (latency, throughput, pp+wb2)
    g2_lat_plan = os.path.join(d, "gpt2_lat_plan.json")
    g2_lat_par = os.path.join(d, "gpt2_lat_pareto.json")
    p_lat = run_cmd([
        sys.executable, cli, "--model", gpt2_dir, "--profile", "ref", "--slots", "256", "--window", "4",
        "--objective", "latency", "--weight-banks", "auto", "--explain", "--pareto", g2_lat_par,
        "--compare-pp", "--plan", g2_lat_plan, "--cache-dir", cache_dir,
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched,
    ])
    g2_thr_plan = os.path.join(d, "gpt2_thr_plan.json")
    p_thr = run_cmd([
        sys.executable, cli, "--model", gpt2_dir, "--profile", "ref", "--slots", "256", "--window", "4",
        "--objective", "throughput", "--parallel", "auto", "--weight-banks", "auto", "--explain",
        "--plan", g2_thr_plan, "--cache-dir", cache_dir,
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched,
    ])
    g2_pp_plan = os.path.join(d, "gpt2_pp_plan.json")
    run_cmd([
        sys.executable, cli, "--model", gpt2_dir, "--profile", "ref", "--slots", "256", "--window", "4",
        "--parallel", "pp", "--weight-banks", "2", "--plan", g2_pp_plan, "--cache-dir", cache_dir,
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched,
    ])
    assert "predicted_cycles=" in p_lat.stdout and "dp=" in p_thr.stdout
    for pf in (g2_lat_plan, g2_thr_plan, g2_pp_plan):
        obj = json.load(open(pf))
        assert obj["version"] == 1 and obj["meshes"] and obj["stages"]

    # 1b. Warm cache speed (< 1.0s) & determinism
    cc = search.CostCache(tspc_opt, tspc_sched, cache_dir=cache_dir)
    ml_g2 = opentsp_models.ModelLayers(gpt2_dir)
    p1, a1 = search.solve_dp(ml_g2, cc, profile="ref", slots=256, window=4, weight_banks="auto")
    cc_warm = search.CostCache(tspc_opt, tspc_sched, cache_dir=cache_dir)
    t0 = time.time()
    p2, a2 = search.solve_dp(ml_g2, cc_warm, profile="ref", slots=256, window=4, weight_banks="auto")
    g2_warm_s = time.time() - t0
    assert cc_warm.misses == 0 and cc_warm.hits > 0
    assert g2_warm_s < 1.0, f"gpt2 warm search took {g2_warm_s:.3f}s"
    assert p1 == p2

    # Warm Qwen3.5-4B full 32L solve (populates cache once if needed, then measures warm)
    ml_q35 = opentsp_models.ModelLayers(qwen35_dir)
    cc_q = search.CostCache(tspc_opt, tspc_sched, cache_dir=cache_dir)
    pq1, aq1 = search.solve_dp(ml_q35, cc_q, profile="ref", slots=256, state_slots=8, window=4, weight_banks="auto")
    cc_q2 = search.CostCache(tspc_opt, tspc_sched, cache_dir=cache_dir)
    t1 = time.time()
    pq2, aq2 = search.solve_dp(ml_q35, cc_q2, profile="ref", slots=256, state_slots=8, window=4, weight_banks="auto")
    q35_warm_s = time.time() - t1
    assert cc_q2.misses == 0 and cc_q2.hits > 0
    assert q35_warm_s < 1.0, f"Qwen3.5-4B warm search took {q35_warm_s:.3f}s"
    assert pq1 == pq2

    # 1c. Dragonfly invariants & Pareto frontier monotonicity
    _verify_mapper_invariants(a2, 264)
    _verify_mapper_invariants(aq2, 264)
    par_g2 = json.load(open(g2_lat_par))
    assert len(par_g2) >= 2
    assert all(par_g2[i]["chips"] <= par_g2[i + 1]["chips"] and
               par_g2[i]["latency_cycles"] > par_g2[i + 1]["latency_cycles"]
               for i in range(len(par_g2) - 1)), par_g2
    par_q35 = aq2["pareto"]
    assert all(par_q35[i]["chips"] <= par_q35[i + 1]["chips"] and
               par_q35[i]["latency_cycles"] > par_q35[i + 1]["latency_cycles"]
               for i in range(len(par_q35) - 1)), par_q35

    # Cross-node handoff improvement: aligned single-exit vs naive unaligned baseline (8x duplicate global-link traffic)
    mcfg = machine.load("ref")
    ho_aligned = search.handoff_cycles(ml_q35.hidden, mcfg, same_node=False, dst_tp=8)
    planes = 4 * ((ml_q35.hidden + mcfg.vlanes - 1) // mcfg.vlanes)
    ho_naive_cfg_a = 8 * (int(mcfg.c2c["link_latency_max"]) + max(0, planes - 1) * int(mcfg.c2c["cycles_per_vector"]) + 20)
    assert ho_aligned < ho_naive_cfg_a
    handoff_speedup = round(ho_naive_cfg_a / ho_aligned, 2)
    print(f"  warm cache: gpt2={g2_warm_s:.3f}s, qwen35_32L={q35_warm_s:.3f}s; "
          f"cross-node handoff baseline={ho_naive_cfg_a} -> aligned={ho_aligned} ({handoff_speedup}x)")
    return {
        "gpt2_warm_s": round(g2_warm_s, 4),
        "gpt2_chips": a2["chips"],
        "gpt2_latency_cycles": a2["predicted_cycles"],
        "gpt2_pareto_points": len(par_g2),
        "qwen35_warm_s": round(q35_warm_s, 4),
        "qwen35_chips": aq2["chips"],
        "qwen35_latency_cycles": aq2["predicted_cycles"],
        "qwen35_pareto_points": len(par_q35),
        "handoff_config_a_cycles": ho_naive_cfg_a,
        "handoff_m4_aligned_cycles": ho_aligned,
        "handoff_speedup_vs_config_a": handoff_speedup,
        "dragonfly_invariants_ok": True,
    }


# -------------------------------------------------------------------------------------- Full-Model Profile Matrix
def check2_h3_matrix_and_iss(tspc_opt, tspc_sched, ots_asm, gpt2_dir, qwen35_dir, qwen3_8b_dir, cache_dir, work):
    print("\n=== Full-Model 4-Profile Matrix + Multi-Stage TP ISS Spot-Check ===")
    d = os.path.join(work, "check2_h3")
    os.makedirs(d, exist_ok=True)
    profiles = ["ref", "test/sl8", "test/sl32", "test/ref_slow"]
    models_cfg = [
        ("Qwen3.5-4B", qwen35_dir, 8),
        ("Qwen3-8B", qwen3_8b_dir, 4),
    ]
    cc = search.CostCache(tspc_opt, tspc_sched, cache_dir=cache_dir)

    jobs = []   # (tag, ml, prof_slots, prof_pages, state_slots, plan_obj, analysis, pp_analysis, max_chips, extra_meta)
    sl8_budget_checks = {}

    for mname, mdir, ss in models_cfg:
        ml_full = opentsp_models.ModelLayers(mdir, layers=0)
        for prof in profiles:
            tag = f"{mname}__{prof.replace('/', '_')}"
            mcfg = machine.load(prof)
            prof_slots = min(256, mcfg.vlanes)
            prof_pages = max(1, (prof_slots + 15) // 16)
            if prof == "test/sl8":
                try:
                    p_def, a_def = search.solve_dp(
                        ml_full, cc, profile=prof, slots=prof_slots, state_slots=ss, window=4,
                        weight_banks="auto", max_chips=264,
                    )
                    sl8_budget_checks[mname] = {"default_264_feasible": True, "chips": a_def["chips"]}
                except RuntimeError as e:
                    sl8_budget_checks[mname] = {"default_264_feasible": False, "reason": str(e)}
                # Physical 1-group Dragonfly ceiling is 264 chips; verify largest 264-chip-fitting layer slice
                sl_found = False
                for sl_n in (24, 16, 12, 8, 4):
                    try:
                        ml_sl = opentsp_models.ModelLayers(mdir, layers=sl_n)
                        p_sl, a_sl = search.solve_dp(
                            ml_sl, cc, profile=prof, slots=prof_slots, state_slots=ss, window=4,
                            weight_banks="auto", max_chips=264,
                        )
                        _verify_mapper_invariants(a_sl, 264)
                        try:
                            _, pp_sl = search.solve_dp(
                                ml_sl, cc, profile=prof, slots=prof_slots, state_slots=ss, window=4,
                                weight_banks="auto", parallel="pp", tp_max=1, max_chips=1024,
                            )
                        except RuntimeError:
                            pp_sl = None
                        jobs.append((
                            f"{tag}_slice{sl_n}L", ml_sl, prof_slots, prof_pages, ss,
                            p_sl, a_sl, pp_sl, 264, {"slice": sl_n, "strict_beat_pp": False},
                        ))
                        sl_found = True
                        break
                    except RuntimeError:
                        continue
                assert sl_found, f"{tag}: no 264-chip-fitting slice found"
                continue

            plan_obj, analysis = search.solve_dp(
                ml_full, cc, profile=prof, slots=prof_slots, state_slots=ss, window=4,
                weight_banks="auto", max_chips=264,
            )
            _, pp_analysis = search.solve_dp(
                ml_full, cc, profile=prof, slots=prof_slots, state_slots=ss, window=4,
                weight_banks="auto", parallel="pp", tp_max=1, max_chips=1024,
            )
            _verify_mapper_invariants(analysis, 264)
            jobs.append((tag, ml_full, prof_slots, prof_pages, ss, plan_obj, analysis, pp_analysis, 264, {"strict_beat_pp": True}))

    # Also verify full 12L gpt2 on test/sl8 (slots=128 <= VL=128, max_chips=264)
    ml_g2_sl8 = opentsp_models.ModelLayers(gpt2_dir, layers=0)
    sl8_slots = min(256, machine.load("test/sl8").vlanes)
    sl8_pages = max(1, (sl8_slots + 15) // 16)
    p_g2_sl8, a_g2_sl8 = search.solve_dp(
        ml_g2_sl8, cc, profile="test/sl8", slots=sl8_slots, state_slots=4, window=4,
        weight_banks="auto", max_chips=264,
    )
    _, pp_g2_sl8 = search.solve_dp(
        ml_g2_sl8, cc, profile="test/sl8", slots=sl8_slots, state_slots=4, window=4,
        weight_banks="auto", parallel="pp", tp_max=1, max_chips=264,
    )
    _verify_mapper_invariants(a_g2_sl8, 264)
    jobs.append(("gpt2__test_sl8", ml_g2_sl8, sl8_slots, sl8_pages, 4, p_g2_sl8, a_g2_sl8, pp_g2_sl8, 264, {"strict_beat_pp": True}))

    # Pre-capture L0 under a lock, then verify all full/sliced models through tspc-opt + tspc-sched --cost-only in parallel
    l0_map = {}
    for tag, ml, prof_slots, prof_pages, ss, *_ in jobs:
        l0_map[tag] = ml.make_full_l0(1, prof_pages, prof_slots, ss, vocab_argmax=False)

    def _verify_one(job):
        tag, _ml, prof_slots, _prof_pages, ss, plan_obj, analysis, pp_analysis, max_ch, extra = job
        prof = plan_obj["profile"]
        wb = plan_obj.get("weight_banks", 1)
        sub_d = os.path.join(d, tag)
        os.makedirs(sub_d, exist_ok=True)
        l0_p = os.path.join(sub_d, "full.l0.mlir")
        l1_p = os.path.join(sub_d, "full.l1.mlir")
        pl_p = os.path.join(sub_d, "plan.json")
        open(l0_p, "w").write(l0_map[tag])
        json.dump(plan_obj, open(pl_p, "w"), indent=2)
        t0 = time.time()
        run_cmd([
            tspc_opt, f"--tspc-machine={prof}", f"--tspc-partition=plan={pl_p} machine={prof}",
            f"--tspc-lower-general=machine={prof} canonical-tp=1 window=4", "--mlir-print-op-generic",
            l0_p, "-o", l1_p,
        ])
        t_opt = time.time() - t0
        t1 = time.time()
        ps = run_cmd([
            tspc_sched, "--system", "--cost-only", l1_p,
            f"--machine={prof}", f"--weight-banks={wb}", "--groups=1",
            "--max-chips=264", f"--plan={pl_p}",
        ])
        t_sched = time.time() - t1
        real = json.loads(ps.stdout)
        err = abs(analysis["predicted_cycles"] - real["schedule_end"]) / max(1, real["schedule_end"])
        if all(s.get("mode") == "cutter" for s in plan_obj["stages"]):
            assert 1 <= real["chips"] <= analysis["chips"] <= 264, (tag, real["chips"], analysis["chips"])
        else:
            assert real["chips"] == analysis["chips"], (tag, real["chips"], analysis["chips"])
        assert err <= 0.05, f"{tag}: DP rel_err={err:.4f} > 5% (pred={analysis['predicted_cycles']} real={real['schedule_end']})"
        if pp_analysis is not None:
            assert analysis["predicted_cycles"] <= pp_analysis["predicted_cycles"], (tag, analysis["predicted_cycles"], pp_analysis["predicted_cycles"])
            if extra.get("strict_beat_pp", True):
                assert real["schedule_end"] < pp_analysis["predicted_cycles"], (tag, real["schedule_end"], pp_analysis["predicted_cycles"])
            pp_rec = {
                "pp_feasible": True,
                "pp_chips": pp_analysis["chips"],
                "pp_cycles": pp_analysis["predicted_cycles"],
                "speedup_vs_pp": round(pp_analysis["predicted_cycles"] / real["schedule_end"], 2),
            }
        else:
            pp_rec = {
                "pp_feasible": False,
                "pp_chips": None,
                "pp_cycles": None,
                "speedup_vs_pp": None,
            }
        out_extra = {k: v for k, v in extra.items() if k != "strict_beat_pp"}
        return tag, {
            "model": analysis["model"],
            "layers": analysis["layers"],
            "profile": prof,
            "slots": prof_slots,
            "wb": wb,
            "auto_chips": analysis["chips"],
            "dp_pred_cycles": analysis["predicted_cycles"],
            "actual_schedule_end": real["schedule_end"],
            "rel_err": round(err, 5),
            "compile_s": {"opt": round(t_opt, 2), "sched": round(t_sched, 2)},
            **pp_rec,
            **out_extra,
        }

    matrix = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for tag, rec in ex.map(_verify_one, jobs):
            matrix[tag] = rec
            pp_s = (f"PP={rec['pp_chips']}ch ({rec['pp_cycles']} cyc, {rec['speedup_vs_pp']}x)"
                    if rec["pp_feasible"] else "PP=infeasible")
            print(f"  [matrix] {tag}: auto={rec['auto_chips']}ch ({rec['actual_schedule_end']} cyc, "
                  f"pred_err={rec['rel_err']*100:.2f}%) vs {pp_s}", flush=True)

    # 2b. ISS bit-exact spot-checks on auto-placed multi-stage / TP plans
    iss_spot = {}
    machine.use("ref")
    VL = machine.get().vlanes

    # Spot-check 1: 12L GPT-2 multi-stage cross-node auto-plan (max_chips=16 -> [TP=4 @ node 0, LM_HEAD=8 @ node 1])
    ml_g2 = opentsp_models.ModelLayers(gpt2_dir)
    plan_g2, ana_g2 = search.solve_dp(ml_g2, cc, profile="ref", slots=64, window=4, max_chips=16, weight_banks="auto")
    _verify_mapper_invariants(ana_g2, 16)
    wd_g2 = os.path.join(d, "iss_gpt2_multistage")
    os.makedirs(wd_g2, exist_ok=True)
    pl_g2 = os.path.join(wd_g2, "plan.json")
    json.dump(plan_g2, open(pl_g2, "w"), indent=2)
    l0_g2 = ml_g2.make_full_l0(1, 4, 64, 4)
    l1_g2 = run_cmd([
        tspc_opt, "--tspc-machine=ref", f"--tspc-partition=plan={pl_g2} machine=ref",
        "--tspc-lower-general=machine=ref canonical-tp=1 window=4", "--mlir-print-op-generic", "-",
    ], stdin_text=l0_g2).stdout
    l1_g2_p = os.path.join(wd_g2, "prog.l1.mlir")
    open(l1_g2_p, "w").write(l1_g2)
    man_g2_p = os.path.join(wd_g2, "sys.json")
    run_cmd([
        tspc_sched, "--system", l1_g2_p, "-o", os.path.join(wd_g2, "sys"),
        "--manifest", man_g2_p, "--ots-asm", ots_asm, "--machine=ref",
        f"--weight-banks={plan_g2.get('weight_banks', 1)}", f"--plan={pl_g2}",
    ])
    man_g2 = json.load(open(man_g2_p))
    s_g2 = from_hf(gpt2_dir)
    raw_g2, emb_g2 = weights.residents(gpt2_dir, s_g2, 64)
    for l in range(s_g2.layers):
        raw_g2[f"l{l}_kpool"] = raw_g2[f"l{l}_kpool"].reshape(64, s_g2.kv_heads, s_g2.head_dim)
        raw_g2[f"l{l}_vpool"] = raw_g2[f"l{l}_vpool"].reshape(64, s_g2.kv_heads, s_g2.head_dim)
    raw_g2["x"] = weights.embed_row(emb_g2, 464, 0)[None].astype(np.float32)
    raw_g2["slots"] = np.array([0], np.int32)
    specs_g2 = T.arg_specs(s_g2, 1, 4, 64)
    res_g2 = step_args.residents(specs_g2, raw_g2, VL, l1_text=l1_g2)
    desc_g2 = step_args.arg_listing(l1_g2)
    la_g2 = step_args.l1_args(desc_g2, raw_g2, VL, lambda _r: [0])
    res_g2_i = {k: v.copy() for k, v in res_g2.items()}
    want_g2 = tile_interp.run(l1_g2, res_g2_i, la_g2)
    cal_g2 = timing.calibrate(runtime.Runtime(man_g2, {k: v.copy() for k, v in res_g2.items()}, ots_asm), man_g2_p)
    assert cal_g2 >= man_g2["timing_table"]["schedule_end"]
    g2_runs = {}
    for lat in ("209", "228", "jitter:7"):
        rt = runtime.Runtime(man_g2, {k: v.copy() for k, v in res_g2.items()}, ots_asm, **system_options(lat))
        got, cyc = rt.step(la_g2, [0])
        assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(got, want_g2))
        pools = rt.pools()
        assert all(np.array_equal(pools[k].view(np.uint8), res_g2_i[k].view(np.uint8)) for k in pools)
        assert cyc == man_g2["timing_table"]["run_cycles"]
        g2_runs[lat] = cyc
    iss_spot["gpt2_12L_multistage"] = {"chips": man_g2["chips"], "stages": len(ana_g2["stages"]), "cycles": g2_runs, "bit_exact": True}
    print(f"  [ISS] gpt2_12L_multistage ({man_g2['chips']} chips, {len(ana_g2['stages'])} stages): {g2_runs} BIT-EXACT")

    # Spot-check 2: 4L real Qwen3.5-4B auto-plan multi-step ISS bit-exactness
    ml_q35_4 = opentsp_models.ModelLayers(qwen35_dir, layers=4)
    plan_q4, ana_q4 = search.solve_dp(ml_q35_4, cc, profile="ref", slots=64, state_slots=2, window=2, weight_banks="auto")
    _verify_mapper_invariants(ana_q4, 264)
    wd_q4 = os.path.join(d, "iss_qwen35_4l")
    os.makedirs(wd_q4, exist_ok=True)
    pl_q4 = os.path.join(wd_q4, "plan.json")
    json.dump(plan_q4, open(pl_q4, "w"), indent=2)
    l0_q4 = ml_q35_4.make_full_l0(1, 2, 64, 2)
    l1_q4 = run_cmd([
        tspc_opt, "--tspc-machine=ref", f"--tspc-partition=plan={pl_q4} machine=ref",
        "--tspc-lower-general=machine=ref canonical-tp=1 window=2", "--mlir-print-op-generic", "-",
    ], stdin_text=l0_q4).stdout
    l1_q4_p = os.path.join(wd_q4, "prog.l1.mlir")
    open(l1_q4_p, "w").write(l1_q4)
    man_q4_p = os.path.join(wd_q4, "sys.json")
    run_cmd([
        tspc_sched, "--system", l1_q4_p, "-o", os.path.join(wd_q4, "sys"),
        "--manifest", man_q4_p, "--ots-asm", ots_asm, "--machine=ref",
        f"--weight-banks={plan_q4.get('weight_banks', 1)}", f"--plan={pl_q4}",
    ])
    man_q4 = json.load(open(man_q4_p))
    c4 = Q.load_config(qwen35_dir, layers=4)
    raw_q4, emb_q4 = Q.load_weights(qwen35_dir, c4)
    for l in range(c4.layers):
        if c4.types[l] == "linear_attention":
            raw_q4[f"l{l}_conv"] = np.zeros((2, c4.K - 1, c4.conv_dim), np.float32)
            raw_q4[f"l{l}_rec"] = np.zeros((2, c4.Hv, c4.Dv, c4.Dk), np.float32)
        else:
            raw_q4[f"l{l}_kpool"] = np.zeros((64, c4.Hkv, c4.D), np.float16)
            raw_q4[f"l{l}_vpool"] = np.zeros((64, c4.Hkv, c4.D), np.float16)
    specs_q4 = Q.arg_specs(c4, 1, 2, 64, 2)
    res_q4 = step_args.residents(specs_q4, raw_q4, VL, l1_text=l1_q4)
    desc_q4 = step_args.arg_listing(l1_q4)
    q4_runs = {}
    # Reference L1 interp over 2 sequential decode steps
    ref_state_q4 = {k: v.copy() for k, v in res_q4.items()}
    want_steps = []
    la_steps = []
    for pos, tok in enumerate((101, 202)):
        cq, sq = Q.rope_rows_np(c4, pos, c4.H)
        ck, sk = Q.rope_rows_np(c4, pos, c4.Hkv)
        s_in = dict(raw_q4, x=emb_q4["wte_f32"][tok][None], rope_cos_q=cq[None], rope_sin_q=sq[None],
                    rope_cos_k=ck[None], rope_sin_k=sk[None], slots=np.array([pos], np.int32),
                    sslots=np.array([0], np.int32))
        la = step_args.l1_args(desc_q4, s_in, VL, lambda _r, p_=pos: list(range(p_ + 1)))
        la_steps.append(la)
        want_steps.append(tile_interp.run(l1_q4, ref_state_q4, la))
    cal_q4 = timing.calibrate(runtime.Runtime(man_q4, {k: v.copy() for k, v in res_q4.items()}, ots_asm), man_q4_p)
    assert cal_q4 >= man_q4["timing_table"]["schedule_end"]
    for lat in ("209", "228", "jitter:7"):
        rt = runtime.Runtime(man_q4, {k: v.copy() for k, v in res_q4.items()}, ots_asm, **system_options(lat))
        cycs = []
        for step_idx in range(2):
            got, cyc = rt.step(la_steps[step_idx], [step_idx])
            assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(got, want_steps[step_idx]))
            assert cyc == man_q4["timing_table"]["run_cycles"]
            cycs.append(cyc)
        pools = rt.pools()
        assert all(np.array_equal(pools[k].view(np.uint8), ref_state_q4[k].view(np.uint8)) for k in pools)
        step_args.state_back(specs_q4, pools, VL, l1_text=l1_q4, verify_replicas=True)
        q4_runs[lat] = cycs[0]
    iss_spot["qwen35_4b_4L_auto"] = {"chips": man_q4["chips"], "stages": len(ana_q4["stages"]), "cycles_2step": q4_runs, "bit_exact": True}
    print(f"  [ISS] qwen35_4b_4L_auto ({man_q4['chips']} chips, 2 steps): {q4_runs} BIT-EXACT")
    return {"sl8_default_264": sl8_budget_checks, "h3_matrix": matrix, "iss_spot_check": iss_spot}


# -------------------------------------------------------------------------------------- Engine Integration & Replay
def _build_tiny_q35_dir(out_dir, layers=2):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    cfg_d = dict(TINY)
    cfg_d["num_hidden_layers"] = layers
    cfg_d["full_attention_interval"] = layers
    cfg_d["layer_types"] = ["linear_attention"] * (layers - 1) + ["full_attention"]
    cfg = Qwen3_5TextConfig(**cfg_d)
    hf = M.Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n:
                p.normal_(0, 0.1)
            elif "A_log" in n:
                p.copy_(torch.log(torch.empty_like(p).uniform_(1, 16)))
            elif "dt_bias" in n:
                p.normal_(0, 0.3)
            else:
                p.normal_(0, 0.08)
            if p.dim() == 2 and "conv" not in n:
                p.copy_(p.half().float())
    hf.save_pretrained(out_dir, safe_serialization=True)


def _run_tiny_q35_engine(model_dir, build_dir, tspc_opt, tspc_sched, ots_asm, rows, work_tag):
    from tspc_backend import TspcBackend, TspcTimingBackend
    from p3_check import _make_hybrid_scorer, compare, run_timed

    rnd = random.Random(rows + 13)
    prefix = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170]
    reqs = []
    for i in range(4):
        body = [rnd.randint(5, 240) for _ in range(7)]
        prompt = (prefix + body) if i % 2 == 0 else ([rnd.randint(5, 240) for _ in range(4)] + body)
        reqs.append({
            "id": i + 1, "prompt": prompt, "max_new": 6,
            "arrival_cycle": i * 35000,
            **({"abort_cycle": i * 35000 + 25000} if i == 2 else {}),
        })

    # need = max ceil((len+max_new)/16) = ceil(30/16)=2 blocks; tight=3 blocks forces eviction/preemption!
    scs = {
        "roomy": dict(num_blocks=6, chunk=4, budget=5, max_running=3),
        "chunked": dict(num_blocks=6, chunk=3, budget=5, max_running=3),
        "tight": dict(num_blocks=3, chunk=4, budget=5, max_running=3),
    }

    be = TspcBackend(
        model_dir, build_dir, tspc_opt, tspc_sched, ots_asm,
        slots=128, rows=rows, window=2, profile="ref",
        state_slots=3, snapshot_slots=8, snapshot_interval=1,
    )
    info = be.info()
    assert info.state.kind == "hybrid" and info.state.state_slots == 3

    iss_res = {}
    for name, sc in scs.items():
        be.reset()
        iss_res[name] = run_timed(be, reqs, dict(sc, name=name), os.path.join(build_dir, f"iss_R{rows}"))
        assert iss_res[name]["timing_mismatch"] == 0
        assert iss_res[name]["bridge_checked_reads"] > 0
        assert iss_res[name]["spec_actions"].get("SaveSnap", 0) > 0 and iss_res[name]["spec_actions"].get("StateOp", 0) > 0
    iss_wrap = {"scenarios": iss_res}
    be.close()

    # Exact fp32 scoring
    score_fn = _make_hybrid_scorer(model_dir, 0, 128)
    for name, res in iss_res.items():
        noise, mism = [], []
        with torch.inference_mode():
            for r in reqs:
                q, g = r["id"], res["gen"][r["id"]]
                if q in res["aborted"] or not g:
                    continue
                lg = score_fn(r["prompt"], g)
                for j, tok in enumerate(g):
                    ra = int(lg[j].argmax())
                    ids, vals = res["top"][q][j]
                    if ra == tok:
                        noise.append(abs((vals[0] - vals[1]) - float(lg[j][tok] - lg[j][ids[1]])))
                    else:
                        mism.append(float(lg[j][ra] - lg[j][tok]))
        noise.sort()
        q999 = noise[int(0.999 * (len(noise) - 1))] if noise else 0.0
        beyond = [m for m in mism if m > max(q999, 1e-3)]
        assert not beyond, f"{work_tag} {name}: mismatches beyond noise: {beyond}"

    # Simulator replay
    cur = {"gen": {}}
    plen = {r["id"]: len(r["prompt"]) for r in reqs}
    sim = TspcTimingBackend(
        model_dir, os.path.join(build_dir, "decoder.json"),
        slots=128, rows=rows, window=2, state_slots=3, snapshot_slots=8, snapshot_interval=1,
        tokens=lambda r, p: int(cur["gen"][r][p - plen[r]]) if 0 <= p - plen[r] < len(cur["gen"].get(r, [])) else 0,
    )
    assert repr(sim.info()) == repr(info)
    sim_res = {}
    for name, sc in scs.items():
        cur["gen"] = iss_res[name]["gen"]
        sim_res[name] = run_timed(sim, reqs, dict(sc, name=name), os.path.join(build_dir, f"sim_R{rows}"))
    pred = compare(sim_res, iss_wrap)
    for name, pr in pred.items():
        assert pr["journal_equal"] and pr["times_equal"] and pr["makespan_rel_err"] == 0.0, (work_tag, name, pr)
    return {
        name: {
            "steps": iss_res[name]["steps"],
            "iss_cycles": iss_res[name]["iss_cycles"],
            "timing_mismatch": iss_res[name]["timing_mismatch"],
            "spec_actions": iss_res[name]["spec_actions"],
            "journal_equal": pred[name]["journal_equal"],
            "times_equal": pred[name]["times_equal"],
            "makespan_rel_err": pred[name]["makespan_rel_err"],
        }
        for name in scs
    }


def _check_p3_pair(tag, model_dir, extra_env, pool, max_ctx, n_req, max_new, tspc_opt, tspc_sched, ots_asm, work_d,
                   max_run=4, only=""):
    os.makedirs(work_d, exist_ok=True)
    iss_out = os.path.join(work_d, f"{tag}_iss.json")
    sim_out = os.path.join(work_d, f"{tag}_sim.json")
    env = {
        "MODEL": model_dir,
        "TSPC_BUILD": os.path.join(work_d, "build"),
        "TSPC_OPT": tspc_opt,
        "TSPC_SCHED": tspc_sched,
        "OTS_ASM": ots_asm,
        **extra_env,
    }
    p3 = _require_executor_script("p3_check.py")
    common = ["--pool", str(pool), "--max-context", str(max_ctx), "--max-running", str(max_run),
              "--n", str(n_req), "--max-new", str(max_new), "--clock", "cycles"]
    if only:
        common += ["--only", only]
    run_cmd([sys.executable, p3, "--backend", "tspc", "--out", iss_out] + common, env=env)
    run_cmd([sys.executable, p3, "--backend", "tspc-sim", "--replay", iss_out, "--out", sim_out] + common, env=env)
    rep_iss = json.load(open(iss_out))
    rep_sim = json.load(open(sim_out))
    for sc, sr in rep_iss["scenarios"].items():
        assert len(sr["mismatches_beyond_noise"]) == 0, (tag, sc, sr["mismatches_beyond_noise"])
        assert sr["timing_mismatch"] == 0, (tag, sc, sr["timing_mismatch"])
        assert sr["bridge_checked_reads"] > 0, (tag, sc)
        pr = rep_sim["prediction"][sc]
        assert pr["journal_equal"] and pr["times_equal"] and pr["makespan_rel_err"] == 0.0, (tag, sc, pr)
    return {
        sc: {
            "greedy_match": rep_iss["scenarios"][sc]["greedy_match"],
            "positions_compared": rep_iss["scenarios"][sc]["positions_compared"],
            "mismatches_beyond_noise": len(rep_iss["scenarios"][sc]["mismatches_beyond_noise"]),
            "iss_cycles": rep_iss["scenarios"][sc]["iss_cycles"],
            "timing_mismatch": rep_iss["scenarios"][sc]["timing_mismatch"],
            "journal_equal": rep_sim["prediction"][sc]["journal_equal"],
            "times_equal": rep_sim["prediction"][sc]["times_equal"],
            "makespan_rel_err": rep_sim["prediction"][sc]["makespan_rel_err"],
        }
        for sc in rep_iss["scenarios"]
    }


def _require_executor_script(name):
    exec_dir = os.environ.get("OPENTSP_EXECUTOR_DIR", "")
    path = os.path.join(exec_dir, name) if exec_dir else ""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing external executor script {name}: set OPENTSP_EXECUTOR_DIR")
    return path


def check3_engine_integration(tspc_opt, tspc_sched, ots_asm, tinystories_dir, qwen3_06b_dir, qwen35_dir, cache_dir, work):
    print("\n=== Engine Integration, Legacy Lowering-Pass Removal & Simulator Replay ===")
    d = os.path.join(work, "check3_engine")
    os.makedirs(d, exist_ok=True)

    # 3a. LowerToTile.cpp absent + CLI rejected + 0 backend lines in engine.py
    ltt = os.path.join(COMP_ROOT, "compiler", "lib", "Transforms", "LowerToTile.cpp")
    assert not os.path.exists(ltt), f"{ltt} still exists!"
    run_cmd([tspc_opt, "--tspc-lower-to-tile", "-"], stdin_text="module {}\n", expect_ok=False)
    run_cmd([sys.executable, _require_executor_script("test_contract.py")])

    out = {"lower_to_tile_retired": True, "test_contract_ok": True}

    # 3b. GPT-2 (TinyStories 1-chip, window=4, R=1 and R=2 padded waves)
    for r_val in (1, 2):
        key = f"tinystories_R{r_val}"
        out[key] = _check_p3_pair(
            key, tinystories_dir, {"TSPC_ROWS": str(r_val), "TSPC_WINDOW": "4"},
            pool=7, max_ctx=128, n_req=4, max_new=8,
            tspc_opt=tspc_opt, tspc_sched=tspc_sched, ots_asm=ots_asm,
            work_d=os.path.join(d, key),
        )
        print(f"  [engine] {key} passed: {list(out[key].keys())}", flush=True)

    # 3c. Qwen3-0.6B 4L slice with auto-placed TP plan
    out["qwen3_06b_4L_auto"] = _check_p3_pair(
        "qwen3_4l", qwen3_06b_dir,
        {"TSPC_LAYERS": "4", "TSPC_AUTO_PLAN": "1", "TSPC_WEIGHT_BANKS": "auto",
         "TSPC_WINDOW": "4", "TSPC_ROWS": "1"},
        pool=4, max_ctx=64, n_req=4, max_new=6,
        tspc_opt=tspc_opt, tspc_sched=tspc_sched, ots_asm=ots_asm,
        work_d=os.path.join(d, "qwen3_4l"), only="roomy,tight",
    )
    print(f"  [engine] qwen3_06b_4L_auto passed: {list(out['qwen3_06b_4L_auto'].keys())}", flush=True)

    # 3d. Synthetic tiny-qwen35 (2L, StateSpec('hybrid'), R=1 and R=2 padded sink sslot)
    tq35_dir = os.path.join(d, "tiny-qwen35")
    _build_tiny_q35_dir(tq35_dir, layers=2)
    for r_val in (1, 2):
        key = f"tiny_qwen35_R{r_val}"
        out[key] = _run_tiny_q35_engine(
            tq35_dir, os.path.join(d, f"b_{key}"), tspc_opt, tspc_sched, ots_asm, r_val, key,
        )
        print(f"  [engine] {key} (roomy/chunked/tight) passed", flush=True)

    # 3e. Real Qwen3.5-4B 4L with auto-placed TP=8 wb=2 plan via p3_check
    out["qwen35_4b_4L_auto"] = _check_p3_pair(
        "qwen35_4l", qwen35_dir,
        {"TSPC_LAYERS": "4", "TSPC_AUTO_PLAN": "1", "TSPC_WEIGHT_BANKS": "auto",
         "TSPC_WINDOW": "4", "TSPC_ROWS": "1",
         "TSPC_STATE_SLOTS": "4", "TSPC_SNAPSHOT_SLOTS": "8", "TSPC_SNAPSHOT_INTERVAL": "2"},
        pool=4, max_ctx=64, n_req=4, max_new=6, max_run=3,
        tspc_opt=tspc_opt, tspc_sched=tspc_sched, ots_asm=ots_asm,
        work_d=os.path.join(d, "qwen35_4l"), only="roomy,tight",
    )
    print(f"  [engine] qwen35_4b_4L_auto passed: {list(out['qwen35_4b_4L_auto'].keys())}", flush=True)
    return out


# -------------------------------------------------------------------------------------- Regressions
def check4_regressions(tspc_opt, tspc_sched, baseline_sched, ots_asm, gpt2_dir, work):
    print("\n=== Plan IR / Collective / Tensor-Parallel Regressions ===")
    d = os.path.join(work, "check4_regress")
    os.makedirs(d, exist_ok=True)
    run_cmd([tspc_sched, "--selftest-links"])
    print("  [regress] --selftest-links PASS (8/8)", flush=True)

    c1_out = os.path.join(d, "plan_ir.json")
    run_cmd([
        sys.executable, os.path.join(HERE, "plan_ir_check.py"),
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", ots_asm,
        "--baseline-sched", baseline_sched, "--gpt2", gpt2_dir,
        "--work", os.path.join(d, "plan_ir_w"), "--out", c1_out,
    ])
    print("  [regress] plan_ir_check.py PASS", flush=True)

    c2_out = os.path.join(d, "collective_plan.json")
    run_cmd([
        sys.executable, os.path.join(HERE, "collective_plan_check.py"),
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", ots_asm,
        "--baseline-sched", baseline_sched,
        "--work", os.path.join(d, "collective_plan_w"), "--out", c2_out,
    ])
    print("  [regress] collective_plan_check.py PASS", flush=True)

    c3_out = os.path.join(d, "tensor_parallel.json")
    run_cmd([
        sys.executable, os.path.join(HERE, "tensor_parallel_check.py"),
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", ots_asm,
        "--baseline-sched", baseline_sched,
        "--work", os.path.join(d, "tensor_parallel_w"), "--out", c3_out,
    ])
    print("  [regress] tensor_parallel_check.py (1,2,3,4,5) PASS", flush=True)
    return {
        "selftest_links": True,
        "c1_elapsed_s": json.load(open(c1_out))["elapsed_s"],
        "c2_elapsed_s": json.load(open(c2_out))["elapsed_s"],
        "c3_elapsed_s": json.load(open(c3_out))["total_s"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--baseline-sched", required=True)
    ap.add_argument("--tinystories", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "tinystories-gpt2-3M"))
    ap.add_argument("--gpt2", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2"))
    ap.add_argument("--qwen3-06b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-0.6B"))
    ap.add_argument("--qwen35-4b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.5-4B"))
    ap.add_argument("--qwen3-8b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-8B"))
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "tspc-cache")), "opentsp-cost-cache"))
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "search_engine"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", default="1,2,3,4")
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    want = {x.strip() for x in a.checks.split(",") if x.strip()}
    t0 = time.time()
    summary = {}
    if "1" in want:
        summary["check1_m4_search"] = check1_search(
            a.tspc_opt, a.tspc_sched, a.gpt2, a.qwen35_4b, a.cache_dir, a.work
        )
    if "2" in want:
        summary["check2_h3_matrix"] = check2_h3_matrix_and_iss(
            a.tspc_opt, a.tspc_sched, a.asm, a.gpt2, a.qwen35_4b, a.qwen3_8b, a.cache_dir, a.work
        )
    if "3" in want:
        summary["check3_gc3_engine"] = check3_engine_integration(
            a.tspc_opt, a.tspc_sched, a.asm, a.tinystories, a.qwen3_06b, a.qwen35_4b, a.cache_dir, a.work
        )
    if "4" in want:
        summary["check4_regressions"] = check4_regressions(
            a.tspc_opt, a.tspc_sched, a.baseline_sched, a.asm, a.gpt2, a.work
        )
    summary["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print("\n=== SEARCH ENGINE SUMMARY ===")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
