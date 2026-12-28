"""Tensor-parallel verification suite: --weight-banks=1|2, TP=1/2/4/8 cross-degree bit-identity,
vocab-parallel deterministic argmax, real-weight 4-layer Qwen3.5-4B accuracy check,
multi-profile TP, link-schedule self-test, and plan-IR baseline regression.

Usage:
  python3 tests/tensor_parallel_check.py \
    --tspc-opt ... --tspc-sched ... --asm ... --baseline-sched ... \
    --work $TSPC_TEST_WORK_ROOT/tensor_parallel --out $TSPC_TEST_WORK_ROOT/tensor_parallel/summary.json
"""
import tempfile
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from l0_check import interpret  # noqa: E402
from qwen35_check import TINY, rope_rows  # noqa: E402
from tspc import fx, machine, ops, runtime, step_args, tile_interp, timing  # noqa: E402
from opentsp_models import qwen3_5 as Q  # noqa: E402
from opentsp_models import transformer  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402
from opentsp_models import weights  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def run_cmd(cmd, stdin_text=None, env=None):
    merged_env = None
    if env is not None:
        merged_env = dict(os.environ)
        merged_env.update(env)
    p = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, env=merged_env)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
        )
    return p


def system_options(spec):
    if spec.startswith("jitter:"):
        return dict(link_jitter_seed=int(spec.split(":")[1]))
    return dict(link_latency=int(spec))


def _norm_manifest(m):
    m = json.loads(json.dumps(m))
    for k in ("timing", "timing_table", "machine", "state_layout"):
        m.pop(k, None)
    for c in m["chip"]:
        c.pop("ots", None)
        c.pop("end", None)
    return m


def _compare_sched_dirs(dir_a, dir_b, label):
    ma = _norm_manifest(json.load(open(os.path.join(dir_a, "d.json"))))
    mb = _norm_manifest(json.load(open(os.path.join(dir_b, "d.json"))))
    assert ma == mb, f"{label}: manifest differs"
    ots_a = sorted(glob.glob(os.path.join(dir_a, "d.chip*.ots")))
    ots_b = sorted(glob.glob(os.path.join(dir_b, "d.chip*.ots")))
    assert len(ots_a) == len(ots_b) and len(ots_a) > 0
    for fa, fb in zip(ots_a, ots_b):
        assert open(fa).read() == open(fb).read(), f"{label}: OTS differs for {os.path.basename(fa)}"
    return ma["chips"]


def _compile_steps(l0, l1_path, sched_prefix, man_path, tspc_opt, tspc_sched, ots_asm,
                   profile="ref", tp=1, stages=1, head_chips=0, canonical_tp=1, weight_banks=1):
    opt_cmd = [
        tspc_opt, f"--tspc-machine={profile}",
        f"--tspc-partition=tp={tp} stages={stages} head-chips={head_chips} machine={profile}",
        f"--tspc-lower-general=machine={profile} canonical-tp={canonical_tp}",
        "--mlir-print-op-generic",
    ]
    t0 = time.time()
    l1 = run_cmd(opt_cmd, stdin_text=l0).stdout
    lower_s = time.time() - t0
    open(l1_path, "w").write(l1)

    t1 = time.time()
    sched_cmd = [
        tspc_sched, "--system", l1_path, "-o", sched_prefix, "--manifest", man_path,
        "--ots-asm", ots_asm, f"--machine={profile}", f"--weight-banks={weight_banks}",
    ]
    run_cmd(sched_cmd)
    sched_s = time.time() - t1
    man = json.load(open(man_path))
    return l1, man, lower_s, sched_s


# -------------------------------------------------------------------------------------- Check 1
def check1_weight_banks(tspc_opt, tspc_sched, baseline_sched, ots_asm, gpt2_dir, gpt2_med_dir, qwen06_dir, work):
    print("\n=== Weight Banks (--weight-banks=1|2) ===")
    d = os.path.join(work, "check1_wb")
    os.makedirs(d, exist_ok=True)
    tiny_dir = os.path.join(d, "tiny_models")
    if not os.path.isdir(os.path.join(tiny_dir, "tiny-qwen3")):
        run_cmd([sys.executable, os.path.join(HERE, "tiny_model.py"), tiny_dir])

    # 1a. Byte-exactness of --weight-banks=1 vs baseline 6a2d234
    reg_results = {}
    for name, mdir in [("tiny_gpt2", os.path.join(tiny_dir, "tiny-gpt2")),
                       ("tiny_qwen3", os.path.join(tiny_dir, "tiny-qwen3")),
                       ("gpt2", gpt2_dir)]:
        s = from_hf(mdir)
        n_slots = 256 if name == "gpt2" else 64
        specs = transformer.arg_specs(s, 1, 4, n_slots)
        l0 = fx.module(transformer.Step(s, 1, 4, n_slots), specs, fx.dummy_args(specs))
        l1 = run_cmd([tspc_opt, "--tspc-lower-general=machine=ref window=4", "--mlir-print-op-generic"],
                     stdin_text=l0).stdout
        l1_file = os.path.join(d, f"{name}.l1.mlir")
        open(l1_file, "w").write(l1)
        da, db = os.path.join(d, f"{name}_base"), os.path.join(d, f"{name}_wb1")
        os.makedirs(da, exist_ok=True)
        os.makedirs(db, exist_ok=True)
        run_cmd([baseline_sched, "--system", l1_file, "-o", os.path.join(da, "d"),
                 "--manifest", os.path.join(da, "d.json"), "--ots-asm", ots_asm])
        run_cmd([tspc_sched, "--system", "--weight-banks=1", l1_file, "-o", os.path.join(db, "d"),
                 "--manifest", os.path.join(db, "d.json"), "--ots-asm", ots_asm])
        chips = _compare_sched_dirs(da, db, f"wb1_{name}")
        reg_results[name] = {"chips": chips, "baseline_identical": True}
        print(f"  [wb=1 vs 6a2d234] {name}: chips={chips}, IDENTICAL")

    # 1b. Chip reduction on --weight-banks=2 + full ISS on GPT-2 124M
    wb2_models = [("gpt2", gpt2_dir, True), ("gpt2_medium", gpt2_med_dir, False), ("qwen3_06b", qwen06_dir, False)]
    reductions = {}
    machine.use("ref")
    VL = machine.get().vlanes
    for name, mdir, run_iss in wb2_models:
        if not os.path.isdir(mdir):
            continue
        s = from_hf(mdir)
        l1_file = os.path.join(d, f"{name}.l1.mlir")
        if not os.path.exists(l1_file):
            specs = transformer.arg_specs(s, 1, 4, 256)
            l0 = fx.module(transformer.Step(s, 1, 4, 256), specs, fx.dummy_args(specs))
            l1 = run_cmd([tspc_opt, "--tspc-lower-general=machine=ref window=4", "--mlir-print-op-generic"],
                         stdin_text=l0).stdout
            open(l1_file, "w").write(l1)
        else:
            l1 = open(l1_file).read()

        c1_man = json.loads(run_cmd([tspc_sched, "--system", "--weight-banks=1", "--cost-only",
                                     l1_file, "--ots-asm", ots_asm]).stdout)
        c2_man = json.loads(run_cmd([tspc_sched, "--system", "--weight-banks=2", "--cost-only",
                                     l1_file, "--ots-asm", ots_asm]).stdout)
        ch1, ch2 = c1_man["chips"], c2_man["chips"]
        assert ch2 < ch1, f"{name}: weight-banks=2 ({ch2}) did not reduce chips vs weight-banks=1 ({ch1})"
        rec = {
            "wb1_chips": ch1,
            "wb2_chips": ch2,
            "chip_reduction_ratio": round(ch1 / ch2, 3),
            "wb1_sched_end": c1_man["schedule_end"],
            "wb2_sched_end": c2_man["schedule_end"],
            "wb2_max_bank0_words": max(c["bank0_max_words"] for c in c2_man["per_chip"]),
            "wb2_max_bank1_words": max(c["bank1_max_words"] for c in c2_man["per_chip"]),
        }

        if run_iss:
            wd = os.path.join(d, f"{name}_wb2_iss")
            os.makedirs(wd, exist_ok=True)
            man_path = os.path.join(wd, "sys.json")
            run_cmd([tspc_sched, "--system", "--weight-banks=2", l1_file, "-o", os.path.join(wd, "sys"),
                     "--manifest", man_path, "--ots-asm", ots_asm])
            res0, _ = weights.residents(mdir, s, 256)
            rng = np.random.default_rng(1)
            toks = rng.integers(0, s.vocab, 1, dtype=np.int32)
            pos = np.array([3], np.int32)
            slots = np.array([3], np.int32)
            tables = np.array([[0, 1, 2, 3]], np.int32)
            lens = np.array([4], np.int32)
            specs = transformer.arg_specs(s, 1, 4, 64)
            args = {
                "x": res0["wte"][toks[0]].astype(np.float32)[None],
                "pos": pos,
                "slots": slots,
                "tables": tables,
                "lens": lens,
            }
            for nm, sh, dt, role in specs:
                if role == "state":
                    args[nm] = np.zeros(sh, NP[dt])
                elif role == "weight":
                    args[nm] = res0[nm].astype(NP[dt])
            l0g = fx.module(transformer.Step(s, 1, 4, 64), specs,
                            [torch.from_numpy(np.ascontiguousarray(args[nm])) for nm, *_ in specs], name="gpt2_g")
            l1g = run_cmd([tspc_opt, "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"],
                          stdin_text=l0g).stdout
            l1g_file = os.path.join(wd, "g.l1.mlir")
            open(l1g_file, "w").write(l1g)
            man_g_path = os.path.join(wd, "g.json")
            run_cmd([tspc_sched, "--system", "--weight-banks=2", l1g_file, "-o", os.path.join(wd, "g"),
                     "--manifest", man_g_path, "--ots-asm", ots_asm])
            man_g = json.load(open(man_g_path))
            res_g0 = step_args.residents(specs, args, VL)
            res_interp = {k: v.copy() for k, v in res_g0.items()}
            desc = step_args.arg_listing(l1g)
            la = step_args.l1_args(desc, args, VL, lambda r_: list(range(4)))
            want = tile_interp.run(l1g, res_interp, la)
            lat_ok = {}
            for lat_spec in ("209", "228", "jitter:7"):
                rt = runtime.Runtime(man_g, {k: v.copy() for k, v in res_g0.items()}, ots_asm,
                                     **system_options(lat_spec))
                got, cyc = rt.step(la, [3])
                assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(got, want))
                pools = rt.pools()
                assert all(np.array_equal(pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in pools)
                lat_ok[lat_spec] = cyc
            rec["iss_general_wb2_chips"] = man_g["chips"]
            rec["iss_bit_exact"] = True
            rec["iss_cycles"] = lat_ok
            del man
        reductions[name] = rec
        print(f"  [wb=2] {name}: chips {ch1} -> {ch2} ({rec['chip_reduction_ratio']}x)")

    return {"regression_wb1": reg_results, "wb2": reductions}


# -------------------------------------------------------------------------------------- Check 2
def _make_q35_inputs(c, specs, R, P, S, SS, seed=7):
    rng = np.random.default_rng(seed)
    pages = rng.permutation(S // 16)[:P]
    base_weights = {}
    for name, shape, dt, role in specs:
        if "A_log" in name:
            x = np.log(rng.uniform(1, 16, shape))
        elif role == "weight" and len(shape) == 2:
            x = rng.standard_normal(shape) * 0.08
        elif role == "weight":
            x = rng.standard_normal(shape) * 0.1
        elif role == "state":
            x = rng.standard_normal(shape) * 0.05 if "pool" not in name else rng.standard_normal(shape) * 0.05
        else:
            x = np.zeros(shape, NP[dt])
        base_weights[name] = np.ascontiguousarray(np.asarray(x).astype(NP[dt]))

    def step_args_at(step_idx):
        a = {k: v.copy() for k, v in base_weights.items()}
        srng = np.random.default_rng(seed + 1000 + step_idx)
        lens = [P * 16 - 4 + step_idx - r for r in range(R)]
        tok_vecs = srng.standard_normal((R, c.hidden)).astype(np.float32) * 0.5
        a["x"] = tok_vecs
        a["tables"] = np.tile(pages, (R, 1)).astype(np.int32)
        a["lens"] = np.array(lens, np.int32)
        a["slots"] = np.array([pages[(l - 1) // 16] * 16 + (l - 1) % 16 for l in lens], np.int32)
        a["pos"] = np.array([l - 1 for l in lens], np.int32)
        a["sslots"] = np.array([(r + 1) % SS for r in range(R)], np.int32)
        cqs, sqs, cks, sks = [], [], [], []
        for l in lens:
            cq, sq = rope_rows(c, l - 1, c.H)
            ck, sk = rope_rows(c, l - 1, c.Hkv)
            cqs.append(cq.numpy())
            sqs.append(sq.numpy())
            cks.append(ck.numpy())
            sks.append(sk.numpy())
        a["rope_cos_q"] = np.ascontiguousarray(np.stack(cqs))
        a["rope_sin_q"] = np.ascontiguousarray(np.stack(sqs))
        a["rope_cos_k"] = np.ascontiguousarray(np.stack(cks))
        a["rope_sin_k"] = np.ascontiguousarray(np.stack(sks))
        return a, lambda r_: [pages[cc // 16] * 16 + cc % 16 for cc in range(lens[r_])]

    return base_weights, step_args_at


def _make_transformer_inputs(s, specs, hf_dir, R, P, S, seed=11):
    rng = np.random.default_rng(seed)
    pages = rng.permutation(S // 16)[:P]
    hfres, _ = weights.residents(hf_dir, s, S)
    base_weights = {}
    for name, shape, dt, role in specs:
        if role == "weight":
            x = hfres[name]
        elif role == "state":
            x = rng.standard_normal(shape) * 0.05
        else:
            x = np.zeros(shape, NP[dt])
        base_weights[name] = np.ascontiguousarray(np.asarray(x).astype(NP[dt]))

    def step_args_at(step_idx):
        a = {k: v.copy() for k, v in base_weights.items()}
        srng = np.random.default_rng(seed + 1000 + step_idx)
        lens = [P * 16 - 4 + step_idx - r for r in range(R)]
        a["x"] = (srng.standard_normal((R, s.hidden)) * 0.5).astype(np.float32)
        a["tables"] = np.tile(pages, (R, 1)).astype(np.int32)
        a["lens"] = np.array(lens, np.int32)
        a["slots"] = np.array([pages[(l - 1) // 16] * 16 + (l - 1) % 16 for l in lens], np.int32)
        a["pos"] = np.array([l - 1 for l in lens], np.int32)
        if s.positions == "rope":
            cqs, sqs, cks, sks = [], [], [], []
            for l in lens:
                cq, sq, ck, sk = weights.rope_rows(s, l - 1)
                cqs.append(cq.reshape(s.heads, s.head_dim))
                sqs.append(sq.reshape(s.heads, s.head_dim))
                cks.append(ck.reshape(s.kv_heads, s.head_dim))
                sks.append(sk.reshape(s.kv_heads, s.head_dim))
            a["rope_cos_q"] = np.ascontiguousarray(np.stack(cqs).astype(np.float32))
            a["rope_sin_q"] = np.ascontiguousarray(np.stack(sqs).astype(np.float32))
            a["rope_cos_k"] = np.ascontiguousarray(np.stack(cks).astype(np.float32))
            a["rope_sin_k"] = np.ascontiguousarray(np.stack(sks).astype(np.float32))
        return a, lambda r_: [pages[cc // 16] * 16 + cc % 16 for cc in range(lens[r_])]

    return base_weights, step_args_at


def check2_tp_bit_identity(tspc_opt, tspc_sched, ots_asm, work):
    print("\n=== TP=1/2/4/8 bit-exactness & cross-degree bit-identity ===")
    d = os.path.join(work, "check2_tp")
    os.makedirs(d, exist_ok=True)
    tiny_dir = os.path.join(d, "tiny_models")
    if not os.path.isdir(os.path.join(tiny_dir, "tiny-qwen3")):
        run_cmd([sys.executable, os.path.join(HERE, "tiny_model.py"), tiny_dir])

    machine.use("ref")
    VL = machine.get().vlanes
    R, P, S, SS = 1, 2, 64, 4

    tiny_8h = dict(TINY)
    tiny_8h.update(hidden_size=128, intermediate_size=256, num_attention_heads=8, num_key_value_heads=4,
                   head_dim=32, linear_num_key_heads=8, linear_num_value_heads=16,
                   linear_key_head_dim=16, linear_value_head_dim=16)

    cases = []
    # tiny-gpt2
    s_g = from_hf(os.path.join(tiny_dir, "tiny-gpt2"))
    sp_g = transformer.arg_specs(s_g, R, P, S)
    bw_g, sa_g = _make_transformer_inputs(s_g, sp_g, os.path.join(tiny_dir, "tiny-gpt2"), R, P, S, seed=11)
    a0_g, _ = sa_g(0)
    l0_g = fx.module(transformer.Step(s_g, R, P, S), sp_g,
                     [torch.from_numpy(a0_g[n]) for n, *_ in sp_g], name="tiny_gpt2")
    cases.append(("tiny_gpt2", s_g.vocab, sp_g, bw_g, sa_g, l0_g))

    # tiny-qwen3
    s_q = from_hf(os.path.join(tiny_dir, "tiny-qwen3"))
    sp_q = transformer.arg_specs(s_q, R, P, S)
    bw_q, sa_q = _make_transformer_inputs(s_q, sp_q, os.path.join(tiny_dir, "tiny-qwen3"), R, P, S, seed=13)
    a0_q, _ = sa_q(0)
    l0_q = fx.module(transformer.Step(s_q, R, P, S), sp_q,
                     [torch.from_numpy(a0_q[n]) for n, *_ in sp_q], name="tiny_qwen3")
    cases.append(("tiny_qwen3", s_q.vocab, sp_q, bw_q, sa_q, l0_q))

    # tiny-qwen3.5 (Hk=2, Hv=4, H=4, Hkv=1)
    c_q35 = Q.Config(dict(TINY))
    sp_q35 = Q.arg_specs(c_q35, R, P, S, SS)
    bw_q35, sa_q35 = _make_q35_inputs(c_q35, sp_q35, R, P, S, SS, seed=17)
    a0_q35, _ = sa_q35(0)
    l0_q35 = fx.module(Q.Step(c_q35, R, P, S, SS, f16=True), sp_q35,
                       [torch.from_numpy(a0_q35[n]) for n, *_ in sp_q35], name="tiny_q35")
    cases.append(("tiny_qwen3_5", c_q35.vocab, sp_q35, bw_q35, sa_q35, l0_q35))

    # tiny-qwen3.5-8h (Hk=8, Hv=16, H=8, Hkv=4)
    c_8h = Q.Config(tiny_8h)
    sp_8h = Q.arg_specs(c_8h, R, P, S, SS)
    bw_8h, sa_8h = _make_q35_inputs(c_8h, sp_8h, R, P, S, SS, seed=19)
    a0_8h, _ = sa_8h(0)
    l0_8h = fx.module(Q.Step(c_8h, R, P, S, SS, f16=True), sp_8h,
                      [torch.from_numpy(a0_8h[n]) for n, *_ in sp_8h], name="tiny_q35_8h")
    cases.append(("tiny_qwen3_5_8h", c_8h.vocab, sp_8h, bw_8h, sa_8h, l0_8h))

    summary = {}
    for mname, V, specs, init_state, step_fn, l0 in cases:
        wd = os.path.join(d, mname)
        os.makedirs(wd, exist_ok=True)
        open(os.path.join(wd, "l0.mlir"), "w").write(l0)

        # L0 2-step greedy reference
        s0_args, _ = step_fn(0)
        l0_out0 = interpret(l0, [np.ascontiguousarray(s0_args[n]) for n, *_ in specs])
        s1_args, _ = step_fn(1)
        st_names = [n for n, _, _, role in specs if role == "state"]
        for sn, sv in zip(st_names, l0_out0[1:]):
            s1_args[sn] = np.ascontiguousarray(sv)
        l0_out1 = interpret(l0, [np.ascontiguousarray(s1_args[n]) for n, *_ in specs])
        l0_greedy = [int(l0_out0[0].argmax(-1)[0]), int(l0_out1[0].argmax(-1)[0])]

        tp_data = {}
        ref_logits_by_step = None
        ref_states_by_step = None

        for tp in (1, 2, 4, 8):
            td = os.path.join(wd, f"tp{tp}")
            os.makedirs(td, exist_ok=True)
            l1, man, low_s, sch_s = _compile_steps(
                l0, os.path.join(td, "l1.mlir"), os.path.join(td, "sys"), os.path.join(td, "sys.json"),
                tspc_opt, tspc_sched, ots_asm, profile="ref", tp=tp, stages=1, head_chips=0, canonical_tp=8,
            )
            assert man["chips"] == tp, f"{mname} tp={tp}: got {man['chips']} chips"
            desc = step_args.arg_listing(l1)
            res_init = step_args.residents(specs, init_state, VL, l1_text=l1)

            # Prepare 2 steps of L1 args + L1 interpreter ground truth
            res_interp = {k: v.copy() for k, v in res_init.items()}
            interp_logits = []
            interp_states = []
            la_steps = []
            slots_steps = []
            for st_idx in (0, 1):
                st_a, vis = step_fn(st_idx)
                la = step_args.l1_args(desc, st_a, VL, vis)
                la_steps.append(la)
                slots_steps.append([int(st_a["slots"][0])])
                want = tile_interp.run(l1, res_interp, la)
                interp_logits.append(step_args.logits_of(want, R, V, VL))
                interp_states.append(step_args.state_back(specs, res_interp, VL, l1_text=l1, verify_replicas=True))

            # ISS execution across 3 latencies (2 consecutive decode steps preserving SRAM state)
            lat_cyc = {}
            for lat_spec in ("209", "228", "jitter:7"):
                rt = runtime.Runtime(man, {k: v.copy() for k, v in res_init.items()}, ots_asm,
                                     **system_options(lat_spec))
                for st_idx in (0, 1):
                    got, cyc = rt.step(la_steps[st_idx], slots_steps[st_idx])
                    lg = step_args.logits_of(got, R, V, VL)
                    assert np.array_equal(lg.view(np.uint32), interp_logits[st_idx].view(np.uint32)), (
                        f"{mname} tp={tp} step={st_idx} lat={lat_spec}: ISS logits != L1 interp"
                    )
                    assert int(lg.argmax(-1)[0]) == l0_greedy[st_idx], (
                        f"{mname} tp={tp} step={st_idx}: greedy {int(lg.argmax(-1)[0])} != L0 {l0_greedy[st_idx]}"
                    )
                    if lat_spec != "jitter:7":
                        lat_cyc.setdefault(lat_spec, cyc)
                iss_pools = rt.pools()
                assert all(np.array_equal(iss_pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in iss_pools), (
                    f"{mname} tp={tp} lat={lat_spec}: ISS state pools != L1 interp"
                )
                step_args.state_back(specs, iss_pools, VL, l1_text=l1, verify_replicas=True)

            # Cross-TP bit-identity check vs TP=1
            if tp == 1:
                ref_logits_by_step = interp_logits
                ref_states_by_step = interp_states
            else:
                for st_idx in (0, 1):
                    diff = np.abs(interp_logits[st_idx] - ref_logits_by_step[st_idx])
                    assert np.array_equal(interp_logits[st_idx].view(np.uint32),
                                          ref_logits_by_step[st_idx].view(np.uint32)), (
                        f"{mname} tp={tp} step={st_idx}: NOT BIT-IDENTICAL to tp=1 (max_diff={float(diff.max())})"
                    )
                    for sn in ref_states_by_step[st_idx]:
                        assert np.array_equal(interp_states[st_idx][sn].view(np.uint8),
                                              ref_states_by_step[st_idx][sn].view(np.uint8)), (
                            f"{mname} tp={tp} step={st_idx}: state '{sn}' NOT BIT-IDENTICAL to tp=1"
                        )

            tp_data[f"tp{tp}"] = {
                "chips": man["chips"],
                "schedule_end": man["timing_table"]["schedule_end"],
                "cycles_209": lat_cyc["209"],
                "cycles_228": lat_cyc["228"],
                "cross_tp_bit_identical_to_tp1": True,
                "iss_bit_identical": True,
            }
            print(f"  {mname} tp={tp}: sched_end={man['timing_table']['schedule_end']} cyc(209)={lat_cyc['209']} BIT-IDENTICAL to tp=1 & L1")
        summary[mname] = tp_data
    return summary


# -------------------------------------------------------------------------------------- Check 3
class VocabArgmaxStep(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, w):
        logits = torch.nn.functional.linear(x.half().float(), w.float())
        return ops.vocab_argmax(logits)


def check3_vocab_argmax(tspc_opt, tspc_sched, ots_asm, work):
    print("\n=== vocab-parallel deterministic (max, idx) combine ===")
    d = os.path.join(work, "check3_argmax")
    os.makedirs(d, exist_ok=True)
    machine.use("ref")
    VL = machine.get().vlanes
    R, H = 4, 64
    results = {}

    for tag, V, tie_indices_by_row in [
        ("v256_straddling", 256, [[3, 70, 135, 200], [64, 192], [11], [0, 32, 160]]),
        ("v2560_aligned", 2560, [[10, 325, 960, 2000], [319, 640, 1280], [1777], [0, 1024, 2048]]),
    ]:
        wd = os.path.join(d, tag)
        os.makedirs(wd, exist_ok=True)
        rng = np.random.default_rng(42)
        W = (rng.standard_normal((V, H)) * 0.25).astype(np.float16)
        x = np.zeros((R, H), np.float32)
        # x[r, r] = 1.0 so logits[r, v] == W[v, r] identically, allowing exact cross-chip f16 ties.
        for r in range(R):
            x[r, r] = 1.0
            tie_val = np.float16(-1.25 if r == 3 else (3.5 + 0.5 * r))
            if r == 3:
                W[:, r] = np.float16(-2.0)
            for idx in tie_indices_by_row[r]:
                W[idx, r] = tie_val
        specs = [("x", [R, H], "f32", "runtime"), ("w", [V, H], "f16", "weight")]
        step = VocabArgmaxStep()
        l0 = fx.module(step, specs, [torch.from_numpy(x), torch.from_numpy(W)], name=f"argmax_{tag}")
        with torch.no_grad():
            want_pt = step(torch.from_numpy(x), torch.from_numpy(W)).numpy()

        ref_res = None
        by_tp = {}
        for tp in (1, 2, 4, 8):
            td = os.path.join(wd, f"tp{tp}")
            os.makedirs(td, exist_ok=True)
            l1, man, _, _ = _compile_steps(
                l0, os.path.join(td, "l1.mlir"), os.path.join(td, "sys"), os.path.join(td, "sys.json"),
                tspc_opt, tspc_sched, ots_asm, profile="ref", tp=tp, stages=1, head_chips=0, canonical_tp=8,
            )
            desc = step_args.arg_listing(l1)
            args = {"x": x, "w": W}
            la = step_args.l1_args(desc, args, VL, lambda r_: [])
            res_map = {"w": W}
            want_l1 = tile_interp.run(l1, res_map, la)
            got_l1 = step_args.logits_of(want_l1, R, 2, VL)
            assert np.array_equal(got_l1.view(np.uint32), want_pt.view(np.uint32)), (
                f"{tag} tp={tp}: L1 != PyTorch vocab_argmax ({got_l1} vs {want_pt})"
            )
            if tp == 1:
                ref_res = got_l1
            else:
                assert np.array_equal(got_l1.view(np.uint32), ref_res.view(np.uint32)), (
                    f"{tag} tp={tp}: NOT BIT-IDENTICAL to tp=1"
                )
            lat_cyc = {}
            for lat_spec in ("209", "228", "jitter:7"):
                rt = runtime.Runtime(man, res_map, ots_asm, **system_options(lat_spec))
                got_iss, cyc = rt.step(la, [0] * R)
                iss_arr = step_args.logits_of(got_iss, R, 2, VL)
                assert np.array_equal(iss_arr.view(np.uint32), want_l1_check := got_l1.view(np.uint32)), (
                    f"{tag} tp={tp} lat={lat_spec}: ISS != L1 ({iss_arr} vs {got_l1})"
                )
                del want_l1_check
                lat_cyc[lat_spec] = cyc
            by_tp[f"tp{tp}"] = {"chips": man["chips"], "schedule_end": man["timing_table"]["schedule_end"],
                                "cycles": lat_cyc, "bit_identical_to_tp1": True}
            print(f"  {tag} tp={tp}: chips={man['chips']} indices={[int(v) for v in got_l1[:, 1]]} BIT-EXACT")
        results[tag] = {"expected_indices": [int(v) for v in want_pt[:, 1]], "tp": by_tp}
    return results


# -------------------------------------------------------------------------------------- Qwen3.5-4B 4-Layer Slice
def _optrace_layer_head_cycles(tspc_sched, l1_path, trace_path, weight_banks, ots_asm):
    man_str = run_cmd(
        [tspc_sched, "--system", "--cost-only", l1_path, "--machine=ref",
         f"--weight-banks={weight_banks}", "--ots-asm", ots_asm],
        env={"TSPC_OPTRACE": trace_path},
    ).stdout
    cost_man = json.loads(man_str)
    last_non_head_safe = 0
    for line in open(trace_path):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        # format: idx chip kind sym safe insns ...
        sym = parts[3]
        safe = int(parts[4])
        if sym == "wte":
            break
        if safe >= 0:
            last_non_head_safe = max(last_non_head_safe, safe)
    return cost_man, last_non_head_safe + 1


def check4_qwen35_4b_h1(tspc_opt, tspc_sched, ots_asm, model_dir, work):
    print("\n=== Real 4-layer Qwen3.5-4B slice ===", flush=True)
    d = os.path.join(work, "check4_h1")
    os.makedirs(d, exist_ok=True)
    machine.use("ref")
    VL = machine.get().vlanes
    if torch.get_num_threads() > 8:
        torch.set_num_threads(8)

    full = json.load(open(os.path.join(model_dir, "config.json")))
    tc = dict(full["text_config"])
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = tc["layer_types"][:4]
    c = Q.Config({**full, "text_config": tc})

    t0 = time.time()
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    keep = {f"model.language_model.layers.{l}." for l in range(4)}
    need_keys = [
        k for k in idx
        if k.startswith("model.language_model.") and ("layers." not in k or any(k.startswith(p) for p in keep))
    ]
    by_file = {}
    for k in need_keys:
        by_file.setdefault(idx[k], []).append(k)
    sd = {}
    for f, keys in sorted(by_file.items()):
        with safe_open(os.path.join(model_dir, f), framework="pt") as h:
            for k in keys:
                sd[k] = h.get_tensor(k)
    W = {k: v.numpy() if v.dtype != torch.bfloat16 else v.float().numpy() for k, v in Q.weights_from(sd, c).items()}
    print(f"  [h1] loaded {len(sd)} tensors in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    tc["tie_word_embeddings"] = full.get("tie_word_embeddings", True)
    hf = M.Qwen3_5ForCausalLM(Qwen3_5TextConfig(**tc)).float().eval()
    hf.load_state_dict({k.replace("model.language_model.", "model."): v.float() for k, v in sd.items()}, strict=False)
    hf.lm_head.weight = hf.model.embed_tokens.weight
    toks = [760, 6722, 314, 9625]
    with torch.no_grad():
        past, rows = None, []
        for p_, t_ in enumerate(toks):
            o = hf(torch.tensor([[t_]]), past_key_values=past, use_cache=True, position_ids=torch.tensor([[p_]]))
            past = o.past_key_values
            rows.append(o.logits[0, -1].float().numpy())
    hf_logits = np.stack(rows)
    del hf, sd
    print(f"  [h1] hf reference computed in {time.time() - t0:.1f}s", flush=True)

    R, P, S, SS = 1, 4, 64, 2
    specs = Q.arg_specs(c, R, P, S, SS)

    def step_inputs(p_, t_):
        cq, sq = rope_rows(c, p_, c.H)
        ck, sk = rope_rows(c, p_, c.Hkv)
        return {
            "x": W["wte"][t_].astype(np.float32)[None],
            "rope_cos_q": cq.numpy()[None],
            "rope_sin_q": sq.numpy()[None],
            "rope_cos_k": ck.numpy()[None],
            "rope_sin_k": sk.numpy()[None],
            "pos": np.array([p_], np.int32),
            "slots": np.array([p_], np.int32),
            "tables": np.arange(P, dtype=np.int32)[None],
            "lens": np.array([p_ + 1], np.int32),
            "sslots": np.array([1], np.int32),
        }

    args = dict(step_inputs(0, toks[0]))
    for name, shape, dt, role in specs:
        if role == "state":
            args[name] = np.zeros(shape, NP[dt])
        elif role == "weight":
            args[name] = W[name].astype(NP[dt])

    t0 = time.time()
    l0_path = os.path.join(d, "qwen35_4l.l0.mlir")
    l0 = fx.module(Q.Step(c, R, P, S, SS, f16=True), specs,
                   [torch.from_numpy(np.ascontiguousarray(args[n])) for n, *_ in specs], name="qwen35")
    open(l0_path, "w").write(l0)
    print(f"  [h1] exported L0 in {time.time() - t0:.1f}s", flush=True)

    state_prefixes = tuple(nm for nm, _, _, rl in specs if rl == "state")

    def clone_state(res_map):
        return {k: (v.copy() if (k in state_prefixes or any(k.startswith(p + "__") for p in state_prefixes)) else v)
                for k, v in res_map.items()}

    def run_variant(tag, opt_flags, wb):
        print(f"  [{tag}] lowering...", flush=True)
        vd = os.path.join(d, tag)
        os.makedirs(vd, exist_ok=True)
        l1_path = os.path.join(vd, "l1.mlir")
        man_path = os.path.join(vd, "sys.json")
        t0 = time.time()
        l1 = run_cmd([tspc_opt] + opt_flags + ["--mlir-print-op-generic", l0_path]).stdout
        lower_s = time.time() - t0
        open(l1_path, "w").write(l1)
        print(f"  [{tag}] lowered in {lower_s:.1f}s; scheduling (wb={wb})...", flush=True)

        t1 = time.time()
        run_cmd([tspc_sched, "--system", f"--weight-banks={wb}", l1_path, "-o", os.path.join(vd, "sys"),
                 "--manifest", man_path, "--ots-asm", ots_asm, "--machine=ref"])
        sched_s = time.time() - t1
        man = json.load(open(man_path))
        cost_man, layer_end_cyc = _optrace_layer_head_cycles(
            tspc_sched, l1_path, os.path.join(vd, "optrace.txt"), wb, ots_asm,
        )
        print(f"  [{tag}] scheduled {man['chips']}c (sched_end={man['timing_table']['schedule_end']}, "
              f"layers={layer_end_cyc}) in {sched_s:.1f}s; loading ISS...", flush=True)

        # Reset mutable state inputs
        cur_args = dict(step_inputs(0, toks[0]))
        for name, shape, dt, role in specs:
            if role == "state":
                cur_args[name] = np.zeros(shape, NP[dt])
            elif role == "weight":
                cur_args[name] = W[name].astype(NP[dt])

        desc = step_args.arg_listing(l1)
        res0 = step_args.residents(specs, cur_args, VL, l1_text=l1)
        res_interp = clone_state(res0)
        rt = runtime.Runtime(man, clone_state(res0), ots_asm)
        run_cycles = timing.calibrate(rt)
        rt = runtime.Runtime(man, clone_state(res0), ots_asm)
        print(f"  [{tag}] ISS ready (run_cycles={run_cycles}); running 4 steps...", flush=True)

        step_recs = []
        for p_, t_ in enumerate(toks):
            cur_args.update(step_inputs(p_, t_))
            la = step_args.l1_args(desc, cur_args, VL, lambda r_: list(range(p_ + 1)))
            got, cyc = rt.step(la, [int(cur_args["slots"][0])])
            assert cyc == run_cycles
            lg = step_args.logits_of(got, R, c.vocab, VL)[0]
            want = tile_interp.run(l1, res_interp, la)
            bit_ok = all(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, want))
            assert bit_ok, f"{tag} step {p_}: ISS != L1 interp"
            hf_agree = int(lg.argmax()) == int(hf_logits[p_].argmax())
            assert hf_agree, f"{tag} step {p_}: HF greedy mismatch"
            step_recs.append({
                "pos": p_, "token": t_, "cycles": cyc,
                "hf_max_diff": round(float(np.abs(lg - hf_logits[p_]).max()), 6),
                "hf_greedy": hf_agree, "bit_identical": bit_ok,
            })

        iss_pools = rt.pools()
        assert all(np.array_equal(iss_pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in iss_pools), (
            f"{tag}: post-step raw pools != L1 interp"
        )
        sb_iss = step_args.state_back(specs, iss_pools, VL, l1_text=l1, verify_replicas=True)
        sb_int = step_args.state_back(specs, res_interp, VL, l1_text=l1, verify_replicas=True)
        assert all(np.array_equal(sb_iss[k].view(np.uint8), sb_int[k].view(np.uint8)) for k in sb_iss)

        sched_end = man["timing_table"]["schedule_end"]
        head_cyc = sched_end - layer_end_cyc
        info = {
            "chips": man["chips"],
            "schedule_end": sched_end,
            "run_cycles": run_cycles,
            "layer_cycles": layer_end_cyc,
            "head_cycles": head_cyc,
            "transferred_planes": man.get("transferred_planes", 0),
            "plane_hops": man.get("plane_hops", 0),
            "instructions": sum(ch["instructions"] for ch in man["chip"]),
            "max_bank0_words": max(c_["bank0_max_words"] for c_ in cost_man["per_chip"]),
            "max_bank1_words": max(c_["bank1_max_words"] for c_ in cost_man["per_chip"]),
            "lower_s": round(lower_s, 2),
            "sched_s": round(sched_s, 2),
            "pools_bit_identical": True,
            "steps": step_recs,
        }
        print(f"  {tag}: chips={info['chips']} run_cycles={run_cycles} (layers={layer_end_cyc}, head={head_cyc}) "
              f"hf_greedy=4/4 pools_bit_exact=True")
        return info

    base = run_variant("baseline_30c", ["--tspc-lower-general=machine=ref"], 1)
    cfg_a = run_variant(
        "configA_wb1_32c",
        ["--tspc-machine=ref", "--tspc-partition=tp=8 stages=2 head-chips=16 machine=ref",
         "--tspc-lower-general=machine=ref canonical-tp=8"],
        1,
    )
    cfg_b = run_variant(
        "configB_wb2_24c",
        ["--tspc-machine=ref", "--tspc-partition=tp=8 stages=1 head-chips=16 machine=ref",
         "--tspc-lower-general=machine=ref canonical-tp=8"],
        2,
    )

    for tag, cfg in [("configA", cfg_a), ("configB", cfg_b)]:
        cfg["whole_slice_speedup"] = round(base["run_cycles"] / cfg["run_cycles"], 3)
        cfg["per_layer_speedup"] = round(base["layer_cycles"] / cfg["layer_cycles"], 3)
        cfg["head_speedup"] = round(base["head_cycles"] / cfg["head_cycles"], 3)

    return {"baseline": base, "configA_wb1": cfg_a, "configB_wb2": cfg_b}


# -------------------------------------------------------------------------------------- Check 5
def check5_multiprofile_and_regression(tspc_opt, tspc_sched, baseline_sched, ots_asm, gpt2_dir, work):
    print("\n=== Multi-profile TP=4 + Plan IR & Collective Regression ===")
    d = os.path.join(work, "check5_regress")
    os.makedirs(d, exist_ok=True)
    R, P, S, SS = 1, 2, 64, 4
    c_q35 = Q.Config(dict(TINY))
    specs = Q.arg_specs(c_q35, R, P, S, SS)
    bw, sa = _make_q35_inputs(c_q35, specs, R, P, S, SS, seed=23)
    a0, vis = sa(0)
    l0 = fx.module(Q.Step(c_q35, R, P, S, SS, f16=True), specs,
                   [torch.from_numpy(a0[n]) for n, *_ in specs], name="q35_mp")

    mp_res = {}
    for prof in ("test/sl8", "test/sl32", "test/ref_slow"):
        m = machine.use(prof)
        VL = m.vlanes
        pd = os.path.join(d, prof.replace("/", "_"))
        os.makedirs(pd, exist_ok=True)
        l1, man, _, _ = _compile_steps(
            l0, os.path.join(pd, "l1.mlir"), os.path.join(pd, "sys"), os.path.join(pd, "sys.json"),
            tspc_opt, tspc_sched, ots_asm, profile=prof, tp=4, stages=1, head_chips=0, canonical_tp=4,
        )
        desc = step_args.arg_listing(l1)
        res0 = step_args.residents(specs, a0, VL, l1_text=l1)
        res_interp = {k: v.copy() for k, v in res0.items()}
        la = step_args.l1_args(desc, a0, VL, vis)
        want = tile_interp.run(l1, res_interp, la)
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, ots_asm)
        got, cyc = rt.step(la, [int(a0["slots"][0])])
        assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(got, want))
        pools = rt.pools()
        assert all(np.array_equal(pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in pools)
        step_args.state_back(specs, pools, VL, l1_text=l1, verify_replicas=True)
        mp_res[prof] = {"chips": man["chips"], "schedule_end": man["timing_table"]["schedule_end"],
                        "cycles": cyc, "iss_bit_identical": True}
        print(f"  [{prof}] tp=4: chips={man['chips']} cyc={cyc} BIT-EXACT")

    run_cmd([tspc_sched, "--selftest-links"])
    print("  [--selftest-links]: OK (8/8)")

    c1_out = os.path.join(d, "plan_ir_regress.json")
    run_cmd([
        sys.executable, os.path.join(HERE, "plan_ir_check.py"),
        "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", ots_asm,
        "--baseline-sched", baseline_sched, "--gpt2", gpt2_dir,
        "--work", os.path.join(d, "plan_ir_work"), "--out", c1_out,
    ])
    c1_sum = json.load(open(c1_out))
    print("  [plan_ir_check.py regression]: ALL PASSED")
    return {"multi_profile_tp4": mp_res, "selftest_links": True, "c1_regression": c1_sum}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--baseline-sched", required=True)
    ap.add_argument("--gpt2", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2"))
    ap.add_argument("--gpt2-medium", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2-medium"))
    ap.add_argument("--qwen3-06b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-0.6B"))
    ap.add_argument("--qwen35-4b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.5-4B"))
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "tensor_parallel"))
    ap.add_argument("--out", default="")
    ap.add_argument("--checks", default="1,2,3,4,5", help="comma list of checks to run")
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    want = {x.strip() for x in a.checks.split(",") if x.strip()}
    t0 = time.time()
    rep = {}
    if "1" in want:
        rep["check1_weight_banks"] = check1_weight_banks(
            a.tspc_opt, a.tspc_sched, a.baseline_sched, a.asm, a.gpt2, a.gpt2_medium, a.qwen3_06b, a.work
        )
    if "2" in want:
        rep["check2_tp_bit_identity"] = check2_tp_bit_identity(a.tspc_opt, a.tspc_sched, a.asm, a.work)
    if "3" in want:
        rep["check3_vocab_argmax"] = check3_vocab_argmax(a.tspc_opt, a.tspc_sched, a.asm, a.work)
    if "4" in want:
        rep["check4_qwen35_4b_h1"] = check4_qwen35_4b_h1(a.tspc_opt, a.tspc_sched, a.asm, a.qwen35_4b, a.work)
    if "5" in want:
        rep["check5_regression"] = check5_multiprofile_and_regression(
            a.tspc_opt, a.tspc_sched, a.baseline_sched, a.asm, a.gpt2, a.work
        )
    rep["total_s"] = round(time.time() - t0, 1)

    print("\n=== TENSOR PARALLEL SUMMARY ===")
    print(json.dumps(rep, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
