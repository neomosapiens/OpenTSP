"""A GPT-2 / Llama / Qwen3 checkpoint on OpenTSP through the general compiler, real weights: the step function
(opentsp_models.transformer) -> tspc.fx -> tspc-lower-general -> tspc-sched --system (as many chips as it needs) -> the
ISS, token by token (R = 1), the KV pools carried in SRAM from step to step.

Per step: ISS logits bit-identical to the L1 interpreter (and every KV pool after the last step); the logits against
HF Transformers' fp32 decode (greedy agreement, largest difference). `--layers N` keeps the first N layers (the final
norm and the LM head stay). The family counterpart of qwen35_system_check.py.

usage: hf_system_check.py --model DIR --tspc-opt .. --tspc-sched .. --asm .. [--layers N] [--tokens ..]
"""
import tempfile
import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opentsp_models import weights  # noqa: E402
from tspc import fx, machine, runtime, step_args, tile_interp, timing  # noqa: E402
from opentsp_models import transformer  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=0, help="keep the first N layers (0: all)")
    ap.add_argument("--tokens", default="760,6722,314,9625")
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--profile", default="ref")
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "hfsys"))
    ap.add_argument("--no-interp", action="store_true", help="skip the L1 interpreter (HF comparison only)")
    ap.add_argument("--sched-args", default="", help="extra tspc-sched arguments (space separated)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = machine.use(a.profile)
    VL = m.vlanes
    os.makedirs(a.work, exist_ok=True)
    stamp = {}
    s = from_hf(a.model)
    if a.layers:
        s = dataclasses.replace(s, layers=a.layers)
    R, P, S = 1, 1, 64
    toks = [int(t) for t in a.tokens.split(",")]
    assert len(toks) <= 16 * P
    t0 = time.time()
    res, embed = weights.residents(a.model, s, S)
    stamp["load_s"] = round(time.time() - t0, 1)
    # HF reference (fp32, its own caches)
    t0 = time.time()
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(a.model)
    if a.layers:
        cfg.num_hidden_layers = a.layers                  # GPT-2 maps it to n_layer
        if isinstance(getattr(cfg, "layer_types", None), list):
            cfg.layer_types = cfg.layer_types[:a.layers]
    hf = AutoModelForCausalLM.from_pretrained(a.model, config=cfg, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        past, rows = None, []
        for p_, t in enumerate(toks):
            o = hf(torch.tensor([[t]]), past_key_values=past, use_cache=True, position_ids=torch.tensor([[p_]]))
            past = o.past_key_values
            rows.append(o.logits[0, -1].float().numpy())
    hf_logits = np.stack(rows)
    del hf, past
    stamp["hf_s"] = round(time.time() - t0, 1)
    # L0 -> L1 -> the system
    specs = transformer.arg_specs(s, R, P, S)

    def step_inputs(p_, t):
        x = {"x": weights.embed_row(embed, t, p_).astype(np.float32)[None], "pos": np.array([p_], np.int32),
             "slots": np.array([p_], np.int32), "tables": np.arange(P, dtype=np.int32)[None],
             "lens": np.array([p_ + 1], np.int32)}
        if s.positions == "rope":
            cq, sq, ck, sk = weights.rope_rows(s, p_)
            D = s.head_dim
            x.update({"rope_cos_q": cq.reshape(1, s.heads, D), "rope_sin_q": sq.reshape(1, s.heads, D),
                      "rope_cos_k": ck.reshape(1, s.kv_heads, D), "rope_sin_k": sk.reshape(1, s.kv_heads, D)})
        return x
    args = dict(step_inputs(0, toks[0]))
    for name, shape, dt, role in specs:
        if role == "state":
            args[name] = np.zeros(shape, NP[dt])
        elif role == "weight":
            args[name] = res[name]
    t0 = time.time()
    l0 = fx.module(transformer.Step(s, R, P, S), specs,
                   [torch.from_numpy(np.ascontiguousarray(np.asarray(args[n]).reshape(sh).astype(NP[dt])))
                    for n, sh, dt, _ in specs], name="step")
    open(os.path.join(a.work, "l0.mlir"), "w").write(l0)
    stamp["export_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    r = subprocess.run([a.tspc_opt, f"--tspc-lower-general=machine={a.profile}", "--mlir-print-op-generic",
                        os.path.join(a.work, "l0.mlir")], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000])
        return 2
    l1 = r.stdout
    open(os.path.join(a.work, "l1.mlir"), "w").write(l1)
    stamp["lower_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    man_path = os.path.join(a.work, "sys.json")
    subprocess.run([a.tspc_sched, "--system", os.path.join(a.work, "l1.mlir"), "-o", os.path.join(a.work, "sys"),
                    "--manifest", man_path, "--ots-asm", a.asm, f"--machine={a.profile}"] + a.sched_args.split(),
                   check=True)
    stamp["tspc_sched_s"] = round(time.time() - t0, 1)
    man = json.load(open(man_path))
    desc = step_args.arg_listing(l1)
    resid = step_args.residents(specs, args, VL)
    res_interp = {k: v.copy() for k, v in resid.items()}
    t0 = time.time()
    rt = runtime.Runtime(man, {k: v.copy() for k, v in resid.items()}, a.asm)
    run_cycles = timing.calibrate(rt)
    rt = runtime.Runtime(man, {k: v.copy() for k, v in resid.items()}, a.asm)
    stamp["load_iss_s"] = round(time.time() - t0, 1)
    steps = []
    for p_, t in enumerate(toks):
        args.update(step_inputs(p_, t))
        la = step_args.l1_args(desc, args, VL, lambda r_: list(range(p_ + 1)))
        t1 = time.time()
        got, cyc = rt.step(la, [int(args["slots"][0])])
        iss_s = time.time() - t1
        lg = step_args.logits_of(got, R, s.vocab, VL)[0]
        rec = {"pos": p_, "token": t, "cycles": cyc, "iss_s": round(iss_s, 1),
               "hf_max_diff": float(np.abs(lg - hf_logits[p_]).max()),
               "hf_greedy": int(lg.argmax()) == int(hf_logits[p_].argmax())}
        if not a.no_interp:
            t1 = time.time()
            want = tile_interp.run(l1, res_interp, la)
            rec["interp_s"] = round(time.time() - t1, 1)
            rec["bit_identical"] = all(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, want))
        steps.append(rec)
        print(json.dumps(rec), flush=True)
    rep = {"model": os.path.basename(a.model.rstrip("/")), "layers": s.layers, "profile": a.profile,
           "chips": man["chips"], "instructions": sum(ch["instructions"] for ch in man["chip"]),
           "l1_ops": l1.count("\n"), "run_cycles": run_cycles, "timing_table": man.get("timing_table"), "steps": steps,
           "seconds": stamp}
    if not a.no_interp:
        pools = rt.pools()
        rep["pools_bit_identical"] = all(np.array_equal(pools[k].view(np.uint8), res_interp[k].view(np.uint8))
                                         for k in pools)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("steps", "timing_table")}, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
