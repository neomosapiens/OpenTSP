"""Qwen3.5 on OpenTSP through the general compiler, real weights: the step function -> tspc.fx -> tspc-lower-general
-> tspc-sched --system (as many chips as it needs) -> the ISS, token by token (R = 1), the state pools and KV pools
carried in SRAM from step to step.

Per step: ISS logits and (after the last step) every pool bit-identical to the L1 interpreter; the logits against HF
Transformers' fp32 decode (greedy agreement, largest difference). `--layers N` keeps the first N layers (a real-weight
slice; the final norm and the tied LM head stay).

usage: qwen35_system_check.py --model DIR --layers 4 --tspc-opt .. --tspc-sched .. --asm .. [--tokens ..]
"""
import tempfile
import argparse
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
from qwen35_check import rope_rows  # noqa: E402
from tspc import fx, machine, runtime, step_args, tile_interp, timing  # noqa: E402
from opentsp_models import qwen3_5 as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", default="760,6722,314,9625")
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--profile", default="ref")
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "q35sys"))
    ap.add_argument("--no-interp", action="store_true", help="skip the L1 interpreter (HF comparison only)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = machine.use(a.profile)
    VL = m.vlanes
    os.makedirs(a.work, exist_ok=True)
    stamp = {}
    full = json.load(open(os.path.join(a.model, "config.json")))
    tc = dict(full["text_config"])
    tc["num_hidden_layers"] = a.layers
    tc["layer_types"] = tc["layer_types"][:a.layers]
    c = Q.Config({**full, "text_config": tc})
    # weights (the language model's tensors only)
    t0 = time.time()
    from safetensors.torch import load_file
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    keep = {f"model.language_model.layers.{l}." for l in range(a.layers)}
    sd = {}
    for f in sorted(set(idx.values())):
        part = load_file(os.path.join(a.model, f))
        for k, v in part.items():
            if k.startswith("model.language_model.") and ("layers." not in k or any(k.startswith(p) for p in keep)):
                sd[k] = v
    W = {k: v.numpy() if v.dtype != torch.bfloat16 else v.float().numpy() for k, v in Q.weights_from(sd, c).items()}
    stamp["load_s"] = round(time.time() - t0, 1)
    # HF reference (fp32, its own caches)
    t0 = time.time()
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    tc["tie_word_embeddings"] = full.get("tie_word_embeddings", True)
    hf = M.Qwen3_5ForCausalLM(Qwen3_5TextConfig(**tc)).float().eval()
    hf.load_state_dict({k.replace("model.language_model.", "model."): v.float() for k, v in sd.items()}, strict=False)
    hf.lm_head.weight = hf.model.embed_tokens.weight
    toks = [int(t) for t in a.tokens.split(",")]
    with torch.no_grad():
        past, rows = None, []
        for p_, t in enumerate(toks):
            o = hf(torch.tensor([[t]]), past_key_values=past, use_cache=True, position_ids=torch.tensor([[p_]]))
            past = o.past_key_values
            rows.append(o.logits[0, -1].float().numpy())
    hf_logits = np.stack(rows)
    del hf, sd
    stamp["hf_s"] = round(time.time() - t0, 1)
    # L0 -> L1 -> the system
    R, P, S, SS = 1, 4, 64, 2
    specs = Q.arg_specs(c, R, P, S, SS)
    NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}

    def step_inputs(p_, t):
        cq, sq = rope_rows(c, p_, c.H)
        ck, sk = rope_rows(c, p_, c.Hkv)
        return {"x": W["wte"][t].astype(np.float32)[None], "rope_cos_q": cq.numpy()[None], "rope_sin_q": sq.numpy()[None],
                "rope_cos_k": ck.numpy()[None], "rope_sin_k": sk.numpy()[None], "pos": np.array([p_], np.int32),
                "slots": np.array([p_], np.int32), "tables": np.arange(P, dtype=np.int32)[None],
                "lens": np.array([p_ + 1], np.int32), "sslots": np.array([1], np.int32)}
    args = dict(step_inputs(0, toks[0]))
    for name, shape, dt, role in specs:
        if role == "state":
            args[name] = np.zeros(shape, NP[dt])
        elif role == "weight":
            args[name] = W[name].astype(NP[dt])
    t0 = time.time()
    l0 = fx.module(Q.Step(c, R, P, S, SS, f16=True), specs, [torch.from_numpy(np.ascontiguousarray(args[n])) for n, *_ in specs],
                   name="qwen35")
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
                    "--manifest", man_path, "--ots-asm", a.asm, f"--machine={a.profile}"], check=True)
    stamp["tspc_sched_s"] = round(time.time() - t0, 1)
    man = json.load(open(man_path))
    desc = step_args.arg_listing(l1)
    res = step_args.residents(specs, args, VL)
    res_interp = {k: v.copy() for k, v in res.items()}
    t0 = time.time()
    rt = runtime.Runtime(man, {k: v.copy() for k, v in res.items()}, a.asm)
    run_cycles = timing.calibrate(rt)
    rt = runtime.Runtime(man, {k: v.copy() for k, v in res.items()}, a.asm)
    stamp["load_iss_s"] = round(time.time() - t0, 1)
    steps = []
    for p_, t in enumerate(toks):
        args.update(step_inputs(p_, t))
        la = step_args.l1_args(desc, args, VL, lambda r_: list(range(p_ + 1)))
        t1 = time.time()
        got, cyc = rt.step(la, [int(args["slots"][0])])
        iss_s = time.time() - t1
        lg = step_args.logits_of(got, R, c.vocab, VL)[0]
        rec = {"pos": p_, "token": t, "cycles": cyc, "iss_s": round(iss_s, 1),
               "hf_max_diff": float(np.abs(lg - hf_logits[p_]).max()), "hf_greedy": int(lg.argmax()) == int(hf_logits[p_].argmax())}
        if not a.no_interp:
            t1 = time.time()
            want = tile_interp.run(l1, res_interp, la)
            rec["interp_s"] = round(time.time() - t1, 1)
            rec["bit_identical"] = all(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, want))
        steps.append(rec)
        print(json.dumps(rec), flush=True)
    rep = {"model": os.path.basename(a.model.rstrip("/")), "layers": a.layers, "types": c.types, "profile": a.profile,
           "chips": man["chips"], "instructions": sum(ch["instructions"] for ch in man["chip"]),
           "l1_ops": l1.count("\n"), "run_cycles": run_cycles, "timing_table": man.get("timing_table"), "steps": steps,
           "seconds": stamp}
    if not a.no_interp:
        pools = rt.pools()
        rep["pools_bit_identical"] = all(np.array_equal(pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in pools)
    print(json.dumps({k: v for k, v in rep.items() if k != "steps"}, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
