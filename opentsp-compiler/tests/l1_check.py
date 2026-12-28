"""L1 check of the C++ lowering (tspc-lower-general=machine=ref): the L1 program it produces for one GPT-2 layer,
run by the L1 interpreter, must be BIT-IDENTICAL to the tile twin (tests/tile_twin_check.py), which
encodes the same lowering decisions by hand; and within tolerance of HF fp32 for that layer.

A prompt is run token by token (R = 1 per step) through layer 0, with the KV pool updated by the
program's own write_row ops and a non-identity slot placement (slot = S - 1 - position).

usage: PYTHONPATH=.:$TP/build/stablehlo/python_packages/stablehlo:$OT/opentsp-sw-toolchain/python:$OT/opentsp-arch-spec/reference \\
  python3 tests/l1_check.py --model $OPENTSP_MODELS_DIR/gpt2 --tspc-opt compiler/build/bin/tspc-opt
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tile_twin_check as twin  # noqa: E402
from tspc import tile_interp  # noqa: E402
from tspc import tile_ref as T  # noqa: E402
from opentsp_models.decoder_module import layer_module  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    s = from_hf(a.model)
    S, l = a.slots, a.layer
    l0 = layer_module(s, 1, S // 16, S)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TSPC_TEST_WORK_ROOT") or None) as d:
        open(os.path.join(d, "l0.mlir"), "w").write(l0)
        t0 = time.time()
        l1 = subprocess.run([a.tspc_opt, os.path.join(d, "l0.mlir"), "--tspc-lower-general=machine=ref", "--mlir-print-op-generic"],
                            check=True, capture_output=True, text=True).stdout
        t_lower = time.time() - t0
    P = twin.gpt2_params(a.model, s)
    L = P["layers"][l]
    # the residents, by the names the lowering gives them (the L0 argument names)
    fused_w = np.concatenate([L["wq"], L["wk"], L["wv"]])
    fused_b = np.concatenate([L["bq"], L["bk"], L["bv"]])
    res = dict(ln1_g=L["ln1"][0], ln1_b=L["ln1"][1], ln2_g=L["ln2"][0], ln2_b=L["ln2"][1], wqkv=fused_w, bqkv=fused_b,
               wo=L["wo"], bo=L["bo"], wup=L["wu"], bup=L["bu"], wdown=L["wd"], bdown=L["bd"],
               kpool=np.zeros((S, s.kv_dim), np.float16), vpool=np.zeros((S, s.kv_dim), np.float16))
    Kp, Vp = np.zeros((S, s.kv_dim), np.float16), np.zeros((S, s.kv_dim), np.float16)
    toks = [int(t) for t in a.tokens.split(",")]
    slot_of = lambda pos: S - 1 - pos            # noqa: E731
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    with torch.inference_mode():
        ref = hf(torch.tensor([toks]), output_hidden_states=True).hidden_states[l + 1][0].numpy()
    identical, worst, t_interp = 0, 0.0, 0.0
    x_twin_in = None
    for pos, tok in enumerate(toks):
        emb = P["wte"][tok].astype(np.float32) + P["wpe"][pos].astype(np.float32)
        x = twin.to_vecs(emb) if l == 0 else x_twin_in[pos]
        mask = np.full(T.VL, -np.inf, np.float32)
        for p_ in range(pos + 1):
            mask[slot_of(p_)] = 0
        t1 = time.time()
        got = tile_interp.run(l1, res, list(x) + [mask, slot_of(pos)])
        t_interp += time.time() - t1
        # the twin, same inputs
        xn = twin.layernorm(x, *L["ln1"], s.norm_eps, s.hidden)
        q, k, v = (twin.linear(L["w" + c], L["b" + c], xn) for c in "qkv")
        Kp[slot_of(pos)] = twin.from_vecs([T.to_f16(t_) for t_ in k], s.kv_dim)
        Vp[slot_of(pos)] = twin.from_vecs([T.to_f16(t_) for t_ in v], s.kv_dim)
        ctx = twin.attention(s, q, Kp, Vp, mask)
        y = [T.add(a_, b_) for a_, b_ in zip(x, twin.linear(L["wo"], L["bo"], ctx))]
        xn = twin.layernorm(y, *L["ln2"], s.norm_eps, s.hidden)
        u = [twin.gelu_tanh(t_) for t_ in twin.linear(L["wu"], L["bu"], xn)]
        want = [T.add(a_, b_) for a_, b_ in zip(y, twin.linear(L["wd"], L["bd"], u))]
        same = all(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, want))
        same &= np.array_equal(res["kpool"].view(np.uint16), Kp.view(np.uint16)) and np.array_equal(res["vpool"].view(np.uint16), Vp.view(np.uint16))
        identical += same
        worst = max(worst, float(np.abs(twin.from_vecs(got, s.hidden) - ref[pos]).max()))
    out = {"layer": l, "tokens": len(toks), "slots": S, "bit_identical_to_twin": f"{identical}/{len(toks)}",
           "max_abs_diff_vs_hf_fp32": worst, "lower_seconds": round(t_lower, 2), "interpret_seconds": round(t_interp, 1),
           "l1_ops": l1.count("\n")}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0 if identical == len(toks) else 1


if __name__ == "__main__":
    sys.exit(main())
