"""Tile numerics pre-check: the GPT-2-family layer expressed only in tsp_tile (L1) semantics
(`tspc.tile_ref`), with the lowering decisions the C++ pass will implement, against HF fp32.

Numerical lowering rules checked here:
- a row of n features = ceil(n/320) vectors; padding lanes stay +0;
- linear: inputs rounded to f16, 160 x 320 MXM blocks, block partials added in f32 in ascending
  input-block order, two 160-row blocks packed into one 320-lane vector (shift by 160), bias last;
- LayerNorm: lanewise sum of the row's vectors, then reduce_bcast; padding re-zeroed by a lane mask;
- attention over the whole pool (S <= 320 slots) with the host's additive mask: scores from the K
  pool installed as weights (one ABC per head on a head-masked f16 query), scale 1/8 (exact),
  softmax with reduce_bcast(max/add), reciprocal = rsqrt(z * z), probabilities expanded to their
  head's lanes by one-hot MXM products (f16), context accumulated on the VXM over the V rows in
  ascending slot order;
- KV rows written (f16) before the attention reads the pool.

The tile twin runs a prompt token by token (R = 1 per step) through all layers and the head, and
compares each layer's hidden state and the logits with HF fp32.

usage: PYTHONPATH=.:$OT/opentsp-sw-toolchain/python:$OT/opentsp-arch-spec/reference \\
         python3 tests/tile_twin_check.py --model $OPENTSP_MODELS_DIR/gpt2 \\
           --max-abs-logit LIMIT --max-abs-hidden LIMIT
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tspc import tile_ref as T  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402

VL = T.VL


def chunks(n):
    return [(o, min(VL, n - o)) for o in range(0, n, VL)]


def to_vecs(a):
    return [T.vec(a[o:o + n]) for o, n in chunks(len(a))]


def from_vecs(vs, n):
    return np.concatenate([v[:m] for v, (_, m) in zip(vs, chunks(n))])


def lane_mask(n):
    """Constant 1.0 on lanes < n, 0 elsewhere (to re-zero padding)."""
    return T.vec(np.ones(n, np.float32))


def linear(W, b, xs):
    """W [o, i] f16, b [o] f32 or None, xs: vectors of the i inputs -> vectors of the o outputs."""
    o_dim, i_dim = W.shape
    x16 = [T.to_f16(x) for x in xs]
    ins = chunks(i_dim)
    out = []
    for oo, on in chunks(o_dim):
        halves = []
        for ho in (0, 160):
            if ho >= on:
                break
            rows = slice(oo + ho, oo + min(on, ho + 160))
            acc = None
            for k, (io, inn) in enumerate(ins):
                part = T.matvec(W[rows, io:io + inn], x16[k])
                acc = part if acc is None else T.add(acc, part)
            halves.append(acc)
        y = halves[0] if len(halves) == 1 else T.add(halves[0], T.shift(halves[1], 160))
        if b is not None:
            y = T.add(y, T.vec(b[oo:oo + on]))
        out.append(y)
    return out


def layernorm(xs, g, beta, eps, n):
    s = xs[0]
    for v in xs[1:]:
        s = T.add(s, v)
    tot = T.reduce_bcast("add", s)
    inv_n = np.full(VL, np.float32(1.0 / n))
    mean = T.mul(tot, inv_n)
    ds = [T.mul(T.sub(x, mean), lane_mask(m)) for x, (_, m) in zip(xs, chunks(n))]
    sq = T.mul(ds[0], ds[0])
    for d in ds[1:]:
        sq = T.add(sq, T.mul(d, d))
    var = T.mul(T.reduce_bcast("add", sq), inv_n)
    r = T.rsqrt(T.add(var, np.full(VL, np.float32(eps))))
    gs, bs = to_vecs(g), (to_vecs(beta) if beta is not None else None)
    out = []
    for k, d in enumerate(ds):
        y = T.mul(T.mul(d, r), gs[k])
        out.append(T.add(y, bs[k]) if bs is not None else y)
    return out


def gelu_tanh(x):
    c0, c1 = np.full(VL, np.float32(math.sqrt(2 / math.pi))), np.full(VL, np.float32(0.044715))
    half, one = np.full(VL, np.float32(0.5)), np.full(VL, np.float32(1.0))
    x3 = T.mul(T.mul(x, x), x)
    inner = T.mul(c0, T.add(x, T.mul(c1, x3)))
    return T.mul(T.mul(half, x), T.add(one, T.tanh(inner)))


def attention(s, qs, Kp, Vp, mask):
    """qs: query vectors (q_dim features); Kp, Vp [S, kv_dim] f16 pools; mask: additive mask vector
    (S lanes: 0 or -inf; lanes >= S: -inf). MHA (kv_heads = heads)."""
    S, D, H = Kp.shape[0], s.head_dim, s.heads
    assert S <= VL and s.kv_heads == H
    probs = []
    for h in range(H):
        k, o = (h * D) // VL, (h * D) % VL
        hm = np.zeros(VL, np.float32)
        hm[o:o + D] = 1
        qh16 = T.to_f16(T.mul(qs[k], hm))
        cols = slice(VL * k, VL * k + min(VL, s.kv_dim - VL * k))
        blocks = [T.matvec(Kp[b:b + 160, cols], qh16) for b in range(0, S, 160)]
        sv = blocks[0] if len(blocks) == 1 else T.add(blocks[0], T.shift(blocks[1], 160))
        sv = T.mul(sv, np.full(VL, np.float32(D ** -0.5)))
        sm = T.add(sv, mask)
        m = T.reduce_bcast("max", sm)
        e = T.exp(T.sub(sm, m))
        z = T.reduce_bcast("add", e)
        inv = T.rsqrt(T.mul(z, z))
        probs.append(T.mul(e, inv))
    pr = np.stack(probs)                                   # [H, VL]
    ctx = []
    for k, (do, dn) in enumerate(chunks(s.q_dim)):
        head_of = (do + np.arange(dn)) // D
        acc = T.zeros()
        for slot in range(S):
            # the one-hot MXM expansion: lane j of y = f16(p_{head(do + j)}[slot]), exactly
            y = T.zeros()
            y[:dn] = pr[head_of, slot].astype(np.float16).astype(np.float32)
            acc = T.add(acc, T.mul(y, T.to_f32(T.vec(Vp[slot, do:do + dn], "f16"))))
        ctx.append(acc)
    return ctx


def gpt2_params(path, s):
    from safetensors.numpy import load_file
    raw = {k.removeprefix("transformer."): v for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
    f16 = lambda a: a.astype(np.float16)   # noqa: E731
    layers = []
    for l in range(s.layers):
        p = f"h.{l}."
        qkv_w, qkv_b = raw[p + "attn.c_attn.weight"].T, raw[p + "attn.c_attn.bias"]
        layers.append(dict(
            ln1=(raw[p + "ln_1.weight"], raw[p + "ln_1.bias"]), ln2=(raw[p + "ln_2.weight"], raw[p + "ln_2.bias"]),
            wq=f16(qkv_w[:s.q_dim]), wk=f16(qkv_w[s.q_dim:s.q_dim + s.kv_dim]), wv=f16(qkv_w[s.q_dim + s.kv_dim:]),
            bq=qkv_b[:s.q_dim], bk=qkv_b[s.q_dim:s.q_dim + s.kv_dim], bv=qkv_b[s.q_dim + s.kv_dim:],
            wo=f16(raw[p + "attn.c_proj.weight"].T), bo=raw[p + "attn.c_proj.bias"],
            wu=f16(raw[p + "mlp.c_fc.weight"].T), bu=raw[p + "mlp.c_fc.bias"],
            wd=f16(raw[p + "mlp.c_proj.weight"].T), bd=raw[p + "mlp.c_proj.bias"]))
    return dict(wte=f16(raw["wte.weight"]), wpe=f16(raw["wpe.weight"]), lnf=(raw["ln_f.weight"], raw["ln_f.bias"]), layers=layers)


def check_result(result, logit_limit, hidden_limit, token_fraction):
    """Enforce caller-selected fixture bounds; this does not measure model quality."""
    if (not all(math.isfinite(x) and x >= 0 for x in (logit_limit, hidden_limit))
            or not math.isfinite(token_fraction) or not 0 <= token_fraction <= 1):
        raise ValueError("finite nonnegative accuracy bounds and token fraction in [0, 1] required")
    count = result["tokens"]
    agree, total = map(int, result["argmax_agree"].split("/"))
    hidden = result["max_abs_hidden_diff_per_layer"]
    logit = result["max_abs_logit_diff"]
    if (count <= 0 or total != count or not 0 <= agree <= total or not hidden
            or not math.isfinite(logit) or logit > logit_limit
            or any(not math.isfinite(value) or value > hidden_limit for value in hidden)
            or agree / total < token_fraction):
        raise AssertionError("tile twin failed the selected numerical/token-agreement bounds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-abs-logit", type=float, required=True, help="fixture absolute logit error limit")
    ap.add_argument("--max-abs-hidden", type=float, required=True, help="fixture absolute hidden error limit")
    ap.add_argument("--min-token-agreement", type=float, default=1.0,
                    help="fixture next-token agreement fraction (not a model-quality metric)")
    a = ap.parse_args()
    if not __debug__:
        ap.error("tile twin requires assertions")
    toks = [int(t) for t in a.tokens.split(",") if t.strip()]
    if not toks or len(toks) > a.slots or not 0 < a.slots <= VL:
        ap.error("require nonempty tokens and token count <= slots <= VL")
    s = from_hf(a.model)
    P = gpt2_params(a.model, s)
    S, h = a.slots, s.hidden
    Kp = [np.zeros((S, s.kv_dim), np.float16) for _ in range(s.layers)]
    Vp = [np.zeros((S, s.kv_dim), np.float16) for _ in range(s.layers)]
    slot_of = lambda pos: S - 1 - pos            # noqa: E731  (a non-identity placement of the request's slots)
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    with torch.inference_mode():
        out = hf(torch.tensor([toks]), output_hidden_states=True)
    ref_h = [hs[0].numpy() for hs in out.hidden_states]          # [layers + 1] x [n, h]; last = after ln_f
    ref_logits = out.logits[0].numpy()
    t0 = time.time()
    worst = np.zeros(s.layers)
    agree, worst_logit = 0, 0.0
    for pos, tok in enumerate(toks):
        x = to_vecs(P["wte"][tok].astype(np.float32) + P["wpe"][pos].astype(np.float32))   # host embedding (f32 add)
        mask = np.full(VL, -np.inf, np.float32)
        for p_ in range(pos + 1):
            mask[slot_of(p_)] = 0
        for l, L in enumerate(P["layers"]):
            xn = layernorm(x, *L["ln1"], s.norm_eps, h)
            q = linear(L["wq"], L["bq"], xn)
            k = linear(L["wk"], L["bk"], xn)
            v = linear(L["wv"], L["bv"], xn)
            Kp[l][slot_of(pos)] = from_vecs([T.to_f16(t) for t in k], s.kv_dim)
            Vp[l][slot_of(pos)] = from_vecs([T.to_f16(t) for t in v], s.kv_dim)
            ctx = attention(s, q, Kp[l], Vp[l], mask)
            x = [T.add(a_, b_) for a_, b_ in zip(x, linear(L["wo"], L["bo"], ctx))]
            xn = layernorm(x, *L["ln2"], s.norm_eps, h)
            u = [gelu_tanh(t) for t in linear(L["wu"], L["bu"], xn)]
            x = [T.add(a_, b_) for a_, b_ in zip(x, linear(L["wd"], L["bd"], u))]
            ref = ref_h[l + 1][pos] if l + 1 < s.layers else None
            if ref is not None:
                delta = np.abs(from_vecs(x, h) - ref)
                if not np.isfinite(delta).all():
                    raise AssertionError(f"nonfinite hidden error at layer {l}, token {pos}")
                worst[l] = max(worst[l], float(delta.max()))
        xf = layernorm(x, *P["lnf"], s.norm_eps, h)
        delta = np.abs(from_vecs(xf, h) - ref_h[-1][pos])
        if not np.isfinite(delta).all():
            raise AssertionError(f"nonfinite final hidden error at token {pos}")
        worst[-1] = max(worst[-1], float(delta.max()))
        logits = from_vecs(linear(P["wte"], None, xf), s.vocab)
        agree += int(np.argmax(logits) == np.argmax(ref_logits[pos]))
        delta = np.abs(logits - ref_logits[pos])
        if not np.isfinite(delta).all():
            raise AssertionError(f"nonfinite logit error at token {pos}")
        worst_logit = max(worst_logit, float(delta.max()))
    res = {"model": a.model, "tokens": len(toks), "slots": S, "argmax_agree": f"{agree}/{len(toks)}",
           "max_abs_logit_diff": worst_logit, "max_abs_hidden_diff_per_layer": [float(w) for w in worst],
           "seconds": round(time.time() - t0, 1)}
    res["criteria"] = {"max_abs_logit": a.max_abs_logit, "max_abs_hidden": a.max_abs_hidden,
                       "min_token_agreement": a.min_token_agreement, "model_quality": "not_measured"}
    check_result(res, a.max_abs_logit, a.max_abs_hidden, a.min_token_agreement)
    res["passed"] = True
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
