"""L0 check: the L0 StableHLO step of a real model, run by StableHLO's reference interpreter, against
the PyTorch fp32 reference (HF Transformers).

A prompt is prefilled as one step of R = len(prompt) rows (slots 0..R-1, row r sees r + 1 slots),
then one decode step of R = 1 continues from the returned pools. The logits of both steps are
compared with the reference's: greedy argmax agreement and the largest absolute logit difference.

The pools use a page table that is not the identity (pages in reverse order), so the composites'
page-table indexing is exercised, not just a contiguous prefix.

usage (vLLM venv python for torch/transformers + the StableHLO python package):
  PYTHONPATH=$TP/build/stablehlo/python_packages/stablehlo:. \\
    python3 tests/l0_check.py --model $OPENTSP_MODELS_DIR/gpt2 [--layers 2]
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opentsp_models.decoder_module import PAGE, step_module, weight_args  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402


def gpt2_weights(path, s):
    """HF GPT-2 safetensors -> the step's weight arguments (Conv1D [in, out] transposed to [out, in])."""
    from safetensors.numpy import load_file
    raw = {k.removeprefix("transformer."): v for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
    L = s.layers
    st = lambda fmt, tr=False, dt=np.float32: np.stack([(raw[fmt.format(l)].T if tr else raw[fmt.format(l)]).astype(dt)  # noqa: E731
                                                       for l in range(L)])
    w = dict(wte=raw["wte.weight"].astype(np.float16), wpe=raw["wpe.weight"].astype(np.float16),
             ln1_g=st("h.{}.ln_1.weight"), ln1_b=st("h.{}.ln_1.bias"), ln2_g=st("h.{}.ln_2.weight"), ln2_b=st("h.{}.ln_2.bias"),
             wqkv=st("h.{}.attn.c_attn.weight", True, np.float16), bqkv=st("h.{}.attn.c_attn.bias"),
             wo=st("h.{}.attn.c_proj.weight", True, np.float16), bo=st("h.{}.attn.c_proj.bias"),
             wup=st("h.{}.mlp.c_fc.weight", True, np.float16), bup=st("h.{}.mlp.c_fc.bias"),
             wdown=st("h.{}.mlp.c_proj.weight", True, np.float16), bdown=st("h.{}.mlp.c_proj.bias"),
             lnf_g=raw["ln_f.weight"].astype(np.float32), lnf_b=raw["ln_f.bias"].astype(np.float32))
    return [np.ascontiguousarray(w[n]) for n, _, _ in weight_args(s)]


def interpret(module_text, args):
    from mlir import ir
    from mlir.dialects import stablehlo
    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        m = ir.Module.parse(module_text)
        assert m.operation.verify()
        attrs = [ir.DenseElementsAttr.get(a) for a in args]
        out = stablehlo.eval_module(m, attrs)
        return [np.array(o) for o in out]


def reference_logits(path, tokens, layers):
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    if layers < hf.config.n_layer:
        hf.transformer.h = hf.transformer.h[:layers]
    with torch.inference_mode():
        return hf(torch.tensor([tokens])).logits[0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (0: all)")
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")   # "The capital of France is Paris. The"
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    s = from_hf(a.model)
    if a.layers:
        s = dataclasses.replace(s, layers=a.layers)
    toks = [int(x) for x in a.tokens.split(",")]
    n = len(toks)
    P = (n + 1 + PAGE - 1) // PAGE + 1          # room for the decode token; one spare page
    S = P * PAGE
    pages = list(range(P))[::-1]               # a non-identity page table
    slot = lambda p: pages[p // PAGE] * PAGE + p % PAGE   # noqa: E731
    W = gpt2_weights(a.model, s)              # stacks the first s.layers layers
    kpool = np.zeros((s.layers, S, s.kv_heads, s.head_dim), np.float16)
    vpool = np.zeros_like(kpool)
    t0 = time.time()
    # prefill: R = n rows
    pre = step_module(s, n, P, S)
    args = [np.array(toks, np.int32), np.arange(n, dtype=np.int32), np.array([slot(p) for p in range(n)], np.int32),
            np.tile(np.array(pages, np.int32), (n, 1)), np.arange(1, n + 1, dtype=np.int32), kpool, vpool] + W
    logits_pre, kpool, vpool = interpret(pre, args)
    t1 = time.time()
    # decode: R = 1, the reference's greedy token
    ref = reference_logits(a.model, toks + [int(np.argmax(logits_pre[-1]))], s.layers)
    nxt = int(np.argmax(logits_pre[-1]))
    dec = step_module(s, 1, P, S)
    args = [np.array([nxt], np.int32), np.array([n], np.int32), np.array([slot(n)], np.int32),
            np.array([pages], np.int32), np.array([n + 1], np.int32), kpool, vpool] + W
    logits_dec, _, _ = interpret(dec, args)
    t2 = time.time()
    got = np.concatenate([logits_pre, logits_dec])
    diff = np.abs(got - ref)
    agree = int((got.argmax(-1) == ref.argmax(-1)).sum())
    res = {"model": a.model, "layers": s.layers, "rows": n + 1, "argmax_agree": f"{agree}/{n + 1}",
           "max_abs_logit_diff": float(diff.max()), "mean_abs_logit_diff": float(diff.mean()),
           "ref_logit_range": [float(ref.min()), float(ref.max())],
           "interpret_seconds": {"prefill": round(t1 - t0, 1), "decode": round(t2 - t1, 1)},
           "module_lines": {"prefill": len(pre.splitlines()), "decode": len(dec.splitlines())}}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if agree == n + 1 else 1


if __name__ == "__main__":
    sys.exit(main())
