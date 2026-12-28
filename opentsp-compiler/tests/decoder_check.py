"""Full decoder check of L1: the whole GPT-2 decoder (opentsp_models.decoder_module, lowered by tspc-opt) run by the L1
interpreter, one token at a time with the KV pools carried from step to step, against HF Transformers fp32.

Per position: the greedy token agreement and the largest absolute logit difference. The embedding is the host's
(wte[token] + wpe[position], f16 tables added in f32), as in the runtime. Also writes the L1 module and the residents
it needs, so the multi-chip ISS check (system_check.py) can reuse them.

usage: decoder_check.py --model .../gpt2 --tspc-opt TSPC_OPT [--tokens ...] [--slots 256]
"""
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
import tile_twin_check as twin  # noqa: E402  (from_vecs)
from opentsp_models import weights  # noqa: E402
from tspc import tile_interp  # noqa: E402
from tspc import tile_ref as T  # noqa: E402
from opentsp_models.decoder_module import decoder_module  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402


def residents_of(model, s, S):
    """The resident tensors of the decoder module, by symbol, and the host's embedding tables (opentsp_models.weights)."""
    return weights.residents(model, s, S)


WINDOW = 0       # paged attention's window in pages (set by the harness from --window)


def step_args(s, embed, tok, pos, slot_of):
    """The L1 arguments of one row: its row data (x, and the rope rows) as 320-lane vectors, with paged attention the
    window's one-hot vectors and slots, then the mask and the slot."""
    mask = np.full(T.VL, -np.inf, np.float32)
    seen = [slot_of(p_) for p_ in range(pos + 1)]
    mask[seen] = 0
    vecs = [v for a in weights.row_inputs(s, embed, tok, pos) for v in weights.to_vecs(a)]
    if WINDOW:
        oh, ws = weights.window_args(seen, WINDOW)
        vecs += oh + ws
    return vecs + [mask, slot_of(pos)]


def tokens_of(model, a):
    if a.prompt:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model).encode(a.prompt)
    return [int(t) for t in a.tokens.split(",")]


def wave_args(s, embed, rows, slot_of):
    """The L1 arguments of a wave: rows = [(token, position)] (row r sees positions <= its own); per row its vectors,
    its mask, its slot."""
    out, slots = [], []
    for tok, pos in rows:
        a = step_args(s, embed, tok, pos, slot_of)
        out += a
        slots.append(a[-1])
    return out, slots


def lower(model, tspc_opt, S, R=1, window=0):
    s = from_hf(model)
    from tspc import machine
    flag = machine.lower_flag(window)
    return s, subprocess.run([tspc_opt, flag, "--mlir-print-op-generic", "-"], input=decoder_module(s, R, S // 16, S),
                             check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tokens", default="464,3290,286,4881,318,6342,13,383")
    ap.add_argument("--prompt", default="", help="tokenized with the model's tokenizer (instead of --tokens)")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    S = a.slots
    toks = tokens_of(a.model, a)
    slot_of = lambda p: S - 1 - p             # noqa: E731
    s, l1 = lower(a.model, a.tspc_opt, S)
    res, embed = residents_of(a.model, s, S)
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    with torch.inference_mode():
        ref = hf(torch.tensor([toks])).logits[0].numpy()
    rows, t0 = [], time.time()
    for pos, tok in enumerate(toks):
        out = tile_interp.run(l1, res, step_args(s, embed, tok, pos, slot_of))   # updates the pools in res
        logits = twin.from_vecs(out, s.vocab)
        d = float(np.abs(logits - ref[pos]).max())
        rows.append(dict(pos=pos, argmax=int(logits.argmax()), ref_argmax=int(ref[pos].argmax()), max_abs_diff=round(d, 5)))
        print(rows[-1], f"{time.time() - t0:.0f} s", flush=True)
    report = dict(model=os.path.basename(a.model), slots=S, l1_ops=l1.count("\n"), tokens=toks, positions=rows,
                  argmax_agree=sum(r["argmax"] == r["ref_argmax"] for r in rows), of=len(rows),
                  max_abs_diff=max(r["max_abs_diff"] for r in rows), seconds=round(time.time() - t0))
    print(json.dumps({k: v for k, v in report.items() if k != "positions"}))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    return 0 if report["argmax_agree"] == report["of"] else 1


if __name__ == "__main__":
    sys.exit(main())
