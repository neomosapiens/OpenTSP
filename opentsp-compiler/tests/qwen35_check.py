"""The Qwen3.5 step function (opentsp_models.qwen3_5) against HF Transformers' Qwen3_5ForCausalLM, teacher-forced decode.

HF runs the tokens one at a time with its own caches (conv state, recurrent state, KV); the step function runs the
same tokens one row per step over its slot pools and paged KV pools, with host-computed RoPE rows and the host's
embedding. Reported per step: the largest logit difference and greedy agreement, for the fp32 step function
(semantics) and the f16-operand one (what the TSP computes).

usage: qwen35_check.py --tiny | --model DIR [--layers N] [--tokens ...]
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opentsp_models import qwen3_5 as Q  # noqa: E402

TINY = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=1, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, full_attention_interval=4,
            rms_norm_eps=1e-6, tie_word_embeddings=True, max_position_embeddings=512,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25})


def rope_rows(c, pos, heads):
    """cos, sin [heads, D] of position pos: rotate-half on the first rotary features (sin's sign folded in), identity
    beyond."""
    rd = c.rotary
    inv = 1.0 / (c.theta ** (torch.arange(0, rd, 2, dtype=torch.float64) / rd))
    ang = pos * inv
    cos = torch.ones(c.D, dtype=torch.float64)
    sin = torch.zeros(c.D, dtype=torch.float64)
    cos[:rd // 2], cos[rd // 2:rd] = torch.cos(ang), torch.cos(ang)
    sin[:rd // 2], sin[rd // 2:rd] = -torch.sin(ang), torch.sin(ang)
    return cos.float()[None].expand(heads, c.D), sin.float()[None].expand(heads, c.D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--layers", type=int, default=0, help="keep the first N layers (a real-weight slice)")
    ap.add_argument("--tokens", default="5,17,42,99,3,200,7,11,13,19,23,29")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    if a.tiny:
        cfg = Qwen3_5TextConfig(**TINY)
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
                if p.dim() == 2 and "conv" not in n:   # matrices f16-representable (the step function stores f16;
                    p.copy_(p.half().float())         # real checkpoints are bf16, exact in f16)
        c = Q.Config(json.loads(cfg.to_json_string()))
        prefix = "model."
    else:
        full = json.load(open(os.path.join(a.model, "config.json")))
        tc = dict(full["text_config"])
        if a.layers:
            tc["num_hidden_layers"] = a.layers
            tc["layer_types"] = tc["layer_types"][:a.layers]
        tc["tie_word_embeddings"] = full.get("tie_word_embeddings", True)
        cfg = Qwen3_5TextConfig(**tc)
        hf = M.Qwen3_5ForCausalLM(cfg).float().eval()
        from safetensors.torch import load_file
        idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        sd = {}
        for f in sorted(set(idx.values())):
            part = load_file(os.path.join(a.model, f))
            sd.update({k.replace("model.language_model.", "model."): v for k, v in part.items()
                       if k.startswith("model.language_model.")})
        missing = hf.load_state_dict({k: v.float() for k, v in sd.items() if k in hf.state_dict()}, strict=False)
        print("missing:", [m for m in missing.missing_keys if "lm_head" not in m][:5])
        if cfg.tie_word_embeddings:
            hf.lm_head.weight = hf.model.embed_tokens.weight
        c = Q.Config({**full, "text_config": tc})
        prefix = "model."
    toks = [int(t) for t in a.tokens.split(",")]
    sd = hf.state_dict()
    W = Q.weights_from(sd, c, prefix=prefix)
    # HF, teacher-forced with its caches
    with torch.no_grad():                         # token by token with HF's caches (its recurrent decode path)
        past, rows = None, []
        for p_, t in enumerate(toks):
            out = hf(torch.tensor([[t]]), past_key_values=past, use_cache=True,
                     position_ids=torch.tensor([[p_]]))
            past = out.past_key_values
            rows.append(out.logits[0, -1].float())
        hf_logits = torch.stack(rows)
    # the step function, one token per step
    R, P, S, SS = 1, 4, 64, 2
    specs = Q.arg_specs(c, R, P, S, SS)
    res = {}
    for f16 in (False, True):
        step = Q.Step(c, R, P, S, SS, f16=f16)
        state = {n: torch.zeros(sh, dtype=torch.float32 if dt == "f32" else torch.float16) for n, sh, dt, role in specs
                 if role == "state"}
        diffs, agree = [], 0
        for p_, t in enumerate(toks):
            cq, sq = rope_rows(c, p_, c.H)
            ck, sk = rope_rows(c, p_, c.Hkv)
            rt = {"x": W["wte"][t].float()[None], "rope_cos_q": cq[None], "rope_sin_q": sq[None], "rope_cos_k": ck[None],
                  "rope_sin_k": sk[None], "pos": torch.tensor([p_], dtype=torch.int32),
                  "slots": torch.tensor([p_], dtype=torch.int32), "tables": torch.arange(P, dtype=torch.int32)[None],
                  "lens": torch.tensor([p_ + 1], dtype=torch.int32), "sslots": torch.tensor([1], dtype=torch.int32)}
            args = [rt[n] if role == "runtime" else state[n] if role == "state" else W[n] for n, sh, dt, role in specs]
            with torch.no_grad():
                outs = step(*args)
            names = [n for n, _, _, role in specs if role == "state"]
            for n, v in zip(names, outs[1:]):
                state[n] = v
            lg = outs[0][0]
            diffs.append(float((lg - hf_logits[p_]).abs().max()))
            agree += int(lg.argmax()) == int(hf_logits[p_].argmax())
        res["f16" if f16 else "f32"] = {"max_logit_diff": max(diffs), "per_step": [round(d, 6) for d in diffs],
                                       "greedy_agree": agree, "of": len(toks)}
    rep = {"model": "tiny" if a.tiny else os.path.basename(a.model.rstrip("/")), "layers": c.layers, "types": c.types, **res}
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
