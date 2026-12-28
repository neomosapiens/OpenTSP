"""The Qwen3.8-Flash-Next step function (opentsp_models.qwen4_exp) against the project's reference (models/qwen4_exp/
reference.py, checked against HF), token by token, on the tiny random config (hyper-connections, DeltaNet, QSA
indexed attention, MoE with a gated shared expert, PLE).

The host side, as the runtime will do it: the embedding row, RoPE rows (q, k, the indexer's q, the completed group's
start), the indexer's bookkeeping (the ring one-hot, the group slot or the sink, the live groups, the open group's
tokens) and the PLE n-gram rows (the reference's own hashing over the token history).

Set OPENTSP_REFERENCE_ROOT to the directory containing models/qwen4_exp/ and executor/contract.py.

usage: qwen4_check.py [--tokens N]    (tokens: a random sequence of N with an EOS)
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opentsp_models import qwen4_exp as Q  # noqa: E402


def _load_qwen4_refs():
    if __package__:
        from .test_hybrid_checkpoints import _load_reference_modules
    else:
        from test_hybrid_checkpoints import _load_reference_modules
    return _load_reference_modules(
        "qwen4_exp",
        (
            "executor/contract.py",
            "models/qwen4_exp/check_hf.py",
            "models/qwen4_exp/reference.py",
            "models/qwen4_exp/state.py",
            "models/qwen4_exp/weights.py",
        ),
        (
            "executor.contract",
            "models.qwen4_exp.check_hf",
            "models.qwen4_exp.reference",
            "models.qwen4_exp.state",
            "models.qwen4_exp.weights",
        ),
    )


def tiny_model():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    tiny_config = _load_qwen4_refs()["models.qwen4_exp.check_hf"].tiny_config
    torch.manual_seed(0)
    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    hf = Qwen4ExpForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.01, 4).log())
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn_like(p) * 0.5)
            elif "norm" in name:
                p.copy_(torch.randn_like(p) * 0.2)
            else:
                p.copy_(torch.randn_like(p) * 0.1)
            if p.dim() >= 2 and "conv" not in name and "ngram" not in name:
                p.copy_(p.half().float())
    return cfg, hf


def rope_rows(s, pos, heads, dim):
    """cos, sin [heads, dim] at pos: rotate-half on the first rotary_dim (the sign folded into sin), identity beyond."""
    rope_cos_sin = _load_qwen4_refs()["models.qwen4_exp.reference"].rope_cos_sin
    c, sn = rope_cos_sin(s, torch.tensor([pos]), torch.float32)
    r = s.rotary_dim
    cos, sin = torch.ones(dim), torch.zeros(dim)
    cos[:r] = c[0]
    sin[:r // 2], sin[r // 2:r] = -sn[0, :r // 2], sn[0, r // 2:]
    return cos[None].expand(heads, dim), sin[None].expand(heads, dim)


def host_inputs(s, ref_host, st_host, tok, pos, S, P):
    R_, G = s.idx_ratio, S // s.idx_ratio
    cq, sq = rope_rows(s, pos, s.heads, s.head_dim)
    ck, sk = rope_rows(s, pos, s.kv_heads, s.head_dim)
    ciq, siq = rope_rows(s, pos, s.idx_heads, s.idx_dim)
    done = (pos + 1) % R_ == 0
    cg, sg = rope_rows(s, pos + 1 - R_ if done else 0, 1, s.idx_dim)
    nblk = (pos + 1) // R_
    glive = torch.full((G,), float("-inf"))
    glive[:nblk] = 0
    open01 = torch.zeros(S)
    open01[nblk * R_:pos + 1] = 1
    oh = torch.zeros(R_)
    oh[pos % R_] = 1
    rt = {"rope_cos_q": cq[None], "rope_sin_q": sq[None], "rope_cos_k": ck[None], "rope_sin_k": sk[None],
          "rope_cos_iq": ciq[None], "rope_sin_iq": siq[None], "rope_cos_g": cg[None], "rope_sin_g": sg[None],
          "ring_oh": oh[None], "glive": glive[None], "open01": open01[None],
          "pos": torch.tensor([pos], dtype=torch.int32), "slots": torch.tensor([pos], dtype=torch.int32),
          "tables": torch.arange(P, dtype=torch.int32)[None], "lens": torch.tensor([pos + 1], dtype=torch.int32),
          "sslots": torch.tensor([1], dtype=torch.int32),
          "gslots": torch.tensor([pos // R_ if done else G], dtype=torch.int32)}
    for l in s.ple_layers:                        # the host's n-gram rows (the reference's hashing and history)
        rt[f"l{l}_ple_emb"] = ref_host.ngram_embed(l, torch.tensor([tok]), st_host).float()
    return rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    mods = _load_qwen4_refs()
    Reference = mods["models.qwen4_exp.reference"].Reference
    SeqState = mods["models.qwen4_exp.state"].SeqState
    DictWeights = mods["models.qwen4_exp.weights"].DictWeights
    cfg, hf = tiny_model()
    s = Q.Spec.from_config(cfg.to_dict())
    sd = {(k[len("model."):] if k.startswith("model.") else k): v.float() for k, v in hf.state_dict().items()}
    W = Q.weights_from(lambda n: sd[n], s)
    torch.manual_seed(1)
    toks = torch.randint(2, cfg.vocab_size, (a.tokens,))
    toks[min(5, a.tokens - 1)] = cfg.eos_token_id
    dw = DictWeights(hf.state_dict(), "cpu", torch.float32)
    ref = Reference(s, dw, "cpu", torch.float32)
    st = SeqState(s, "cpu", torch.float32)
    with torch.no_grad():
        ref_logits = torch.cat([ref.forward(toks[i:i + 1], st) for i in range(a.tokens)])
    R, P, S, SS = 1, 4, 64, 2
    specs = Q.arg_specs(s, R, P, S, SS)
    rep = {"layers": s.layer_types, "ple": s.ple_layers}
    for f16 in (False, True):
        step = Q.Step(s, R, P, S, SS, f16=f16)
        state = {n: torch.zeros(sh, dtype=torch.float32 if dt == "f32" else torch.float16) for n, sh, dt, role in specs
                 if role == "state"}
        ref_host, st_host = Reference(s, dw, "cpu", torch.float32), SeqState(s, "cpu", torch.float32)
        diffs, agree = [], 0
        for p_ in range(a.tokens):
            t = int(toks[p_])
            rt = host_inputs(s, ref_host, st_host, t, p_, S, P)
            rt["x"] = sd["embed_tokens.weight"][t].float()[None]
            args = [rt[n] if role == "runtime" else state[n] if role == "state" else W[n] for n, sh, dt, role in specs]
            with torch.no_grad():
                outs = step(*args)
            for n, v in zip([n for n, _, _, role in specs if role == "state"], outs[1:]):
                state[n] = v
            lg = outs[0][0]
            diffs.append(float((lg - ref_logits[p_]).abs().max()))
            agree += int(lg.argmax()) == int(ref_logits[p_].argmax())
        rep["f16" if f16 else "f32"] = {"max_logit_diff": max(diffs), "per_step": [round(d, 6) for d in diffs],
                                       "greedy_agree": agree, "of": a.tokens}
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
