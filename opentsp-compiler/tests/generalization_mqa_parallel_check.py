#!/usr/bin/env python3
"""Round 4 strict blind compiler generalization test (frozen compiler & tspc/).

Tests 5 completely unseen architectures (20 cases) without modifying compiler or tspc core:
  1. Real pretrained bigcode/tiny_starcoder_py (GPTBigCodeForCausalLM: 20L, H=768, heads=12,
     multi_query Hkv=1, asymmetric fused c_attn [896, 768], gelu_pytorch_tanh, tied wte, V=49152)
  2. Real pretrained Salesforce/codegen-350M-mono (CodeGenForCausalLM: 20L, H=1024, heads=16,
     parallel residual x + attn(ln) + mlp(ln), partial RoPE rd=32 via rope_partial, untied
     lm_head+bias, gelu_new, V=51200, 8-chip single-node f16 & 4-chip fp8)
  3. falcon_parallel_mqa_style (2L parallel residual + Post-LN x = ln(x + attn + mlp) +
     MQA Hkv=1 + asymmetric fused QKV + non-gated GELU MLP; TP4 / CP2xTP2 / PP2xTP2 FP8_rate2)
  4. deepseek_v3_hybrid_style (2L MLA-like Hkv=1 + QK-RMSNorm + rope_interleaved + L0 dense
     GeGLU fused wgate_up + L1 moe_ffn(act='situ') + shared SwiGLU fused wgate_up; EP/TP/DP_ATTN)
  5. gemma3_postnorm_hybrid_style (2L interleaved local paged_attention_masked + global
     attn_pool_sink + 4 RMSNorms/layer + QK-RMSNorm + fused wgate_up GeGLU + logit soft-capping)
"""
import shutil
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generalization_gpt_norm_check as r3  # noqa: E402
from tspc import ops  # noqa: E402


def _chip0_matvec_rows(l1_txt, weight_sym):
    win = {(int(r), int(rs)) for r, rs in re.findall(
        rf'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
        rf'weight = @{re.escape(weight_sym)}[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
    return sum(rs for _r, rs in win)


# ---- Model 1: Real Pretrained bigcode/tiny_starcoder_py (GPTBigCodeForCausalLM) ----------------
def _load_tiny_starcoder(sc_dir):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(sc_dir, "config.json")))
    L = int(cfg["n_layer"])
    H = int(cfg["n_embd"])
    heads = int(cfg["n_head"])
    D = H // heads
    Hkv = 1 if cfg.get("multi_query", True) else heads
    ffn = int(cfg.get("n_inner") or 4 * H)
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    f = safe_open(os.path.join(sc_dir, "model.safetensors"), framework="pt")
    wte = f.get_tensor("transformer.wte.weight").float().numpy()
    raw = {
        "embed": wte,
        "pos_emb": f.get_tensor("transformer.wpe.weight").float().numpy(),
        "lnf_g": f.get_tensor("transformer.ln_f.weight").float().numpy(),
        "lnf_b": f.get_tensor("transformer.ln_f.bias").float().numpy(),
        "head": wte,
    }
    for l in range(L):
        p = f"transformer.h.{l}."
        raw[f"l{l}_ln1_g"] = f.get_tensor(p + "ln_1.weight").float().numpy()
        raw[f"l{l}_ln1_b"] = f.get_tensor(p + "ln_1.bias").float().numpy()
        raw[f"l{l}_wc_attn"] = f.get_tensor(p + "attn.c_attn.weight").float().numpy()
        raw[f"l{l}_bc_attn"] = f.get_tensor(p + "attn.c_attn.bias").float().numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "attn.c_proj.weight").float().numpy()
        raw[f"l{l}_bo"] = f.get_tensor(p + "attn.c_proj.bias").float().numpy()
        raw[f"l{l}_ln2_g"] = f.get_tensor(p + "ln_2.weight").float().numpy()
        raw[f"l{l}_ln2_b"] = f.get_tensor(p + "ln_2.bias").float().numpy()
        raw[f"l{l}_fc1_w"] = f.get_tensor(p + "mlp.c_fc.weight").float().numpy()
        raw[f"l{l}_fc1_b"] = f.get_tensor(p + "mlp.c_fc.bias").float().numpy()
        raw[f"l{l}_fc2_w"] = f.get_tensor(p + "mlp.c_proj.weight").float().numpy()
        raw[f"l{l}_fc2_b"] = f.get_tensor(p + "mlp.c_proj.bias").float().numpy()
    return dict(L=L, H=H, heads=heads, Hkv=Hkv, D=D, ffn=ffn, V=V, eps=eps), raw


def _tiny_starcoder_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, Hkv, D, ffn, V = (
        meta["L"], meta["H"], meta["Hkv"], meta["D"], meta["ffn"], meta["V"]
    )
    kv_w = Hkv * D
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, Hkv, D], "f16", "state"),
                 (f"l{l}_vpool", [S, Hkv, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_ln1_g", [H], "f32", "weight"), (f"l{l}_ln1_b", [H], "f32", "weight"),
            (f"l{l}_wc_attn", [H + 2 * kv_w, H], wt, "weight"),
            (f"l{l}_bc_attn", [H + 2 * kv_w], "f32", "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"), (f"l{l}_bo", [H], "f32", "weight"),
            (f"l{l}_ln2_g", [H], "f32", "weight"), (f"l{l}_ln2_b", [H], "f32", "weight"),
            (f"l{l}_fc1_w", [ffn, H], wt, "weight"), (f"l{l}_fc1_b", [ffn], "f32", "weight"),
            (f"l{l}_fc2_w", [H, ffn], wt, "weight"), (f"l{l}_fc2_b", [H], "f32", "weight"),
        ]
    args += [("lnf_g", [H], "f32", "weight"), ("lnf_b", [H], "f32", "weight"), ("head", [V, H], wt, "weight")]
    return args


class _TinyStarCoderStep(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, Hkv, D, eps = m["H"], m["heads"], m["Hkv"], m["D"], m["eps"]
        kv_w = Hkv * D
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            ln1 = r3._layernorm(x, a[f"l{l}_ln1_g"], a[f"l{l}_ln1_b"], eps)
            qkv = r3._lin(ln1, a[f"l{l}_wc_attn"], a[f"l{l}_bc_attn"], round_act=ra)
            q = qkv[:, :H].reshape(R, heads, D)
            k = qkv[:, H:H + kv_w].reshape(R, Hkv, D)
            v = qkv[:, H + kv_w:].reshape(R, Hkv, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"], round_act=ra)
            ln2 = r3._layernorm(x, a[f"l{l}_ln2_g"], a[f"l{l}_ln2_b"], eps)
            hdn = r3._gelu_tanh(r3._lin(ln2, a[f"l{l}_fc1_w"], a[f"l{l}_fc1_b"], round_act=ra))
            x = x + r3._lin(hdn, a[f"l{l}_fc2_w"], a[f"l{l}_fc2_b"], round_act=ra)
            pools += [kl, vl]
        xl = r3._layernorm(x, a["lnf_g"], a["lnf_b"], eps)
        return (r3._lin(xl, a["head"], round_act=ra), *pools)


def _preflight_hf_causal(hf_dir, tok_prompt, n_decode, step_mod_factory, embed_fn, meta, raw, specs, extra_inputs_fn):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    prompt_ids = tok(tok_prompt, return_tensors="pt")["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    total_steps = n_prompt + n_decode
    all_tokens = list(prompt_ids)
    hf_steps = []
    with torch.no_grad():
        for pos in range(total_steps):
            out = hf_model(input_ids=torch.tensor([all_tokens[:pos + 1]], dtype=torch.long))
            lg = out.logits[0, -1].numpy()
            nxt = int(np.argmax(lg))
            hf_steps.append({"pos": pos, "in_tok": all_tokens[pos], "next_tok": nxt, "logits": lg})
            if pos >= n_prompt - 1 and pos < total_steps - 1:
                all_tokens.append(nxt)

    pt_mod = step_mod_factory(meta, specs)
    pt_args = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in raw.items() if k not in ("embed", "pos_emb")}
    for n, sh, _dt, role in specs:
        if role == "state":
            pt_args[n] = torch.zeros(sh, dtype=torch.float32)
    pt_max_abs, pt_min_cos, pt_toks = 0.0, 1.0, []
    with torch.no_grad():
        for pos in range(total_steps):
            pt_args["x"] = torch.from_numpy(embed_fn(raw, all_tokens[pos], pos).copy())
            pt_args["slots"] = torch.tensor([pos], dtype=torch.int32)
            for k, arr in extra_inputs_fn(pos).items():
                pt_args[k] = torch.from_numpy(arr.copy())
            outs = pt_mod(*[pt_args[n] for n, _s, _d, _r in specs])
            state_idx = 0
            for n, _s, _d, role in specs:
                if role == "state":
                    pt_args[n] = outs[1 + state_idx]
                    state_idx += 1
            lg = outs[0][0].numpy()
            pt_max_abs = max(pt_max_abs, float(np.max(np.abs(lg - hf_steps[pos]["logits"]))))
            pt_min_cos = min(pt_min_cos, r3._cos_sim(lg, hf_steps[pos]["logits"]))
            pt_toks.append(int(np.argmax(lg)))

    hf_next_toks = [s["next_tok"] for s in hf_steps]
    assert pt_toks == hf_next_toks and pt_max_abs < 2e-2 and pt_min_cos > 0.99999, (
        f"FP32 mismatch vs HF in {hf_dir}: max_abs={pt_max_abs}, cos={pt_min_cos}, "
        f"pt={pt_toks} vs hf={hf_next_toks}"
    )
    return tok, hf_steps, all_tokens, n_prompt, pt_max_abs, pt_min_cos


def run_tiny_starcoder_suite(sc_dir, a, work_dir):
    meta, raw = _load_tiny_starcoder(sc_dir)
    S, P = 32, 2
    sp_fp32 = _tiny_starcoder_specs(meta, R=1, P=P, S=S, wdt="f16")
    tab0 = np.arange(P, dtype=np.int32)[None, :]
    tok, hf_steps, all_tokens, n_prompt, pt_max_abs, pt_min_cos = _preflight_hf_causal(
        sc_dir, "def fibonacci(n):\n", 3,
        lambda m, sc: _TinyStarCoderStep(m, sc, R=1, round_act=False),
        lambda r, tid, pos: (r["embed"][tid] + r["pos_emb"][pos])[None, :],
        meta, raw, sp_fp32,
        lambda pos: {"tables": tab0, "lens": np.array([pos + 1], dtype=np.int32)},
    )
    total_steps = len(hf_steps)

    def make_inputs(n_steps):
        return [{
            "x": (raw["embed"][all_tokens[pos]] + raw["pos_emb"][pos])[None, :].astype(np.float32).copy(),
            "slots": np.array([pos], dtype=np.int32),
            "tables": tab0,
            "lens": np.array([pos + 1], dtype=np.int32),
        } for pos in range(n_steps)]

    cases_spec = [
        ("tiny_starcoder_20L_cutter_f16", "f16", None, total_steps),
        ("tiny_starcoder_20L_tp4_f16", "f16", r3._build_plan_r3(tp=4, profile="ref", weight_banks=2), 1),
        ("tiny_starcoder_20L_pp2_tp2_f16", "f16",
         r3._build_plan_r3(stages_spec=[((0, 10), 2, False), ((10, 20), 2, True)], profile="ref", weight_banks=2), 2),
        ("tiny_starcoder_20L_tp2_fp8", "fp8", r3._build_plan_r3(tp=2, profile="ref", weight_banks=2), 4),
    ]
    out_cases, cutter_f16_logits = [], None
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _tiny_starcoder_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = r3._run_torch_ref(_TinyStarCoderStep(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = r3._run_single_case(
            cname, lambda m=meta, sc=sp: (_TinyStarCoderStep(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            if cname == "tiny_starcoder_20L_tp4_f16":
                l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
                fc1_win = {(int(r), int(rs)) for r, rs in re.findall(
                    r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                    r'weight = @l0_fc1_w[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
                fc1_rows = sum(rs for _r, rs in fc1_win)
                exp_fc1 = meta["ffn"] // 4
                if fc1_rows != exp_fc1:
                    res["passed"] = False
                    res["failure_stage"] = "tp_sharding_check"
                    res["error"] = f"expected chip0 l0_fc1_w rows={exp_fc1}, got {fc1_rows}"
                else:
                    res["fc1_chip0_rows"] = fc1_rows
        if res["passed"]:
            cut_ref = None
            if plan_d is not None and wdt == "fp8":
                cut_ref = r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            elif wdt == "f16":
                if plan_d is None:
                    cutter_f16_logits = logits_list
                elif cutter_f16_logits is not None:
                    cut_ref = cutter_f16_logits[:nsteps]
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            toks = [int(np.argmax(lg[0])) for lg in logits_list]
            coss = [r3._cos_sim(lg[0], hf_steps[i]["logits"]) for i, lg in enumerate(logits_list)]
            tok_matches = [int(toks[i] == hf_steps[i]["next_tok"]) for i in range(len(toks))]
            res["hf_cos_min"] = round(min(coss), 6)
            res["hf_next_tok_matches"] = f"{sum(tok_matches)}/{len(tok_matches)}"
            if res["passed"] and wdt == "f16":
                if min(coss) < 0.9999 or sum(tok_matches) != len(toks):
                    res["passed"] = False
                    res["failure_stage"] = "numerical_accuracy"
                    res["error"] = f"vs HF FP32: hf_cos={min(coss):.6f}, tok={sum(tok_matches)}/{len(toks)}"
        out_cases.append(res)

    return {
        "prompt": "def fibonacci(n):\n",
        "hf_tokens_after_prompt": tok.decode([s["next_tok"] for s in hf_steps[n_prompt - 1:]]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 2: Real Pretrained Salesforce/codegen-350M-mono (CodeGenForCausalLM) ----------------
def _load_codegen(cg_dir):
    cfg = json.load(open(os.path.join(cg_dir, "config.json")))
    L = int(cfg["n_layer"])
    H = int(cfg["n_embd"])
    heads = int(cfg["n_head"])
    D = H // heads
    rd = int(cfg["rotary_dim"])
    ffn = int(cfg.get("n_inner") or 4 * H)
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    sd = torch.load(os.path.join(cg_dir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    head_perm = torch.tensor(list(range(0, rd, 2)) + list(range(1, rd, 2)) + list(range(rd, D)), dtype=torch.long)
    raw = {
        "embed": sd["transformer.wte.weight"].float().numpy(),
        "lnf_g": sd["transformer.ln_f.weight"].float().numpy(),
        "lnf_b": sd["transformer.ln_f.bias"].float().numpy(),
        "head_bias": sd["lm_head.bias"].float().numpy(),
        "head": sd["lm_head.weight"].float().numpy(),
    }
    for l in range(L):
        p = f"transformer.h.{l}."
        # CodeGen packs qkv_proj rows as [mp_num=4, 3(q, v, k), heads//4, D, H]. Unpack to contiguous [Q, K, V]
        # and align the interleaved rotary_dim pairs into rotate_partial half-split layout.
        w5 = sd[p + "attn.qkv_proj.weight"].float().view(4, 3, heads // 4, D, H).permute(1, 0, 2, 3, 4).contiguous()
        qw = w5[0].reshape(heads, D, H)[:, head_perm, :].reshape(H, H)
        vw = w5[1].reshape(heads, D, H).reshape(H, H)
        kw = w5[2].reshape(heads, D, H)[:, head_perm, :].reshape(H, H)
        raw[f"l{l}_ln1_g"] = sd[p + "ln_1.weight"].float().numpy()
        raw[f"l{l}_ln1_b"] = sd[p + "ln_1.bias"].float().numpy()
        raw[f"l{l}_wqkv"] = torch.cat([qw, kw, vw], dim=0).numpy()
        raw[f"l{l}_wo"] = sd[p + "attn.out_proj.weight"].float().numpy()
        raw[f"l{l}_fc1_w"] = sd[p + "mlp.fc_in.weight"].float().numpy()
        raw[f"l{l}_fc1_b"] = sd[p + "mlp.fc_in.bias"].float().numpy()
        raw[f"l{l}_fc2_w"] = sd[p + "mlp.fc_out.weight"].float().numpy()
        raw[f"l{l}_fc2_b"] = sd[p + "mlp.fc_out.bias"].float().numpy()
    return dict(L=L, H=H, heads=heads, D=D, rd=rd, ffn=ffn, V=V, eps=eps), raw


def _codegen_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, D, ffn, V = meta["L"], meta["H"], meta["heads"], meta["D"], meta["ffn"], meta["V"]
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("cos", [R, heads, D], "f32", "runtime"),
        ("sin", [R, heads, D], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, heads, D], "f16", "state"),
                 (f"l{l}_vpool", [S, heads, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_ln1_g", [H], "f32", "weight"), (f"l{l}_ln1_b", [H], "f32", "weight"),
            (f"l{l}_wqkv", [3 * H, H], wt, "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"),
            (f"l{l}_fc1_w", [ffn, H], wt, "weight"), (f"l{l}_fc1_b", [ffn], "f32", "weight"),
            (f"l{l}_fc2_w", [H, ffn], wt, "weight"), (f"l{l}_fc2_b", [H], "f32", "weight"),
        ]
    # Keep head as the very last entry so step_args / specs[-1] sees vocab size V cleanly.
    args += [("lnf_g", [H], "f32", "weight"), ("lnf_b", [H], "f32", "weight"),
             ("head_bias", [V], "f32", "weight"), ("head", [V, H], wt, "weight")]
    return args


class _CodeGenStep(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, D, rd, eps = m["H"], m["heads"], m["D"], m["rd"], m["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            ln1 = r3._layernorm(x, a[f"l{l}_ln1_g"], a[f"l{l}_ln1_b"], eps)
            qkv = r3._lin(ln1, a[f"l{l}_wqkv"], round_act=ra)
            q = ops.rope_partial(qkv[:, :H].reshape(R, heads, D), a["cos"], a["sin"], rd)
            k = ops.rope_partial(qkv[:, H:2 * H].reshape(R, heads, D), a["cos"], a["sin"], rd)
            v = qkv[:, 2 * H:].reshape(R, heads, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"], round_act=ra)
            mlp_h = r3._gelu_tanh(r3._lin(ln1, a[f"l{l}_fc1_w"], a[f"l{l}_fc1_b"], round_act=ra))
            mlp_out = r3._lin(mlp_h, a[f"l{l}_fc2_w"], a[f"l{l}_fc2_b"], round_act=ra)
            x = x + (attn_out + mlp_out)
            pools += [kl, vl]
        xl = r3._layernorm(x, a["lnf_g"], a["lnf_b"], eps)
        logits = r3._lin(xl, a["head"], a["head_bias"], round_act=ra)
        return (logits, *pools)


def run_codegen_suite(cg_dir, a, work_dir):
    meta, raw = _load_codegen(cg_dir)
    S, P = 32, 2
    heads, D, rd = meta["heads"], meta["D"], meta["rd"]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, rd, 2, dtype=np.float64) / rd))

    def _cg_rope(pos):
        ang = float(pos) * inv_freq
        cos_h = np.ones(D, dtype=np.float32)
        sin_h = np.zeros(D, dtype=np.float32)
        c16, s16 = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        cos_h[:rd // 2] = c16
        cos_h[rd // 2:rd] = c16
        sin_h[:rd // 2] = -s16
        sin_h[rd // 2:rd] = s16
        return (
            np.broadcast_to(cos_h[None, None, :], (1, heads, D)).copy(),
            np.broadcast_to(sin_h[None, None, :], (1, heads, D)).copy(),
        )

    sp_fp32 = _codegen_specs(meta, R=1, P=P, S=S, wdt="f16")
    tab0 = np.arange(P, dtype=np.int32)[None, :]

    def _cg_extra(pos):
        c_p, s_p = _cg_rope(pos)
        return {"cos": c_p, "sin": s_p, "tables": tab0, "lens": np.array([pos + 1], dtype=np.int32)}

    tok, hf_steps, all_tokens, n_prompt, pt_max_abs, pt_min_cos = _preflight_hf_causal(
        cg_dir, "def add(a, b):\n", 3,
        lambda m, sc: _CodeGenStep(m, sc, R=1, round_act=False),
        lambda r, tid, pos: r["embed"][tid][None, :],
        meta, raw, sp_fp32, _cg_extra,
    )

    def make_inputs(n_steps):
        seq = []
        for pos in range(n_steps):
            c_p, s_p = _cg_rope(pos)
            seq.append({
                "x": raw["embed"][all_tokens[pos]][None, :].astype(np.float32).copy(),
                "cos": c_p, "sin": s_p,
                "slots": np.array([pos], dtype=np.int32),
                "tables": tab0,
                "lens": np.array([pos + 1], dtype=np.int32),
            })
        return seq

    pp4_tp2 = r3._build_plan_r3(
        stages_spec=[((0, 6), 2, False), ((6, 12), 2, False), ((12, 18), 2, False), ((18, 20), 2, True)],
        profile="ref", weight_banks=2,
    )
    pp2_tp2 = r3._build_plan_r3(
        stages_spec=[((0, 10), 2, False), ((10, 20), 2, True)],
        profile="ref", weight_banks=2,
    )
    cases_spec = [
        ("codegen_350m_20L_tp8_f16", "f16", r3._build_plan_r3(tp=8, profile="ref", weight_banks=2), 4),
        ("codegen_350m_20L_pp4_tp2_f16", "f16", pp4_tp2, 2),
        ("codegen_350m_20L_tp4_fp8", "fp8", r3._build_plan_r3(tp=4, profile="ref", weight_banks=2), 4),
        ("codegen_350m_20L_pp2_tp2_fp8", "fp8", pp2_tp2, 2),
    ]
    out_cases = []
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _codegen_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, heads, D), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, heads, D), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = r3._run_torch_ref(_CodeGenStep(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = r3._run_single_case(
            cname, lambda m=meta, sc=sp: (_CodeGenStep(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            if cname in ("codegen_350m_20L_tp8_f16", "codegen_350m_20L_tp4_fp8"):
                l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
                head_rows = _chip0_matvec_rows(l1_txt, "head")
                exp_head = meta["V"] // (8 if cname == "codegen_350m_20L_tp8_f16" else 4)
                if head_rows != exp_head:
                    res["passed"] = False
                    res["failure_stage"] = "tp_sharding_check"
                    res["error"] = f"expected chip0 @head rows={exp_head}, got {head_rows}"
                else:
                    res["head_chip0_rows"] = head_rows
        if res["passed"]:
            cut_ref = r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            toks = [int(np.argmax(lg[0])) for lg in logits_list]
            coss = [r3._cos_sim(lg[0], hf_steps[i]["logits"]) for i, lg in enumerate(logits_list)]
            tok_matches = [int(toks[i] == hf_steps[i]["next_tok"]) for i in range(len(toks))]
            res["hf_cos_min"] = round(min(coss), 6)
            res["hf_next_tok_matches"] = f"{sum(tok_matches)}/{len(tok_matches)}"
            if res["passed"] and wdt == "f16":
                if min(coss) < 0.9999 or sum(tok_matches) != len(toks):
                    res["passed"] = False
                    res["failure_stage"] = "numerical_accuracy"
                    res["error"] = f"vs HF FP32: hf_cos={min(coss):.6f}, tok={sum(tok_matches)}/{len(toks)}"
        out_cases.append(res)

    return {
        "prompt": "def add(a, b):\n",
        "hf_tokens_after_prompt": tok.decode([s["next_tok"] for s in hf_steps[n_prompt - 1:]]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 3: falcon_parallel_mqa_style --------------------------------------------------------
class _FalconParallelMqaStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["eps"]
        kv_w = Hkv * D
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            qkv = r3._lin(x, a[f"l{l}_wc_attn"], a[f"l{l}_bc_attn"])
            q = ops.rope(qkv[:, :H].reshape(R, heads, D), a["cos_q"], a["sin_q"])
            k = ops.rope(qkv[:, H:H + kv_w].reshape(R, Hkv, D), a["cos_k"], a["sin_k"])
            v = qkv[:, H + kv_w:].reshape(R, Hkv, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"])
            mlp_h = r3._gelu_tanh(r3._lin(x, a[f"l{l}_fc1_w"], a[f"l{l}_fc1_b"]))
            mlp_out = r3._lin(mlp_h, a[f"l{l}_fc2_w"], a[f"l{l}_fc2_b"])
            x = r3._layernorm(x + (attn_out + mlp_out), a[f"l{l}_ln_g"], a[f"l{l}_ln_b"], eps)
            pools += [kl, vl]
        return (r3._lin(x, a["head"]), *pools)


def run_falcon_mqa_suite(a, work_dir):
    c = dict(L=2, H=512, heads=8, Hkv=1, D=64, ffn=1024, V=640, S=32, P=2, eps=1e-5)
    S, P, kv_w = c["S"], c["P"], c["Hkv"] * c["D"]

    def make_specs(R):
        sp = [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("cos_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("sin_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
        ]
        for l in range(c["L"]):
            sp += [(f"l{l}_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
                   (f"l{l}_vpool", [S, c["Hkv"], c["D"]], "f16", "state")]
        for l in range(c["L"]):
            sp += [
                (f"l{l}_wc_attn", [c["H"] + 2 * kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_bc_attn", [c["H"] + 2 * kv_w], "f32", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"), (f"l{l}_bo", [c["H"]], "f32", "weight"),
                (f"l{l}_fc1_w", [c["ffn"], c["H"]], "f16", "weight"), (f"l{l}_fc1_b", [c["ffn"]], "f32", "weight"),
                (f"l{l}_fc2_w", [c["H"], c["ffn"]], "f16", "weight"), (f"l{l}_fc2_b", [c["H"]], "f32", "weight"),
                (f"l{l}_ln_g", [c["H"]], "f32", "weight"), (f"l{l}_ln_b", [c["H"]], "f32", "weight"),
            ]
        sp += [("head", [c["V"], c["H"]], "f16", "weight")]
        return sp

    rng = np.random.default_rng(1111)
    raw = {n: rng.normal(0.0, 0.06, size=sh).astype(np.float32) if role == "weight" else np.zeros(sh, np.float16)
           for n, sh, _d, role in make_specs(1) if role in ("weight", "state")}
    for l in range(c["L"]):
        raw[f"l{l}_ln_g"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    kpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]
    vpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]

    def _rope(h, R):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
        ang = 4.0 * inv
        cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
        return (
            np.broadcast_to(cos[None, None, :], (R, h, c["D"])).copy(),
            np.broadcast_to(sin[None, None, :], (R, h, c["D"])).copy(),
        )

    def make_inputs(R):
        cq, sq = _rope(c["heads"], R)
        ck, sk = _rope(c["Hkv"], R)
        lens = np.arange(R, dtype=np.int32) + 8
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "slots": lens - 1,
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": lens,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    pp2_tp2_fp8 = r3._build_plan_r3(
        stages_spec=[((0, 1), 2, False), ((1, 2), 2, True)], profile="test/fp8_rate2", weight_banks=2, rows=2,
    )
    cases = [
        ("falcon_mqa_cutter_f16", "ref", "f16", None, 1),
        ("falcon_mqa_tp4_f16", "ref", "f16", r3._build_plan_r3(tp=4), 1),
        ("falcon_mqa_cp2_tp2_f16", "ref", "f16", r3._build_plan_r3(cp=2, tp=2), 1),
        ("falcon_mqa_pp2_tp2_fp8_rate2", "test/fp8_rate2", "fp8", pp2_tp2_fp8, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R in cases:
        sp = r3._fp8_specs(make_specs(R)) if wdt == "fp8" else make_specs(R)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for l in range(c["L"]):
            ad[f"l{l}_kpool"] = kpool_init[l].copy()
            ad[f"l{l}_vpool"] = vpool_init[l].copy()
        step_in = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = r3._run_torch_ref(_FalconParallelMqaStep(c, sp, R=R), sp, ad, step_in)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_FalconParallelMqaStep(c, sp, R=R), sp),
            step_in, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and cname == "falcon_mqa_tp4_f16":
            l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
            fc1_win = {(int(r), int(rs)) for r, rs in re.findall(
                r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                r'weight = @l0_fc1_w[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
            fc1_rows = sum(rs for _r, rs in fc1_win)
            exp_fc1 = c["ffn"] // 4
            if fc1_rows != exp_fc1:
                res["passed"] = False
                res["failure_stage"] = "tp_sharding_check"
                res["error"] = f"expected chip0 l0_fc1_w rows={exp_fc1}, got {fc1_rows}"
            else:
                res["fc1_chip0_rows"] = fc1_rows
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            cut_ref = cutter_logits if (plan_d is not None and prof == "ref" and wdt == "f16") else (
                r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a, profile=prof, rows=R)
                if (plan_d is not None and wdt == "fp8") else None
            )
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and prof == "ref" and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 4: deepseek_v3_hybrid_style ---------------------------------------------------------
class _DeepSeekV3HybridStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def _attn(self, a, x, l):
        c, R = self.c, self.R
        H, heads, Hkv, D, rd, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["rd"], c["eps"]
        ln1 = r3._rmsnorm_mean(x, a[f"l{l}_ln1"], eps)
        q = ops.rope_interleaved(
            r3._rmsnorm_mean(r3._lin(ln1, a[f"l{l}_wq"]).reshape(R, heads, D), a[f"l{l}_qnorm"], eps),
            a["cos_q"], a["sin_q"], rd,
        )
        k = ops.rope_interleaved(
            r3._rmsnorm_mean(r3._lin(ln1, a[f"l{l}_wk"]).reshape(R, Hkv, D), a[f"l{l}_knorm"], eps),
            a["cos_k"], a["sin_k"], rd,
        )
        v = r3._lin(ln1, a[f"l{l}_wv"]).reshape(R, Hkv, D)
        kp = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
        vp = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
        ctx = ops.paged_attention(q, kp, vp, a["tables"], a["lens"])
        return x + r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"]), kp, vp

    def forward(self, *args):
        c = self.c
        a = dict(zip(self.names, args))
        x = a["x"]

        # Layer 0: MLA-like Hkv=1 + QK-RMSNorm + rope_interleaved + dense GeGLU fused wgate_up
        x, k0p, v0p = self._attn(a, x, 0)
        ln0 = r3._rmsnorm_mean(x, a["l0_ln2"], c["eps"])
        gu0 = r3._lin(ln0, a["l0_wgate_up"])
        g0, u0 = gu0[:, :c["ffn"]], gu0[:, c["ffn"]:]
        x = x + r3._lin(r3._gelu_tanh(g0) * u0, a["l0_wdown"])

        # Layer 1: MLA-like Hkv=1 + QK-RMSNorm + rope_interleaved + MoE (act='situ') + shared SwiGLU
        x, k1p, v1p = self._attn(a, x, 1)
        ln1 = r3._rmsnorm_mean(x, a["l1_ln2"], c["eps"])
        scores = torch.sigmoid(r3._lin(ln1, a["l1_router"], a["l1_router_bias"]))
        mask = ops.topk_mask(scores, c["topk"])
        raw_w = scores * mask
        wts = raw_w * (1.0 / raw_w.sum(dim=-1, keepdim=True))
        moe_out = ops.moe_ffn(ln1, wts, a["l1_w13"], a["l1_w2"],
                              act="situ", act_p0=4.0, act_p1=25.0, pre_scale=False, round_f16=True)
        sgu = r3._lin(ln1, a["l1_shared_wgate_up"])
        sg, su = sgu[:, :c["shared_i"]], sgu[:, c["shared_i"]:]
        shared_out = r3._lin(F.silu(sg) * su, a["l1_shared_wdown"])
        x = x + (moe_out + shared_out)

        logits = r3._lin(r3._rmsnorm_mean(x, a["lnf"], c["eps"]), a["head"])
        return (logits, k0p, v0p, k1p, v1p)


def run_dsv3_hybrid_suite(a, work_dir):
    c = dict(H=512, heads=8, Hkv=1, D=64, rd=32, ffn=1024, moe_i=256, shared_i=256,
             E=4, topk=2, V=640, S=32, P=2, eps=1e-5)
    S, P, kv_w = c["S"], c["P"], c["Hkv"] * c["D"]

    def make_specs(R):
        sp = [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("cos_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("sin_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("l0_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
        ]
        for l in range(2):
            sp += [
                (f"l{l}_ln1", [c["H"]], "f32", "weight"),
                (f"l{l}_wq", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_qnorm", [c["D"]], "f32", "weight"),
                (f"l{l}_wk", [kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_knorm", [c["D"]], "f32", "weight"),
                (f"l{l}_wv", [kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_ln2", [c["H"]], "f32", "weight"),
            ]
        sp += [
            ("l0_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
            ("l0_wdown", [c["H"], c["ffn"]], "f16", "weight"),
            ("l1_router", [c["E"], c["H"]], "f16", "weight"),
            ("l1_router_bias", [c["E"]], "f32", "weight"),
            ("l1_w13", [c["E"], 2 * c["moe_i"], c["H"]], "f16", "weight"),
            ("l1_w2", [c["E"], c["H"], c["moe_i"]], "f16", "weight"),
            ("l1_shared_wgate_up", [2 * c["shared_i"], c["H"]], "f16", "weight"),
            ("l1_shared_wdown", [c["H"], c["shared_i"]], "f16", "weight"),
            ("lnf", [c["H"]], "f32", "weight"),
            ("head", [c["V"], c["H"]], "f16", "weight"),
        ]
        return sp

    rng = np.random.default_rng(1212)
    raw = {}
    for n, sh, _d, role in make_specs(1):
        if role == "weight":
            raw[n] = rng.normal(0.0, 0.06, size=sh).astype(np.float32)
    for gn in ("l0_ln1", "l0_ln2", "l1_ln1", "l1_ln2", "lnf"):
        raw[gn] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    for qkn in ("l0_qnorm", "l0_knorm", "l1_qnorm", "l1_knorm"):
        raw[qkn] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)

    pool_init = {
        k: rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16)
        for k in ("l0_kpool", "l0_vpool", "l1_kpool", "l1_vpool")
    }

    def _interleaved_rope(h, R):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["rd"], 2, dtype=np.float64) / c["rd"]))
        ang = 3.0 * inv
        cos = np.ones(c["D"], dtype=np.float32)
        sin = np.zeros(c["D"], dtype=np.float32)
        cs = np.repeat(np.cos(ang).astype(np.float32), 2)
        sn = np.empty(c["rd"], dtype=np.float32)
        sn[0::2] = -np.sin(ang).astype(np.float32)
        sn[1::2] = np.sin(ang).astype(np.float32)
        cos[-c["rd"]:] = cs
        sin[-c["rd"]:] = sn
        return (
            np.broadcast_to(cos[None, None, :], (R, h, c["D"])).copy(),
            np.broadcast_to(sin[None, None, :], (R, h, c["D"])).copy(),
        )

    def make_inputs(R):
        cq, sq = _interleaved_rope(c["heads"], R)
        ck, sk = _interleaved_rope(c["Hkv"], R)
        lens = np.arange(R, dtype=np.int32) + 4
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "slots": lens - 1,
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": lens,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    cases = [
        ("dsv3_hybrid_cutter_f16", "ref", "f16", None, 1, 1),
        ("dsv3_hybrid_ep2_tp2_f16", "ref", "f16", r3._build_plan_r3(ep=2, tp=2), 1, 1),
        ("dsv3_hybrid_dp2_ep2_tp2_f16", "ref", "f16",
         r3._build_plan_r3(dp=2, ep=2, tp=2, dp_attn=True, rows=2), 2, 2),
        ("dsv3_hybrid_dp2_ep2_fp8_rate2", "test/fp8_rate2", "fp8",
         r3._build_plan_r3(dp=2, ep=2, dp_attn=True, rows=2, profile="test/fp8_rate2"), 2, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R, dp_ref in cases:
        sp = r3._fp8_specs(make_specs(R)) if wdt == "fp8" else make_specs(R)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for k, arr in pool_init.items():
            ad[k] = arr.copy()
        step_ins = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = r3._run_torch_ref(_DeepSeekV3HybridStep(c, sp, R=R // dp_ref), sp, ad, step_ins, dp=dp_ref)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_DeepSeekV3HybridStep(c, sp, R=R), sp),
            step_ins, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
            verify_pools=(dp_ref == 1),
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            cut_ref = cutter_logits if (plan_d is not None and R == 1 and wdt == "f16") else (
                r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a, profile=prof, rows=R)
                if (plan_d is not None and dp_ref == 1 and wdt == "fp8") else None
            )
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and R == 1 and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 5: gemma3_postnorm_hybrid_style -----------------------------------------------------
class _Gemma3PostNormHybridStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, ffn, eps, cap = c["H"], c["heads"], c["Hkv"], c["D"], c["ffn"], c["eps"], c["cap"]
        kv_w = Hkv * D
        a = dict(zip(self.names, args))
        x = a["x"]

        # Layer 0: local paged_attention_masked + 4 RMSNorms (Pre+Post) + fused wgate_up GeGLU
        in0 = r3._rmsnorm_mean(x, a["l0_pre_attn_ln"], eps)
        qkv0 = r3._lin(in0, a["l0_wqkv"])
        q0 = ops.rope(r3._rmsnorm_mean(qkv0[:, :H].reshape(R, heads, D), a["l0_qnorm"], eps), a["cos_q"], a["sin_q"])
        k0 = ops.rope(r3._rmsnorm_mean(qkv0[:, H:H + kv_w].reshape(R, Hkv, D), a["l0_knorm"], eps),
                      a["cos_k"], a["sin_k"])
        v0 = qkv0[:, H + kv_w:].reshape(R, Hkv, D)
        k0p = ops.kv_write(a["l0_kpool"], k0, a["slots"])
        v0p = ops.kv_write(a["l0_vpool"], v0, a["slots"])
        ctx0 = ops.paged_attention_masked(q0, k0p, v0p, a["tables"], a["lens"], a["extra"])
        x = x + r3._rmsnorm_mean(r3._lin(ctx0.reshape(R, H), a["l0_wo"]), a["l0_post_attn_ln"], eps)
        m0_in = r3._rmsnorm_mean(x, a["l0_pre_mlp_ln"], eps)
        gu0 = r3._lin(m0_in, a["l0_wgate_up"])
        mlp0 = r3._lin(r3._gelu_tanh(gu0[:, :ffn]) * gu0[:, ffn:], a["l0_wdown"])
        x = x + r3._rmsnorm_mean(mlp0, a["l0_post_mlp_ln"], eps)

        # Layer 1: global attn_pool_sink + 4 RMSNorms (Pre+Post) + fused wgate_up GeGLU
        in1 = r3._rmsnorm_mean(x, a["l1_pre_attn_ln"], eps)
        qkv1 = r3._lin(in1, a["l1_wqkv"])
        q1 = ops.rope(r3._rmsnorm_mean(qkv1[:, :H].reshape(R, heads, D), a["l1_qnorm"], eps), a["cos_q"], a["sin_q"])
        k1 = ops.rope(r3._rmsnorm_mean(qkv1[:, H:H + kv_w].reshape(R, Hkv, D), a["l1_knorm"], eps),
                      a["cos_k"], a["sin_k"])
        v1 = qkv1[:, H + kv_w:].reshape(R, Hkv, D)
        k1p = ops.kv_write(a["l1_kpool"], k1, a["slots"])
        v1p = ops.kv_write(a["l1_vpool"], v1, a["slots"])
        ctx1 = ops.attn_pool_sink(q1, k1p, v1p, a["global_mask"], a["l1_sink"])
        x = x + r3._rmsnorm_mean(r3._lin(ctx1.reshape(R, H), a["l1_wo"]), a["l1_post_attn_ln"], eps)
        m1_in = r3._rmsnorm_mean(x, a["l1_pre_mlp_ln"], eps)
        gu1 = r3._lin(m1_in, a["l1_wgate_up"])
        mlp1 = r3._lin(r3._gelu_tanh(gu1[:, :ffn]) * gu1[:, ffn:], a["l1_wdown"])
        x = x + r3._rmsnorm_mean(mlp1, a["l1_post_mlp_ln"], eps)

        raw_logits = r3._lin(r3._rmsnorm_mean(x, a["lnf"], eps), a["head"])
        logits = cap * torch.tanh(raw_logits * (1.0 / cap))
        return (logits, k0p, v0p, k1p, v1p)


def run_gemma3_hybrid_suite(a, work_dir):
    c = dict(H=512, heads=8, Hkv=4, D=64, ffn=1024, V=640, S=32, P=2, eps=1e-5, cap=30.0)
    S, P, kv_w = c["S"], c["P"], c["Hkv"] * c["D"]

    def make_specs(R):
        sp = [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("cos_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("sin_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("extra", [R, S], "f32", "runtime"),
            ("global_mask", [R, S], "f32", "runtime"),
            ("l0_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
        ]
        for l in range(2):
            sp += [
                (f"l{l}_pre_attn_ln", [c["H"]], "f32", "weight"),
                (f"l{l}_wqkv", [c["H"] + 2 * kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_qnorm", [c["D"]], "f32", "weight"),
                (f"l{l}_knorm", [c["D"]], "f32", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_post_attn_ln", [c["H"]], "f32", "weight"),
                (f"l{l}_pre_mlp_ln", [c["H"]], "f32", "weight"),
                (f"l{l}_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
                (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
                (f"l{l}_post_mlp_ln", [c["H"]], "f32", "weight"),
            ]
        sp += [("l1_sink", [c["heads"]], "f32", "weight"),
               ("lnf", [c["H"]], "f32", "weight"),
               ("head", [c["V"], c["H"]], "f16", "weight")]
        return sp

    rng = np.random.default_rng(1313)
    raw = {n: rng.normal(0.0, 0.06, size=sh).astype(np.float32)
           for n, sh, _d, role in make_specs(1) if role == "weight"}
    for l in range(2):
        for ln_name in ("pre_attn_ln", "post_attn_ln", "pre_mlp_ln", "post_mlp_ln"):
            raw[f"l{l}_{ln_name}"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        for qkn in ("qnorm", "knorm"):
            raw[f"l{l}_{qkn}"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
    raw["l1_sink"] = rng.normal(-0.5, 0.4, size=[c["heads"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)

    pool_init = {
        k: rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16)
        for k in ("l0_kpool", "l0_vpool", "l1_kpool", "l1_vpool")
    }

    def _rope(h, R):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
        ang = 6.0 * inv
        cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
        return (
            np.broadcast_to(cos[None, None, :], (R, h, c["D"])).copy(),
            np.broadcast_to(sin[None, None, :], (R, h, c["D"])).copy(),
        )

    def make_inputs(R):
        cq, sq = _rope(c["heads"], R)
        ck, sk = _rope(c["Hkv"], R)
        lens = np.arange(R, dtype=np.int32) + 10
        ex = (-0.05 * np.maximum(0, (lens[:, None] - 1) - np.arange(S)[None, :])).astype(np.float32)
        gm = np.where(np.arange(S)[None, :] < lens[:, None], 0.0, -np.inf).astype(np.float32)
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "slots": lens - 1,
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": lens,
            "extra": ex,
            "global_mask": gm,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    pp2_tp2_fp8 = r3._build_plan_r3(
        stages_spec=[((0, 1), 2, False), ((1, 2), 2, True)], profile="test/fp8_rate2", weight_banks=2, rows=2,
    )
    cases = [
        ("gemma3_hybrid_cutter_f16", "ref", "f16", None, 1),
        ("gemma3_hybrid_tp4_f16", "ref", "f16", r3._build_plan_r3(tp=4), 1),
        ("gemma3_hybrid_cp2_tp2_f16", "ref", "f16", r3._build_plan_r3(cp=2, tp=2), 1),
        ("gemma3_hybrid_pp2_tp2_fp8_rate2", "test/fp8_rate2", "fp8", pp2_tp2_fp8, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R in cases:
        sp = r3._fp8_specs(make_specs(R)) if wdt == "fp8" else make_specs(R)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for k, arr in pool_init.items():
            ad[k] = arr.copy()
        step_in = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = r3._run_torch_ref(_Gemma3PostNormHybridStep(c, sp, R=R), sp, ad, step_in)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_Gemma3PostNormHybridStep(c, sp, R=R), sp),
            step_in, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and cname == "gemma3_hybrid_tp4_f16":
            l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
            gu_rows = _chip0_matvec_rows(l1_txt, "l0_wgate_up")
            head_rows = _chip0_matvec_rows(l1_txt, "head")
            exp_gu, exp_head = (2 * c["ffn"]) // 4, c["V"] // 4
            if gu_rows != exp_gu or head_rows != exp_head:
                res["passed"] = False
                res["failure_stage"] = "tp_sharding_check"
                res["error"] = (
                    f"expected chip0 wgate_up={exp_gu}/head={exp_head}, "
                    f"got wgate_up={gu_rows}/head={head_rows}"
                )
            else:
                res["wgate_up_chip0_rows"] = gu_rows
                res["head_chip0_rows"] = head_rows
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            cut_ref = cutter_logits if (plan_d is not None and prof == "ref" and wdt == "f16") else (
                r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a, profile=prof, rows=R)
                if (plan_d is not None and wdt == "fp8") else None
            )
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and prof == "ref" and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


def main():
    ap = argparse.ArgumentParser(description="Round 4 strict blind compiler generalization test suite")
    ap.add_argument("--tiny-starcoder-dir", required=True, help="local dir with bigcode/tiny_starcoder_py")
    ap.add_argument("--codegen-dir", required=True, help="local dir with Salesforce/codegen-350M-mono")
    ap.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT", os.path.join(r3.TSPC_ROOT, "compiler/build/bin/tspc-opt")))
    ap.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED", os.path.join(r3.TSPC_ROOT, "compiler/build/bin/tspc-sched")))
    ap.add_argument("--asm", default=os.environ.get("OTS_ASM") or shutil.which("ots-asm") or "ots-asm")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    report = {
        "tiny_starcoder_py": run_tiny_starcoder_suite(a.tiny_starcoder_dir, a, os.path.join(a.work, "tiny_starcoder_py")),
        "codegen_350m": run_codegen_suite(a.codegen_dir, a, os.path.join(a.work, "codegen_350m")),
        "falcon_parallel_mqa_style": run_falcon_mqa_suite(a, os.path.join(a.work, "falcon_parallel_mqa_style")),
        "deepseek_v3_hybrid_style": run_dsv3_hybrid_suite(a, os.path.join(a.work, "deepseek_v3_hybrid_style")),
        "gemma3_postnorm_hybrid_style": run_gemma3_hybrid_suite(a, os.path.join(a.work, "gemma3_postnorm_hybrid_style")),
        "elapsed_s": round(time.time() - t0, 2),
    }

    total, passed = 0, 0
    print("\n=== Round 4 Strict Blind Generalization Summary ===")
    for model_key in (
        "tiny_starcoder_py",
        "codegen_350m",
        "falcon_parallel_mqa_style",
        "deepseek_v3_hybrid_style",
        "gemma3_postnorm_hybrid_style",
    ):
        for c in report[model_key]["cases"]:
            total += 1
            if c["passed"]:
                passed += 1
                num = f"max_abs_pt={c.get('max_abs_vs_pt')} rel_pt={c.get('rel_max_vs_pt')} cos_pt={c.get('cos_vs_pt')}"
                if "max_abs_vs_cutter" in c:
                    num += f" cut={c['max_abs_vs_cutter']}"
                if c.get("fp8_pair"):
                    num += f" fp8_pair={c['fp8_pair']}"
                extra = f" hf_cos={c['hf_cos_min']} tok={c['hf_next_tok_matches']}" if "hf_cos_min" in c else ""
                print(f"  PASS  {model_key}/{c['name']}  chips={c['chips']}  cyc={c['iss_cycles']}  {num}{extra}")
            else:
                print(f"  FAIL  {model_key}/{c['name']}  stage={c.get('failure_stage')}  err={c.get('error', '')[:240]}")
    report["total_cases"] = total
    report["passed_cases"] = passed
    report["all_passed"] = (passed == total)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nRound 4 Blind Generalization: {passed}/{total} passed in {report['elapsed_s']}s -> {a.out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
