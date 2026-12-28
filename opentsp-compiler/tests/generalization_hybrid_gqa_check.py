#!/usr/bin/env python3
"""Round 5 strict blind compiler generalization test (frozen compiler & tspc/).

Tests 5 completely unseen architectures (20 cases) without modifying compiler or tspc core:
  1. Real pretrained ibm-granite/granite-4.0-350m (GraniteMoeHybridForCausalLM: 28L GQA 16:4,
     MuP multipliers embedding_multiplier=12, attention_multiplier=0.015625,
     residual_multiplier=0.263, logits_scaling=4, fused shared_mlp.input_linear, rope_theta=1e7)
  2. Real pretrained Qwen/Qwen2.5-0.5B (Qwen2ForCausalLM: 24L, non-pow2 heads=14, Hkv=2,
     H=896, ffn=4864, V=151936, QKV biases, rope_theta=1e6, dedicated head TP=4 & 12-chip PP)
  3. command_r_plus_style (2L parallel residual + GQA Hkv=2 + full per-head QK-LayerNorm with
     mean subtraction & bias + fused wgate_up SwiGLU + untied lm_head+bias + logit scaling)
  4. qwen3_moe_gated_hybrid_style (2L heterogeneous: L0 dual_attn_pool_sink + QK-RMSNorm +
     rope_partial + moe_ffn(act='silu', pre_scale=True); L1 paged_attention + QK-RMSNorm +
     rope_partial + moe_ffn(act='situ', pre_scale=True) + shared GeGLU + biased lm_head)
  5. olmo2_mup_scaleout_style (2L Post-LN + MuP 0.5x residual scaling + L0 paged_attention_masked
     / L1 attn_pool_sink + biased wgate_up SwiGLU + biased soft-capped lm_head + 16-chip TP=16)
"""
import shutil
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import generalization_gpt_norm_check as r3  # noqa: E402
import generalization_mqa_parallel_check as r4  # noqa: E402
from tspc import ops  # noqa: E402


def _build_plan_r5(stages_spec, rows=1, profile="ref", weight_banks=2):
    """Build explicit PlanSpec supporting decoder stages, shared_head, and dedicated 'head' stage."""
    meshes, stages = [], []
    chip_off = 0
    for idx, (layer_range, s_tp, tpl) in enumerate(stages_spec):
        mname = f"m{idx}"
        chips = list(range(chip_off, chip_off + s_tp))
        chip_off += s_tp
        meshes.append({"name": mname, "axes": [{"name": "tp", "size": s_tp}], "chips": chips})
        st = {
            "id": idx,
            "mesh": mname,
            "mode": "explicit",
            "chips": chips,
        }
        if tpl == "head":
            st["template"] = "head"
        else:
            st["first_layer"] = layer_range[0]
            st["end_layer"] = layer_range[1]
            if tpl:
                st["template"] = tpl
        stages.append(st)
    p = {
        "version": 1,
        "profile": profile,
        "objective": "latency",
        "rows": rows,
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": meshes,
        "stages": stages,
    }
    if weight_banks != 1:
        p["weight_banks"] = weight_banks
    return p


def _expected_vocab_split_chip0(V, Ph, VL=320):
    if V % Ph == 0 and (V // Ph) % VL == 0:
        return V // Ph
    C = (V + VL - 1) // VL
    if C >= Ph:
        return min(V, (C // Ph + (1 if (C % Ph) > 0 else 0)) * VL)
    return V // Ph


def _rope_arr(D, h, R, pos, theta=10000.0):
    inv = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float64) / D))
    ang = float(pos) * inv
    cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
    sin = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
    return (
        np.broadcast_to(cos[None, None, :], (R, h, D)).copy(),
        np.broadcast_to(sin[None, None, :], (R, h, D)).copy(),
    )


# ---- Model 1: Real Pretrained ibm-granite/granite-4.0-350m -------------------------------------
def _load_granite4(gr_dir):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(gr_dir, "config.json")))
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    D = H // heads
    ffn = int(cfg["shared_intermediate_size"])
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    theta = float(cfg.get("rope_theta", 10000000.0))
    emb_m = float(cfg.get("embedding_multiplier", 1.0))
    attn_m = float(cfg.get("attention_multiplier", D ** -0.5))
    res_m = float(cfg.get("residual_multiplier", 1.0))
    log_s = float(cfg.get("logits_scaling", 1.0))
    q_scale = attn_m * math.sqrt(D)
    f = safe_open(os.path.join(gr_dir, "model.safetensors"), framework="pt")
    wte = f.get_tensor("model.embed_tokens.weight").float().numpy()
    raw = {
        "embed": wte,
        "lnf": f.get_tensor("model.norm.weight").float().numpy(),
        "head": wte,
    }
    for l in range(L):
        p = f"model.layers.{l}."
        raw[f"l{l}_ln1"] = f.get_tensor(p + "input_layernorm.weight").float().numpy()
        # Fold Granite attention_multiplier / (D^-0.5) into q_proj weight (exact power-of-2 scale 0.125).
        raw[f"l{l}_wq"] = (f.get_tensor(p + "self_attn.q_proj.weight").float() * q_scale).numpy()
        raw[f"l{l}_wk"] = f.get_tensor(p + "self_attn.k_proj.weight").float().numpy()
        raw[f"l{l}_wv"] = f.get_tensor(p + "self_attn.v_proj.weight").float().numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "self_attn.o_proj.weight").float().numpy()
        raw[f"l{l}_ln2"] = f.get_tensor(p + "post_attention_layernorm.weight").float().numpy()
        raw[f"l{l}_wgate_up"] = f.get_tensor(p + "shared_mlp.input_linear.weight").float().numpy()
        raw[f"l{l}_wdown"] = f.get_tensor(p + "shared_mlp.output_linear.weight").float().numpy()
    meta = dict(
        L=L, H=H, heads=heads, Hkv=Hkv, D=D, ffn=ffn, V=V,
        eps=eps, theta=theta, emb_m=emb_m, res_m=res_m, log_s=log_s,
    )
    return meta, raw


def _granite4_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, Hkv, D, ffn, V = (
        meta["L"], meta["H"], meta["heads"], meta["Hkv"], meta["D"], meta["ffn"], meta["V"]
    )
    kv_w = Hkv * D
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("cos_q", [R, heads, D], "f32", "runtime"),
        ("sin_q", [R, heads, D], "f32", "runtime"),
        ("cos_k", [R, Hkv, D], "f32", "runtime"),
        ("sin_k", [R, Hkv, D], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, Hkv, D], "f16", "state"),
                 (f"l{l}_vpool", [S, Hkv, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_ln1", [H], "f32", "weight"),
            (f"l{l}_wq", [H, H], wt, "weight"),
            (f"l{l}_wk", [kv_w, H], wt, "weight"),
            (f"l{l}_wv", [kv_w, H], wt, "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"),
            (f"l{l}_ln2", [H], "f32", "weight"),
            (f"l{l}_wgate_up", [2 * ffn, H], wt, "weight"),
            (f"l{l}_wdown", [H, ffn], wt, "weight"),
        ]
    args += [("lnf", [H], "f32", "weight"), ("head", [V, H], wt, "weight")]
    return args


class _Granite4Step(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, Hkv, D, ffn, eps = m["H"], m["heads"], m["Hkv"], m["D"], m["ffn"], m["eps"]
        res_m, inv_log_s = m["res_m"], 1.0 / m["log_s"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            ln1 = r3._rmsnorm_mean(x, a[f"l{l}_ln1"], eps)
            q = ops.rope(r3._lin(ln1, a[f"l{l}_wq"], round_act=ra).reshape(R, heads, D), a["cos_q"], a["sin_q"])
            k = ops.rope(r3._lin(ln1, a[f"l{l}_wk"], round_act=ra).reshape(R, Hkv, D), a["cos_k"], a["sin_k"])
            v = r3._lin(ln1, a[f"l{l}_wv"], round_act=ra).reshape(R, Hkv, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"], round_act=ra) * res_m
            ln2 = r3._rmsnorm_mean(x, a[f"l{l}_ln2"], eps)
            gu = r3._lin(ln2, a[f"l{l}_wgate_up"], round_act=ra)
            mlp_out = r3._lin(F.silu(gu[:, :ffn]) * gu[:, ffn:], a[f"l{l}_wdown"], round_act=ra)
            x = x + mlp_out * res_m
            pools += [kl, vl]
        logits = r3._lin(r3._rmsnorm_mean(x, a["lnf"], eps), a["head"], round_act=ra) * inv_log_s
        return (logits, *pools)


def run_granite4_suite(gr_dir, a, work_dir):
    meta, raw = _load_granite4(gr_dir)
    S, P = 32, 2
    sp_fp32 = _granite4_specs(meta, R=1, P=P, S=S, wdt="f16")
    tab0 = np.arange(P, dtype=np.int32)[None, :]

    def _gr_extra(pos):
        cq, sq = _rope_arr(meta["D"], meta["heads"], 1, pos, meta["theta"])
        ck, sk = _rope_arr(meta["D"], meta["Hkv"], 1, pos, meta["theta"])
        return {
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "tables": tab0, "lens": np.array([pos + 1], dtype=np.int32),
        }

    tok, hf_steps, all_tokens, n_prompt, pt_max_abs, pt_min_cos = r4._preflight_hf_causal(
        gr_dir, "The theory of relativity states that", 3,
        lambda m, sc: _Granite4Step(m, sc, R=1, round_act=False),
        lambda r, tid, pos: (r["embed"][tid] * meta["emb_m"])[None, :],
        meta, raw, sp_fp32, _gr_extra,
    )

    def make_inputs(n_steps):
        seq = []
        for pos in range(n_steps):
            ex = _gr_extra(pos)
            ex["x"] = (raw["embed"][all_tokens[pos]] * meta["emb_m"])[None, :].astype(np.float32).copy()
            ex["slots"] = np.array([pos], dtype=np.int32)
            seq.append(ex)
        return seq

    pp3_head = _build_plan_r5(
        [((0, 9), 2, None), ((9, 18), 2, None), ((18, 28), 2, None), (None, 2, "head")],
        profile="ref", weight_banks=2,
    )
    pp2_tp2 = _build_plan_r5(
        [((0, 18), 2, None), ((18, 28), 2, "shared_head")],
        profile="ref", weight_banks=2,
    )
    # ibm-granite/granite-4.0-350m is bfloat16-native and Layer 2 silu(gate)*up overflows float16 max (65504)
    # in eager PyTorch round_act=True, whereas saturating e4m3 remains finite across all 28 unmodified pretrained layers.
    cases_spec = [
        ("granite4_350m_28L_tp8_fp8", "fp8", r3._build_plan_r3(tp=8, profile="ref", weight_banks=2), 4),
        ("granite4_350m_28L_pp3_head_tp2_fp8", "fp8", pp3_head, 2),
        ("granite4_350m_28L_tp4_fp8", "fp8", r3._build_plan_r3(tp=4, profile="ref", weight_banks=2), 4),
        ("granite4_350m_28L_pp2_tp2_fp8", "fp8", pp2_tp2, 2),
    ]
    out_cases = []
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _granite4_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = r3._run_torch_ref(_Granite4Step(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = r3._run_single_case(
            cname, lambda m=meta, sc=sp: (_Granite4Step(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            if cname == "granite4_350m_28L_tp8_fp8":
                l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
                head_rows = r4._chip0_matvec_rows(l1_txt, "head")
                exp_head = _expected_vocab_split_chip0(meta["V"], 8)
                if head_rows != exp_head:
                    res["passed"] = False
                    res["failure_stage"] = "tp_sharding_check"
                    res["error"] = f"expected chip0 @head rows={exp_head}, got {head_rows}"
                else:
                    res["head_chip0_rows"] = head_rows
        if res["passed"]:
            cut_ref = r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if res["passed"] and res.get("max_abs_vs_cutter", 1.0) != 0.0:
                res["passed"] = False
                res["failure_stage"] = "numerical_accuracy"
                res["error"] = f"vs cutter ref: expected exact 0.0, got {res.get('max_abs_vs_cutter')}"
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
        "prompt": "The theory of relativity states that",
        "hf_tokens_after_prompt": tok.decode([s["next_tok"] for s in hf_steps[n_prompt - 1:]]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 2: Real Pretrained Qwen/Qwen2.5-0.5B -------------------------------------------------
def _load_qwen25(qw_dir):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(qw_dir, "config.json")))
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    D = H // heads
    ffn = int(cfg["intermediate_size"])
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    theta = float(cfg.get("rope_theta", 1000000.0))
    f = safe_open(os.path.join(qw_dir, "model.safetensors"), framework="pt")
    wte = f.get_tensor("model.embed_tokens.weight").float().numpy()
    raw = {
        "embed": wte,
        "lnf": f.get_tensor("model.norm.weight").float().numpy(),
        "head": wte,
    }
    for l in range(L):
        p = f"model.layers.{l}."
        raw[f"l{l}_ln1"] = f.get_tensor(p + "input_layernorm.weight").float().numpy()
        raw[f"l{l}_wq"] = f.get_tensor(p + "self_attn.q_proj.weight").float().numpy()
        raw[f"l{l}_bq"] = f.get_tensor(p + "self_attn.q_proj.bias").float().numpy()
        raw[f"l{l}_wk"] = f.get_tensor(p + "self_attn.k_proj.weight").float().numpy()
        raw[f"l{l}_bk"] = f.get_tensor(p + "self_attn.k_proj.bias").float().numpy()
        raw[f"l{l}_wv"] = f.get_tensor(p + "self_attn.v_proj.weight").float().numpy()
        raw[f"l{l}_bv"] = f.get_tensor(p + "self_attn.v_proj.bias").float().numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "self_attn.o_proj.weight").float().numpy()
        raw[f"l{l}_ln2"] = f.get_tensor(p + "post_attention_layernorm.weight").float().numpy()
        raw[f"l{l}_wgate"] = f.get_tensor(p + "mlp.gate_proj.weight").float().numpy()
        raw[f"l{l}_wup"] = f.get_tensor(p + "mlp.up_proj.weight").float().numpy()
        raw[f"l{l}_wdown"] = f.get_tensor(p + "mlp.down_proj.weight").float().numpy()
    return dict(L=L, H=H, heads=heads, Hkv=Hkv, D=D, ffn=ffn, V=V, eps=eps, theta=theta), raw


def _qwen25_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, Hkv, D, ffn, V = (
        meta["L"], meta["H"], meta["heads"], meta["Hkv"], meta["D"], meta["ffn"], meta["V"]
    )
    kv_w = Hkv * D
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("cos_q", [R, heads, D], "f32", "runtime"),
        ("sin_q", [R, heads, D], "f32", "runtime"),
        ("cos_k", [R, Hkv, D], "f32", "runtime"),
        ("sin_k", [R, Hkv, D], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, Hkv, D], "f16", "state"),
                 (f"l{l}_vpool", [S, Hkv, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_ln1", [H], "f32", "weight"),
            (f"l{l}_wq", [H, H], wt, "weight"), (f"l{l}_bq", [H], "f32", "weight"),
            (f"l{l}_wk", [kv_w, H], wt, "weight"), (f"l{l}_bk", [kv_w], "f32", "weight"),
            (f"l{l}_wv", [kv_w, H], wt, "weight"), (f"l{l}_bv", [kv_w], "f32", "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"),
            (f"l{l}_ln2", [H], "f32", "weight"),
            (f"l{l}_wgate", [ffn, H], wt, "weight"),
            (f"l{l}_wup", [ffn, H], wt, "weight"),
            (f"l{l}_wdown", [H, ffn], wt, "weight"),
        ]
    args += [("lnf", [H], "f32", "weight"), ("head", [V, H], wt, "weight")]
    return args


class _Qwen25Step(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, Hkv, D, eps = m["H"], m["heads"], m["Hkv"], m["D"], m["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            ln1 = r3._rmsnorm_mean(x, a[f"l{l}_ln1"], eps)
            q = ops.rope(r3._lin(ln1, a[f"l{l}_wq"], a[f"l{l}_bq"], round_act=ra).reshape(R, heads, D),
                         a["cos_q"], a["sin_q"])
            k = ops.rope(r3._lin(ln1, a[f"l{l}_wk"], a[f"l{l}_bk"], round_act=ra).reshape(R, Hkv, D),
                         a["cos_k"], a["sin_k"])
            v = r3._lin(ln1, a[f"l{l}_wv"], a[f"l{l}_bv"], round_act=ra).reshape(R, Hkv, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"], round_act=ra)
            ln2 = r3._rmsnorm_mean(x, a[f"l{l}_ln2"], eps)
            g = r3._lin(ln2, a[f"l{l}_wgate"], round_act=ra)
            u = r3._lin(ln2, a[f"l{l}_wup"], round_act=ra)
            x = x + r3._lin(F.silu(g) * u, a[f"l{l}_wdown"], round_act=ra)
            pools += [kl, vl]
        return (r3._lin(r3._rmsnorm_mean(x, a["lnf"], eps), a["head"], round_act=ra), *pools)


def run_qwen25_suite(qw_dir, a, work_dir):
    meta, raw = _load_qwen25(qw_dir)
    S, P = 32, 2
    sp_fp32 = _qwen25_specs(meta, R=1, P=P, S=S, wdt="f16")
    tab0 = np.arange(P, dtype=np.int32)[None, :]

    def _qw_extra(pos):
        cq, sq = _rope_arr(meta["D"], meta["heads"], 1, pos, meta["theta"])
        ck, sk = _rope_arr(meta["D"], meta["Hkv"], 1, pos, meta["theta"])
        return {
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "tables": tab0, "lens": np.array([pos + 1], dtype=np.int32),
        }

    tok, hf_steps, all_tokens, n_prompt, pt_max_abs, pt_min_cos = r4._preflight_hf_causal(
        qw_dir, "Write a Python function to reverse a list:\n", 3,
        lambda m, sc: _Qwen25Step(m, sc, R=1, round_act=False),
        lambda r, tid, pos: r["embed"][tid][None, :],
        meta, raw, sp_fp32, _qw_extra,
    )

    def make_inputs(n_steps):
        seq = []
        for pos in range(n_steps):
            ex = _qw_extra(pos)
            ex["x"] = raw["embed"][all_tokens[pos]][None, :].astype(np.float32).copy()
            ex["slots"] = np.array([pos], dtype=np.int32)
            seq.append(ex)
        return seq

    pp4_head4 = _build_plan_r5(
        [((0, 6), 2, None), ((6, 12), 2, None), ((12, 18), 2, None), ((18, 24), 2, None), (None, 4, "head")],
        profile="ref", weight_banks=2,
    )
    pp4_tp2 = _build_plan_r5(
        [((0, 6), 2, None), ((6, 12), 2, None), ((12, 18), 2, None), ((18, 24), 2, "shared_head")],
        profile="ref", weight_banks=2,
    )
    pp3_tp2 = _build_plan_r5(
        [((0, 10), 2, None), ((10, 20), 2, None), ((20, 24), 2, "shared_head")],
        profile="ref", weight_banks=2,
    )
    pp2_head4 = _build_plan_r5(
        [((0, 12), 2, None), ((12, 24), 2, None), (None, 4, "head")],
        profile="ref", weight_banks=2,
    )
    cases_spec = [
        ("qwen25_05b_24L_pp4_head4_f16", "f16", pp4_head4, 4),
        ("qwen25_05b_24L_pp4_tp2_fp8", "fp8", pp4_tp2, 4),
        ("qwen25_05b_24L_pp3_tp2_fp8", "fp8", pp3_tp2, 2),
        ("qwen25_05b_24L_pp2_head4_fp8", "fp8", pp2_head4, 2),
    ]
    out_cases = []
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _qwen25_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, meta["Hkv"], meta["D"]), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = r3._run_torch_ref(_Qwen25Step(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = r3._run_single_case(
            cname, lambda m=meta, sc=sp: (_Qwen25Step(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            cut_ref = r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref, cos_lim_fp8=0.99)
            if res["passed"] and wdt == "fp8" and res.get("max_abs_vs_cutter", 1.0) != 0.0:
                res["passed"] = False
                res["failure_stage"] = "numerical_accuracy"
                res["error"] = f"vs cutter ref: expected exact 0.0, got {res.get('max_abs_vs_cutter')}"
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
        "prompt": "Write a Python function to reverse a list:\n",
        "hf_tokens_after_prompt": tok.decode([s["next_tok"] for s in hf_steps[n_prompt - 1:]]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 3: command_r_plus_style -------------------------------------------------------------
class _CommandRPlusStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, ffn, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["ffn"], c["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            ln1 = r3._layernorm(x, a[f"l{l}_ln_g"], a[f"l{l}_ln_b"], eps)
            q = ops.rope(
                r3._layernorm(r3._lin(ln1, a[f"l{l}_wq"]).reshape(R, heads, D),
                              a[f"l{l}_qnorm_g"], a[f"l{l}_qnorm_b"], eps),
                a["cos_q"], a["sin_q"],
            )
            k = ops.rope(
                r3._layernorm(r3._lin(ln1, a[f"l{l}_wk"]).reshape(R, Hkv, D),
                              a[f"l{l}_knorm_g"], a[f"l{l}_knorm_b"], eps),
                a["cos_k"], a["sin_k"],
            )
            v = r3._lin(ln1, a[f"l{l}_wv"]).reshape(R, Hkv, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = r3._lin(ctx.reshape(R, H), a[f"l{l}_wo"])
            gu = r3._lin(ln1, a[f"l{l}_wgate_up"])
            mlp_out = r3._lin(F.silu(gu[:, :ffn]) * gu[:, ffn:], a[f"l{l}_wdown"])
            x = x + (attn_out + mlp_out)
            pools += [kl, vl]
        lnf = r3._layernorm(x, a["lnf_g"], a["lnf_b"], eps)
        logits = r3._lin(lnf, a["head"], a["head_bias"]) * c["logit_scale"]
        return (logits, *pools)


def run_command_r_plus_suite(a, work_dir):
    c = dict(L=2, H=512, heads=8, Hkv=2, D=64, ffn=1024, V=1024, S=32, P=2, eps=1e-5, logit_scale=0.5)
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
                (f"l{l}_ln_g", [c["H"]], "f32", "weight"), (f"l{l}_ln_b", [c["H"]], "f32", "weight"),
                (f"l{l}_wq", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_qnorm_g", [c["D"]], "f32", "weight"), (f"l{l}_qnorm_b", [c["D"]], "f32", "weight"),
                (f"l{l}_wk", [kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_knorm_g", [c["D"]], "f32", "weight"), (f"l{l}_knorm_b", [c["D"]], "f32", "weight"),
                (f"l{l}_wv", [kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
                (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
            ]
        sp += [
            ("lnf_g", [c["H"]], "f32", "weight"), ("lnf_b", [c["H"]], "f32", "weight"),
            ("head_bias", [c["V"]], "f32", "weight"), ("head", [c["V"], c["H"]], "f16", "weight"),
        ]
        return sp

    rng = np.random.default_rng(1414)
    raw = {n: rng.normal(0.0, 0.06, size=sh).astype(np.float32)
           for n, sh, _d, role in make_specs(1) if role == "weight"}
    for l in range(c["L"]):
        raw[f"l{l}_ln_g"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        raw[f"l{l}_qnorm_g"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
        raw[f"l{l}_knorm_g"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
    raw["lnf_g"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)

    kpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]
    vpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]

    def make_inputs(R):
        cq, sq = _rope_arr(c["D"], c["heads"], R, 4.0)
        ck, sk = _rope_arr(c["D"], c["Hkv"], R, 4.0)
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
        ("cmdr_cutter_f16", "ref", "f16", None, 1),
        ("cmdr_tp4_f16", "ref", "f16", r3._build_plan_r3(tp=4), 1),
        ("cmdr_cp2_tp2_f16", "ref", "f16", r3._build_plan_r3(cp=2, tp=2), 1),
        ("cmdr_pp2_tp2_fp8_rate2", "test/fp8_rate2", "fp8", pp2_tp2_fp8, 2),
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
        ref_logits = r3._run_torch_ref(_CommandRPlusStep(c, sp, R=R), sp, ad, step_in)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_CommandRPlusStep(c, sp, R=R), sp),
            step_in, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and cname == "cmdr_tp4_f16":
            l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
            gu_rows = r4._chip0_matvec_rows(l1_txt, "l0_wgate_up")
            head_rows = r4._chip0_matvec_rows(l1_txt, "head")
            exp_gu, exp_head = (2 * c["ffn"]) // 4, _expected_vocab_split_chip0(c["V"], 4)
            if gu_rows != exp_gu or head_rows != exp_head:
                res["passed"] = False
                res["failure_stage"] = "tp_sharding_check"
                res["error"] = f"expected chip0 wgate_up={exp_gu}/head={exp_head}, got {gu_rows}/{head_rows}"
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


# ---- Model 4: qwen3_moe_gated_hybrid_style -----------------------------------------------------
class _Qwen3MoeHybridStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, rd, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["rd"], c["eps"]
        a = dict(zip(self.names, args))
        x = a["x"]

        # Layer 0: dual_attn_pool_sink + QK-RMSNorm + rope_partial + moe_ffn(act='silu', pre_scale=True)
        ln0 = r3._rmsnorm_mean(x, a["l0_ln1"], eps)
        q0 = ops.rope_partial(
            r3._rmsnorm_mean(r3._lin(ln0, a["l0_wq"]).reshape(R, heads, D), a["l0_qnorm"], eps),
            a["cos_q"], a["sin_q"], rd,
        )
        k0 = ops.rope_partial(
            r3._rmsnorm_mean(r3._lin(ln0, a["l0_wk"]).reshape(R, Hkv, D), a["l0_knorm"], eps),
            a["cos_k"], a["sin_k"], rd,
        )
        w0p = ops.kv_write(a["l0_wpool"], k0, a["slots"])
        c0p = ops.kv_write(a["l0_cpool"], k0, a["slots"])
        ctx0 = ops.dual_attn_pool_sink(q0, w0p, a["wmask"], c0p, a["cmask"], a["l0_sink"])
        x = x + r3._lin(ctx0.reshape(R, H), a["l0_wo"])
        xm0 = r3._rmsnorm_mean(x, a["l0_ln2"], eps)
        sc0 = torch.softmax(r3._lin(xm0, a["l0_router"]), dim=-1)
        m0 = ops.topk_mask(sc0, c["topk"])
        rw0 = sc0 * m0
        w0 = rw0 * (1.0 / rw0.sum(dim=-1, keepdim=True))
        x = x + ops.moe_ffn(xm0, w0, a["l0_w13"], a["l0_w2"], act="silu", act_p0=7.0, pre_scale=True, round_f16=True)

        # Layer 1: paged_attention + QK-RMSNorm + rope_partial + moe_ffn(act='situ', pre_scale=True) + shared GeGLU
        ln1 = r3._rmsnorm_mean(x, a["l1_ln1"], eps)
        q1 = ops.rope_partial(
            r3._rmsnorm_mean(r3._lin(ln1, a["l1_wq"]).reshape(R, heads, D), a["l1_qnorm"], eps),
            a["cos_q"], a["sin_q"], rd,
        )
        k1 = ops.rope_partial(
            r3._rmsnorm_mean(r3._lin(ln1, a["l1_wk"]).reshape(R, Hkv, D), a["l1_knorm"], eps),
            a["cos_k"], a["sin_k"], rd,
        )
        v1 = r3._lin(ln1, a["l1_wv"]).reshape(R, Hkv, D)
        k1p = ops.kv_write(a["l1_kpool"], k1, a["slots"])
        v1p = ops.kv_write(a["l1_vpool"], v1, a["slots"])
        ctx1 = ops.paged_attention(q1, k1p, v1p, a["tables"], a["lens"])
        x = x + r3._lin(ctx1.reshape(R, H), a["l1_wo"])
        xm1 = r3._rmsnorm_mean(x, a["l1_ln2"], eps)
        sc1 = torch.sigmoid(r3._lin(xm1, a["l1_router"], a["l1_router_bias"]))
        m1 = ops.topk_mask(sc1, c["topk"])
        rw1 = sc1 * m1
        w1 = rw1 * (1.0 / rw1.sum(dim=-1, keepdim=True))
        moe1 = ops.moe_ffn(xm1, w1, a["l1_w13"], a["l1_w2"],
                           act="situ", act_p0=4.0, act_p1=25.0, pre_scale=True, round_f16=True)
        sgu = r3._lin(xm1, a["l1_shared_wgate_up"])
        sh_out = r3._lin(r3._gelu_tanh(sgu[:, :c["shared_i"]]) * sgu[:, c["shared_i"]:], a["l1_shared_wdown"])
        x = x + (moe1 + sh_out)

        logits = r3._lin(r3._rmsnorm_mean(x, a["lnf"], eps), a["head"], a["head_bias"])
        return (logits, w0p, c0p, k1p, v1p)


def run_qwen3_moe_hybrid_suite(a, work_dir):
    c = dict(H=512, heads=8, Hkv=2, D=64, rd=32, moe_i=256, shared_i=256,
             E=4, topk=2, V=640, S=32, S2=32, P=2, eps=1e-5)
    S, S2, P, kv_w = c["S"], c["S2"], c["P"], c["Hkv"] * c["D"]

    def make_specs(R):
        return [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("cos_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("sin_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("wmask", [R, S], "f32", "runtime"),
            ("cmask", [R, S2], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("l0_wpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_cpool", [S2, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_ln1", [c["H"]], "f32", "weight"),
            ("l0_wq", [c["H"], c["H"]], "f16", "weight"),
            ("l0_qnorm", [c["D"]], "f32", "weight"),
            ("l0_wk", [kv_w, c["H"]], "f16", "weight"),
            ("l0_knorm", [c["D"]], "f32", "weight"),
            ("l0_sink", [c["heads"]], "f32", "weight"),
            ("l0_wo", [c["H"], c["H"]], "f16", "weight"),
            ("l0_ln2", [c["H"]], "f32", "weight"),
            ("l0_router", [c["E"], c["H"]], "f16", "weight"),
            ("l0_w13", [c["E"], 2 * c["moe_i"], c["H"]], "f16", "weight"),
            ("l0_w2", [c["E"], c["H"], c["moe_i"]], "f16", "weight"),
            ("l1_ln1", [c["H"]], "f32", "weight"),
            ("l1_wq", [c["H"], c["H"]], "f16", "weight"),
            ("l1_qnorm", [c["D"]], "f32", "weight"),
            ("l1_wk", [kv_w, c["H"]], "f16", "weight"),
            ("l1_knorm", [c["D"]], "f32", "weight"),
            ("l1_wv", [kv_w, c["H"]], "f16", "weight"),
            ("l1_wo", [c["H"], c["H"]], "f16", "weight"),
            ("l1_ln2", [c["H"]], "f32", "weight"),
            ("l1_router", [c["E"], c["H"]], "f16", "weight"),
            ("l1_router_bias", [c["E"]], "f32", "weight"),
            ("l1_w13", [c["E"], 2 * c["moe_i"], c["H"]], "f16", "weight"),
            ("l1_w2", [c["E"], c["H"], c["moe_i"]], "f16", "weight"),
            ("l1_shared_wgate_up", [2 * c["shared_i"], c["H"]], "f16", "weight"),
            ("l1_shared_wdown", [c["H"], c["shared_i"]], "f16", "weight"),
            ("lnf", [c["H"]], "f32", "weight"),
            ("head_bias", [c["V"]], "f32", "weight"),
            ("head", [c["V"], c["H"]], "f16", "weight"),
        ]

    rng = np.random.default_rng(1515)
    raw = {n: rng.normal(0.0, 0.06, size=sh).astype(np.float32)
           for n, sh, _d, role in make_specs(1) if role == "weight"}
    for gn in ("l0_ln1", "l0_ln2", "l1_ln1", "l1_ln2", "lnf"):
        raw[gn] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    for qkn in ("l0_qnorm", "l0_knorm", "l1_qnorm", "l1_knorm"):
        raw[qkn] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
    raw["l0_sink"] = rng.normal(-0.5, 0.4, size=[c["heads"]]).astype(np.float32)

    pool_init = {
        k: rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16)
        for k in ("l0_wpool", "l0_cpool", "l1_kpool", "l1_vpool")
    }

    def _partial_rope(h, R):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["rd"], 2, dtype=np.float64) / c["rd"]))
        ang = 2.5 * inv
        cos = np.ones(c["D"], dtype=np.float32)
        sin = np.zeros(c["D"], dtype=np.float32)
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        cos[:c["rd"] // 2] = cs
        cos[c["rd"] // 2:c["rd"]] = cs
        sin[:c["rd"] // 2] = -sn
        sin[c["rd"] // 2:c["rd"]] = sn
        return (
            np.broadcast_to(cos[None, None, :], (R, h, c["D"])).copy(),
            np.broadcast_to(sin[None, None, :], (R, h, c["D"])).copy(),
        )

    def make_inputs(R):
        cq, sq = _partial_rope(c["heads"], R)
        ck, sk = _partial_rope(c["Hkv"], R)
        lens = np.arange(R, dtype=np.int32) + 4
        slots = lens - 1
        wm = np.where(np.arange(S)[None, :] <= slots[:, None], 0.0, -np.inf).astype(np.float32)
        cm = np.where(np.arange(S2)[None, :] <= slots[:, None], 0.0, -np.inf).astype(np.float32)
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "wmask": wm, "cmask": cm,
            "slots": slots,
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": lens,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    cases = [
        ("q3moe_cutter_f16", "ref", "f16", None, 1, 1),
        ("q3moe_ep2_tp2_f16", "ref", "f16", r3._build_plan_r3(ep=2, tp=2), 1, 1),
        ("q3moe_dp2_ep2_tp2_f16", "ref", "f16",
         r3._build_plan_r3(dp=2, ep=2, tp=2, dp_attn=True, rows=2), 2, 2),
        ("q3moe_dp2_ep2_fp8_rate2", "test/fp8_rate2", "fp8",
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
        ref_logits = r3._run_torch_ref(_Qwen3MoeHybridStep(c, sp, R=R // dp_ref), sp, ad, step_ins, dp=dp_ref)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_Qwen3MoeHybridStep(c, sp, R=R), sp),
            step_ins, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
            verify_pools=(dp_ref == 1),
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            if cname == "q3moe_dp2_ep2_fp8_rate2":
                ad_ref1 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in ad.items()}
                ref1_plan = r3._build_plan_r3(dp=2, ep=2, dp_attn=True, rows=2, profile="ref")
                ref1_res = r3._run_single_case(
                    cname + "_ref1", lambda c=c, sp=sp, R=R: (_Qwen3MoeHybridStep(c, sp, R=R), sp),
                    step_ins, ad_ref1, a, case_dir + "_ref1", profile="ref", plan_dict=ref1_plan, rows=R,
                    verify_pools=(dp_ref == 1),
                )
                if not ref1_res["passed"]:
                    res["passed"] = False
                    res["failure_stage"] = ref1_res.get("failure_stage", "ref1_failed")
                    res["error"] = f"ref1 reference failed: {ref1_res.get('error', '')}"
                else:
                    ref_rate1_logits = ref1_res.pop("logits")
                    r3._verify_case_numerics(
                        res, logits_list, ref_logits, wdt,
                        cutter_logits=ref_rate1_logits, cos_lim_fp8=0.985,
                    )
                    if res["passed"] and res.get("max_abs_vs_cutter") != 0.0:
                        res["passed"] = False
                        res["failure_stage"] = "numerical_accuracy"
                        res["error"] = f"vs ref rate=1: expected exact 0.0, got {res.get('max_abs_vs_cutter')}"
            else:
                cut_ref = cutter_logits if (plan_d is not None and R == 1 and wdt == "f16") else (
                    r3._run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a, profile=prof, rows=R)
                    if (plan_d is not None and dp_ref == 1 and wdt == "fp8") else None
                )
                r3._verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and R == 1 and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 5: olmo2_mup_scaleout_style ---------------------------------------------------------
class _Olmo2MupStep(torch.nn.Module):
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

        # Layer 0: paged_attention_masked + MuP 0.5x branch + Post-LN + biased wgate_up SwiGLU + Post-LN
        qkv0 = r3._lin(x, a["l0_wqkv"])
        q0 = ops.rope(qkv0[:, :H].reshape(R, heads, D), a["cos_q"], a["sin_q"])
        k0 = ops.rope(qkv0[:, H:H + kv_w].reshape(R, Hkv, D), a["cos_k"], a["sin_k"])
        v0 = qkv0[:, H + kv_w:].reshape(R, Hkv, D)
        k0p = ops.kv_write(a["l0_kpool"], k0, a["slots"])
        v0p = ops.kv_write(a["l0_vpool"], v0, a["slots"])
        ctx0 = ops.paged_attention_masked(q0, k0p, v0p, a["tables"], a["lens"], a["extra"])
        x = r3._layernorm(x + r3._lin(ctx0.reshape(R, H), a["l0_wo"]) * 0.5, a["l0_ln1_g"], a["l0_ln1_b"], eps)
        gu0 = r3._lin(x, a["l0_wgate_up"], a["l0_bgate_up"])
        mlp0 = r3._lin(F.silu(gu0[:, :ffn]) * gu0[:, ffn:], a["l0_wdown"], a["l0_bdown"])
        x = r3._layernorm(x + mlp0 * 0.5, a["l0_ln2_g"], a["l0_ln2_b"], eps)

        # Layer 1: attn_pool_sink + MuP 0.5x branch + Post-LN + biased wgate_up SwiGLU + Post-LN
        qkv1 = r3._lin(x, a["l1_wqkv"])
        q1 = ops.rope(qkv1[:, :H].reshape(R, heads, D), a["cos_q"], a["sin_q"])
        k1 = ops.rope(qkv1[:, H:H + kv_w].reshape(R, Hkv, D), a["cos_k"], a["sin_k"])
        v1 = qkv1[:, H + kv_w:].reshape(R, Hkv, D)
        k1p = ops.kv_write(a["l1_kpool"], k1, a["slots"])
        v1p = ops.kv_write(a["l1_vpool"], v1, a["slots"])
        ctx1 = ops.attn_pool_sink(q1, k1p, v1p, a["global_mask"], a["l1_sink"])
        x = r3._layernorm(x + r3._lin(ctx1.reshape(R, H), a["l1_wo"]) * 0.5, a["l1_ln1_g"], a["l1_ln1_b"], eps)
        gu1 = r3._lin(x, a["l1_wgate_up"], a["l1_bgate_up"])
        mlp1 = r3._lin(F.silu(gu1[:, :ffn]) * gu1[:, ffn:], a["l1_wdown"], a["l1_bdown"])
        x = r3._layernorm(x + mlp1 * 0.5, a["l1_ln2_g"], a["l1_ln2_b"], eps)

        raw_logits = r3._lin(x, a["head"], a["head_bias"])
        logits = cap * torch.tanh(raw_logits * (1.0 / cap))
        return (logits, k0p, v0p, k1p, v1p)


def run_olmo2_mup_suite(a, work_dir):
    c = dict(H=1024, heads=16, Hkv=4, D=64, ffn=1024, V=1024, S=32, P=2, eps=1e-5, cap=30.0)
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
                (f"l{l}_wqkv", [c["H"] + 2 * kv_w, c["H"]], "f16", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_ln1_g", [c["H"]], "f32", "weight"), (f"l{l}_ln1_b", [c["H"]], "f32", "weight"),
                (f"l{l}_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
                (f"l{l}_bgate_up", [2 * c["ffn"]], "f32", "weight"),
                (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
                (f"l{l}_bdown", [c["H"]], "f32", "weight"),
                (f"l{l}_ln2_g", [c["H"]], "f32", "weight"), (f"l{l}_ln2_b", [c["H"]], "f32", "weight"),
            ]
        sp += [
            ("l1_sink", [c["heads"]], "f32", "weight"),
            ("head_bias", [c["V"]], "f32", "weight"),
            ("head", [c["V"], c["H"]], "f16", "weight"),
        ]
        return sp

    rng = np.random.default_rng(1616)
    raw = {n: rng.normal(0.0, 0.05, size=sh).astype(np.float32)
           for n, sh, _d, role in make_specs(1) if role == "weight"}
    for l in range(2):
        raw[f"l{l}_ln1_g"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        raw[f"l{l}_ln2_g"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["l1_sink"] = rng.normal(-0.5, 0.4, size=[c["heads"]]).astype(np.float32)

    pool_init = {
        k: rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16)
        for k in ("l0_kpool", "l0_vpool", "l1_kpool", "l1_vpool")
    }

    def make_inputs(R):
        cq, sq = _rope_arr(c["D"], c["heads"], R, 7.0)
        ck, sk = _rope_arr(c["D"], c["Hkv"], R, 7.0)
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
        ("olmo2_mup_cutter_f16", "ref", "f16", None, 1),
        ("olmo2_mup_tp16_f16", "ref", "f16", r3._build_plan_r3(tp=16), 1),
        ("olmo2_mup_cp2_tp4_f16", "ref", "f16", r3._build_plan_r3(cp=2, tp=4), 1),
        ("olmo2_mup_pp2_tp2_fp8_rate2", "test/fp8_rate2", "fp8", pp2_tp2_fp8, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R in cases:
        sp = r3._fp8_specs(make_specs(R)) if wdt == "fp8" else make_specs(R)
        ad = r3._quantize_weights_np(raw, sp, wdt)
        for k, arr in pool_init.items():
            ad[k] = arr.copy()
        step_in = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = r3._run_torch_ref(_Olmo2MupStep(c, sp, R=R), sp, ad, step_in)
        res = r3._run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_Olmo2MupStep(c, sp, R=R), sp),
            step_in, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and cname == "olmo2_mup_tp16_f16":
            l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
            gu_rows = r4._chip0_matvec_rows(l1_txt, "l0_wgate_up")
            exp_gu = (2 * c["ffn"]) // 16
            if gu_rows != exp_gu:
                res["passed"] = False
                res["failure_stage"] = "tp_sharding_check"
                res["error"] = f"expected chip0 l0_wgate_up rows={exp_gu}, got {gu_rows}"
            else:
                res["wgate_up_chip0_rows"] = gu_rows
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
    ap = argparse.ArgumentParser(description="Round 5 strict blind compiler generalization test suite")
    ap.add_argument("--granite-dir", required=True, help="local dir with ibm-granite/granite-4.0-350m")
    ap.add_argument("--qwen25-dir", required=True, help="local dir with Qwen/Qwen2.5-0.5B")
    ap.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT", os.path.join(r3.TSPC_ROOT, "compiler/build/bin/tspc-opt")))
    ap.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED", os.path.join(r3.TSPC_ROOT, "compiler/build/bin/tspc-sched")))
    ap.add_argument("--asm", default=os.environ.get("OTS_ASM") or shutil.which("ots-asm") or "ots-asm")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    report = {
        "granite4_350m": run_granite4_suite(a.granite_dir, a, os.path.join(a.work, "granite4_350m")),
        "qwen25_05b": run_qwen25_suite(a.qwen25_dir, a, os.path.join(a.work, "qwen25_05b")),
        "command_r_plus_style": run_command_r_plus_suite(a, os.path.join(a.work, "command_r_plus_style")),
        "qwen3_moe_gated_hybrid_style": run_qwen3_moe_hybrid_suite(a, os.path.join(a.work, "qwen3_moe_gated_hybrid_style")),
        "olmo2_mup_scaleout_style": run_olmo2_mup_suite(a, os.path.join(a.work, "olmo2_mup_scaleout_style")),
        "elapsed_s": round(time.time() - t0, 2),
    }

    total, passed = 0, 0
    print("\n=== Round 5 Strict Blind Generalization Summary ===")
    for model_key in (
        "granite4_350m",
        "qwen25_05b",
        "command_r_plus_style",
        "qwen3_moe_gated_hybrid_style",
        "olmo2_mup_scaleout_style",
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
    print(f"\nRound 5 Blind Generalization: {passed}/{total} passed in {report['elapsed_s']}s -> {a.out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
