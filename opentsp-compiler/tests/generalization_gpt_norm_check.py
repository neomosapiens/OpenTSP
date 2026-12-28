#!/usr/bin/env python3
"""Round 3 strict blind compiler generalization test (ZERO edits to compiler or tspc core).

Tests 5 completely unseen architectures (20 cases) against the frozen OpenTSP compiler:
  1. Real pretrained EleutherAI/gpt-neo-125m (GPTNeoForCausalLM: 12L, unscaled QK*sqrt(D),
     alternating global paged_attention + local sliding-window paged_attention_masked,
     no QKV biases, learned wpe, gelu_new, V=50257)
  2. Real pretrained openai-community/openai-gpt (OpenAIGPTLMHeadModel: 12L, Conv1D weights,
     Post-LayerNorm, fused c_attn, NO final LayerNorm, gelu_new, V=40478)
  3. olmo2_style (2L, Post-RMSNorm + per-head QK-RMSNorm + GQA + fused QKV + fused wgate_up SwiGLU, CPxTP/PPxTP)
  4. jamba_hybrid_style (2L heterogeneous: L0 attn_pool_sink + dense ReLU^2+bias + Post-RMSNorm;
     L1 paged_attention_masked + MoE + shared ReLU^2 expert+bias + Post-RMSNorm; EP/TP/DP_ATTN/FP8_rate2)
  5. starcoder2_mqa_style (2L extreme MQA Hkv=1 + rope_interleaved + dual_attn_pool_sink +
     fused wgate_up SwiGLU with bias; TP4 HeadRep=4 / CP2xTP2 / PPxTP FP8_rate2)
"""
import shutil
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TSPC_ROOT = os.path.normpath(os.path.join(HERE, ".."))
for p in (TSPC_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from tspc import fx, machine, ops, runtime, step_args, tile_interp, tile_ref as T  # noqa: E402


# ---- Shared math & verification helpers ------------------------------------------------------------
def _lin(x, w, b=None, round_act=True):
    if round_act:
        xr = x.to(torch.float8_e4m3fn).float() if w.dtype == torch.float8_e4m3fn else x.half().float()
    else:
        xr = x
    y = F.linear(xr, w.float())
    return y + b if b is not None else y


def _layernorm(x, g, b, eps):
    h = x.shape[-1]
    d = x - x.sum(-1, keepdim=True) * (1.0 / h)
    var = (d * d).sum(-1, keepdim=True) * (1.0 / h)
    return d * torch.rsqrt(var + eps) * g + b


def _rmsnorm_mean(x, g, eps):
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * g


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


def _cos_sim(a, b):
    af = np.asarray(a, np.float64).ravel()
    bf = np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _assert_bit_eq(a, b, label=""):
    aa, bb = np.asarray(a), np.asarray(b)
    if aa.shape != bb.shape or aa.dtype != bb.dtype:
        raise AssertionError(f"{label}: shape/dtype mismatch {aa.shape}/{aa.dtype} vs {bb.shape}/{bb.dtype}")
    vt = np.uint8 if aa.dtype == np.uint8 else (np.uint16 if aa.dtype == np.float16 else np.uint32)
    if not np.array_equal(aa.view(vt), bb.view(vt)):
        diff = float(np.max(np.abs(aa.astype(np.float32) - bb.astype(np.float32))))
        raise AssertionError(f"{label}: L1 != ISS bit mismatch (max_abs={diff})")


def _dummy_args(specs):
    dt_map = {
        "f32": torch.float32,
        "f16": torch.float16,
        "i32": torch.int32,
        "i64": torch.int64,
        "bf16": torch.bfloat16,
        "f8E4M3FN": torch.float8_e4m3fn,
    }
    return [torch.zeros(1, dtype=dt_map[dt]).expand(sh) for _n, sh, dt, _r in specs]


def _fp8_specs(specs):
    return [(n, sh, "f8E4M3FN" if (role == "weight" and dt == "f16" and len(sh) >= 2) else dt, role)
            for n, sh, dt, role in specs]


def _quantize_weights_np(raw_weights, specs, weight_dtype):
    out = dict(raw_weights)
    for n, sh, dt, role in specs:
        if role != "weight":
            continue
        arr = out[n]
        if weight_dtype == "fp8" and dt == "f8E4M3FN":
            if isinstance(arr, np.ndarray) and arr.dtype == np.uint8:
                continue
            vals = np.asarray(arr, np.float32)
            out[n] = T.to_e4m3(vals).reshape(sh)
        elif dt == "f16":
            out[n] = np.asarray(arr, np.float16).reshape(sh)
        else:
            out[n] = np.asarray(arr, np.float32).reshape(sh)
    return out


def _np_to_torch(arr, dt):
    a = np.ascontiguousarray(arr)
    if dt == "f8E4M3FN":
        if str(a.dtype) == "uint8":
            return torch.from_numpy(a.copy()).view(torch.float8_e4m3fn)
        return torch.from_numpy(a.astype(np.float32)).to(torch.float8_e4m3fn)
    return torch.from_numpy(a.copy())


def _run_torch_ref(mod, specs, quant_args, step_inputs_list, dp=1):
    """Run eager PyTorch reference over exact quantized weights/states (supports dp_attn row slicing)."""
    state_names = [n for n, _sh, _dt, role in specs if role == "state"]
    if dp <= 1:
        t_args = {n: _np_to_torch(quant_args[n], dt) for n, _sh, dt, role in specs if role in ("weight", "state")}
        ref_logits = []
        with torch.no_grad():
            for s_in in step_inputs_list:
                for n, _sh, dt, role in specs:
                    if role == "runtime":
                        t_args[n] = _np_to_torch(s_in[n], dt)
                outs = mod(*[t_args[n] for n, _sh, _dt, _r in specs])
                for idx, sname in enumerate(state_names):
                    t_args[sname] = outs[1 + idx]
                ref_logits.append(outs[0].float().numpy().copy())
        return ref_logits

    t_weights = {n: _np_to_torch(quant_args[n], dt) for n, _sh, dt, role in specs if role == "weight"}
    dp_states = [
        {n: _np_to_torch(quant_args[n], dt) for n, _sh, dt, role in specs if role == "state"}
        for _ in range(dp)
    ]
    R = int(specs[0][1][0])
    rloc = R // dp
    ref_logits = []
    with torch.no_grad():
        for s_in in step_inputs_list:
            row_parts = []
            for d in range(dp):
                sl = slice(d * rloc, (d + 1) * rloc)
                call_args = []
                for n, _sh, dt, role in specs:
                    if role == "weight":
                        call_args.append(t_weights[n])
                    elif role == "state":
                        call_args.append(dp_states[d][n])
                    else:
                        call_args.append(_np_to_torch(s_in[n][sl], dt))
                outs = mod(*call_args)
                for idx, sname in enumerate(state_names):
                    dp_states[d][sname] = outs[1 + idx]
                row_parts.append(outs[0].float())
            ref_logits.append(torch.cat(row_parts, dim=0).numpy().copy())
    return ref_logits


def _verify_case_numerics(res, iss_logits, ref_logits, wdt, cutter_logits=None, cos_lim_fp8=0.995):
    """Attach max_abs_vs_pt / rel_max_vs_pt / cos_vs_pt / max_abs_vs_cutter and enforce accuracy."""
    if not res["passed"]:
        return
    ref_scale = max(1.0, max(float(np.max(np.abs(np.asarray(b, np.float32)))) for b in ref_logits))
    max_abs = max(float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
                  for a, b in zip(iss_logits, ref_logits))
    min_cos = min(_cos_sim(a, b) for a, b in zip(iss_logits, ref_logits))
    max_cut = None
    if cutter_logits is not None:
        max_cut = max(float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
                      for a, b in zip(iss_logits, cutter_logits))
    if (
        not np.isfinite(max_abs)
        or not np.isfinite(min_cos)
        or (max_cut is not None and not np.isfinite(max_cut))
    ):
        res["passed"] = False
        res["failure_stage"] = "numerical_accuracy"
        res["error"] = f"non-finite numerical error: max_abs={max_abs}, min_cos={min_cos}, max_cut={max_cut}"
        return
    res["max_abs_vs_pt"] = round(max_abs, 6)
    res["rel_max_vs_pt"] = round(max_abs / ref_scale, 7)
    res["cos_vs_pt"] = round(min_cos, 7)
    if max_cut is not None:
        res["max_abs_vs_cutter"] = round(max_cut, 6)
    max_lim = max(0.05, 0.005 * ref_scale) if wdt == "f16" else max(1.0, 0.25 * ref_scale)
    cos_lim = 0.99995 if wdt == "f16" else cos_lim_fp8
    if max_abs >= max_lim or min_cos < cos_lim:
        res["passed"] = False
        res["failure_stage"] = "numerical_accuracy"
        res["error"] = (
            f"vs PyTorch ref: max_abs={max_abs:.6f} (lim {max_lim:.6f}), "
            f"min_cos={min_cos:.7f} (lim {cos_lim})"
        )
        return
    if max_cut is not None:
        cut_lim = max(0.01, 0.005 * ref_scale) if wdt == "f16" else max(1e-3, 1e-4 * ref_scale)
        if max_cut >= cut_lim:
            res["passed"] = False
            res["failure_stage"] = "numerical_accuracy"
            res["error"] = f"vs cutter ref: max_abs={max_cut:.6f} (lim {cut_lim:.6f})"


def _build_plan_r3(tp=1, ep=1, cp=1, dp=1, dp_attn=False, stages_spec=None,
                   rows=1, profile="ref", weight_banks=2):
    """Build PlanSpec dict for arbitrary DP/EP/CP/TP or multi-stage PPxTP placement."""
    if stages_spec is not None:
        meshes, stages = [], []
        chip_off = 0
        for idx, (n_layers_range, s_tp, is_last) in enumerate(stages_spec):
            mname = f"m{idx}"
            chips = list(range(chip_off, chip_off + s_tp))
            chip_off += s_tp
            meshes.append({"name": mname, "axes": [{"name": "tp", "size": s_tp}], "chips": chips})
            st = {
                "id": idx,
                "mesh": mname,
                "mode": "explicit",
                "chips": chips,
                "first_layer": n_layers_range[0],
                "end_layer": n_layers_range[1],
            }
            if is_last:
                st["template"] = "shared_head"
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

    tot = dp * ep * cp * tp
    axes = []
    if dp > 1:
        axes.append({"name": "dp", "size": dp})
    if ep > 1:
        axes.append({"name": "ep", "size": ep})
    if cp > 1:
        axes.append({"name": "cp", "size": cp})
    if tp > 1 or not axes:
        axes.append({"name": "tp", "size": tp})
    st = {"id": 0, "mesh": "m0", "mode": "explicit", "chips": list(range(tot))}
    if ep > 1:
        st["ep"] = ep
    if dp_attn:
        st["template"] = "dp_attn"
    p = {
        "version": 1,
        "profile": profile,
        "objective": "latency",
        "rows": rows,
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": [{"name": "m0", "axes": axes, "chips": list(range(tot))}],
        "stages": [st],
    }
    if weight_banks != 1:
        p["weight_banks"] = weight_banks
    return p


class StageError(RuntimeError):
    def __init__(self, stage, msg):
        super().__init__(msg)
        self.stage = stage


def _run_cmd(cmd, stage):
    p = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if p.returncode != 0:
        raise StageError(stage, f"cmd failed (rc={p.returncode}): {' '.join(cmd)}\nSTDERR:\n{p.stderr[-1500:]}\nSTDOUT:\n{p.stdout[-800:]}")
    return p


def _make_vis(step_args_full):
    if "tables" in step_args_full and "lens" in step_args_full:
        tab = step_args_full["tables"]
        lens = step_args_full["lens"]
        return lambda r, tab=tab, lens=lens: [int(tab[r, c // 16]) * 16 + c % 16 for c in range(int(lens[r]))]
    return lambda _r: []


def _run_cutter_l1_ref(l0_path, specs, args_dict, step_inputs_list, a, profile="ref", rows=1):
    l1_text = _run_cmd([
        a.tspc_opt, f"--tspc-machine={profile}",
        f"--tspc-lower-general=machine={profile}", "--mlir-print-op-generic", l0_path,
    ], "cutter_l1_ref").stdout
    machine.use(profile)
    vl = machine.get().vlanes
    l1_res = step_args.residents(specs, args_dict, vl, l1_text=l1_text)
    desc = step_args.arg_listing(l1_text)
    V = int(specs[-1][1][0])
    cutter_logits = []
    for s_in in step_inputs_list:
        step_args_full = dict(args_dict)
        step_args_full.update(s_in)
        la = step_args.l1_args(desc, step_args_full, vl, _make_vis(step_args_full))
        l1_outs = tile_interp.run(l1_text, l1_res, la)
        cutter_logits.append(step_args.logits_of(l1_outs, rows, V, vl))
    return cutter_logits


def _run_single_case(name, build_fn, step_inputs_list, args_dict, a, work_dir,
                     profile="ref", plan_dict=None, weight_banks=2, rows=1, verify_pools=True):
    """Compile and execute a model case, tagging any failure by exact pipeline stage."""
    os.makedirs(work_dir, exist_ok=True)
    t0 = time.time()
    try:
        try:
            mod, specs = build_fn()
        except Exception as e:
            raise StageError("model_build", traceback.format_exc()) from e

        try:
            l0_text = fx.module(mod, specs, _dummy_args(specs), name=name)
            l0_path = os.path.join(work_dir, "step.l0.mlir")
            open(l0_path, "w").write(l0_text)
        except Exception as e:
            raise StageError("fx_export", traceback.format_exc()) from e

        opt_cmd = [a.tspc_opt, f"--tspc-machine={profile}"]
        l1_path = os.path.join(work_dir, "step.l1.mlir")
        sched_cmd = [
            a.tspc_sched, "--system", l1_path,
            "-o", os.path.join(work_dir, "sys"),
            "--manifest", os.path.join(work_dir, "sys.json"),
            "--ots-asm", a.asm,
            f"--machine={profile}",
            f"--weight-banks={weight_banks}",
            "--max-chips=4096",
        ]
        if plan_dict is not None:
            plan_path = os.path.join(work_dir, "plan.json")
            json.dump(plan_dict, open(plan_path, "w"), indent=2)
            opt_cmd.append(f"--tspc-partition=plan={plan_path} machine={profile}")
            sched_cmd.append(f"--plan={plan_path}")
        opt_cmd += [f"--tspc-lower-general=machine={profile}", "--mlir-print-op-generic", l0_path]

        l1_text = _run_cmd(opt_cmd, "tspc_opt").stdout
        open(l1_path, "w").write(l1_text)

        _run_cmd(sched_cmd, "tspc_sched")
        man = json.load(open(os.path.join(work_dir, "sys.json")))

        try:
            machine.use(profile)
            vl = machine.get().vlanes
            l1_res = step_args.residents(specs, args_dict, vl, l1_text=l1_text)
            iss_res = {k: v.copy() for k, v in l1_res.items()}
            desc = step_args.arg_listing(l1_text)
        except Exception as e:
            raise StageError("resident_pack", traceback.format_exc()) from e

        try:
            rt = runtime.Runtime(man, iss_res, a.asm, link_latency=209)
        except Exception as e:
            raise StageError("iss_runtime", traceback.format_exc()) from e

        iss_logits, cycles = [], []
        V = int(specs[-1][1][0]) if specs[-1][0] in ("head", "wte", "lm_head") else None
        for step_idx, s_in in enumerate(step_inputs_list):
            step_args_full = dict(args_dict)
            step_args_full.update(s_in)
            la = step_args.l1_args(desc, step_args_full, vl, _make_vis(step_args_full))

            try:
                l1_outs = tile_interp.run(l1_text, l1_res, la)
            except Exception as e:
                raise StageError("l1_interp", f"step {step_idx}:\n{traceback.format_exc()}") from e

            try:
                iss_outs, cyc = rt.step(la, [int(x) for x in step_args_full["slots"]])
                cycles.append(cyc)
            except Exception as e:
                raise StageError("iss_runtime", f"step {step_idx}:\n{traceback.format_exc()}") from e

            try:
                if len(iss_outs) != len(l1_outs):
                    raise AssertionError(f"out count {len(iss_outs)} != {len(l1_outs)}")
                for oi, (yo, lo) in enumerate(zip(iss_outs, l1_outs)):
                    _assert_bit_eq(yo, lo, label=f"{name}/step{step_idx}/out[{oi}]")
            except Exception as e:
                raise StageError("bit_exact", str(e)) from e

            if V is not None:
                iss_logits.append(step_args.logits_of(iss_outs, rows, V, vl))

        if verify_pools:
            try:
                for sym, p_iss in rt.pools().items():
                    _assert_bit_eq(p_iss, l1_res[sym], label=f"{name}/pool[{sym}]")
            except Exception as e:
                raise StageError("bit_exact", str(e)) from e

        chip_list = man.get("chip", [])
        return {
            "name": name,
            "passed": True,
            "profile": profile,
            "chips": int(man["chips"]),
            "schedule_end": max([int(c.get("last", 0)) for c in chip_list] or [0]),
            "fp8_pair": sum(int(c.get("stats", {}).get("fp8_pair", 0)) for c in chip_list),
            "iss_cycles": cycles,
            "elapsed_s": round(time.time() - t0, 2),
            "logits": iss_logits,
        }
    except StageError as e:
        return {
            "name": name,
            "passed": False,
            "failure_stage": e.stage,
            "error": str(e)[-2000:],
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception:
        return {
            "name": name,
            "passed": False,
            "failure_stage": "unknown",
            "error": traceback.format_exc()[-2000:],
            "elapsed_s": round(time.time() - t0, 2),
        }


# ---- Model 1: Real Pretrained EleutherAI/gpt-neo-125m (GPTNeoForCausalLM) -----------------------
def _load_gpt_neo(neo_dir):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(neo_dir, "config.json")))
    L = int(cfg["num_layers"])
    H = int(cfg["hidden_size"])
    heads = int(cfg["num_heads"])
    D = H // heads
    ffn = int(cfg.get("intermediate_size") or 4 * H)
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    attn_layers = list(cfg["attention_layers"])
    f = safe_open(os.path.join(neo_dir, "model.safetensors"), framework="pt")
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
        raw[f"l{l}_wq"] = f.get_tensor(p + "attn.attention.q_proj.weight").float().numpy()
        raw[f"l{l}_wk"] = f.get_tensor(p + "attn.attention.k_proj.weight").float().numpy()
        raw[f"l{l}_wv"] = f.get_tensor(p + "attn.attention.v_proj.weight").float().numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "attn.attention.out_proj.weight").float().numpy()
        raw[f"l{l}_bo"] = f.get_tensor(p + "attn.attention.out_proj.bias").float().numpy()
        raw[f"l{l}_ln2_g"] = f.get_tensor(p + "ln_2.weight").float().numpy()
        raw[f"l{l}_ln2_b"] = f.get_tensor(p + "ln_2.bias").float().numpy()
        raw[f"l{l}_fc1_w"] = f.get_tensor(p + "mlp.c_fc.weight").float().numpy()
        raw[f"l{l}_fc1_b"] = f.get_tensor(p + "mlp.c_fc.bias").float().numpy()
        raw[f"l{l}_fc2_w"] = f.get_tensor(p + "mlp.c_proj.weight").float().numpy()
        raw[f"l{l}_fc2_b"] = f.get_tensor(p + "mlp.c_proj.bias").float().numpy()
    meta = dict(L=L, H=H, heads=heads, D=D, ffn=ffn, V=V, eps=eps, attn_layers=attn_layers)
    return meta, raw


def _gpt_neo_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, D, ffn, V = meta["L"], meta["H"], meta["heads"], meta["D"], meta["ffn"], meta["V"]
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("extra", [R, S], "f32", "runtime"),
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
            (f"l{l}_wq", [H, H], wt, "weight"),
            (f"l{l}_wk", [H, H], wt, "weight"),
            (f"l{l}_wv", [H, H], wt, "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"), (f"l{l}_bo", [H], "f32", "weight"),
            (f"l{l}_ln2_g", [H], "f32", "weight"), (f"l{l}_ln2_b", [H], "f32", "weight"),
            (f"l{l}_fc1_w", [ffn, H], wt, "weight"), (f"l{l}_fc1_b", [ffn], "f32", "weight"),
            (f"l{l}_fc2_w", [H, ffn], wt, "weight"), (f"l{l}_fc2_b", [H], "f32", "weight"),
        ]
    args += [
        ("lnf_g", [H], "f32", "weight"), ("lnf_b", [H], "f32", "weight"),
        ("head", [V, H], wt, "weight"),
    ]
    return args


class _GptNeoStep(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, D, eps = m["H"], m["heads"], m["D"], m["eps"]
        q_scale = math.sqrt(D)
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            ln1 = _layernorm(x, a[f"l{l}_ln1_g"], a[f"l{l}_ln1_b"], eps)
            q = (_lin(ln1, a[f"l{l}_wq"], round_act=ra) * q_scale).reshape(R, heads, D)
            k = _lin(ln1, a[f"l{l}_wk"], round_act=ra).reshape(R, heads, D)
            v = _lin(ln1, a[f"l{l}_wv"], round_act=ra).reshape(R, heads, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            if m["attn_layers"][l] == "local":
                ctx = ops.paged_attention_masked(q, kl, vl, a["tables"], a["lens"], a["extra"])
            else:
                ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + _lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"], round_act=ra)
            ln2 = _layernorm(x, a[f"l{l}_ln2_g"], a[f"l{l}_ln2_b"], eps)
            hdn = _gelu_tanh(_lin(ln2, a[f"l{l}_fc1_w"], a[f"l{l}_fc1_b"], round_act=ra))
            x = x + _lin(hdn, a[f"l{l}_fc2_w"], a[f"l{l}_fc2_b"], round_act=ra)
            pools += [kl, vl]
        logits = _lin(_layernorm(x, a["lnf_g"], a["lnf_b"], eps), a["head"], round_act=ra)
        return (logits, *pools)


def run_gpt_neo_suite(neo_dir, a, work_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(neo_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(neo_dir, dtype=torch.float32).eval()
    prompt = "The capital of France is"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    n_decode = 3  # 5 prompt + 3 decode = 8 steps
    total_steps = n_prompt + n_decode

    with torch.no_grad():
        past = None
        hf_steps = []
        all_tokens = list(prompt_ids)
        for pos in range(total_steps):
            tid = all_tokens[pos]
            out = hf_model(input_ids=torch.tensor([[tid]], dtype=torch.long), past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[0, 0].numpy()
            nxt = int(np.argmax(lg))
            hf_steps.append({"pos": pos, "in_tok": tid, "next_tok": nxt, "logits": lg})
            if pos >= n_prompt - 1 and pos < total_steps - 1:
                all_tokens.append(nxt)

    meta, raw = _load_gpt_neo(neo_dir)
    S, P = 32, 2

    sp_fp32 = _gpt_neo_specs(meta, R=1, P=P, S=S, wdt="f16")
    pt_mod = _GptNeoStep(meta, sp_fp32, R=1, round_act=False)
    pt_args = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in raw.items() if k not in ("embed", "pos_emb")}
    for l in range(meta["L"]):
        pt_args[f"l{l}_kpool"] = torch.zeros(S, meta["heads"], meta["D"], dtype=torch.float32)
        pt_args[f"l{l}_vpool"] = torch.zeros(S, meta["heads"], meta["D"], dtype=torch.float32)
    tab0 = torch.arange(P, dtype=torch.int32)[None, :]
    extra0 = torch.zeros(1, S, dtype=torch.float32)
    pt_max_abs, pt_min_cos, pt_toks = 0.0, 1.0, []
    with torch.no_grad():
        for pos in range(total_steps):
            tid = all_tokens[pos]
            pt_args["x"] = torch.from_numpy((raw["embed"][tid] + raw["pos_emb"][pos])[None, :].copy())
            pt_args["extra"] = extra0
            pt_args["slots"] = torch.tensor([pos], dtype=torch.int32)
            pt_args["tables"] = tab0
            pt_args["lens"] = torch.tensor([pos + 1], dtype=torch.int32)
            outs = pt_mod(*[pt_args[n] for n, _s, _d, _r in sp_fp32])
            for l in range(meta["L"]):
                pt_args[f"l{l}_kpool"] = outs[1 + 2 * l]
                pt_args[f"l{l}_vpool"] = outs[1 + 2 * l + 1]
            lg = outs[0][0].numpy()
            pt_max_abs = max(pt_max_abs, float(np.max(np.abs(lg - hf_steps[pos]["logits"]))))
            pt_min_cos = min(pt_min_cos, _cos_sim(lg, hf_steps[pos]["logits"]))
            pt_toks.append(int(np.argmax(lg)))

    hf_next_toks = [s["next_tok"] for s in hf_steps]
    assert pt_toks == hf_next_toks and pt_max_abs < 2e-2 and pt_min_cos > 0.99999, (
        f"GptNeoStep FP32 mismatch vs HF: max_abs={pt_max_abs}, cos={pt_min_cos}, pt={pt_toks} vs hf={hf_next_toks}"
    )

    def make_inputs(n_steps):
        seq = []
        tab = np.arange(P, dtype=np.int32)[None, :]
        ex = np.zeros((1, S), dtype=np.float32)
        for pos in range(n_steps):
            tid = all_tokens[pos]
            emb = (raw["embed"][tid] + raw["pos_emb"][pos])[None, :].astype(np.float32).copy()
            seq.append({
                "x": emb,
                "extra": ex.copy(),
                "slots": np.array([pos], dtype=np.int32),
                "tables": tab,
                "lens": np.array([pos + 1], dtype=np.int32),
            })
        return seq

    cases_spec = [
        ("gpt_neo_12L_cutter_f16", "f16", None, total_steps),
        ("gpt_neo_12L_tp4_f16", "f16", _build_plan_r3(tp=4, profile="ref", weight_banks=2), 1),
        ("gpt_neo_12L_pp2_tp2_f16", "f16",
         _build_plan_r3(stages_spec=[((0, 6), 2, False), ((6, 12), 2, True)], profile="ref", weight_banks=2), 2),
        ("gpt_neo_12L_tp2_fp8", "fp8", _build_plan_r3(tp=2, profile="ref", weight_banks=2), 4),
    ]
    out_cases = []
    cutter_f16_logits = None
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _gpt_neo_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = _quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, meta["heads"], meta["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, meta["heads"], meta["D"]), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = _run_torch_ref(_GptNeoStep(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = _run_single_case(
            cname, lambda m=meta, sc=sp: (_GptNeoStep(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            if cname == "openai_gpt_12L_tp4_f16":
                l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
                qkv_win = {(int(r), int(rs)) for r, rs in re.findall(
                    r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                    r'weight = @l0_wc_attn[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
                fc1_win = {(int(r), int(rs)) for r, rs in re.findall(
                    r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                    r'weight = @l0_fc1_w[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
                qkv_rows = sum(rs for _r, rs in qkv_win)
                fc1_rows = sum(rs for _r, rs in fc1_win)
                exp_qkv = (3 * meta["H"]) // 4
                exp_fc1 = meta["ffn"] // 4
                if qkv_rows != exp_qkv or fc1_rows != exp_fc1:
                    res["passed"] = False
                    res["failure_stage"] = "tp_sharding_check"
                    res["error"] = (
                        f"expected chip0 rows qkv={exp_qkv}/fc1={exp_fc1}, "
                        f"got qkv={qkv_rows}/fc1={fc1_rows}"
                    )
                else:
                    res["qkv_chip0_rows"] = qkv_rows
                    res["fc1_chip0_rows"] = fc1_rows
        if res["passed"]:
            cut_ref = None
            if plan_d is not None and wdt == "fp8":
                cut_ref = _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            elif wdt == "f16":
                if plan_d is None:
                    cutter_f16_logits = logits_list
                elif cutter_f16_logits is not None:
                    cut_ref = cutter_f16_logits[:nsteps]
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            toks = [int(np.argmax(lg[0])) for lg in logits_list]
            coss = [_cos_sim(lg[0], hf_steps[i]["logits"]) for i, lg in enumerate(logits_list)]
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
        "prompt": prompt,
        "hf_tokens_after_prompt": tok.decode(hf_next_toks[n_prompt - 1:]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 2: Real Pretrained openai-community/openai-gpt (OpenAIGPTLMHeadModel) ----------------
def _load_openai_gpt(ogpt_dir):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(ogpt_dir, "config.json")))
    L = int(cfg["n_layer"])
    H = int(cfg["n_embd"])
    heads = int(cfg["n_head"])
    D = H // heads
    ffn = 4 * H
    V = int(cfg["vocab_size"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    f = safe_open(os.path.join(ogpt_dir, "model.safetensors"), framework="pt")
    tok_emb = f.get_tensor("tokens_embed.weight").float().numpy()
    raw = {
        "embed": tok_emb,
        "pos_emb": f.get_tensor("positions_embed.weight").float().numpy(),
        "head": tok_emb,
    }
    for l in range(L):
        p = f"h.{l}."
        # HuggingFace Conv1D stores [in, out] -> transpose to [out, in] for F.linear
        raw[f"l{l}_wc_attn"] = f.get_tensor(p + "attn.c_attn.weight").float().numpy().T.copy()
        raw[f"l{l}_bc_attn"] = f.get_tensor(p + "attn.c_attn.bias").float().numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "attn.c_proj.weight").float().numpy().T.copy()
        raw[f"l{l}_bo"] = f.get_tensor(p + "attn.c_proj.bias").float().numpy()
        raw[f"l{l}_ln1_g"] = f.get_tensor(p + "ln_1.weight").float().numpy()
        raw[f"l{l}_ln1_b"] = f.get_tensor(p + "ln_1.bias").float().numpy()
        raw[f"l{l}_fc1_w"] = f.get_tensor(p + "mlp.c_fc.weight").float().numpy().T.copy()
        raw[f"l{l}_fc1_b"] = f.get_tensor(p + "mlp.c_fc.bias").float().numpy()
        raw[f"l{l}_fc2_w"] = f.get_tensor(p + "mlp.c_proj.weight").float().numpy().T.copy()
        raw[f"l{l}_fc2_b"] = f.get_tensor(p + "mlp.c_proj.bias").float().numpy()
        raw[f"l{l}_ln2_g"] = f.get_tensor(p + "ln_2.weight").float().numpy()
        raw[f"l{l}_ln2_b"] = f.get_tensor(p + "ln_2.bias").float().numpy()
    meta = dict(L=L, H=H, heads=heads, D=D, ffn=ffn, V=V, eps=eps)
    return meta, raw


def _openai_gpt_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, D, ffn, V = meta["L"], meta["H"], meta["heads"], meta["D"], meta["ffn"], meta["V"]
    wt = "f8E4M3FN" if wdt == "fp8" else "f16"
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, heads, D], "f16", "state"),
                 (f"l{l}_vpool", [S, heads, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_wc_attn", [3 * H, H], wt, "weight"), (f"l{l}_bc_attn", [3 * H], "f32", "weight"),
            (f"l{l}_wo", [H, H], wt, "weight"), (f"l{l}_bo", [H], "f32", "weight"),
            (f"l{l}_ln1_g", [H], "f32", "weight"), (f"l{l}_ln1_b", [H], "f32", "weight"),
            (f"l{l}_fc1_w", [ffn, H], wt, "weight"), (f"l{l}_fc1_b", [ffn], "f32", "weight"),
            (f"l{l}_fc2_w", [H, ffn], wt, "weight"), (f"l{l}_fc2_b", [H], "f32", "weight"),
            (f"l{l}_ln2_g", [H], "f32", "weight"), (f"l{l}_ln2_b", [H], "f32", "weight"),
        ]
    args += [("head", [V, H], wt, "weight")]  # Post-LN architecture: NO final LayerNorm
    return args


class _OpenAiGptStep(torch.nn.Module):
    def __init__(self, meta, specs, R=1, round_act=True):
        super().__init__()
        self.meta, self.specs, self.R, self.round_act = meta, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        m, R, ra = self.meta, self.R, self.round_act
        H, heads, D, eps = m["H"], m["heads"], m["D"], m["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(m["L"]):
            qkv = _lin(x, a[f"l{l}_wc_attn"], a[f"l{l}_bc_attn"], round_act=ra)
            q = qkv[:, :H].reshape(R, heads, D)
            k = qkv[:, H:2 * H].reshape(R, heads, D)
            v = qkv[:, 2 * H:].reshape(R, heads, D)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn = _lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"], round_act=ra)
            x = _layernorm(x + attn, a[f"l{l}_ln1_g"], a[f"l{l}_ln1_b"], eps)
            hdn = _gelu_tanh(_lin(x, a[f"l{l}_fc1_w"], a[f"l{l}_fc1_b"], round_act=ra))
            x = _layernorm(x + _lin(hdn, a[f"l{l}_fc2_w"], a[f"l{l}_fc2_b"], round_act=ra),
                           a[f"l{l}_ln2_g"], a[f"l{l}_ln2_b"], eps)
            pools += [kl, vl]
        logits = _lin(x, a["head"], round_act=ra)
        return (logits, *pools)


def run_openai_gpt_suite(ogpt_dir, a, work_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ogpt_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(ogpt_dir, dtype=torch.float32).eval()
    prompt = "The capital of France is"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    n_decode = 3  # 5 prompt + 3 decode = 8 steps
    total_steps = n_prompt + n_decode

    with torch.no_grad():
        hf_steps = []
        all_tokens = list(prompt_ids)
        for pos in range(total_steps):
            seq = torch.tensor([all_tokens[:pos + 1]], dtype=torch.long)
            out = hf_model(input_ids=seq)
            lg = out.logits[0, -1].numpy()
            nxt = int(np.argmax(lg))
            hf_steps.append({"pos": pos, "in_tok": all_tokens[pos], "next_tok": nxt, "logits": lg})
            if pos >= n_prompt - 1 and pos < total_steps - 1:
                all_tokens.append(nxt)

    meta, raw = _load_openai_gpt(ogpt_dir)
    S, P = 32, 2

    sp_fp32 = _openai_gpt_specs(meta, R=1, P=P, S=S, wdt="f16")
    pt_mod = _OpenAiGptStep(meta, sp_fp32, R=1, round_act=False)
    pt_args = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in raw.items() if k not in ("embed", "pos_emb")}
    for l in range(meta["L"]):
        pt_args[f"l{l}_kpool"] = torch.zeros(S, meta["heads"], meta["D"], dtype=torch.float32)
        pt_args[f"l{l}_vpool"] = torch.zeros(S, meta["heads"], meta["D"], dtype=torch.float32)
    tab0 = torch.arange(P, dtype=torch.int32)[None, :]
    pt_max_abs, pt_min_cos, pt_toks = 0.0, 1.0, []
    with torch.no_grad():
        for pos in range(total_steps):
            tid = all_tokens[pos]
            pt_args["x"] = torch.from_numpy((raw["embed"][tid] + raw["pos_emb"][pos])[None, :].copy())
            pt_args["slots"] = torch.tensor([pos], dtype=torch.int32)
            pt_args["tables"] = tab0
            pt_args["lens"] = torch.tensor([pos + 1], dtype=torch.int32)
            outs = pt_mod(*[pt_args[n] for n, _s, _d, _r in sp_fp32])
            for l in range(meta["L"]):
                pt_args[f"l{l}_kpool"] = outs[1 + 2 * l]
                pt_args[f"l{l}_vpool"] = outs[1 + 2 * l + 1]
            lg = outs[0][0].numpy()
            pt_max_abs = max(pt_max_abs, float(np.max(np.abs(lg - hf_steps[pos]["logits"]))))
            pt_min_cos = min(pt_min_cos, _cos_sim(lg, hf_steps[pos]["logits"]))
            pt_toks.append(int(np.argmax(lg)))

    hf_next_toks = [s["next_tok"] for s in hf_steps]
    assert pt_toks == hf_next_toks and pt_max_abs < 2e-2 and pt_min_cos > 0.99999, (
        f"OpenAiGptStep FP32 mismatch vs HF: max_abs={pt_max_abs}, cos={pt_min_cos}, pt={pt_toks} vs hf={hf_next_toks}"
    )

    def make_inputs(n_steps):
        seq = []
        tab = np.arange(P, dtype=np.int32)[None, :]
        for pos in range(n_steps):
            tid = all_tokens[pos]
            emb = (raw["embed"][tid] + raw["pos_emb"][pos])[None, :].astype(np.float32).copy()
            seq.append({
                "x": emb,
                "slots": np.array([pos], dtype=np.int32),
                "tables": tab,
                "lens": np.array([pos + 1], dtype=np.int32),
            })
        return seq

    cases_spec = [
        ("openai_gpt_12L_cutter_f16", "f16", None, total_steps),
        ("openai_gpt_12L_tp4_f16", "f16", _build_plan_r3(tp=4, profile="ref", weight_banks=2), 1),
        ("openai_gpt_12L_pp2_tp2_f16", "f16",
         _build_plan_r3(stages_spec=[((0, 6), 2, False), ((6, 12), 2, True)], profile="ref", weight_banks=2), 2),
        ("openai_gpt_12L_tp2_fp8", "fp8", _build_plan_r3(tp=2, profile="ref", weight_banks=2), 4),
    ]
    out_cases = []
    cutter_f16_logits = None
    for cname, wdt, plan_d, nsteps in cases_spec:
        sp = _openai_gpt_specs(meta, R=1, P=P, S=S, wdt=wdt)
        ad = _quantize_weights_np(raw, sp, wdt)
        for l in range(meta["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, meta["heads"], meta["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, meta["heads"], meta["D"]), np.float16)
        step_ins = make_inputs(nsteps)
        ref_logits = _run_torch_ref(_OpenAiGptStep(meta, sp, R=1, round_act=True), sp, ad, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = _run_single_case(
            cname, lambda m=meta, sc=sp: (_OpenAiGptStep(m, sc, R=1, round_act=True), sc),
            step_ins, ad, a, case_dir, profile="ref", plan_dict=plan_d, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            if cname == "openai_gpt_12L_tp4_f16":
                l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
                qkv_win = {(int(r), int(rs)) for r, rs in re.findall(
                    r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                    r'weight = @l0_wc_attn[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
                fc1_win = {(int(r), int(rs)) for r, rs in re.findall(
                    r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                    r'weight = @l0_fc1_w[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
                qkv_rows = sum(rs for _r, rs in qkv_win)
                fc1_rows = sum(rs for _r, rs in fc1_win)
                exp_qkv = (3 * meta["H"]) // 4
                exp_fc1 = meta["ffn"] // 4
                if qkv_rows != exp_qkv or fc1_rows != exp_fc1:
                    res["passed"] = False
                    res["failure_stage"] = "tp_sharding_check"
                    res["error"] = (
                        f"expected chip0 rows qkv={exp_qkv}/fc1={exp_fc1}, "
                        f"got qkv={qkv_rows}/fc1={fc1_rows}"
                    )
                else:
                    res["qkv_chip0_rows"] = qkv_rows
                    res["fc1_chip0_rows"] = fc1_rows
        if res["passed"]:
            cut_ref = None
            if plan_d is not None and wdt == "fp8":
                cut_ref = _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a)
            elif wdt == "f16":
                if plan_d is None:
                    cutter_f16_logits = logits_list
                elif cutter_f16_logits is not None:
                    cut_ref = cutter_f16_logits[:nsteps]
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            toks = [int(np.argmax(lg[0])) for lg in logits_list]
            coss = [_cos_sim(lg[0], hf_steps[i]["logits"]) for i, lg in enumerate(logits_list)]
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
        "prompt": prompt,
        "hf_tokens_after_prompt": tok.decode(hf_next_toks[n_prompt - 1:]),
        "pt_vs_hf_fp32_max_abs": round(pt_max_abs, 6),
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 3: OLMo-2 Style (Post-RMSNorm + QK-RMSNorm + GQA + Fused QKV + Fused gate_up) --------
class _Olmo2Step(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, ffn, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["ffn"], c["eps"]
        kv_w = Hkv * D
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            qkv = _lin(x, a[f"l{l}_wqkv"])
            q_raw = qkv[:, :H].reshape(R, heads, D)
            k_raw = qkv[:, H:H + kv_w].reshape(R, Hkv, D)
            v = qkv[:, H + kv_w:].reshape(R, Hkv, D)
            q = ops.rope(_rmsnorm_mean(q_raw, a[f"l{l}_qnorm"], eps), a["cos_q"], a["sin_q"])
            k = ops.rope(_rmsnorm_mean(k_raw, a[f"l{l}_knorm"], eps), a["cos_k"], a["sin_k"])
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            x = x + _rmsnorm_mean(_lin(ctx.reshape(R, H), a[f"l{l}_wo"]), a[f"l{l}_post_attn_ln"], eps)
            gu = _lin(x, a[f"l{l}_wgate_up"])
            gate = gu[:, :ffn]
            up = gu[:, ffn:]
            mlp = _lin(F.silu(gate) * up, a[f"l{l}_wdown"])
            x = x + _rmsnorm_mean(mlp, a[f"l{l}_post_mlp_ln"], eps)
            pools += [kl, vl]
        logits = _lin(_rmsnorm_mean(x, a["lnf"], eps), a["head"])
        return (logits, *pools)


def run_olmo2_suite(a, work_dir):
    c = dict(L=2, H=512, heads=8, Hkv=4, D=64, ffn=1024, V=640, S=64, P=4, eps=1e-5)
    R, S, P = 1, c["S"], c["P"]
    kv_w = c["Hkv"] * c["D"]
    specs = [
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
        specs += [(f"l{l}_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
                  (f"l{l}_vpool", [S, c["Hkv"], c["D"]], "f16", "state")]
    for l in range(c["L"]):
        specs += [
            (f"l{l}_wqkv", [c["H"] + 2 * kv_w, c["H"]], "f16", "weight"),
            (f"l{l}_qnorm", [c["D"]], "f32", "weight"),
            (f"l{l}_knorm", [c["D"]], "f32", "weight"),
            (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
            (f"l{l}_post_attn_ln", [c["H"]], "f32", "weight"),
            (f"l{l}_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
            (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
            (f"l{l}_post_mlp_ln", [c["H"]], "f32", "weight"),
        ]
    specs += [("lnf", [c["H"]], "f32", "weight"), ("head", [c["V"], c["H"]], "f16", "weight")]

    rng = np.random.default_rng(808)
    raw = {n: rng.normal(0.0, 0.07, size=sh).astype(np.float32) if role == "weight" else np.zeros(sh, np.float16)
           for n, sh, _d, role in specs if role in ("weight", "state")}
    for l in range(c["L"]):
        raw[f"l{l}_qnorm"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
        raw[f"l{l}_knorm"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
        raw[f"l{l}_post_attn_ln"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        raw[f"l{l}_post_mlp_ln"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)

    kpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]
    vpool_init = [rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]

    def _rope_arr(h):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
        ang = 5.0 * inv
        cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
        return np.broadcast_to(cos[None, None, :], (1, h, c["D"])).copy(), np.broadcast_to(sin[None, None, :], (1, h, c["D"])).copy()

    cq, sq = _rope_arr(c["heads"])
    ck, sk = _rope_arr(c["Hkv"])
    step_in = [{
        "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
        "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
        "slots": np.array([39], dtype=np.int32),
        "tables": np.arange(P, dtype=np.int32)[None, :],
        "lens": np.array([40], dtype=np.int32),
    }]

    pp2_tp2 = _build_plan_r3(stages_spec=[((0, 1), 2, False), ((1, 2), 2, True)], profile="ref", weight_banks=2)
    cases = [
        ("olmo2_cutter_f16", "f16", None),
        ("olmo2_tp4_f16", "f16", _build_plan_r3(tp=4)),
        ("olmo2_cp2_tp2_f16", "f16", _build_plan_r3(cp=2, tp=2)),
        ("olmo2_pp2_tp2_fp8", "fp8", pp2_tp2),
    ]
    out, cutter_logits = [], None
    for cname, wdt, plan_d in cases:
        sp = _fp8_specs(specs) if wdt == "fp8" else specs
        ad = _quantize_weights_np(raw, sp, wdt)
        for l in range(c["L"]):
            ad[f"l{l}_kpool"] = kpool_init[l].copy()
            ad[f"l{l}_vpool"] = vpool_init[l].copy()
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_Olmo2Step(c, sp, R=R), sp, ad, step_in)
        res = _run_single_case(cname, lambda c=c, sp=sp: (_Olmo2Step(c, sp, R=R), sp),
                               step_in, ad, a, case_dir, profile="ref", plan_dict=plan_d)
        logits_list = res.pop("logits", None)
        if res["passed"] and cname == "olmo2_tp4_f16":
            l1_txt = open(os.path.join(case_dir, "step.l1.mlir")).read()
            qkv_win = {(int(r), int(rs)) for r, rs in re.findall(
                r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                r'weight = @l0_wqkv[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
            gu_win = {(int(r), int(rs)) for r, rs in re.findall(
                r'"tsp_tile\.matvec"[^\n]*row = (\d+) : i64, rows = (\d+) : i64, '
                r'weight = @l0_wgate_up[^\n]*tsp_part\.chip = 0 : i64', l1_txt)}
            qkv_rows = sum(rs for _r, rs in qkv_win)
            gu_rows = sum(rs for _r, rs in gu_win)
            exp_qkv = (c["H"] + 2 * kv_w) // 4
            exp_gu = (2 * c["ffn"]) // 4
            if qkv_rows != exp_qkv or gu_rows != exp_gu:
                res["passed"] = False
                res["failure_stage"] = "tp_sharding_check"
                res["error"] = f"expected chip0 rows qkv={exp_qkv}/gu={exp_gu}, got qkv={qkv_rows}/gu={gu_rows}"
            else:
                res["qkv_chip0_rows"] = qkv_rows
                res["wgate_up_chip0_rows"] = gu_rows
        if res["passed"]:
            cut_ref = cutter_logits if (plan_d is not None and wdt == "f16") else (
                _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a)
                if (plan_d is not None and wdt == "fp8") else None
            )
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 4: Jamba-Hybrid Style (L0 attn_pool_sink + ReLU^2, L1 paged_masked + MoE) -----------
class _JambaHybridStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["eps"]
        a = dict(zip(self.names, args))
        x = a["x"]

        # Layer 0: attn_pool_sink + dense Squared-ReLU MLP + Post-RMSNorm
        ln0 = _rmsnorm_mean(x, a["l0_ln1"], eps)
        q0 = _lin(ln0, a["l0_wq"]).reshape(R, heads, D)
        k0 = _lin(ln0, a["l0_wk"]).reshape(R, Hkv, D)
        v0 = _lin(ln0, a["l0_wv"]).reshape(R, Hkv, D)
        k0p = ops.kv_write(a["l0_kpool"], k0, a["slots"])
        v0p = ops.kv_write(a["l0_vpool"], v0, a["slots"])
        ctx0 = ops.attn_pool_sink(q0, k0p, v0p, a["l0_mask"], a["l0_sink"])
        x = x + _rmsnorm_mean(_lin(ctx0.reshape(R, H), a["l0_wo"]), a["l0_post_attn_norm"], eps)
        mlp0_h = F.relu(_lin(x, a["l0_wup"], a["l0_bup"])).pow(2)
        mlp0 = _lin(mlp0_h, a["l0_wdown"], a["l0_bdown"])
        x = x + _rmsnorm_mean(mlp0, a["l0_post_mlp_norm"], eps)

        # Layer 1: paged_attention_masked + sparse MoE + shared ReLU^2 expert + Post-RMSNorm
        xm = _rmsnorm_mean(x, a["l1_ln1"], eps)
        q1 = _lin(xm, a["l1_wq"]).reshape(R, heads, D)
        k1 = _lin(xm, a["l1_wk"]).reshape(R, Hkv, D)
        v1 = _lin(xm, a["l1_wv"]).reshape(R, Hkv, D)
        k1p = ops.kv_write(a["l1_kpool"], k1, a["slots"])
        v1p = ops.kv_write(a["l1_vpool"], v1, a["slots"])
        ctx1 = ops.paged_attention_masked(q1, k1p, v1p, a["tables"], a["lens"], a["extra"])
        x = x + _rmsnorm_mean(_lin(ctx1.reshape(R, H), a["l1_wo"]), a["l1_post_attn_norm"], eps)

        xr = _rmsnorm_mean(x, a["l1_ln_moe"], eps)
        scores = torch.sigmoid(_lin(xr, a["l1_router"], a["l1_router_bias"]))
        mask = ops.topk_mask(scores, c["topk"])
        raw_w = scores * mask
        wts = raw_w * (1.0 / raw_w.sum(dim=-1, keepdim=True))
        moe_out = ops.moe_ffn(xr, wts, a["l1_w13"], a["l1_w2"], act="silu", pre_scale=False, round_f16=True)
        shared_h = F.relu(_lin(xr, a["l1_shared_wup"], a["l1_shared_bup"])).pow(2)
        shared_out = _lin(shared_h, a["l1_shared_wdown"], a["l1_shared_bdown"])
        x = x + _rmsnorm_mean(moe_out + shared_out, a["l1_post_mlp_norm"], eps)

        logits = _lin(_rmsnorm_mean(x, a["lnf"], eps), a["head"])
        return (logits, k0p, v0p, k1p, v1p)


def run_jamba_suite(a, work_dir):
    c = dict(H=512, heads=8, Hkv=4, D=64, ffn=1024, moe_inter=512, E=8, topk=2, V=640, S=32, P=2, eps=1e-5)
    S, P = c["S"], c["P"]

    def make_specs(R):
        return [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("l0_mask", [R, S], "f32", "runtime"),
            ("extra", [R, S], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("l0_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l1_vpool", [S, c["Hkv"], c["D"]], "f16", "state"),
            ("l0_ln1", [c["H"]], "f32", "weight"),
            ("l0_wq", [c["H"], c["H"]], "f16", "weight"),
            ("l0_wk", [c["Hkv"] * c["D"], c["H"]], "f16", "weight"),
            ("l0_wv", [c["Hkv"] * c["D"], c["H"]], "f16", "weight"),
            ("l0_sink", [c["heads"]], "f32", "weight"),
            ("l0_wo", [c["H"], c["H"]], "f16", "weight"),
            ("l0_post_attn_norm", [c["H"]], "f32", "weight"),
            ("l0_wup", [c["ffn"], c["H"]], "f16", "weight"),
            ("l0_bup", [c["ffn"]], "f32", "weight"),
            ("l0_wdown", [c["H"], c["ffn"]], "f16", "weight"),
            ("l0_bdown", [c["H"]], "f32", "weight"),
            ("l0_post_mlp_norm", [c["H"]], "f32", "weight"),
            ("l1_ln1", [c["H"]], "f32", "weight"),
            ("l1_wq", [c["H"], c["H"]], "f16", "weight"),
            ("l1_wk", [c["Hkv"] * c["D"], c["H"]], "f16", "weight"),
            ("l1_wv", [c["Hkv"] * c["D"], c["H"]], "f16", "weight"),
            ("l1_wo", [c["H"], c["H"]], "f16", "weight"),
            ("l1_post_attn_norm", [c["H"]], "f32", "weight"),
            ("l1_ln_moe", [c["H"]], "f32", "weight"),
            ("l1_router", [c["E"], c["H"]], "f16", "weight"),
            ("l1_router_bias", [c["E"]], "f32", "weight"),
            ("l1_w13", [c["E"], 2 * c["moe_inter"], c["H"]], "f16", "weight"),
            ("l1_w2", [c["E"], c["H"], c["moe_inter"]], "f16", "weight"),
            ("l1_shared_wup", [c["moe_inter"], c["H"]], "f16", "weight"),
            ("l1_shared_bup", [c["moe_inter"]], "f32", "weight"),
            ("l1_shared_wdown", [c["H"], c["moe_inter"]], "f16", "weight"),
            ("l1_shared_bdown", [c["H"]], "f32", "weight"),
            ("l1_post_mlp_norm", [c["H"]], "f32", "weight"),
            ("lnf", [c["H"]], "f32", "weight"),
            ("head", [c["V"], c["H"]], "f16", "weight"),
        ]

    rng = np.random.default_rng(909)
    raw = {}
    for n, sh, _d, role in make_specs(1):
        if role == "weight":
            raw[n] = rng.normal(0.0, 0.06, size=sh).astype(np.float32)
    for gn in ("l0_ln1", "l0_post_attn_norm", "l0_post_mlp_norm",
               "l1_ln1", "l1_post_attn_norm", "l1_ln_moe", "l1_post_mlp_norm", "lnf"):
        raw[gn] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["l0_sink"] = rng.normal(-0.5, 0.4, size=[c["heads"]]).astype(np.float32)

    pool_init = {
        k: rng.normal(0.0, 0.2, size=(S, c["Hkv"], c["D"])).astype(np.float16)
        for k in ("l0_kpool", "l0_vpool", "l1_kpool", "l1_vpool")
    }

    def make_inputs(R):
        lens = np.arange(R, dtype=np.int32) + 4
        m0 = np.where(np.arange(S)[None, :] < lens[:, None], 0.0, -np.inf).astype(np.float32)
        ex = (-0.05 * np.maximum(0, (lens[:, None] - 1) - np.arange(S)[None, :])).astype(np.float32)
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "l0_mask": m0,
            "extra": ex,
            "slots": lens - 1,
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": lens,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    cases = [
        ("jamba_cutter_f16", "ref", "f16", None, 1, 1),
        ("jamba_ep2_tp2_f16", "ref", "f16", _build_plan_r3(ep=2, tp=2), 1, 1),
        ("jamba_dp2_ep2_tp2_f16", "ref", "f16", _build_plan_r3(dp=2, ep=2, tp=2, dp_attn=True, rows=2), 2, 2),
        ("jamba_dp2_ep2_fp8_rate2", "test/fp8_rate2", "fp8",
         _build_plan_r3(dp=2, ep=2, dp_attn=True, rows=2, profile="test/fp8_rate2"), 2, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R, dp_ref in cases:
        sp = make_specs(R)
        if wdt == "fp8":
            sp = _fp8_specs(sp)
        ad = _quantize_weights_np(raw, sp, wdt)
        for k, arr in pool_init.items():
            ad[k] = arr.copy()
        step_ins = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_JambaHybridStep(c, sp, R=R // dp_ref), sp, ad, step_ins, dp=dp_ref)
        res = _run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_JambaHybridStep(c, sp, R=R), sp),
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
                _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a, profile=prof, rows=R)
                if (plan_d is not None and dp_ref == 1 and wdt == "fp8") else None
            )
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and R == 1 and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 5: StarCoder2-MQA Style (Hkv=1 + rope_interleaved + dual_attn_pool_sink + gate_up+bias)
class _Starcoder2MqaStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, Hkv, D, ffn, rd, eps = c["H"], c["heads"], c["Hkv"], c["D"], c["ffn"], c["rd"], c["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            ln1 = _rmsnorm_mean(x, a[f"l{l}_ln1"], eps)
            q = ops.rope_interleaved(_lin(ln1, a[f"l{l}_wq"], a[f"l{l}_bq"]).reshape(R, heads, D),
                                     a["cos_q"], a["sin_q"], rd)
            k = ops.rope_interleaved(_lin(ln1, a[f"l{l}_wk"], a[f"l{l}_bk"]).reshape(R, Hkv, D),
                                     a["cos_k"], a["sin_k"], rd)
            wp = ops.kv_write(a[f"l{l}_wpool"], k, a["slots"])
            cp = ops.kv_write(a[f"l{l}_cpool"], k, a["slots"])
            ctx = ops.dual_attn_pool_sink(q, wp, a["wmask"], cp, a["cmask"], a[f"l{l}_sink"])
            x = x + _lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"])
            ln2 = _rmsnorm_mean(x, a[f"l{l}_ln2"], eps)
            gu = _lin(ln2, a[f"l{l}_wgate_up"], a[f"l{l}_bgate_up"])
            gate = gu[:, :ffn]
            up = gu[:, ffn:]
            x = x + _lin(F.silu(gate) * up, a[f"l{l}_wdown"], a[f"l{l}_bdown"])
            pools += [wp, cp]
        logits = _lin(_rmsnorm_mean(x, a["lnf"], eps), a["head"])
        return (logits, *pools)


def run_starcoder2_mqa_suite(a, work_dir):
    c = dict(L=2, H=512, heads=8, Hkv=1, D=64, ffn=1024, rd=32, V=640, S1=32, S2=32, eps=1e-5)
    S1, S2 = c["S1"], c["S2"]

    def make_specs(R):
        sp = [
            ("x", [R, c["H"]], "f32", "runtime"),
            ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
            ("cos_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("sin_k", [R, c["Hkv"], c["D"]], "f32", "runtime"),
            ("wmask", [R, S1], "f32", "runtime"),
            ("cmask", [R, S2], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
        ]
        for l in range(c["L"]):
            sp += [(f"l{l}_wpool", [S1, c["Hkv"], c["D"]], "f16", "state"),
                   (f"l{l}_cpool", [S2, c["Hkv"], c["D"]], "f16", "state")]
        for l in range(c["L"]):
            sp += [
                (f"l{l}_ln1", [c["H"]], "f32", "weight"),
                (f"l{l}_ln2", [c["H"]], "f32", "weight"),
                (f"l{l}_wq", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_bq", [c["H"]], "f32", "weight"),
                (f"l{l}_wk", [c["Hkv"] * c["D"], c["H"]], "f16", "weight"),
                (f"l{l}_bk", [c["Hkv"] * c["D"]], "f32", "weight"),
                (f"l{l}_wo", [c["H"], c["H"]], "f16", "weight"),
                (f"l{l}_bo", [c["H"]], "f32", "weight"),
                (f"l{l}_sink", [c["heads"]], "f32", "weight"),
                (f"l{l}_wgate_up", [2 * c["ffn"], c["H"]], "f16", "weight"),
                (f"l{l}_bgate_up", [2 * c["ffn"]], "f32", "weight"),
                (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
                (f"l{l}_bdown", [c["H"]], "f32", "weight"),
            ]
        sp += [("lnf", [c["H"]], "f32", "weight"), ("head", [c["V"], c["H"]], "f16", "weight")]
        return sp

    rng = np.random.default_rng(1010)
    raw = {n: rng.normal(0.0, 0.07, size=sh).astype(np.float32) if role == "weight" else np.zeros(sh, np.float16)
           for n, sh, _d, role in make_specs(1) if role in ("weight", "state")}
    for l in range(c["L"]):
        raw[f"l{l}_ln1"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        raw[f"l{l}_ln2"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
        raw[f"l{l}_sink"] = rng.normal(-0.5, 0.4, size=[c["heads"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)

    wpool_init = [rng.normal(0.0, 0.2, size=(S1, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]
    cpool_init = [rng.normal(0.0, 0.2, size=(S2, c["Hkv"], c["D"])).astype(np.float16) for _ in range(c["L"])]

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
        slots = np.arange(10, 10 + R, dtype=np.int32)
        wm = np.where(np.arange(S1)[None, :] <= slots[:, None], 0.0, -np.inf).astype(np.float32)
        cm = np.where(np.arange(S2)[None, :] <= slots[:, None], 0.0, -np.inf).astype(np.float32)
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": cq, "sin_q": sq, "cos_k": ck, "sin_k": sk,
            "wmask": wm, "cmask": cm,
            "slots": slots,
        }]

    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    pp2_tp2_fp8 = _build_plan_r3(
        stages_spec=[((0, 1), 2, False), ((1, 2), 2, True)], profile="test/fp8_rate2", weight_banks=2, rows=2,
    )
    cases = [
        ("starcoder2_mqa_cutter_f16", "ref", "f16", None, 1),
        ("starcoder2_mqa_tp4_f16", "ref", "f16", _build_plan_r3(tp=4), 1),
        ("starcoder2_mqa_cp2_tp2_f16", "ref", "f16", _build_plan_r3(cp=2, tp=2), 1),
        ("starcoder2_mqa_pp2_tp2_fp8_rate2", "test/fp8_rate2", "fp8", pp2_tp2_fp8, 2),
    ]
    out, cutter_logits = [], None
    for cname, prof, wdt, plan_d, R in cases:
        sp = make_specs(R)
        if wdt == "fp8":
            sp = _fp8_specs(sp)
        ad = _quantize_weights_np(raw, sp, wdt)
        for l in range(c["L"]):
            ad[f"l{l}_wpool"] = wpool_init[l].copy()
            ad[f"l{l}_cpool"] = cpool_init[l].copy()
        step_in = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_Starcoder2MqaStep(c, sp, R=R), sp, ad, step_in)
        res = _run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_Starcoder2MqaStep(c, sp, R=R), sp),
            step_in, ad, a, case_dir, profile=prof, plan_dict=plan_d, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            cut_ref = cutter_logits if (plan_d is not None and prof == "ref" and wdt == "f16") else (
                _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a, profile=prof, rows=R)
                if (plan_d is not None and wdt == "fp8") else None
            )
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if plan_d is None and prof == "ref" and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


def main():
    ap = argparse.ArgumentParser(description="Round 3 strict blind compiler generalization test suite")
    ap.add_argument("--gpt-neo-dir", required=True, help="local dir with EleutherAI/gpt-neo-125m")
    ap.add_argument("--openai-gpt-dir", required=True, help="local dir with openai-community/openai-gpt")
    ap.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT", os.path.join(TSPC_ROOT, "compiler/build/bin/tspc-opt")))
    ap.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED", os.path.join(TSPC_ROOT, "compiler/build/bin/tspc-sched")))
    ap.add_argument("--asm", default=os.environ.get("OTS_ASM") or shutil.which("ots-asm") or "ots-asm")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    report = {
        "gpt_neo_125m": run_gpt_neo_suite(a.gpt_neo_dir, a, os.path.join(a.work, "gpt_neo_125m")),
        "openai_gpt": run_openai_gpt_suite(a.openai_gpt_dir, a, os.path.join(a.work, "openai_gpt")),
        "olmo2_style": run_olmo2_suite(a, os.path.join(a.work, "olmo2_style")),
        "jamba_hybrid_style": run_jamba_suite(a, os.path.join(a.work, "jamba_hybrid_style")),
        "starcoder2_mqa_style": run_starcoder2_mqa_suite(a, os.path.join(a.work, "starcoder2_mqa_style")),
        "elapsed_s": round(time.time() - t0, 2),
    }

    total, passed = 0, 0
    print("\n=== Round 3 Strict Blind Generalization Summary ===")
    for model_key in ("gpt_neo_125m", "openai_gpt", "olmo2_style", "jamba_hybrid_style", "starcoder2_mqa_style"):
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
    print(f"\nRound 3 Blind Generalization: {passed}/{total} passed in {report['elapsed_s']}s -> {a.out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
