#!/usr/bin/env python3
"""Strict blind compiler generalization test (ZERO edits to compiler or tspc core).

Tests whether the current OpenTSP compiler (`tspc.fx -> tspc-opt -> tspc-sched -> tile_interp / Runtime`)
generalizes without modification to 1 real pretrained unseen HF checkpoint (`EleutherAI/pythia-70m`) plus
3 unseen architectural patterns:
  1. Pythia-70m (GPTNeoXForCausalLM: real HF weights, parallel residual, LayerNorm, biases, partial RoPE, exact GELU, 50304 vocab)
  2. Gemma-2/3 style (sandwich pre/post RMSNorm (1+w), GeGLU, QK-norm, alternating local/global RoPE, tied head, logit softcap)
  3. Cohere Command-R / PaLM style (single shared pre-norm, parallel Attn+MLP residual, QK-norm, non-VL H=512, tp=16 cross-node)
  4. Mixtral / Qwen3-MoE style (GQA + softmax top-k renormalized MoE, no router bias/shared expert, EPxTP, FP8 rate=2)
"""
import shutil
import argparse
import json
import os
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


# ---- Shared math & compilation/verification helpers ------------------------------------------------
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


def _rmsnorm(x, g, eps, one_plus=False):
    ms = (x * x).sum(-1, keepdim=True) * (1.0 / x.shape[-1])
    scale = (1.0 + g) if one_plus else g
    return x * torch.rsqrt(ms + eps) * scale


def _gelu_exact(x):
    """Exact erf-based GELU using VXM-native ops only (Abramowitz & Stegun 7.1.26, ~1.5e-7 error)."""
    u = x * 0.7071067811865475
    t = 1.0 / (1.0 + 0.3275911 * torch.abs(u))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    y = 1.0 - poly * torch.exp(-(u * u))
    erf_u = torch.where(u >= 0.0, y, -y)
    return 0.5 * x * (1.0 + erf_u)


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


def _silu(x):
    return x * (1.0 / (1.0 + torch.exp(-x)))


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
    DT = {
        "f32": torch.float32,
        "f16": torch.float16,
        "i32": torch.int32,
        "i64": torch.int64,
        "bf16": torch.bfloat16,
        "f8E4M3FN": torch.float8_e4m3fn,
    }
    return [torch.zeros(1, dtype=DT[dt]).expand(sh) for _n, sh, dt, _r in specs]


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


def _run_torch_ref(mod, specs, quant_args, step_inputs_list):
    """Run eager PyTorch reference over the exact quantized weights/states and step inputs."""
    t_args = {n: _np_to_torch(quant_args[n], dt) for n, _sh, dt, role in specs if role in ("weight", "state")}
    state_names = [n for n, _sh, _dt, role in specs if role == "state"]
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


def _verify_case_numerics(res, iss_logits, ref_logits, wdt, cutter_logits=None):
    """Attach max_abs_vs_pt / rel_max_vs_pt / cos_vs_pt / max_abs_vs_cutter and enforce accuracy."""
    if not res["passed"]:
        return
    comparisons = [(iss_logits, ref_logits)]
    if cutter_logits is not None:
        comparisons.append((iss_logits, cutter_logits))
    for actual, expected in comparisons:
        if (not actual or len(actual) != len(expected)
                or any(np.shape(a) != np.shape(b) or np.size(a) == 0
                       or not np.isfinite(a).all() or not np.isfinite(b).all()
                       for a, b in zip(actual, expected))):
            res.update(passed=False, failure_stage="numerical_accuracy",
                       error="nonempty equal-shaped finite outputs required for every compared step")
            return
    ref_scale = max(1.0, max(float(np.max(np.abs(np.asarray(b, np.float32)))) for b in ref_logits))
    max_abs = max(float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
                  for a, b in zip(iss_logits, ref_logits))
    min_cos = min(_cos_sim(a, b) for a, b in zip(iss_logits, ref_logits))
    res["max_abs_vs_pt"] = round(max_abs, 6)
    res["rel_max_vs_pt"] = round(max_abs / ref_scale, 7)
    res["cos_vs_pt"] = round(min_cos, 7)
    max_lim = max(0.05, 1e-3 * ref_scale) if wdt == "f16" else max(0.5, 0.01 * ref_scale)
    cos_lim = 0.99995 if wdt == "f16" else 0.995
    res["numerical_policy"] = {"max_abs_exclusive": max_lim, "min_cos_inclusive": cos_lim,
                               "precision": wdt, "model_quality": "not_measured"}
    if max_abs >= max_lim or min_cos < cos_lim:
        res["passed"] = False
        res["failure_stage"] = "numerical_accuracy"
        res["error"] = (
            f"vs PyTorch ref: max_abs={max_abs:.6f} (lim {max_lim:.6f}), "
            f"min_cos={min_cos:.7f} (lim {cos_lim})"
        )
        return
    if cutter_logits is not None:
        max_cut = max(float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
                      for a, b in zip(iss_logits, cutter_logits))
        res["max_abs_vs_cutter"] = round(max_cut, 6)
        cut_lim = max(5e-3, 1e-3 * ref_scale) if wdt == "f16" else max(1e-3, 1e-4 * ref_scale)
        if max_cut >= cut_lim:
            res["passed"] = False
            res["failure_stage"] = "numerical_accuracy"
            res["error"] = f"vs 1-chip cutter: max_abs={max_cut:.6f} (lim {cut_lim:.6f})"


def _run_cutter_l1_ref(l0_path, specs, args_dict, step_inputs_list, a, profile="ref", rows=1):
    """Run unpartitioned 1-chip cutter L1 lowering + interpreter over step_inputs_list."""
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
        tab = step_args_full["tables"]
        lens = step_args_full["lens"]
        vis = lambda r, tab=tab, lens=lens: [int(tab[r, c // 16]) * 16 + c % 16 for c in range(int(lens[r]))]  # noqa: E731
        la = step_args.l1_args(desc, step_args_full, vl, vis)
        l1_outs = tile_interp.run(l1_text, l1_res, la)
        cutter_logits.append(step_args.logits_of(l1_outs, rows, V, vl))
    return cutter_logits


def _build_plan(chips, ep=1, rows=1, profile="ref", weight_banks=1):
    axes = [{"name": "tp", "size": chips}] if ep == 1 else [
        {"name": "ep", "size": ep}, {"name": "tp", "size": chips // ep}
    ]
    st = {"id": 0, "mesh": "m0", "mode": "explicit", "chips": list(range(chips))}
    if ep > 1:
        st["ep"] = ep
    p = {
        "version": 1,
        "profile": profile,
        "objective": "latency",
        "rows": rows,
        "groups": 1,
        "budget": 1.0,
        "identity_order": False,
        "meshes": [{"name": "m0", "axes": axes, "chips": list(range(chips))}],
        "stages": [st],
    }
    if weight_banks != 1:
        p["weight_banks"] = weight_banks
    return p


def _run_cmd(cmd, stage):
    p = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if p.returncode != 0:
        raise StageError(stage, f"cmd failed (rc={p.returncode}): {' '.join(cmd)}\nSTDERR:\n{p.stderr[-1500:]}\nSTDOUT:\n{p.stdout[-800:]}")
    return p


class StageError(RuntimeError):
    def __init__(self, stage, msg):
        super().__init__(msg)
        self.stage = stage


def _run_single_case(name, build_fn, step_inputs_list, args_dict, a, work_dir,
                     profile="ref", chips=0, ep=1, weight_banks=2, rows=1):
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
        sched_cmd = [
            a.tspc_sched, "--system", os.path.join(work_dir, "step.l1.mlir"),
            "-o", os.path.join(work_dir, "sys"),
            "--manifest", os.path.join(work_dir, "sys.json"),
            "--ots-asm", a.asm,
            f"--machine={profile}",
            f"--weight-banks={weight_banks}",
            "--max-chips=4096",
        ]
        if chips > 0:
            plan_path = os.path.join(work_dir, "plan.json")
            json.dump(_build_plan(chips, ep=ep, rows=rows, profile=profile, weight_banks=weight_banks),
                      open(plan_path, "w"), indent=2)
            opt_cmd.append(f"--tspc-partition=plan={plan_path} machine={profile}")
            sched_cmd.append(f"--plan={plan_path}")
        opt_cmd += [f"--tspc-lower-general=machine={profile}", "--mlir-print-op-generic", l0_path]

        l1_text = _run_cmd(opt_cmd, "tspc_opt").stdout
        l1_path = os.path.join(work_dir, "step.l1.mlir")
        open(l1_path, "w").write(l1_text)

        _run_cmd(sched_cmd, "tspc_sched")
        man = json.load(open(os.path.join(work_dir, "sys.json")))

        try:
            machine.use(profile)
            VL = machine.get().vlanes
            l1_res = step_args.residents(specs, args_dict, VL, l1_text=l1_text)
            iss_res = {k: v.copy() for k, v in l1_res.items()}
            desc = step_args.arg_listing(l1_text)
        except Exception as e:
            raise StageError("resident_pack", traceback.format_exc()) from e

        try:
            rt = runtime.Runtime(man, iss_res, a.asm, link_latency=209)
        except Exception as e:
            raise StageError("iss_runtime", traceback.format_exc()) from e

        l1_logits, iss_logits, cycles = [], [], []
        V = int(specs[-1][1][0]) if specs[-1][0] in ("head", "wte", "lm_head") else None
        # Find main output[0] col dim from out_specs by reading L0 or passing V from caller
        for step_idx, s_in in enumerate(step_inputs_list):
            step_args_full = dict(args_dict)
            step_args_full.update(s_in)
            tab = step_args_full["tables"]
            lens = step_args_full["lens"]
            vis = lambda r, tab=tab, lens=lens: [int(tab[r, c // 16]) * 16 + c % 16 for c in range(int(lens[r]))]  # noqa: E731
            la = step_args.l1_args(desc, step_args_full, VL, vis)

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
                l1_logits.append(step_args.logits_of(l1_outs, rows, V, VL))
                iss_logits.append(step_args.logits_of(iss_outs, rows, V, VL))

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


# ---- Model 1: Real Pretrained EleutherAI/pythia-70m (GPTNeoXForCausalLM) --------------------------
def _load_pythia(pythia_dir, n_layers=None):
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(pythia_dir, "config.json")))
    L = int(n_layers or cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    D = H // heads
    ffn = int(cfg["intermediate_size"])
    rd = int(round(D * float(cfg["rotary_pct"])))
    theta = float(cfg.get("rotary_emb_base", 10000.0))
    eps = float(cfg.get("layer_norm_eps", 1e-5))
    V = int(cfg["vocab_size"])

    f = safe_open(os.path.join(pythia_dir, "model.safetensors"), framework="pt")
    raw = {
        "embed": f.get_tensor("gpt_neox.embed_in.weight").float().numpy(),
        "lnf_g": f.get_tensor("gpt_neox.final_layer_norm.weight").float().numpy(),
        "lnf_b": f.get_tensor("gpt_neox.final_layer_norm.bias").float().numpy(),
        "head": f.get_tensor("embed_out.weight").float().numpy(),
    }
    for l in range(L):
        p = f"gpt_neox.layers.{l}."
        raw[f"l{l}_ln1_g"] = f.get_tensor(p + "input_layernorm.weight").float().numpy()
        raw[f"l{l}_ln1_b"] = f.get_tensor(p + "input_layernorm.bias").float().numpy()
        raw[f"l{l}_ln2_g"] = f.get_tensor(p + "post_attention_layernorm.weight").float().numpy()
        raw[f"l{l}_ln2_b"] = f.get_tensor(p + "post_attention_layernorm.bias").float().numpy()
        # HF packs query_key_value out dim as [heads, 3, head_size]; deinterleave to [wq, wk, wv]
        wqkv_h = f.get_tensor(p + "attention.query_key_value.weight").float().view(heads, 3, D, H)
        raw[f"l{l}_wqkv"] = torch.cat([
            wqkv_h[:, 0].reshape(H, H), wqkv_h[:, 1].reshape(H, H), wqkv_h[:, 2].reshape(H, H)
        ], dim=0).numpy()
        bqkv_h = f.get_tensor(p + "attention.query_key_value.bias").float().view(heads, 3, D)
        raw[f"l{l}_bqkv"] = torch.cat([
            bqkv_h[:, 0].reshape(H), bqkv_h[:, 1].reshape(H), bqkv_h[:, 2].reshape(H)
        ], dim=0).numpy()
        raw[f"l{l}_wo"] = f.get_tensor(p + "attention.dense.weight").float().numpy()
        raw[f"l{l}_bo"] = f.get_tensor(p + "attention.dense.bias").float().numpy()
        raw[f"l{l}_wup"] = f.get_tensor(p + "mlp.dense_h_to_4h.weight").float().numpy()
        raw[f"l{l}_bup"] = f.get_tensor(p + "mlp.dense_h_to_4h.bias").float().numpy()
        raw[f"l{l}_wdown"] = f.get_tensor(p + "mlp.dense_4h_to_h.weight").float().numpy()
        raw[f"l{l}_bdown"] = f.get_tensor(p + "mlp.dense_4h_to_h.bias").float().numpy()
    meta = dict(L=L, H=H, heads=heads, D=D, ffn=ffn, rd=rd, theta=theta, eps=eps, V=V)
    return meta, raw


def _pythia_rope(pos, meta):
    heads, D, rd, theta = meta["heads"], meta["D"], meta["rd"], meta["theta"]
    inv = 1.0 / (theta ** (np.arange(0, rd, 2, dtype=np.float64) / rd))
    ang = float(pos) * inv
    cos = np.ones(D, dtype=np.float32)
    sin = np.zeros(D, dtype=np.float32)
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    cos[:rd // 2], cos[rd // 2:rd] = c, c
    sin[:rd // 2], sin[rd // 2:rd] = -s, s
    return (
        np.broadcast_to(cos[None], (1, heads, D)).copy(),
        np.broadcast_to(sin[None], (1, heads, D)).copy(),
    )


def _pythia_specs(meta, R=1, P=2, S=32, wdt="f16"):
    L, H, heads, D, ffn, V = meta["L"], meta["H"], meta["heads"], meta["D"], meta["ffn"], meta["V"]
    args = [
        ("x", [R, H], "f32", "runtime"),
        ("rope_cos", [R, heads, D], "f32", "runtime"),
        ("rope_sin", [R, heads, D], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(L):
        args += [(f"l{l}_kpool", [S, heads, D], "f16", "state"), (f"l{l}_vpool", [S, heads, D], "f16", "state")]
    for l in range(L):
        args += [
            (f"l{l}_ln1_g", [H], "f32", "weight"), (f"l{l}_ln1_b", [H], "f32", "weight"),
            (f"l{l}_ln2_g", [H], "f32", "weight"), (f"l{l}_ln2_b", [H], "f32", "weight"),
            (f"l{l}_wqkv", [3 * H, H], "f16", "weight"), (f"l{l}_bqkv", [3 * H], "f32", "weight"),
            (f"l{l}_wo", [H, H], "f16", "weight"), (f"l{l}_bo", [H], "f32", "weight"),
            (f"l{l}_wup", [ffn, H], "f16", "weight"), (f"l{l}_bup", [ffn], "f32", "weight"),
            (f"l{l}_wdown", [H, ffn], "f16", "weight"), (f"l{l}_bdown", [H], "f32", "weight"),
        ]
    args += [("lnf_g", [H], "f32", "weight"), ("lnf_b", [H], "f32", "weight"), ("head", [V, H], "f16", "weight")]
    return _fp8_specs(args) if wdt == "fp8" else args


class _PythiaStep(torch.nn.Module):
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
            ln1 = _layernorm(x, a[f"l{l}_ln1_g"], a[f"l{l}_ln1_b"], eps)
            ln2 = _layernorm(x, a[f"l{l}_ln2_g"], a[f"l{l}_ln2_b"], eps)
            qkv = _lin(ln1, a[f"l{l}_wqkv"], a[f"l{l}_bqkv"], round_act=ra)
            q = qkv[:, :H].reshape(R, heads, D)
            k = qkv[:, H:2 * H].reshape(R, heads, D)
            v = qkv[:, 2 * H:3 * H].reshape(R, heads, D)
            q = ops.rope_partial(q, a["rope_cos"], a["rope_sin"], rd)
            k = ops.rope_partial(k, a["rope_cos"], a["rope_sin"], rd)
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = _lin(ctx.reshape(R, H), a[f"l{l}_wo"], a[f"l{l}_bo"], round_act=ra)
            hdn = _gelu_exact(_lin(ln2, a[f"l{l}_wup"], a[f"l{l}_bup"], round_act=ra))
            mlp_out = _lin(hdn, a[f"l{l}_wdown"], a[f"l{l}_bdown"], round_act=ra)
            x = mlp_out + attn_out + x
            pools += [kl, vl]
        logits = _lin(_layernorm(x, a["lnf_g"], a["lnf_b"], eps), a["head"], round_act=ra)
        return (logits, *pools)


def run_pythia_suite(pythia_dir, a, work_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(pythia_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(pythia_dir, dtype=torch.float32).eval()
    prompt = "The capital of France is"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    n_prompt = len(prompt_ids)
    n_decode = 3  # prompt tokens 0..4 + 3 greedy decode steps = 8 steps total (first decode step predicts Paris!)

    with torch.no_grad():
        past = None
        hf_steps = []
        # Step token-by-token through prompt tokens then generate 3 tokens greedily
        all_tokens = list(prompt_ids)
        for pos in range(n_prompt + n_decode):
            tid = all_tokens[pos]
            out = hf_model(input_ids=torch.tensor([[tid]], dtype=torch.long), past_key_values=past, use_cache=True)
            past = out.past_key_values
            lg = out.logits[0, 0].numpy()
            nxt = int(np.argmax(lg))
            hf_steps.append({"pos": pos, "in_tok": tid, "next_tok": nxt, "next_str": tok.decode([nxt]), "logits": lg})
            if pos >= n_prompt - 1 and pos < n_prompt + n_decode - 1:
                all_tokens.append(nxt)

    meta6, raw6 = _load_pythia(pythia_dir, n_layers=None)
    S, P = 32, 2

    # First verify our PyTorch Step matches HF FP32 numerically before running compiler cases
    sp_fp32 = _pythia_specs(meta6, R=1, P=P, S=S, wdt="f16")
    pt_mod = _PythiaStep(meta6, sp_fp32, R=1, round_act=False)
    pt_args = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in raw6.items() if k != "embed"}
    for l in range(meta6["L"]):
        pt_args[f"l{l}_kpool"] = torch.zeros(S, meta6["heads"], meta6["D"], dtype=torch.float32)
        pt_args[f"l{l}_vpool"] = torch.zeros(S, meta6["heads"], meta6["D"], dtype=torch.float32)
    tab0 = torch.arange(P, dtype=torch.int32)[None, :]
    pt_max_abs, pt_min_cos, pt_toks = 0.0, 1.0, []
    with torch.no_grad():
        for pos in range(n_prompt + n_decode):
            tid = all_tokens[pos]
            pt_args["x"] = torch.from_numpy(raw6["embed"][tid][None, :].copy())
            rc, rs = _pythia_rope(pos, meta6)
            pt_args["rope_cos"] = torch.from_numpy(rc)
            pt_args["rope_sin"] = torch.from_numpy(rs)
            pt_args["slots"] = torch.tensor([pos], dtype=torch.int32)
            pt_args["tables"] = tab0
            pt_args["lens"] = torch.tensor([pos + 1], dtype=torch.int32)
            outs = pt_mod(*[pt_args[n] for n, _s, _d, _r in sp_fp32])
            for l in range(meta6["L"]):
                pt_args[f"l{l}_kpool"] = outs[1 + 2 * l]
                pt_args[f"l{l}_vpool"] = outs[1 + 2 * l + 1]
            lg = outs[0][0].numpy()
            pt_max_abs = max(pt_max_abs, float(np.max(np.abs(lg - hf_steps[pos]["logits"]))))
            pt_min_cos = min(pt_min_cos, _cos_sim(lg, hf_steps[pos]["logits"]))
            pt_toks.append(int(np.argmax(lg)))

    hf_next_toks = [s["next_tok"] for s in hf_steps]
    assert pt_toks == hf_next_toks and pt_max_abs < 2e-2 and pt_min_cos > 0.99999, (
        f"PythiaStep FP32 reference mismatch vs HF: max_abs={pt_max_abs}, cos={pt_min_cos}, "
        f"pt_toks={pt_toks} vs hf_toks={hf_next_toks}"
    )

    # Prepare step input stream for autoregressive runs (n_steps=n_prompt+n_decode or 1)
    def make_inputs(n_steps):
        seq = []
        tab = np.arange(P, dtype=np.int32)[None, :]
        for pos in range(n_steps):
            tid = all_tokens[pos]
            rc, rs = _pythia_rope(pos, meta6)
            seq.append({
                "x": raw6["embed"][tid][None, :].astype(np.float32).copy(),
                "rope_cos": rc,
                "rope_sin": rs,
                "slots": np.array([pos], dtype=np.int32),
                "tables": tab,
                "lens": np.array([pos + 1], dtype=np.int32),
            })
        return seq

    cases_spec = [
        ("pythia_6L_cutter_f16", 6, "f16", 0, n_prompt + n_decode),
        ("pythia_6L_tp2_f16", 6, "f16", 2, n_prompt + n_decode),
        ("pythia_6L_tp4_f16", 6, "f16", 4, 1),
        ("pythia_1L_tp8_f16", 1, "f16", 8, 1),
        ("pythia_6L_tp2_fp8", 6, "fp8", 2, n_prompt + n_decode),
    ]
    out_cases = []
    cutter_6l_f16_logits = None
    for cname, nl, wdt, ch, nsteps in cases_spec:
        meta_c, raw_c = (meta6, raw6) if nl == 6 else _load_pythia(pythia_dir, n_layers=nl)
        specs_c = _pythia_specs(meta_c, R=1, P=P, S=S, wdt=wdt)
        args_c = _quantize_weights_np(raw_c, specs_c, wdt)
        for l in range(nl):
            args_c[f"l{l}_kpool"] = np.zeros((S, meta_c["heads"], meta_c["D"]), np.float16)
            args_c[f"l{l}_vpool"] = np.zeros((S, meta_c["heads"], meta_c["D"]), np.float16)

        step_ins = make_inputs(nsteps)
        pt_ref_mod = _PythiaStep(meta_c, specs_c, R=1, round_act=True)
        ref_logits = _run_torch_ref(pt_ref_mod, specs_c, args_c, step_ins)
        case_dir = os.path.join(work_dir, cname)
        res = _run_single_case(
            cname, lambda mc=meta_c, sc=specs_c: (_PythiaStep(mc, sc, R=1, round_act=True), sc),
            step_ins, args_c, a, case_dir,
            profile="ref", chips=ch, weight_banks=2, rows=1,
        )
        if res["passed"]:
            logits_list = res.pop("logits")
            cut_ref = None
            if ch > 0 and wdt == "fp8":
                cut_ref = _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), specs_c, args_c, step_ins, a)
            elif nl == 6 and wdt == "f16":
                if ch == 0:
                    cutter_6l_f16_logits = logits_list
                elif cutter_6l_f16_logits is not None:
                    cut_ref = cutter_6l_f16_logits[:nsteps]
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            toks = [int(np.argmax(lg[0])) for lg in logits_list]
            if nl == 6:
                coss = [_cos_sim(lg[0], hf_steps[i]["logits"]) for i, lg in enumerate(logits_list)]
                tok_matches = [int(toks[i] == hf_steps[i]["next_tok"]) for i in range(len(toks))]
                res["hf_cos_min"] = round(min(coss), 6)
                res["hf_next_tok_matches"] = f"{sum(tok_matches)}/{len(tok_matches)}"
                res["token_agreement_policy"] = "all_fixture_tokens_required" if wdt == "f16" else "reported_only"
                res["model_quality"] = "not_measured"
                res["decoded_tail"] = tok.decode(toks[n_prompt - 1:]) if len(toks) >= n_prompt else tok.decode(toks)
                if res["passed"] and wdt == "f16":
                    if min(coss) < 0.9999 or sum(tok_matches) != len(toks):
                        res["passed"] = False
                        res["failure_stage"] = "numerical_accuracy"
                        res["error"] = (
                            f"vs HF FP32: hf_cos_min={min(coss):.6f}, "
                            f"tok_matches={sum(tok_matches)}/{len(toks)}"
                        )
        out_cases.append(res)

    return {
        "prompt": prompt,
        "hf_tokens_after_prompt": tok.decode(hf_next_toks[n_prompt - 1:]),
        "pt_vs_hf_fp32_max_abs": pt_max_abs,
        "pt_vs_hf_fp32_min_cos": round(pt_min_cos, 7),
        "cases": out_cases,
    }


# ---- Model 2: Unseen Architecture — Gemma-2/3 Style ----------------------------------------------
class _GemmaStyleStep(torch.nn.Module):
    def __init__(self, c, specs, R=1, round_act=True):
        super().__init__()
        self.c, self.specs, self.R, self.round_act = c, specs, R, round_act
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R, ra = self.c, self.R, self.round_act
        Hkv, D, qd, kd, eps, cap = c["Hkv"], c["D"], c["heads"] * c["D"], c["Hkv"] * c["D"], c["eps"], c["cap"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            xn = _rmsnorm(x, a[f"l{l}_ln1"], eps, one_plus=True)
            wqkv = a[f"l{l}_wqkv"]
            q = _lin(xn, wqkv[:qd], round_act=ra).reshape(R, c["heads"], D)
            k = _lin(xn, wqkv[qd:qd + kd], round_act=ra).reshape(R, Hkv, D)
            v = _lin(xn, wqkv[qd + kd:qd + 2 * kd], round_act=ra).reshape(R, Hkv, D)
            q = _rmsnorm(q, a[f"l{l}_q_norm"], eps, one_plus=True)
            k = _rmsnorm(k, a[f"l{l}_k_norm"], eps, one_plus=True)
            kind = "local" if (l % 2 == 0) else "global"
            q = ops.rope(q, a[f"cos_q_{kind}"], a[f"sin_q_{kind}"])
            k = ops.rope(k, a[f"cos_k_{kind}"], a[f"sin_k_{kind}"])
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = _lin(ctx.reshape(R, qd), a[f"l{l}_wo"], round_act=ra)
            x = x + _rmsnorm(attn_out, a[f"l{l}_post_attn_norm"], eps, one_plus=True)
            xm = _rmsnorm(x, a[f"l{l}_ln2"], eps, one_plus=True)
            hdn = _gelu_tanh(_lin(xm, a[f"l{l}_wgate"], round_act=ra)) * _lin(xm, a[f"l{l}_wup"], round_act=ra)
            mlp_out = _lin(hdn, a[f"l{l}_wdown"], round_act=ra)
            x = x + _rmsnorm(mlp_out, a[f"l{l}_post_mlp_norm"], eps, one_plus=True)
            pools += [kl, vl]
        logits = _lin(_rmsnorm(x, a["lnf"], eps, one_plus=True), a["wte"], round_act=ra)
        logits = cap * torch.tanh(logits * (1.0 / cap))
        return (logits, *pools)


def run_gemma_suite(a, work_dir):
    c = dict(L=2, H=384, ffn=1024, heads=4, Hkv=2, D=96, V=512, eps=1e-6, cap=30.0)
    S, P, R = 32, 2, 1
    qd, kd = c["heads"] * c["D"], c["Hkv"] * c["D"]
    base_specs = [
        ("x", [R, c["H"]], "f32", "runtime"),
        ("cos_q_local", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("sin_q_local", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("cos_k_local", [R, c["Hkv"], c["D"]], "f32", "runtime"),
        ("sin_k_local", [R, c["Hkv"], c["D"]], "f32", "runtime"),
        ("cos_q_global", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("sin_q_global", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("cos_k_global", [R, c["Hkv"], c["D"]], "f32", "runtime"),
        ("sin_k_global", [R, c["Hkv"], c["D"]], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
    ]
    for l in range(c["L"]):
        base_specs += [(f"l{l}_kpool", [S, c["Hkv"], c["D"]], "f16", "state"),
                       (f"l{l}_vpool", [S, c["Hkv"], c["D"]], "f16", "state")]
    for l in range(c["L"]):
        base_specs += [
            (f"l{l}_ln1", [c["H"]], "f32", "weight"),
            (f"l{l}_post_attn_norm", [c["H"]], "f32", "weight"),
            (f"l{l}_ln2", [c["H"]], "f32", "weight"),
            (f"l{l}_post_mlp_norm", [c["H"]], "f32", "weight"),
            (f"l{l}_q_norm", [c["D"]], "f32", "weight"),
            (f"l{l}_k_norm", [c["D"]], "f32", "weight"),
            (f"l{l}_wqkv", [qd + 2 * kd, c["H"]], "f16", "weight"),
            (f"l{l}_wo", [c["H"], qd], "f16", "weight"),
            (f"l{l}_wgate", [c["ffn"], c["H"]], "f16", "weight"),
            (f"l{l}_wup", [c["ffn"], c["H"]], "f16", "weight"),
            (f"l{l}_wdown", [c["H"], c["ffn"]], "f16", "weight"),
        ]
    base_specs += [("lnf", [c["H"]], "f32", "weight"), ("wte", [c["V"], c["H"]], "f16", "weight")]

    rng = np.random.default_rng(101)
    raw = {}
    for n, sh, dt, role in base_specs:
        if role == "weight":
            raw[n] = rng.normal(0.0, 0.08, size=sh).astype(np.float32)
        elif role == "state":
            raw[n] = np.zeros(sh, np.float16)

    def _rope_vec(theta, h):
        inv = 1.0 / (theta ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
        ang = 3.0 * inv
        cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
        return np.broadcast_to(cos[None], (1, h, c["D"])).copy(), np.broadcast_to(sin[None], (1, h, c["D"])).copy()

    cq_l, sq_l = _rope_vec(1e4, c["heads"])
    ck_l, sk_l = _rope_vec(1e4, c["Hkv"])
    cq_g, sq_g = _rope_vec(1e6, c["heads"])
    ck_g, sk_g = _rope_vec(1e6, c["Hkv"])
    step_in = [{
        "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
        "cos_q_local": cq_l, "sin_q_local": sq_l, "cos_k_local": ck_l, "sin_k_local": sk_l,
        "cos_q_global": cq_g, "sin_q_global": sq_g, "cos_k_global": ck_g, "sin_k_global": sk_g,
        "slots": np.array([2], dtype=np.int32),
        "tables": np.arange(P, dtype=np.int32)[None, :],
        "lens": np.array([3], dtype=np.int32),
    }]

    out = []
    cutter_logits = None
    for cname, wdt, ch in (("gemma_cutter_f16", "f16", 0), ("gemma_tp2_f16", "f16", 2),
                           ("gemma_tp4_f16", "f16", 4), ("gemma_tp2_fp8", "fp8", 2)):
        sp = _fp8_specs(base_specs) if wdt == "fp8" else base_specs
        ad = _quantize_weights_np(raw, sp, wdt)
        for l in range(c["L"]):
            ad[f"l{l}_kpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
            ad[f"l{l}_vpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_GemmaStyleStep(c, sp, R=R), sp, ad, step_in)
        res = _run_single_case(cname, lambda c=c, sp=sp: (_GemmaStyleStep(c, sp, R=R), sp),
                               step_in, ad, a, case_dir, profile="ref", chips=ch)
        logits_list = res.pop("logits", None)
        if res["passed"]:
            cut_ref = cutter_logits if (ch > 0 and wdt == "f16") else (
                _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a)
                if (ch > 0 and wdt == "fp8") else None
            )
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if ch == 0 and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 3: Unseen Architecture — Cohere Command-R / PaLM Parallel Block -----------------------
class _CohereStyleStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        qd, kd, eps = c["heads"] * c["D"], c["Hkv"] * c["D"], c["eps"]
        a = dict(zip(self.names, args))
        x, pools = a["x"], []
        for l in range(c["L"]):
            xn = _rmsnorm(x, a[f"l{l}_ln"], eps, one_plus=False)
            wqkv = a[f"l{l}_wqkv"]
            q = _lin(xn, wqkv[:qd]).reshape(R, c["heads"], c["D"])
            k = _lin(xn, wqkv[qd:qd + kd]).reshape(R, c["Hkv"], c["D"])
            v = _lin(xn, wqkv[qd + kd:qd + 2 * kd]).reshape(R, c["Hkv"], c["D"])
            q = _rmsnorm(q, a[f"l{l}_q_norm"], eps, one_plus=False)
            k = _rmsnorm(k, a[f"l{l}_k_norm"], eps, one_plus=False)
            q = ops.rope(q, a["cos_q"], a["sin_q"])
            k = ops.rope(k, a["cos_k"], a["sin_k"])
            kl = ops.kv_write(a[f"l{l}_kpool"], k, a["slots"])
            vl = ops.kv_write(a[f"l{l}_vpool"], v, a["slots"])
            ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
            attn_out = _lin(ctx.reshape(R, qd), a[f"l{l}_wo"])
            hdn = _silu(_lin(xn, a[f"l{l}_wgate"])) * _lin(xn, a[f"l{l}_wup"])
            mlp_out = _lin(hdn, a[f"l{l}_wdown"])
            x = x + attn_out + mlp_out
            pools += [kl, vl]
        logits = _lin(_rmsnorm(x, a["lnf"], eps, one_plus=False), a["head"])
        return (logits, *pools)


def run_cohere_suite(a, work_dir):
    c = dict(L=1, H=512, ffn=1280, heads=16, Hkv=16, D=32, V=640, eps=1e-5)
    S, P, R = 32, 2, 1
    qd, kd = c["heads"] * c["D"], c["Hkv"] * c["D"]
    base_specs = [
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
        ("l0_ln", [c["H"]], "f32", "weight"),
        ("l0_q_norm", [c["D"]], "f32", "weight"),
        ("l0_k_norm", [c["D"]], "f32", "weight"),
        ("l0_wqkv", [qd + 2 * kd, c["H"]], "f16", "weight"),
        ("l0_wo", [c["H"], qd], "f16", "weight"),
        ("l0_wgate", [c["ffn"], c["H"]], "f16", "weight"),
        ("l0_wup", [c["ffn"], c["H"]], "f16", "weight"),
        ("l0_wdown", [c["H"], c["ffn"]], "f16", "weight"),
        ("lnf", [c["H"]], "f32", "weight"),
        ("head", [c["V"], c["H"]], "f16", "weight"),
    ]
    rng = np.random.default_rng(202)
    raw = {n: rng.normal(0.0, 0.1, size=sh).astype(np.float32) if role == "weight" else np.zeros(sh, np.float16)
           for n, sh, _d, role in base_specs if role in ("weight", "state")}
    raw["l0_ln"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["l0_q_norm"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)
    raw["l0_k_norm"] = rng.uniform(0.8, 1.2, size=[c["D"]]).astype(np.float32)

    inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
    ang = 2.0 * inv
    cos = np.broadcast_to(np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)[None], (1, c["heads"], c["D"])).copy()
    sin = np.broadcast_to(np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)[None], (1, c["heads"], c["D"])).copy()
    step_in = [{
        "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
        "cos_q": cos, "sin_q": sin, "cos_k": cos, "sin_k": sin,
        "slots": np.array([1], dtype=np.int32),
        "tables": np.arange(P, dtype=np.int32)[None, :],
        "lens": np.array([2], dtype=np.int32),
    }]

    out = []
    cutter_logits = None
    for cname, wdt, ch in (("cohere_cutter_f16", "f16", 0), ("cohere_tp4_f16", "f16", 4),
                           ("cohere_tp16_f16", "f16", 16), ("cohere_tp4_fp8", "fp8", 4)):
        sp = _fp8_specs(base_specs) if wdt == "fp8" else base_specs
        ad = _quantize_weights_np(raw, sp, wdt)
        ad["l0_kpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
        ad["l0_vpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_CohereStyleStep(c, sp, R=R), sp, ad, step_in)
        res = _run_single_case(cname, lambda c=c, sp=sp: (_CohereStyleStep(c, sp, R=R), sp),
                               step_in, ad, a, case_dir, profile="ref", chips=ch)
        logits_list = res.pop("logits", None)
        if res["passed"]:
            cut_ref = cutter_logits if (ch > 0 and wdt == "f16") else (
                _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_in, a)
                if (ch > 0 and wdt == "fp8") else None
            )
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if ch == 0 and wdt == "f16":
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 4: Unseen Architecture — Mixtral / Qwen3-MoE Style ------------------------------------
class _MixtralStyleStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        qd, kd, eps = c["heads"] * c["D"], c["Hkv"] * c["D"], c["eps"]
        a = dict(zip(self.names, args))
        x = a["x"]
        xn = _rmsnorm(x, a["l0_ln1"], eps)
        wqkv = a["l0_wqkv"]
        q = _lin(xn, wqkv[:qd]).reshape(R, c["heads"], c["D"])
        k = _lin(xn, wqkv[qd:qd + kd]).reshape(R, c["Hkv"], c["D"])
        v = _lin(xn, wqkv[qd + kd:qd + 2 * kd]).reshape(R, c["Hkv"], c["D"])
        q = ops.rope(q, a["cos_q"], a["sin_q"])
        k = ops.rope(k, a["cos_k"], a["sin_k"])
        kl = ops.kv_write(a["l0_kpool"], k, a["slots"])
        vl = ops.kv_write(a["l0_vpool"], v, a["slots"])
        ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
        x = x + _lin(ctx.reshape(R, qd), a["l0_wo"])

        xm = _rmsnorm(x, a["l0_ln2"], eps)
        router_logits = _lin(xm, a["l0_router"])
        scores = torch.softmax(router_logits, dim=-1)
        mask = ops.topk_mask(scores, c["topk"])
        raw_w = scores * mask
        wts = raw_w * (1.0 / raw_w.sum(dim=-1, keepdim=True))
        x = x + ops.moe_ffn(xm, wts, a["l0_w13"], a["l0_w2"], act="silu", pre_scale=False, round_f16=True)
        logits = _lin(_rmsnorm(x, a["lnf"], eps), a["head"])
        return (logits, kl, vl)


def run_mixtral_suite(a, work_dir):
    c = dict(H=512, moe_inter=640, E=8, topk=2, heads=8, Hkv=4, D=64, V=640, eps=1e-5)
    S, P = 32, 2
    qd, kd = c["heads"] * c["D"], c["Hkv"] * c["D"]

    def make_specs(R):
        return [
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
            ("l0_ln1", [c["H"]], "f32", "weight"),
            ("l0_ln2", [c["H"]], "f32", "weight"),
            ("l0_wqkv", [qd + 2 * kd, c["H"]], "f16", "weight"),
            ("l0_wo", [c["H"], qd], "f16", "weight"),
            ("l0_router", [c["E"], c["H"]], "f16", "weight"),
            ("l0_w13", [c["E"], 2 * c["moe_inter"], c["H"]], "f16", "weight"),
            ("l0_w2", [c["E"], c["H"], c["moe_inter"]], "f16", "weight"),
            ("lnf", [c["H"]], "f32", "weight"),
            ("head", [c["V"], c["H"]], "f16", "weight"),
        ]

    rng = np.random.default_rng(303)
    raw = {}
    for n, sh, _d, role in make_specs(1):
        if role == "weight":
            raw[n] = rng.normal(0.0, 0.08, size=sh).astype(np.float32)
    raw["l0_ln1"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["l0_ln2"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)

    def make_inputs(R):
        inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
        ang = 1.0 * inv
        cos1 = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin1 = np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)
        return [{
            "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
            "cos_q": np.broadcast_to(cos1[None, None, :], (R, c["heads"], c["D"])).copy(),
            "sin_q": np.broadcast_to(sin1[None, None, :], (R, c["heads"], c["D"])).copy(),
            "cos_k": np.broadcast_to(cos1[None, None, :], (R, c["Hkv"], c["D"])).copy(),
            "sin_k": np.broadcast_to(sin1[None, None, :], (R, c["Hkv"], c["D"])).copy(),
            "slots": np.arange(R, dtype=np.int32),
            "tables": np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy(),
            "lens": np.arange(1, R + 1, dtype=np.int32),
        }]

    cases = [
        ("mixtral_cutter_f16", "ref", "f16", 0, 1, 1),
        ("mixtral_tp4_f16", "ref", "f16", 4, 1, 1),
        ("mixtral_ep2_tp2_f16", "ref", "f16", 4, 2, 1),
        ("mixtral_ep4_tp2_f16", "ref", "f16", 8, 4, 1),
        ("mixtral_ep2_tp2_fp8", "ref", "fp8", 4, 2, 1),
        ("mixtral_tp1_fp8_rate2", "test/fp8_rate2", "fp8", 1, 1, 2),
    ]
    step_ins_by_r = {1: make_inputs(1), 2: make_inputs(2)}
    out = []
    cutter_logits = None
    for cname, prof, wdt, ch, ep, R in cases:
        sp = make_specs(R)
        if wdt == "fp8":
            sp = _fp8_specs(sp)
        ad = _quantize_weights_np(raw, sp, wdt)
        ad["l0_kpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
        ad["l0_vpool"] = np.zeros((S, c["Hkv"], c["D"]), np.float16)
        step_ins = step_ins_by_r[R]
        case_dir = os.path.join(work_dir, cname)
        ref_logits = _run_torch_ref(_MixtralStyleStep(c, sp, R=R), sp, ad, step_ins)
        res = _run_single_case(
            cname, lambda c=c, sp=sp, R=R: (_MixtralStyleStep(c, sp, R=R), sp),
            step_ins, ad, a, case_dir,
            profile=prof, chips=ch, ep=ep, rows=R,
        )
        logits_list = res.pop("logits", None)
        if res["passed"] and prof == "test/fp8_rate2" and res["fp8_pair"] <= 0:
            res["passed"] = False
            res["failure_stage"] = "fp8_rate2_check"
            res["error"] = f"expected fp8_pair > 0, got {res['fp8_pair']}"
        if res["passed"]:
            cut_ref = None
            if ch > 0 and R == 1 and wdt == "f16":
                cut_ref = cutter_logits
            elif ch > 0 and wdt == "fp8":
                cut_ref = _run_cutter_l1_ref(os.path.join(case_dir, "step.l0.mlir"), sp, ad, step_ins, a, profile=prof, rows=R)
            _verify_case_numerics(res, logits_list, ref_logits, wdt, cutter_logits=cut_ref)
            if ch == 0 and wdt == "f16" and R == 1:
                cutter_logits = logits_list
        out.append(res)
    return {"cases": out}


# ---- Model 5: Replicated->Sharded Slice Micro-Check (non-segmented fused QKV) -----------------
class _ReplicatedSliceStep(torch.nn.Module):
    def __init__(self, c, specs, R=1):
        super().__init__()
        self.c, self.specs, self.R = c, specs, R
        self.names = [a[0] for a in specs]

    def forward(self, *args):
        c, R = self.c, self.R
        H, heads, D, eps = c["H"], c["heads"], c["D"], c["eps"]
        a = dict(zip(self.names, args))
        x = a["x"]
        xn = _rmsnorm(x, a["l0_ln"], eps)
        qkv = _lin(xn, a["l0_wqkv"], a["l0_bqkv"])
        # Extra non-slice user keeps qkv Replicated so SliceOp exercises Replicated -> Sharded directly.
        qkv_gate = 1.0 + qkv.mean(dim=-1, keepdim=True) * 0.01
        q = ops.rope(qkv[:, :H].reshape(R, heads, D), a["cos_q"], a["sin_q"])
        k = ops.rope(qkv[:, H:2 * H].reshape(R, heads, D), a["cos_k"], a["sin_k"])
        v = qkv[:, 2 * H:3 * H].reshape(R, heads, D)
        kl = ops.kv_write(a["l0_kpool"], k, a["slots"])
        vl = ops.kv_write(a["l0_vpool"], v, a["slots"])
        ctx = ops.paged_attention(q, kl, vl, a["tables"], a["lens"])
        attn_out = _lin(ctx.reshape(R, H), a["l0_wo"], a["l0_bo"])
        x = x + attn_out * qkv_gate
        logits = _lin(_rmsnorm(x, a["lnf"], eps), a["head"])
        return (logits, kl, vl)


def run_replicated_slice_suite(a, work_dir):
    c = dict(H=512, heads=8, D=64, V=640, eps=1e-5)
    S, P, R = 32, 2, 1
    specs = [
        ("x", [R, c["H"]], "f32", "runtime"),
        ("cos_q", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("sin_q", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("cos_k", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("sin_k", [R, c["heads"], c["D"]], "f32", "runtime"),
        ("slots", [R], "i32", "runtime"),
        ("tables", [R, P], "i32", "runtime"),
        ("lens", [R], "i32", "runtime"),
        ("l0_kpool", [S, c["heads"], c["D"]], "f16", "state"),
        ("l0_vpool", [S, c["heads"], c["D"]], "f16", "state"),
        ("l0_ln", [c["H"]], "f32", "weight"),
        ("l0_wqkv", [3 * c["H"], c["H"]], "f16", "weight"),
        ("l0_bqkv", [3 * c["H"]], "f32", "weight"),
        ("l0_wo", [c["H"], c["H"]], "f16", "weight"),
        ("l0_bo", [c["H"]], "f32", "weight"),
        ("lnf", [c["H"]], "f32", "weight"),
        ("head", [c["V"], c["H"]], "f16", "weight"),
    ]
    rng = np.random.default_rng(404)
    raw = {n: rng.normal(0.0, 0.1, size=sh).astype(np.float32) if role == "weight" else np.zeros(sh, np.float16)
           for n, sh, _d, role in specs if role in ("weight", "state")}
    raw["l0_ln"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    raw["lnf"] = rng.uniform(0.8, 1.2, size=[c["H"]]).astype(np.float32)
    ad = _quantize_weights_np(raw, specs, "f16")
    inv = 1.0 / (10000.0 ** (np.arange(0, c["D"], 2, dtype=np.float64) / c["D"]))
    ang = 2.0 * inv
    cos = np.broadcast_to(np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)[None], (1, c["heads"], c["D"])).copy()
    sin = np.broadcast_to(np.concatenate([-np.sin(ang), np.sin(ang)]).astype(np.float32)[None], (1, c["heads"], c["D"])).copy()
    step_in = [{
        "x": rng.normal(0.0, 0.25, size=(R, c["H"])).astype(np.float32),
        "cos_q": cos, "sin_q": sin, "cos_k": cos, "sin_k": sin,
        "slots": np.array([1], dtype=np.int32),
        "tables": np.arange(P, dtype=np.int32)[None, :],
        "lens": np.array([2], dtype=np.int32),
    }]
    ref_logits = _run_torch_ref(_ReplicatedSliceStep(c, specs, R=R), specs, ad, step_in)
    res = _run_single_case(
        "replicated_slice_tp2_f16", lambda c=c, sp=specs: (_ReplicatedSliceStep(c, sp, R=R), sp),
        step_in, ad, a, os.path.join(work_dir, "replicated_slice_tp2_f16"), profile="ref", chips=2,
    )
    logits_list = res.pop("logits", None)
    if res["passed"]:
        _verify_case_numerics(res, logits_list, ref_logits, "f16")
    return {"cases": [res]}


def main():
    ap = argparse.ArgumentParser(description="Strict blind compiler generalization test suite")
    ap.add_argument("--pythia-dir", required=True, help="local directory with EleutherAI/pythia-70m")
    ap.add_argument("--tspc-opt", default=os.environ.get("TSPC_OPT", os.path.join(TSPC_ROOT, "compiler/build/bin/tspc-opt")))
    ap.add_argument("--tspc-sched", default=os.environ.get("TSPC_SCHED", os.path.join(TSPC_ROOT, "compiler/build/bin/tspc-sched")))
    ap.add_argument("--asm", default=os.environ.get("OTS_ASM") or shutil.which("ots-asm") or "ots-asm")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not __debug__:
        ap.error("generalization qualification requires assertions")

    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    report = {
        "pythia_70m": run_pythia_suite(a.pythia_dir, a, os.path.join(a.work, "pythia_70m")),
        "gemma_style": run_gemma_suite(a, os.path.join(a.work, "gemma_style")),
        "cohere_style": run_cohere_suite(a, os.path.join(a.work, "cohere_style")),
        "mixtral_style": run_mixtral_suite(a, os.path.join(a.work, "mixtral_style")),
        "replicated_slice_tp2": run_replicated_slice_suite(a, os.path.join(a.work, "replicated_slice_tp2")),
        "elapsed_s": round(time.time() - t0, 2),
        "model_quality": {"status": "not_measured", "perplexity": None, "task_metric": None},
    }

    total, passed = 0, 0
    print("\n=== Generalization Summary ===")
    for model_key in ("pythia_70m", "gemma_style", "cohere_style", "mixtral_style", "replicated_slice_tp2"):
        for c in report[model_key]["cases"]:
            total += 1
            if c["passed"]:
                passed += 1
                num = f"max_abs_pt={c.get('max_abs_vs_pt')} rel_pt={c.get('rel_max_vs_pt')} cos_pt={c.get('cos_vs_pt')}"
                if "max_abs_vs_cutter" in c:
                    num += f" cut={c['max_abs_vs_cutter']}"
                extra = f" hf_cos={c['hf_cos_min']} tok={c['hf_next_tok_matches']} tail={c['decoded_tail']!r}" if "hf_cos_min" in c else ""
                print(f"  PASS  {model_key}/{c['name']}  chips={c['chips']}  cyc={c['iss_cycles']}  {num}{extra}")
            else:
                print(f"  FAIL  {model_key}/{c['name']}  stage={c.get('failure_stage')}  err={c.get('error', '')[:240]}")
    report["total_cases"] = total
    report["passed_cases"] = passed
    report["all_passed"] = (total > 0 and passed == total)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nGeneralization: {passed}/{total} passed in {report['elapsed_s']}s -> {a.out}")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
