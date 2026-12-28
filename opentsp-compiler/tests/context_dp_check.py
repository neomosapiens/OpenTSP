"""Context and data parallelism verification suite: Context Parallelism (cp + partial<lse> for S > VL),
DP & intra-stage dp_attn (including unrolled state_read/state_write & DpRuntime/TspcBackend),
GPU<->OpenTSP handoff.py + OpenTSP-native Ring Pass-KV prefill_cp -> cp decode shared pools,
search/capacity (slots x context) ISS check, compiler purity, py_compile, and placement/collective/MoE regressions.

Usage:
  python3 tests/context_dp_check.py \
    --tspc-opt ... --tspc-sched ... --asm ... --baseline-sched ... \
    --work $TSPC_TEST_WORK_ROOT/context_dp \
    --out $TSPC_TEST_WORK_ROOT/context_dp/summary.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
COMP_ROOT = os.path.normpath(os.path.join(HERE, ".."))
TOOLS = os.path.join(COMP_ROOT, "tools")
for p in (COMP_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from moe_lowering_check import _peak_rss_mb, run_cmd, system_options  # noqa: E402
from moe_placement_check import (  # noqa: E402
    LAT_SPECS,
    _clone_residents,
    _compile_part_l0_to_system,
    _run_l1_and_iss_multi_step,
    _save_summary,
)
from tspc import fx, handoff, machine, ops, runtime, step_args, tile_interp, timing  # noqa: E402
from opentsp_models import transformer  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402

BLOCK = 16


def _checkpoint(out_path, summary):
    if out_path and summary is not None:
        _save_summary(out_path, summary)


def _pt_rel_err(got, want):
    return float(np.linalg.norm(got - want) / max(1e-9, np.linalg.norm(want)))


def _run_prefill_l1_and_iss(tag, specs, init_args, st_args, vis_fn, slot_list,
                              l0_text, out_dim, tspc_opt, tspc_sched, ots_asm, work_d,
                              part_arg, fp32_ref_out):
    """Run static prefill_cp module (causal_len aware) on tile_interp and ISS across LAT_SPECS."""
    machine.use("ref")
    VL = machine.get().vlanes
    R = specs[0][1][0]
    l1_text, man, lower_s, sched_s = _compile_part_l0_to_system(
        l0_text, part_arg, 1, tspc_opt, tspc_sched, ots_asm, work_d,
    )
    desc = step_args.arg_listing(l1_text)
    res_init = step_args.residents(specs, init_args, VL, l1_text=l1_text)
    state_prefixes = tuple(nm for nm, _, _, rl in specs if rl == "state")

    la = step_args.l1_args(desc, st_args, VL, vis_fn)
    res_interp = _clone_residents(res_init, state_prefixes)
    want = tile_interp.run(l1_text, res_interp, la)
    l1_out = step_args.logits_of(want, R, out_dim, VL)
    rel = _pt_rel_err(l1_out, fp32_ref_out)
    assert rel < 0.02, f"{tag}: l1_vs_fp32_rel_err={rel:.5f} >= 0.02"

    cal_cycles = timing.calibrate(runtime.Runtime(man, _clone_residents(res_init, state_prefixes), ots_asm))
    cycles_by_lat = {}
    last_pools = None
    for lat_spec in LAT_SPECS:
        rt = runtime.Runtime(man, _clone_residents(res_init, state_prefixes), ots_asm, **system_options(lat_spec))
        got, cyc = rt.step(la, slot_list)
        iss_out = step_args.logits_of(got, R, out_dim, VL)
        assert np.array_equal(iss_out.view(np.uint32), l1_out.view(np.uint32)), f"{tag} lat={lat_spec}: ISS != L1"
        assert int(cyc) == cal_cycles, f"{tag} lat={lat_spec}: cyc={cyc} != cal={cal_cycles}"
        iss_pools = rt.pools()
        for k in iss_pools:
            assert np.array_equal(iss_pools[k].view(np.uint8), res_interp[k].view(np.uint8)), (
                f"{tag} lat={lat_spec}: ISS pool {k} != L1"
            )
        last_pools = iss_pools
        cycles_by_lat[lat_spec] = int(cyc)

    back = step_args.state_back(specs, last_pools, VL, l1_text=l1_text, verify_replicas=True)
    return l1_out, back, man, {
        "chips": int(man["chips"]),
        "cycles": cycles_by_lat,
        "rel_err": round(rel, 6),
        "lower_s": lower_s,
        "sched_s": sched_s,
    }


# -------------------------------------------------------------------------------------- CP & S > VL
class _PagedAttnStep(torch.nn.Module):
    def __init__(self, H, D, masked=False):
        super().__init__()
        self.H, self.D, self.masked = H, D, masked

    def forward(self, *xs):
        if self.masked:
            q, kp, vp, tables, lens, k_new, v_new, slots, extra = xs
        else:
            q, kp, vp, tables, lens, k_new, v_new, slots = xs
        kp = ops.kv_write(kp, k_new, slots)
        vp = ops.kv_write(vp, v_new, slots)
        if self.masked:
            ctx = ops.paged_attention_masked(q, kp, vp, tables, lens, extra)
        else:
            ctx = ops.paged_attention(q, kp, vp, tables, lens)
        return ctx.reshape(q.shape[0], self.H * self.D), kp, vp


class _AttnPoolSinkStep(torch.nn.Module):
    def __init__(self, H, D):
        super().__init__()
        self.H, self.D = H, D

    def forward(self, q, kp, vp, mask, sink, k_new, v_new, slots):
        kp = ops.kv_write(kp, k_new, slots)
        vp = ops.kv_write(vp, v_new, slots)
        ctx = ops.attn_pool_sink(q, kp, vp, mask, sink)
        return ctx.reshape(q.shape[0], self.H * self.D), kp, vp


class _DualAttnPoolSinkStep(torch.nn.Module):
    def __init__(self, H, D):
        super().__init__()
        self.H, self.D = H, D

    def forward(self, q, wpool, wmask, cpool, cmask, sink, w_new, c_new, wslots, cslots):
        wpool = ops.kv_write(wpool, w_new, wslots)
        cpool = ops.kv_write(cpool, c_new, cslots)
        ctx = ops.dual_attn_pool_sink(q, wpool, wmask, cpool, cmask, sink)
        return ctx.reshape(q.shape[0], self.H * self.D), wpool, cpool


def check1_context_parallelism(tspc_opt, tspc_sched, ots_asm, work, summary=None, out_path=None):
    print("\n=== Context Parallelism (cp=1..8, S > VL across all 4 attention composites) ===", flush=True)
    d = os.path.join(work, "check1")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(101)
    out = summary.setdefault("check1_context_parallelism", {}) if summary is not None else {}

    # 1a. porbeagle.paged_attention across cp=1, 2, 4, 8 and (cp=2, tp=2), S=256..1024
    for label, S, cp, tp, R in [
        ("paged_s256_cp1_tp1", 256, 1, 1, 2),
        ("paged_s512_cp2_tp1", 512, 2, 1, 2),
        ("paged_s640_cp2_tp2", 640, 2, 2, 2),
        ("paged_s1024_cp4_tp1", 1024, 4, 1, 1),
        ("paged_s1024_cp8_tp1", 1024, 8, 1, 1),
    ]:
        if label in out:
            continue
        H, Hkv, D = 4, 2, 16
        P = S // BLOCK
        specs = [
            ("q", [R, H, D], "f32", "runtime"),
            ("kp", [S, Hkv, D], "f16", "state"),
            ("vp", [S, Hkv, D], "f16", "state"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("k_new", [R, Hkv, D], "f32", "runtime"),
            ("v_new", [R, Hkv, D], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
        ]
        mod = _PagedAttnStep(H, D, masked=False)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_k = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        init_v = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        init_args = {"kp": init_k, "vp": init_v}
        # Test writes spanning distinct cp chunks across 2 steps
        prefill_ctx = min(S - 16, S // 2 + 12)
        pt_kp = torch.tensor(init_k.copy())
        pt_vp = torch.tensor(init_v.copy())
        step_list, vis_fns, slots_list, refs = [], [], [], []
        for s_idx in range(2):
            cur_len = prefill_ctx + s_idx + 1
            cur_slots = np.array([min(S - 1, cur_len - 1 + r * 3) if r > 0 else cur_len - 1 for r in range(R)], np.int32)
            # Keep block-contiguous visibility [0..cur_len-1] for row 0, and subset ending at cur_slots[r] for row r
            q_np = rng.normal(0, 0.4, (R, H, D)).astype(np.float32)
            kn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
            vn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
            tabs = np.tile(np.arange(P, dtype=np.int32)[None, :], (R, 1))
            # Use contiguous prefix length per row matching tables[r]
            lens_arr = np.array([int(cur_slots[r]) + 1 for r in range(R)], np.int32)
            st = {"q": q_np, "tables": tabs, "lens": lens_arr, "k_new": kn_np, "v_new": vn_np, "slots": cur_slots}
            with torch.no_grad():
                ref_ctx, pt_kp, pt_vp = mod(
                    torch.tensor(q_np), pt_kp, pt_vp, torch.tensor(tabs), torch.tensor(lens_arr),
                    torch.tensor(kn_np), torch.tensor(vn_np), torch.tensor(cur_slots),
                )
            step_list.append(st)
            vis_fns.append(lambda r, l=lens_arr: list(range(int(l[r]))))
            slots_list.append([int(x) for x in cur_slots])
            refs.append(ref_ctx.numpy()[0])

        part_arg = f"cp={cp} tp={tp} stages=1 head-chips=0 machine=ref"
        _, info = _run_l1_and_iss_multi_step(
            label, specs, init_args, step_list, vis_fns, slots_list,
            l0, H * D, tspc_opt, tspc_sched, ots_asm, os.path.join(d, label),
            part_arg, fp32_ref_outputs=refs,
        )
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} rel={info['l1_vs_fp32_rel_err']}", flush=True)

    # 1b. porbeagle.paged_attention_masked S=512, cp=2
    label = "paged_masked_s512_cp2"
    if label not in out:
        S, cp, tp, R, H, Hkv, D = 512, 2, 1, 2, 4, 2, 16
        P = S // BLOCK
        specs = [
            ("q", [R, H, D], "f32", "runtime"),
            ("kp", [S, Hkv, D], "f16", "state"),
            ("vp", [S, Hkv, D], "f16", "state"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("k_new", [R, Hkv, D], "f32", "runtime"),
            ("v_new", [R, Hkv, D], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("extra", [R, S], "f32", "runtime"),
        ]
        mod = _PagedAttnStep(H, D, masked=True)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_k = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        init_v = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        q_np = rng.normal(0, 0.4, (R, H, D)).astype(np.float32)
        kn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        vn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        extra = np.where((np.arange(S)[None, :] % 3) == 0, -3.5, 0.0).astype(np.float32)
        extra = np.repeat(extra, R, axis=0)
        slots_np = np.array([290, 310], np.int32)
        tabs = np.tile(np.arange(P, dtype=np.int32)[None, :], (R, 1))
        lens_arr = np.array([291, 311], np.int32)
        with torch.no_grad():
            ref_ctx, _, _ = mod(
                torch.tensor(q_np), torch.tensor(init_k), torch.tensor(init_v),
                torch.tensor(tabs), torch.tensor(lens_arr),
                torch.tensor(kn_np), torch.tensor(vn_np), torch.tensor(slots_np), torch.tensor(extra),
            )
        st = {"q": q_np, "tables": tabs, "lens": lens_arr, "k_new": kn_np, "v_new": vn_np,
              "slots": slots_np, "extra": extra}
        _, info = _run_l1_and_iss_multi_step(
            label, specs, {"kp": init_k, "vp": init_v}, [st],
            [lambda r: list(range(int(lens_arr[r])))], [[290, 310]],
            l0, H * D, tspc_opt, tspc_sched, ots_asm, os.path.join(d, label),
            f"cp={cp} tp={tp} stages=1 head-chips=0 machine=ref", fp32_ref_outputs=[ref_ctx.numpy()[0]],
        )
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} rel={info['l1_vs_fp32_rel_err']}", flush=True)

    # 1c. porbeagle.attn_pool_sink S=512, cp=2 & cp=4
    for label, S, cp in [("attn_pool_sink_s512_cp2", 512, 2), ("attn_pool_sink_s512_cp4", 512, 4)]:
        if label in out:
            continue
        R, H, Hkv, D = 2, 4, 2, 16
        specs = [
            ("q", [R, H, D], "f32", "runtime"),
            ("kp", [S, Hkv, D], "f16", "state"),
            ("vp", [S, Hkv, D], "f16", "state"),
            ("mask", [R, S], "f32", "runtime"),
            ("sink", [H], "f32", "weight"),
            ("k_new", [R, Hkv, D], "f32", "runtime"),
            ("v_new", [R, Hkv, D], "f32", "runtime"),
            ("slots", [R], "i32", "runtime"),
        ]
        mod = _AttnPoolSinkStep(H, D)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_k = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        init_v = rng.normal(0, 0.25, (S, Hkv, D)).astype(np.float16)
        sink_np = rng.normal(0.1, 0.4, (H,)).astype(np.float32)
        q_np = rng.normal(0, 0.4, (R, H, D)).astype(np.float32)
        kn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        vn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        m_np = np.where(np.arange(S)[None, :] <= np.array([[280], [350]]), 0.0, -np.inf).astype(np.float32)
        slots_np = np.array([280, 350], np.int32)
        with torch.no_grad():
            ref_ctx, _, _ = mod(
                torch.tensor(q_np), torch.tensor(init_k), torch.tensor(init_v),
                torch.tensor(m_np), torch.tensor(sink_np),
                torch.tensor(kn_np), torch.tensor(vn_np), torch.tensor(slots_np),
            )
        st = {"q": q_np, "mask": m_np, "k_new": kn_np, "v_new": vn_np, "slots": slots_np}
        _, info = _run_l1_and_iss_multi_step(
            label, specs, {"kp": init_k, "vp": init_v, "sink": sink_np}, [st],
            [lambda _r: []], [[280, 350]],
            l0, H * D, tspc_opt, tspc_sched, ots_asm, os.path.join(d, label),
            f"cp={cp} tp=1 stages=1 head-chips=0 machine=ref", fp32_ref_outputs=[ref_ctx.numpy()[0]],
        )
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} rel={info['l1_vs_fp32_rel_err']}", flush=True)

    # 1d. porbeagle.dual_attn_pool_sink (MLA Hkv=1, wpool S1=512 > VL, cpool S2=384 > VL, cp=2 tp=2)
    label = "dual_attn_pool_sink_s512_s384_cp2_tp2"
    if label not in out:
        R, H, Hkv, D, S1, S2 = 2, 4, 1, 16, 512, 384
        specs = [
            ("q", [R, H, D], "f32", "runtime"),
            ("wpool", [S1, Hkv, D], "f16", "state"),
            ("wmask", [R, S1], "f32", "runtime"),
            ("cpool", [S2, Hkv, D], "f16", "state"),
            ("cmask", [R, S2], "f32", "runtime"),
            ("sink", [H], "f32", "weight"),
            ("w_new", [R, Hkv, D], "f32", "runtime"),
            ("c_new", [R, Hkv, D], "f32", "runtime"),
            ("wslots", [R], "i32", "runtime"),
            ("cslots", [R], "i32", "runtime"),
        ]
        mod = _DualAttnPoolSinkStep(H, D)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_w = rng.normal(0, 0.25, (S1, Hkv, D)).astype(np.float16)
        init_c = rng.normal(0, 0.25, (S2, Hkv, D)).astype(np.float16)
        sink_np = rng.normal(0.0, 0.3, (H,)).astype(np.float32)
        q_np = rng.normal(0, 0.4, (R, H, D)).astype(np.float32)
        wn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        cn_np = rng.normal(0, 0.3, (R, Hkv, D)).astype(np.float32)
        wm_np = np.where(np.arange(S1)[None, :] <= np.array([[270], [271]]), 0.0, -np.inf).astype(np.float32)
        cm_np = np.where(np.arange(S2)[None, :] <= np.array([[270], [271]]), 0.0, -np.inf).astype(np.float32)
        ws_np = np.array([270, 271], np.int32)
        cs_np = np.array([270, 271], np.int32)
        with torch.no_grad():
            ref_ctx, _, _ = mod(
                torch.tensor(q_np), torch.tensor(init_w), torch.tensor(wm_np),
                torch.tensor(init_c), torch.tensor(cm_np), torch.tensor(sink_np),
                torch.tensor(wn_np), torch.tensor(cn_np), torch.tensor(ws_np), torch.tensor(cs_np),
            )
        st = {"q": q_np, "wmask": wm_np, "cmask": cm_np, "w_new": wn_np, "c_new": cn_np,
              "wslots": ws_np, "cslots": cs_np}
        _, info = _run_l1_and_iss_multi_step(
            label, specs, {"wpool": init_w, "cpool": init_c, "sink": sink_np}, [st],
            [lambda _r: []], [[270, 270, 271, 271]],
            l0, H * D, tspc_opt, tspc_sched, ots_asm, os.path.join(d, label),
            "cp=2 tp=2 stages=1 head-chips=0 machine=ref", fp32_ref_outputs=[ref_ctx.numpy()[0]],
        )
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} rel={info['l1_vs_fp32_rel_err']}", flush=True)
    return out


def _lin(x, w):
    return torch.nn.functional.linear(x.half().float(), w.float())


# -------------------------------------------------------------------------------------- DP, dp_attn, DpRuntime
class _UnrolledStateDpStep(torch.nn.Module):
    """Unrolled per-row state_read/state_write + MLA Hkv=1 paged_attention."""
    def __init__(self, R, H, D, state_w):
        super().__init__()
        self.R, self.H, self.D, self.state_w = R, H, D, state_w

    def forward(self, x, spool, sslots, kp, vp, tables, lens, slots, wq, wk, wo):
        q = _lin(x, wq).reshape(self.R, self.H, self.D)
        k = _lin(x, wk).reshape(self.R, 1, self.D)
        kp = ops.kv_write(kp, k, slots)
        vp = ops.kv_write(vp, k, slots)
        ctx = ops.paged_attention(q, kp, vp, tables, lens).reshape(self.R, self.H * self.D)
        parts = []
        for r in range(self.R):
            sr = ops.state_read(spool, sslots[r:r + 1])
            xr = x[r:r + 1]
            nxt = sr * 0.9 + xr[:, :self.state_w] * 0.1
            spool = ops.state_write(spool, sslots[r:r + 1], nxt)
            parts.append(nxt)
        st_cat = torch.cat(parts, dim=0)
        y = _lin(ctx, wo)
        y = torch.cat([y[:, :self.state_w] + st_cat, y[:, self.state_w:]], dim=1)
        return y, spool, kp, vp


class _DpAttnMoeStep(torch.nn.Module):
    """Attention + MoE step for template=dp_attn (AllGather dp -> EP/TP MoE -> ReduceScatter dp)."""
    def __init__(self, H, D, E):
        super().__init__()
        self.H, self.D, self.E = H, D, E

    def forward(self, x, kp, vp, tables, lens, slots, wq, wk, wo, wgate, w13, w2):
        R = x.shape[0]
        q = _lin(x, wq).reshape(R, self.H, self.D)
        k = _lin(x, wk).reshape(R, 1, self.D)
        kp = ops.kv_write(kp, k, slots)
        vp = ops.kv_write(vp, k, slots)
        ctx = ops.paged_attention(q, kp, vp, tables, lens).reshape(R, self.H * self.D)
        h = x + _lin(ctx, wo)
        scores = _lin(h, wgate)
        wts = torch.sigmoid(scores) * ops.topk_mask(scores, 2)
        moe_out = ops.moe_ffn(h, wts, w13, w2, act="silu", round_f16=True)
        return h + moe_out, kp, vp


def check2_dp_and_dp_attn(tspc_opt, tspc_sched, ots_asm, gpt2_dir, work, summary=None, out_path=None):
    import tspc_backend
    print("\n=== DP, dp_attn, DpRuntime, TspcBackend ===", flush=True)
    d = os.path.join(work, "check2")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(202)
    out = summary.setdefault("check2_dp_and_dp_attn", {}) if summary is not None else {}

    # 2a. Unrolled state_read/state_write + MLA Hkv=1 under dp=2 and (dp=2, cp=2)
    for label, dp, cp in [("dp2_state_unrolled_mla", 2, 1), ("dp2_cp2_state_unrolled_mla", 2, 2)]:
        if label in out:
            continue
        R, H, D, Dm, S, SS, state_w = 4, 2, 16, 32, 384 if cp > 1 else 64, 4, 16
        P = S // BLOCK
        specs = [
            ("x", [R, Dm], "f32", "runtime"),
            ("spool", [SS, state_w], "f32", "state"),
            ("sslots", [R], "i32", "runtime"),
            ("kp", [S, 1, D], "f16", "state"),
            ("vp", [S, 1, D], "f16", "state"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("wq", [H * D, Dm], "f16", "weight"),
            ("wk", [D, Dm], "f16", "weight"),
            ("wo", [Dm, H * D], "f16", "weight"),
        ]
        mod = _UnrolledStateDpStep(R, H, D, state_w)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_s = rng.normal(0, 0.3, (SS, state_w)).astype(np.float32)
        init_k = rng.normal(0, 0.2, (S, 1, D)).astype(np.float16)
        init_w = {
            "spool": init_s, "kp": init_k, "vp": init_k.copy(),
            "wq": rng.normal(0, 0.15, (H * D, Dm)).astype(np.float16),
            "wk": rng.normal(0, 0.15, (D, Dm)).astype(np.float16),
            "wo": rng.normal(0, 0.15, (Dm, H * D)).astype(np.float16),
        }
        x_np = rng.normal(0, 0.4, (R, Dm)).astype(np.float32)
        ss_np = np.array([0, 1, 2, 3], np.int32)
        sl_np = np.array([10, 11, 20 if cp == 1 else 260, 21 if cp == 1 else 261], np.int32)
        tabs = np.tile(np.arange(P, dtype=np.int32)[None, :], (R, 1))
        lens_arr = sl_np + 1
        mod_dp = _UnrolledStateDpStep(R // dp, H, D, state_w)
        with torch.no_grad():
            ref_y = torch.cat([
                mod_dp(
                    torch.tensor(x_np[sl]), torch.tensor(init_s), torch.tensor(ss_np[sl]),
                    torch.tensor(init_k), torch.tensor(init_k.copy()),
                    torch.tensor(tabs[sl]), torch.tensor(lens_arr[sl]), torch.tensor(sl_np[sl]),
                    torch.tensor(init_w["wq"]), torch.tensor(init_w["wk"]), torch.tensor(init_w["wo"]),
                )[0]
                for sl in (slice(i * (R // dp), (i + 1) * (R // dp)) for i in range(dp))
            ], dim=0)
        st = {"x": x_np, "sslots": ss_np, "tables": tabs, "lens": lens_arr, "slots": sl_np}
        part_arg = f"dp={dp} cp={cp} tp=1 stages=1 head-chips=0 machine=ref"
        wdir = os.path.join(d, label)
        l1_outs, info = _run_l1_and_iss_multi_step(
            label, specs, init_w, [st], [lambda r: list(range(int(lens_arr[r])))],
            [[int(x) for x in sl_np]], l0, Dm, tspc_opt, tspc_sched, ots_asm, wdir,
            part_arg, fp32_ref_outputs=[ref_y.numpy()[0]],
        )
        rel_all = _pt_rel_err(l1_outs[0], ref_y.numpy())
        assert rel_all < 0.02, f"{label}: all-row rel_err={rel_all:.5f} >= 0.02"
        info["all_row_rel_err"] = round(rel_all, 6)
        # Verify disjoint per-dp state_back & owner_dp_rank in partitioned IR
        part_ir = run_cmd([tspc_opt, "--tspc-machine=ref", f"--tspc-partition={part_arg}", os.path.join(wdir, "prog.l0.mlir")]).stdout
        assert "owner_dp_rank = 0" in part_ir and "owner_dp_rank = 1" in part_ir, f"{label}: missing owner_dp_rank"
        l1_text = open(os.path.join(wdir, "prog.l1.mlir")).read()
        lineages = step_args.resident_lineages(l1_text)
        dp_ranks = {ln.get("dp_rank") for ln in lineages.values()}
        assert dp_ranks == {0, 1}, f"{label}: expected dp_ranks {{0,1}}, got {dp_ranks}"
        # Test disjoint state mutation: spool updated at slot 0 ONLY on dp=0, slot 2 ONLY on dp=1
        man = json.load(open(os.path.join(wdir, "sys.json")))
        VL = machine.get().vlanes
        res_mut = step_args.residents(specs, init_w, VL, l1_text=l1_text)
        rt = runtime.Runtime(man, res_mut, ots_asm)
        la = step_args.l1_args(step_args.arg_listing(l1_text), st, VL, lambda r: list(range(int(lens_arr[r]))))
        rt.step(la, [int(x) for x in sl_np])
        back = step_args.state_back(specs, rt.pools(), VL, l1_text=l1_text, verify_replicas=True)
        # dp=0 pool mutated at sslots 0,1 and unchanged at sslots 2,3; dp=1 mutated at 2,3 and unchanged at 0,1
        assert np.array_equal(back["spool"][0][2:].view(np.uint8), init_s[2:].view(np.uint8))
        assert np.array_equal(back["spool"][1][:2].view(np.uint8), init_s[:2].view(np.uint8))
        assert not np.array_equal(back["spool"][0][:2].view(np.uint8), init_s[:2].view(np.uint8))
        assert not np.array_equal(back["spool"][1][2:].view(np.uint8), init_s[2:].view(np.uint8))
        unpacked_all = handoff.unpack_from_lpu(man, rt.sys, dp_rank=None, verify_replicas=True)
        assert np.array_equal(unpacked_all["spool"][0].view(np.uint8), back["spool"][0].view(np.uint8))
        assert np.array_equal(unpacked_all["spool"][1].view(np.uint8), back["spool"][1].view(np.uint8))
        handoff.pack_to_lpu(man, {"spool": {0: init_s, 1: init_s}}, rt.sys, dp_rank=None)
        repacked = handoff.unpack_from_lpu(man, rt.sys, dp_rank=None, verify_replicas=True)
        assert np.array_equal(repacked["spool"][0].view(np.uint8), init_s.view(np.uint8))
        assert np.array_equal(repacked["spool"][1].view(np.uint8), init_s.view(np.uint8))
        info["disjoint_dp_pools_verified"] = True
        info["dp_effective_slots"] = dp * S
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} disjoint_slots={dp*S}", flush=True)

    # 2b. Intra-stage template="dp_attn" (dp=2, ep=1 and dp=2, ep=2, tp=2)
    for label, dp, ep, tp in [("dp_attn_dp2_ep1_tp1", 2, 1, 1), ("dp_attn_dp2_ep2_tp2", 2, 2, 2)]:
        if label in out:
            continue
        R, H, D, Dm, E, I, S = 4, 2, 16, 32, 4, 16, 64
        P = S // BLOCK
        specs = [
            ("x", [R, Dm], "f32", "runtime"),
            ("kp", [S, 1, D], "f16", "state"),
            ("vp", [S, 1, D], "f16", "state"),
            ("tables", [R, P], "i32", "runtime"),
            ("lens", [R], "i32", "runtime"),
            ("slots", [R], "i32", "runtime"),
            ("wq", [H * D, Dm], "f16", "weight"),
            ("wk", [D, Dm], "f16", "weight"),
            ("wo", [Dm, H * D], "f16", "weight"),
            ("wgate", [E, Dm], "f16", "weight"),
            ("w13", [E, 2 * I, Dm], "f16", "weight"),
            ("w2", [E, Dm, I], "f16", "weight"),
        ]
        mod = _DpAttnMoeStep(H, D, E)
        l0 = fx.module(mod, specs, fx.dummy_args(specs), name=label)
        init_k = rng.normal(0, 0.2, (S, 1, D)).astype(np.float16)
        init_w = {
            "kp": init_k, "vp": init_k.copy(),
            "wq": rng.normal(0, 0.15, (H * D, Dm)).astype(np.float16),
            "wk": rng.normal(0, 0.15, (D, Dm)).astype(np.float16),
            "wo": rng.normal(0, 0.15, (Dm, H * D)).astype(np.float16),
            "wgate": rng.normal(0, 0.2, (E, Dm)).astype(np.float16),
            "w13": rng.normal(0, 0.15, (E, 2 * I, Dm)).astype(np.float16),
            "w2": rng.normal(0, 0.15, (E, Dm, I)).astype(np.float16),
        }
        x_np = rng.normal(0, 0.4, (R, Dm)).astype(np.float32)
        sl_np = np.array([4, 5, 14, 15], np.int32)
        tabs = np.tile(np.arange(P, dtype=np.int32)[None, :], (R, 1))
        lens_arr = sl_np + 1
        with torch.no_grad():
            ref_y = torch.cat([
                mod(
                    torch.tensor(x_np[sl]), torch.tensor(init_k), torch.tensor(init_k.copy()),
                    torch.tensor(tabs[sl]), torch.tensor(lens_arr[sl]), torch.tensor(sl_np[sl]),
                    torch.tensor(init_w["wq"]), torch.tensor(init_w["wk"]), torch.tensor(init_w["wo"]),
                    torch.tensor(init_w["wgate"]), torch.tensor(init_w["w13"]), torch.tensor(init_w["w2"]),
                )[0]
                for sl in (slice(i * (R // dp), (i + 1) * (R // dp)) for i in range(dp))
            ], dim=0)
        st = {"x": x_np, "tables": tabs, "lens": lens_arr, "slots": sl_np}
        part_arg = f"dp={dp} ep={ep} tp={tp} dp-attn stages=1 head-chips=0 machine=ref"
        l1_outs, info = _run_l1_and_iss_multi_step(
            label, specs, init_w, [st], [lambda r: list(range(int(lens_arr[r])))],
            [[int(x) for x in sl_np]], l0, Dm, tspc_opt, tspc_sched, ots_asm, os.path.join(d, label),
            part_arg, fp32_ref_outputs=[ref_y.numpy()[0]],
        )
        rel_all = _pt_rel_err(l1_outs[0], ref_y.numpy())
        assert rel_all < 0.02, f"{label}: all-row rel_err={rel_all:.5f} >= 0.02"
        info["all_row_rel_err"] = round(rel_all, 6)
        out[label] = info
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS chips={info['chips']} cycles={info['cycles']['209']} rel={info['l1_vs_fp32_rel_err']}", flush=True)

    # 2c. Whole-pipeline DpRuntime (dp_replicas=2) + TspcBackend & TspcTimingBackend (slots=512, cp=2, dp_replicas=2)
    label = "dp_runtime_and_tspc_backend_s512_cp2_dp2"
    if label not in out:
        from types import SimpleNamespace
        bdir = os.path.join(d, "backend_s512_cp2")
        backend = tspc_backend.TspcBackend(
            gpt2_dir, bdir, tspc_opt, tspc_sched, ots_asm,
            slots=512, rows=1, layers=1, cp=2, dp_replicas=2, weight_banks=2,
        )
        tbackend = tspc_backend.TspcTimingBackend(
            gpt2_dir, backend.manifest, slots=512, rows=1, layers=1, cp=2, dp_replicas=2,
        )
        b_info = backend.info()
        t_info = tbackend.info()
        assert b_info == t_info, "TspcBackend.info != TspcTimingBackend.info"
        assert b_info.tiers["device"].capacity_blocks == (2 * 512) // 16
        assert b_info.shapes.max_context == 512
        # Build contract StepPlan with seq 0 in replica 0 (blocks 0..17 -> slot 260) and seq 1 in replica 1 (blocks 32..50 -> slot 512+270)
        p0, p1 = 260, 270
        pages = 512 // 16
        plan = SimpleNamespace(
            requests=(0, 1), num_seqs=2,
            cu_seqlens_q=np.array([0, 1, 2], np.int32).tobytes(),
            input_ids=np.array([42, 99], np.int32).tobytes(),
            positions=np.array([p0, p1], np.int64).tobytes(),
            slot_mapping=np.array([p0, pages * 16 + p1], np.int64).tobytes(),
            block_table=np.concatenate([
                np.arange(pages, dtype=np.int32),
                np.arange(pages, 2 * pages, dtype=np.int32),
            ]).tobytes(),
            width=pages,
            state_ops=np.zeros((2, 2), np.int32).tobytes(),
            sslots=np.zeros((2,), np.int32).tobytes(),
            saves=np.full((2,), -1, np.int32).tobytes(),
            logits_rows=np.array([0, 1], np.int64).tobytes(),
        )
        backend.reset()
        done = backend.step(plan)
        assert backend.timing_mismatch == 0 and backend.runs == 2
        assert done.cycles == 2 * backend.run_cycles
        # Verify replica 0 mutated slot p0 and NOT p1, while replica 1 mutated p1 and NOT p0
        g0 = backend.dump_gpu_states(dp_rank=0)
        g1 = backend.dump_gpu_states(dp_rank=1)
        assert np.any(g0["l0_kpool"][p0] != 0) and not np.any(g0["l0_kpool"][p1] != 0)
        assert np.any(g1["l0_kpool"][p1] != 0) and not np.any(g1["l0_kpool"][p0] != 0)
        backend.close()
        out[label] = {
            "chips": b_info.backend,
            "blocks": b_info.tiers["device"].capacity_blocks,
            "max_context": b_info.shapes.max_context,
            "run_cycles": backend.run_cycles,
            "step_cycles": int(done.cycles),
            "timing_mismatch": backend.timing_mismatch,
        }
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS {out[label]}", flush=True)
    return out


# -------------------------------------------------------------------------------------- Handoff & Prefill CP
class _PrefillBlockStep(torch.nn.Module):
    """Unified block for static OpenTSP prefill_cp (R=R_prefill) and decode (R=1) sharing the exact same kpool/vpool."""
    def __init__(self, R, H, Hkv, D, Dm, ff):
        super().__init__()
        self.R, self.H, self.Hkv, self.D, self.Dm, self.ff = R, H, Hkv, D, Dm, ff

    def forward(self, x, kp, vp, tables, lens, slots, wq, wk, wv, wo, w1, w2):
        q = _lin(x, wq).reshape(self.R, self.H, self.D)
        k = _lin(x, wk).reshape(self.R, self.Hkv, self.D)
        v = _lin(x, wv).reshape(self.R, self.Hkv, self.D)
        kp = ops.kv_write(kp, k, slots)
        vp = ops.kv_write(vp, v, slots)
        ctx = ops.paged_attention(q, kp, vp, tables, lens).reshape(self.R, self.H * self.D)
        h = x + _lin(ctx, wo)
        y = h + _lin(torch.relu(_lin(h, w1)), w2)
        return y, kp, vp


def check3_handoff_and_prefill_cp(tspc_opt, tspc_sched, ots_asm, gpt2_dir, work, summary=None, out_path=None):
    print("\n=== GPU<->OpenTSP handoff.py & Ring Pass-KV prefill_cp -> cp decode ===", flush=True)
    d = os.path.join(work, "check3")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(303)
    out = summary.setdefault("check3_handoff_and_prefill_cp", {}) if summary is not None else {}

    # 3a. state_layout v1 + pack_to_lpu/unpack_from_lpu bit-exact roundtrip (kv_pool across cp=2,tp=2 + spool) & decode continuation
    label = "gpu_lpu_handoff_s512_cp2_tp2"
    if label not in out:
        cfg = from_hf(gpt2_dir)
        cfg = type(cfg)(**{**cfg.__dict__, "layers": 1})
        slots, R = 512, 1
        pages = slots // BLOCK
        specs = transformer.arg_specs(cfg, R, pages, slots)
        l0 = fx.module(transformer.Step(cfg, R, pages, slots), specs, fx.dummy_args(specs), name="gpt2_1l")
        wdir = os.path.join(d, label)
        os.makedirs(wdir, exist_ok=True)
        layout_path = os.path.join(wdir, "layout.json")
        l1_text = run_cmd([
            tspc_opt, "--tspc-machine=ref",
            "--tspc-partition=cp=2 tp=2 stages=1 head-chips=0 machine=ref",
            "--tspc-lower-general=machine=ref canonical-tp=1", "--mlir-print-op-generic", "-",
        ], stdin_text=l0).stdout
        l1_path = os.path.join(wdir, "prog.l1.mlir")
        man_path = os.path.join(wdir, "sys.json")
        open(l1_path, "w").write(l1_text)
        run_cmd([
            tspc_sched, "--system", l1_path, "-o", os.path.join(wdir, "sys"),
            "--manifest", man_path, "--ots-asm", ots_asm, "--machine=ref", "--emit-layout", layout_path,
        ])
        man = json.load(open(man_path))
        ly_emit = handoff.load_layout(layout_path)
        ly_man = handoff.load_layout(man)
        assert ly_emit == ly_man, "manifest state_layout != --emit-layout"

        # GPU-prefilled KV pools spanning slots 0..330 (> VL, hitting both cp=0 [0..256) and cp=1 [256..512))
        from opentsp_models import weights
        raw_w, _ = weights.residents(gpt2_dir, cfg, slots)
        VL = machine.get().vlanes
        gpu_kp = np.zeros((slots, cfg.kv_heads, cfg.head_dim), np.float16)
        gpu_vp = np.zeros((slots, cfg.kv_heads, cfg.head_dim), np.float16)
        prefill_n = 330
        gpu_kp[:prefill_n] = rng.normal(0, 0.2, (prefill_n, cfg.kv_heads, cfg.head_dim)).astype(np.float16)
        gpu_vp[:prefill_n] = rng.normal(0, 0.2, (prefill_n, cfg.kv_heads, cfg.head_dim)).astype(np.float16)
        # Pack weight residents via normal residents, zero init pools, then handoff pack_to_lpu into live sys!
        res_empty = step_args.residents(specs, {**raw_w, "l0_kpool": np.zeros_like(gpu_kp), "l0_vpool": np.zeros_like(gpu_vp)}, VL, l1_text=l1_text)
        rt_ho = runtime.Runtime(man, res_empty, ots_asm, **system_options("209"))
        handoff.pack_to_lpu(ly_emit, {"l0_kpool": gpu_kp, "l0_vpool": gpu_vp}, rt_ho.sys)
        rt_unpacked = handoff.unpack_from_lpu(ly_emit, rt_ho.sys, verify_replicas=True)
        assert np.array_equal(rt_unpacked["l0_kpool"].view(np.uint8), gpu_kp.view(np.uint8)), "handoff kpool roundtrip mismatch"
        assert np.array_equal(rt_unpacked["l0_vpool"].view(np.uint8), gpu_vp.view(np.uint8)), "handoff vpool roundtrip mismatch"

        # Now continue decoding on OpenTSP from slot=330..332 via ISS and compare against residents-seeded L1 interp
        res_direct = step_args.residents(specs, {**raw_w, "l0_kpool": gpu_kp.copy(), "l0_vpool": gpu_vp.copy()}, VL, l1_text=l1_text)
        desc = step_args.arg_listing(l1_text)
        step_x = rng.normal(0, 0.3, (R, cfg.hidden)).astype(np.float32)
        tabs = np.arange(pages, dtype=np.int32)[None, :]
        st = {"x": step_x, "tables": tabs, "lens": np.array([prefill_n + 1], np.int32), "slots": np.array([prefill_n], np.int32)}
        la = step_args.l1_args(desc, st, VL, lambda _r: list(range(prefill_n + 1)))
        want = step_args.logits_of(tile_interp.run(l1_text, res_direct, la), R, cfg.vocab, VL)
        got, _ = rt_ho.step(la, [prefill_n])
        got_logits = step_args.logits_of(got, R, cfg.vocab, VL)
        assert np.array_equal(got_logits.view(np.uint32), want.view(np.uint32)), "handoff OpenTSP decode continuation != L1 interp"
        out[label] = {
            "roundtrip_bit_exact": True,
            "decode_continuation_bit_exact": True,
            "prefill_slots": prefill_n,
            "chips": int(man["chips"]),
        }
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS bit-exact handoff + ISS continuation at slot {prefill_n}", flush=True)

    # 3b. OpenTSP-native Ring Pass-KV prefill_cp (cp=2,4) writing the same cp KV pools bit-exactly -> cp decode continuation
    for label, S, cp, R_pre in [
        ("prefill_cp2_to_decode", 512, 2, 8),
        ("prefill_cp4_to_decode", 512, 4, 8),
    ]:
        if label in out:
            continue
        H, Hkv, D, Dm, ff = 4, 2, 16, 32, 64
        P = S // BLOCK
        wq = rng.normal(0, 0.15, (H * D, Dm)).astype(np.float16)
        wk = rng.normal(0, 0.15, (Hkv * D, Dm)).astype(np.float16)
        wv = rng.normal(0, 0.15, (Hkv * D, Dm)).astype(np.float16)
        wo = rng.normal(0, 0.15, (Dm, H * D)).astype(np.float16)
        w1 = rng.normal(0, 0.15, (ff, Dm)).astype(np.float16)
        w2 = rng.normal(0, 0.15, (Dm, ff)).astype(np.float16)

        specs_pre = [
            ("x", [R_pre, Dm], "f32", "runtime"),
            ("kp", [S, Hkv, D], "f16", "state"),
            ("vp", [S, Hkv, D], "f16", "state"),
            ("tables", [R_pre, P], "i32", "runtime"),
            ("lens", [R_pre], "i32", "runtime"),
            ("slots", [R_pre], "i32", "runtime"),
            ("wq", [H * D, Dm], "f16", "weight"),
            ("wk", [Hkv * D, Dm], "f16", "weight"),
            ("wv", [Hkv * D, Dm], "f16", "weight"),
            ("wo", [Dm, H * D], "f16", "weight"),
            ("w1", [ff, Dm], "f16", "weight"),
            ("w2", [Dm, ff], "f16", "weight"),
        ]
        mod_pre = _PrefillBlockStep(R_pre, H, Hkv, D, Dm, ff)
        l0_pre = fx.module(mod_pre, specs_pre, fx.dummy_args(specs_pre), name=f"{label}_pre")
        init_k = np.zeros((S, Hkv, D), np.float16)
        init_v = np.zeros((S, Hkv, D), np.float16)
        base_w = {"kp": init_k, "vp": init_v, "wq": wq, "wk": wk, "wv": wv, "wo": wo, "w1": w1, "w2": w2}
        x_pre = rng.normal(0, 0.4, (R_pre, Dm)).astype(np.float32)
        # Assign slots so every CP rank c writes into its own shard [c * s_loc, (c + 1) * s_loc).
        s_loc = S // cp
        r_loc = R_pre // cp
        slots_pre = np.array([c * s_loc + 10 + rl for c in range(cp) for rl in range(r_loc)], dtype=np.int32)
        # In PyTorch reference, use slots [0..R_pre-1] or contiguous prefix by mapping physical slots cleanly:
        tabs_pre = np.tile(np.arange(P, dtype=np.int32)[None, :], (R_pre, 1))
        lens_pre = np.arange(1, R_pre + 1, dtype=np.int32)
        # Causal attention over the prompt itself matches OpenTSP Ring Pass-KV
        with torch.no_grad():
            pt_k = torch.zeros((BLOCK, Hkv, D), dtype=torch.float16)
            pt_v = torch.zeros((BLOCK, Hkv, D), dtype=torch.float16)
            ref_y_pre, ref_kp_pre, ref_vp_pre = mod_pre(
                torch.tensor(x_pre), pt_k, pt_v,
                torch.tensor(tabs_pre[:, :1]), torch.tensor(lens_pre),
                torch.arange(R_pre, dtype=torch.int32),
                torch.tensor(wq), torch.tensor(wk), torch.tensor(wv),
                torch.tensor(wo), torch.tensor(w1), torch.tensor(w2),
            )

        st_pre = {"x": x_pre, "tables": tabs_pre, "lens": lens_pre, "slots": slots_pre}
        l1_pre, back_pools, man_pre, pre_info = _run_prefill_l1_and_iss(
            f"{label}_pre", specs_pre, base_w, st_pre,
            lambda r: list(range(r + 1)), [int(s) for s in slots_pre],
            l0_pre, Dm, tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"{label}_pre"),
            f"cp={cp} tp=1 prefill-cp stages=1 head-chips=0 machine=ref", ref_y_pre.numpy(),
        )
        # Check K/V caches written by prefill_cp across cp shards match PyTorch at slots_pre
        assert np.allclose(back_pools["kp"][slots_pre].astype(np.float32), ref_kp_pre[:R_pre].numpy().astype(np.float32), atol=1e-2)
        assert np.allclose(back_pools["vp"][slots_pre].astype(np.float32), ref_vp_pre[:R_pre].numpy().astype(np.float32), atol=1e-2)

        # Now compile decode R=1 with cp=cp and handoff prefill's exact back_pools into decode Runtime!
        R_dec = 1
        specs_dec = [("x", [R_dec, Dm], "f32", "runtime"), *specs_pre[1:3],
                     ("tables", [R_dec, P], "i32", "runtime"), ("lens", [R_dec], "i32", "runtime"),
                     ("slots", [R_dec], "i32", "runtime"), *specs_pre[6:]]
        mod_dec = _PrefillBlockStep(R_dec, H, Hkv, D, Dm, ff)
        l0_dec = fx.module(mod_dec, specs_dec, fx.dummy_args(specs_dec), name=f"{label}_dec")
        dec_slot = (cp - 1) * s_loc + 10 + r_loc
        x_dec = rng.normal(0, 0.4, (R_dec, Dm)).astype(np.float32)
        vis_dec = list(slots_pre) + [dec_slot]
        # PyTorch reference for decode reading exact prefill K/V + writing dec_slot:
        with torch.no_grad():
            pt_kp_full = torch.tensor(back_pools["kp"].copy())
            pt_vp_full = torch.tensor(back_pools["vp"].copy())
            # Build block-contiguous view in PyTorch at [0..R_pre] for ref decode
            pt_kp_ref = torch.zeros((R_pre + 16, Hkv, D), dtype=torch.float16)
            pt_vp_ref = torch.zeros((R_pre + 16, Hkv, D), dtype=torch.float16)
            pt_kp_ref[:R_pre] = pt_kp_full[slots_pre]
            pt_vp_ref[:R_pre] = pt_vp_full[slots_pre]
            ref_y_dec, _, _ = mod_dec(
                torch.tensor(x_dec), pt_kp_ref, pt_vp_ref,
                torch.zeros((1, 1), dtype=torch.int32), torch.tensor([R_pre + 1], dtype=torch.int32),
                torch.tensor([R_pre], dtype=torch.int32),
                torch.tensor(wq), torch.tensor(wk), torch.tensor(wv),
                torch.tensor(wo), torch.tensor(w1), torch.tensor(w2),
            )
        st_dec = {"x": x_dec, "tables": np.arange(P, dtype=np.int32)[None, :],
                  "lens": np.array([len(vis_dec)], np.int32), "slots": np.array([dec_slot], np.int32)}
        _, dec_info = _run_l1_and_iss_multi_step(
            f"{label}_dec", specs_dec,
            {**base_w, "kp": back_pools["kp"].copy(), "vp": back_pools["vp"].copy()},
            [st_dec], [lambda _r: vis_dec], [[dec_slot]],
            l0_dec, Dm, tspc_opt, tspc_sched, ots_asm, os.path.join(d, f"{label}_dec"),
            f"cp={cp} tp=1 stages=1 head-chips=0 machine=ref", fp32_ref_outputs=[ref_y_dec.numpy()[0]],
        )
        out[label] = {"prefill": pre_info, "decode": dec_info, "shared_slots": [int(slots_pre[0]), int(dec_slot)]}
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS prefill_cyc={pre_info['cycles']['209']} dec_cyc={dec_info['cycles']['209']} rel={dec_info['l1_vs_fp32_rel_err']}", flush=True)
    return out


# -------------------------------------------------------------------------------------- Search & Capacity
def check4_search_and_capacity(tspc_opt, tspc_sched, ots_asm, gpt2_dir, work, summary=None, out_path=None):
    import tspc_backend
    print("\n=== Search & Reported Capacity (slots x context) Verified on ISS ===", flush=True)
    d = os.path.join(work, "check4")
    os.makedirs(d, exist_ok=True)
    out = summary.setdefault("check4_search_and_capacity", {}) if summary is not None else {}

    label = "tspc_plan_ctx512_auto_cp"
    if label not in out:
        plan_path = os.path.join(d, "plan_512.json")
        res_p = run_cmd([
            sys.executable, os.path.join(TOOLS, "tspc_plan.py"),
            "--model", gpt2_dir, "--layers", "1",
            "--slots", "512", "--context", "512", "--chips", "8",
            "--parallel", "cp", "--explain", "--plan", plan_path,
            "--cache-dir", os.path.join(work, "cost_cache"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched,
        ])
        plan_obj = json.load(open(plan_path))
        cap = plan_obj.get("capacity", {})
        assert cap.get("cp", 1) >= 2 and cap.get("context") == 512 and cap.get("slots") >= 512, f"unexpected capacity: {cap}"
        assert "slots_x_context" in cap and "capacity=" in res_p.stdout
        # Verify planned configuration actually executes via TspcBackend at context=512!
        bdir = os.path.join(d, "planned_backend")
        backend = tspc_backend.TspcBackend(
            gpt2_dir, bdir, tspc_opt, tspc_sched, ots_asm,
            slots=512, rows=1, layers=1, plan=plan_obj,
        )
        assert backend.info().shapes.max_context == cap["context"]
        backend.close()
        out[label] = {"capacity": cap, "explain_head": res_p.stdout.splitlines()[:4]}
        _checkpoint(out_path, summary)
        print(f"  [{label}] PASS capacity={cap}", flush=True)
    return out


# -------------------------------------------------------------------------------------- Purity & Regressions
def _require_executor_script(name):
    exec_dir = os.environ.get("OPENTSP_EXECUTOR_DIR", "")
    path = os.path.join(exec_dir, name) if exec_dir else ""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing external executor script {name}: set OPENTSP_EXECUTOR_DIR")
    return path


def check5_purity_and_regressions(tspc_opt, tspc_sched, asm, baseline_sched,
                                  qwen4_dir, dsv41_dir, kimi_dir, gpt2, qwen35_4b, qwen3_8b,
                                  work, summary=None, out_path=None, resume=False):
    print("\n=== Purity, py_compile & Full Placement/Collective/MoE Regressions ===", flush=True)
    d = os.path.join(work, "check5")
    os.makedirs(d, exist_ok=True)
    cost_cache_dir = os.path.join(work, "cost_cache")
    out = summary.setdefault("check5_regressions", {}) if summary is not None else {}

    # Purity check (zero model names under compiler/)
    comp_dir = os.path.join(COMP_ROOT, "compiler")
    gp = subprocess.run(
        ["grep", "-rnE", "--exclude-dir=build", "qwen|kimi|deepseek|gpt2|llama|mistral|deltanet|kda|mla", comp_dir],
        capture_output=True, text=True,
    )
    assert gp.returncode == 1 and not gp.stdout.strip(), f"Purity violation in compiler/:\n{gp.stdout}"
    out["compiler_purity"] = {"status": "PASS", "matches": 0}

    import pathlib
    py_files = [str(p) for p in pathlib.Path(COMP_ROOT).rglob("*.py")
                if "third_party" not in p.parts and "build" not in p.parts and "__pycache__" not in p.parts]
    run_cmd([sys.executable, "-m", "py_compile", *py_files])
    run_cmd([sys.executable, "-m", "py_compile",
             os.path.join(COMP_ROOT, "tspc", "handoff.py"),
             os.path.join(HERE, "context_dp_check.py")])
    out["py_check"] = {"status": "PASS"}

    suites = [
        ("selftest_links", [tspc_sched, "--selftest-links"], None, None),
        ("test_contract", [sys.executable, _require_executor_script("test_contract.py")], None, None),
        ("plan_ir_check", [
            sys.executable, os.path.join(HERE, "plan_ir_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched, "--gpt2", gpt2,
            "--work", os.path.join(d, "plan_ir_w"), "--out", os.path.join(d, "plan_ir.json"),
        ], os.path.join(d, "plan_ir.json"), os.path.join(d, "plan_ir_w")),
        ("collective_plan_check", [
            sys.executable, os.path.join(HERE, "collective_plan_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched,
            "--work", os.path.join(d, "collective_plan_w"), "--out", os.path.join(d, "collective_plan.json"),
        ], os.path.join(d, "collective_plan.json"), os.path.join(d, "collective_plan_w")),
        ("tensor_parallel_check", [
            sys.executable, os.path.join(HERE, "tensor_parallel_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched, "--gpt2", gpt2, "--qwen35-4b", qwen35_4b,
            "--work", os.path.join(d, "tensor_parallel_w"), "--out", os.path.join(d, "tensor_parallel.json"),
        ], os.path.join(d, "tensor_parallel.json"), os.path.join(d, "tensor_parallel_w")),
        ("search_engine_check", [
            sys.executable, os.path.join(HERE, "search_engine_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched, "--gpt2", gpt2, "--qwen35-4b", qwen35_4b,
            "--qwen3-8b", qwen3_8b, "--cache-dir", cost_cache_dir,
            "--work", os.path.join(d, "search_engine_w"), "--out", os.path.join(d, "search_engine.json"), "--checks", "1,2,3",
        ], os.path.join(d, "search_engine.json"), os.path.join(d, "search_engine_w")),
        ("moe_lowering_check", [
            sys.executable, os.path.join(HERE, "moe_lowering_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched, "--qwen4-dir", qwen4_dir,
            "--dsv41-dir", dsv41_dir, "--kimi-dir", kimi_dir, "--gpt2", gpt2,
            "--qwen35-4b", qwen35_4b, "--qwen3-8b", qwen3_8b,
            "--work", os.path.join(d, "moe_lowering_w"), "--out", os.path.join(d, "moe_lowering.json"), "--checks", "1,2",
        ], os.path.join(d, "moe_lowering.json"), os.path.join(d, "moe_lowering_w")),
        ("moe_placement_check", [
            sys.executable, os.path.join(HERE, "moe_placement_check.py"),
            "--tspc-opt", tspc_opt, "--tspc-sched", tspc_sched, "--asm", asm,
            "--baseline-sched", baseline_sched, "--qwen4-dir", qwen4_dir,
            "--dsv41-dir", dsv41_dir, "--kimi-dir", kimi_dir, "--gpt2", gpt2,
            "--qwen35-4b", qwen35_4b, "--qwen3-8b", qwen3_8b,
            "--work", os.path.join(d, "moe_placement_w"), "--out", os.path.join(d, "moe_placement.json"), "--checks", "1,2,3",
        ], os.path.join(d, "moe_placement.json"), os.path.join(d, "moe_placement_w")),
    ]
    for name, cmd, json_path, suite_work in suites:
        if resume and out.get(name, {}).get("status") == "PASS":
            print(f"  [resume] skip {name}", flush=True)
            continue
        t0 = time.time()
        run_cmd(cmd)
        el = round(time.time() - t0, 2)
        rec = {"status": "PASS", "elapsed_s": el}
        if json_path and os.path.isfile(json_path):
            rec["out_json"] = json_path
        out[name] = rec
        if suite_work:
            shutil.rmtree(suite_work, ignore_errors=True)
        _checkpoint(out_path, summary)
        print(f"  [regress] {name}: PASS ({el}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--tspc-sched", required=True)
    ap.add_argument("--asm", required=True)
    ap.add_argument("--baseline-sched", required=True)
    ap.add_argument("--qwen4-dir", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.8-Flash-Next"))
    ap.add_argument("--dsv41-dir", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "DeepSeek-V4.1-Flash-1017"))
    ap.add_argument("--kimi-dir", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Kimi-K3"))
    ap.add_argument("--gpt2", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "gpt2"))
    ap.add_argument("--qwen35-4b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3.5-4B"))
    ap.add_argument("--qwen3-8b", default=os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "Qwen3-8B"))
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "context_dp"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "context_dp", "summary.json"))
    ap.add_argument("--checks", default="1,2,3,4,5")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    tmp_dir = os.path.join(a.work, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    os.environ["TMPDIR"] = tmp_dir
    tempfile.tempdir = tmp_dir

    want = {x.strip() for x in a.checks.split(",") if x.strip()}
    t0 = time.time()
    summary = json.load(open(a.out)) if (a.resume and os.path.isfile(a.out)) else {}

    if "1" in want:
        summary["check1_context_parallelism"] = check1_context_parallelism(
            a.tspc_opt, a.tspc_sched, a.asm, a.work, summary=summary if a.resume else None, out_path=a.out if a.resume else None,
        )
        _save_summary(a.out, summary)
    if "2" in want:
        summary["check2_dp_and_dp_attn"] = check2_dp_and_dp_attn(
            a.tspc_opt, a.tspc_sched, a.asm, a.gpt2, a.work, summary=summary if a.resume else None, out_path=a.out if a.resume else None,
        )
        _save_summary(a.out, summary)
    if "3" in want:
        summary["check3_handoff_and_prefill_cp"] = check3_handoff_and_prefill_cp(
            a.tspc_opt, a.tspc_sched, a.asm, a.gpt2, a.work, summary=summary if a.resume else None, out_path=a.out if a.resume else None,
        )
        _save_summary(a.out, summary)
    if "4" in want:
        summary["check4_search_and_capacity"] = check4_search_and_capacity(
            a.tspc_opt, a.tspc_sched, a.asm, a.gpt2, a.work, summary=summary if a.resume else None, out_path=a.out if a.resume else None,
        )
        _save_summary(a.out, summary)
    if "5" in want:
        summary["check5_regressions"] = check5_purity_and_regressions(
            a.tspc_opt, a.tspc_sched, a.asm, a.baseline_sched,
            a.qwen4_dir, a.dsv41_dir, a.kimi_dir, a.gpt2, a.qwen35_4b, a.qwen3_8b,
            a.work, summary=summary if a.resume else None, out_path=a.out if a.resume else None, resume=a.resume,
        )
        _save_summary(a.out, summary)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    summary["peak_rss_mb"] = _peak_rss_mb()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    _save_summary(a.out, summary)
    print("\n=== CONTEXT & DP SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
