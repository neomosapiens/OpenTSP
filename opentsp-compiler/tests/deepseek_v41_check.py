"""Verification suite for `opentsp_models.deepseek_v41` against DeepSeek's official `inference/model.py`
wrapped in `dsv41_anchor.anchor_mode(..., dsv41_anchor.EXACT)`, plus L0/L1/ISS compilation & execution.

Part 1 (fp32 vs `inference/model.py`):
  - Tiny 5-layer config matching `ModelArgs` defaults:
    `compress_ratios=(0, 2, 2, 1, 1)`, `kv_source_layers=(1, 3)`, `index_source_layers=(1, 3)`,
    `candidate_source_layer=3`, `candidate_topk_blocks=2`, `candidate_block_size=4`, `engram_layer_ids=(4,)`.
  - Runs 10 steps (`R=1`, token-by-token AND 4-token prompt + 6 decode check) comparing `Step(..., f16=False)`
    logits vs `inference/model.py` under `anchor_mode(..., EXACT)`. Asserts `max_diff < 1e-4` and `10/10` greedy agree.
  - Also verifies `Spec.from_config` (including full 40L config if available) and `layer_ids` slices with
    `include_head=False`.

Part 2 (L0/L1/ISS via `--tspc-opt` + `--tspc-sched --system`):
  - Exports `Step(..., f16=True)` via `tspc.fx` -> `--tspc-partition=tp=<tp>` -> `--tspc-lower-general` ->
    `tspc-sched --system`.
  - Checks L1 (`tile_interp`) vs fp32 reference (`rel_err < 0.02`, greedy agree), and checks ISS
    (`tspc.runtime.Runtime`) bit-exactness across `link_latency=209`, `link_latency=228`, and `link_jitter_seed=7`.

Usage:
  python3 tests/deepseek_v41_check.py [--tokens 10] [--check-slices]
  python3 tests/deepseek_v41_check.py --tspc-opt ... --tspc-sched ... --asm ... [--tp 1]
"""
import tempfile
import argparse
import copy
import json
import os
import subprocess
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from tspc import fx  # noqa: E402
from opentsp_models import deepseek_v41 as D  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


class _TinyBackendTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return f"tok_{int(ids[0])}"

    def id_to_token(self, tid: int) -> str:
        return f"tok_{int(tid)}"


class _TinyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.backend_tokenizer = _TinyBackendTokenizer(vocab_size)

    def __len__(self) -> int:
        return self.vocab_size


def load_reference_modules():
    model_dir = os.environ.get("DSV41_MODEL_DIR") or os.path.join(os.environ.get("OPENTSP_MODELS_DIR", "OPENTSP_MODELS_DIR_UNSET"), "DeepSeek-V4.1-Flash-1017")
    inf_dir = os.path.join(model_dir, "inference")
    if not os.path.isfile(os.path.join(inf_dir, "model.py")):
        raise FileNotFoundError(
            f"DeepSeek-V4.1 reference not found at {inf_dir!r}; set DSV41_MODEL_DIR to the model directory"
        )
    if inf_dir not in sys.path:
        sys.path.insert(0, inf_dir)
    if "kernel" not in sys.modules:
        try:
            __import__("kernel")
        except ImportError:
            # Fallback when running anchor_mode on a host without tilelang/CUDA
            stub = types.ModuleType("kernel")
            for fn in ("act_quant", "fp4_act_quant", "fp4_gemm", "fp8_gemm", "hc_split_sinkhorn", "sparse_attn"):
                setattr(stub, fn, lambda *a, **kw: None)
            sys.modules["kernel"] = stub
    import model as ref_mod  # noqa: E402
    import dsv41_anchor as anchor_mod  # noqa: E402
    return model_dir, ref_mod, anchor_mod


def tiny_model_args(ref_mod):
    return ref_mod.ModelArgs(
        max_batch_size=1,
        max_seq_len=64,
        temperature=0.0,
        dtype="bf16",
        expert_dtype=None,
        vocab_size=256,
        dim=64,
        moe_inter_dim=16,
        n_layers=5,
        n_mtp_layers=0,
        n_heads=8,
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        score_func="sqrtsoftplus",
        gate_temp=1.0,
        norm_topk_prob=True,
        route_scale=1.5,
        swiglu_limit=10.0,
        q_lora_rank=16,
        head_dim=16,
        rope_head_dim=8,
        norm_eps=1e-20,
        o_groups=4,
        o_lora_rank=8,
        window_size=16,
        compress_ratios=(0, 2, 2, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3),
        compress_rope_theta=40000.0,
        original_seq_len=0,
        rope_theta=10000.0,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer=3,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=(4,),
        engram_num_embeddings=(192,),
        engram_max_ngram_size=2,
        engram_vocab_size=32,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_pad_id=2,
        engram_compressed_vocab_size=256,
        vision_n_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=(),
    )


def init_tiny_ref_model(ref_mod, anchor_mod):
    torch.manual_seed(0)
    args = tiny_model_args(ref_mod)
    tok = _TinyTokenizer(args.vocab_size)
    with torch.device("cpu"):
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            ref_model = ref_mod.Transformer(args, tokenizer=tok).eval()
        finally:
            torch.set_default_dtype(prev)
    anchor_mod.to_anchor(ref_model)
    with torch.no_grad():
        for name, p in ref_model.named_parameters():
            if p.dtype == torch.float8_e4m3fn:
                p.copy_((torch.randn(p.shape, dtype=torch.float32) * 0.25).clamp(-448, 448).to(torch.float8_e4m3fn))
            elif p.dtype == torch.float8_e8m0fnu:
                p.copy_(torch.full(p.shape, 0.25, dtype=torch.float32).to(torch.float8_e8m0fnu))
            elif "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "hc_" in name and name.endswith("_scale"):
                p.fill_(0.5)
            elif "hc_" in name and name.endswith("_base"):
                p.normal_(0.0, 0.2)
            elif "hc_" in name and name.endswith("_fn"):
                p.normal_(0.0, 0.05)
                p.copy_(p.half().float())
            elif "gate.bias" in name:
                p.normal_(0.0, 0.2)
            elif "attn_sink" in name:
                p.normal_(0.0, 0.2)
            elif "q_weight" in name or "k_weight" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.12)
                if p.dim() == 2:
                    p.copy_(p.half().float())
    return args, ref_model


def make_spec_from_args(args, layer_ids=None, include_engram=True) -> D.Spec:
    cfg = {k: getattr(args, k) for k in args.__dataclass_fields__}
    return D.Spec.from_config(cfg, layer_ids=layer_ids, include_engram=include_engram)


def run_part1_fp32_check(ref_mod, anchor_mod, ref_model, args, n_tokens: int, S: int, SS: int):
    s = make_spec_from_args(args)
    W_f32 = {k: torch.from_numpy(v) for k, v in D.weights_from_ref_model(ref_model, s, dtype=np.float32).items()}

    torch.manual_seed(42)
    toks = torch.randint(0, args.vocab_size, (1, n_tokens))

    # 1a. Token-by-token reference under anchor_mode(..., EXACT)
    ref_tb = copy.deepcopy(ref_model)
    ref_logits_seq = []
    with torch.no_grad(), anchor_mod.anchor_mode(ref_mod, anchor_mod.EXACT):
        for p in range(n_tokens):
            _, lg, _ = ref_tb(toks[:, p:p + 1], start_pos=p)
            ref_logits_seq.append(lg[0].float().cpu())
    ref_logits_seq = torch.stack(ref_logits_seq, dim=0)

    # 1b. 4-token prompt prefill + decode reference (verifies prompt+decode causal equivalence on steps 3..n_tokens-1)
    prompt_len = min(4, n_tokens)
    ref_pd = copy.deepcopy(ref_model)
    ref_logits_pd = {}
    with torch.no_grad(), anchor_mod.anchor_mode(ref_mod, anchor_mod.EXACT):
        _, lg_p, _ = ref_pd(toks[:, :prompt_len], start_pos=0)
        ref_logits_pd[prompt_len - 1] = lg_p[0].float().cpu()
        for p in range(prompt_len, n_tokens):
            _, lg_d, _ = ref_pd(toks[:, p:p + 1], start_pos=p)
            ref_logits_pd[p] = lg_d[0].float().cpu()

    # 1c. Step(..., f16=False)
    R, P = 1, 2
    specs = D.arg_specs(s, R, P, S, SS, include_head=True)
    step = D.Step(s, R, P, S, SS, f16=False, include_head=True)
    state = {
        n: torch.zeros(sh, dtype=torch.float32)
        for n, sh, _dt, role in specs
        if role == "state"
    }
    state_names = [n for n, _, _, role in specs if role == "state"]

    swa_freqs = D.precompute_freqs_cis(s.rope_head_dim, n_tokens + 2, 0, s.rope_theta, s.rope_factor, s.beta_fast, s.beta_slow)
    mla_freqs = D.precompute_freqs_cis(s.rope_head_dim, n_tokens + 2, s.original_seq_len, s.compress_rope_theta, s.rope_factor, s.beta_fast, s.beta_slow)

    diffs, pd_diffs = [], []
    agree = 0
    step_logits = []
    for p in range(n_tokens):
        rt = D.host_inputs(
            s, p, S, token_id=int(toks[0, p]), ref_model=ref_model,
            swa_freqs=swa_freqs, mla_freqs=mla_freqs, sslot=0,
        )
        call_args = [rt[n] if role == "runtime" else state[n] if role == "state" else W_f32[n]
                     for n, _sh, _dt, role in specs]
        with torch.no_grad():
            outs = step(*call_args)
        for sn, sv in zip(state_names, outs[1:]):
            state[sn] = sv
        lg = outs[0][0]
        step_logits.append(lg)
        diffs.append(float((lg - ref_logits_seq[p]).abs().max()))
        agree += int(lg.argmax()) == int(ref_logits_seq[p].argmax())
        if p in ref_logits_pd:
            pd_diffs.append(float((lg - ref_logits_pd[p]).abs().max()))

    max_diff = max(diffs)
    max_pd_diff = max(pd_diffs) if pd_diffs else 0.0
    assert max_diff < 1e-4, f"Part 1 max_diff={max_diff} >= 1e-4 (per_step={diffs})"
    assert max_pd_diff < 1e-4, f"Part 1 prompt+decode max_diff={max_pd_diff} >= 1e-4 (pd_diffs={pd_diffs})"
    assert agree == n_tokens, f"Part 1 greedy agree {agree}/{n_tokens}"

    return {
        "tokens": n_tokens,
        "max_diff": max_diff,
        "prompt_decode_max_diff": max_pd_diff,
        "per_step_max_diff": [round(d, 7) for d in diffs],
        "greedy_agree": agree,
        "toks": toks,
        "ref_logits": ref_logits_seq,
        "swa_freqs": swa_freqs,
        "mla_freqs": mla_freqs,
    }


def run_slice_checks(model_dir: str, args, ref_model, S: int, SS: int):
    results = {}
    # Check Spec.from_config on full 40L config files if present
    for cfg_name in ("inference/config.json", "config.json"):
        cfg_path = os.path.join(model_dir, cfg_name)
        if os.path.isfile(cfg_path):
            full_cfg = json.load(open(cfg_path))
            s_full = D.Spec.from_config(full_cfg)
            assert s_full.layers == 40 and s_full.dim == 5120 and s_full.experts == 384
            s_slice = D.Spec.from_config(full_cfg, layer_ids=(20, 21), experts=4, include_engram=False)
            assert s_slice.layers == 2 and s_slice.kv_source_layers == (0,) and s_slice.candidate_source_layer == 0
            results[f"from_config_{cfg_name}"] = True

    # Test 2-layer slices with include_head=False (eager fp32 + fx.module f16)
    for lids in ((0, 1), (1, 2), (3, 4)):
        s_sl = make_spec_from_args(args, layer_ids=lids, include_engram=(4 in lids))
        specs = D.arg_specs(s_sl, 1, 2, S, SS, include_head=False)
        W_f32 = {k: torch.from_numpy(v) for k, v in D.weights_from_ref_model(
            ref_model, s_sl, layer_ids=lids, dtype=np.float32, include_head=False
        ).items()}
        W_f16 = {k: torch.from_numpy(v) for k, v in D.weights_from_ref_model(
            ref_model, s_sl, layer_ids=lids, dtype=np.float16, include_head=False
        ).items()}
        rt = D.host_inputs(s_sl, pos=1, S=S, token_id=7, ref_model=ref_model, sslot=0)
        st_f32 = {n: torch.zeros(sh, dtype=torch.float32) for n, sh, _dt, role in specs if role == "state"}
        st_f16 = {n: torch.zeros(sh, dtype=torch.float32 if dt == "f32" else torch.float16)
                  for n, sh, dt, role in specs if role == "state"}
        step_f32 = D.Step(s_sl, 1, 2, S, SS, f16=False, include_head=False)
        ex_f32 = [rt[n] if role == "runtime" else st_f32[n] if role == "state" else W_f32[n]
                  for n, _sh, _dt, role in specs]
        with torch.no_grad():
            outs = step_f32(*ex_f32)
        assert outs[0].shape == (1, s_sl.dim)
        step_f16 = D.Step(s_sl, 1, 2, S, SS, f16=True, include_head=False)
        ex_f16 = [rt[n] if role == "runtime" else st_f16[n] if role == "state" else W_f16[n]
                  for n, _sh, _dt, role in specs]
        l0_txt = fx.module(step_f16, specs, ex_f16, name=f"slice_{lids[0]}_{lids[1]}")
        results[f"slice_{lids[0]}_{lids[1]}_l0_lines"] = l0_txt.count("\n")
    return results


def _system_options(spec: str):
    if spec.startswith("jitter:"):
        return dict(link_jitter_seed=int(spec.split(":")[1]))
    return dict(link_latency=int(spec))


def run_part2_iss_check(a, ref_model, args, p1_res, S: int, SS: int):
    from l0_check import interpret
    from tspc import machine, runtime, step_args, tile_interp, timing

    machine.use(a.profile)
    VL = machine.get().vlanes
    s = make_spec_from_args(args)
    R, P = 1, 2
    specs = D.arg_specs(s, R, P, S, SS, include_head=True)
    W_np = D.weights_from_ref_model(ref_model, s, dtype=np.float16, include_head=True)

    init_state = {
        n: np.zeros(sh, dtype=NP[dt])
        for n, sh, dt, role in specs
        if role == "state"
    }

    def step_args_np(pos: int, tok_id: int, cur_state: dict[str, np.ndarray]):
        rt_t = D.host_inputs(
            s, pos, S, token_id=tok_id, ref_model=ref_model,
            swa_freqs=p1_res["swa_freqs"], mla_freqs=p1_res["mla_freqs"], sslot=0,
        )
        out = dict(W_np)
        out.update(cur_state)
        for k, v in rt_t.items():
            out[k] = np.ascontiguousarray(v.detach().cpu().numpy())
        return out

    step_f16 = D.Step(s, R, P, S, SS, f16=True, include_head=True)
    s0 = step_args_np(0, int(p1_res["toks"][0, 0]), init_state)
    ex = [torch.from_numpy(s0[n]) for n, _sh, _dt, _role in specs]
    l0_text = fx.module(step_f16, specs, ex, name="deepseek_v41_step")

    os.makedirs(a.work, exist_ok=True)
    l0_path = os.path.join(a.work, "l0.mlir")
    l1_path = os.path.join(a.work, "l1.mlir")
    sys_prefix = os.path.join(a.work, "sys")
    man_path = os.path.join(a.work, "sys.json")
    open(l0_path, "w").write(l0_text)

    opt_cmd = [
        a.tspc_opt,
        f"--tspc-machine={a.profile}",
        f"--tspc-partition=tp={a.tp} stages=1 head-chips=0 machine={a.profile}",
        f"--tspc-lower-general=machine={a.profile}",
        "--mlir-print-op-generic",
        l0_path,
    ]
    r_opt = subprocess.run(opt_cmd, capture_output=True, text=True)
    if r_opt.returncode != 0:
        raise RuntimeError(f"tspc-opt failed:\n{r_opt.stderr[:3000]}")
    l1_text = r_opt.stdout
    open(l1_path, "w").write(l1_text)

    sched_cmd = [
        a.tspc_sched,
        "--system", l1_path,
        "-o", sys_prefix,
        "--manifest", man_path,
        "--ots-asm", a.asm,
        f"--machine={a.profile}",
    ]
    subprocess.run(sched_cmd, check=True)
    man = json.load(open(man_path))
    desc = step_args.arg_listing(l1_text)
    res_init = step_args.residents(specs, {**W_np, **init_state}, VL, l1_text=l1_text)

    # Multi-step check (4 steps covers ratio=2 incomplete & complete, ratio=1, candidate_source, engram)
    n_iss_steps = min(4, p1_res["tokens"])
    state_l0 = {k: v.copy() for k, v in init_state.items()}
    state_names = [n for n, _, _, role in specs if role == "state"]
    res_interp = {k: v.copy() for k, v in res_init.items()}
    l0_logits, l1_logits, la_steps, slots_steps = [], [], [], []
    rel_errs, greedy_agree = [], 0

    kv_slot_arg_names = [
        n for n, _sh, dt, role in specs
        if role == "runtime" and dt == "i32" and (n == "wslots" or n.startswith("cslots"))
    ]
    for pos in range(n_iss_steps):
        tok_id = int(p1_res["toks"][0, pos])
        a_np = step_args_np(pos, tok_id, state_l0)
        out0 = interpret(l0_text, [a_np[n] for n, _sh, _dt, _role in specs])
        l0_logits.append(out0[0])
        for sn, sv in zip(state_names, out0[1:]):
            state_l0[sn] = np.ascontiguousarray(sv)

        la = step_args.l1_args(desc, a_np, VL, lambda _r: [])
        la_steps.append(la)
        slots_steps.append([int(a_np[n][0]) for n in kv_slot_arg_names])
        want = tile_interp.run(l1_text, res_interp, la)
        lg1 = step_args.logits_of(want, R, s.vocab, VL)
        l1_logits.append(lg1)

        ref_lg = p1_res["ref_logits"][pos].numpy()
        rel = float(np.linalg.norm(lg1[0] - ref_lg) / max(1e-9, np.linalg.norm(ref_lg)))
        rel_errs.append(rel)
        greedy_agree += int(lg1[0].argmax()) == int(ref_lg.argmax())
        assert rel < 0.02, f"Part 2 step {pos} L1 vs fp32 ref rel_err={rel:.4f} >= 0.02"

    assert greedy_agree == n_iss_steps, f"Part 2 L1 greedy agree {greedy_agree}/{n_iss_steps}"

    cal_cycles = timing.calibrate(runtime.Runtime(man, {k: v.copy() for k, v in res_init.items()}, a.asm))
    lat_runs = {}
    for lat_spec in ("209", "228", "jitter:7"):
        rt = runtime.Runtime(man, {k: v.copy() for k, v in res_init.items()}, a.asm, **_system_options(lat_spec))
        cycs = []
        for pos in range(n_iss_steps):
            got, cyc = rt.step(la_steps[pos], slots_steps[pos])
            lg = step_args.logits_of(got, R, s.vocab, VL)
            assert np.array_equal(lg.view(np.uint32), l1_logits[pos].view(np.uint32)), (
                f"ISS logits != L1 interp at step={pos}, lat={lat_spec}"
            )
            cycs.append(cyc)
        iss_pools = rt.pools()
        assert all(np.array_equal(iss_pools[k].view(np.uint8), res_interp[k].view(np.uint8)) for k in iss_pools), (
            f"ISS state pools != L1 interp at lat={lat_spec}"
        )
        step_args.state_back(specs, iss_pools, VL, l1_text=l1_text, verify_replicas=True)
        lat_runs[lat_spec] = cycs

    return {
        "tp": a.tp,
        "chips": man["chips"],
        "l1_lines": l1_text.count("\n"),
        "steps": n_iss_steps,
        "l1_vs_fp32_rel_errs": [round(r, 6) for r in rel_errs],
        "max_l1_vs_fp32_rel_err": max(rel_errs),
        "l1_greedy_agree": greedy_agree,
        "calibrated_cycles": cal_cycles,
        "iss_cycles": lat_runs,
        "iss_bit_identical": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=10)
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--SS", type=int, default=2)
    ap.add_argument("--check-slices", action="store_true")
    ap.add_argument("--tspc-opt", default="")
    ap.add_argument("--tspc-sched", default="")
    ap.add_argument("--asm", default="")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--profile", default="ref")
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "dsv41"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    model_dir, ref_mod, anchor_mod = load_reference_modules()
    args, ref_model = init_tiny_ref_model(ref_mod, anchor_mod)

    p1 = run_part1_fp32_check(ref_mod, anchor_mod, ref_model, args, a.tokens, a.S, a.SS)
    report = {
        "part1_fp32": {k: v for k, v in p1.items() if k not in ("toks", "ref_logits", "swa_freqs", "mla_freqs")},
    }
    if a.check_slices or not a.tspc_opt:
        report["slices"] = run_slice_checks(model_dir, args, ref_model, a.S, a.SS)

    if a.tspc_opt:
        if not a.tspc_sched or not a.asm:
            raise SystemExit("--tspc-opt requires --tspc-sched and --asm")
        report["part2_iss"] = run_part2_iss_check(a, ref_model, args, p1, a.S, a.SS)

    print(json.dumps(report, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(report, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
