"""General middle-end check: (tspc-lower-general) at L1, against L0, on a step function (tiny Qwen3.5).

The step function is exported (tspc.fx), lowered by `tspc-opt --tspc-lower-general`, and the L1 runs in the L1
interpreter (TSP arithmetic); L0 runs in StableHLO's interpreter. @tile's arguments come from L0's by the
`tsp_tile.args` listing (a row's vectors per runtime tensor, then mask, slot, sslot); state pools are residents of
slot rows ([S * rows-per-slot, lanes], chunked). Compared: logits and every state pool after the step (L0 -> L1 is the
tolerance boundary: f16 MXM operands where L0 has f32).

usage: general_l1_check.py --tspc-opt TSPC_OPT [--rows 2] [--linear-only] [--profile ref]
"""
import tempfile
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from l0_check import interpret  # noqa: E402
from qwen35_check import TINY  # noqa: E402
from tspc import fx, machine, tile_interp  # noqa: E402
from opentsp_models import qwen3_5 as Q  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def core(shape):
    s = list(shape)
    while len(s) > 1 and s[-1] == 1:
        s.pop()
    return s


def chunked(a, VL):
    """[lead..., n] -> [lead * chunks, VL] rows (zero padded), the lowering's vector order."""
    s = core(a.shape)
    a = a.reshape(-1, s[-1])
    n = s[-1]
    ch = (n + VL - 1) // VL
    out = np.zeros((a.shape[0] * ch, min(VL, n) if ch == 1 else VL), a.dtype)
    for j in range(ch):
        w = min(VL, n - VL * j)
        out[j::ch, :w] = a[:, VL * j:VL * j + w]
    return out


def unchunked(rows, shape, VL):
    s = core(shape)
    n = s[-1]
    ch = (n + VL - 1) // VL
    lead = rows.shape[0] // ch
    out = np.zeros((lead, n), rows.dtype)
    for j in range(ch):
        w = min(VL, n - VL * j)
        out[:, VL * j:VL * j + w] = rows[j::ch, :w]
    return out.reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tspc-opt", required=True)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--linear-only", action="store_true")
    ap.add_argument("--qwen4", action="store_true", help="tiny Qwen3.8-Flash-Next config")
    ap.add_argument("--kimi", default="", help="the Kimi-Linear provider dir (tiny random Kimi-Linear config)")
    ap.add_argument("--hf", default="", help="a GPT-2 / Llama / Qwen3 model directory (opentsp_models.transformer) instead of tiny Qwen3.5")
    ap.add_argument("--profile", default="ref")
    ap.add_argument("--work", default=os.path.join(os.environ.get("TSPC_TEST_WORK_ROOT", os.path.join(tempfile.gettempdir(), "tspc-work")), "gl1"))
    ap.add_argument("--out", default="")
    ap.add_argument("--tspc-sched", default="", help="also compile for the system and run the ISS (bit-exact to L1)")
    ap.add_argument("--asm", default="")
    a = ap.parse_args()
    m = machine.use(a.profile)
    VL = m.vlanes
    cfgd = dict(TINY)
    if a.linear_only:
        cfgd["full_attention_interval"] = 1000
        cfgd["layer_types"] = ["linear_attention"] * cfgd["num_hidden_layers"]
    c = Q.Config(cfgd)
    R, P, S, SS = a.rows, 2, 64, 4
    specs = Q.arg_specs(c, R, P, S, SS)
    hfres = None
    if a.kimi:                                # tiny Kimi-Linear: KDA, absorbed MLA, masked dense latent MoE
        from kimi_check import tiny_weights
        from opentsp_models import kimi_linear as K
        if __package__:
            from .test_hybrid_checkpoints import _load_reference_modules
        else:
            from test_hybrid_checkpoints import _load_reference_modules
        kimi_check_hf = _load_reference_modules(
            "kimi_linear",
            (
                "executor/contract.py",
                "models/kimi_linear/check_hf.py",
                "models/kimi_linear/reference.py",
                "models/kimi_linear/state.py",
            ),
            (
                "executor.contract",
                "models.kimi_linear.check_hf",
                "models.kimi_linear.reference",
                "models.kimi_linear.state",
            ),
        )["models.kimi_linear.check_hf"]
        KT = kimi_check_hf.TINY
        KT = dict(KT)
        if "nomoe" in os.environ.get("KIMI_VARIANT", ""):
            KT["num_experts"] = None
        if "nores" in os.environ.get("KIMI_VARIANT", ""):
            KT["attn_res_block_size"] = None
        ks = K.Spec.from_config(KT)
        specs = K.arg_specs(ks, R, P, S, SS)
        ksd = tiny_weights(a.kimi, kimi_check_hf.TINY, kimi_check_hf.import_provider, torch)
        hfres = {k: v.numpy() for k, v in K.weights_from(lambda n: ksd[n], ks).items()}
        c.vocab = ks.vocab
    if a.qwen4:
        from qwen4_check import tiny_model
        from opentsp_models import qwen4_exp as Q4
        cfg4, hf4 = tiny_model()
        q4 = Q4.Spec.from_config(cfg4.to_dict())
        specs = Q4.arg_specs(q4, R, P, S, SS)
        sd4 = {(k[len("model."):] if k.startswith("model.") else k): v.float() for k, v in hf4.state_dict().items()}
        hfres = {k: v.numpy() for k, v in Q4.weights_from(lambda n: sd4[n], q4).items()}
        c.vocab = q4.vocab
    if a.hf:                                  # a v2 family through the general middle end
        from opentsp_models import weights
        from opentsp_models import transformer
        from opentsp_models.spec import from_hf
        s_ = from_hf(a.hf)
        specs = transformer.arg_specs(s_, R, P, S)
        hfres, _ = weights.residents(a.hf, s_, S)
        c.vocab = s_.vocab
    rng = np.random.default_rng(0)
    pages = rng.permutation(S // 16)[:P]
    lens = [P * 16 - 3 - r for r in range(R)]
    args = {}
    for name, shape, dt, role in specs:
        if name == "tables":
            x = np.tile(pages, (R, 1))
        elif name == "lens":
            x = np.array(lens)
        elif name == "slots":
            x = np.array([pages[(l - 1) // 16] * 16 + (l - 1) % 16 for l in lens])
        elif name == "pos":
            x = np.array([l - 1 for l in lens])
        elif name == "gslots":
            x = np.array([(5 * r + 2) % (S // 4 + 1) for r in range(R)])
        elif name == "sslots":
            x = np.array([(3 * r + 1) % SS for r in range(R)])
        elif hfres is not None and role == "weight":
            x = hfres[name]
        elif "A_log" in name:
            x = np.log(rng.uniform(1, 16, shape))
        elif role == "weight" and len(shape) == 2:
            x = rng.standard_normal(shape) * 0.08
        elif role == "weight":
            x = rng.standard_normal(shape) * 0.1
        else:
            x = rng.standard_normal(shape) * 0.5
        args[name] = np.ascontiguousarray(np.asarray(x).astype(NP[dt]))
    if a.qwen4:
        step = Q4.Step(q4, R, P, S, SS, f16=True)
    elif a.kimi:
        step = K.Step(ks, R, P, S, SS, f16=True)
    elif a.hf:
        step = transformer.Step(s_, R, P, S)
    else:
        step = Q.Step(c, R, P, S, SS, f16=True)
    l0 = fx.module(step, specs, [torch.from_numpy(args[n]) for n, *_ in specs], name="step")
    os.makedirs(a.work, exist_ok=True)
    open(os.path.join(a.work, "l0.mlir"), "w").write(l0)
    r = subprocess.run([a.tspc_opt, f"--tspc-lower-general=machine={a.profile}", "--mlir-print-op-generic",
                        os.path.join(a.work, "l0.mlir")], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000])
        return 2
    l1 = r.stdout
    open(os.path.join(a.work, "l1.mlir"), "w").write(l1)
    # L0 reference
    out0 = interpret(l0, [args[n] for n, *_ in specs])
    # L1: residents and arguments
    res = {}
    for name, shape, dt, role in specs:
        if role == "weight":
            arr = args[name]
            res[name] = np.ascontiguousarray(arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr)
        elif role == "state":
            if "pool" in name and dt == "f16":
                res[name] = args[name].reshape(shape[0], -1).copy()
            else:
                res[name] = chunked(args[name], VL).copy()
    from mlir import ir
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        mod = ir.Module.parse(l1)
        desc = None
        for op in mod.body.operations:
            if op.operation.name == "func.func" and "tsp_tile.args" in op.attributes:
                desc = [[str(s).strip('"') for s in d] for d in op.attributes["tsp_tile.args"]]
    l1args = []
    for d in desc:
        kind, r_ = d[0], int(d[1])
        if kind == "mask":
            mask = np.full(VL, -np.inf, np.float32)
            idx = [pages[cc // 16] * 16 + cc % 16 for cc in range(lens[r_])]
            mask[[i for i in idx if i < VL]] = 0
            l1args.append(mask)
        elif len(d) == 2:
            l1args.append(int(args[kind][r_]))
        else:
            i, j = int(d[2]), int(d[3])
            x = args[kind][r_]
            s = core(x.shape) if x.ndim else [1]
            x = x.reshape(-1, s[-1])[i]
            v = np.zeros(VL, np.float32)
            w = min(VL, x.shape[0] - VL * j)
            v[:w] = x[VL * j:VL * j + w]
            l1args.append(v)
    res0 = {k: v.copy() for k, v in res.items()}
    out1 = tile_interp.run(l1, res, l1args)
    V = c.vocab
    ch = (V + VL - 1) // VL
    logits1 = np.stack([np.concatenate(out1[r_ * ch:(r_ + 1) * ch])[:V] for r_ in range(R)])
    rep = {"profile": a.profile, "rows": R, "linear_only": a.linear_only, "l1_ops": l1.count("\n"),
           "logits_max_diff": float(np.abs(logits1 - out0[0]).max()),
           "logits_rel": float(np.abs(logits1 - out0[0]).max() / max(1e-9, np.abs(out0[0]).max())),
           "greedy_agree": int((logits1.argmax(-1) == out0[0].argmax(-1)).sum()), "states": {}}
    names = [n for n, _, _, role in specs if role == "state"]
    for n, o in zip(names, out0[1:]):
        shape = [sh for nn, sh, _, _ in specs if nn == n][0]
        got = res[n].reshape(shape) if ("pool" in n and o.dtype == np.float16) else unchunked(res[n], shape, VL)
        rep["states"][n] = float(np.abs(got.astype(np.float64) - o).max())
        if os.environ.get("PER_SLOT"):
            rep["states"][n + "_per_slot"] = [float(np.abs(got[k].astype(np.float64) - o[k]).max()) for k in range(o.shape[0])]
            if n == "l0_conv":
                d = np.abs(got[1].astype(np.float64) - o[1])
                rep["l0_conv_slot1_rows"] = [float(d[i].max()) for i in range(d.shape[0])]
                rep["l0_conv_slot1_cols"] = [int(x) for x in np.argsort(-d.max(0))[:12]]
    if a.tspc_sched:
        from tspc import runtime, timing
        src = os.path.join(a.work, "l1.mlir")
        man_path = os.path.join(a.work, "sys.json")
        subprocess.run([a.tspc_sched, "--system", src, "-o", os.path.join(a.work, "sys"), "--manifest", man_path,
                        "--ots-asm", a.asm, f"--machine={a.profile}"], check=True)
        man = json.load(open(man_path))
        runs = []
        for lat in (209, 228):
            rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, a.asm, link_latency=lat)
            run_cycles = timing.calibrate(rt)
            rt = runtime.Runtime(man, {k: v.copy() for k, v in res0.items()}, a.asm, link_latency=lat)
            got, cyc = rt.step(l1args, [int(args["slots"][r_]) for r_ in range(R)] if "slots" in args else [0] * R)
            same = sum(np.array_equal(g.view(np.uint32), w.view(np.uint32)) for g, w in zip(got, out1))
            pools = rt.pools()
            pool_same = {k: bool(np.array_equal(pools[k].view(np.uint8), res[k].view(np.uint8))) for k in pools}
            runs.append({"latency": lat, "results_bit_identical": int(same), "of": len(out1), "pools": pool_same,
                         "cycles": cyc, "run_cycles": run_cycles})
        rep["iss"] = {"chips": man["chips"], "instructions": sum(c["instructions"] for c in man["chip"]), "runs": runs}
        rep["iss_bit_identical"] = all(r["results_bit_identical"] == r["of"] and all(r["pools"].values()) for r in runs)
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
