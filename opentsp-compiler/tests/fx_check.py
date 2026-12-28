"""FX front-end check: the general front end (tspc.fx over a PyTorch step function) against tspc v2's emitter and PyTorch.

For a model directory: the step function (opentsp_models.transformer) is exported and emitted as L0; v2's decoder module
is emitted for the same shape class. Both run in StableHLO's reference interpreter on the same arguments (random
rows, scattered page tables, the pools after a few writes), and the step function runs eagerly in PyTorch.
Reported per output: the largest difference fx-L0 vs v2-L0 (expected 0: the same StableHLO ops in the same order)
and fx-L0 vs PyTorch.

usage: fx_check.py --model DIR [--rows 2 --pages 2 --slots 64]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from l0_check import interpret  # noqa: E402
from tspc import fx  # noqa: E402
from opentsp_models.decoder_module import decoder_module  # noqa: E402
from opentsp_models import transformer  # noqa: E402
from opentsp_models.spec import from_hf  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def make_args(s, specs, R, P, S, rng):
    from opentsp_models import weights
    res, _ = weights.residents(MODEL, s, S)
    out = []
    pages = rng.permutation(S // 16)[:P]
    for name, shape, dt, role in specs:
        if role == "weight":
            a = res[name]
        elif role == "state":
            a = (rng.standard_normal(shape) * 0.5).astype(NP[dt])
        elif name == "tables":
            a = np.tile(pages, (R, 1)).astype(np.int32)
        elif name == "lens":
            a = np.array([P * 16 - 3 - r for r in range(R)], np.int32)
        elif name in ("pos", "slots"):
            lens = [P * 16 - 3 - r for r in range(R)]
            ctx = [lens[r] - 1 for r in range(R)]
            a = np.array([pages[c // 16] * 16 + c % 16 if name == "slots" else c for c in ctx], np.int32)
        else:
            a = rng.standard_normal(shape).astype(NP[dt])
        assert list(a.shape) == list(shape) and a.dtype == NP[dt], (name, a.shape, a.dtype, shape, dt)
        out.append(np.ascontiguousarray(a))
    return out


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--emit", default="", help="write the fx L0 here and stop (no interpreter run)")
    a = ap.parse_args()
    MODEL = a.model
    import torch
    s = from_hf(a.model)
    R, P, S = a.rows, a.pages, a.slots
    specs = transformer.arg_specs(s, R, P, S)
    rng = np.random.default_rng(0)
    args = make_args(s, specs, R, P, S, rng)
    step = transformer.Step(s, R, P, S)
    t0 = time.time()
    l0_fx = fx.module(step, specs, [torch.from_numpy(x) for x in args])
    t_fx = time.time() - t0
    if a.emit:
        open(a.emit, "w").write(l0_fx)
        return 0
    l0_v2 = decoder_module(s, R, P, S)
    out_fx = interpret(l0_fx, args)
    out_v2 = interpret(l0_v2, args)
    with torch.no_grad():
        out_pt = [o.numpy() for o in step(*[torch.from_numpy(x.copy()) for x in args])]
    rep = {"model": os.path.basename(a.model.rstrip("/")), "rows": R, "pages": P, "slots": S, "export_emit_s": round(t_fx, 2),
           "l0_lines": {"fx": l0_fx.count("\n"), "v2": l0_v2.count("\n")}, "outputs": []}
    for k, (f, v, p) in enumerate(zip(out_fx, out_v2, out_pt)):
        f32, v32, p32 = (np.asarray(x, np.float64) for x in (f, v, p))
        rep["outputs"].append({"output": k, "shape": list(f.shape), "fx_vs_v2_max": float(np.abs(f32 - v32).max()),
                               "fx_vs_v2_bitwise": bool(np.array_equal(f, v)),
                               "fx_vs_pytorch_max": float(np.abs(f32 - p32).max())})
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    return 0 if all(o["fx_vs_v2_max"] < 1e-4 for o in rep["outputs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
