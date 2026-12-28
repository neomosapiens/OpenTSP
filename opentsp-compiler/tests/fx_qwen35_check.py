"""FX front-end check for Qwen3.5: the step function (opentsp_models.qwen3_5) through tspc.fx to L0, run by StableHLO's interpreter
against PyTorch eager on the same arguments (random rows, scattered pages, non-zero state). Tiny random config.

usage: fx_qwen35_check.py [--rows 2] [--emit L0.mlir]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from l0_check import interpret  # noqa: E402
from qwen35_check import TINY  # noqa: E402
from tspc import fx  # noqa: E402
from opentsp_models import qwen3_5 as Q  # noqa: E402

NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--emit", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    c = Q.Config(TINY)
    R, P, S, SS = a.rows, 2, 64, 4
    specs = Q.arg_specs(c, R, P, S, SS)
    rng = np.random.default_rng(0)
    pages = rng.permutation(S // 16)[:P]
    lens = [P * 16 - 3 - r for r in range(R)]
    args = []
    for name, shape, dt, role in specs:
        if name == "tables":
            x = np.tile(pages, (R, 1))
        elif name == "lens":
            x = np.array(lens)
        elif name == "slots":
            x = np.array([pages[(l - 1) // 16] * 16 + (l - 1) % 16 for l in lens])
        elif name == "pos":
            x = np.array([l - 1 for l in lens])
        elif name == "sslots":
            x = np.array([(3 * r + 1) % SS for r in range(R)])
        elif "A_log" in name:
            x = np.log(rng.uniform(1, 16, shape))
        elif role == "weight" and len(shape) == 2:
            x = rng.standard_normal(shape) * 0.08
        elif role == "weight":
            x = rng.standard_normal(shape) * 0.1
        else:
            x = rng.standard_normal(shape) * 0.5
        args.append(np.ascontiguousarray(np.asarray(x).astype(NP[dt])))
    step = Q.Step(c, R, P, S, SS, f16=True)
    l0 = fx.module(step, specs, [torch.from_numpy(x) for x in args], name="qwen35_step")
    if a.emit:
        open(a.emit, "w").write(l0)
    out_l0 = interpret(l0, args)
    with torch.no_grad():
        out_pt = [o.numpy() for o in step(*[torch.from_numpy(x.copy()) for x in args])]
    rep = {"rows": R, "l0_lines": l0.count("\n"), "outputs": []}
    for k, (f, p) in enumerate(zip(out_l0, out_pt)):
        rep["outputs"].append({"output": k, "shape": list(f.shape), "max_abs_diff": float(np.abs(f.astype(np.float64) - p).max()),
                               "bitwise": bool(np.array_equal(f, p))})
    print(json.dumps(rep, indent=1))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
