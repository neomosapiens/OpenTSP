"""Independent ROI and global norm comparisons for schema supplement graphs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
import torch
from torchvision.ops import roi_pool

from compiler_ir_evaluation import tensor
from compiler_onnx_import_check import model, tensor as port
from compiler_structured_execution import execute, lower


def _pairwise_sum_f64(vals):
    n = len(vals)
    if n == 0:
        return 0.0
    if n < 8:
        acc = 0.0
        for v in vals:
            acc = float(acc + v)
        return acc
    if n <= 128:
        r = [float(0.0 + vals[k]) for k in range(8)]
        i = 8
        while i + 7 < n:
            for k in range(8):
                r[k] = float(r[k] + vals[i + k])
            i += 8
        s = float(float(float(r[0] + r[1]) + float(r[2] + r[3])) +
                  float(float(r[4] + r[5]) + float(r[6] + r[7])))
        while i < n:
            s = float(s + vals[i])
            i += 1
        return s
    mid = (n // 2) - ((n // 2) % 8)
    return float(_pairwise_sum_f64(vals[:mid]) + _pairwise_sum_f64(vals[mid:]))


def _exact_nth_root_f64(x: float, p: int) -> float:
    if math.isnan(x) or x == 0.0 or not math.isfinite(x):
        if x < 0.0 and p >= 2 and (p % 2 == 0) and math.isinf(x):
            return float("nan")
        return x
    neg = x < 0.0
    if neg and (p % 2 == 0):
        return float("nan")
    ax = -x if neg else x
    if p <= 1:
        return x
    if p == 2:
        ans = math.sqrt(ax)
        return -ans if neg else ans
    m, e = math.frexp(ax)
    M = int(m * (1 << 53))
    E = e - 53

    def cmp_y(y: float) -> int:
        if y <= 0.0:
            return -1
        ym, ye = math.frexp(y)
        YM = int(ym * (1 << 53))
        YE = ye - 53
        lhs = YM ** p
        rhs = M
        diff = p * YE - E
        if diff >= 0:
            lhs <<= diff
        else:
            rhs <<= (-diff)
        return (lhs > rhs) - (lhs < rhs)

    y = math.cbrt(ax) if p == 3 else math.pow(ax, 1.0 / p)
    if not math.isfinite(y) or y == 0.0:
        q, r = divmod(E, p)
        y = math.ldexp(math.exp((math.log(M) + r * math.log(2.0)) / p), q)
    while cmp_y(y) > 0:
        ny = math.nextafter(y, 0.0)
        if ny == 0.0:
            break
        y = ny
    while cmp_y(math.nextafter(y, math.inf)) <= 0:
        y = math.nextafter(y, math.inf)
    lo = y
    hi = math.nextafter(lo, math.inf)
    lm, le = math.frexp(lo)
    LM = int(lm * (1 << 53))
    LE = le - 53
    hm, he = math.frexp(hi)
    HM = int(hm * (1 << 53))
    HE = he - 53
    me = min(LE, HE)
    MM = (LM << (LE - me)) + (HM << (HE - me))
    lhs = MM ** p
    rhs = M
    diff = p * (me - 1) - E
    if diff >= 0:
        lhs <<= diff
    else:
        rhs <<= (-diff)
    ans = hi if lhs < rhs else (lo if lhs > rhs else (lo if (LM & 1) == 0 else hi))
    return -ans if neg else ans


def _global_lp_pool_f64(arr: np.ndarray, norm: int) -> np.ndarray:
    n, c, h_dim, w_dim = arr.shape
    out = np.empty((n, c, 1, 1), dtype=np.float64)
    if n == 0:
        return out
    for i in range(n):
        for j in range(c):
            terms = []
            for v in arr[i, j].reshape(h_dim * w_dim):
                base = abs(float(v))
                term = base
                for _ in range(1, norm):
                    term = float(term * base)
                terms.append(term)
            out[i, j, 0, 0] = _exact_nth_root_f64(_pairwise_sum_f64(terms), norm)
    return out


def trial(version, dtype, bins, scale, norm, empty=False):
    ty = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    data = np.arange(2*3*4*5, dtype=dtype).reshape(2, 3, 4, 5) - 53
    regions = np.array([[0, 0, 0, 4, 3], [1, -1, 0, 2, 1], [1, -7, -9, -5, -3],
                        [0, 2.5, 1.5, 3.5, 2.5], [1, 1, 0, 4, 3]], dtype=dtype)
    if empty:
        regions = regions[:0]
    inputs = [port("x", list(data.shape), ty), port("rois", list(regions.shape), ty)]
    outputs = [port("norm", [len(regions), 3, 1, 1], ty), port("pooled", [len(regions), 3, *bins], ty)]
    parameters = dict(spatial_scale=scale) if scale != 1. else {}
    graph = model([h.make_node("Neg", ["x"], ["computed"]),
                   h.make_node("MaxRoiPool", ["computed", "rois"], ["pooled"], pooled_shape=bins, **parameters),
                   h.make_node("GlobalLpPool", ["pooled"], ["norm"], **({} if norm == 2 else dict(p=norm)))],
                  inputs, outputs, version=version)
    onnx.checker.check_model(graph, full_check=True)
    pooled = roi_pool(torch.from_numpy(-data), torch.from_numpy(regions), bins, scale)
    pooled_np = pooled.numpy()
    if dtype == np.float64 and norm >= 3:
        result_np = _global_lp_pool_f64(pooled_np, norm)
    else:
        result_np = torch.linalg.vector_norm(pooled.double(), norm, (2, 3), keepdim=True).to(pooled.dtype).numpy()
    wanted = list(map(tensor, (-data, pooled_np, result_np)))
    code = lower(args, graph.SerializeToString(deterministic=True))
    row = dict(id=f"{version}/{dtype.__name__}/{norm}/{empty}", expected=wanted, matched=True)
    for mode in ("mandatory", "selected"):
        proc, d = execute(args, code, [data, regions], mode)
        trace = d.get("trace", [])
        exits = [t["results"][0] for t in trace]
        ok = (proc.returncode == 0 and d["mode"] == mode and d["level"] == 1
              and [t["op"] for t in trace] == ["Neg", "MaxRoiPool", "GlobalLpPool"]
              and exits == wanted and d["outputs"] == wanted[1:][::-1]
              and len(d["dispatch"]) == 3 and all(not s["optional"] or mode == "selected" for s in d["dispatch"]))
        row[mode] = dict(exit=proc.returncode, values=exits, error=proc.stderr.decode()[:220], matched=ok)
        row["matched"] &= ok
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    records = [trial(v, dtype, shape, scale, power, empty)
               for v in (18, 21) for dtype in (np.float16, np.float32, np.float64)
               for shape, scale, power, empty in [((1, 1), 1., 2, False), ((3, 2), .5, 3, False),
                                                   ((2, 3), 1., 1, False), ((2, 3), 1., 1, True)]]
    args.report.write_text(json.dumps(records) + "\n")
    assert len(records) == len({r["id"] for r in records}) == 24
    assert all(r["matched"] for r in records), "ROI or global Lp structured history mismatch"
