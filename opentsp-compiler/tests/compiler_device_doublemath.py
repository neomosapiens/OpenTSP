"""Compare binary64 logarithm and exponential against an independent decimal oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
import json
from pathlib import Path
import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor


def inputs(name):
    limit = np.finfo(np.float64)
    yield np.array([0., -0., 1., -1., np.nan, -np.inf, np.inf, limit.tiny, limit.smallest_subnormal,
                    limit.max, -limit.max, np.nextafter(1., 2.), np.nextafter(1., 0.), 1.e-300, 1.e-20, -1.e-8])
    rng = np.random.default_rng(3708)
    if name == "Log":
        yield 1. + np.ldexp(np.where(np.arange(16) % 2, 1., -1.), np.arange(-52, -4, 3))
        codes = (np.arange(0, 2048, 16, dtype=np.uint64) << 52) | rng.integers(1, 1 << 52, 128, np.uint64)
        yield from codes.view(np.float64).reshape(-1, 16)
    else:
        yield np.array([709., 709.782712893384, 710., -708., -743., -744., -745., -746., -1000., 1000.,
                        np.log(2.)/2., -np.log(2.)/2., 1e-9, -5e-15, 1e-13, 3.1])
        yield from rng.uniform(-745., 709., (8, 16))


def oracle(name, x):
    with localcontext() as ctx:
        ctx.prec = 84
        t = Decimal.from_float(float(x))
        if t.is_nan():
            return np.nan
        if name == "Log":
            return float(t.ln()) if x >= 0. else np.nan
        if x > 1000 or x < -1000:
            return np.inf if x > 0 else 0.
        return float(t.exp())


def check(spec):
    op, profile, mode = spec
    graph = model([h.make_node(op, ["x"], ["y"])], [tensor("x", [16], T.DOUBLE)], [tensor("y", [16], T.DOUBLE)])
    source = graph.SerializeToString(deterministic=True)
    pairs = [(x, np.array([oracle(op, t) for t in x], np.float64)) for x in inputs(op)]
    row = dict(id="/".join(spec), source=d.digest(source), tests=[
        dict(feed=x.tobytes().hex(), expected=y.tobytes().hex()) for x, y in pairs])
    try:
        elf, manifest, compilation = d.compile_program(args, profile, mode, source)
        row.update(compilation)
        for test, (x, y) in zip(row["tests"], pairs, strict=True):
            def compare(_, actual, ref):
                test["observed"] = actual.tobytes().hex()
                np.testing.assert_array_equal(np.isnan(actual), np.isnan(ref))
                fixed = np.isinf(ref) | (ref == 0)
                np.testing.assert_array_equal(actual[fixed].view(np.uint64), ref[fixed].view(np.uint64))
                regular = np.isfinite(ref) & (ref != 0.)
                assert np.isfinite(actual[regular]).all() and (actual[regular] != 0).all()
                delta = np.testing.assert_array_max_ulp(actual[regular], ref[regular], maxulp=4)
                test["ulps"] = int(delta.max(initial=0))
            r = d.execute(profile, elf, manifest, dict(x=x), dict(y=y), comparator=compare)
            test["cycles"] = r["cycles"]
    except (AssertionError, RuntimeError) as exc:
        row["failure"] = str(exc)[:1024]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(check, ((op, p, m) for op in ("Exp", "Log") for p in d.PROFILES
                                     for m in ("mandatory", "selected"))))
    args.report.write_text(json.dumps(rows)+"\n")
    failures = [r for r in rows if "failure" in r]
    assert len(rows) == 2 * d.VARIANTS_PER_CASE and not failures, (len(failures), failures[0]["id"], failures[0]["failure"])
    assert sum(len(r["tests"]) for r in rows) == 20 * d.VARIANTS_PER_CASE and all(t["cycles"] > 0 for r in rows for t in r["tests"])
