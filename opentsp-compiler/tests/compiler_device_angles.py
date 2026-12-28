"""Independent binary64 reference for device angle reduction and inverse domains."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from onnx import helper as h

import compiler_device_execution as d
from compiler_onnx_import_check import model, tensor


OPS = dict(Sin=np.sin, Cos=np.cos, Tan=np.tan, Asin=np.arcsin, Acos=np.arccos,
           Atan=np.arctan, Cosh=np.cosh, Sinh=np.sinh, Atanh=np.arctanh,
           Asinh=np.arcsinh, Acosh=np.arccosh)


def inputs(name):
    limit = np.finfo(np.float32)
    yield np.array([0., -0., 1., -1., 1.001, -1.001, 1e-20, -1.e-7, np.pi/2, -np.pi,
                    .5, .375, limit.max, -limit.max, np.inf, np.nan], np.float32)
    yield np.array([limit.smallest_subnormal, -limit.tiny, .99999994, -.99999994, -np.inf,
                    .25, .125, 1.00000012, 2., 10., -11., 32., 88., 89., -90., 1.e24], np.float32)
    if name in {"Sin", "Cos", "Tan"}:
        rng = np.random.default_rng(137)
        codes = (np.arange(127, 255, dtype=np.uint32) << 23) | rng.integers(0, 1 << 23, 128, np.uint32)
        codes[::2] |= np.uint32(1 << 31)
        yield from codes.view(np.float32).reshape(-1, 16)
        multiple = np.arange(-8, 8, dtype=np.float64)
        points = (multiple*np.pi/2).astype(np.float32)
        yield points
        yield np.nextafter(points, np.float32(-np.inf))
        yield np.nextafter(points, np.float32(np.inf))


def check(spec):
    op, profile, mode = spec
    graph = model([h.make_node(op, ["x"], ["y"])], [tensor("x", [16])], [tensor("y", [16])])
    source = graph.SerializeToString(deterministic=True)
    with np.errstate(all="ignore"):
        pairs = [(x, OPS[op](x.astype(np.float64)).astype(np.float32)) for x in inputs(op)]
    row = dict(id="/".join(spec), source=d.digest(source), tests=[
        dict(feed=x.tobytes().hex(), expected=y.tobytes().hex()) for x, y in pairs])
    try:
        elf, manifest, compilation = d.compile_program(args, profile, mode, source)
        row.update(compilation)
        for test, (x, y) in zip(row["tests"], pairs, strict=True):
            def compare(_, actual, ref):
                test["observed"] = actual.tobytes().hex()
                np.testing.assert_allclose(actual, ref, rtol=7.e-6, atol=1.e-7, equal_nan=True)
                zeros = ref == 0
                np.testing.assert_array_equal(actual[zeros].view(np.uint32), ref[zeros].view(np.uint32))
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
        rows = list(pool.map(check, ((op, p, m) for op in OPS for p in d.PROFILES
                                     for m in ("mandatory", "selected"))))
    args.report.write_text(json.dumps(rows)+"\n")
    failures = [r for r in rows if "failure" in r]
    assert len(rows) == 11 * d.VARIANTS_PER_CASE and not failures, (len(failures), failures[0]["id"], failures[0]["failure"])
    assert sum(len(r["tests"]) for r in rows) == 55 * d.VARIANTS_PER_CASE and all(t["cycles"] > 0 for r in rows for t in r["tests"])
