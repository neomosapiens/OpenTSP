"""Recreate exact historical probes, then stress dynamic K, ties and public order."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor

# Source SHA-256 and legacy emitted text sizes from the archived emission run.
ARCHIVE = {
    (16, 2): ("53791e91cc9f1252d763790f6d5c07c3874a271551736d252109a7ffbb1d1884", 16578),
    (16, 8): ("69a104adcbb5a55bec22cf0c33e759840520b77a1ff8adff8e3971cfc7f8fdee", 44610),
    (32, 2): ("246d83b4adda26266d7371f511fa3b50a5cb6ea3127d7396b1b08d036a82ae6d", 34418),
    (32, 16): ("f907d412695bd4e49887109fcccf7f39f2a9f7003e45494e636f6ef99894d10e", 177440),
    (64, 2): ("19db6108af9e269f0fb43f3bda3fac63155826e4c52ebcc383d4e64d8bb7bcc7", 70098),
    (64, 32): ("c8f6e6197990f2174ed8532f6f290f958688c930ca0b19f4a607926542470cbb", 711970),
    (128, 2): ("681b65802f018d3e102e9752905eb657282c932a380ffef90359a26b16ad11ad", 143406),
    (128, 64): ("bbe5ae5f66dc15d1fe67a6be598a75db6e6259bf50cda74d6a9b90100a401448", 2919659),
    (256, 2): ("83a95dcf0c1ea1519d474e55ebf879aeea2c713c9c69db63d6993bae86464ed8", 291758),
    (256, 128): ("d2bb2673095702084ab1ea476175dc8dc0f2a6ed3d77f7cb3c8c06290b8cbcb9", 11854413),
}


def exercise(key, x, k, axis, largest, public, fixed):
    shape = list(x.shape)
    shape[axis] = k if fixed else None
    out = {"values": T.FLOAT, "indices": T.INT64}
    attr = {} if fixed else {"axis": axis, "largest": int(largest)}
    node = h.make_node("TopK", ["x", "k"], list(out), **attr)
    ports = [h.make_tensor_value_info("x", T.FLOAT, list(x.shape))]
    feeds = {"x": x}
    count = np.array([k], np.int64)
    if not fixed:
        ports.append(h.make_tensor_value_info("k", T.INT64, [1]))
        feeds["k"] = count
    g = h.make_graph([node], "rank", ports,
                     [h.make_tensor_value_info(name, out[name], shape) for name in public],
                     [nh.from_array(count, "k")] if fixed else [])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 18)])
    onnx.checker.check_model(m, full_check=True)
    blob = m.SerializeToString(deterministic=True)
    identity = sha256(blob).hexdigest()
    if fixed and identity != ARCHIVE[x.shape[-1], k][0]:
        raise AssertionError("historical TopK source changed")
    ir, bc = binary(args, blob)
    if ir.count('kind = "TopK"') != 1 or "stablehlo.compare" in ir or "stablehlo.select" in ir:
        raise AssertionError(f"early expansion at {key}")
    if fixed and len(ir.encode()) >= ARCHIVE[x.shape[-1], k][1]:
        raise AssertionError("no import size improvement")
    order = np.argsort(-x if largest else x, axis=axis, kind="stable")
    indices = np.take(order, np.arange(k), axis=axis).astype(np.int64)
    values = np.take_along_axis(x, indices, axis=axis)
    refs = dict(values=values, indices=indices)
    for name, ref in zip(public, ReferenceEvaluator(m).run(None, feeds), strict=True):
        np.testing.assert_array_equal(ref, refs[name], strict=True)
    expected = dict(results=[tensor(values), tensor(indices)], outputs=[tensor(refs[n]) for n in public])
    result = invoke(args, bc, feeds.values())
    if result.returncode:
        raise AssertionError(f"{key} rejected: {result.stderr[:220]}")
    actual = None
    if args.evaluator:
        got = json.loads(result.stdout)
        if len(got["trace"]) != 1 or got["trace"][0]["op"] != "TopK":
            raise AssertionError("unexpected dynamic operation occurrences")
        actual = dict(results=got["trace"][0]["results"], outputs=got["outputs"])
    decision = 'order = "value-then-lower-index"' in ir
    live = 'rule = "topk-length"' in ir
    bounds = re.search(r'integer_bounds = \[[^\]]*array<i64: 3, 0, (\d+)>', ir)
    rows.append(dict(id=key, **evidence(result, bc, feeds.values()), source=identity,
                     ir_bytes=len(ir.encode()), expected=digest(expected), observed=digest(actual),
                     fixed=fixed, axis=axis, k=k, live=live, decision=decision, max_index=int(bounds[1]) if bounds else None,
                     matched=actual == expected and decision and live != fixed and bool(bounds)
                     and int(bounds[1]) == x.shape[axis] - 1))


def main():
    if len(ARCHIVE) != 10:
        raise AssertionError("archived case missing")
    for n, k in ARCHIVE:
        x = np.random.default_rng(n + k).integers(-4, 5, (1, n)).astype(np.float32)
        exercise(f"historical-{n}-{k}", x, k, -1, True, ["values"], True)
    for axis in (0, 1, -1):
        x = np.random.default_rng(140 + axis).integers(-2, 3, (3, 5, 7)).astype(np.float32)
        for k in (1, x.shape[axis] - 1, x.shape[axis]):
            for largest in (True, False):
                exercise(f"live-{axis}-{k}-{largest}", x, k, axis, largest, ["indices", "values"], False)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    if failed or len(rows) != 28 or len({r["id"] for r in rows}) != 28:
        raise AssertionError(f"{len(failed)} missing or incorrect TopK decisions, bounds or results: {failed[:4]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    main()
