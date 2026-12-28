"""Audit FP16 exp rounding for every possible nonpositive finite softmax argument."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from onnx import helper as h, TensorProto as T
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import digest, source_trace, tensor


def check(driver=None, opt=None):
    raw = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    x = raw[np.isfinite(raw) & (raw <= 0)]
    assert len(x) == 31745
    # Cross-check independent scalar libm and extended-precision exponentials.
    import math
    exp = np.asarray([math.exp(float(v)) for v in x], np.float16)
    np.testing.assert_array_equal(exp, np.exp(x.astype(np.longdouble)).astype(np.float16))
    pairs = np.column_stack((np.zeros_like(x), x))
    terms = np.column_stack((np.ones_like(exp), exp))
    soft = terms / terms.sum(axis=1, keepdims=True)
    def port(name, a):
        return h.make_tensor_value_info(name, T.FLOAT16, list(a.shape))
    graph = h.make_graph([h.make_node("Exp", ["x"], ["y"]), h.make_node("Softmax", ["p"], ["s"], axis=1)],
                         "exp_audit", [port("x", x), port("p", pairs)], [port("y", exp), port("s", soft)])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 21)])
    feed = dict(x=x, p=pairs)
    stock = ReferenceEvaluator(model).run(None, feed)
    trace, actual = source_trace(model, feed)
    assert actual == [t["results"][0] for t in trace]
    ir0 = subprocess.check_output([driver, "--format=onnx"], input=model.SerializeToString(deterministic=True))
    bc1 = subprocess.check_output([opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], input=ir0)
    ir1 = subprocess.check_output([opt, "--verify-roundtrip"], input=bc1).decode()
    assert '"tsp_struct.map"(' in ir1 and '"tsp_struct.fold"(' in ir1 and '"tsp_source.' not in ir1
    ir0_hash, ir1_hash = digest(ir0.decode()), digest(ir1)
    rows = []
    for tag, want, default, result in zip(("Exp", "Softmax"), (exp, soft), stock, actual, strict=True):
        b = np.frombuffer(bytes.fromhex(result["bytes"]), dtype=np.float16).reshape(want.shape)
        rows.append(dict(id=tag, arguments=len(x), inputs=digest(tensor(x)), expected=digest(tensor(want)),
                         observed=digest(result), stock=digest(tensor(default)),
                         ir0_digest=ir0_hash, ir1_digest=ir1_hash,
                         stock_disagreements=int((default != want).sum()), differences=int((b != want).sum()),
                         matched=result == tensor(want)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    rows = check(args.driver, args.opt)
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = {r["id"]: r["differences"] for r in rows if not r["matched"]}
    assert not bad, f"FP16 reference deviated from rounded scalar and extended precision {bad}"
