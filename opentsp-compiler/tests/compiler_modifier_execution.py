"""Both named attention modifiers must execute as live region programs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
from onnx.reference import ReferenceEvaluator

import compiler_expanded_execution as expanded
from compiler_ir_evaluation import tensor
from compiler_onnx_import_check import tensor as port


def make(precision, dtype):
    dims = [2, 4, 3, 5]

    def modifier(tag, first, second):
        return h.make_graph([h.make_node(first, ["a", "a"], ["t"]),
                             h.make_node(second, ["t"], ["u"])], tag,
                            [port("a", dims, precision)], [port("u", dims, precision)])

    node = h.make_node("FlexAttention", ["q", "k", "v"], ["o"], domain="ai.onnx.preview",
                       score_mod=modifier("before", "Add", "Tanh"), prob_mod=modifier("after", "Mul", "Neg"),
                       softmax_precision=precision)
    rng = np.random.default_rng(777)
    x = [rng.standard_normal(shape).astype(dtype) for shape in [(2, 4, 3, 6), (2, 2, 5, 6), (2, 2, 5, 7)]]
    ty = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
    graph = h.make_graph([node], "compound", [port(k, a.shape, ty) for k, a in zip("qkv", x)],
                         [port("o", [2, 4, 3, 7], ty)])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("ai.onnx.preview", 1), h.make_opsetid("", 21)])
    onnx.checker.check_model(m, full_check=True)
    values = ReferenceEvaluator(m).run(None, dict(zip("qkv", x)))
    return f"{np.dtype(dtype).name}/{precision}", "modifier", m, (x, values)


def run(case):
    key, _, m, (x, _) = case
    row = expanded.check(case)
    assert row["visits"] == 5
    if key.startswith("float32"):
        ir = subprocess.check_output([args.driver, "--format=onnx"], input=m.SerializeToString(deterministic=True))
        code = subprocess.check_output([args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], input=ir)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "inputs.json"
            p.write_text(json.dumps(list(map(tensor, x))))
            env = dict(os.environ, TSPC_CHECK_MODE="mandatory", TSPC_CHECK_TRAP="1", TSPC_CHECK_FAULT="optional:0")
            r = subprocess.run([args.evaluator, str(p), "."], input=code, capture_output=True, env=env)
            row["control"] = dict(exit=r.returncode, diagnostic=r.stderr.decode()[:232])
            row["matched"] &= (r.returncode == 1 and not r.stdout and
                               b"disabled provider contiguous-add at step 0" in r.stderr)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "report", "evaluator"):
        p.add_argument("--" + key, required=True)
    args = expanded.args = p.parse_args()
    rows = [run(make(precision, dtype)) for precision, dtype in
            [(T.FLOAT, np.float32), (T.DOUBLE, np.float64), (T.FLOAT, np.float16)]]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"incorrect modifier order, intermediate result or disabled call {failed}"
