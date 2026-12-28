"""Historical scoped dataflow replay. Derive every operand and result from source."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor
from compiler_onnx_binding_check import PROMISED
from compiler_onnx_import_check import model, tensor as port
import onnx_contract_cases as historical
import onnx_generated_dags as dags
from onnx_breadth_cases import models


def inputs():
    for r in historical.corpus():
        yield "typed/" + r.identity, r.model, r.feeds, {"out": r.expected}
    for name, graph, feeds, expected in models():
        yield "breadth/" + name, graph, feeds, expected
    for r in [*dags.corpus(), dags.preserved_case()]:
        yield "composed/" + r.identity, r.model, r.feeds, r.expected
    for last in (0, 1):
        x = np.array([[2., 1., 1.], [3., -1., 4.]], dtype=np.float32)
        y = np.array([1+last, 1], dtype=np.int64)
        g = model([h.make_node("ArgMin", ["x"], ["i"], axis=-1, keepdims=0, select_last_index=last)],
                  [port("x", [2, 3])], [port("i", [2], T.INT64)], version=18)
        yield "min/" + str(last), g, {"x": x}, {"i": y}


# ONNX leaves Min(-0.0, +0.0) open and NumPy's choice depends on operand order. The contract orders -0.0 below
# +0.0. Two graphs meet this tie: value, elements and whether each of those zeros is negative.
ZERO_TIES = {
    "composed/float32/2x33/seed-947": [
        ("intermediate/1", ((0, 4), (1, 16)), True),
        ("intermediate/4", ((0, 4), (1, 16)), False),
        ("intermediate/7", ((0, 4), (1, 16)), True),
        ("intermediate/8", ((0, 4), (1, 16)), True),
        ("intermediate/10", ((0, 4), (1, 16)), False),
    ],
    "composed/float16/2x33/seed-947": [("intermediate/7", ((1, 26),), True)],
}


def reference(name, g, feeds, outputs):
    # Two cases already carry an explicit independent oracle for tie order
    # and the absent DQ-13 implementation in the pinned source interpreter.
    if name == "breadth/TopK":
        result = outputs
    elif name == "breadth/QDQ":
        codes = np.clip(np.rint(feeds["x"] / .25), -128, 127).astype(np.int8)
        result = {"q": codes, "out": codes.astype(np.float32) * .25}
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            result = ReferenceEvaluator(g, new_ops=[historical.Exp, historical.Log, historical.Tanh]).run(
                None, feeds, intermediate=True)
    for k, v in outputs.items():
        np.testing.assert_array_equal(v, result[k], strict=True)
    for label, elements, negative in ZERO_TIES.get(name, ()):
        result[label] = result[label].copy()
        for element in elements:
            assert result[label][element] == 0, (name, label, element)
            result[label][element] = -0.0 if negative else 0.0
    return [result[v.name] for v in g.graph.output], [
        [result[label] for label in node.output if label] for node in g.graph.node]


def compare(want, got, style):
    want = np.asarray(want)
    if got["dtype"] != want.dtype.name or got["shape"] != list(want.shape):
        return False
    if tensor(want) == got:
        return True
    actual = np.frombuffer(bytes.fromhex(got["bytes"]), want.dtype).reshape(want.shape)
    if want.dtype.kind != "f" or style == "exact":
        return False
    if want.dtype == np.float16:
        # NumPy's sequence of half intermediates can differ by one ulp.
        try:
            np.testing.assert_array_max_ulp(want, actual, maxulp=1)
            return True
        except AssertionError:
            return False
    return bool(np.allclose(want, actual, atol=2.e-6, rtol=2.e-6, equal_nan=True))


def check(item):
    name, graph, feeds, result = item
    onnx.checker.check_model(graph)
    public, steps = reference(name, graph, feeds, result)
    blob = graph.SerializeToString(deterministic=True)
    _, code = binary(args, blob)
    actual = invoke(args, code, [feeds[v.name] for v in graph.graph.input])
    data = json.loads(actual.stdout) if not actual.returncode else {}
    ops = [n.op_type for n in graph.graph.node]
    style = "math" if set(ops) & {"Exp", "Log", "Sin", "Cos", "Erf", "Sigmoid", "Softmax", "Tanh",
                                 "Sqrt", "Pow", "BatchNormalization"} else "exact"
    expected = dict(public=list(map(tensor, public)), trace=[list(map(tensor, step)) for step in steps])
    observed = dict(public=data.get("outputs", []), trace=[s["results"] for s in data.get("trace", [])])
    failures = []
    if ops != [s["op"] for s in data.get("trace", [])]:
        failures.append("call-order")
    for n, (ref, obs) in enumerate(zip([*steps, public], [*observed["trace"], observed["public"]])):
        if len(ref) != len(obs):
            failures.append(f"result-count/{n}")
        for i, (x, y) in enumerate(zip(ref, obs)):
            if not compare(x, y, style):
                failures.append(f"result/{n}/{i}")
    return dict(id=name, ops=ops,
                **evidence(actual, code, [feeds[v.name] for v in graph.graph.input]),
                expected=digest(expected), observed=digest(observed), results=sum(map(len, steps)), outputs=len(public),
                style=style, code=actual.returncode, error=actual.stderr.decode()[:220], failures=failures,
                matched=not failures and actual.returncode == 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    cases = list(inputs())
    assert Counter(c[0].split("/")[0] for c in cases) == dict(typed=180, breadth=18, composed=19, min=2)
    assert {n.op_type for _, g, _, _ in cases for n in g.graph.node} == PROMISED
    with ThreadPoolExecutor(max_workers=6) as executor:
        rows = list(executor.map(check, cases))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failures = [r["id"] for r in rows if not r["matched"]]
    if failures or len({r["id"] for r in rows}) != len(cases):
        raise AssertionError(f"{len(failures)}/{len(rows)} historical IR execution mismatches, including {failures[:6]}")
