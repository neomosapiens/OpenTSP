"""Exercise the independent scalar inventory and inspect ordered decomposition results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import tensor
from compiler_scalar_legalization import chain
from compiler_structured_execution import execute, lower


def inputs(name, graph):
    for i, field in enumerate(graph.graph.input):
        dtype = h.tensor_dtype_to_np_dtype(field.type.tensor_type.elem_type)
        if field.name in ("lo", "hi"):
            yield np.array(-0.5 if field.name == "lo" else 0.875, dtype=dtype)
            continue
        values = [-2.5, -0.25, 0.5, 1.5]
        if name in ("Acos", "Asin", "Atanh"):
            values = [-0.75, -0.25, 0, 0.75]
        if name in ("Acosh", "Sqrt", "Log"):
            values = [1, 2, 3, 4]
        if name in ("IsNaN", "IsInf"):
            values = [np.nan, np.inf, -np.inf, 0.5]
        if dtype.kind == "u":
            values = [0xffffffff, 0x80000000, 42, 7] if not i else [3, 31, 0, 2]
        elif dtype.kind == "b":
            values = [True, True, False, False] if not i else [False, True, False, True]
        elif i:
            values = [2, 3, -1, 0.5] if i % 2 == 1 else [2.5, -1.5, 2, -0.75]
        yield np.array([values], dtype=dtype)


def expected(case):
    name, graph, terms = case
    feeds = list(inputs(name, graph))
    data = {key.name: value for key, value in zip(graph.graph.input, feeds, strict=True)}
    result, = ReferenceEvaluator(graph).run(None, data)
    x = feeds[0]
    helpers = []
    if name == "HardSwish":
        helpers = [np.clip(x / 6 + .5, 0, 1)]
    elif name == "Softsign":
        helpers = [np.abs(x), np.float32(1), 1 + np.abs(x)]
    elif name == "Mish":
        soft = np.log1p(np.exp(x))
        helpers = [soft, np.tanh(soft)]
    elif name == "Reciprocal":
        helpers = [np.float32(1)]
    elif name == "Clip/3":
        helpers = [np.maximum(x, feeds[1])]
    elif "/" in name and not name.startswith("Clip/") and len(feeds) > 1:
        reducer = {"Sum": np.add, "Mean": np.add, "Max": np.maximum, "Min": np.minimum}[name.split("/")[0]]
        prev = x
        for y in feeds[1:]:
            prev = reducer(prev, y)
            helpers.append(prev)
        if not name.startswith("Mean"):
            helpers.pop()
    assert len(helpers) + 1 == len(terms), name
    return feeds, [*helpers, result]


def same(actual, value):
    value = np.asarray(value)
    if actual == tensor(value):
        return True
    if actual.get("dtype") != value.dtype.name or actual.get("shape") != list(value.shape) or value.dtype.kind != "f":
        return False
    other = np.frombuffer(bytes.fromhex(actual["bytes"]), dtype=value.dtype).reshape(value.shape)
    return bool(np.allclose(other, value, atol=2e-6, rtol=2e-6, equal_nan=True))


def check(case):
    name, graph, terms = case
    feeds, values = expected(case)
    code = lower(args, graph.SerializeToString(deterministic=True))
    row = dict(id=name, expected=list(map(tensor, values)), matched=True)
    for mode in ("mandatory", "selected"):
        p, result = execute(args, code, feeds, mode)
        dispatch = result.get("dispatch", [])
        row[mode] = dict(exit=p.returncode, observations=result, error=p.stderr.decode()[:260])
        row["matched"] &= (result.get("mode") == mode and len(result["outputs"]) == 1
                           and same(result["outputs"][0], values[-1])
                           and [d["opcode"] for d in dispatch] == [op for op, refs in terms]
                           and all(same(d["result"], v) for d, v in zip(dispatch, values, strict=True))
                           and (mode == "selected" or all(not d["optional"] for d in dispatch)))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(check, chain()))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 86 or len(set(r["id"] for r in rows)) != 86:
        raise AssertionError(f"{len(bad)} scalar execution mismatches, including {bad[:7]}")
