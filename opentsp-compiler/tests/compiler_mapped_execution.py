"""Execute scalar DAGs. Keep the population and numerical oracle outside the compiler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import tensor
from compiler_map_legalization import bindings
from compiler_onnx_import_check import model, tensor as port
from compiler_structured_execution import execute, lower


def cases():
    data = {"flag": np.array([[True], [False]]), "x": np.array([[7, 0, -3]]),
            "y": np.array([[4, -7, 3], [1, -2, -8]])}
    for identity, graph in bindings():
        dtype = identity.split("/")[1]
        feeds = {v.name: data[v.name].astype(bool if v.name == "flag" else dtype) for v in graph.graph.input}
        yield identity, graph, feeds, ["select", "sub", "mul", "add", "lt", "select", "copy"]
    graph = model([h.make_node("Softsign", ["x"], ["z"])], [port("x", [4])], [port("z", [4])], version=21)
    yield "helper", graph, {"x": np.array([-3, 0, 1, 7], np.float32)}, ["abs", "one", "add", "div"]


def population(records):
    # A generator and its own results can agree on the same omission.
    expected = {f"{v}/{ty}/{mask:03b}" for v, ty, mask in product(
        (18, 21), ("float16", "float32", "int32", "int64"), range(8))} | {"helper"}
    return len(records) == len(expected) and {r["id"] for r in records} == expected


def compare(case):
    identity, graph, feeds, instructions = case
    inputs = list(feeds.values())
    ref = ReferenceEvaluator(graph).run(None, feeds, intermediate=True)
    outputs = [tensor(ref[v.name]) for v in graph.graph.output]
    names = [node.op_type for node in graph.graph.node]
    results = [tensor(ref[n.output[0]]) for n in graph.graph.node]
    helper = identity == "helper"
    values = ([tensor(abs(feeds["x"])), tensor(np.float32(1)), tensor(1 + abs(feeds["x"])), outputs[0]]
              if helper else results)
    bc = lower(args, graph.SerializeToString(deterministic=True))
    row = dict(id=identity, expected=dict(ops=names, trace=results, outputs=outputs, helpers=values), matched=True)
    for mode in ("mandatory", "selected"):
        proc, data = execute(args, bc, inputs, mode)
        row[mode] = dict(exit=proc.returncode, error=proc.stderr.decode()[:200], observations=data)
        trace, dispatch = data.get("trace", []), data.get("dispatch", [])
        use_fast = mode == "selected" and "/float32/" in identity
        providers = ["contiguous-add" if op == "add" and use_fast else "mandatory" for op in instructions]
        row["matched"] &= (data.get("mode") == mode and data.get("level") == 1 and data.get("outputs") == outputs
                           and [t["op"] for t in trace] == names
                           and [t["results"] for t in trace] == [[t] for t in results]
                           and [t["opcode"] for t in dispatch] == instructions
                           and [t["step"] for t in dispatch] == (list(range(4)) if helper else [0] * 7)
                           and [t["node"] for t in dispatch] == ([trace[0]["node"]] * 4 if helper else
                                                                [t["node"] for t in trace])
                           and [t["result"] for t in dispatch] == values
                           and [t["provider"] for t in dispatch] == providers
                           and [t["optional"] for t in dispatch] ==
                           [mode == "selected" and op == "add" for op in instructions])
    if helper:
        proc, _ = execute(args, bc, inputs, "mandatory", fault="optional:2")
        row["poison"] = dict(exit=proc.returncode, reason=proc.stderr.decode()[:200])
        row["matched"] &= (proc.returncode == 1 and not proc.stdout and
                           b"disabled provider contiguous-add at step 2" in proc.stderr)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(compare, cases()))
    Path(args.report).write_text(json.dumps(records) + "\n")
    assert population(records) and not population([r for r in records if r["id"] != "21/int64/011"])
    assert not population([*records, records[-1]])
    bad = [r["id"] for r in records if not r["matched"]]
    if bad:
        raise AssertionError(f"{len(bad)}/65 structured map or nested dispatch mismatches, including {bad[:4]}")
