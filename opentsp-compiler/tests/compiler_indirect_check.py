"""Nonlocal dimension refinements through aliases of sequence contents."""
import argparse
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h

import compiler_shape_check as check
from compiler_onnx_import_check import model, tensor


def verify(order, deep, size):
    inputs = [tensor("a", ["A", 3]), tensor("b", ["B", 3])]
    bind = h.make_node("Concat", ["a", "a"], ["binding"], axis=0)
    steps = [h.make_node("SequenceConstruct", ["a", "b", "a"], ["list"])]
    source = "list"
    if deep:
        steps.extend([h.make_node("SequenceInsert", [source, "b"], ["more"]),
                      h.make_node("Optional", ["more"], ["box"]),
                      h.make_node("OptionalGetElement", ["box"], ["items"])])
        source = "items"
    steps.extend([h.make_node("SequenceAt", [source, "one"], ["chosen"]),
                  h.make_node("ConcatFromSequence", [source], ["joined"], axis=0),
                  h.make_node("Transpose", ["chosen"], ["transposed"]),
                  h.make_node("Shape", ["joined"], ["shape"])])
    nodes = [bind, *steps] if order == "early" else [*steps, bind]
    outputs = [tensor("joined", [None, 3]), tensor("transposed", [3, None]),
               tensor("shape", [2], T.INT64), tensor("binding", ["B", 3])]
    graph = model(nodes, inputs, outputs, [h.make_tensor("one", T.INT64, [], [1])])
    values = {"a": np.zeros([size, 3]), "one": np.array(1, dtype=np.int64)}
    values["binding"] = values["b"] = np.concatenate([values["a"]] * 2)
    items = [values["a"], values["b"], values["a"]]
    if deep:
        items.append(values["b"])
    values.update(chosen=items[1], joined=np.concatenate(items), transposed=items[1].T)
    values["shape"] = np.array(values["joined"].shape)
    labels = ["a", "b", "one", *(n.output[0] for n in nodes)]
    shapes = {i: list(values[label].shape) for i, label in enumerate(labels) if label in values}
    name = f"{order}-{'wrapped' if deep else 'direct'}-{size}"
    ir = check.import_model(graph)
    payload = ", ".join(map(str, [labels.index("shape"), *values["shape"]]))
    result = check.compare(name, ir, [(0, [size, 3])], shapes, markers=[f"array<i64: {payload}>"])
    if 'rule = "concat"' in result:
        check.rows[-1].update(matched=False, stale_guard=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    args.historical = False
    check.args, check.rows = args, []
    for order in ("early", "late"):
        for wrap in (False, True):
            for size in (0, 1, 5):
                verify(order, wrap, size)
    args.report.write_text(json.dumps(check.rows, indent=2) + "\n")
    bad = [v["id"] for v in check.rows if not v["matched"]]
    if bad or len(check.rows) != 12:
        raise AssertionError(f"{len(bad)} stale container read results, guards or metadata: {bad}")
