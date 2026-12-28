"""Exercise element and tuple gather/scatter, batched addressing and ordered conflicts."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor
from compiler_upstream_execution import inventory, fingerprint

KINDS = {"GatherND", "GatherElements", "Scatter", "ScatterND", "ScatterElements"}


def cases():
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    for name, group, graph, (xs, ys) in entries:
        if group != "numeric" or graph.graph.node[0].op_type not in KINDS:
            continue
        feeds = {p.name: np.asarray(x) for p, x in zip(graph.graph.input, xs, strict=True)}
        result = {p.name: np.asarray(y) for p, y in zip(graph.graph.output, ys, strict=True)}
        indices = graph.graph.input[1].name
        tests = [(feeds, result, 0)]
        for i in (2**32, -(2**32)+1):
            bad = feeds[indices].copy()
            bad.flat[-1] = i
            tests.append(({**feeds, indices: bad}, result, 1))
        yield name, graph, tests

    data = np.arange(24, dtype=np.int64).reshape(3, 4, 2) + 2**40
    updates = np.arange(10, dtype=np.int64).reshape(5, 2) * 2**36 - 2**39
    nodes = [h.make_node("Add", ["base", "base"], ["table"]),
             h.make_node("ScatterND", ["table", "idx", "updates"], ["after"], reduction="add"),
             h.make_node("GatherND", ["after", "idx"], ["items"])]
    graph = model(nodes, [tensor("base", data.shape, T.INT64), tensor("idx", [5, 2], T.INT64),
                          tensor("updates", updates.shape, T.INT64)],
                  [tensor("items", updates.shape, T.INT64), tensor("after", data.shape, T.INT64)])
    tests = []
    for i in (0, -3, 2, -1, -4, 3, 2**32+1):
        index = np.array([[i, -2], [0, 2], [1, 0], [-2, 0], [2, 3]], np.int64)
        valid = -3 <= i < 3
        after = data + data
        values = np.zeros_like(updates)
        if valid:
            for coord, update in zip(index, updates, strict=True):
                after[tuple(coord)] += update
            values = after[tuple(index.T)]
        tests.append(({"base": data, "idx": index, "updates": updates}, {"items": values, "after": after},
                      int(not valid)))
    yield "composed", graph, tests


if __name__ == "__main__":
    inputs = list(cases())
    assert len(inputs) == 63 and sum(len(e[2]) for e in inputs) == 193
    run(inputs, {r[0] for r in inputs})
