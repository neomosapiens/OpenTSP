"""Observe integer facts, rank and extents before IR-1 gets to consume them."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

from compiler_device_metadata import cases
from compiler_onnx_import_check import model, tensor
import compiler_shape_check as check


def inspect(name, graph, want, shapes):
    ir = check.import_model(graph)
    text = subprocess.check_output([args.opt, "--tsp-semantics"], input=ir, text=True)
    match = re.search(r'integer_values = \[(.*?)\]', text)
    assert match
    values = [list(map(int, line.split(", "))) for line in re.findall(r"array<i64: ([^>]*)>", match[1])]
    actual = {r[0]: r[1:] for r in values}
    assert len(actual) == len(values)
    got = check.get_shapes(text)
    return dict(id=name, source=sha256(graph.SerializeToString(deterministic=True)).hexdigest(),
                expected=want, observed=actual, expected_shapes=shapes, shapes=got,
                matched=want == actual and shapes == got)


def observations():
    for name, graph, examples in cases():
        names = ([t.name for t in graph.graph.input] + [t.name for t in graph.graph.initializer] +
                 [v for node in graph.graph.node for v in node.output])
        outputs = ReferenceEvaluator(graph).run(names, examples[0][0])
        want = {i: vec.reshape(-1).tolist() for i, vec in enumerate(outputs) if vec.dtype.kind == "i"}
        yield inspect(name, graph, want, {i: list(v.shape) for i, v in enumerate(outputs)})

    for op, pair, result in (("Div", ([-5, 7], [2]), [-2, 3]), ("Mul", ([1, 9], [-2]), [-2, -18]),
                             ("Add", ([4, 0], [3]), [7, 3]), ("Sub", ([2, 3], [-5]), [7, 8])):
        graph = model([h.make_node("Constant", [], ["left"], value_ints=pair[0]),
                       h.make_node("Constant", [], ["right"], value_ints=pair[1]),
                       h.make_node(op, ["left", "right"], ["value"]),
                       h.make_node(op, ["x", "right"], ["runtime"])],
                      [tensor("x", [2], T.INT64)], [tensor(k, [2], T.INT64) for k in ("value", "runtime")])
        yield inspect(op, graph, {1: pair[0], 2: pair[1], 3: result}, {0: [2], 1: [2], 2: [1], 3: [2], 4: [2]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = check.args = parser.parse_args()
    rows = list(observations())
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len(rows) == len({v["id"] for v in rows}) == 13
    failures = [v["id"] for v in rows if not v["matched"]]
    assert not failures, failures
