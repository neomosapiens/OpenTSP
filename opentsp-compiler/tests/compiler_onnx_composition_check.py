"""Turn every eligible opset 18/21 source example into an internal producer.

Each output becomes a pair of loop-carried dependencies rather than a graph
output. No value_info is added for the original producer. The loop body
returns each argument and the loop runs once. The original value types are
the independent reference for the added consumer positions.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h

from compiler_onnx_import_check import tensor
from compiler_onnx_population import expected_nodes, observe, population, reconcile


def carry(source):
    graph = source.graph
    initial = list(graph.output)
    if not initial:
        raise ValueError("empty source output list")
    uses = [*reversed(initial), *initial]
    prefix = "__composition_"
    if prefix.encode() in graph.SerializeToString():
        raise ValueError("source name collision")
    del graph.output[:]
    i = tensor(prefix + "iteration", [], T.INT64)
    c = tensor(prefix + "predicate", [], T.BOOL)
    n = prefix + "trip"
    graph.node.append(h.make_node("Constant", [], [n], value=h.make_tensor(n, T.INT64, [], [1])))
    formals = []
    for position, actual in enumerate(uses):
        arg = deepcopy(actual)
        arg.name = prefix + "arg" + str(position)
        result = deepcopy(actual)
        result.name = prefix + "out" + str(position)
        formals.append(arg)
        graph.output.append(result)
    body = h.make_graph([], "carry", [i, c, *formals], [c, *formals])
    graph.node.append(h.make_node("Loop", [n, "", *(v.name for v in uses)],
                                  [v.name for v in graph.output], body=body))
    onnx.checker.check_model(source)
    return len(initial)


def chain(source):
    # Force information to travel backward across several calls. No
    # control-flow metadata, gradient input dtype or model ID is an oracle.
    graph = source.graph
    intermediates = [v.name for v in graph.output]
    outer = deepcopy(graph.output[0])
    del graph.output[:]
    for i, name in enumerate(intermediates):
        for j in range(3):
            result = f"__internal_{i}_{j}"
            graph.node.append(h.make_node("Identity", [name], [result]))
            name = result
        intermediates[i] = name
    outer.name = "__result"
    graph.node.append(h.make_node("Sum", intermediates, [outer.name]))
    graph.output.append(outer)
    onnx.checker.check_model(source)


def selection():
    sources, _, inventory = population()
    inputs, counts = {}, {}
    for name, (blob, _) in sources.items():
        if not name.startswith(("opset18/", "opset21/")):
            continue
        m = onnx.load_model_from_string(blob)
        counts[name] = carry(m)
        versions = {row.domain: row.version for row in m.opset_import}
        inputs[name] = m.SerializeToString(deterministic=True), list(expected_nodes(m.graph, versions))
    if Counter(k.split("/", 1)[0] for k in inputs) != {"opset18": 1498, "opset21": 1678}:
        raise AssertionError("incomplete upstream composition set")
    for name, (blob, _) in sources.items():
        if not name.startswith(("opset18/simple/test_gradient_", "opset21/simple/test_gradient_")):
            continue
        m = onnx.load_model_from_string(blob)
        chain(m)
        versions = {row.domain: row.version for row in m.opset_import}
        inputs["chain/" + name] = m.SerializeToString(deterministic=True), list(expected_nodes(m.graph, versions))
    if len(inputs) != 3180:
        raise AssertionError("missing chain cases")
    return inputs, counts, inventory


def main(args):
    inputs, counts, inventory = selection()
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda item: observe(args.driver, item), inputs.items()))
    issues = reconcile(rows, inputs, inventory)
    report = {"control_source_results": sum(counts.values()), "control_consumer_positions": 2 * sum(counts.values()),
              "rows": rows, "problems": issues}
    args.report.write_text(json.dumps(report, sort_keys=True) + "\n")
    if issues:
        for row in rows:
            if row["status"] != "accepted":
                print(row["id"], row.get("diagnostic", row["status"])[:200])
        raise AssertionError(f"{len(issues)} ONNX composition failures, including {issues[:4]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt")
    p.add_argument("--report", required=True, type=Path)
    main(p.parse_args())
