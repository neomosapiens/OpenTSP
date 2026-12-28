"""Check the independent expansion oracle against declared outputs and dynamic region visits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import warnings

from onnx import TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

import compiler_ir_evaluation as reference
from compiler_ir_evaluation import digest
from compiler_upstream_execution import equal, fingerprint, inventory, pack


def deterministic():
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    expanded = [c for c in entries if c[1] == "expanded"]
    assert len(expanded) == 1190
    result = [c for c in expanded if all(n.op_type != "RandomUniformLike" for n in c[2].graph.node)]
    assert len(result) == 1181
    return result


def inputs(graph, values):
    return {v.name: numpy_helper.to_array(x) if isinstance(x, TensorProto) else x
            for v, x in zip(graph.input, values, strict=True)}


def visits(graph, source, opsets):
    """Replay branch conditions separately. These loop bodies have no early exits."""
    for op in graph.node:
        region, count = None, 0
        attributes = {a.name: a for a in op.attribute}
        if op.op_type == "Loop":
            region, count = attributes["body"].g, int(source[op.input[0]])
        elif op.op_type == "Scan":
            arg = source[op.input[-1]]
            axis = attributes["scan_input_axes"].ints[-1] if "scan_input_axes" in attributes else 0
            region, count = attributes["body"].g, arg.shape[axis]
        elif op.op_type == "If":
            taken = "then_branch" if bool(source[op.input[0]].item()) else "else_branch"
            branch = attributes[taken].g
            inner = ReferenceEvaluator(branch, opsets=opsets).run(None, source, intermediate=True)
            yield from visits(branch, inner, opsets)
        for _ in range(count):
            for inner in region.node:
                assert inner.op_type not in ("Loop", "Scan", "If")
                yield inner
        yield op


def check(case):
    key, _, m, (feeds, expected) = case
    graph = m.graph
    feed = inputs(graph, feeds)
    raw = ReferenceEvaluator(m).run(None, feed, intermediate=True)
    want = [pack(v.type, a) for v, a in zip(graph.output, expected, strict=True)]
    flat = [pack(v.type, raw[v.name]) for v in graph.output]
    expected_calls = [(n.op_type, [r for r in n.output if r]) for n in visits(graph, raw, {d.domain: d.version for d in m.opset_import})]
    # The stock evaluator returns a flat dictionary. Keep it as a control for
    # scalar scan rank and compare every executed child to the source schedule.
    if hasattr(reference, "source_trace"):
        trace, actual = reference.source_trace(m, feed)
    else:
        actual = flat
        trace = [dict(op=n.op_type, names=[r for r in n.output if r],
                      results=[reference.tensor(raw[r]) for r in n.output if r and not isinstance(raw[r], list)])
                 for n in graph.node]
    observed_calls = [(t["op"], t["names"]) for t in trace]
    good = (expected_calls == observed_calls and all(len(t["results"]) == len(t["names"]) for t in trace)
            and equal(want, actual, False))
    return dict(id=key, source=digest(expected_calls), expected=digest(want), reference=digest(actual),
                stock_equal=equal(want, flat, False), visits=len(expected_calls), runtime=len(trace),
                kinds=dict(Counter(t["op"] for t in trace)), trace=digest(trace), matched=good)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rows = [check(c) for c in deterministic()]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    mismatch = [r["id"] for r in rows if not r["stock_equal"]]
    assert len(mismatch) == 12 and all("/test_range_" in k for k in mismatch)
    bad = [r for r in rows if not r["matched"]]
    assert not bad, f"{len(bad)}/{len(rows)} expanded source histories lost inner calls or returned the wrong output"
