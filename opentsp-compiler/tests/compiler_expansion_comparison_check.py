"""Controls for the independent local and whole-graph comparisons."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

import compiler_expanded_execution as checker
from compiler_ir_evaluation import source_trace, tensor


def model():
    def port(name, dtype=T.FLOAT):
        return h.make_tensor_value_info(name, dtype, [1])
    graph = h.make_graph([h.make_node("Exp", ["x"], ["a"]),
                          h.make_node("Identity", ["a"], ["b"]),
                          h.make_node("Greater", ["b", "limit"], ["c"]),
                          h.make_node("Add", ["b", "offset"], ["d"])],
                         "decisions", [port("x"), port("limit"), port("offset")],
                         [port("c", T.BOOL), port("d")])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)])


def cases():
    source = model()
    onnx.checker.check_model(source, full_check=True)
    feeds = dict(x=np.array([1], np.float32), limit=np.array([2], np.float32),
                 offset=np.array([32], np.float32))
    baseline, _ = source_trace(source, feeds)
    yield "unmodified", source, feeds, baseline, True
    rounded = deepcopy(baseline)
    v = np.exp(feeds["x"])
    neighbor = np.nextafter(v, np.float32(np.inf))
    assert not np.array_equal(v, neighbor) and np.array_equal(v + feeds["offset"], neighbor + feeds["offset"])
    rounded[0]["results"] = rounded[1]["results"] = [tensor(neighbor)]
    yield "permitted-exp-rounding-copied-exactly", source, feeds, rounded, True
    corrupted = deepcopy(rounded)
    corrupted[1]["results"] = baseline[1]["results"]
    yield "one-ulp-copy-fault-restoring-reference", source, feeds, corrupted, False
    dropped = rounded[:1] + rounded[2:]
    yield "missing-intermediate", source, feeds, dropped, False
    changed = deepcopy(baseline)
    changed[0]["results"] = changed[1]["results"] = [tensor(v + 1)]
    yield "out-of-contract-arithmetic", source, feeds, changed, False
    crossing = dict(feeds, limit=v)
    decision = deepcopy(rounded)
    decision[2]["results"] = [tensor(neighbor > v)]
    yield "locally-true-but-globally-changed-branch", source, crossing, decision, False
    decision[2]["results"] = [tensor(v > v)]
    yield "globally-equal-but-locally-false-predicate", source, crossing, decision, False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    rows = []
    for key, graph, x, trace, want in cases():
        baseline, _ = source_trace(graph, x)
        data = {"trace": trace}
        if hasattr(checker, "verify_history"):
            rejected = checker.verify_history(graph, x, baseline, data)
        else:
            rejected = checker.differences(baseline, data)
        rows.append(dict(id=key, expected=want, accepted=not rejected, diagnostics=rejected,
                         matched=want == (not rejected)))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    wrong = [r["id"] for r in rows if not r["matched"]]
    assert not wrong, f"incorrect movement or predicate verdicts {wrong}"
