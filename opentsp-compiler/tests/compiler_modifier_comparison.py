"""Separate permitted score arithmetic from exact movement across a region edge."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h

from compiler_expanded_execution import verify_history
from compiler_ir_evaluation import source_trace, tensor
from compiler_onnx_import_check import tensor as port


def example():
    shape = [1] * 4
    def block(key):
        return h.make_graph([h.make_node("Identity", ["s"], ["out"])], key,
                            [port("s", shape)], [port("out", shape)])
    node = h.make_node("FlexAttention", ["x", "x", "x"], ["o"], domain="ai.onnx.preview",
                       score_mod=block("scores"), prob_mod=block("probabilities"))
    graph = h.make_graph([node], "test", [port("x", shape)], [port("o", shape)])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("ai.onnx.preview", 1), h.make_opsetid("", 21)])
    onnx.checker.check_model(model, full_check=True)
    return model, {"x": np.ones(shape, np.float32)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "report"):
        parser.add_argument("--" + k, required=True)
    args = parser.parse_args()
    model, feed = example()
    trace, _ = source_trace(model, feed)
    assert [r["op"] for r in trace] == ["Identity", "Identity", "FlexAttention"]
    original = tensor(feed["x"])
    rounded = tensor(np.nextafter(feed["x"], np.float32(2)))
    rows = []
    for key in ("exact", "rounded", "restored", "missing", "duplicate", "late", "wrong", "swapped"):
        regions = [dict(name=n, start=i, inputs=[original]) for i, n in enumerate(["score_mod", "prob_mod"])]
        data = dict(trace=deepcopy(trace), region_arguments=regions)
        if key in ("rounded", "restored"):
            regions[0]["inputs"] = [rounded]
            if key == "rounded":
                data["trace"][0]["results"] = [rounded]
        if key == "missing":
            regions.pop()
        if key == "duplicate":
            regions.append(regions[1])
        if key == "late":
            regions[1]["start"] = 2
        if key == "wrong":
            regions[0]["inputs"] = [tensor(2 * feed["x"])]
        if key == "swapped":
            regions.reverse()
        errors = verify_history(model, feed, trace, data)
        expected = key in ("exact", "rounded")
        rows.append(dict(id=key, accepted=not errors, expected=expected, matched=expected == (not errors),
                         diagnostics=errors[:2]))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"unverified modifier input or incorrect exact movement {failed}"
