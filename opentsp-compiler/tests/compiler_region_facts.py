"""Check joined shape and index contracts at both sides of a region."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import onnx
from onnx import helper as h, TensorProto as T

from compiler_onnx_import_check import model, tensor
from compiler_shape_check import get_shapes


def infer(source, name, bindings):
    blob = source.SerializeToString(deterministic=True)
    onnx.checker.check_model(source)
    ir = subprocess.check_output([args.driver, "--format=onnx"], input=blob)
    p = subprocess.run([args.opt, "--tsp-semantics=bind=" + bindings], input=ir, capture_output=True)
    if p.returncode:
        raise AssertionError(f"valid {name} rejected: {p.stderr[:240]}")
    return p.stdout.decode()


def join(unknown):
    def arm(key, computed):
        if computed:
            node = h.make_node("ArgMax", [key], ["v"], axis=1, keepdims=0)
        else:
            node = h.make_node("Identity", [key], ["v"])
        return h.make_graph([node], "arm", [], [tensor("v", [None], T.INT64)])
    other = tensor("y", ["B"], T.INT64) if unknown else tensor("y", ["B", 5])
    source = model([h.make_node("If", ["take"], ["idx"], then_branch=arm("x", True),
                                else_branch=arm("y", not unknown)),
                    h.make_node("Gather", ["table", "idx"], ["r"])],
                   [tensor("take", [], T.BOOL), tensor("x", ["B", 4]), other, tensor("table", [5])],
                   [tensor("r", [None]), tensor("idx", [None], T.INT64)])
    data = infer(source, "branch", "1:3x4")
    bounds = re.search(r'integer_bounds = \[(.*?)\]', data)
    shapes = get_shapes(data)
    actual = dict(shape=shapes.get(4), consumers=shapes.get(7),
                  interval=bool(bounds and "array<i64: 4, 0, 4>" in bounds[1]),
                  check='rule = "gather-index"' in data)
    expected = dict(shape=[3], consumers=[3], interval=not unknown, check=unknown)
    rows.append(dict(id=f"branch-unknown-{unknown}", expected=expected, actual=actual, matched=actual == expected))


def repeated():
    # A non-invariant length must not leak into the loop result or its consumers.
    body = h.make_graph([h.make_node("Identity", ["c"], ["a"]),
                         h.make_node("Concat", ["s", "tail"], ["b"], axis=0)], "body",
                        [tensor("i", [], T.INT64), tensor("c", [], T.BOOL), tensor("s", [None])],
                        [tensor("a", [], T.BOOL), tensor("b", [None])])
    source = model([h.make_node("Loop", ["trips", "", "seed"], ["value"], body=body),
                    h.make_node("Shape", ["value"], ["shape"])],
                   [tensor("trips", [], T.INT64), tensor("seed", ["S"]), tensor("tail", [1])],
                   [tensor("value", [None]), tensor("shape", [1], T.INT64)])
    text = infer(source, "growth", "1:2")
    expected = dict(initial=[2], result=[-1], axis=[-1], contract=True)
    shapes = get_shapes(text)
    actual = dict(initial=shapes[1], result=shapes[3], axis=shapes[6],
                  contract='rule = "loop-carry"' in text and "carries = 1 : i64" in text)
    rows.append(dict(id="growth", expected=expected, actual=actual, matched=expected == actual))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    join(False)
    join(True)
    repeated()
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r for r in rows if not r["matched"]]
    if bad:
        raise AssertionError(f"{len(bad)} missing or unsound region transfer contracts including {bad[0]}")
