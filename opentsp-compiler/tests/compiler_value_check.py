"""Value intervals under composition. Unknown arms must never narrow an index."""
import argparse
import itertools
import json
from pathlib import Path
import re
import subprocess

from onnx import helper as h, TensorProto as T

import compiler_shape_check as check
from compiler_onnx_import_check import model, tensor


def analyze(key, source, inputs, wanted, bounds, guarded):
    ir = check.import_model(source)
    opt = "--tsp-semantics"
    if inputs:
        opt += "=bind=" + ";".join(f"{i}:" + "x".join(map(str, dims)) for i, dims in inputs.items())
    output = subprocess.run([args.opt, opt], input=ir, text=True, capture_output=True)
    if output.returncode:
        raise AssertionError(f"valid {key} rejected: {output.stderr[:260]}")
    text = output.stdout
    got = check.get_shapes(text)
    match = re.search(r'\binteger_bounds = \[(.*?)\]', text)
    observed = {}
    if match:
        for triple in re.findall(r"array<i64: ([^>]*)>", match[1]):
            index, lo, hi = map(int, triple.split(", "))
            if index in observed or hi < lo:
                raise AssertionError("duplicate or invalid interval")
            observed[index] = [lo, hi]
    guard_count = text.count('rule = "gather-index"')
    rows.append(dict(id=key, shapes=wanted, actual_shapes=got, bounds=bounds, actual_bounds=observed,
                     guards=guarded, actual_guards=guard_count, matched=got == wanted and bounds == observed
                     and guard_count == guarded))
    return text


def routing(join, cast, op, width):
    # All non-batch axes are independent symbolic extents until invocation.
    ins = [tensor("x", ["B", "D"]), tensor("y", ["B", "E"]), tensor("table", [width, 3])]
    dim = {0: [2, width], 1: [2, width], 2: [width, 3]}
    if join == "Where":
        ins.append(tensor("mask", ["B"], T.BOOL))
        dim[3] = [2]
    calls, bounds = [], {}

    def push(node, dims, limit=None):
        i = len(ins) + len(calls)
        calls.append(node)
        dim[i] = dims
        if limit is not None:
            bounds[i] = [0, limit - 1]

    symbols = []
    for name in ("x", "y"):
        out = "arg" + name
        push(h.make_node(op, [name], [out], axis=-1, keepdims=0), [2], width)
        if cast:
            push(h.make_node("Cast", [out], ["cast" + name], to=T.INT32), [2], width)
            out = "cast" + name
        symbols.append(out)
    if join == "Where":
        push(h.make_node("Where", ["mask", *symbols], ["i"]), [2], width)
    else:
        push(h.make_node("Concat", [*symbols, symbols[0]], ["i"], axis=-1), [6], width)
    n = dim[len(ins) + len(calls) - 1][0]
    push(h.make_node("Gather", ["table", "i"], ["r"], axis=0), [n, 3])
    source = model(calls, ins, [tensor("r", [None, 3]), tensor("i", [None], T.INT32 if cast else T.INT64)])
    return analyze(f"{join}-{cast}-{op}-{width}", source, {0: [2, width], 1: [2, width]}, dim, bounds, 0)


def main():
    for params in itertools.product(("Where", "Concat"), (True, False), ("ArgMin", "ArgMax"), (1, 4, 13)):
        text = routing(*params)
    # Alter one bound without changing any type or use.
    if "integer_bounds" in text:
        mutant = re.sub(r"(integer_bounds = \[array<i64: \d+, 0, )12>", r"\g<1>11>", text, count=1)
        assert mutant != text
        proc = subprocess.run([args.opt], input=mutant, text=True, capture_output=True)
        if proc.returncode != 1 or "stale semantic facts" not in proc.stderr:
            raise AssertionError("undetected change to inferred integer bound")
    for join in ("Where", "Concat"):
        args_ = [tensor("x", [2, 4]), tensor("unknown", [2], T.INT64), tensor("table", [4])]
        calls = [h.make_node("ArgMax", ["x"], ["a"], axis=1, keepdims=0)]
        if join == "Where":
            args_.append(tensor("mask", [2], T.BOOL))
            calls.append(h.make_node("Where", ["mask", "a", "unknown"], ["i"]))
        else:
            calls.append(h.make_node("Concat", ["unknown", "a"], ["i"], axis=0))
        n, result = len(args_), 2 if join == "Where" else 4
        calls.append(h.make_node("Gather", ["table", "i"], ["out"]))
        dim = {0: [2, 4], 1: [2], 2: [4], n: [2], n+1: [result], n+2: [result]}
        if n == 4:
            dim[3] = [2]
        analyze(join + "-unknown", model(calls, args_, [tensor("out", [result])]), {}, dim, {n: [0, 3]}, 1)
    for width, keep in ((8, True), (256, False), (2**32 + 1, False)):
        source = model([h.make_node("ArgMax", ["x"], ["a"], axis=1),
                        h.make_node("Cast", ["a"], ["i"], to=T.INT8)],
                       [tensor("x", [1, width])], [tensor("i", [1, 1], T.INT8)])
        expected = {1: [0, width - 1]}
        if keep:
            expected[2] = expected[1]
        analyze(f"cast-i8-{width}", source, {}, {0: [1, width], 1: [1, 1], 2: [1, 1]}, expected, 0)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad:
        raise AssertionError(f"{len(bad)} incorrect shape or index transfers: {bad[:5]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    check.args = args
    rows = []
    main()
