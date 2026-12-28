"""Observe every callback and capture in a composed, multi-result StableHLO function."""
import argparse
import json
from pathlib import Path

import numpy as np

from compiler_ir_evaluation import tensor, digest
from compiler_structured_execution import lower, execute


MODEL = r"""module {
  func.func @main(%x: tensor<4xi64>, %updates: tensor<3xi64>, %indices: tensor<3x1xi64>,
                  %bias: tensor<i64>, %zero: tensor<i64>)
      -> (tensor<i64>, tensor<4xi64>, tensor<3xi64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>) {
    %mapped = "stablehlo.map"(%x) <{dimensions = array<i64: 0>}> ({
    ^bb0(%a: tensor<i64>):
      %v = stablehlo.add %a, %bias : tensor<i64>
      %m = stablehlo.multiply %a, %v : tensor<i64>
      stablehlo.return %m : tensor<i64>
    }) : (tensor<4xi64>) -> tensor<4xi64>
    %total = "stablehlo.reduce"(%mapped, %zero) <{dimensions = array<i64: 0>}> ({
    ^bb0(%a: tensor<i64>, %b: tensor<i64>):
      %r = stablehlo.add %a, %b : tensor<i64>
      stablehlo.return %r : tensor<i64>
    }) : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
    %windows = "stablehlo.reduce_window"(%mapped, %zero) <{window_dimensions = array<i64: 2>}> ({
    ^bb0(%a: tensor<i64>, %b: tensor<i64>):
      %r = stablehlo.add %a, %b : tensor<i64>
      stablehlo.return %r : tensor<i64>
    }) : (tensor<4xi64>, tensor<i64>) -> tensor<3xi64>
    %scatter = "stablehlo.scatter"(%mapped, %indices, %updates) <{scatter_dimension_numbers =
        #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
    ^bb0(%old: tensor<i64>, %new: tensor<i64>):
      %r = stablehlo.add %old, %new : tensor<i64>
      stablehlo.return %r : tensor<i64>
    }) : (tensor<4xi64>, tensor<3x1xi64>, tensor<3xi64>) -> tensor<4xi64>
    %chosen = "stablehlo.select_and_scatter"(%mapped, %windows, %zero) <{window_dimensions = array<i64: 2>}> ({
    ^bb0(%x0: tensor<i64>, %y0: tensor<i64>):
      %p = stablehlo.compare GE, %x0, %y0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%x1: tensor<i64>, %y1: tensor<i64>):
      %next = stablehlo.add %x1, %y1 : tensor<i64>
      stablehlo.return %next : tensor<i64>
    }) : (tensor<4xi64>, tensor<3xi64>, tensor<i64>) -> tensor<4xi64>
    %sorted:2 = "stablehlo.sort"(%x, %scatter) <{dimension = 0 : i64, is_stable = true}> ({
    ^bb0(%a0: tensor<i64>, %a1: tensor<i64>, %b0: tensor<i64>, %b1: tensor<i64>):
      %pred = stablehlo.compare LT, %a0, %a1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %pred : tensor<i1>
    }) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi64>, tensor<4xi64>)
    return %total, %mapped, %windows, %chosen, %sorted#0, %sorted#1 :
           tensor<i64>, tensor<4xi64>, tensor<3xi64>, tensor<4xi64>, tensor<4xi64>, tensor<4xi64>
  }
}"""


def reference(x, updates, indices, bias, zero):
    trace, calls = [], []

    def step(name, *outputs):
        trace.append(dict(op="stablehlo." + name, results=list(map(tensor, outputs))))

    def call(name, *values):
        calls.append(dict(name="stablehlo." + name, start=len(trace), inputs=list(map(tensor, values))))

    mapped = x * (x + bias)
    for a, r in zip(x, mapped):
        call("map", a)
        step("add", a + bias)
        step("multiply", r)
    step("map", mapped)
    acc = zero
    for v in mapped:
        call("reduce", acc, v)
        acc = acc + v
        step("add", acc)
    step("reduce", acc)
    windows = mapped[:-1] + mapped[1:]
    for i, w in enumerate(windows):
        call("reduce_window", zero, mapped[i])
        step("add", mapped[i])
        call("reduce_window", mapped[i], mapped[i + 1])
        step("add", w)
    step("reduce_window", windows)
    scatter = mapped.copy()
    for j, val in zip(indices.ravel(), updates):
        if 0 <= j < len(mapped):
            call("scatter", scatter[j], val)
            scatter[j] += val
            step("add", scatter[j])
    step("scatter", scatter)
    chosen = np.zeros_like(x)
    for i, w in enumerate(windows):
        call("select_and_scatter.select", mapped[i], mapped[i + 1])
        select = mapped[i] >= mapped[i + 1]
        step("compare", select)
        j = i if select else i + 1
        call("select_and_scatter.scatter", chosen[j], w)
        chosen[j] += w
        step("add", chosen[j])
    step("select_and_scatter", chosen)
    # Specify a stable comparison order, check the result independently.
    order = list(range(len(x)))
    for i in range(1, len(order)):
        j = i
        while j:
            l, r = order[j], order[j - 1]
            call("sort", x[l], x[r], scatter[l], scatter[r])
            step("compare", x[l] < x[r])
            if x[l] >= x[r]:
                break
            order[j], order[j - 1] = r, l
            j -= 1
    perm = np.argsort(x, kind="stable")
    assert list(perm) == order
    step("sort", x[perm], scatter[perm])
    return dict(trace=trace, arguments=calls,
                outputs=list(map(tensor, [acc, mapped, windows, chosen, x[perm], scatter[perm]])))


def check(key, values, indices, bias):
    feeds = [np.asarray(v, dtype=np.int64) for v in (values, [2, 3, -8], indices, bias, 0)]
    feeds[2] = feeds[2].reshape(-1, 1)
    want = reference(*feeds)
    row = dict(id=key, feeds=digest(list(map(tensor, feeds))), expected=digest(want),
               visits=len(want["trace"]), calls=len(want["arguments"]), matched=True)
    for mode in ("mandatory", "selected"):
        proc, d = execute(args, bc, feeds, mode)
        if proc.returncode:
            row[mode] = dict(exit=proc.returncode, error=proc.stderr.decode()[:260])
            row["matched"] = False
            continue
        trace = [{k: r[k] for k in ("op", "results")} for r in d["trace"]]
        have = dict(trace=trace, arguments=d.get("region_arguments", []), outputs=d["outputs"])
        valid = (have == want and d["level"] == 1 and d["mode"] == mode and
                 [r["node"] for r in d["dispatch"]] == [r["node"] for r in d["trace"]] and
                 all(mode == "selected" or not r["optional"] and r["provider"] == "mandatory" for r in d["dispatch"]))
        row[mode] = dict(exit=0, actual=digest(have), valid=valid, visits=len(trace),
                         calls=len(have["arguments"]), unequal=[k for k in want if want[k] != have[k]])
        row["matched"] &= valid
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "report", "evaluator"):
        parser.add_argument("--" + k, required=True)
    args = parser.parse_args()
    bc = lower(args, MODEL.encode(), "stablehlo")
    rows = [check("ordered", [1, 2, 3, 4], [0, 2, 3], 1),
            check("duplicates", [4, 2, -9, 2], [3, 3, 0], -3),
            check("ties", [2, 2, 2, 2], [4, -1, 1], 0),
            check("reverse", [5, 4, 3, 2], [2, 0, 9], -5)]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"nested arguments, values or observations missing {failed}"
