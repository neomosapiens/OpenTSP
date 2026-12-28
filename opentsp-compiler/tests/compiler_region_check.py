"""Compare selected IR region occurrences, carries and scan order to source histories."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

from compiler_ir_evaluation import binary
from compiler_onnx_import_check import model, tensor
import compiler_index_execution as validation


def setup(graph, rules):
    onnx.checker.check_model(graph)
    ir, bc = binary(args, graph.SerializeToString(deterministic=True))
    return bc, [rule for rule in rules if f'rule = "{rule}"' not in ir]


def run(name, fixture, feeds, steps, expected, issue=None):
    bc, missing = fixture
    validation.compare(name, bc, feeds, steps, expected, issue=issue)
    validation.rows[-1]["missing_guards"] = missing
    validation.rows[-1]["matched"] &= not missing


def branch():
    # The invalid Gather is legal to leave unevaluated, including when its
    # result has a different shape from the selected branch.
    g = h.make_graph([h.make_node("Gather", ["x", "idx"], ["g"])], "else",
                     [], [tensor("g", [3])])
    p = h.make_graph([h.make_node("Add", ["x", "x"], ["p"])], "then", [], [tensor("p", [2])])
    graph = model([h.make_node("If", ["take"], ["v"], then_branch=p, else_branch=g),
                   h.make_node("Shape", ["v"], ["dims"])],
                  [tensor("take", [], T.BOOL), tensor("x", [2]), tensor("idx", [3], T.INT64)],
                  [tensor("v", [None]), tensor("dims", [1], T.INT64)])
    fixture = setup(graph, ["select-branch"])
    x = np.array([3, -7], np.float32)
    for take, bad in [(False, False), (True, True), (False, True)]:
        idx = np.array([100 if bad else 1, 0, -1], np.int64)
        values = [np.array(take), x, idx]
        name = f"branch-{take}-{bad}"
        if bad and not take:
            run(name, fixture, values, [], [], "Gather index outside axis")
            continue
        y = x + x if take else x[idx]
        shape = np.array(y.shape, np.int64)
        run(name, fixture, values, [("Add" if take else "Gather", [y]), ("If", [y]), ("Shape", [shape])], [y, shape])


def loop():
    def arm(kind):
        return h.make_graph([h.make_node(kind, ["carry", "delta"], ["z"])], kind, [], [tensor("z", [2])])
    body = h.make_graph([
        h.make_node("If", ["positive"], ["next"], then_branch=arm("Add"), else_branch=arm("Sub")),
        h.make_node("Less", ["iter", "stop"], ["again"]),
        h.make_node("Identity", ["next"], ["sample"])], "body",
        [tensor("iter", [], T.INT64), tensor("active", [], T.BOOL), tensor("carry", [2])],
        [tensor("again", [], T.BOOL), tensor("next", [2]), tensor("sample", [2])])
    graph = model([h.make_node("Loop", ["trips", "start", "x"], ["y", "scan"], body=body)],
                  [tensor("trips", [], T.INT64), tensor("start", [], T.BOOL), tensor("x", [2]),
                   tensor("delta", [2]), tensor("positive", [], T.BOOL), tensor("stop", [], T.INT64)],
                  [tensor("scan", [None, 2]), tensor("y", [2]), tensor("x", [2])])
    fixture = setup(graph, ["select-branch", "loop-carry"])
    for trips, start, stop in [(0, True, 10), (3, False, 10), (4, True, 0), (5, True, 2), (3, True, 9)]:
        for positive in (False, True):
            x, delta = np.array([1, 2], np.float32), np.array([-2, 3], np.float32)
            feeds = [np.array(trips, np.int64), np.array(start), x, delta, np.array(positive), np.array(stop, np.int64)]
            y, snapshots, trace = x, [], []
            for i in range(min(trips, stop + 1) if start else 0):
                y = y + delta if positive else y - delta
                snapshots.append(y)
                trace.extend([("Add" if positive else "Sub", [y]), ("If", [y]),
                              ("Less", [np.array(i < stop)]), ("Identity", [y])])
            history = np.asarray(snapshots, np.float32).reshape(-1, 2)
            trace.append(("Loop", [y, history]))
            run(f"loop-{trips}-{start}-{stop}-{positive}", fixture, feeds, trace, [history, y, x])


def growth():
    body = h.make_graph([h.make_node("Identity", ["cond"], ["next_cond"]),
                         h.make_node("Concat", ["a", "delta"], ["next"], axis=0)], "grow",
                        [tensor("step", [], T.INT64), tensor("cond", [], T.BOOL), tensor("a", [None])],
                        [tensor("next_cond", [], T.BOOL), tensor("next", [None])])
    graph = model([h.make_node("Loop", ["trips", "", "x"], ["y"], body=body)],
                  [tensor("trips", [], T.INT64), tensor("x", [None]), tensor("delta", [1])],
                  [tensor("y", [None])])
    fixture = setup(graph, ["loop-carry"])
    for n in (0, 1, 4):
        x, delta = np.empty(0, np.float32), np.array([3], np.float32)
        y, steps = x, []
        for _ in range(n):
            y = np.append(y, delta)
            steps.extend([("Identity", [np.asarray(True)]), ("Concat", [y])])
        run(f"grow-{n}", fixture, [np.array(n, np.int64), x, delta], [*steps, ("Loop", [y])], [y])


def scan():
    for rev_in in (0, 1):
        for rev_out in (0, 1):
            body = h.make_graph([h.make_node("Sub", ["state", "slice"], ["s"]),
                                 h.make_node("Identity", ["s"], ["o"])], "body",
                                [tensor("state", [2]), tensor("slice", [2])], [tensor("s", [2]), tensor("o", [2])])
            graph = model([h.make_node("Scan", ["a", "x"], ["z", "ys"], body=body, num_scan_inputs=1,
                                       scan_input_axes=[1], scan_output_axes=[-1],
                                       scan_input_directions=[rev_in], scan_output_directions=[rev_out])],
                          [tensor("a", [2]), tensor("x", [2, "N"])], [tensor("z", [2]), tensor("ys", [2, "N"])])
            fixture = setup(graph, ["scan-order"])
            for n in (0, 3):
                a = np.array([10, 20], np.float32)
                x = np.arange(2*n, dtype=np.float32).reshape(2, n)
                z, steps, history = a, [], np.empty_like(x)
                for i in range(n):
                    z = z - x[:, n - 1 - i if rev_in else i]
                    history[:, n - 1 - i if rev_out else i] = z
                    steps.extend([("Sub", [z]), ("Identity", [z])])
                run(f"scan-{rev_in}-{rev_out}-{n}", fixture, [a, x], [*steps, ("Scan", [z, history])], [z, history])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    validation.args, validation.rows = args, []
    branch()
    loop()
    growth()
    scan()
    rows = validation.rows
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 24 or len({r["id"] for r in rows}) != 24:
        raise AssertionError(f"missing or incorrect region traces on {len(bad)}/{len(rows)}: {bad[:5]}")
