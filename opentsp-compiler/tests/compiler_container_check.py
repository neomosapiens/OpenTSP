"""Verify nested ONNX values, optional absence and reused function bodies."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

from compiler_ir_evaluation import binary, digest, evidence, tensor, invoke
from compiler_onnx_import_check import model, tensor as port
from compiler_shape_check import get_shapes


def observe(name, graph, feeds, steps, expected, shapes, members=None, reject=None, sensitive=()):
    onnx.checker.check_model(graph)
    text, code = binary(args, graph.SerializeToString(deterministic=True))
    bind = ";".join(f"{i}:" + "x".join(map(str, x.shape)) for i, x in enumerate(feeds))
    checked = subprocess.run([args.opt, "--tsp-semantics=bind=" + bind], input=code, capture_output=True)
    actual = get_shapes(checked.stdout.decode()) if not checked.returncode else {}
    declared = all(actual.get(i) == dims for i, dims in shapes.items())
    membership = re.search(r'container_values = \[(.*?)\]', text)
    contents = [list(map(int, item.split(", "))) for item in re.findall(
        r'array<i64: ([^>]*)>', membership[1] if membership else "")]
    marked = set(map(int, re.findall(r'sensitive = true, value = (\d+) : i64', text)))
    control = set(sensitive) <= marked
    if members:
        control &= members == contents
        # Change a member without changing the length, type or operand list.
        if name == "sequence-0":
            original = "array<i64: 4, 0, 1, 0>"
            start = text.find("container_values = ")
            corrupt = text[:start] + text[start:].replace(original, "array<i64: 4, 0, 0, 1>", 1)
            result = subprocess.run([args.opt], input=corrupt, capture_output=True, text=True)
            control &= result.returncode == 1 and "stale semantic facts" in result.stderr
    run = invoke(args, code, feeds)
    expected_trace = dict(outputs=expected, trace=steps)
    got = {}
    if run.returncode == 0:
        parsed = json.loads(run.stdout)
        got = dict(outputs=parsed["outputs"], trace=[r["results"] for r in parsed["trace"]])
    error = run.stderr.decode()[:280]
    matched = run.returncode == 1 and reject in error if reject else expected_trace == got
    rows.append(dict(id=name, **evidence(run, code, feeds), expected=reject or digest(expected_trace), observed=digest(got), error=error,
                     shapes=shapes, inferred=actual, containers=members, actual=contents, control=control,
                     missing_sensitive=sorted(set(sensitive) - marked),
                     matched=matched and declared and control))


def sequences():
    nodes = [h.make_node("SequenceConstruct", ["a", "b", "a"], ["s"]),
             h.make_node("SequenceErase", ["s", "first"], ["short"]),
             h.make_node("SequenceInsert", ["short", "b"], ["long"]),
             h.make_node("Optional", ["long"], ["wrapped"]),
             h.make_node("OptionalHasElement", ["wrapped"], ["exists"]),
             h.make_node("OptionalGetElement", ["wrapped"], ["unwrapped"]),
             h.make_node("SequenceLength", ["unwrapped"], ["count"]),
             h.make_node("SequenceAt", ["unwrapped", "i"], ["picked"]),
             h.make_node("ConcatFromSequence", ["unwrapped"], ["joined"], axis=0)]
    g = model(nodes, [port("a", ["N", 2]), port("b", ["M", 2]), port("i", [], T.INT64)],
              [port("joined", [None, 2]), port("picked", [None, 2]), port("exists", [], T.BOOL),
               port("count", [], T.INT64), h.make_tensor_sequence_value_info("s", T.FLOAT, [None, 2])],
              [h.make_tensor("first", T.INT64, [], [0])])
    for j, (n, m, i) in enumerate(((0, 2, -1), (3, 0, -2), (2, 3, 0), (3, 3, 1), (2, 3, -3), (1, 2, 3))):
        a = np.arange(2*n, dtype=np.float32).reshape(n, 2)
        b = -np.arange(2*m, dtype=np.float32).reshape(m, 2)
        x, y = tensor(a), tensor(b)
        start = dict(sequence=[x, y, x])
        short = dict(sequence=[y, x])
        long = dict(sequence=[y, x, y])
        opt = dict(optional=long)
        exists = tensor(True)
        length = tensor(np.int64(3))
        trace = [[start], [short], [long], [opt], [exists], [long], [length]]
        shapes = {0: [n, 2], 1: [m, 2], 8: [], 10: [], 11: [n if n == m else -1, 2], 12: [n+2*m, 2]}
        members = [[4, 0, 1, 0], [5, 1, 0], [6, 1, 0, 1], [7, 6], [9, 1, 0, 1]]
        bad = i >= 3
        picked = None if bad else long["sequence"][i]
        joined = tensor(np.concatenate([b, a, b], axis=0))
        observe(f"sequence-{j}", g, [a, b, np.array(i, np.int64)], trace + [[picked], [joined]],
                [joined, picked, exists, length, start], shapes, members, "sequence index out of range" if bad else None, (2,))

    g = model([h.make_node("Optional", [], ["none"], type=h.make_tensor_type_proto(T.FLOAT, [2])),
               h.make_node("OptionalHasElement", ["none"], ["flag"])],
              [port("x", [2])], [port("flag", [], T.BOOL), port("x", [2])])
    x = np.array([1., -1.], np.float32)
    observe("absent", g, [x], [[dict(optional=None)], [tensor(False)]],
            [tensor(False), tensor(x)], {0: [2], 2: []}, [[1]])


    g = model([h.make_node("SequenceEmpty", [], ["empty"], dtype=T.FLOAT),
               h.make_node("SequenceInsert", ["empty", "x"], ["one"]),
               h.make_node("SequenceErase", ["one"], ["none"]),
               h.make_node("SequenceLength", ["none"], ["len"])],
              [port("x", [2])], [port("len", [], T.INT64)])
    observe("removed", g, [x], [[dict(sequence=[])], [dict(sequence=[tensor(x)])], [dict(sequence=[])],
                               [tensor(np.int64(0))]], [tensor(np.int64(0))], {4: []}, [[1], [2, 0], [3]])
    g = model([h.make_node("Optional", [], ["none"], type=h.make_tensor_type_proto(T.FLOAT, [2])),
               h.make_node("OptionalGetElement", ["none"], ["out"])],
              [port("x", [2])], [port("out", [2])])
    observe("empty-read", g, [x], [], [], {0: [2]}, [[1]], "empty optional")


    for pos in (-1, 0, 1):
        g = model([h.make_node("SequenceConstruct", ["x", "y"], ["s"]),
                   h.make_node("ConcatFromSequence", ["s"], ["out"], new_axis=1, axis=pos)],
                  [port("x", ["N", 2]), port("y", ["N", 2])], [port("out", [None]*3)])
        a = np.arange(6, dtype=np.float32).reshape(3, 2)
        b = a * 2
        stacked = np.stack([a, b], axis=pos)
        observe(f"stack-{pos}", g, [a, b], [[dict(sequence=[tensor(a), tensor(b)])], [tensor(stacked)]],
                [tensor(stacked)], {3: list(stacked.shape)}, [[2, 0, 1]])


def calls():
    function = h.make_function("fn.local", "Pair", ["a", "b"], ["sum", "diff"],
                               [h.make_node("Add", ["a", "b"], ["sum"]),
                                h.make_node("Sub", ["a", "b"], ["diff"])], [h.make_opsetid("", 18)])
    def pair(a, b, left, right):
        return h.make_node("Pair", [a, b], [left, right], domain="fn.local")
    g = model([pair("x", "one", "s", "d"), pair("y", "one", "t", "r"), pair("t", "r", "", "delta")],
              [port("x", [None, 2]), port("y", [None, 2]), port("one", [1, 2])],
              [port(name, [None, 2]) for name in ("delta", "s", "d", "t", "r")], functions=[function])
    g.opset_import.append(h.make_opsetid("fn.local", 1))
    for n, m in ((3, 4), (0, 3), (4, 1), (2, 0)):
        x = np.arange(2*n, dtype=np.float32).reshape(n, 2)
        y = np.arange(2*m, dtype=np.float32).reshape(m, 2) - 7
        z = np.array([[2., -3.]], np.float32)
        s, d, t, r = x+z, x-z, y+z, y-z
        steps = [[s], [d], [s,d], [t], [r], [t,r], [t+r], [t-r], [t-r]]
        observe(f"function-{n}-{m}", g, [x, y, z], [list(map(tensor, t)) for t in steps],
                list(map(tensor, (t-r,s,d,t,r))), {3: [n,2], 4: [n,2], 5: [m,2], 6: [m,2], 7: [m,2]})


    comparison = h.make_function("fn.local", "Before", ["a", "b"], ["earlier"],
        [h.make_node("Less", ["a", "b"], ["earlier"])], [h.make_opsetid("", 18)])
    g = model([h.make_node("Before", ["x", "y"], ["r"], domain="fn.local")],
              [port("x", [], T.INT64), port("y", [], T.INT64)], [port("r", [], T.BOOL)], functions=[comparison])
    g.opset_import.append(h.make_opsetid("fn.local", 1))
    yes = tensor(True)
    observe("callee-precision", g, [np.int64(-1), np.int64(0)], [[yes], [yes]], [yes], {2: []},
            sensitive=(0, 1, 3, 4, 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    sequences()
    calls()
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 17:
        raise AssertionError(f"{len(bad)} failed sequence, optional or function observations: {bad}")
