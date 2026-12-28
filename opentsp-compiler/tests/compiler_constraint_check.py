"""Invocation shape propagation through nonlocal symbol constraints and schemas."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import compiler_shape_check as check
from compiler_onnx_import_check import model, tensor


def verify(name, graph, args, shapes, error=None):
    source = check.import_model(graph)
    return check.compare(name, source, [(i, v) for i, v in enumerate(args) if v is not None],
                         None if error else dict(enumerate(shapes)), issue=error)


def backward():
    # Dependent inputs are independent SSA definitions. The only route
    # from the final concat back to the first transpose is via M and P.
    for depth in (1, 2, 7):
        symbols = [f"N{i}" for i in range(depth + 1)]
        feeds = [tensor("x" + s, [s, 3]) for s in symbols]
        nodes = [h.make_node("Transpose", ["x" + symbols[-1]], ["r"])]
        outputs = [tensor("r", [3, None])]
        for i in reversed(range(depth)):
            dest = "derived" + str(i)
            nodes.append(h.make_node("Concat", ["x" + symbols[i]] * 2, [dest], axis=0))
            outputs.append(tensor(dest, [symbols[i+1], 3]))
        graph = model(nodes, feeds, outputs)
        for n in (0, 1, 3, 11):
            actual = [np.empty((n, 3))]
            for _ in range(depth):
                actual.append(np.concatenate([actual[-1]] * 2, axis=0))
            shapes = [list(v.shape) for v in (*actual, actual[-1].T, *reversed(actual[1:]))]
            result = verify(f"late-{depth}-{n}", graph, [[n, 3]], shapes)
            if 'rule = "concat"' in result:
                check.rows[-1].update(matched=False, error="stale unresolved guard")
        verify(f"contradiction-{depth}", graph, [[3, 3]] + [None] * (depth-1) + [[1, 3]],
               None, "contradicts semantic transfer")


def specialize():
    x = tensor("x", ["B", "Y", "X"])
    w = tensor("w", ["X", "D"])
    shapes = [None, None, None]
    pipeline = model([
        h.make_node("MatMul", ["x", "w"], ["a"]),
        h.make_node("Relu", ["a"], ["b"]),
        h.make_node("Transpose", ["b"], ["t"], perm=[1, 0, 2]),
        h.make_node("Split", ["t"], ["first", "second", "tail"], axis=-1, num_outputs=3),
        h.make_node("Mul", ["first", "second"], ["s"]),
        h.make_node("ReduceSum", ["s", "axes"], ["sum"], keepdims=0),
    ], [x, w], [tensor("sum", [None]), tensor("tail", shapes)], [h.make_tensor("axes", T.INT64, [2], [0, 2])])
    for n, y, z, d in ((1, 3, 2, 9), (0, 4, 7, 8), (2, 0, 5, 6), (4, 3, 0, 5)):
        left, right = np.zeros((n, y, z)), np.zeros((z, d))
        a = left @ right
        b = np.maximum(0, a)
        t = b.transpose(1, 0, 2)
        step = -(-d // 3)
        parts = np.split(t, [step, step*2], axis=2)
        s = parts[0] * parts[1]
        wanted = [list(v.shape) for v in (left, right, np.array([0, 2]), a, b, t, *parts, s, s.sum((0, 2)))]
        verify(f"projection-{n}", pipeline, wanted[:2], wanted)
    for n, height, width in ((1, 5, 4), (3, 9, 7)):
        graph = model([
            h.make_node("Conv", ["x", "w"], ["c"], strides=[2, 1], pads=[1, 0, 1, 0]),
            h.make_node("MaxPool", ["c"], ["pool", "idx"], kernel_shape=[2, 2]),
            h.make_node("Flatten", ["pool"], ["matrix"]),
        ], [tensor("x", ["N", 3, "H", "W"]), tensor("w", [4, 3, 3, 2])],
            [tensor("matrix", [None, None]), tensor("idx", [None]*4, T.INT64)])
        c = [n, 4, (height+1)//2, width-1]
        pool = [n, 4, c[2]-1, c[3]-1]
        inp = [[n, 3, height, width], [4, 3, 3, 2]]
        verify(f"vision-{n}", graph, inp[:1], [*inp, c, pool, pool, [n, int(np.prod(pool[1:]))]])


def metadata(kind):
    indices = [2, 0, 1] if kind == "initializer" else [-1, 0, -2]
    proto = (h.make_tensor("axes", T.INT64, [3], indices) if kind == "initializer"
             else nh.from_array(np.array(indices, np.int64), "axes"))
    if kind in ("initializer", "raw"):
        nodes, constants = [], [proto]
    else:
        attr = {"value": proto} if kind == "tensor" else {"value_ints": indices}
        nodes, constants = [h.make_node("Constant", [], ["axes"], **attr)], []
    graph = model([*nodes,
        h.make_node("Shape", ["x"], ["dims"]),
        h.make_node("Gather", ["dims", "axes"], ["rank_order"], axis=0),
        h.make_node("Identity", ["rank_order"], ["order"]),
        h.make_node("Reshape", ["x", "order"], ["y"], allowzero=1)
    ], [tensor("x", ["B", "Y", "X"])],
        [tensor("y", [None]*3)], constants)
    for b in (0, 1, 7):
        x = np.empty((b, 4, 9))
        out = np.take(x.shape, indices)
        result = x.reshape(out)
        text = verify(f"live-reshape-{kind}-{b}", graph, [list(x.shape)], [list(x.shape), [3], [3], [3], [3], list(result.shape)])
        facts = re.search(r'integer_values = \[(.*?)\]', text)
        wanted = [[1, *indices], [2, *x.shape], [3, *out.tolist()], [4, *out.tolist()]]
        got = [list(map(int, row.split(", "))) for row in re.findall(r'array<i64: ([^>]*)>', facts[1] if facts else "")]
        if got != wanted or 'rule = "reshape-product"' in text:
            check.rows[-1].update(matched=False, expected_payload=wanted, payload=got)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    args.historical = False
    check.args = args
    check.rows = []
    backward()
    specialize()
    for kind in ("initializer", "raw", "tensor", "integers"):
        metadata(kind)
    args.report.write_text(json.dumps(check.rows, indent=2) + "\n")
    bad = [v["id"] for v in check.rows if not v["matched"]]
    if bad or len(check.rows) != 33:
        raise AssertionError(f"{len(bad)} of {len(check.rows)} incorrect nonlocal shape or value transfers: {bad}")
