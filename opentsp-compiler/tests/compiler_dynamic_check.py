"""Data-dependent rank, exact shape tensors, zero extents and ragged results."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import binary
from compiler_onnx_import_check import model, tensor
from compiler_index_execution import compare
import compiler_index_execution as validation
from compiler_shape_check import get_shapes


def verify(name, graph, feeds, steps, outputs, markers=(), shapes=None, dynamic=True):
    onnx.checker.check_model(graph)
    refs = ReferenceEvaluator(graph).run(None, feeds)
    for ref, v in zip(refs, outputs, strict=True):
        np.testing.assert_array_equal(ref, v, strict=True)
    text, bc = binary(args, graph.SerializeToString(deterministic=True))
    compare(name, bc, feeds.values(), steps, outputs)
    row = validation.rows[-1]
    if dynamic:
        option = "--tsp-semantics=bind=" + ";".join(
            f"{i}:" + "x".join(map(str, arr.shape)) for i, arr in enumerate(feeds.values()))
        text = subprocess.check_output([args.opt, option], input=bc).decode()
    row["missing"] = [token for token in markers if token not in text]
    actual = get_shapes(text)
    if shapes is not None:
        row["shapes"] = shapes
        row["observed_shapes"] = actual
        row["matched"] &= actual == shapes
    row["matched"] &= not row["missing"]


def reshapes():
    for dims, wanted in [((2, 3), [3, 2]), ((2, 3), [-1]), ((2, 3), [0, 1, -1]),
                         ((2, 0), [0, 0]), ((1, 1), []), ((0, 2), [2, -1])]:
        x = np.arange(np.prod(dims), dtype=np.float32).reshape(dims)
        s = np.array(wanted, np.int64)
        out = x.reshape(tuple(x.shape[i] if n == 0 else n for i, n in enumerate(wanted)))
        shape, size = np.array(out.shape, np.int64), np.array(out.size, np.int64)
        calls = [h.make_node("Reshape", ["x", "s"], ["r"]), h.make_node("Shape", ["r"], ["dims"]),
                 h.make_node("Size", ["r"], ["size"])]
        graph = model(calls, [tensor("x", ["A", "B"]), tensor("s", ["R"], T.INT64)],
                      [tensor("size", [], T.INT64), tensor("dims", [None], T.INT64)])
        verify(f"reshape-{dims}-{wanted}", graph, {"x": x, "s": s},
               [("Reshape", [out]), ("Shape", [shape]), ("Size", [size])], [size, shape],
               ['rule = "reshape-product"'], {0: list(dims), 1: [len(s)], 2: [-1]*len(s),
                                               3: [len(s)], 4: []})
    for invalid in ([7], [3, -1, -1], [-2], [2**62, 4]):
        _, bc = binary(args, graph.SerializeToString(deterministic=True))
        compare(f"bad-{invalid}", bc, [np.ones((2, 3), np.float32), np.array(invalid, np.int64)],
                [], [], issue="invalid Reshape")
    for dims in ((2, 3, 5), (2, 0, 5)):
        x = np.ones(dims, np.float32)
        # Produce the destination shape from data shape, a literal and Concat.
        calls = [h.make_node("Shape", ["x"], ["batch"], end=1),
                 h.make_node("Concat", ["batch", "rest"], ["s"], axis=0),
                 h.make_node("Reshape", ["x", "s"], ["y"])]
        graph = model(calls, [tensor("x", ["B", "R", "D"])], [tensor("y", [None, None])],
                      [nh.from_array(np.array([-1], np.int64), "rest")])
        y = x.reshape(2, -1)
        verify("computed-" + str(dims), graph, dict(x=x),
               [("Shape", [np.array([2], np.int64)]), ("Concat", [np.array([2, -1], np.int64)]),
                ("Reshape", [y])], [y], ["array<i64: 3, 2, -1>"],
               {0: list(dims), 1: [1], 2: [1], 3: [2], 4: list(y.shape)})


def ragged():
    graph = model([h.make_node("NonZero", ["x"], ["z"]), h.make_node("Shape", ["z"], ["dims"]),
                   h.make_node("Gather", ["dims", "which"], ["n"])],
                  [tensor("x", ["R", "C"])], [tensor("n", [], T.INT64), tensor("z", [2, None], T.INT64)],
                  [nh.from_array(np.array(1, np.int64), "which")])
    for index, x in enumerate([np.empty((0, 5)), np.zeros((2, 7)), np.eye(4),
                               np.array([[0, -3, 1], [1, 2, 0]]), np.ones((3, 5))]):
        x = x.astype(np.float32)
        z = np.array(np.nonzero(x), np.int64)
        dims, n = np.array(z.shape, np.int64), np.array(z.shape[1], np.int64)
        verify(f"nonzero-{index}", graph, dict(x=x), [("NonZero", [z]), ("Shape", [dims]), ("Gather", [n])],
               [n, z], ['rule = "valid-length"', f'capacity = {x.size} : i64'],
               {0: list(x.shape), 1: [], 2: [2, 0 if not x.size else -1], 3: [2], 4: []})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    validation.args, validation.rows = args, []
    reshapes()
    ragged()
    rows = validation.rows
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 17 or len({r["id"] for r in rows}) != 17:
        raise AssertionError(f"unresolved rank, shape tensor or ragged lengths on {len(bad)}/{len(rows)}: {bad[:3]}")
