"""Check decision boundaries and aggregation absent from the model fixtures."""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx import helper as h, numpy_helper as nh, TensorProto as T

import compiler_upstream_execution as direct
from compiler_onnx_import_check import tensor as port


def example(name, op, x, y, **attrs):
    def desc(key, value):
        t = T.STRING if value.dtype == object else h.np_dtype_to_tensor_dtype(value.dtype)
        return port(key, list(value.shape), t)
    xs = x if isinstance(x, list) else [x]
    names = [f"x{i}" for i in range(len(xs))]
    node = h.make_node(op, names, ["y"], domain="ai.onnx.ml", **attrs)
    graph = h.make_graph([node], name, [desc(k, a) for k, a in zip(names, xs)], [desc("y", y)])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("ai.onnx.ml", 5), h.make_opsetid("", 21)])
    onnx.checker.check_model(m, full_check=True)
    if name.startswith("ensemble/") and name.endswith("/0"):
        observed = ReferenceEvaluator(m).run(None, {"x0": xs[0]})[0]
        np.testing.assert_array_equal(y, observed)
    return name, "estimator", m, (xs, [y])


def examples():
    keys = np.array([0x7fc00523, 0, 0x3f800000, 0x7fa11b28, 0x3f800000], np.uint32).view(np.float32)
    yield example("nan-last", "LabelEncoder", keys, np.array(["nan", "unknown", "b", "nan", "b"], object),
                  keys_floats=[1., float("nan"), 1.], values_strings=["a", "nan", "b"], default_string="unknown")
    words = np.array(["why", "not", "中"], object)
    index = np.array([[-1, 0], [2, 2]], np.int64)
    yield example("string-record", "ArrayFeatureExtractor", [words, index], words[index.flatten()][None, :])
    f = np.float32

    def attr(a, dtype=f):
        return nh.from_array(np.array(a, dtype))

    x = np.array([[0], [1], [2], [np.nan]], f)
    for k, predicate in enumerate((np.less_equal, np.less, np.greater_equal, np.greater, np.equal, np.not_equal,
                                    lambda a, b: np.isin(a, [0, 2]))):
        for missing in (0, 1):
            truth = np.where(np.isnan(x), missing, predicate(x, 1))
            y = np.where(truth, f(.75), f(.25))
            attrs = dict(membership_values=attr([0, 2, np.nan])) if k == 6 else {}
            yield example(f"split/{k}/{missing}", "TreeEnsemble", x, y,
                          tree_roots=[0], n_targets=1, nodes_featureids=[0], nodes_modes=attr([k], np.uint8),
                          nodes_splits=attr([1]), nodes_trueleafs=[1], nodes_falseleafs=[1],
                          nodes_truenodeids=[0], nodes_falsenodeids=[1], nodes_missing_value_tracks_true=[missing],
                          leaf_targetids=[0, 0], leaf_weights=attr([.75, .25]), **attrs)

    x = np.array([[1], [-1]], f)
    rows = np.array([[[.25, .125], [0., .25]], [[.5, .25], [.25, 0.]]], f)
    # Each target gets two contributions. The mean counts all four roots.
    for agg, fn in enumerate((np.sum, np.sum, np.min, np.max)):
        y = fn(rows, axis=0)
        if agg == 0:
            y = y / 4
        for post in range(5 if agg == 1 else 1):
            result = y
            if post in (1, 3):
                e = np.exp(y)
                result = e / np.sum(e, axis=1, keepdims=True)
            elif post == 2:
                result = 1 / (1 + np.exp(-y))
            elif post == 4:
                result = np.vectorize(NormalDist().inv_cdf)(y).astype(f)
            yield example(f"ensemble/{agg}/{post}", "TreeEnsemble", x, result,
                          tree_roots=[0, 1, 2, 3], n_targets=2, nodes_featureids=[0] * 4,
                          nodes_modes=attr([3] * 4, np.uint8), nodes_splits=attr([0] * 4),
                          nodes_trueleafs=[1] * 4, nodes_falseleafs=[1] * 4,
                          nodes_truenodeids=[0, 1, 4, 5], nodes_falsenodeids=[2, 3, 6, 7],
                          leaf_targetids=[0, 1] * 4, leaf_weights=attr(rows.ravel()),
                          aggregate_function=agg, post_transform=post)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + k, required=True)
    direct.args = parser.parse_args()
    rows = [direct.check(case) for case in examples()]
    Path(direct.args.report).write_text(json.dumps(rows) + "\n")
    failures = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 24 and not failures, f"wrong estimator decisions or effects {failures}"
