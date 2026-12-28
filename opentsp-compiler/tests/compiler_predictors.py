"""Direct ONNX ML prediction oracles with explicit inputs, order and labels."""
import numpy as np

from compiler_feature_execution import arguments, run
import json


def transform(x, method):
    if method == "LOGISTIC":
        return 1 / (1 + np.exp(-x))
    if method == "SOFTMAX":
        p = np.exp(x - x.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    assert method == "NONE"
    return x


def fixtures():
    x = np.array([[1, 3], [1, -1], [2, 0], [0, 0]], "f")
    labels = np.array([42, 19, 66], np.int64)
    strings = np.array(["left", "middle", "right"], object)
    w = np.array([[1, 0], [0, 2], [-1, 2]], "f")
    b = np.array([1, 0, 3], "f")
    scores = x @ w.T + b
    for mode in ("NONE", "LOGISTIC", "SOFTMAX"):
        a = dict(coefficients=w.flatten().tolist(), intercepts=b.tolist(), post_transform=mode)
        expected = transform(scores, mode)
        yield "linear/" + mode, [x], [
            ("LinearRegressor", ["x0"], dict(a, targets=3), [expected]),
            ("LinearClassifier", ["x0"], dict(a, classlabels_strings=strings.tolist()),
             [strings[expected.argmax(1)], expected])]
    y = x[:, 0] - x[:, 1]
    pair = np.column_stack([-y, y])
    yield "binary", [x], [("LinearClassifier", ["x0"], dict(coefficients=[1., -1.], intercepts=[0.],
                                 classlabels_ints=[4, 9]), [np.where(y > 0, 9, 4).astype(np.int64), pair])]
    z = x @ w.T + np.float32(.5)
    yield "svm/linear", [x], [
        ("SVMClassifier", ["x0"], dict(coefficients=w.flatten().tolist(), classlabels_ints=labels.tolist(),
                                      rho=[.5]), [labels[z.argmax(1)], z]),
        ("SVMRegressor", ["x0"], dict(coefficients=[1., -1.], rho=[.5]), [(y + .5)[:, None]])]
    sv = np.array([[1., 0.], [0., 2.]], "f")
    weights = np.array([.5, -1.], "f")
    for kind in ("LINEAR", "POLY", "SIGMOID", "RBF"):
        product = x @ sv.T
        kernel = {"LINEAR": product, "POLY": (.25 * product + 1.)**2,
                  "SIGMOID": np.tanh(.25 * product + 1.),
                  "RBF": np.exp(-.25 * ((x[:, None] - sv)**2).sum(2))}[kind]
        pred = kernel @ weights + np.float32(.25)
        a = dict(coefficients=weights.tolist(), rho=[.25], kernel_type=kind, kernel_params=[.25, 1., 2.],
                 support_vectors=sv.flatten().tolist())
        decisions = np.where(pred > 0., 4, 9).astype(np.int64)
        yield "svm/" + kind, [x], [
            ("SVMRegressor", ["x0"], dict(a, n_supports=2), [pred[:, None]]),
            ("SVMRegressor", ["x0"], dict(a, n_supports=2, one_class=1),
             [np.where(pred > 0., 1., -1.).astype("f")[:, None]]),
            ("SVMClassifier", ["x0"], dict(a, classlabels_ints=[4, 9], vectors_per_class=[1, 1]),
             [decisions, np.column_stack([-pred, pred])])]
    for mode, compare in [("LEQ", np.less_equal), ("LT", np.less), ("GTE", np.greater_equal),
                          ("GT", np.greater), ("EQ", np.equal), ("NEQ", np.not_equal)]:
        v = x.copy()
        v[-1, 1] = np.nan
        tree = dict(nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2], nodes_featureids=[1, 0, 0],
                    nodes_modes=["BRANCH_" + mode, "LEAF", "LEAF"], nodes_values=[0., 0., 0.],
                    nodes_truenodeids=[1, 0, 0], nodes_falsenodeids=[2, 0, 0],
                    nodes_missing_value_tracks_true=[1, 0, 0])
        left = compare(v[:, 1], 0) | np.isnan(v[:, 1])
        values = np.array([[0., 2., 0.], [0., 0., 3.]], "f")[np.logical_not(left).astype(int)]
        yield "trees/" + mode, [v], [
            ("TreeEnsembleClassifier", ["x0"], dict(tree, classlabels_int64s=labels.tolist(),
                class_treeids=[0, 0], class_nodeids=[1, 2], class_ids=[1, 2], class_weights=[2., 3.]),
                [labels[values.argmax(1)], values]),
            ("TreeEnsembleRegressor", ["x0"], dict(tree, n_targets=1, target_treeids=[0, 0],
                target_nodeids=[1, 2], target_ids=[0, 0], target_weights=[4., -1.], base_values=[1.]),
                [np.where(left, 5., 0.).astype("f")[:, None]])]
    for aggregate, pred in (("AVERAGE", .5), ("MIN", -2.), ("MAX", 3.), ("SUM", 1.)):
        tree = dict(nodes_treeids=[0, 1], nodes_nodeids=[0, 0], nodes_featureids=[0, 0],
                    nodes_modes=["LEAF", "LEAF"], nodes_values=[0., 0.], nodes_truenodeids=[0, 0],
                    nodes_falsenodeids=[0, 0], n_targets=1, target_treeids=[0, 1], target_nodeids=[0, 0],
                    target_ids=[0, 0], target_weights=[3., -2.], aggregate_function=aggregate)
        yield "aggregate/" + aggregate, [x], [
            ("TreeEnsembleRegressor", ["x0"], tree, [np.full((4, 1), pred, np.float32)])]


if __name__ == "__main__":
    args = arguments()
    rows = [run(args, f"ml{v}/" + name, inputs, steps, v, precise=False)
            for v in (1, 3) for name, inputs, steps in fixtures()]
    args.report.write_text(json.dumps(rows) + "\n")
    assert len(rows) == len({r["id"] for r in rows}) == 38
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"incorrect predictor stages or decisions in {len(failed)} models {failed[:4]}"
