"""The ai.onnx.ml estimators on the device, with the expected values of the reference suites."""

import os
import tempfile
import unittest

import numpy as np
from onnx import helper as h

import compiler_feature_execution
import compiler_predictors
from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def program(steps, inputs, version):
    nodes, results, expected = [], [], {}
    for i, (op, uses, attrs, outputs) in enumerate(steps):
        ports = [f"v{i}_{j}" for j in range(len(outputs))]
        nodes.append(h.make_node(op, uses, ports, domain="ai.onnx.ml", **attrs))
        results += [compiler_feature_execution.value(n, x) for n, x in zip(ports, outputs)]
        expected.update(zip(ports, outputs))
    ports = [compiler_feature_execution.value(f"x{i}", x) for i, x in enumerate(inputs)]
    graph = h.make_graph(nodes, "g", ports, results)
    opsets = [h.make_opsetid("", 21), h.make_opsetid("ai.onnx.ml", version)]
    return h.make_model(graph, opset_imports=opsets, ir_version=10), expected


class Estimators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("TSPC_OPT"):
            raise AssertionError("missing required native OpenTSP tool environment variable: TSPC_OPT")

    def check(self, steps, inputs, version=3, profile="mini", **options):
        model, expected = program(steps, inputs, version)
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_onnx(model, work_dir=folder, config=DeploymentConfig(profile=profile), **options)
            with load(bundle) as run:
                got = run.invoke({f"x{i}": x for i, x in enumerate(inputs)}).outputs
        for name, want in expected.items():
            self.assertEqual(got[name].shape, want.shape, name)
            if want.dtype.kind == "f":
                np.testing.assert_allclose(got[name], want, rtol=4e-6, atol=2e-7, err_msg=name)
            else:
                np.testing.assert_array_equal(got[name], want, err_msg=name)

    def group(self, *prefixes):
        for name, inputs, steps in compiler_predictors.fixtures():
            if name.startswith(prefixes):
                with self.subTest(name):
                    self.check(steps, inputs)

    def test_linear(self):
        self.group("linear", "binary")

    def test_support_vectors(self):
        self.group("svm")

    def test_tree_predicates(self):
        self.group("trees")

    def test_tree_aggregates(self):
        self.group("aggregate")

    def test_features(self):
        for name, inputs, steps in compiler_feature_execution.fixtures():
            if name not in ("maps", "strings", "zip_strings", "zip_int64s"):  # not tensors
                with self.subTest(name):
                    self.check(steps, inputs, string_capacity=8)

    def test_equal_categories(self):
        x = np.array([[2, 8, 5]], np.float32)
        self.check([("OneHotEncoder", ["x0"], dict(cats_int64s=[8, 2, 8]),
                     [np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 0]]], np.float32)])], [x])

    def test_pairs_of_three_classes(self):
        x = np.array([[1, 3], [1, -1], [2, 0], [0, 0], [-1, 2]], np.float32)
        vectors = np.array([[1, 0], [0, 2], [-1, 1], [2, 2]], np.float32)
        coef = np.array([[1, -.5, .25, 2], [.5, 1, -1, -.25]], np.float32)
        rho, sizes = [.5, -.25, .75], [1, 2, 1]
        kernel, start = x @ vectors.T, np.cumsum([0, *sizes])
        margins, votes = [], np.zeros((len(x), 3), int)
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
                m = kernel[:, a] @ coef[j - 1, a] + kernel[:, b] @ coef[i, b] + np.float32(rho[len(margins)])
                votes[np.arange(len(x)), np.where(m > 0, i, j)] += 1
                margins.append(m)
        labels = np.array(["a", "b", "c"], object)
        attrs = dict(coefficients=coef.ravel().tolist(), rho=rho, support_vectors=vectors.ravel().tolist(),
                     vectors_per_class=sizes, classlabels_strings=labels.tolist())
        self.check([("SVMClassifier", ["x0"], attrs, [labels[votes.argmax(1)], np.stack(margins, 1)])], [x],
                   string_capacity=4)

    def test_forest_with_several_weights_in_a_leaf(self):
        # Two trees of different depth. One leaf has two weights and another has none.
        x = np.array([[0, 5], [2, 5], [2, -5], [np.nan, 0]], np.float64)
        tree = dict(nodes_treeids=[0, 0, 0, 0, 0, 3], nodes_nodeids=[0, 1, 2, 3, 4, 0],
                    nodes_featureids=[0, 0, 1, 0, 0, 0], nodes_values=[1., 0., 0., 0., 0., 0.],
                    nodes_modes=["BRANCH_LT", "LEAF", "BRANCH_GT", "LEAF", "LEAF", "LEAF"],
                    nodes_truenodeids=[1, 0, 3, 0, 0, 0], nodes_falsenodeids=[2, 0, 4, 0, 0, 0],
                    n_targets=2, target_treeids=[0, 0, 0, 3], target_nodeids=[1, 1, 3, 0],
                    target_ids=[0, 1, 1, 0], target_weights=[1., 2., 4., .5])
        total = np.array([[1.5, 2], [.5, 4], [.5, 0], [.5, 0]], np.float32)
        least = np.array([[.5, 2], [.5, 4], [.5, 0], [.5, 0]], np.float32)
        for profile in ("mini", "ref"):
            for rule, want in (("SUM", total), ("AVERAGE", total / 2), ("MIN", least)):
                with self.subTest(rule, profile=profile):
                    step = ("TreeEnsembleRegressor", ["x0"], dict(tree, aggregate_function=rule), [want])
                    self.check([step], [x], profile=profile)

    def votes(self, weights, mode, slot=0, labels=(3, 8), **extra):
        """A tree whose two leaves vote for one class."""
        return dict(nodes_treeids=[0, 0, 0], nodes_nodeids=[0, 1, 2], nodes_featureids=[0, 0, 0],
                    nodes_values=[1., 0., 0.], nodes_modes=["BRANCH_LT", "LEAF", "LEAF"], nodes_truenodeids=[1, 0, 0],
                    nodes_falsenodeids=[2, 0, 0], class_treeids=[0, 0], class_nodeids=[1, 2], class_ids=[slot, slot],
                    class_weights=weights, classlabels_int64s=list(labels), post_transform=mode, **extra)

    def test_two_classes_with_the_votes_of_one(self):
        x = np.array([[0], [2]], np.float32)
        logistic = lambda v: np.array([[1 / (1 + np.exp(s)), 1 / (1 + np.exp(-s))] for s in v], np.float32)
        cases = {
            "probability": (([.2, .7], "NONE"), {}, [3, 8], np.array([[.8, .2], [.3, .7]], np.float32)),
            "margin": (([-1.5, .3], "LOGISTIC"), {}, [3, 8], logistic([-1.5, .3])),
            "margin and base": (([-1.5, .3], "LOGISTIC"), dict(base_values=[-.5]), [3, 3], logistic([-2., -.2])),
        }
        for name, (tree, extra, labels, scores) in cases.items():
            for profile in ("mini", "ref"):
                with self.subTest(name, profile=profile):
                    self.check([("TreeEnsembleClassifier", ["x0"], self.votes(*tree, **extra),
                                 [np.array(labels, np.int64), scores])], [x], profile=profile)
        # The reference evaluator and ONNX Runtime contradict each other here.
        for name, (tree, extra) in {
            "negative votes without a transform": (([-1.5, .3], "NONE"), {}),
            "softmax": (([-1.5, .3], "SOFTMAX"), {}),
            "votes for the second class": (([.2, .7], "NONE"), dict(slot=1)),
            "one label": (([.2, .7], "NONE"), dict(labels=[5])),
            "two bases": (([-1.5, .3], "LOGISTIC"), dict(base_values=[.1, .2])),
        }.items():
            with self.subTest(name), self.assertRaisesRegex(CompilationError, "has no device form"):
                width = len(extra.get("labels", (0, 0)))
                self.check([("TreeEnsembleClassifier", ["x0"], self.votes(*tree, **extra),
                             [np.zeros(2, np.int64), np.zeros((2, width), np.float32)])], [x])

    def test_transforms_and_wide_inputs(self):
        x = np.array([[2**30 + 1, 3], [-7, 0]], np.int64)
        self.check([("Scaler", ["x0"], dict(offset=[2.**30, 1.], scale=[1., .5]),
                     [np.array([[1, 1], [-7 - 2.**30, -.5]], np.float32)])], [x])
        s = np.array([[0, 1], [0, 0]], np.float32)
        share = np.stack([s[:, 0] * np.exp(-s.max(1)), np.where(s[:, 1] > 0, 1, 0)], 1)
        want = np.array([share[0] / share[0].sum(), [.5, .5]], np.float32)
        self.check([("LinearRegressor", ["x0"], dict(coefficients=[1., 0., 0., 1.], targets=2,
                                                     post_transform="SOFTMAX_ZERO"), [want])], [s])

    def test_forms_without_a_definition_are_refused(self):
        x = np.array([[1, 2]], np.float32)
        cases = {
            "regress_linear": ("LinearRegressor", ["x0"], dict(coefficients=[1., 1.], post_transform="PROBIT"), [x[:, :1]]),
            "encode_categories": ("OneHotEncoder", ["x0"], dict(cats_int64s=[1, 2], zeros=0),
                                  [np.eye(2, dtype=np.float32)[None]]),
        }
        for name, step in cases.items():
            with self.subTest(name), self.assertRaisesRegex(CompilationError, name + ".* has no device form"):
                self.check([step], [x])


if __name__ == "__main__":
    unittest.main()
