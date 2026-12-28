"""Composition regressions found during the feasibility experiments."""

import os
import tempfile
import unittest
from itertools import product

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator
from tspc.onnx import import_onnx


def model(nodes, inputs, outputs, constants=()):
    return h.make_model(
        h.make_graph(nodes, "joins", inputs, outputs, constants),
        opset_imports=[h.make_opsetid("", 18)],
    )


def joined(roles, constant=-1):
    inputs = [h.make_tensor_value_info("mask", T.BOOL, [1])]
    nodes = []
    constants = []
    names = []
    for i, runtime in enumerate(roles):
        dest = f"idx{i}"
        names.append(dest)
        if runtime:
            x = f"x{i}"
            inputs.append(h.make_tensor_value_info(x, T.FLOAT, [1, 4]))
            nodes.append(h.make_node("ArgMax", [x], [dest], axis=1, keepdims=0))
        else:
            constants.append(numpy_helper.from_array(np.array([constant - i], np.int64), dest))
    nodes.extend(
        [
            h.make_node("Concat", names, ["indices"], axis=0),
            h.make_node("Where", ["mask", "indices", names[-1]], ["chosen"]),
        ]
    )
    return model(
        nodes,
        inputs,
        [h.make_tensor_value_info(k, T.INT64, [3]) for k in ("indices", "chosen")],
        constants,
    )


class Compositions(unittest.TestCase):
    def test_repeated_symbols_bind_before_broadcast(self):
        def tensor(name, shape):
            return h.make_tensor_value_info(name, T.FLOAT, shape)

        graph = model(
            [h.make_node("Add", ["a", "b"], ["z"])],
            [tensor("a", ["N", "N"]), tensor("b", ["N", 1])],
            [tensor("z", ["N", "N"])],
        )
        self.assertEqual(import_onnx(graph, input_shapes={"b": [3, 1]}).input_shapes["a"], (3, 3))
        for shapes in ({"a": [3, 1]}, {"a": [3, 3], "b": [1, 1]}):
            with self.assertRaisesRegex(ValueError, "conflicting ONNX"):
                import_onnx(graph, input_shapes=shapes)

    def test_range_proof_requires_every_arm(self):
        for roles in product((0, 1), repeat=3):
            with self.subTest(roles=roles):
                self.assertEqual(import_onnx(joined(roles)).index_outputs, ("indices", "chosen"))
        for value in (2**31, -(2**31) - 1):
            with self.assertRaisesRegex(ValueError, "bounded I64"):
                import_onnx(joined((0, 1, 1), value))
        self.assertTrue(import_onnx(joined((0, 1, 1), 2**31 - 1)).index_outputs)
        self.assertTrue(import_onnx(joined((0, 1, 1), -(2**31))).index_outputs)

    @unittest.skipUnless(os.environ.get("TSPC_OPT"), "native and ISS required")
    def test_index_joins_retain_order_and_public_dtype(self):
        from tspc.loader import BundleLoader, DeploymentManifest, admit_cluster

        tools = [os.environ[k] for k in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")]
        for roles in product((0, 1), repeat=3):
            graph = joined(roles)
            program = import_onnx(graph)
            with self.subTest(roles=roles), tempfile.TemporaryDirectory() as directory:
                md = DeploymentManifest.read(
                    program.compile(
                        *tools,
                        work_dir=directory,
                        profile="mini",
                        chip_budget=3,
                        compilation_mode="functional",
                    )
                )
                topology = md.topology()
                cluster = BundleLoader(tools[2]).load(
                    admit_cluster(md, range(topology["chips"]), topology),
                    program.weights.__getitem__,
                )
                try:
                    for mask in (True, False):
                        feed = {"mask": np.array([mask])}
                        feed.update(
                            {
                                f"x{i}": np.eye(4, dtype=np.float32)[i : i + 1]
                                for i, runtime in enumerate(roles)
                                if runtime
                            }
                        )
                        ref = ReferenceEvaluator(graph).run(None, feed)
                        result = cluster.invoke_replica(0, feed)
                        self.assertGreater(result.cycles, 0)
                        for name, want in zip(("indices", "chosen"), ref, strict=True):
                            np.testing.assert_array_equal(result.outputs[name], want, strict=True)
                finally:
                    cluster.close()
