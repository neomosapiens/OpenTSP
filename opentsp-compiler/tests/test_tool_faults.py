"""What a caller learns when a tool refuses, crashes or hangs, and what a sequence of images costs."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.coordinator import invoke_tool
from tspc.deployment import load
from tspc.evaluation import evaluate
from tspc.pipeline import compile_onnx


def model(nodes, inputs, outputs, declared=()):
    ports = [[h.make_tensor_value_info(*v) for v in group] for group in (inputs, outputs, declared)]
    graph = h.make_graph(nodes, "g", ports[0], ports[1], value_info=ports[2])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


class ToolFaults(unittest.TestCase):
    def tool(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "tspc-tool"
        path.write_text("#!/bin/sh\n" + text)
        path.chmod(0o755)
        return str(path)

    def verdict(self, text):
        with self.assertRaises(CompilationError) as caught:
            invoke_tool([self.tool(text)], b"")
        return caught.exception

    def test_refusal_crash_and_time_limit(self):
        refusal = self.verdict("echo 'x:1:1: error: no form' >&2; exit 1\n")
        self.assertEqual(refusal.verdict, "PlanningUnresolved")
        self.assertIn("no form", refusal.reason)
        crash = self.verdict("echo 'Assertion failed' >&2; kill -ABRT $$\n")
        self.assertEqual(crash.verdict, "InvariantViolation")
        self.assertRegex(crash.reason, "defect in tspc-tool, stopped by signal 6: Assertion failed")
        with patch.dict(os.environ, TSPC_TOOL_SECONDS="0.2"):
            late = self.verdict("exec sleep 20\n")
        self.assertEqual(late.verdict, "PlanningUnresolved")
        self.assertIn("did not finish in 0.2 s", late.reason)


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("TSPC_OPT"):
            raise AssertionError("missing required native OpenTSP tool environment variable: TSPC_OPT")

    def test_result_without_a_declared_shape(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        cases = {
            "Pad": (["x", "p", "", "a"], [("p", T.INT64, [2]), ("a", T.INT64, [1])], dict(p=[1, 1], a=[1])),
            "CenterCropPad": (["x", "p"], [("p", T.INT64, [2])], dict(p=[2, 5])),
        }
        for op, (names, ports, feeds) in cases.items():
            nodes = [h.make_node(op, names, ["t"]), h.make_node("Identity", ["t"], ["y"])]
            for declared in ((), [("t", T.FLOAT, [2, 5])]):
                program = model(nodes, [("x", T.FLOAT, [2, 3]), *ports], [("y", T.FLOAT, [2, 5])], declared)
                # Without a declared shape, the result has the rank of the input.
                with self.subTest(op, declared=bool(declared)), tempfile.TemporaryDirectory() as folder:
                    with load(compile_onnx(program, work_dir=folder, config=DeploymentConfig(profile="mini"))) as run:
                        got = run.invoke({"x": x, **{k: np.array(v) for k, v in feeds.items()}}).outputs["y"]
                    np.testing.assert_array_equal(got, np.pad(x, ((0, 0), (1, 1))))

    def test_program_too_large_for_host_memory(self):
        """A constant of 2^40 elements is refused at once, not by an abort of the compiler."""
        size = np.array([1 << 20, 1 << 20], np.int64)
        program = h.make_model(h.make_graph(
            [h.make_node("ConstantOfShape", ["s"], ["y"], value=h.make_tensor("v", T.FLOAT, [1], [1.0]))], "huge", [],
            [h.make_tensor_value_info("y", T.FLOAT, size.tolist())], [nh.from_array(size, "s")]),
            opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, TSPC_TOOL_SECONDS="60"):
            with self.assertRaises(CompilationError) as caught:
                compile_onnx(program, work_dir=folder, config=DeploymentConfig(profile="ref"))
        self.assertEqual(caught.exception.verdict, "PlanningUnresolved")
        self.assertIn("vector operations, and compiling them needs about", caught.exception.reason)
        self.assertIn("GiB of host memory", caught.exception.reason)

    def test_images_that_a_call_loads(self):
        for shape, several in (([4, 8], False), ([16, 32], True)):
            program = model([h.make_node("Softmax", ["x"], ["y"])], [("x", T.FLOAT, shape)], [("y", T.FLOAT, shape)])
            with self.subTest(shape), tempfile.TemporaryDirectory() as folder:
                bundle = compile_onnx(program, work_dir=folder, config=DeploymentConfig(profile="mini"))
                with load(bundle) as run:
                    feed = {"x": np.zeros(shape, np.float32)}
                    run.invoke(feed)
                    result, cost = run.invoke(feed), evaluate(bundle)
                self.assertEqual(result.cycles, cost["cycles"])
                self.assertEqual(result.image_loads, cost["launches"] if several else 0)
                self.assertEqual(cost["launches"] > 1, several)
                self.assertEqual(cost["reloaded_bytes"], cost["image_bytes"] if several else 0)
                self.assertGreaterEqual(result.image_load_bytes, cost["reloaded_bytes"])
                self.assertEqual(result.image_load_bytes > 0, several)


if __name__ == "__main__":
    unittest.main()
