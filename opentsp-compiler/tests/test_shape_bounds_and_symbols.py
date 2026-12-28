"""Durable public regressions for row-bound Shape aliasing and ONNX zero/symbol specialization."""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.faults import DeviceFault
from tspc.pipeline import _onnx_bind_spec, _split_input_shapes, compile_onnx


def _check_exact(got, want):
    for name, ref in want.items():
        actual = got[name]
        if (actual.shape, actual.dtype, actual.tobytes()) != (ref.shape, ref.dtype, ref.tobytes()):
            raise AssertionError(
                f"{name}: got ({actual.shape}, {actual.dtype}, {actual.tobytes().hex()}) "
                f"!= want ({ref.shape}, {ref.dtype}, {ref.tobytes().hex()})"
            )


def _run_public(model, *, profile, optimize, input_shapes, feeds):
    onnx.checker.check_model(model, full_check=True)
    evaluator = ReferenceEvaluator(model)
    out_names = [o.name for o in model.graph.output]
    cfg = DeploymentConfig(profile=profile, optimize=optimize)
    with tempfile.TemporaryDirectory() as td:
        bundle = compile_onnx(model, work_dir=td, config=cfg, input_shapes=input_shapes)
        with load(bundle) as program:
            for feed in feeds:
                want = dict(zip(out_names, evaluator.run(None, feed), strict=True))
                got = program.invoke(feed).outputs
                _check_exact(got, want)


class ShapeBoundsAndSymbolsTest(unittest.TestCase):
    def test_matmul_shape_preserves_static_width(self):
        inputs = [h.make_tensor_value_info("x", T.FLOAT, ["N", 1]), h.make_tensor_value_info("w", T.FLOAT, [1, 3])]
        outputs = [h.make_tensor_value_info("y", T.FLOAT, ["N", 3]), h.make_tensor_value_info("s", T.INT64, [2])]
        nodes = [h.make_node("MatMul", ["x", "w"], ["y"]), h.make_node("Shape", ["y"], ["s"])]
        model = h.make_model(h.make_graph(nodes, "m1_matmul_shape", inputs, outputs), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        w = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

        for profile in ("mini", "ref"):
            for optimize in (False, True):
                for lo, hi, ks in ((1, 3, (1, 2, 3)), (1, 4, (1, 2, 4)), (2, 4, (2, 3, 4)), (0, 3, (0, 1, 2, 3))):
                    feeds = [{"x": np.ones((k, 1), dtype=np.float32), "w": w} for k in ks]
                    with self.subTest(profile=profile, optimize=optimize, lo=lo, hi=hi):
                        _run_public(model, profile=profile, optimize=optimize, input_shapes={"x": ((lo, hi), 1)}, feeds=feeds)

    def test_gather_rows_preserves_static_width(self):
        inputs = [h.make_tensor_value_info("data", T.FLOAT, [3, 4]), h.make_tensor_value_info("idx", T.INT64, ["N"])]
        outputs = [h.make_tensor_value_info("y", T.FLOAT, ["N", 4]), h.make_tensor_value_info("s", T.INT64, [2])]
        nodes = [h.make_node("Gather", ["data", "idx"], ["y"], axis=0), h.make_node("Shape", ["y"], ["s"])]
        model = h.make_model(h.make_graph(nodes, "m1_gather_shape", inputs, outputs), opset_imports=[h.make_opsetid("", 21)], ir_version=10)
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        feeds = [{"data": data, "idx": np.array([i % 3 for i in range(k)], dtype=np.int64)} for k in (1, 2, 4)]

        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    _run_public(model, profile=profile, optimize=optimize, input_shapes={"idx": ((1, 4),)}, feeds=feeds)

    def test_explicit_zero_specialization(self):
        cases = (
            ("zero", [h.make_tensor_value_info("x", T.FLOAT, ["n"])], {"x": [0]}, np.empty((0,), np.float32)),
            ("zero_bound", [h.make_tensor_value_info("x", T.FLOAT, ["n"])], {"x": [(0, 0)]}, np.empty((0,), np.float32)),
            ("zero_static", [h.make_tensor_value_info("x", T.FLOAT, [0])], {}, np.empty((0,), np.float32)),
            ("zero_2d", [h.make_tensor_value_info("x", T.FLOAT, ["n", 3])], {"x": [0, 3]}, np.empty((0, 3), np.float32)),
        )
        for name, inputs, input_shapes, x_val in cases:
            outputs = [h.make_tensor_value_info("y", T.INT64, [len(x_val.shape)])]
            model = h.make_model(
                h.make_graph([h.make_node("Shape", ["x"], ["y"])], name, inputs, outputs),
                opset_imports=[h.make_opsetid("", 18)],
                ir_version=10,
            )
            for profile in ("mini", "ref"):
                for optimize in (False, True):
                    with self.subTest(case=name, profile=profile, optimize=optimize):
                        _run_public(model, profile=profile, optimize=optimize, input_shapes=input_shapes, feeds=[{"x": x_val}])

        # Invalid fixed specializations remain rejected.
        bad_model = h.make_model(
            h.make_graph(
                [h.make_node("Shape", ["x"], ["y"])],
                "zero_bad",
                [h.make_tensor_value_info("x", T.FLOAT, ["n"])],
                [h.make_tensor_value_info("y", T.INT64, [1])],
            ),
            opset_imports=[h.make_opsetid("", 18)],
            ir_version=10,
        )
        for bad_shapes in ({"x": [-1]}, {"x": [True]}, {"x": "0"}):
            with self.assertRaises(CompilationError) as ctx:
                _onnx_bind_spec(bad_model.graph, bad_shapes)
            self.assertEqual(ctx.exception.verdict, "ConflictingConstraints")

    def test_anonymous_axis_symbol_collision_isolation(self):
        cases = (
            ("symbol_diff_bounds", [None], "input 0 axis 0", [(1, 2)], [(1, 3)], 1, 2),
            ("symbol_equal_bounds", [None], "input 0 axis 0", [(1, 2)], [(1, 2)], 1, 2),
            ("symbol_colon", [None], "batch:0", [(1, 2)], [(1, 3)], 1, 2),
            ("rename_control", [None], "m", [(1, 2)], [(1, 3)], 1, 2),
        )
        for name, x_shape, z_sym, x_lim, z_lim, x_len, z_len in cases:
            inputs = [
                h.make_tensor_value_info("x", T.FLOAT, x_shape),
                h.make_tensor_value_info("z", T.FLOAT, [z_sym]),
            ]
            outputs = [h.make_tensor_value_info("y", T.INT64, [2])]
            nodes = [
                h.make_node("Shape", ["x"], ["a"]),
                h.make_node("Shape", ["z"], ["b"]),
                h.make_node("Concat", ["a", "b"], ["y"], axis=0),
            ]
            model = h.make_model(h.make_graph(nodes, name, inputs, outputs), opset_imports=[h.make_opsetid("", 18)], ir_version=10)
            feeds = [{"x": np.ones((x_len,), np.float32), "z": np.full((z_len,), 2.0, np.float32)}]
            for profile in ("mini", "ref"):
                for optimize in (False, True):
                    with self.subTest(case=name, profile=profile, optimize=optimize):
                        _run_public(model, profile=profile, optimize=optimize, input_shapes={"x": x_lim, "z": z_lim}, feeds=feeds)

    def test_disambiguator_collision_and_multiple_anon(self):
        # Also collide with the first disambiguated label "input 0 axis 0 #1".
        inputs = [
            h.make_tensor_value_info("x", T.FLOAT, [None, None]),
            h.make_tensor_value_info("z", T.FLOAT, ["input 0 axis 0"]),
            h.make_tensor_value_info("w", T.FLOAT, ["input 0 axis 0 #1"]),
        ]
        outputs = [h.make_tensor_value_info("y", T.INT64, [4])]
        nodes = [
            h.make_node("Shape", ["x"], ["sx"]),
            h.make_node("Shape", ["z"], ["sz"]),
            h.make_node("Shape", ["w"], ["sw"]),
            h.make_node("Concat", ["sx", "sz", "sw"], ["y"], axis=0),
        ]
        model = h.make_model(h.make_graph(nodes, "g2_multi_collision", inputs, outputs), opset_imports=[h.make_opsetid("", 18)], ir_version=10)
        input_shapes = {"x": [(1, 2), (1, 3)], "z": [(1, 3)], "w": [(1, 4)]}
        feeds = [
            {
                "x": np.ones((1, 3), np.float32),
                "z": np.ones((2,), np.float32),
                "w": np.ones((4,), np.float32),
            }
        ]
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize):
                    _run_public(model, profile=profile, optimize=optimize, input_shapes=input_shapes, feeds=feeds)

    def test_genuine_shared_symbol_constraints(self):
        inputs = [
            h.make_tensor_value_info("x", T.FLOAT, ["m"]),
            h.make_tensor_value_info("z", T.FLOAT, ["m"]),
        ]
        outputs = [h.make_tensor_value_info("y", T.INT64, [2])]
        nodes = [
            h.make_node("Shape", ["x"], ["a"]),
            h.make_node("Shape", ["z"], ["b"]),
            h.make_node("Concat", ["a", "b"], ["y"], axis=0),
        ]
        model = h.make_model(h.make_graph(nodes, "g2_shared_symbol", inputs, outputs), opset_imports=[h.make_opsetid("", 18)], ir_version=10)

        # Conflicting bounds on a genuine shared symbol must still be rejected.
        with self.assertRaises(CompilationError) as ctx:
            _split_input_shapes(model.graph, {"x": [(1, 2)], "z": [(1, 3)]})
        self.assertEqual(ctx.exception.verdict, "ConflictingConstraints")

        # Unnamed input sharing "m" must still bind to "m" and reject unequal runtime shapes.
        with tempfile.TemporaryDirectory() as td:
            bundle = compile_onnx(model, work_dir=td, config=DeploymentConfig(profile="mini", optimize=False), input_shapes={"x": [(1, 2)]})
            with load(bundle) as program:
                ok_feed = {"x": np.ones((2,), np.float32), "z": np.full((2,), 3.0, np.float32)}
                want = {"y": np.array([2, 2], dtype=np.int64)}
                _check_exact(program.invoke(ok_feed).outputs, want)
                with self.assertRaises(DeviceFault):
                    program.invoke({"x": np.ones((1,), np.float32), "z": np.ones((2,), np.float32)})


if __name__ == "__main__":
    unittest.main()
