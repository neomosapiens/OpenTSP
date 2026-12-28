"""Regression suite for zero-trip Scan/Loop symbolic shape reification."""
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _make_model(nodes, name, inputs, outputs, initializers=None, opset=21):
    graph = h.make_graph(nodes, name, inputs, outputs, initializers or [])
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", opset)], ir_version=10)
    onnx.checker.check_model(m, full_check=True)
    return m


def _assert_bytes(test, outputs, expected, label):
    test.assertEqual(set(outputs.keys()), set(expected.keys()), f"{label}: keys mismatch")
    for k, want in expected.items():
        got = outputs[k]
        test.assertEqual(got.dtype, want.dtype, f"{label}/{k}: dtype mismatch")
        test.assertEqual(got.shape, want.shape, f"{label}/{k}: shape mismatch")
        test.assertEqual(got.tobytes(), want.tobytes(), f"{label}/{k}: bytes mismatch ({got} vs {want})")


class ZeroTripShapeReifyTest(unittest.TestCase):
    def test_scan_zero_trip_transpose_m_2_and_positive_control(self):
        body = h.make_graph(
            [h.make_node("Transpose", ["it"], ["ot"], perm=[1, 0])],
            "b_tr",
            [h.make_tensor_value_info("it", T.FLOAT, ["m", 2])],
            [h.make_tensor_value_info("ot", T.FLOAT, [2, "m"])],
        )
        m_zero = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_tr_m2",
            [h.make_tensor_value_info("x", T.FLOAT, [0, "m", 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        m_pos = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_pos_tr_m2",
            [h.make_tensor_value_info("x", T.FLOAT, [1, "m", 2])],
            [h.make_tensor_value_info("y", T.FLOAT, [1, 2, "m"]), h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(case="zero", profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m_zero, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"x": [0, (0, 3), 2]})
                    with load(job) as handle:
                        for mv in (0, 1, 2, 3):
                            res = handle.invoke({"x": np.zeros((0, mv, 2), np.float32)})
                            _assert_bytes(self, res.outputs, {"sy": np.array([0, 2, mv], np.int64)}, f"z/{profile}/{opt}/{mv}")
                with self.subTest(case="pos", profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m_pos, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"x": [1, (0, 3), 2]})
                    with load(job) as handle:
                        for mv in (0, 1, 2, 3):
                            x = np.arange(mv * 2, dtype=np.float32).reshape(1, mv, 2)
                            want_y = np.transpose(x, (0, 2, 1))
                            res = handle.invoke({"x": x})
                            _assert_bytes(self, res.outputs, {"y": want_y, "sy": np.array([1, 2, mv], np.int64)}, f"p/{profile}/{opt}/{mv}")

    def test_scan_zero_trip_transpose_two_symbols_and_nonleading(self):
        body = h.make_graph(
            [h.make_node("Transpose", ["it"], ["ot"], perm=[1, 0])],
            "b_tr_mn",
            [h.make_tensor_value_info("it", T.FLOAT, ["m", "n"])],
            [h.make_tensor_value_info("ot", T.FLOAT, ["n", "m"])],
        )
        m_lead = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_tr_mn",
            [h.make_tensor_value_info("x", T.FLOAT, [0, "m", "n"])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        m_nonlead = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1, scan_input_axes=[1], scan_output_axes=[1]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_tr_mn_nonlead",
            [h.make_tensor_value_info("x", T.FLOAT, ["m", 0, "n"])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(case="lead", profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m_lead, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"x": [0, (0, 3), (0, 4)]})
                with load(job) as handle:
                    for mv, nv in ((0, 3), (1, 4), (3, 2), (2, 0)):
                        res = handle.invoke({"x": np.zeros((0, mv, nv), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([0, nv, mv], np.int64)}, f"lead/{profile}/{mv}x{nv}")
            with self.subTest(case="nonlead", profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m_nonlead, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"x": [(0, 3), 0, (0, 4)]})
                with load(job) as handle:
                    for mv, nv in ((3, 2), (1, 4), (0, 0)):
                        res = handle.invoke({"x": np.zeros((mv, 0, nv), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([nv, 0, mv], np.int64)}, f"nl/{profile}/{mv}x{nv}")

    def test_scan_zero_trip_two_inputs_broadcast_and_capture_broadcast(self):
        b_2in = h.make_graph(
            [h.make_node("Add", ["a", "b"], ["ot"])],
            "b_2in",
            [h.make_tensor_value_info("a", T.FLOAT, ["m", 1]),
             h.make_tensor_value_info("b", T.FLOAT, [1, "n"])],
            [h.make_tensor_value_info("ot", T.FLOAT, ["m", "n"])],
        )
        m_2in = _make_model(
            [
                h.make_node("Scan", ["x1", "x2"], ["y"], body=b_2in, num_scan_inputs=2, scan_input_axes=[0, 0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_2in_bcast",
            [h.make_tensor_value_info("x1", T.FLOAT, [0, "m", 1]),
             h.make_tensor_value_info("x2", T.FLOAT, [0, 1, "n"])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        b_cap = h.make_graph(
            [h.make_node("Add", ["it", "cap"], ["ot"])],
            "b_cap",
            [h.make_tensor_value_info("it", T.FLOAT, ["m", 1])],
            [h.make_tensor_value_info("ot", T.FLOAT, ["m", "n"])],
        )
        m_cap = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=b_cap, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_cap_bcast",
            [h.make_tensor_value_info("x", T.FLOAT, [0, "m", 1]),
             h.make_tensor_value_info("cap", T.FLOAT, [1, "n"])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(case="2in", profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m_2in, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"x1": [0, (0, 3), 1], "x2": [0, 1, (0, 4)]})
                with load(job) as handle:
                    for mv, nv in ((2, 4), (0, 3), (3, 1)):
                        res = handle.invoke({"x1": np.zeros((0, mv, 1), np.float32), "x2": np.zeros((0, 1, nv), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([0, mv, nv], np.int64)}, f"2in/{profile}/{mv}x{nv}")
            with self.subTest(case="cap", profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m_cap, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"x": [0, (0, 3), 1], "cap": [1, (0, 4)]})
                with load(job) as handle:
                    for mv, nv in ((2, 4), (1, 0), (3, 3)):
                        res = handle.invoke({"x": np.zeros((0, mv, 1), np.float32), "cap": np.zeros((1, nv), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([0, mv, nv], np.int64)}, f"cap/{profile}/{mv}x{nv}")

    def test_scan_zero_trip_dynamic_trips_and_composed_transpose_unsqueeze_reshape(self):
        # Dynamic scan axis T=0..2 + composed Transpose([1,0]) -> Unsqueeze([0]) -> Shape.
        b_comp = h.make_graph(
            [
                h.make_node("Transpose", ["it"], ["tr"], perm=[1, 0]),
                h.make_node("Unsqueeze", ["tr", "uax"], ["ot"]),
            ],
            "b_comp",
            [h.make_tensor_value_info("it", T.FLOAT, ["m", "n"])],
            [h.make_tensor_value_info("ot", T.FLOAT, [1, "n", "m"])],
            [h.make_tensor("uax", T.INT64, [1], [0])],
        )
        m = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=b_comp, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_dyn_comp",
            [h.make_tensor_value_info("x", T.FLOAT, ["t", "m", "n"])],
            [h.make_tensor_value_info("sy", T.INT64, [4])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"x": [(0, 2), (0, 3), (0, 2)]})
                with load(job) as handle:
                    for tv, mv, nv in ((0, 3, 2), (0, 1, 2), (1, 2, 1), (2, 3, 2)):
                        res = handle.invoke({"x": np.zeros((tv, mv, nv), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([tv, 1, nv, mv], np.int64)}, f"comp/{profile}/{tv}/{mv}/{nv}")

    def test_loop_zero_trip_transpose_capture_scan_output(self):
        b_loop = h.make_graph(
            [
                h.make_node("Identity", ["ci"], ["co"]),
                h.make_node("Transpose", ["cap"], ["so"], perm=[1, 0]),
            ],
            "bl",
            [h.make_tensor_value_info("i", T.INT64, []),
             h.make_tensor_value_info("ci", T.BOOL, [])],
            [h.make_tensor_value_info("co", T.BOOL, []),
             h.make_tensor_value_info("so", T.FLOAT, [2, "m"])],
        )
        m = _make_model(
            [
                h.make_node("Loop", ["trips", "cond"], ["y"], body=b_loop),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "loop_zero_tr",
            [h.make_tensor_value_info("trips", T.INT64, []),
             h.make_tensor_value_info("cond", T.BOOL, []),
             h.make_tensor_value_info("cap", T.FLOAT, ["m", 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
            [h.make_tensor("trips_unused", T.INT64, [], [0])],
        )
        # Drop unused initializer so trips is a live scalar bound via sequence_capacity/constant 0.
        m.graph.initializer.clear()
        m_const = _make_model(
            [
                h.make_node("Loop", ["trips", "cond"], ["y"], body=b_loop),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "loop_zero_tr_c",
            [h.make_tensor_value_info("cond", T.BOOL, []),
             h.make_tensor_value_info("cap", T.FLOAT, ["m", 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
            [h.make_tensor("trips", T.INT64, [], [0])],
        )
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                job = compile_onnx(m_const, work_dir=td, config=DeploymentConfig(profile=profile, optimize=True),
                                   input_shapes={"cap": [(0, 3), 2]})
                with load(job) as handle:
                    for mv in (0, 1, 2, 3):
                        res = handle.invoke({"cond": np.array(True), "cap": np.zeros((mv, 2), np.float32)})
                        _assert_bytes(self, res.outputs, {"sy": np.array([0, 2, mv], np.int64)}, f"loop/{profile}/{mv}")

    def test_scan_and_loop_zero_trip_local_literal_div0_no_exec(self):
        # Body contains local scalar literal 0 and Div-by-zero; zero-trip must NOT execute Div or fail shape inference.
        b_sdiv = h.make_graph(
            [
                h.make_node("Transpose", ["it"], ["tr"], perm=[1, 0]),
                h.make_node("Div", ["tr", "zero"], ["ot"]),
            ],
            "b_sdiv",
            [h.make_tensor_value_info("it", T.INT32, ["m", 2])],
            [h.make_tensor_value_info("ot", T.INT32, [2, "m"])],
            [h.make_tensor("zero", T.INT32, [], [0])],
        )
        m_scan = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=b_sdiv, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_div0_no_exec",
            [h.make_tensor_value_info("x", T.INT32, [0, "m", 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        m_scan_nl = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=b_sdiv, num_scan_inputs=1, scan_input_axes=[1], scan_output_axes=[1]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_div0_nonlead",
            [h.make_tensor_value_info("x", T.INT32, ["m", 0, 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
        )
        b_ldiv = h.make_graph(
            [
                h.make_node("Identity", ["ci"], ["co"]),
                h.make_node("Transpose", ["cap"], ["tr"], perm=[1, 0]),
                h.make_node("Div", ["tr", "zero"], ["ot"]),
            ],
            "b_ldiv",
            [h.make_tensor_value_info("i", T.INT64, []),
             h.make_tensor_value_info("ci", T.BOOL, [])],
            [h.make_tensor_value_info("co", T.BOOL, []),
             h.make_tensor_value_info("ot", T.INT32, [2, "m"])],
            [h.make_tensor("zero", T.INT32, [], [0])],
        )
        m_loop = _make_model(
            [
                h.make_node("Loop", ["trips", "cond"], ["y"], body=b_ldiv),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "loop_zero_div0_no_exec",
            [h.make_tensor_value_info("cond", T.BOOL, []),
             h.make_tensor_value_info("cap", T.INT32, ["m", 2])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
            [h.make_tensor("trips", T.INT64, [], [0])],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(case="scan_lead", profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m_scan, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"x": [0, (0, 3), 2]})
                    with load(job) as handle:
                        for mv in (0, 1, 2, 3):
                            res = handle.invoke({"x": np.zeros((0, mv, 2), np.int32)})
                            _assert_bytes(self, res.outputs, {"sy": np.array([0, 2, mv], np.int64)}, f"sd/{profile}/{opt}/{mv}")
                with self.subTest(case="scan_nonlead", profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m_scan_nl, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"x": [(0, 3), 0, 2]})
                    with load(job) as handle:
                        for mv in (0, 1, 3):
                            res = handle.invoke({"x": np.zeros((mv, 0, 2), np.int32)})
                            _assert_bytes(self, res.outputs, {"sy": np.array([2, 0, mv], np.int64)}, f"sdnl/{profile}/{opt}/{mv}")
                with self.subTest(case="loop", profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m_loop, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"cap": [(0, 3), 2]})
                    with load(job) as handle:
                        for mv in (0, 1, 2, 3):
                            res = handle.invoke({"cond": np.array(True), "cap": np.zeros((mv, 2), np.int32)})
                            _assert_bytes(self, res.outputs, {"sy": np.array([0, 2, mv], np.int64)}, f"ld/{profile}/{opt}/{mv}")

    def test_scan_zero_trip_captured_initializer_broadcast(self):
        # Captured outer initializer (outside body) broadcast with scanned input.
        b_cap = h.make_graph(
            [h.make_node("Add", ["it", "cap_init"], ["ot"])],
            "b_cap_init",
            [h.make_tensor_value_info("it", T.INT32, ["m", 1])],
            [h.make_tensor_value_info("ot", T.INT32, ["m", 4])],
        )
        m = _make_model(
            [
                h.make_node("Scan", ["x"], ["y"], body=b_cap, num_scan_inputs=1, scan_input_axes=[0], scan_output_axes=[0]),
                h.make_node("Shape", ["y"], ["sy"]),
            ],
            "scan_zero_cap_init",
            [h.make_tensor_value_info("x", T.INT32, [0, "m", 1])],
            [h.make_tensor_value_info("sy", T.INT64, [3])],
            [h.make_tensor("cap_init", T.INT32, [1, 4], [1, 2, 3, 4])],
        )
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    job = compile_onnx(m, work_dir=td, config=DeploymentConfig(profile=profile, optimize=opt),
                                       input_shapes={"x": [0, (0, 3), 1]})
                    with load(job) as handle:
                        for mv in (0, 1, 2, 3):
                            res = handle.invoke({"x": np.zeros((0, mv, 1), np.int32)})
                            _assert_bytes(self, res.outputs, {"sy": np.array([0, mv, 4], np.int64)}, f"ci/{profile}/{opt}/{mv}")


if __name__ == "__main__":
    unittest.main()
