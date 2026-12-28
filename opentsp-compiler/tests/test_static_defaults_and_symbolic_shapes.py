"""Extracted-static default and transitive symbolic shape tests."""

import base64
import copy
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h

from tspc import _native_abi
from tspc.contracts import CompilationError, DeploymentConfig, build_seal, canonical, decode
from tspc.deployment import ISSDriver, _validate, admit, load
from tspc.faults import AdmissionError
from tspc.pipeline import _split_input_shapes, compile_onnx


def _reseal_dep(dep, rec, out_path):
    rec = copy.deepcopy(rec)
    rec["provenance"]["build"] = build_seal(rec)
    raw = canonical(rec)
    out_path.write_bytes(raw)
    return replace(dep, path=out_path, identity=sha256(raw).hexdigest()), rec


def _three_input_chain():
    g = h.make_graph(
        [
            h.make_node("Identity", ["X"], ["OX"]),
            h.make_node("Identity", ["Y"], ["OY"]),
            h.make_node("Identity", ["Z"], ["OZ"]),
        ],
        "g2_chain",
        [
            h.make_tensor_value_info("X", T.FLOAT, ["N", "K"]),
            h.make_tensor_value_info("Y", T.FLOAT, ["K", "M"]),
            h.make_tensor_value_info("Z", T.FLOAT, ["M"]),
        ],
        [
            h.make_tensor_value_info("OX", T.FLOAT, ["N", "K"]),
            h.make_tensor_value_info("OY", T.FLOAT, ["K", "M"]),
            h.make_tensor_value_info("OZ", T.FLOAT, ["M"]),
        ],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _four_input_chain():
    g = h.make_graph(
        [
            h.make_node("Identity", ["X"], ["OX"]),
            h.make_node("Identity", ["Y"], ["OY"]),
            h.make_node("Identity", ["W"], ["OW"]),
            h.make_node("Identity", ["Z"], ["OZ"]),
        ],
        "g2_chain4",
        [
            h.make_tensor_value_info("X", T.FLOAT, ["A", "B"]),
            h.make_tensor_value_info("Y", T.FLOAT, ["B", "C"]),
            h.make_tensor_value_info("W", T.FLOAT, ["C", "D"]),
            h.make_tensor_value_info("Z", T.FLOAT, ["D"]),
        ],
        [
            h.make_tensor_value_info("OX", T.FLOAT, ["A", "B"]),
            h.make_tensor_value_info("OY", T.FLOAT, ["B", "C"]),
            h.make_tensor_value_info("OW", T.FLOAT, ["C", "D"]),
            h.make_tensor_value_info("OZ", T.FLOAT, ["D"]),
        ],
    )
    return h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def _require_native_tools():
    missing = [k for k in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM") if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"missing required native tool env var(s): {', '.join(missing)}")


class StaticDefaultsAndSymbolicShapesTest(unittest.TestCase):
    def setUp(self):
        self._unraisables = []
        self._orig_hook = sys.unraisablehook
        sys.unraisablehook = lambda args: self._unraisables.append(repr(args.exc_value))

    def tearDown(self):
        sys.unraisablehook = self._orig_hook
        self.assertEqual(self._unraisables, [])

    def test_extracted_static_program_rejects_resealed_fabricated_default(self):
        _require_native_tools()
        g = h.make_graph(
            [h.make_node("Add", ["x", "x"], ["y"])],
            "ext_nd",
            [h.make_tensor_value_info("x", T.FLOAT, [1])],
            [h.make_tensor_value_info("y", T.FLOAT, [1])],
        )
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            dep = compile_onnx(m, work_dir=td, config=DeploymentConfig(profile="mini"))
            rec = decode(dep.path.read_bytes())
            self.assertIn("program", rec)
            self.assertNotIn("kind", rec["plan"])
            self.assertNotIn("defaults", rec)

            # Genuine default-less extracted record runs cleanly.
            with load(dep) as hnd:
                got = hnd.invoke({"x": np.array([3.0], np.float32)}).outputs["y"]
                self.assertEqual(got.tobytes(), np.array([6.0], np.float32).tobytes())

            # Fabricated non-empty default resealed with unchanged plan & source MUST reject.
            forged = copy.deepcopy(rec)
            forged["defaults"] = {
                "x": {
                    "shape": [1],
                    "dtype": "float32",
                    "data": base64.b64encode(np.array([9.0], np.float32).tobytes()).decode(),
                }
            }
            forged_dep, forged_rec = _reseal_dep(dep, forged, p / "forged_ext.bundle")
            with self.assertRaisesRegex(ValueError, "defaults_digest"):
                _native_abi.decode_defaults(forged_rec)
            with self.assertRaisesRegex(ValueError, "defaults_digest"):
                _validate(forged_rec, ISSDriver("mini", 1).describe())
            with self.assertRaises(AdmissionError):
                load(forged_dep)
            with self.assertRaises(AdmissionError):
                admit(
                    forged_dep.path,
                    expected_identity=forged_dep.identity,
                    expected_source=dep.source,
                    expected_plan=dep.plan,
                    driver=ISSDriver("mini", 1),
                )

    def test_split_input_shapes_transitive_closure_all_orders(self):
        m3 = _three_input_chain()
        for label, shapes in [
            ("xyz", {"X": [(1, 2), 2], "Y": [2, 3], "Z": [4]}),
            ("zyx", {"Z": [4], "Y": [2, 3], "X": [(1, 2), 2]}),
            ("yzx", {"Y": [2, 3], "Z": [4], "X": [(1, 2), 2]}),
        ]:
            with self.subTest(order=label), self.assertRaises(CompilationError) as caught:
                _split_input_shapes(m3.graph, shapes)
            self.assertEqual(caught.exception.verdict, "ConflictingConstraints")

        # Consistent Z=[3] places ALL three ports in extents (fixed is empty!).
        fixed, opts = _split_input_shapes(m3.graph, {"Z": [3], "Y": [2, 3], "X": [(1, 2), 2]})
        self.assertEqual(fixed, {})
        self.assertTrue(any(":M" in o and o.startswith("--extent=3:3:") for o in opts), opts)

        # 3-hop chain in reverse order catches D conflict.
        m4 = _four_input_chain()
        with self.assertRaises(CompilationError) as caught4:
            _split_input_shapes(m4.graph, {"Z": [5], "W": [3, 4], "Y": [2, 3], "X": [(1, 2), 2]})
        self.assertEqual(caught4.exception.verdict, "ConflictingConstraints")
        fixed4, opts4 = _split_input_shapes(m4.graph, {"Z": [4], "W": [3, 4], "Y": [2, 3], "X": [(1, 2), 2]})
        self.assertEqual(fixed4, {})
        self.assertTrue(any(":D" in o and o.startswith("--extent=4:4:") for o in opts4), opts4)

    def test_end_to_end_mini_ref_and_zero_bounds(self):
        _require_native_tools()
        m3 = _three_input_chain()
        # Contradictory Z=[4] rejected end-to-end across input orders.
        for label, shapes in [
            ("xyz", {"X": [(1, 2), 2], "Y": [2, 3], "Z": [4]}),
            ("zyx", {"Z": [4], "Y": [2, 3], "X": [(1, 2), 2]}),
        ]:
            with self.subTest(conflict=label), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(CompilationError):
                    compile_onnx(m3, work_dir=td, config=DeploymentConfig(profile="mini"), input_shapes=shapes)

        # Unknown key rejected.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError):
                compile_onnx(
                    m3,
                    work_dir=td,
                    config=DeploymentConfig(profile="mini"),
                    input_shapes={"X": [(1, 2), 2], "Y": [2, 3], "Z": [3], "BOGUS": [1]},
                )

        # Consistent Z=[3] compiles and matches exact bytes across mini/ref & optimize False/True.
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                with self.subTest(profile=profile, optimize=optimize), tempfile.TemporaryDirectory() as td:
                    dep = compile_onnx(
                        m3,
                        work_dir=td,
                        config=DeploymentConfig(profile=profile, optimize=optimize),
                        input_shapes={"Z": [3], "Y": [2, 3], "X": [(0, 2), 2]},
                    )
                    x_val = np.array([[1.0, -2.0]], np.float32)
                    y_val = np.arange(6, dtype=np.float32).reshape(2, 3)
                    z_val = np.array([5.0, -0.0, 9.0], np.float32)
                    with load(dep) as hnd:
                        out = hnd.invoke({"X": x_val, "Y": y_val, "Z": z_val}).outputs
                        self.assertEqual(out["OX"].tobytes(), x_val.tobytes())
                        self.assertEqual(out["OY"].tobytes(), y_val.tobytes())
                        self.assertEqual(out["OZ"].tobytes(), z_val.tobytes())
                        # Zero extent runtime control.
                        x0 = np.zeros((0, 2), np.float32)
                        out0 = hnd.invoke({"X": x0, "Y": y_val, "Z": z_val}).outputs
                        self.assertEqual(out0["OX"].shape, (0, 2))
                        self.assertEqual(out0["OX"].tobytes(), x0.tobytes())

    def test_batched_matmul_shape_and_data_mini_ref(self):
        _require_native_tools()
        # X[B, 2, 1] @ W[1, 1, C] with B, C independently 0..3 returning Shape + data.
        g = h.make_graph(
            [
                h.make_node("MatMul", ["X", "W"], ["Y"]),
                h.make_node("Shape", ["Y"], ["S"]),
            ],
            "g2_bmm",
            [
                h.make_tensor_value_info("X", T.FLOAT, ["B", 2, 1]),
                h.make_tensor_value_info("W", T.FLOAT, [1, 1, "C"]),
            ],
            [
                h.make_tensor_value_info("Y", T.FLOAT, ["B", 2, "C"]),
                h.make_tensor_value_info("S", T.INT64, [3]),
            ],
        )
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                dep = compile_onnx(
                    m,
                    work_dir=td,
                    config=DeploymentConfig(profile=profile),
                    input_shapes={"X": [(0, 3), 2, 1], "W": [1, 1, (0, 3)]},
                )
                with load(dep) as hnd:
                    for b, c in ((0, 0), (0, 2), (2, 0), (3, 2)):
                        xv = np.arange(b * 2, dtype=np.float32).reshape(b, 2, 1)
                        wv = (np.arange(c, dtype=np.float32) + 1.0).reshape(1, 1, c)
                        out = hnd.invoke({"X": xv, "W": wv}).outputs
                        expected = xv @ wv
                        self.assertEqual(out["S"].tobytes(), np.array([b, 2, c], np.int64).tobytes())
                        self.assertEqual(out["Y"].shape, (b, 2, c))
                        self.assertEqual(out["Y"].tobytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()
