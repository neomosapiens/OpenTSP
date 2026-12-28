"""Portable offline CPU tests for ONNX compatibility overridable data defaults."""

import base64
import copy
import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from tspc import _deployment_contract, _native_abi, compatibility
from tspc.contracts import DeploymentConfig
from tspc.onnx import OnnxProgram, import_onnx


def _add_default_model(arr, onnx_dtype, *, ir_version=6, with_x=True):
    sh = list(arr.shape)
    init = numpy_helper.from_array(arr, "b")
    b_vi = helper.make_tensor_value_info("b", onnx_dtype, sh)
    if with_x:
        x_vi = helper.make_tensor_value_info("x", onnx_dtype, sh)
        nodes = [helper.make_node("Add", ["x", "b"], ["y"])]
        inputs = [x_vi, b_vi]
    else:
        nodes = [helper.make_node("Identity", ["b"], ["y"])]
        inputs = [b_vi]
    graph = helper.make_graph(
        nodes,
        "def_add",
        inputs,
        [helper.make_tensor_value_info("y", onnx_dtype, sh)],
        initializer=[init],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=ir_version)


class CompatInputDefaultsTests(unittest.TestCase):
    def test_import_onnx_preserves_exact_owned_defaults_and_shapes(self):
        cases = [
            ("f32_signed_zero_nan", np.array([-0.0, 0.0, np.nan, -1.5], np.float32), T.FLOAT),
            ("f16_signed_zero_nan", np.array([-0.0, 0.0, np.float16("nan"), np.float16(2.25)], np.float16), T.FLOAT16),
            ("f32_scalar", np.float32(-0.0), T.FLOAT),
            ("f16_scalar", np.float16(-3.5), T.FLOAT16),
            ("i64_high_bits", np.array([-(1 << 63), (1 << 62) + 7, 0], np.int64), T.INT64),
            ("i64_scalar_high", np.int64((1 << 61) + 12345), T.INT64),
            ("i32_vec", np.array([-7, 0, 99], np.int32), T.INT32),
            ("i8_vec", np.array([-128, 0, 127], np.int8), T.INT8),
            ("bool_vec", np.array([True, False, True], np.bool_), T.BOOL),
            ("zero_size_f32", np.zeros((0,), np.float32), T.FLOAT),
            ("zero_dim_2x0_f16", np.zeros((2, 0), np.float16), T.FLOAT16),
        ]
        for label, arr, onnx_dt in cases:
            with self.subTest(case=label):
                arr_np = np.array(arr, copy=True, order="C")
                expected_bytes = arr_np.tobytes(order="C")
                m = _add_default_model(arr_np, onnx_dt, ir_version=6, with_x=False)
                # Explicit custom NaN payload bit pattern check on raw_data.
                if label == "f32_signed_zero_nan":
                    raw_nan = np.array([-0.0, 0.0], np.float32).tobytes() + (0x7FC12345).to_bytes(4, "little") + np.float32(-1.5).tobytes()
                    m.graph.initializer[0].ClearField("float_data")
                    m.graph.initializer[0].raw_data = raw_nan
                    expected_bytes = raw_nan
                elif label == "f16_signed_zero_nan":
                    raw_nan = np.array([-0.0, 0.0], np.float16).tobytes() + (0x7E2A).to_bytes(2, "little") + np.float16(2.25).tobytes()
                    m.graph.initializer[0].ClearField("int32_data")
                    m.graph.initializer[0].raw_data = raw_nan
                    expected_bytes = raw_nan
                prog = import_onnx(m)
                self.assertEqual(prog.input_names, ("b",))
                self.assertEqual(list(prog.weights), [])
                self.assertEqual(set(prog.defaults), {"b"})
                got = prog.defaults["b"]
                self.assertEqual(got.shape, arr_np.shape)
                self.assertEqual(got.dtype, arr_np.dtype)
                self.assertEqual(got.tobytes(order="C"), expected_bytes)
                self.assertIsNone(got.base)
                self.assertFalse(got.flags.writeable)
                # Mutating caller ModelProto must not affect imported default bytes.
                m.graph.initializer[0].raw_data = b"\x00" * len(expected_bytes)
                self.assertEqual(got.tobytes(order="C"), expected_bytes)

    def test_external_default_no_default_stability_and_fixed_refusals(self):
        # External-data overridable initializer loaded from file preserves owned bytes.
        arr = np.array([1.25, -0.0, -4.5], np.float32)
        with tempfile.TemporaryDirectory() as td:
            m_path = os.path.join(td, "ext_def.onnx")
            onnx.save(
                _add_default_model(arr, T.FLOAT, ir_version=6, with_x=True),
                m_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="weights.bin",
                size_threshold=0,
            )
            prog_ext = import_onnx(m_path)
        self.assertEqual(prog_ext.input_names, ("x", "b"))
        self.assertEqual(list(prog_ext.weights), [])
        self.assertEqual(prog_ext.defaults["b"].tobytes(), arr.tobytes())
        self.assertIsNone(prog_ext.defaults["b"].base)
        self.assertFalse(prog_ext.defaults["b"].flags.writeable)

        # Ordinary non-overridable initializer stays weight/constant, defaults empty, identity unchanged.
        m_no_def = helper.make_model(
            helper.make_graph(
                [helper.make_node("Add", ["x", "w"], ["y"])],
                "no_def",
                [helper.make_tensor_value_info("x", T.FLOAT, [2])],
                [helper.make_tensor_value_info("y", T.FLOAT, [2])],
                initializer=[numpy_helper.from_array(np.array([1.0, 2.0], np.float32), "w")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        prog_no_def = import_onnx(m_no_def)
        self.assertEqual(prog_no_def.defaults, {})
        self.assertEqual(
            set(prog_no_def.identity),
            {"onnx_sha256", "input_shapes", "import_contract_version", "opsets", "schema_functions_inlined", "onnx_library_version"},
        )
        # Positional OnnxProgram constructor without defaults stays compatible.
        p_pos = OnnxProgram("module {}", {}, ("x",), ("y",), {"x": (2,)}, (), {})
        self.assertEqual(p_pos.defaults, {})

        # Non-empty overridable FIXED shape-controlling input remains rejected.
        m_fixed = helper.make_model(
            helper.make_graph(
                [helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0)],
                "fixed_ov",
                [helper.make_tensor_value_info("x", T.FLOAT, [2, 3]), helper.make_tensor_value_info("axes", T.INT64, [1])],
                [helper.make_tensor_value_info("y", T.FLOAT, [3])],
                initializer=[numpy_helper.from_array(np.array([0], np.int64), "axes")],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=6,
        )
        with self.assertRaisesRegex(ValueError, "must be compile-time constant"):
            import_onnx(m_fixed)

    def test_seal_decode_validate_route_and_tamper_refusals(self):
        # Round-trip scalar -0.0, zero-size, NaN payload, i64 high bits, bool via real helpers.
        nan_f32 = np.frombuffer((0x7FC12345).to_bytes(4, "little"), dtype=np.float32)[0]
        raw_defaults = {
            "s": np.array(np.float32(-0.0), copy=True, order="C"),
            "n": np.array([nan_f32, np.float32(-0.0)], dtype=np.float32),
            "z": np.zeros((0,), dtype=np.float32),
            "k": np.array([-(1 << 63), (1 << 62) + 5], dtype=np.int64),
            "p": np.array([True, False], dtype=np.bool_),
        }
        inputs = [
            {"name": name, "shape": list(arr.shape), "dtype": arr.dtype.name}
            for name, arr in raw_defaults.items()
        ]
        fields, dig = compatibility._seal_input_defaults(raw_defaults, inputs)
        self.assertIn("defaults", fields)
        self.assertEqual(len(dig), 64)

        # No-default path emits empty dict and None digest.
        empty_fields, empty_dig = compatibility._seal_input_defaults({}, inputs)
        self.assertEqual(empty_fields, {})
        self.assertIsNone(empty_dig)

        cfg = DeploymentConfig(profile="mini", ranks=1, stages=1, policy="host-transfer")
        # Compatibility ports() deliberately requires positive extents (scalars allowed),
        # while _seal_input_defaults and _native_abi.decode_defaults also handle zero-size [0].
        zero_doc = {
            "route": "compatibility",
            "inputs": inputs,
            "outputs": [{"name": "y", "shape": [2], "dtype": "float32"}],
            "image_bytes": 1,
            "objects": {"img": base64.b64encode(b"x").decode()},
            "plan": {"kind": "tensor", "defaults_digest": dig},
            **fields,
        }
        decoded = _native_abi.decode_defaults(zero_doc)
        for name, arr in raw_defaults.items():
            self.assertEqual(decoded[name].shape, arr.shape)
            self.assertEqual(decoded[name].dtype, arr.dtype)
            self.assertEqual(decoded[name].tobytes(), arr.tobytes())
            self.assertIsNone(decoded[name].base)
        with self.assertRaisesRegex(ValueError, "tensor extent"):
            _deployment_contract._validate_route(zero_doc, cfg, None)

        pos_defaults = {k: v for k, v in raw_defaults.items() if k != "z"}
        pos_inputs = [p for p in inputs if p["name"] != "z"]
        pos_fields, pos_dig = compatibility._seal_input_defaults(pos_defaults, pos_inputs)
        doc = {
            "route": "compatibility",
            "inputs": pos_inputs,
            "outputs": [{"name": "y", "shape": [2], "dtype": "float32"}],
            "image_bytes": 1,
            "objects": {"img": base64.b64encode(b"x").decode()},
            "plan": {"kind": "tensor", "defaults_digest": pos_dig},
            **pos_fields,
        }
        _deployment_contract._validate_route(doc, cfg, None)

        # Unsealed defaults rejected on compatibility, kernel, and linked routes.
        for route in ("compatibility", "kernel", "linked"):
            unsealed = copy.deepcopy(doc)
            unsealed["route"] = route
            del unsealed["plan"]["defaults_digest"]
            with self.assertRaisesRegex(ValueError, "defaults_digest"):
                _native_abi.decode_defaults(unsealed)

        # Tampered payload bytes, digest, dtype, shape, extra key rejected by _validate_route.
        bad_payload = copy.deepcopy(doc)
        bad_payload["defaults"]["k"]["data"] = base64.b64encode(np.zeros(2, np.int64).tobytes()).decode()
        with self.assertRaises(ValueError):
            _deployment_contract._validate_route(bad_payload, cfg, None)

        bad_trunc = copy.deepcopy(doc)
        bad_trunc["defaults"]["s"]["data"] = "AAAA"
        with self.assertRaises(ValueError):
            _deployment_contract._validate_route(bad_trunc, cfg, None)

        bad_digest = copy.deepcopy(doc)
        bad_digest["plan"]["defaults_digest"] = "0" * 64
        with self.assertRaises(ValueError):
            _deployment_contract._validate_route(bad_digest, cfg, None)

        # linked route rejects defaults even if sealed.
        linked_doc = copy.deepcopy(doc)
        linked_doc["route"] = "linked"
        with self.assertRaisesRegex(Exception, "linked route does not support input defaults"):
            _deployment_contract._validate_route(linked_doc, cfg, None)

        # _seal_input_defaults rejects unknown port, weight role, dtype mismatch (e.g. i64->i32), shape mismatch.
        with self.assertRaisesRegex(ValueError, "public input port"):
            compatibility._seal_input_defaults({"missing": np.float32(1.0)}, inputs)
        with self.assertRaisesRegex(ValueError, "weight port"):
            compatibility._seal_input_defaults({"w": np.float32(1.0)}, [{"name": "w", "shape": [], "dtype": "float32", "role": "weight"}])
        with self.assertRaisesRegex(ValueError, "dtype"):
            compatibility._seal_input_defaults({"k": np.array([1, 2], np.int64)}, [{"name": "k", "shape": [2], "dtype": "int32"}])
        with self.assertRaisesRegex(ValueError, "shape"):
            compatibility._seal_input_defaults({"s": np.array([1.0], np.float32)}, inputs)

        # Legacy record without "route" key remains compatible with decode_defaults.
        rec_legacy = {
            "inputs": [{"name": "w", "dtype": "float32", "shape": [1]}],
            "defaults": {"w": {"shape": [1], "dtype": "float32", "data": base64.b64encode(np.array([2.0], np.float32).tobytes()).decode()}},
            "plan": {"kind": "tensor"},
        }
        np.testing.assert_array_equal(_native_abi.decode_defaults(rec_legacy)["w"], np.array([2.0], np.float32))


if __name__ == "__main__":
    unittest.main()
