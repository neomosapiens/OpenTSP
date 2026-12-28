"""Regression tests for IR-0 BitCast raw bit reinterpretation."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from compiler_ir_evaluation import tensor


def _tool(name):
    env_key = {
        "tspc-import": "TSPC_IMPORT",
        "tspc-opt": "TSPC_OPT",
        "tspc-ir-check": "TSPC_IR_CHECK",
    }[name]
    if os.getenv(env_key):
        return os.environ[env_key]
    return str(Path(os.environ["TSPC_OPT"]).with_name(name))


def _observe_ir(model, feeds, level, mode):
    with tempfile.TemporaryDirectory() as td:
        args_path = Path(td) / "input.json"
        args_path.write_text(json.dumps([tensor(v) for v in feeds.values()]))
        imported = subprocess.run(
            [_tool("tspc-import"), "--format=onnx"],
            input=model.SerializeToString(),
            capture_output=True,
            check=True,
        ).stdout
        bc = subprocess.run(
            [_tool("tspc-opt"), "--tsp-semantics", "--emit-bytecode"],
            input=imported,
            capture_output=True,
            check=True,
        ).stdout
        if level == 1:
            bc = subprocess.run(
                [_tool("tspc-opt"), "--tsp-structure", "--emit-bytecode"],
                input=bc,
                capture_output=True,
                check=True,
            ).stdout
        res = subprocess.run(
            [_tool("tspc-ir-check"), str(args_path), td],
            input=bc,
            capture_output=True,
            env={**os.environ, "TSPC_CHECK_MODE": mode},
        )
        if res.returncode:
            raise RuntimeError(res.stderr.decode(errors="replace"))
        return json.loads(res.stdout)["outputs"][0]


def _make_bitcast(x_dtype, x_shape, to_dtype, opset=26):
    node = h.make_node("BitCast", ["x"], ["y"], to=to_dtype)
    model = h.make_model(
        h.make_graph(
            [node],
            "bitcast_case",
            [h.make_tensor_value_info("x", x_dtype, list(x_shape))],
            [h.make_tensor_value_info("y", to_dtype, list(x_shape))],
        ),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=onnx.Version.IR_VERSION,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


class TestIR0BitCast(unittest.TestCase):
    def _check(self, x_arr, x_onnx, to_onnx, want_dtype_name):
        model = _make_bitcast(x_onnx, x_arr.shape, to_onnx)
        expected_hex = x_arr.tobytes().hex()
        for level, mode in ((0, "mandatory"), (1, "mandatory"), (1, "selected")):
            with self.subTest(level=level, mode=mode, src=x_onnx, dst=to_onnx, shape=x_arr.shape):
                out = _observe_ir(model, {"x": x_arr}, level, mode)
                self.assertEqual(out["dtype"], want_dtype_name)
                self.assertEqual(out["shape"], list(x_arr.shape))
                self.assertEqual(out["bytes"], expected_hex)

    def test_float_int_and_edge_bits(self):
        # F32 -> I32: +0.0, -0.0, +inf, -inf, subnormal, NaN payload, normal
        f32_bits = np.array(
            [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x00000001, 0x7FC12345, 0x3F800000],
            dtype=np.uint32,
        )
        f32 = f32_bits.view(np.float32)
        self._check(f32, T.FLOAT, T.INT32, "int32")
        self._check(f32.view(np.int32), T.INT32, T.FLOAT, "float32")
        self._check(f32_bits, T.UINT32, T.INT32, "int32")

        # 2D and scalar F32 -> I32
        self._check(f32[:6].reshape(2, 3), T.FLOAT, T.INT32, "int32")
        self._check(np.array(-0.0, dtype=np.float32), T.FLOAT, T.INT32, "int32")

        # Empty tensor
        self._check(np.zeros((2, 0), dtype=np.float32), T.FLOAT, T.INT32, "int32")

        # F64 <-> I64 including subnormal, -0.0, inf, NaN payload
        f64_bits = np.array(
            [0x0000000000000000, 0x8000000000000000, 0x0000000000000001, 0x7FF8000000001234, 0x7FF0000000000000],
            dtype=np.uint64,
        )
        self._check(f64_bits.view(np.float64), T.DOUBLE, T.INT64, "int64")
        self._check(f64_bits.view(np.int64), T.INT64, T.DOUBLE, "float64")

        # 16-bit: F16 <-> I16, U16 <-> I16, F16 <-> BF16 (raw bits)
        u16 = np.array([0x0000, 0x8000, 0x0001, 0x7C00, 0x7E01, 0xFFFF], dtype=np.uint16)
        self._check(u16, T.UINT16, T.INT16, "int16")
        self._check(u16.view(np.float16), T.FLOAT16, T.INT16, "int16")
        self._check(u16.view(np.float16), T.FLOAT16, T.BFLOAT16, "bfloat16")

        # 8-bit and bool <-> uint8
        self._check(np.array([-128, -1, 0, 1, 127], dtype=np.int8), T.INT8, T.UINT8, "uint8")
        self._check(np.array([False, True, False, True], dtype=np.bool_), T.BOOL, T.UINT8, "uint8")
        self._check(np.array([0, 1, 0, 1], dtype=np.uint8), T.UINT8, T.BOOL, "bool")

        # complex64 <-> int64 (64-bit raw reinterpretation)
        c64 = np.array([1.5 - 2.0j, -0.0 + np.inf * 1j, 0.0 + 0.0j], dtype=np.complex64)
        self._check(c64, T.COMPLEX64, T.INT64, "int64")
        self._check(c64.view(np.int64), T.INT64, T.COMPLEX64, "complex64")

        # Low-precision float8_e4m3fn / float8_e5m2 <-> uint8 / int8 (raw byte reinterpretation)
        raw_fp8 = np.array([0x00, 0x80, 0x01, 0x7E, 0x7F, 0xFF], dtype=np.uint8)
        for src_onnx, dst_onnx, src_name, dst_name in (
            (T.FLOAT8E4M3FN, T.UINT8, "float8_e4m3fn", "uint8"),
            (T.UINT8, T.FLOAT8E4M3FN, "uint8", "float8_e4m3fn"),
            (T.FLOAT8E5M2, T.INT8, "float8_e5m2", "int8"),
        ):
            model = _make_bitcast(src_onnx, raw_fp8.shape, dst_onnx)
            feed_obj = {"dtype": src_name, "shape": list(raw_fp8.shape), "bytes": raw_fp8.tobytes().hex()}
            for level, mode in ((0, "mandatory"), (1, "mandatory"), (1, "selected")):
                with self.subTest(level=level, mode=mode, src=src_onnx, dst=dst_onnx, shape=raw_fp8.shape):
                    with tempfile.TemporaryDirectory() as td:
                        args_path = Path(td) / "input.json"
                        args_path.write_text(json.dumps([feed_obj]))
                        imported = subprocess.run(
                            [_tool("tspc-import"), "--format=onnx"],
                            input=model.SerializeToString(), capture_output=True, check=True,
                        ).stdout
                        bc = subprocess.run(
                            [_tool("tspc-opt"), "--tsp-semantics", "--emit-bytecode"],
                            input=imported, capture_output=True, check=True,
                        ).stdout
                        if level == 1:
                            bc = subprocess.run(
                                [_tool("tspc-opt"), "--tsp-structure", "--emit-bytecode"],
                                input=bc, capture_output=True, check=True,
                            ).stdout
                        res = subprocess.run(
                            [_tool("tspc-ir-check"), str(args_path), td],
                            input=bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": mode},
                        )
                        if res.returncode:
                            raise RuntimeError(res.stderr.decode(errors="replace"))
                        out = json.loads(res.stdout)["outputs"][0]
                    self.assertEqual(out["dtype"], dst_name)
                    self.assertEqual(out["shape"], list(raw_fp8.shape))
                    self.assertEqual(out["bytes"], raw_fp8.tobytes().hex())


if __name__ == "__main__":
    unittest.main()
