"""Regression tests for IR-0 Cast/CastLike (Float8/E8M0/FLOAT4E2M1) and legacy Scatter."""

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


def _observe(model, feeds, level, mode):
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


def _model(nodes, inputs, outputs, opset=21, ir_version=10):
    m = h.make_model(
        h.make_graph(nodes, "compact_cast_scatter_case", inputs, outputs),
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=ir_version,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


class TestIR0CompactCastAndScatter(unittest.TestCase):
    def _match_ir1(self, model, feeds):
        l0 = _observe(model, feeds, 0, "mandatory")
        l1m = _observe(model, feeds, 1, "mandatory")
        l1s = _observe(model, feeds, 1, "selected")
        self.assertEqual(l0, l1m)
        self.assertEqual(l0, l1s)
        return l0

    def test_cast_float8_e4m3fn_saturate_and_nonsaturate(self):
        x = np.array([0.0, -0.0, 1.0, 448.0, -448.0, 1_000_000.0, -1_000_000.0, np.inf, -np.inf], dtype=np.float32)
        for sat, want_hex in ((1, "0080387efe7efe7efe"), (0, "0080387efe7fff7fff")):
            with self.subTest(saturate=sat):
                m = _model(
                    [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E4M3FN, saturate=sat)],
                    [h.make_tensor_value_info("x", T.FLOAT, [len(x)])],
                    [h.make_tensor_value_info("y", T.FLOAT8E4M3FN, [len(x)])],
                    opset=21,
                )
                out = self._match_ir1(m, {"x": x})
                self.assertEqual(out["dtype"], "float8_e4m3fn")
                self.assertEqual(out["bytes"], want_hex)

    def test_cast_float8_e5m2_saturate_and_nonsaturate(self):
        x = np.array([0.0, -0.0, 57344.0, 1_000_000.0, -1_000_000.0, np.inf, -np.inf], dtype=np.float32)
        for sat in (1, 0):
            with self.subTest(saturate=sat):
                m = _model(
                    [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E5M2, saturate=sat)],
                    [h.make_tensor_value_info("x", T.FLOAT, [len(x)])],
                    [h.make_tensor_value_info("y", T.FLOAT8E5M2, [len(x)])],
                    opset=21,
                )
                out = self._match_ir1(m, {"x": x})
                self.assertEqual(out["dtype"], "float8_e5m2")
                if sat:
                    self.assertEqual(out["bytes"], "00807b7bfb7bfb")
                else:
                    self.assertEqual(out["bytes"], "00807b7cfc7cfc")

    def test_cast_float8_e8m0fnu_round_modes_and_saturate(self):
        x = np.array([0.0, -1.0, 1.0, 1.5, 2.0, np.inf, np.nan], dtype=np.float32)
        for mode in ("up", "nearest", "down"):
            for sat in (1, 0):
                with self.subTest(round_mode=mode, saturate=sat):
                    m = _model(
                        [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E8M0, saturate=sat, round_mode=mode)],
                        [h.make_tensor_value_info("x", T.FLOAT, [len(x)])],
                        [h.make_tensor_value_info("y", T.FLOAT8E8M0, [len(x)])],
                        opset=24,
                        ir_version=12,
                    )
                    out = self._match_ir1(m, {"x": x})
                    self.assertEqual(out["dtype"], "float8_e8m0fnu")

    def test_castlike_float8_e4m3fn(self):
        x = np.array([0.0, 1.0, 1_000_000.0, -1_000_000.0], dtype=np.float32)
        m = _model(
            [h.make_node("CastLike", ["x", "like"], ["y"], saturate=1)],
            [h.make_tensor_value_info("x", T.FLOAT, [len(x)]), h.make_tensor_value_info("like", T.FLOAT8E4M3FN, [1])],
            [h.make_tensor_value_info("y", T.FLOAT8E4M3FN, [len(x)])],
            opset=21,
        )
        with tempfile.TemporaryDirectory() as td:
            args_path = Path(td) / "input.json"
            args_path.write_text(json.dumps([tensor(x), {"dtype": "float8_e4m3fn", "shape": [1], "bytes": "00"}]))
            imported = subprocess.run([_tool("tspc-import"), "--format=onnx"], input=m.SerializeToString(), capture_output=True, check=True).stdout
            ir0_bc = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--emit-bytecode"], input=imported, capture_output=True, check=True).stdout
            ir1_bc = subprocess.run([_tool("tspc-opt"), "--tsp-structure", "--emit-bytecode"], input=ir0_bc, capture_output=True, check=True).stdout
            r0 = subprocess.run([_tool("tspc-ir-check"), str(args_path), td], input=ir0_bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": "mandatory"}, check=True)
            r1m = subprocess.run([_tool("tspc-ir-check"), str(args_path), td], input=ir1_bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": "mandatory"}, check=True)
            r1s = subprocess.run([_tool("tspc-ir-check"), str(args_path), td], input=ir1_bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": "selected"}, check=True)
            out = json.loads(r0.stdout)["outputs"][0]
            self.assertEqual(out, json.loads(r1m.stdout)["outputs"][0])
            self.assertEqual(out, json.loads(r1s.stdout)["outputs"][0])
        self.assertEqual(out["bytes"], "00387efe")

    def test_cast_float4_e2m1_no_abort(self):
        x = np.array([0.0, -0.0, 1.0, 6.0, -6.0, 100.0, -100.0, np.inf, -np.inf, np.nan], dtype=np.float32)
        for op in ("Cast", "CastLike"):
            with self.subTest(op=op):
                if op == "Cast":
                    m = _model(
                        [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT4E2M1)],
                        [h.make_tensor_value_info("x", T.FLOAT, [len(x)])],
                        [h.make_tensor_value_info("y", T.FLOAT4E2M1, [len(x)])],
                        opset=23,
                        ir_version=11,
                    )
                    out = self._match_ir1(m, {"x": x})
                else:
                    m = _model(
                        [h.make_node("CastLike", ["x", "like"], ["y"])],
                        [h.make_tensor_value_info("x", T.FLOAT, [len(x)]), h.make_tensor_value_info("like", T.FLOAT4E2M1, [1])],
                        [h.make_tensor_value_info("y", T.FLOAT4E2M1, [len(x)])],
                        opset=23,
                        ir_version=11,
                    )
                    with tempfile.TemporaryDirectory() as td:
                        args_path = Path(td) / "input.json"
                        args_path.write_text(json.dumps([tensor(x), {"dtype": "float4_e2m1fn", "shape": [1], "bytes": "00"}]))
                        imported = subprocess.run([_tool("tspc-import"), "--format=onnx"], input=m.SerializeToString(), capture_output=True, check=True).stdout
                        ir0_bc = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--emit-bytecode"], input=imported, capture_output=True, check=True).stdout
                        ir1_bc = subprocess.run([_tool("tspc-opt"), "--tsp-structure", "--emit-bytecode"], input=ir0_bc, capture_output=True, check=True).stdout
                        r0 = subprocess.run([_tool("tspc-ir-check"), str(args_path), td], input=ir0_bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": "mandatory"}, check=True)
                        r1 = subprocess.run([_tool("tspc-ir-check"), str(args_path), td], input=ir1_bc, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": "mandatory"}, check=True)
                        out = json.loads(r0.stdout)["outputs"][0]
                        self.assertEqual(out, json.loads(r1.stdout)["outputs"][0])
                self.assertEqual(out["dtype"], "float4_e2m1fn")
                self.assertEqual(out["bytes"], "000802070f070f070f08")

    def test_legacy_scatter_axis(self):
        data = np.zeros((3, 3), dtype=np.float32)
        indices = np.array([[1, 0, 2], [0, 2, 1]], dtype=np.int64)
        updates = np.array([[1.0, 1.1, 1.2], [2.0, 2.1, 2.2]], dtype=np.float32)
        for ax in (0, 1, -1):
            with self.subTest(axis=ax):
                m = _model(
                    [h.make_node("Scatter", ["data", "indices", "updates"], ["y"], axis=ax)],
                    [
                        h.make_tensor_value_info("data", T.FLOAT, [3, 3]),
                        h.make_tensor_value_info("indices", T.INT64, [2, 3]),
                        h.make_tensor_value_info("updates", T.FLOAT, [2, 3]),
                    ],
                    [h.make_tensor_value_info("y", T.FLOAT, [3, 3])],
                    opset=10,
                    ir_version=8,
                )
                out = self._match_ir1(m, {"data": data, "indices": indices, "updates": updates})
                want = data.copy()
                k = ax if ax >= 0 else ax + data.ndim
                for r in range(2):
                    for c in range(3):
                        pos = [r, c]
                        pos[k] = int(indices[r, c])
                        want[pos[0], pos[1]] = updates[r, c]
                self.assertEqual(out["bytes"], want.tobytes().hex())


if __name__ == "__main__":
    unittest.main()
