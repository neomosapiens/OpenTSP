"""Regression tests for ONNX Cast-24 -> FLOAT8E8M0.
Uses an independent ONNX Cast-24 spec byte oracle (NOT onnx.reference, whose 1.23.2
ReferenceEvaluator disagrees on +0 saturate=0 and +inf saturate=1) across f16/bf16/f32/f64,
all 6 (saturate, round_mode) pairs, IR-0/IR-1 mandatory/selected observers, and public
compile_onnx + load/invoke real ISS (mini/ref) including IsNaN(Cast(x, E8M0))."""
import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _tool(name):
    env_key = {"tspc-import": "TSPC_IMPORT", "tspc-opt": "TSPC_OPT", "tspc-ir-check": "TSPC_IR_CHECK"}[name]
    return os.environ[env_key] if os.getenv(env_key) else str(Path(os.environ["TSPC_OPT"]).with_name(name))


def _spec_e8m0_bytes(vals, sat, rm):
    """Independent exact ONNX 1.23.2 Cast-24 FLOAT8E8M0 byte oracle for non-negative inputs."""
    out = []
    for v in vals:
        x = float(v)
        if math.isnan(x) or x < 0.0:
            out.append(255)
        elif math.isinf(x):
            out.append(254 if sat else 255)
        elif x == 0.0:
            out.append(0 if sat else 255)
        elif sat == 0 and rm == "nearest" and (x < math.ldexp(1.0, -127) or x > math.ldexp(1.0, 127)):
            out.append(255)
        else:
            m, e = math.frexp(x)
            up = (m >= 0.75) if rm == "nearest" else ((m > 0.5) if rm == "up" else False)
            code = e + int(up) + 126
            if code < 0:
                out.append(0 if sat else 255)
            elif code > 254:
                out.append(254 if sat else 255)
            else:
                out.append(code)
    return bytes(out)


def _tensor_json(arr, dtype_name):
    return {"dtype": dtype_name, "shape": list(arr.shape), "bytes": arr.tobytes().hex()}


def _make_model(src_onnx, n, sat, rm, with_isnan=False):
    nodes = [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E8M0, saturate=sat, round_mode=rm)]
    outs = [h.make_tensor_value_info("y", T.FLOAT8E8M0, [n])]
    if with_isnan:
        # ONNX 1.23.2 IsNaN does not accept tensor(float8e8m0) directly; widen back to FLOAT first.
        nodes.append(h.make_node("Cast", ["y"], ["yf"], to=T.FLOAT))
        nodes.append(h.make_node("IsNaN", ["yf"], ["is_nan"]))
        outs.append(h.make_tensor_value_info("is_nan", T.BOOL, [n]))
    m = h.make_model(
        h.make_graph(nodes, "e8m0_cast24", [h.make_tensor_value_info("x", src_onnx, [n])], outs),
        opset_imports=[h.make_opsetid("", 24)],
        ir_version=12,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _observe_all(model, feeds_json):
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "input.json"
        fp.write_text(json.dumps(feeds_json))
        ir0 = subprocess.run([_tool("tspc-import"), "--format=onnx"],
                             input=model.SerializeToString(), capture_output=True, check=True).stdout
        ir1m = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--tsp-structure", "--emit-bytecode"],
                              input=ir0, capture_output=True, check=True).stdout
        ir1s = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all",
                               "--emit-bytecode"], input=ir0, capture_output=True, check=True).stdout
        res = []
        for ir, mode in ((ir0, "mandatory"), (ir1m, "mandatory"), (ir1s, "selected")):
            r = subprocess.run([_tool("tspc-ir-check"), str(fp), td], input=ir, capture_output=True,
                               env={**os.environ, "TSPC_CHECK_MODE": mode})
            if r.returncode != 0:
                raise RuntimeError(r.stderr.decode(errors="replace"))
            res.append(json.loads(r.stdout)["outputs"])
        return res


class TestE8M0Cast24(unittest.TestCase):
    def test_f32_all_modes_saturate_observers_and_iss(self):
        vals = np.array([
            0.0, np.inf, np.nan,
            np.float32(2.0 ** -128),
            np.nextafter(np.float32(2.0 ** -128), np.float32(np.inf)),
            np.float32(1.5 * 2.0 ** -128),
            np.nextafter(np.float32(2.0 ** -127), np.float32(0.0)),
            np.float32(2.0 ** -127),
            np.nextafter(np.float32(2.0 ** -127), np.float32(np.inf)),
            np.float32(1.5 * 2.0 ** -127),
            1.0, 1.5, 2.0,
            np.float32(2.0 ** 127),
            np.nextafter(np.float32(2.0 ** 127), np.float32(np.inf)),
            np.float32(1.5 * 2.0 ** 127),
        ], dtype=np.float32)
        for sat in (1, 0):
            for rm in ("up", "nearest", "down"):
                want_y = _spec_e8m0_bytes(vals, sat, rm)
                want_nan = bytes(1 if b == 255 else 0 for b in want_y)
                m = _make_model(T.FLOAT, len(vals), sat, rm, with_isnan=True)
                with self.subTest(saturate=sat, round_mode=rm):
                    o0, o1m, o1s = _observe_all(m, [_tensor_json(vals, "float32")])
                    for o in (o0, o1m, o1s):
                        self.assertEqual(o[0]["dtype"], "float8_e8m0fnu")
                        self.assertEqual(o[0]["bytes"], want_y.hex())
                        self.assertEqual(o[1]["bytes"], want_nan.hex())
                    for prof in ("mini", "ref"):
                        with tempfile.TemporaryDirectory() as td:
                            mp = Path(td) / "m.onnx"
                            mp.write_bytes(m.SerializeToString())
                            with load(compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile=prof))) as run:
                                outs = list(run.invoke({"x": vals}).outputs.values())
                            self.assertEqual(np.asarray(outs[0]).tobytes(), want_y)
                            self.assertEqual(np.asarray(outs[1]).astype(np.uint8).tobytes(), want_nan)

    def test_f16_bf16_f64_sources_observers_and_iss(self):
        cases = (
            (T.FLOAT16, "float16", np.array([0.0, np.inf, np.nan, np.float16(2.0 ** -24), 1.0, 1.5, 2.0, 65504.0], dtype=np.float16)),
            (T.BFLOAT16, "bfloat16", np.array([0.0, np.inf, np.nan, 2.0 ** -128, 2.0 ** -127, 1.5, 2.0 ** 127, 2.0 ** 127], dtype=ml_dtypes.bfloat16)),
            (T.DOUBLE, "float64", np.array([
                0.0, np.inf, np.nan,
                2.0 ** -128, np.nextafter(2.0 ** -128, np.inf),
                2.0 ** -127, np.nextafter(2.0 ** -127, np.inf),
                1.5, 2.0 ** 127, np.nextafter(2.0 ** 127, np.inf), 2.0 ** 128,
            ], dtype=np.float64)),
        )
        for src_onnx, dt_name, vals in cases:
            for sat, rm in ((1, "up"), (0, "nearest"), (0, "down")):
                want_y = _spec_e8m0_bytes(vals, sat, rm)
                m = _make_model(src_onnx, len(vals), sat, rm, with_isnan=False)
                with self.subTest(dtype=dt_name, saturate=sat, round_mode=rm):
                    o0, o1m, o1s = _observe_all(m, [_tensor_json(vals, dt_name)])
                    for o in (o0, o1m, o1s):
                        self.assertEqual(o[0]["dtype"], "float8_e8m0fnu")
                        self.assertEqual(o[0]["bytes"], want_y.hex())
                    with tempfile.TemporaryDirectory() as td:
                        mp = Path(td) / "m.onnx"
                        mp.write_bytes(m.SerializeToString())
                        with load(compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile="mini"))) as run:
                            got = np.asarray(next(iter(run.invoke({"x": vals}).outputs.values())))
                        self.assertEqual(got.tobytes(), want_y)


if __name__ == "__main__":
    unittest.main()
