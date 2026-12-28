"""Regression tests for ONNX Cast-24 / CastLike-24 wide-integer double rounding (interior values).

Uses an independent exact Fraction / integer dyadic oracle (NOT onnx.reference,
host float, frexp, or shared conversion). Covers signed/unsigned int32/int64 ->
bf16, f16, f8E8M0FNU, f8E4M3FN, f8E5M2 across IR-0, IR-1 (mandatory/selected),
and public compile_onnx + load/invoke on real ISS (ref & mini, optimize=False/True).
Leaves all ONNX E8M0 outside-range / negative / special-case policies unchanged.
"""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_onnx


def _tool(name: str) -> str:
    env_key = {"tspc-import": "TSPC_IMPORT", "tspc-opt": "TSPC_OPT", "tspc-ir-check": "TSPC_IR_CHECK"}[name]
    return os.environ[env_key] if os.getenv(env_key) else str(Path(os.environ["TSPC_OPT"]).with_name(name))


def _oracle_e8m0_int(v: int, sat: int, rm: str) -> int:
    if v < 0:
        return 0xFF
    if v == 0:
        return 0x00 if sat else 0xFF
    x = Fraction(v, 1)
    for c in range(255):
        e = c - 127
        lo = Fraction(1 << e, 1) if e >= 0 else Fraction(1, 1 << (-e))
        hi = lo * 2
        if x == lo:
            return c
        if lo < x < hi:
            if rm == "down":
                return c
            if rm == "up":
                return c + 1 if c < 254 else (0xFE if sat else 0xFF)
            return (c + 1 if c < 254 else (0xFE if sat else 0xFF)) if 2 * x >= 3 * lo else c
    return 0xFE if sat else 0xFF


def _oracle_bf16_int_bytes(vals: list[int]) -> bytes:
    """Exact integer round-to-nearest-even to bfloat16 (little-endian uint16)."""
    out = bytearray()
    for v in vals:
        if v == 0:
            out.extend((0).to_bytes(2, "little"))
            continue
        sign = 1 if v < 0 else 0
        mag = -v if v < 0 else v
        bit_len = mag.bit_length()
        exp = bit_len - 1
        if bit_len <= 8:
            sig = mag << (8 - bit_len)
        else:
            shift = bit_len - 8
            q = mag >> shift
            rem = mag & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            inc = 1 if (rem > half or (rem == half and (q & 1))) else 0
            sig = q + inc
            if sig == 0x100:
                sig >>= 1
                exp += 1
        bits = (sign << 15) | ((exp + 127) << 7) | (sig & 0x7F)
        out.extend(bits.to_bytes(2, "little"))
    return bytes(out)


def _make_model(op_kind: str, name: str, src_t: int, dst_t: int, n: int, sat: int, rm: str) -> onnx.ModelProto:
    inputs = [h.make_tensor_value_info("x", src_t, [n])]
    if op_kind == "Cast":
        nodes = [h.make_node("Cast", ["x"], ["y"], to=dst_t, saturate=sat, round_mode=rm)]
    else:
        inputs.append(h.make_tensor_value_info("like", dst_t, [1]))
        nodes = [h.make_node("CastLike", ["x", "like"], ["y"], saturate=sat, round_mode=rm)]
    m = h.make_model(
        h.make_graph(nodes, name, inputs, [h.make_tensor_value_info("y", dst_t, [n])]),
        opset_imports=[h.make_opsetid("", 24)],
        ir_version=12,
    )
    onnx.checker.check_model(m, full_check=True)
    return m


def _check_all(tc: unittest.TestCase, name: str, op_kind: str, src_t: int, dt_name: str, np_dt, vals: list[int], dst_t: int, dst_name: str, exp: bytes, sat: int = 1, rm: str = "up") -> None:
    arr = np.array(vals, dtype=np_dt)
    m = _make_model(op_kind, name, src_t, dst_t, len(vals), sat, rm)
    feed = {"x": arr}
    feed_j = [{"dtype": dt_name, "shape": [len(vals)], "bytes": arr.tobytes().hex()}]
    if op_kind == "CastLike":
        like_np_dt = {
            T.FLOAT8E8M0: ml_dtypes.float8_e8m0fnu,
            T.FLOAT8E4M3FN: ml_dtypes.float8_e4m3fn,
            T.FLOAT8E5M2: ml_dtypes.float8_e5m2,
            T.BFLOAT16: ml_dtypes.bfloat16,
            T.FLOAT16: np.float16,
        }[dst_t]
        like_arr = np.zeros([1], dtype=like_np_dt)
        feed["like"] = like_arr
        feed_j.append({"dtype": dst_name, "shape": [1], "bytes": like_arr.tobytes().hex()})
    exp_hex = exp.hex()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "in.json"
        fp.write_text(json.dumps(feed_j), encoding="utf-8")
        ir0 = subprocess.run([_tool("tspc-import"), "--format=onnx"], input=m.SerializeToString(), capture_output=True, check=True).stdout
        ir1m = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], input=ir0, capture_output=True, check=True).stdout
        ir1s = subprocess.run([_tool("tspc-opt"), "--tsp-semantics", "--tsp-structure", "--tsp-optimize=passes=all", "--emit-bytecode"], input=ir0, capture_output=True, check=True).stdout
        for stage, ir, mode in (("ir0", ir0, "mandatory"), ("ir1m", ir1m, "mandatory"), ("ir1s", ir1s, "selected")):
            r = subprocess.run([_tool("tspc-ir-check"), str(fp), td], input=ir, capture_output=True, env={**os.environ, "TSPC_CHECK_MODE": mode})
            tc.assertEqual(r.returncode, 0, f"{name}/{stage}: {r.stderr.decode(errors='replace')}")
            got = json.loads(r.stdout)["outputs"][0]["bytes"]
            tc.assertEqual(got, exp_hex, f"{name}/{stage}: got {got} != exp {exp_hex}")
        mp = Path(td) / "m.onnx"
        mp.write_bytes(m.SerializeToString())
        for prof in ("ref", "mini"):
            for opt in (False, True):
                with load(compile_onnx(mp, work_dir=td, config=DeploymentConfig(profile=prof, optimize=opt))) as run:
                    out = next(iter(run.invoke(feed).outputs.values()))
                got_hex = np.asarray(out).view(np.uint8).tobytes().hex()
                tc.assertEqual(got_hex, exp_hex, f"{name}/{prof}/opt={opt}: got {got_hex} != exp {exp_hex}")


class TestOnnxWideNarrowCast(unittest.TestCase):
    def test_e8m0_wide_int_cast_and_castlike_no_double_rounding(self) -> None:
        ui32_v = [0, 1, 25165823, 25165824, 25165825, (1 << 32) - 1]
        si32_v = [0, 1, 25165823, 25165824, 25165825, (1 << 31) - 1]
        mid63 = 3 * (1 << 62)
        ui64_v = [0, 1, mid63 - 1, mid63, mid63 + 1, (1 << 64) - 1]
        mid62 = 3 * (1 << 61)
        si64_v = [0, 1, mid62 - 1, mid62, mid62 + 1, (1 << 63) - 1]
        cases = (
            ("cast_ui32_e8m0_0n", "Cast", T.UINT32, "uint32", np.uint32, ui32_v, 0, "nearest"),
            ("castlike_ui32_e8m0_0n", "CastLike", T.UINT32, "uint32", np.uint32, ui32_v, 0, "nearest"),
            ("cast_si32_e8m0_0n", "Cast", T.INT32, "int32", np.int32, si32_v, 0, "nearest"),
            ("cast_ui64_e8m0_0n", "Cast", T.UINT64, "uint64", np.uint64, ui64_v, 0, "nearest"),
            ("castlike_ui64_e8m0_0n", "CastLike", T.UINT64, "uint64", np.uint64, ui64_v, 0, "nearest"),
            ("cast_si64_e8m0_0n", "Cast", T.INT64, "int64", np.int64, si64_v, 0, "nearest"),
            ("cast_ui64_e8m0_1u", "Cast", T.UINT64, "uint64", np.uint64, [0, 1, (1 << 63) + 1, (1 << 64) - 1], 1, "up"),
            ("cast_ui64_e8m0_1d", "Cast", T.UINT64, "uint64", np.uint64, [0, 1, (1 << 64) - 1], 1, "down"),
            ("cast_si64_e8m0_1u", "Cast", T.INT64, "int64", np.int64, [0, 1, (1 << 62) + 1, (1 << 63) - 1], 1, "up"),
            ("cast_si64_e8m0_1d", "Cast", T.INT64, "int64", np.int64, [0, 1, (1 << 63) - 1], 1, "down"),
        )
        for name, op_kind, src_t, dt_name, np_dt, vals, sat, rm in cases:
            with self.subTest(case=name):
                exp = bytes(_oracle_e8m0_int(v, sat, rm) for v in vals)
                _check_all(self, name, op_kind, src_t, dt_name, np_dt, vals, T.FLOAT8E8M0, "float8_e8m0fnu", exp, sat, rm)

    def test_bf16_wide_int_cast_and_castlike_no_double_rounding(self) -> None:
        ui32_v = [0, 1, 16842751, 16842752, 16842753]
        si32_v = [-16842753, -16842752, -16842751, 0, 16842751, 16842752, 16842753]
        for name, op_kind, src_t, dt_name, np_dt, vals in (
            ("cast_ui32_bf16", "Cast", T.UINT32, "uint32", np.uint32, ui32_v),
            ("castlike_ui32_bf16", "CastLike", T.UINT32, "uint32", np.uint32, ui32_v),
            ("cast_si32_bf16", "Cast", T.INT32, "int32", np.int32, si32_v),
        ):
            with self.subTest(case=name):
                _check_all(self, name, op_kind, src_t, dt_name, np_dt, vals, T.BFLOAT16, "bfloat16", _oracle_bf16_int_bytes(vals), 0, "nearest")

    def test_compact_fp8_and_f16_interior_preservation(self) -> None:
        # Interior values exact in binary32 (no double rounding expected).
        _check_all(self, "cast_ui32_f16", "Cast", T.UINT32, "uint32", np.uint32, [0, 1, 16, 1024, 65504], T.FLOAT16, "float16", np.array([0, 1, 16, 1024, 65504], dtype=np.float16).tobytes(), 1, "nearest")
        _check_all(self, "cast_ui32_e4m3fn", "Cast", T.UINT32, "uint32", np.uint32, [0, 1, 8, 448], T.FLOAT8E4M3FN, "float8_e4m3fn", np.array([0, 1, 8, 448], dtype=ml_dtypes.float8_e4m3fn).tobytes(), 1, "nearest")
        _check_all(self, "cast_ui32_e5m2", "Cast", T.UINT32, "uint32", np.uint32, [0, 1, 16, 57344], T.FLOAT8E5M2, "float8_e5m2", np.array([0, 1, 16, 57344], dtype=ml_dtypes.float8_e5m2).tobytes(), 1, "nearest")


if __name__ == "__main__":
    unittest.main()
