"""Focused tests for ONNX 1.23.2 Cast-24 / CastLike-24 (saturate=0, round_mode=nearest) raw-range rule.

Per pinned ONNX 1.23.2 doc_strings.cc (e1ac8e74b620bbdc7ba07f0440806bd93f651a28):
- For saturate=0, round_mode="nearest" into FLOAT8E8M0, inputs 0 <= x < 2^-127 or x > 2^127
  map to 0xFF (NaN) BEFORE rounding (including [3m/4, m) and (M, 3M/2)).
- Exact endpoints x == 2^-127 -> 0x00 and x == 2^127 -> 0xFE.
- Other 5 (saturate, round_mode) pairs and StableHLO convert remain unchanged.
Uses an independent exact Fraction / bit-decoded oracle (NOT onnx.reference).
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

M_LO = Fraction(1, 1 << 127)
M_HI = Fraction(1 << 127, 1)


def _tool(name: str) -> str:
    env_key = {"tspc-import": "TSPC_IMPORT", "tspc-opt": "TSPC_OPT", "tspc-ir-check": "TSPC_IR_CHECK"}[name]
    return os.environ[env_key] if os.getenv(env_key) else str(Path(os.environ["TSPC_OPT"]).with_name(name))


def _f32_to_frac(bits: int) -> Fraction | None:
    if bits & 0x80000000:
        return None
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        return None
    if exp == 0:
        return Fraction(frac, 1 << 149)
    e = exp - 127
    num = (1 << 23) | frac
    return Fraction(num << (e - 23), 1) if e >= 23 else Fraction(num, 1 << (23 - e))


def _f64_to_frac(bits: int) -> Fraction | None:
    if bits & (1 << 63):
        return None
    exp = (bits >> 52) & 0x7FF
    frac = bits & ((1 << 52) - 1)
    if exp == 0x7FF:
        return None
    if exp == 0:
        return Fraction(frac, 1 << 1074)
    e = exp - 1023
    num = (1 << 52) | frac
    return Fraction(num << (e - 52), 1) if e >= 52 else Fraction(num, 1 << (52 - e))


def _oracle_e8m0(x: Fraction | None, sat: int, rm: str) -> int:
    if x is None or x < 0:
        return 0xFF
    if x == 0:
        return 0x00 if sat else 0xFF
    if sat == 0 and rm == "nearest" and (x < M_LO or x > M_HI):
        return 0xFF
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
    return 0x00 if (x < M_LO and sat) else (0xFE if (x > M_HI and sat) else 0xFF)


def _check_all(tc: unittest.TestCase, name: str, op_kind: str, src_t: int, dt_name: str, arr: np.ndarray, exp: bytes, sat: int = 0, rm: str = "nearest") -> None:
    n = len(arr)
    inputs = [h.make_tensor_value_info("x", src_t, [n])]
    if op_kind == "Cast":
        nodes = [h.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E8M0, saturate=sat, round_mode=rm)]
        feed = {"x": arr}
        feed_j = [{"dtype": dt_name, "shape": [n], "bytes": arr.tobytes().hex()}]
    else:
        inputs.append(h.make_tensor_value_info("like", T.FLOAT8E8M0, [1]))
        nodes = [h.make_node("CastLike", ["x", "like"], ["y"], saturate=sat, round_mode=rm)]
        la = np.zeros([1], dtype=ml_dtypes.float8_e8m0fnu)
        feed = {"x": arr, "like": la}
        feed_j = [{"dtype": dt_name, "shape": [n], "bytes": arr.tobytes().hex()}, {"dtype": "float8_e8m0fnu", "shape": [1], "bytes": la.tobytes().hex()}]
    m = h.make_model(
        h.make_graph(nodes, name, inputs, [h.make_tensor_value_info("y", T.FLOAT8E8M0, [n])]),
        opset_imports=[h.make_opsetid("", 24)],
        ir_version=12,
    )
    onnx.checker.check_model(m, full_check=True)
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


class TestOnnxE8M0ZeroNearestRange(unittest.TestCase):
    def test_f32_neighbors_cast_and_castlike(self) -> None:
        lo_bits = [0x00000000, 0x00000001, 0x00300000, 0x003FFFFF, 0x00400000, 0x00400001]
        hi_bits = [0x7F000000, 0x7F000001, 0x7F3FFFFF, 0x7F400000, 0x7F800000, 0x7FC00000]
        for label, bits in (("f32_lo", lo_bits), ("f32_hi", hi_bits)):
            arr = np.array(bits, dtype=np.uint32).view(np.float32)
            exp = bytes(_oracle_e8m0(_f32_to_frac(b), 0, "nearest") for b in bits)
            for op_kind in ("Cast", "CastLike"):
                with self.subTest(case=label, op=op_kind):
                    _check_all(self, f"{op_kind.lower()}_{label}", op_kind, T.FLOAT, "float32", arr, exp, 0, "nearest")

    def test_f64_neighbors_and_ties_cast_and_castlike(self) -> None:
        bits = [
            0x0000000000000000,  # +0.0 -> ff
            0x37FFFFFFFFFFFFFF,  # m - 2^-180 -> ff
            0x3800000000000000,  # m -> 00
            0x3800000000000001,  # m + 2^-179 -> 00
            0x47E0000000000000,  # M -> fe
            0x47E0000000000001,  # M + 2^75 -> ff
            0x47EFFFFFFFFFFFFF,  # just below 2^128 -> ff
            0x47F0000000000000,  # 2^128 -> ff
            0x7FF0000000000000,  # +Inf -> ff
            0x7FF8000000000000,  # +NaN -> ff
        ]
        arr = np.array(bits, dtype=np.uint64).view(np.float64)
        exp = bytes(_oracle_e8m0(_f64_to_frac(b), 0, "nearest") for b in bits)
        for op_kind in ("Cast", "CastLike"):
            with self.subTest(case="f64_edges", op=op_kind):
                _check_all(self, f"{op_kind.lower()}_f64_edges", op_kind, T.DOUBLE, "float64", arr, exp, 0, "nearest")

        # Tie neighbors inside [m, M] must remain exact (1.5 - 2^-52 -> 7f, 1.5 -> 80, 1.5 + 2^-52 -> 80).
        tie_vals = [1.5 - 2.0 ** -52, 1.5, 1.5 + 2.0 ** -52, 3.0 - 2.0 ** -51, 3.0, 3.0 + 2.0 ** -51]
        tie_arr = np.array(tie_vals, dtype=np.float64)
        tie_exp = bytes(_oracle_e8m0(_f64_to_frac(int(b)), 0, "nearest") for b in tie_arr.view(np.uint64))
        _check_all(self, "cast_f64_ties", "Cast", T.DOUBLE, "float64", tie_arr, tie_exp, 0, "nearest")

    def test_f64_saturate_1_up_preserves_finite_2_128(self) -> None:
        vals = [1.0 + 2.0 ** -52, 2.0 ** 127, np.nextafter(2.0 ** 127, np.inf), 2.0 ** 128, np.inf]
        arr = np.array(vals, dtype=np.float64)
        exp = bytes([0x80, 0xFE, 0xFE, 0xFE, 0xFE])
        _check_all(self, "cast_f64_1_up", "Cast", T.DOUBLE, "float64", arr, exp, 1, "up")

    def test_bf16_and_f16_neighbors(self) -> None:
        # bf16 has 7 mantissa bits and bias 127: 0x0020 = 2^-128 (< m -> ff), 0x003f = m - 2^-134 (< m -> ff),
        # 0x0040 = 2^-127 (= m -> 00), 0x0041 = m + 2^-133 (-> 00), 0x7f00 = 2^127 (= M -> fe), 0x7f01 > M (-> ff).
        bf_bits = np.array([0x0000, 0x0020, 0x003F, 0x0040, 0x0041, 0x7F00, 0x7F01, 0x7F80, 0x7FC0], dtype=np.uint16)
        bf_arr = bf_bits.view(ml_dtypes.bfloat16)
        _check_all(self, "cast_bf16_edges", "Cast", T.BFLOAT16, "bfloat16", bf_arr, bytes([0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFE, 0xFF, 0xFF, 0xFF]), 0, "nearest")
        # f16 all positive finite values >= 2^-24 >> m; 0 -> ff, 2^-24 -> 67, 1.0 -> 7f, 65504 -> 8f, +inf -> ff.
        f16_arr = np.array([0.0, np.float16(2.0 ** -24), 1.0, 65504.0, np.inf], dtype=np.float16)
        _check_all(self, "cast_f16_edges", "Cast", T.FLOAT16, "float16", f16_arr, bytes([0xFF, 0x67, 0x7F, 0x8F, 0xFF]), 0, "nearest")


if __name__ == "__main__":
    unittest.main()
