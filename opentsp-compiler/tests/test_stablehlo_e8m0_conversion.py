"""Regression tests for StableHLO convert -> f8E8M0FNU and integer->compact-float rounding.

Follows pinned StableHLO Element.cpp (lines 755-810) and LLVM APFloat.cpp
(semFloat8E8M0FNU: hasZero=false, hasSignedRepr=false, NanOnly/AllOnes=0xFF):
- Negative inputs (including -0.0, -Inf, -NaN), +NaN, +Inf, and values >= 1.5 * 2^127 -> 0xFF
- +0.0 and positive finite values below 2^-127 -> 0x00 (smallest normal 2^-127)
- Positive finite values >= 2^-127 round to nearest power of two (ties away from zero / up:
  within [2^k, 2^(k+1)), values < 1.5*2^k -> 2^k, values >= 1.5*2^k -> 2^(k+1)).
- Wide integer sources (i32/ui32/i64/ui64) round-to-odd in binary32 before final narrowing
  so no double rounding occurs (e.g., ui32 25165823 -> 0x97, not 0x98; ui32 16842753 -> bf16 0x4b81).
Kept separate from ONNX Cast-24 saturate=0 semantics tested in test_e8m0_cast.py.
"""
from fractions import Fraction
import struct
import tempfile
import unittest

import numpy as np

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo


def _oracle_e8m0_exact(val: Fraction | None, *, is_neg_or_nonfinite: bool = False) -> int:
    """Independent exact rational oracle for pinned StableHLO convert -> f8E8M0FNU.

    Never uses host float, frexp, or shared conversion routines.
    """
    if is_neg_or_nonfinite or val is None or val < 0:
        return 0xFF
    if val == 0 or val < Fraction(1, 1 << 127):
        return 0x00
    for code in range(0, 255):
        exp = code - 127
        lo = Fraction(1 << exp, 1) if exp >= 0 else Fraction(1, 1 << (-exp))
        mid = lo * Fraction(3, 2)
        if val < mid:
            return code
    return 0xFF


def _oracle_f32_bits_to_e8m0(bits: int) -> int:
    if bits & 0x80000000:
        return 0xFF
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        return 0xFF
    if exp == 0:
        if frac == 0:
            return 0x00
        return _oracle_e8m0_exact(Fraction(frac, 1 << 149))
    e = exp - 127
    num = (1 << 23) | frac
    if e >= 23:
        return _oracle_e8m0_exact(Fraction(num << (e - 23), 1))
    return _oracle_e8m0_exact(Fraction(num, 1 << (23 - e)))


def _f64_hex(val: float) -> str:
    return f"0x{struct.unpack('<Q', struct.pack('<d', val))[0]:016X}"


def _f16_hex(bits: int) -> str:
    return f"0x{bits & 0xFFFF:04X}"


def _run_public(mlir: str, profile: str, optimize: bool) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        compiled = compile_stablehlo(mlir, work_dir=td, config=cfg)
        with load(compiled) as run:
            out = next(iter(run.invoke({}).outputs.values()))
        return np.asarray(out).view(np.uint8).tobytes()


class TestStableHloE8M0Conversion(unittest.TestCase):
    def _assert_bytes(self, name: str, mlir: str, expected: bytes) -> None:
        for profile in ("ref", "mini"):
            for optimize in (False, True):
                with self.subTest(case=name, profile=profile, optimize=optimize):
                    got = _run_public(mlir, profile, optimize)
                    self.assertEqual(
                        got,
                        expected,
                        f"{name}/{profile}/opt={optimize}: got {got.hex()} != exp {expected.hex()}",
                    )

    def test_f32_boundaries(self) -> None:
        hex_bits = [
            0x80000001,  # -subnormal
            0xBF800000,  # -1.0
            0x80000000,  # -0.0
            0x00000000,  # +0.0
            0x00000001,  # f32 min subnormal (2^-149)
            0x00200000,  # 2^-128 (< 2^-127)
            0x00400000,  # 2^-127 (smallest E8M0)
            0x005FFFFF,  # just below 1.5 * 2^-127 -> 0x00
            0x00600000,  # 1.5 * 2^-127 (tie) -> 0x01
            0x3F800000,  # 1.0 -> 0x7F
            0x3FBFFFFF,  # just below 1.5 -> 0x7F
            0x3FC00000,  # 1.5 (tie) -> 0x80
            0x40000000,  # 2.0 -> 0x80
            0x7F000000,  # 2^127 -> 0xFE
            0x7F3FFFFF,  # just below 1.5 * 2^127 -> 0xFE
            0x7F400000,  # 1.5 * 2^127 (overflow tie) -> 0xFF
            0x7F800000,  # +Inf -> 0xFF
            0xFF800000,  # -Inf -> 0xFF
            0x7FC00000,  # +qNaN -> 0xFF
            0xFFC00000,  # -qNaN -> 0xFF
        ]
        exp = bytes(_oracle_f32_bits_to_e8m0(b) for b in hex_bits)
        vals = [f"0x{b:08X}" for b in hex_bits]
        mlir = (
            f"func.func @main() -> tensor<{len(vals)}xf8E8M0FNU> {{\n"
            f"  %x = stablehlo.constant dense<[{', '.join(vals)}]> : tensor<{len(vals)}xf32>\n"
            f"  %y = stablehlo.convert %x : (tensor<{len(vals)}xf32>) -> tensor<{len(vals)}xf8E8M0FNU>\n"
            f"  return %y : tensor<{len(vals)}xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("f32_boundaries", mlir, exp)

    def test_bf16_boundaries(self) -> None:
        mlir = (
            "func.func @main() -> tensor<6xf8E8M0FNU> {\n"
            "  %x = stablehlo.constant dense<[-1.0, -0.0, 0.0, 1.0, 0xFF80, 0xFFC0]> : tensor<6xbf16>\n"
            "  %y = stablehlo.convert %x : (tensor<6xbf16>) -> tensor<6xf8E8M0FNU>\n"
            "  return %y : tensor<6xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("bf16_boundaries", mlir, bytes([0xFF, 0xFF, 0x00, 0x7F, 0xFF, 0xFF]))

    def test_f16_boundaries(self) -> None:
        vals = ["-1.0", "-0.0", "0.0", "1.0", "2.0", _f16_hex(0x7C00), _f16_hex(0xFC00), _f16_hex(0x7E00)]
        mlir = (
            "func.func @main() -> tensor<8xf8E8M0FNU> {\n"
            f"  %x = stablehlo.constant dense<[{', '.join(vals)}]> : tensor<8xf16>\n"
            "  %y = stablehlo.convert %x : (tensor<8xf16>) -> tensor<8xf8E8M0FNU>\n"
            "  return %y : tensor<8xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("f16_boundaries", mlir, bytes([0xFF, 0xFF, 0x00, 0x7F, 0x80, 0xFF, 0xFF, 0xFF]))

    def test_f64_boundaries(self) -> None:
        vals = [
            "-1.0", "-0.0", "0.0",
            _f64_hex(2.0 ** -128), _f64_hex(2.0 ** -127),
            "1.0", _f64_hex(2.0 ** 127), _f64_hex(2.0 ** 128),
            _f64_hex(float("inf")), _f64_hex(float("nan")),
        ]
        mlir = (
            "func.func @main() -> tensor<10xf8E8M0FNU> {\n"
            f"  %x = stablehlo.constant dense<[{', '.join(vals)}]> : tensor<10xf64>\n"
            "  %y = stablehlo.convert %x : (tensor<10xf64>) -> tensor<10xf8E8M0FNU>\n"
            "  return %y : tensor<10xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("f64_boundaries", mlir, bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0x7F, 0xFE, 0xFF, 0xFF, 0xFF]))

    def test_int_boundaries(self) -> None:
        mlir_si32 = (
            "func.func @main() -> tensor<5xf8E8M0FNU> {\n"
            "  %x = stablehlo.constant dense<[-2, -1, 0, 1, 2]> : tensor<5xi32>\n"
            "  %y = stablehlo.convert %x : (tensor<5xi32>) -> tensor<5xf8E8M0FNU>\n"
            "  return %y : tensor<5xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("si32_boundaries", mlir_si32, bytes([_oracle_e8m0_exact(Fraction(v)) for v in (-2, -1, 0, 1, 2)]))
        mlir_ui8 = (
            "func.func @main() -> tensor<4xf8E8M0FNU> {\n"
            "  %x = stablehlo.constant dense<[0, 1, 2, 128]> : tensor<4xui8>\n"
            "  %y = stablehlo.convert %x : (tensor<4xui8>) -> tensor<4xf8E8M0FNU>\n"
            "  return %y : tensor<4xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("ui8_boundaries", mlir_ui8, bytes([_oracle_e8m0_exact(Fraction(v)) for v in (0, 1, 2, 128)]))

    def test_wide_int_no_double_rounding_e8m0(self) -> None:
        ui32_vals = [0, 1, 25165823, 25165824, 25165825, (1 << 32) - 1]
        exp_ui32 = bytes(_oracle_e8m0_exact(Fraction(v)) for v in ui32_vals)
        mlir_ui32 = (
            f"func.func @main() -> tensor<{len(ui32_vals)}xf8E8M0FNU> {{\n"
            f"  %x = stablehlo.constant dense<[{', '.join(str(v) for v in ui32_vals)}]> : tensor<{len(ui32_vals)}xui32>\n"
            f"  %y = stablehlo.convert %x : (tensor<{len(ui32_vals)}xui32>) -> tensor<{len(ui32_vals)}xf8E8M0FNU>\n"
            f"  return %y : tensor<{len(ui32_vals)}xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("ui32_wide_e8m0", mlir_ui32, exp_ui32)

        si32_vals = [-(1 << 31), -25165823, -1, 0, 25165823, 25165824, 25165825, (1 << 31) - 1]
        exp_si32 = bytes(_oracle_e8m0_exact(Fraction(v)) for v in si32_vals)
        mlir_si32 = (
            f"func.func @main() -> tensor<{len(si32_vals)}xf8E8M0FNU> {{\n"
            f"  %x = stablehlo.constant dense<[{', '.join(str(v) for v in si32_vals)}]> : tensor<{len(si32_vals)}xi32>\n"
            f"  %y = stablehlo.convert %x : (tensor<{len(si32_vals)}xi32>) -> tensor<{len(si32_vals)}xf8E8M0FNU>\n"
            f"  return %y : tensor<{len(si32_vals)}xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("si32_wide_e8m0", mlir_si32, exp_si32)

        mid63 = 3 * (1 << 62)
        ui64_vals = [0, 1, mid63 - 1, mid63, mid63 + 1, (1 << 64) - 1]
        exp_ui64 = bytes(_oracle_e8m0_exact(Fraction(v)) for v in ui64_vals)
        mlir_ui64 = (
            f"func.func @main() -> tensor<{len(ui64_vals)}xf8E8M0FNU> {{\n"
            f"  %x = stablehlo.constant dense<[{', '.join(str(v) for v in ui64_vals)}]> : tensor<{len(ui64_vals)}xui64>\n"
            f"  %y = stablehlo.convert %x : (tensor<{len(ui64_vals)}xui64>) -> tensor<{len(ui64_vals)}xf8E8M0FNU>\n"
            f"  return %y : tensor<{len(ui64_vals)}xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("ui64_wide_e8m0", mlir_ui64, exp_ui64)

        mid62 = 3 * (1 << 61)
        si64_vals = [-(1 << 63), -25165823, -1, 0, 1, mid62 - 1, mid62, mid62 + 1, (1 << 63) - 1]
        exp_si64 = bytes(_oracle_e8m0_exact(Fraction(v)) for v in si64_vals)
        mlir_si64 = (
            f"func.func @main() -> tensor<{len(si64_vals)}xf8E8M0FNU> {{\n"
            f"  %x = stablehlo.constant dense<[{', '.join(str(v) for v in si64_vals)}]> : tensor<{len(si64_vals)}xi64>\n"
            f"  %y = stablehlo.convert %x : (tensor<{len(si64_vals)}xi64>) -> tensor<{len(si64_vals)}xf8E8M0FNU>\n"
            f"  return %y : tensor<{len(si64_vals)}xf8E8M0FNU>\n"
            "}\n"
        )
        self._assert_bytes("si64_wide_e8m0", mlir_si64, exp_si64)

    def test_wide_int_no_double_rounding_bf16(self) -> None:
        # 16842751 < 16842752 (midpoint of 0x4b80 and 0x4b81) < 16842753
        mlir = (
            "func.func @main() -> tensor<3xbf16> {\n"
            "  %x = stablehlo.constant dense<[16842751, 16842752, 16842753]> : tensor<3xui32>\n"
            "  %y = stablehlo.convert %x : (tensor<3xui32>) -> tensor<3xbf16>\n"
            "  return %y : tensor<3xbf16>\n"
            "}\n"
        )
        self._assert_bytes("ui32_wide_bf16", mlir, bytes.fromhex("804b804b814b"))


if __name__ == "__main__":
    unittest.main()
