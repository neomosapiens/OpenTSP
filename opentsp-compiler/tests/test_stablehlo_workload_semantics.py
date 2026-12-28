"""Durable public regression tests for StableHLO CLZ, dot_general algorithm, and batch_norm_inference.

Runs through shipped compile_stablehlo -> load -> invoke on both mini and ref, optimize=False/True,
comparing raw IEEE / integer .tobytes() against independent analytical oracles.
Zero skips, zero xfails, zero reference overrides.
"""
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import onnx  # registers ml_dtypes bfloat16 dtype with NumPy
_ = onnx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo


def _clz_oracle(arr: np.ndarray, width: int) -> np.ndarray:
    mask = (1 << width) - 1
    out = np.empty_like(arr)
    for idx, val in np.ndenumerate(arr):
        u = int(val) & mask
        out[idx] = width if u == 0 else (width - u.bit_length())
    return out


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    raw = np.asarray(arr, dtype=np.float32).view(np.uint32)
    out = np.empty_like(raw)
    for idx, bits in np.ndenumerate(raw):
        b = int(bits)
        mag = b & 0x7FFFFFFF
        if mag > 0x7F800000:
            out[idx] = ((b & 0x80000000) | 0x7FC00000)
        else:
            upper = b >> 16
            tail = b & 0xFFFF
            if tail + (upper & 1) > 0x8000:
                upper = (upper + 1) & 0xFFFF
            out[idx] = upper << 16
    return out.view(np.float32)


def _tf32_round_f32(arr: np.ndarray) -> np.ndarray:
    raw = np.asarray(arr, dtype=np.float32).view(np.uint32)
    out = np.empty_like(raw)
    for idx, bits in np.ndenumerate(raw):
        b = int(bits)
        mag = b & 0x7FFFFFFF
        if mag >= 0x7F800000:
            out[idx] = b
        else:
            trunc = b & 0xFFFFE000
            tail = b & 0x1FFF
            odd = (b >> 13) & 1
            inc = odd if tail == 0x1000 else int(tail > 0x1000)
            out[idx] = (trunc + (inc << 13)) & 0xFFFFFFFF
    return out.view(np.float32)


class StableHloWorkloadSemanticsTest(unittest.TestCase):
    def _run(self, mlir: str, feeds: dict, want: np.ndarray, profile: str, optimize: bool):
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        with tempfile.TemporaryDirectory() as td:
            bundle = compile_stablehlo(mlir, work_dir=td, config=cfg)
            with load(bundle) as handle:
                res = handle.invoke(feeds)
                self.assertEqual(res.cycles, bundle.cycles)
                self.assertEqual(len(res.outputs), 1)
                got = next(iter(res.outputs.values()))
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(
                    got.tobytes(),
                    want.tobytes(),
                    f"profile={profile} opt={optimize} got={got} ({got.tobytes().hex()}) want={want} ({want.tobytes().hex()})",
                )

    def test_clz_widths_signedness_and_tails(self):
        # Covers i8, ui8, i16, ui16, i32, ui32, i64, ui64 including 0, 1, powers, -1/max, and tail length 19 (>16 mini lanes)
        specs = [
            ("i8", np.int8, 8, [0, 1, 2, 7, 8, 64, 127, -128, -1]),
            ("ui8", np.uint8, 8, [0, 1, 2, 15, 16, 127, 128, 255]),
            ("i16", np.int16, 16, [0, 1, 8, 255, 256, 32767, -32768, -1]),
            ("ui16", np.uint16, 16, [0, 1, 8, 255, 256, 32767, 32768, 65535]),
            ("i32", np.int32, 32, [0, 1, 8, -1]),
            ("ui32", np.uint32, 32, [0, 1, 8, 0x80000000, 0xFFFFFFFF]),
            ("i64", np.int64, 64, [0, 1, 8, (1 << 32), -(1 << 63), -1]),
            ("ui64", np.uint64, 64, [0, 1, 8, (1 << 32), (1 << 63), 0xFFFFFFFFFFFFFFFF]),
            ("i32", np.int32, 32, [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 65536, 1 << 24, 1 << 30, -2147483648, -2, -1]),
        ]
        for mlir_ty, np_dt, width, vals in specs:
            x = np.array(vals, dtype=np_dt)
            want = _clz_oracle(x, width)
            n = x.size
            mlir = f"""module {{
  func.func @main(%x: tensor<{n}x{mlir_ty}> {{opentsp.name = "x"}}) -> tensor<{n}x{mlir_ty}> {{
    %y = "stablehlo.count_leading_zeros"(%x) : (tensor<{n}x{mlir_ty}>) -> tensor<{n}x{mlir_ty}>
    return %y : tensor<{n}x{mlir_ty}>
  }}
}}"""
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(ty=mlir_ty, n=n, profile=profile, opt=opt):
                        self._run(mlir, {"x": x}, want, profile, opt)

    def test_dot_algorithm_bf16_ties_subnormal_and_controls(self):
        # Single-primitive BF16/BF16/F32 on F32 storage:
        # 1 + 2^-9 -> 1.0, 1 + 2^-8 (even tie) -> 1.0, (1 + 2^-7) + 2^-8 (odd tie) -> 1 + 2^-6,
        # 2^-133 (BF16 subnormal exact), -2^-134 (ties to -0.0), mixed signs
        x = np.array([
            [1.0 + 2.0**-9],
            [1.0 + 2.0**-8],
            [(1.0 + 2.0**-7) + 2.0**-8],
            [-(1.0 + 2.0**-9)],
            [2.0**-133],
            [-2.0**-134],
        ], dtype=np.float32)
        w = np.array([[1.0]], dtype=np.float32)
        want_bf16 = (_bf16_round_f32(x) @ _bf16_round_f32(w)).astype(np.float32)
        want_f32 = (x @ w).astype(np.float32)
        want_tf32 = (_tf32_round_f32(x) @ _tf32_round_f32(w)).astype(np.float32)
        want_f16 = (x.astype(np.float16).astype(np.float32) @ w.astype(np.float16).astype(np.float32)).astype(np.float32)

        def make_mlir(alg_str: str) -> str:
            alg = f", algorithm = {alg_str}" if alg_str else ""
            return f"""module {{
  func.func @main(%x: tensor<6x1xf32> {{opentsp.name = "x"}}, %w: tensor<1x1xf32> {{opentsp.name = "w"}}) -> tensor<6x1xf32> {{
    %r = "stablehlo.dot_general"(%x, %w) {{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>{alg}
    }} : (tensor<6x1xf32>, tensor<1x1xf32>) -> tensor<6x1xf32>
    return %r : tensor<6x1xf32>
  }}
}}"""

        cases = [
            ("bf16_1", "#stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>", want_bf16),
            ("tf32_1", "#stablehlo.dot_algorithm<lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>", want_tf32),
            ("f16_1", "#stablehlo.dot_algorithm<lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>", want_f16),
            ("f32_1", "#stablehlo.dot_algorithm<lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>", want_f32),
            ("none", "", want_f32),
        ]
        for label, alg_str, want in cases:
            mlir = make_mlir(alg_str)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(alg=label, profile=profile, opt=opt):
                        self._run(mlir, {"x": x, "w": w}, want, profile, opt)

    def test_dot_algorithm_bf16_x3_decomposition(self):
        # BF16 x3 (1,1,3) and x6 (1,1,6) with hi/mid/low operands, +inf, -inf, and inf * 0 = NaN
        x = np.array([
            [1.0 + 2.0**-9 + 2.0**-17],
            [1.0 + 2.0**-9],
            [np.float32("inf")],
            [np.float32("-inf")],
            [np.float32("inf")],
        ], dtype=np.float32)
        w = np.array([
            [1.0],
            [1.0],
            [1.0],
            [1.0],
            [0.0],
        ], dtype=np.float32)
        want_x3 = np.array([
            [1.0 + 2.0**-9],
            [1.0 + 2.0**-9],
            [np.float32("inf")],
            [np.float32("-inf")],
            [np.float32("nan")],
        ], dtype=np.float32)
        want_x6 = np.array([
            [1.0 + 2.0**-9 + 2.0**-17],
            [1.0 + 2.0**-9],
            [np.float32("inf")],
            [np.float32("-inf")],
            [np.float32("nan")],
        ], dtype=np.float32)
        # Elementwise dot via batch dim 0 (5x1x1 @ 5x1x1 -> 5x1x1)
        for prim, want in ((3, want_x3), (6, want_x6)):
            mlir = f"""module {{
  func.func @main(%x: tensor<5x1x1xf32> {{opentsp.name = "x"}}, %w: tensor<5x1x1xf32> {{opentsp.name = "w"}}) -> tensor<5x1x1xf32> {{
    %r = "stablehlo.dot_general"(%x, %w) {{
      dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = {prim}, allow_imprecise_accumulation = false>
    }} : (tensor<5x1x1xf32>, tensor<5x1x1xf32>) -> tensor<5x1x1xf32>
    return %r : tensor<5x1x1xf32>
  }}
}}"""
            xb = x.reshape(5, 1, 1)
            wb = w.reshape(5, 1, 1)
            wref = want.reshape(5, 1, 1)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(prim=prim, profile=profile, opt=opt):
                        self._run(mlir, {"x": xb, "w": wb}, wref, profile, opt)

    def test_unsupported_dot_algorithm_rejected_explicitly(self):
        # 1) Verifier-accepted f8E4M3FN x3 MUST be rejected explicitly by native emitOpError (no silent fallback)
        #    (tf32 x3 moved to positive numerical coverage in test_stablehlo_dot_algorithms.py)
        mlir_f8_x3 = """module {
  func.func @main(%x: tensor<1x1xf32> {opentsp.name = "x"}, %w: tensor<1x1xf32> {opentsp.name = "w"}) -> tensor<1x1xf32> {
    %r = "stablehlo.dot_general"(%x, %w) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false>
    } : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    return %r : tensor<1x1xf32>
  }
}"""
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_stablehlo(mlir_f8_x3, work_dir=td, config=DeploymentConfig(profile="mini"))
            self.assertIn("unsupported dot_general algorithm decomposition", str(ctx.exception))

        # 2) Verifier-rejected (2,2,1) also fails explicitly
        mlir_bad = """module {
  func.func @main(%x: tensor<1x1xf32> {opentsp.name = "x"}, %w: tensor<1x1xf32> {opentsp.name = "w"}) -> tensor<1x1xf32> {
    %r = "stablehlo.dot_general"(%x, %w) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 2, rhs_component_count = 2, num_primitive_operations = 1, allow_imprecise_accumulation = false>
    } : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    return %r : tensor<1x1xf32>
  }
}"""
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CompilationError) as ctx:
                compile_stablehlo(mlir_bad, work_dir=td, config=DeploymentConfig(profile="mini"))
            self.assertIn("dot algorithm not known to be supported", str(ctx.exception))

    def test_batch_norm_inference_exact_pinned_and_variants(self):
        # 1) Exact pinned failing model (2x2 f32, eps=0.0, feature_index=1)
        x = np.array([[1.0, 2.0], [5.0, 8.0]], np.float32)
        s = np.array([2.0, 1.0], np.float32)
        b = np.array([3.0, -1.0], np.float32)
        m = np.array([1.0, 2.0], np.float32)
        v = np.array([4.0, 1.0], np.float32)
        want = ((x - m) / np.sqrt(v) * s + b).astype(np.float32)
        mlir_2d = """module {
  func.func @main(%x: tensor<2x2xf32> {opentsp.name = "x"},
                  %s: tensor<2xf32> {opentsp.name = "s"},
                  %b: tensor<2xf32> {opentsp.name = "b"},
                  %m: tensor<2xf32> {opentsp.name = "m"},
                  %v: tensor<2xf32> {opentsp.name = "v"}) -> tensor<2x2xf32> {
    %y = "stablehlo.batch_norm_inference"(%x, %s, %b, %m, %v) <{epsilon = 0.0 : f32, feature_index = 1 : i64}> : (tensor<2x2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
    return %y : tensor<2x2xf32>
  }
}"""
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(variant="pinned_2d_f32", profile=profile, opt=opt):
                    self._run(mlir_2d, {"x": x, "s": s, "b": b, "m": m, "v": v}, want, profile, opt)

        # 2) 4D NCHW (feature_index=1, non-zero epsilon, tail across 2*2*2*3=24 > 16 mini lanes)
        x4 = np.linspace(-2.0, 3.75, 24, dtype=np.float32).reshape(2, 2, 2, 3)
        s4 = np.array([1.5, -0.5], np.float32)
        b4 = np.array([0.25, 1.0], np.float32)
        m4 = np.array([0.5, -0.25], np.float32)
        v4 = np.array([3.75, 0.75], np.float32)
        eps = np.float32(0.25)
        want4 = (((x4 - m4.reshape(1, 2, 1, 1)) / np.sqrt(v4.reshape(1, 2, 1, 1) + eps)) * s4.reshape(1, 2, 1, 1) + b4.reshape(1, 2, 1, 1)).astype(np.float32)
        mlir_4d = """module {
  func.func @main(%x: tensor<2x2x2x3xf32> {opentsp.name = "x"},
                  %s: tensor<2xf32> {opentsp.name = "s"},
                  %b: tensor<2xf32> {opentsp.name = "b"},
                  %m: tensor<2xf32> {opentsp.name = "m"},
                  %v: tensor<2xf32> {opentsp.name = "v"}) -> tensor<2x2x2x3xf32> {
    %y = "stablehlo.batch_norm_inference"(%x, %s, %b, %m, %v) <{epsilon = 2.500000e-01 : f32, feature_index = 1 : i64}> : (tensor<2x2x2x3xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<2x2x2x3xf32>
    return %y : tensor<2x2x2x3xf32>
  }
}"""
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(variant="nchw_4d_f32_eps", profile=profile, opt=opt):
                    self._run(mlir_4d, {"x": x4, "s": s4, "b": b4, "m": m4, "v": v4}, want4, profile, opt)

        # 3) f16 and bf16 supported types
        for mlir_ty, np_dt in (("f16", np.float16), ("bf16", np.dtype("bfloat16"))):
            xh = x.astype(np_dt)
            sh = s.astype(np_dt)
            bh = b.astype(np_dt)
            mh = m.astype(np_dt)
            vh = v.astype(np_dt)
            wanth = ((xh.astype(np.float32) - mh.astype(np.float32)) / np.sqrt(vh.astype(np.float32)) * sh.astype(np.float32) + bh.astype(np.float32)).astype(np_dt)
            mlir_h = f"""module {{
  func.func @main(%x: tensor<2x2x{mlir_ty}> {{opentsp.name = "x"}},
                  %s: tensor<2x{mlir_ty}> {{opentsp.name = "s"}},
                  %b: tensor<2x{mlir_ty}> {{opentsp.name = "b"}},
                  %m: tensor<2x{mlir_ty}> {{opentsp.name = "m"}},
                  %v: tensor<2x{mlir_ty}> {{opentsp.name = "v"}}) -> tensor<2x2x{mlir_ty}> {{
    %y = "stablehlo.batch_norm_inference"(%x, %s, %b, %m, %v) <{{epsilon = 0.0 : f32, feature_index = 1 : i64}}> : (tensor<2x2x{mlir_ty}>, tensor<2x{mlir_ty}>, tensor<2x{mlir_ty}>, tensor<2x{mlir_ty}>, tensor<2x{mlir_ty}>) -> tensor<2x2x{mlir_ty}>
    return %y : tensor<2x2x{mlir_ty}>
  }}
}}"""
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(variant=f"2d_{mlir_ty}", profile=profile, opt=opt):
                        self._run(mlir_h, {"x": xh, "s": sh, "b": bh, "m": mh, "v": vh}, wanth, profile, opt)


if __name__ == "__main__":
    unittest.main()
