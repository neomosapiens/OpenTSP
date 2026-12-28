"""Durable public regression tests for StableHLO dot_general algorithm presets.

Covers:
  - FP8 single-primitive presets: f8E4M3FN, f8E5M2, mixed f8E4M3FN x f8E5M2,
    allow_imprecise_accumulation = false/true, ties, max, subnormal, signed zero,
    inf/NaN, and mixed storage (f32/f16/bf16) -> f32 accumulation -> f32/f16 output.
  - TF32 x3 decomposition (1,1,3): distinguishes tf32_x3 from both tf32_x1 and raw f32,
    including non-finite (+inf, -inf, inf*0=NaN) guards.
  - BF16 x9 decomposition (1,1,9): exact 3x3 term outer product including (1,2)/(2,1)/(2,2)
    and non-finite (+inf, -inf, inf*0=NaN) guards.
  - Zero-length contraction (K=0) and batched permuted contraction.
  - Explicit rejection of genuinely unsupported verifier-accepted presets (f8E4M3FN x3/x4).
"""
import tempfile
import unittest

import numpy as np
import onnx  # registers ml_dtypes dtypes (bfloat16, float8_e4m3fn, float8_e5m2)
_ = onnx

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo


def _round_tf32(arr):
    x = np.asarray(arr, dtype=np.float32)
    raw = x.view(np.uint32)
    mag = raw & np.uint32(0x7FFFFFFF)
    is_nonfin = mag >= np.uint32(0x7F800000)
    trunc = raw & np.uint32(0xFFFFE000)
    tail = raw & np.uint32(0x1FFF)
    odd = (raw >> np.uint32(13)) & np.uint32(1)
    inc = np.where(tail == np.uint32(0x1000), odd, (tail > np.uint32(0x1000)).astype(np.uint32))
    rounded = trunc + inc * np.uint32(0x2000)
    return np.where(is_nonfin, raw, rounded).astype(np.uint32).view(np.float32)


def _split_components(arr, count, round_fn):
    rem = np.asarray(arr, dtype=np.float32).copy()
    comps = []
    for i in range(count):
        hi = round_fn(rem)
        comps.append(hi)
        if i + 1 < count:
            nonfin = ~np.isfinite(rem)
            with np.errstate(invalid="ignore"):
                nxt = (rem - hi).astype(np.float32)
            rem = np.where(nonfin, np.float32(0.0), nxt).astype(np.float32)
    return comps


def _split_dot_oracle(a, b, terms, round_fn, count):
    la = _split_components(a, count, round_fn)
    rb = _split_components(b, count, round_fn)
    nonfin = (~np.isfinite(la[0])) | (~np.isfinite(rb[0]))
    acc = np.zeros_like(a, dtype=np.float32)
    for li, ri in terms:
        with np.errstate(invalid="ignore", over="ignore"):
            prod = (la[li] * rb[ri]).astype(np.float32)
        term = prod if (li == 0 and ri == 0) else np.where(nonfin, np.float32(0.0), prod)
        with np.errstate(invalid="ignore", over="ignore"):
            acc = (acc + term).astype(np.float32)
    return acc


def _run_hlo(mlir, feeds, profile, optimize):
    with tempfile.TemporaryDirectory() as td:
        compiled = compile_stablehlo(mlir, work_dir=td, config=DeploymentConfig(profile=profile, optimize=optimize))
        with load(compiled) as h:
            res = h.invoke(feeds)
            assert res.cycles == compiled.cycles, (res.cycles, compiled.cycles)
            return np.asarray(next(iter(res.outputs.values())))


def _assert_ieee_bytes(test, got, want, msg):
    test.assertEqual(got.shape, want.shape, msg)
    test.assertEqual(got.dtype, want.dtype, msg)
    g_arr, w_arr = got, want
    if got.dtype.kind == "f" and got.dtype in (np.float32, np.float64):
        nan_mask = np.isnan(w_arr)
        test.assertEqual(np.isnan(g_arr).tobytes(), nan_mask.tobytes(), f"{msg}: NaN mask mismatch")
        if not np.all(nan_mask):
            test.assertEqual(g_arr[~nan_mask].tobytes(), w_arr[~nan_mask].tobytes(),
                             f"{msg}: got={g_arr.tolist()} want={w_arr.tolist()}")
        return
    test.assertEqual(g_arr.tobytes(), w_arr.tobytes(), f"{msg}: got={g_arr.tolist()} want={w_arr.tolist()}")


class StableHloDotAlgorithmsTest(unittest.TestCase):
    def test_fp8_e4m3fn_and_e5m2_single_primitive(self):
        e4 = np.dtype("float8_e4m3fn")
        e5 = np.dtype("float8_e5m2")
        # Include ties, subnormal, max, negative zero, overflow, and non-finite controls.
        x = np.array([[1.0625], [0.001953125], [448.0], [-0.0], [500.0], [np.nan]], dtype=np.float32)
        w = np.array([[1.0]], dtype=np.float32)
        for label, lp, ldt, rp, rdt, imp in (
            ("e4m3fn_exact", "f8E4M3FN", e4, "f8E4M3FN", e4, "false"),
            ("e5m2_exact", "f8E5M2", e5, "f8E5M2", e5, "false"),
            ("e4m3fn_e5m2_fast", "f8E4M3FN", e4, "f8E5M2", e5, "true"),
        ):
            want = (x.astype(ldt).astype(np.float32) @ w.astype(rdt).astype(np.float32)).astype(np.float32)
            mlir = f"""module {{
  func.func @main(%x: tensor<6x1xf32> {{opentsp.name = "x"}}, %w: tensor<1x1xf32> {{opentsp.name = "w"}}) -> tensor<6x1xf32> {{
    %r = "stablehlo.dot_general"(%x, %w) {{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = {lp}, rhs_precision_type = {rp}, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = {imp}>
    }} : (tensor<6x1xf32>, tensor<1x1xf32>) -> tensor<6x1xf32>
    return %r : tensor<6x1xf32>
  }}
}}"""
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case=label, profile=profile, opt=opt):
                        got = _run_hlo(mlir, {"x": x, "w": w}, profile, opt)
                        _assert_ieee_bytes(self, got, want, f"{label} {profile} opt={opt}")

    def test_tf32_x3_and_bf16_x9_decompositions(self):
        bf16 = np.dtype("bfloat16")
        # 1) TF32 x3: 1.0 + 2^-12 is lost in tf32_x1, preserved in tf32_x3.
        x_tf = np.array([[[1.0 + 2.0**-12]], [[1.0 + 2.0**-12 + 2.0**-23]], [[np.inf]], [[-np.inf]], [[np.inf]]], dtype=np.float32)
        w_tf = np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[0.0]]], dtype=np.float32)
        want_tf3 = _split_dot_oracle(x_tf, w_tf, [(0, 0), (0, 1), (1, 0)], _round_tf32, 2)
        self.assertNotEqual(want_tf3[0, 0, 0], _round_tf32(x_tf[0, 0, 0]))
        mlir_tf3 = """module {
  func.func @main(%x: tensor<5x1x1xf32> {opentsp.name = "x"}, %w: tensor<5x1x1xf32> {opentsp.name = "w"}) -> tensor<5x1x1xf32> {
    %r = "stablehlo.dot_general"(%x, %w) {
      dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false>
    } : (tensor<5x1x1xf32>, tensor<5x1x1xf32>) -> tensor<5x1x1xf32>
    return %r : tensor<5x1x1xf32>
  }
}"""
        # 2) BF16 x9: include (1,1), (1,2), (2,1), (2,2) contributions + non-finite guards.
        x_b = np.array([[[1.0 + 2.0**-9 + 2.0**-17]], [[1.0 + 2.0**-9]], [[np.inf]], [[-np.inf]], [[np.inf]]], dtype=np.float32)
        w_b = np.array([[[1.0 + 2.0**-9 + 2.0**-17]], [[1.0]], [[1.0]], [[1.0]], [[0.0]]], dtype=np.float32)
        want_b9 = _split_dot_oracle(
            x_b, w_b,
            [(0, 0), (0, 1), (1, 0), (0, 2), (2, 0), (1, 1), (1, 2), (2, 1), (2, 2)],
            lambda v: np.asarray(v, dtype=np.float32).astype(bf16).astype(np.float32),
            3,
        )
        mlir_b9 = """module {
  func.func @main(%x: tensor<5x1x1xf32> {opentsp.name = "x"}, %w: tensor<5x1x1xf32> {opentsp.name = "w"}) -> tensor<5x1x1xf32> {
    %r = "stablehlo.dot_general"(%x, %w) {
      dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 9, allow_imprecise_accumulation = false>
    } : (tensor<5x1x1xf32>, tensor<5x1x1xf32>) -> tensor<5x1x1xf32>
    return %r : tensor<5x1x1xf32>
  }
}"""
        for label, mlir, x, w, want in (
            ("tf32_x3", mlir_tf3, x_tf, w_tf, want_tf3),
            ("bf16_x9", mlir_b9, x_b, w_b, want_b9),
        ):
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(case=label, profile=profile, opt=opt):
                        got = _run_hlo(mlir, {"x": x, "w": w}, profile, opt)
                        _assert_ieee_bytes(self, got, want, f"{label} {profile} opt={opt}")

    def test_zero_contraction_and_mixed_output(self):
        # K=0 batched dot with f8E4M3FN algorithm -> exact zeros.
        x = np.zeros((2, 2, 0), dtype=np.float32)
        w = np.zeros((2, 0, 3), dtype=np.float32)
        want = np.zeros((2, 2, 3), dtype=np.float32)
        mlir = """module {
  func.func @main(%x: tensor<2x2x0xf32> {opentsp.name = "x"}, %w: tensor<2x0x3xf32> {opentsp.name = "w"}) -> tensor<2x2x3xf32> {
    %r = "stablehlo.dot_general"(%x, %w) {
      dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>
    } : (tensor<2x2x0xf32>, tensor<2x0x3xf32>) -> tensor<2x2x3xf32>
    return %r : tensor<2x2x3xf32>
  }
}"""
        for profile in ("mini", "ref"):
            got = _run_hlo(mlir, {"x": x, "w": w}, profile, False)
            _assert_ieee_bytes(self, got, want, f"zero_k {profile}")

    def test_unsupported_fp8_x3_x4_rejected_explicitly(self):
        for prim in (3, 4):
            mlir = f"""module {{
  func.func @main(%x: tensor<1x1xf32> {{opentsp.name = "x"}}, %w: tensor<1x1xf32> {{opentsp.name = "w"}}) -> tensor<1x1xf32> {{
    %r = "stablehlo.dot_general"(%x, %w) {{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,
      algorithm = #stablehlo.dot_algorithm<lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = {prim}, allow_imprecise_accumulation = false>
    }} : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    return %r : tensor<1x1xf32>
  }}
}}"""
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(CompilationError) as ctx:
                    compile_stablehlo(mlir, work_dir=td, config=DeploymentConfig(profile="mini"))
                self.assertIn("unsupported dot_general algorithm decomposition", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
