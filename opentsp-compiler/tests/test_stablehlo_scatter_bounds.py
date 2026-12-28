"""Durable public regression tests for StableHLO scatter exact non-wrapping bounds checking (wscatter23)."""

import tempfile
import unittest

import numpy as np

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo


def _run_hlo(mlir_text, feeds, profile, optimize):
    with tempfile.TemporaryDirectory() as td:
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        compiled = compile_stablehlo(mlir_text, work_dir=td, config=cfg)
        with load(compiled) as handle:
            res = handle.invoke(feeds)
            assert res.cycles == compiled.cycles, (res.cycles, compiled.cycles)
            return next(iter(res.outputs.values()))


def _scatter_win2_mlir(idx_ty, elem_ty="i32", op_body="return %b", sorted_flag="false", unique_flag="false", num_idx=1):
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<3x2x{elem_ty}> {{opentsp.name = "x"}}, '
        f'%idx: tensor<{num_idx}x1x{idx_ty}> {{opentsp.name = "idx"}}, '
        f'%u: tensor<{num_idx}x2x2x{elem_ty}> {{opentsp.name = "u"}}) -> tensor<3x2x{elem_ty}> {{\n'
        '    %y = "stablehlo.scatter"(%x, %idx, %u) ({\n'
        f"      ^bb0(%a: tensor<{elem_ty}>, %b: tensor<{elem_ty}>):\n"
        f"        stablehlo.{op_body} : tensor<{elem_ty}>\n"
        "    }) {\n"
        "      scatter_dimension_numbers = #stablehlo.scatter<\n"
        "        update_window_dims = [1, 2],\n"
        "        inserted_window_dims = [],\n"
        "        scatter_dims_to_operand_dims = [0],\n"
        "        index_vector_dim = 1>,\n"
        f"      indices_are_sorted = {sorted_flag},\n"
        f"      unique_indices = {unique_flag}\n"
        f"    }} : (tensor<3x2x{elem_ty}>, tensor<{num_idx}x1x{idx_ty}>, tensor<{num_idx}x2x2x{elem_ty}>) -> tensor<3x2x{elem_ty}>\n"
        f"    return %y : tensor<3x2x{elem_ty}>\n"
        "  }\n"
        "}\n"
    )


def _scatter_add_win2_mlir(idx_ty):
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<3x2xi32> {{opentsp.name = "x"}}, '
        f'%idx: tensor<2x1x{idx_ty}> {{opentsp.name = "idx"}}, '
        '%u: tensor<2x2x2xi32> {opentsp.name = "u"}) -> tensor<3x2xi32> {\n'
        '    %y = "stablehlo.scatter"(%x, %idx, %u) ({\n'
        "      ^bb0(%a: tensor<i32>, %b: tensor<i32>):\n"
        "        %s = stablehlo.add %a, %b : tensor<i32>\n"
        "        stablehlo.return %s : tensor<i32>\n"
        "    }) {\n"
        "      scatter_dimension_numbers = #stablehlo.scatter<\n"
        "        update_window_dims = [1, 2],\n"
        "        inserted_window_dims = [],\n"
        "        scatter_dims_to_operand_dims = [0],\n"
        "        index_vector_dim = 1>,\n"
        "      indices_are_sorted = false,\n"
        "      unique_indices = false\n"
        f"    }} : (tensor<3x2xi32>, tensor<2x1x{idx_ty}>, tensor<2x2x2xi32>) -> tensor<3x2xi32>\n"
        "    return %y : tensor<3x2xi32>\n"
        "  }\n"
        "}\n"
    )


class StableHloScatterBoundsTest(unittest.TestCase):
    def test_01_unsigned_ui64_ui32_ui8_no_wraparound(self):
        x0 = np.zeros((3, 2), dtype=np.int32)
        u = np.array([[[9, 8], [7, 6]]], dtype=np.int32)
        ui64_cases = [
            (0xFFFFFFFFFFFFFFFF, x0),
            (0xFFFFFFFFFFFFFFFE, x0),
            (1 << 63, x0),
            ((1 << 63) - 1, x0),
            (2, np.array([[0, 0], [0, 0], [9, 8]], dtype=np.int32)),  # partial window
            (1, np.array([[0, 0], [9, 8], [7, 6]], dtype=np.int32)),  # full in-bounds
            (0, np.array([[9, 8], [7, 6], [0, 0]], dtype=np.int32)),
        ]
        ui32_cases = [
            (0xFFFFFFFF, x0),
            (0xFFFFFFFE, x0),
            (0x80000000, x0),
            (2, np.array([[0, 0], [0, 0], [9, 8]], dtype=np.int32)),
            (1, np.array([[0, 0], [9, 8], [7, 6]], dtype=np.int32)),
        ]
        ui8_cases = [
            (0xFF, x0),
            (0xFE, x0),
            (0x80, x0),
            (2, np.array([[0, 0], [0, 0], [9, 8]], dtype=np.int32)),
            (0, np.array([[9, 8], [7, 6], [0, 0]], dtype=np.int32)),
        ]

        for profile in ("mini", "ref"):
            for opt in (False, True):
                for mlir_ty, dt, cases in (
                    ("ui64", np.uint64, ui64_cases),
                    ("ui32", np.uint32, ui32_cases),
                    ("ui8", np.uint8, ui8_cases),
                ):
                    mlir = _scatter_win2_mlir(mlir_ty)
                    for val, want in cases:
                        with self.subTest(ty=mlir_ty, val=val, profile=profile, opt=opt):
                            out = _run_hlo(mlir, {"x": x0, "idx": np.array([[val]], dtype=dt), "u": u}, profile, opt)
                            self.assertEqual(np.asarray(out).tobytes(), want.tobytes())

    def test_02_signed_i64_negative_partial_window_and_extremes(self):
        x0 = np.zeros((3, 2), dtype=np.int32)
        u = np.array([[[9, 8], [7, 6]]], dtype=np.int32)
        cases = [
            (-(1 << 63), x0),
            ((1 << 63) - 1, x0),
            (-2, x0),
            (-1, np.array([[7, 6], [0, 0], [0, 0]], dtype=np.int32)),  # valid partial window!
            (0, np.array([[9, 8], [7, 6], [0, 0]], dtype=np.int32)),
            (2, np.array([[0, 0], [0, 0], [9, 8]], dtype=np.int32)),
        ]
        mlir = _scatter_win2_mlir("i64")
        for profile in ("mini", "ref"):
            for opt in (False, True):
                for val, want in cases:
                    with self.subTest(val=val, profile=profile, opt=opt):
                        out = _run_hlo(mlir, {"x": x0, "idx": np.array([[val]], dtype=np.int64), "u": u}, profile, opt)
                        self.assertEqual(np.asarray(out).tobytes(), want.tobytes())

    def test_03_duplicate_add_and_multidim_batching_with_oob_ui64(self):
        # Duplicate indices with add update: row 1 updated twice; UINT64_MAX completely ignored.
        x_base = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.int32)
        idx = np.array([[1], [0xFFFFFFFFFFFFFFFF]], dtype=np.uint64)
        u = np.array([[[1, 2], [3, 4]], [[99, 99], [99, 99]]], dtype=np.int32)
        want = np.array([[10, 20], [31, 42], [53, 64]], dtype=np.int32)
        mlir_add = _scatter_add_win2_mlir("ui64")
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(case="add_with_oob", profile=profile, opt=opt):
                    out = _run_hlo(mlir_add, {"x": x_base, "idx": idx, "u": u}, profile, opt)
                    self.assertEqual(np.asarray(out).tobytes(), want.tobytes())

        # Genuine duplicate in-bounds indices (both write row 1, accumulating!).
        idx_dup = np.array([[1], [1]], dtype=np.uint64)
        u_dup = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int32)
        want_dup = np.array([[10, 20], [36, 48], [60, 72]], dtype=np.int32)
        with self.subTest(case="dup_add_mini"):
            out = _run_hlo(mlir_add, {"x": x_base, "idx": idx_dup, "u": u_dup}, "mini", False)
            self.assertEqual(np.asarray(out).tobytes(), want_dup.tobytes())

        # Batched scatter (input_batching_dims=[0], scatter_indices_batching_dims=[0]) with swapped 2D map.
        mlir_batch = """module {
  func.func @main(%x: tensor<2x2x3xf32> {opentsp.name = "x"}, %idx: tensor<2x2xui64> {opentsp.name = "idx"}, %u: tensor<2xf32> {opentsp.name = "u"}) -> tensor<2x2x3xf32> {
    %y = "stablehlo.scatter"(%x, %idx, %u) ({
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        stablehlo.return %b : tensor<f32>
    }) {
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [],
        inserted_window_dims = [1, 2],
        input_batching_dims = [0],
        scatter_indices_batching_dims = [0],
        scatter_dims_to_operand_dims = [2, 1],
        index_vector_dim = 1>,
      indices_are_sorted = false,
      unique_indices = false
    } : (tensor<2x2x3xf32>, tensor<2x2xui64>, tensor<2xf32>) -> tensor<2x2x3xf32>
    return %y : tensor<2x2x3xf32>
  }
}"""
        xb = np.zeros((2, 2, 3), dtype=np.float32)
        # batch 0: (dim2=2, dim1=1) -> xb[0,1,2] = -0.0; batch 1: (dim2=UINT64_MAX, dim1=0) -> OOB ignored!
        idxb = np.array([[2, 1], [0xFFFFFFFFFFFFFFFF, 0]], dtype=np.uint64)
        ub = np.array([np.float32(-0.0), np.float32(42.0)], dtype=np.float32)
        wantb = xb.copy()
        wantb[0, 1, 2] = np.float32(-0.0)
        for profile in ("mini", "ref"):
            with self.subTest(case="batched_f32_negzero", profile=profile):
                out = _run_hlo(mlir_batch, {"x": xb, "idx": idxb, "u": ub}, profile, False)
                self.assertEqual(np.asarray(out).tobytes(), wantb.tobytes())

    def test_04_sorted_and_unique_flags_preserved(self):
        x0 = np.zeros((3, 2), dtype=np.int32)
        u = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int32)
        idx = np.array([[0], [2]], dtype=np.uint64)
        want = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32)
        mlir = _scatter_win2_mlir("ui64", sorted_flag="true", unique_flag="true", num_idx=2)
        for profile in ("mini", "ref"):
            with self.subTest(profile=profile):
                out = _run_hlo(mlir, {"x": x0, "idx": idx, "u": u}, profile, True)
                self.assertEqual(np.asarray(out).tobytes(), want.tobytes())


if __name__ == "__main__":
    unittest.main()
