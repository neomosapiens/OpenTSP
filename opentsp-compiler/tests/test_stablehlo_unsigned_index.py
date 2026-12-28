"""Public regression tests for StableHLO signedness-preserving index clamping."""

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
            return list(res.outputs.values())


def _ds_mlir(idx_ty, elem_ty="i32", n=3, k=1):
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<{n}x{elem_ty}> {{opentsp.name = "x"}}, '
        f'%i: tensor<{idx_ty}> {{opentsp.name = "i"}}) -> tensor<{k}x{elem_ty}> {{\n'
        f'    %y = "stablehlo.dynamic_slice"(%x, %i) {{slice_sizes = array<i64: {k}>}} : '
        f"(tensor<{n}x{elem_ty}>, tensor<{idx_ty}>) -> tensor<{k}x{elem_ty}>\n"
        "    return %y : tensor<" + f"{k}x{elem_ty}>\n"
        "  }\n"
        "}\n"
    )


def _dus_mlir(idx_ty, elem_ty="i32", n=3, k=1):
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<{n}x{elem_ty}> {{opentsp.name = "x"}}, '
        f'%u: tensor<{k}x{elem_ty}> {{opentsp.name = "u"}}, '
        f'%i: tensor<{idx_ty}> {{opentsp.name = "i"}}) -> (tensor<{n}x{elem_ty}>, tensor<{k}x{elem_ty}>) {{\n'
        f'    %y = "stablehlo.dynamic_update_slice"(%x, %u, %i) : '
        f"(tensor<{n}x{elem_ty}>, tensor<{k}x{elem_ty}>, tensor<{idx_ty}>) -> tensor<{n}x{elem_ty}>\n"
        f'    %s = "stablehlo.slice"(%y) {{start_indices = array<i64: {n - k}>, limit_indices = array<i64: {n}>, '
        f"strides = array<i64: 1>}} : (tensor<{n}x{elem_ty}>) -> tensor<{k}x{elem_ty}>\n"
        f"    return %y, %s : tensor<{n}x{elem_ty}>, tensor<{k}x{elem_ty}>\n"
        "  }\n"
        "}\n"
    )


def _gather_mlir(idx_ty, elem_ty="i32"):
    return (
        "module {\n"
        f'  func.func @main(%x: tensor<3x2x{elem_ty}> {{opentsp.name = "x"}}, '
        f'%idx: tensor<2x1x{idx_ty}> {{opentsp.name = "idx"}}) -> tensor<2x1x2x{elem_ty}> {{\n'
        '    %y = "stablehlo.gather"(%x, %idx) {\n'
        "      dimension_numbers = #stablehlo.gather<\n"
        "        offset_dims = [1, 2],\n"
        "        collapsed_slice_dims = [],\n"
        "        start_index_map = [0],\n"
        "        index_vector_dim = 1>,\n"
        "      slice_sizes = array<i64: 1, 2>,\n"
        "      indices_are_sorted = false\n"
        f"    }} : (tensor<3x2x{elem_ty}>, tensor<2x1x{idx_ty}>) -> tensor<2x1x2x{elem_ty}>\n"
        f"    return %y : tensor<2x1x2x{elem_ty}>\n"
        "  }\n"
        "}\n"
    )


class StableHloUnsignedIndexTest(unittest.TestCase):
    def test_01_dynamic_slice_and_update_slice_unsigned_and_signed(self):
        x3 = np.array([11, 22, 33], dtype=np.int32)
        u1 = np.array([77], dtype=np.int32)
        ui64_cases = [
            (0, 0),
            (1, 1),
            (2, 2),
            ((1 << 63) - 1, 2),
            (1 << 63, 2),
            ((1 << 63) + 1, 2),
            (0xFFFFFFFFFFFFFFFF, 2),
        ]
        ui32_cases = [(0, 0), (1, 1), (0xFFFFFFFF, 2)]
        i64_cases = [(-(1 << 63), 0), (-1, 0), (0, 0), (1, 1), (2, 2), ((1 << 63) - 1, 2)]

        for profile in ("mini", "ref"):
            for opt in (False, True):
                ds_u64 = _ds_mlir("ui64")
                dus_u64 = _dus_mlir("ui64")
                for val, start in ui64_cases:
                    idx = np.array(val, dtype=np.uint64)
                    with self.subTest(op="ds", ty="ui64", val=val, profile=profile, opt=opt):
                        out = _run_hlo(ds_u64, {"x": x3, "i": idx}, profile, opt)[0]
                        self.assertEqual(np.asarray(out).tobytes(), x3[start : start + 1].tobytes())
                    with self.subTest(op="dus", ty="ui64", val=val, profile=profile, opt=opt):
                        outs = _run_hlo(dus_u64, {"x": x3, "u": u1, "i": idx}, profile, opt)
                        want = x3.copy()
                        want[start : start + 1] = u1
                        self.assertEqual(np.asarray(outs[0]).tobytes(), want.tobytes())
                        self.assertEqual(np.asarray(outs[1]).tobytes(), want[2:3].tobytes())

                ds_u32 = _ds_mlir("ui32")
                dus_u32 = _dus_mlir("ui32")
                for val, start in ui32_cases:
                    idx = np.array(val, dtype=np.uint32)
                    with self.subTest(op="ds_dus", ty="ui32", val=val, profile=profile, opt=opt):
                        out = _run_hlo(ds_u32, {"x": x3, "i": idx}, profile, opt)[0]
                        self.assertEqual(np.asarray(out).tobytes(), x3[start : start + 1].tobytes())
                        outs = _run_hlo(dus_u32, {"x": x3, "u": u1, "i": idx}, profile, opt)
                        want = x3.copy()
                        want[start : start + 1] = u1
                        self.assertEqual(np.asarray(outs[0]).tobytes(), want.tobytes())
                        self.assertEqual(np.asarray(outs[1]).tobytes(), want[2:3].tobytes())

                ds_i64 = _ds_mlir("i64")
                dus_i64 = _dus_mlir("i64")
                for val, start in i64_cases:
                    idx = np.array(val, dtype=np.int64)
                    with self.subTest(op="ds_dus", ty="i64", val=val, profile=profile, opt=opt):
                        out = _run_hlo(ds_i64, {"x": x3, "i": idx}, profile, opt)[0]
                        self.assertEqual(np.asarray(out).tobytes(), x3[start : start + 1].tobytes())
                        outs = _run_hlo(dus_i64, {"x": x3, "u": u1, "i": idx}, profile, opt)
                        want = x3.copy()
                        want[start : start + 1] = u1
                        self.assertEqual(np.asarray(outs[0]).tobytes(), want.tobytes())
                        self.assertEqual(np.asarray(outs[1]).tobytes(), want[2:3].tobytes())

    def test_02_gather_unsigned_and_signed_with_ieee_bytes(self):
        x32_i = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int32)
        sub = np.nextafter(np.float32(0.0), np.float32(1.0))
        x32_f = np.array([[np.float32(-0.0), sub], [np.float32(1.5), np.float32(-2.25)], [np.float32(np.inf), np.float32(-np.inf)]], dtype=np.float32)

        for profile in ("mini", "ref"):
            for opt in (False, True):
                g_u64 = _gather_mlir("ui64", "i32")
                idx_u64 = np.array([[1 << 63], [1]], dtype=np.uint64)
                want_i = np.array([[[4, 5]], [[2, 3]]], dtype=np.int32)
                with self.subTest(op="gather", ty="ui64", elem="i32", profile=profile, opt=opt):
                    out = _run_hlo(g_u64, {"x": x32_i, "idx": idx_u64}, profile, opt)[0]
                    self.assertEqual(np.asarray(out).tobytes(), want_i.tobytes())

                g_u64_f = _gather_mlir("ui64", "f32")
                idx_u64_2 = np.array([[0xFFFFFFFFFFFFFFFF], [(1 << 63) - 1]], dtype=np.uint64)
                want_f = x32_f[[2, 2]][:, None, :].astype(np.float32)
                with self.subTest(op="gather", ty="ui64", elem="f32", profile=profile, opt=opt):
                    out = _run_hlo(g_u64_f, {"x": x32_f, "idx": idx_u64_2}, profile, opt)[0]
                    self.assertEqual(np.asarray(out).tobytes(), want_f.tobytes())

                g_u32 = _gather_mlir("ui32", "i32")
                idx_u32 = np.array([[0xFFFFFFFF], [0]], dtype=np.uint32)
                want_u32 = np.array([[[4, 5]], [[0, 1]]], dtype=np.int32)
                with self.subTest(op="gather", ty="ui32", elem="i32", profile=profile, opt=opt):
                    out = _run_hlo(g_u32, {"x": x32_i, "idx": idx_u32}, profile, opt)[0]
                    self.assertEqual(np.asarray(out).tobytes(), want_u32.tobytes())

                g_i64 = _gather_mlir("i64", "f32")
                idx_i64 = np.array([[-1], [1]], dtype=np.int64)
                want_i64 = x32_f[[0, 1]][:, None, :].astype(np.float32)
                with self.subTest(op="gather", ty="i64", elem="f32", profile=profile, opt=opt):
                    out = _run_hlo(g_i64, {"x": x32_f, "idx": idx_i64}, profile, opt)[0]
                    self.assertEqual(np.asarray(out).tobytes(), want_i64.tobytes())

    def test_03_nontrivial_2d_gather_start_index_map(self):
        # start_index_map = [1, 0] swaps index order into a [2, 3] operand with edge window size [1, 2].
        mlir = """module {
  func.func @main(%x: tensor<2x3xi32> {opentsp.name = "x"}, %idx: tensor<2x2xui64> {opentsp.name = "idx"}) -> tensor<2x1x2xi32> {
    %y = "stablehlo.gather"(%x, %idx) {
      dimension_numbers = #stablehlo.gather<
        offset_dims = [1, 2],
        collapsed_slice_dims = [],
        start_index_map = [1, 0],
        index_vector_dim = 1>,
      slice_sizes = array<i64: 1, 2>,
      indices_are_sorted = false
    } : (tensor<2x3xi32>, tensor<2x2xui64>) -> tensor<2x1x2xi32>
    return %y : tensor<2x1x2xi32>
  }
}"""
        x = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)
        # idx[0] = (col=2^63 -> clamp to 3-2=1, row=1) -> x[1:2, 1:3] = [[50, 60]]
        # idx[1] = (col=0, row=UINT64_MAX -> clamp to 2-1=1) -> x[1:2, 0:2] = [[40, 50]]
        idx = np.array([[1 << 63, 1], [0, 0xFFFFFFFFFFFFFFFF]], dtype=np.uint64)
        want = np.array([[[50, 60]], [[40, 50]]], dtype=np.int32)
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt):
                    out = _run_hlo(mlir, {"x": x, "idx": idx}, profile, opt)[0]
                    self.assertEqual(np.asarray(out).tobytes(), want.tobytes())


if __name__ == "__main__":
    unittest.main()
