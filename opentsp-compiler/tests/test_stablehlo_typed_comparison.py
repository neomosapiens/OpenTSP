"""Durable public regression tests for typed StableHLO compare attributes.

Verifies `stablehlo.compare` across explicit `UNSIGNED`/`SIGNED`/`NOTYPE`/`FLOAT`/
`WEAKORDER`/`TOTALORDER` attributes and all 6 directions (`EQ`, `NE`, `LT`, `LE`,
`GT`, `GE`) with raw `.tobytes()` checks through real `compile_stablehlo` + ISS
execution (plus downstream `stablehlo.select`), covering `i1`, `ui8`, `ui16`, `ui32`,
`ui64`, `i32`, `f32`, and `f64` across `mini`/`ref` and `optimize=False/True`.
"""
import tempfile
import unittest

import numpy as np

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_stablehlo

DIRS = ("EQ", "NE", "LT", "LE", "GT", "GE")


def _cmp_py(direction, a, b):
    if direction == "EQ":
        return a == b
    if direction == "NE":
        return a != b
    if direction == "LT":
        return a < b
    if direction == "LE":
        return a <= b
    if direction == "GT":
        return a > b
    if direction == "GE":
        return a >= b
    raise ValueError(direction)


def _totalorder_key_f32(arr):
    bits = np.asarray(arr, dtype=np.float32).view(np.uint32)
    mask = np.where((bits & np.uint32(0x80000000)) != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
    return (bits ^ mask).astype(np.int64)


def _weakorder_key_f32(arr):
    raw = np.asarray(arr, dtype=np.float32).view(np.uint32)
    mag = raw & np.uint32(0x7FFFFFFF)
    zraw = np.where(mag == np.uint32(0), np.uint32(0), raw)
    keys = _totalorder_key_f32(zraw.view(np.float32))
    return np.where(np.isnan(arr), np.int64(0x100000000), keys)


def _run_hlo(mlir_text, feeds, profile, optimize):
    with tempfile.TemporaryDirectory() as td:
        cfg = DeploymentConfig(profile=profile, optimize=optimize)
        compiled = compile_stablehlo(mlir_text, work_dir=td, config=cfg)
        with load(compiled) as handle:
            res = handle.invoke(feeds)
            assert res.cycles == compiled.cycles, (res.cycles, compiled.cycles)
            assert len(res.outputs) == 1, res.outputs
            return next(iter(res.outputs.values()))


def _compare_mlir(ty, n, direction, cmp_type=None, with_select=False):
    cmp_attr = f", {cmp_type}" if cmp_type else ""
    if not with_select:
        return (
            f"module {{\n"
            f'  func.func @main(%a: tensor<{n}x{ty}> {{opentsp.name = "a"}}, '
            f'%b: tensor<{n}x{ty}> {{opentsp.name = "b"}}) -> tensor<{n}xi1> {{\n'
            f"    %c = stablehlo.compare {direction}, %a, %b{cmp_attr} : (tensor<{n}x{ty}>, tensor<{n}x{ty}>) -> tensor<{n}xi1>\n"
            f"    return %c : tensor<{n}xi1>\n"
            f"  }}\n"
            f"}}\n"
        )
    return (
        f"module {{\n"
        f'  func.func @main(%a: tensor<{n}x{ty}> {{opentsp.name = "a"}}, '
        f'%b: tensor<{n}x{ty}> {{opentsp.name = "b"}}) -> tensor<{n}x{ty}> {{\n'
        f"    %c = stablehlo.compare {direction}, %a, %b{cmp_attr} : (tensor<{n}x{ty}>, tensor<{n}x{ty}>) -> tensor<{n}xi1>\n"
        f"    %s = stablehlo.select %c, %a, %b : tensor<{n}xi1>, tensor<{n}x{ty}>\n"
        f"    return %s : tensor<{n}x{ty}>\n"
        f"  }}\n"
        f"}}\n"
    )


class StableHloTypedComparisonTest(unittest.TestCase):
    def _assert_bool_raw(self, got, want, msg):
        got_arr = np.asarray(got, dtype=np.bool_)
        want_arr = np.asarray(want, dtype=np.bool_)
        self.assertEqual(got_arr.shape, want_arr.shape, msg)
        self.assertEqual(got_arr.tobytes(), want_arr.tobytes(), f"{msg}: got={got_arr.tolist()} want={want_arr.tolist()}")

    def test_unsigned_explicit_attr_ui32_and_select(self):
        a = np.array([0xFFFFFFFF, 0x80000000, 0, 1], dtype=np.uint32)
        b = np.array([0, 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint32)
        for profile in ("mini", "ref"):
            for opt in (False, True):
                for d in DIRS:
                    with self.subTest(profile=profile, opt=opt, dir=d, select=False):
                        out = _run_hlo(_compare_mlir("ui32", 4, d, "UNSIGNED"), {"a": a, "b": b}, profile, opt)
                        self._assert_bool_raw(out, _cmp_py(d, a, b), f"ui32 UNSIGNED {d} {profile} opt={opt}")
                for d in ("LT", "GT"):
                    with self.subTest(profile=profile, opt=opt, dir=d, select=True):
                        out = _run_hlo(
                            _compare_mlir("ui32", 4, d, "UNSIGNED", with_select=True),
                            {"a": a, "b": b},
                            profile,
                            opt,
                        )
                        want = np.where(_cmp_py(d, a, b), a, b).astype(np.uint32)
                        self.assertEqual(np.asarray(out).tobytes(), want.tobytes(), f"ui32 select {d} {profile} opt={opt}")

    def test_unsigned_explicit_attr_ui64_ui16_ui8_i1(self):
        cases = [
            ("ui64", np.uint64, [0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 0, 1], [0, 1, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF]),
            ("ui16", np.uint16, [0xFFFF, 0x8000, 0, 1], [0, 1, 0x8000, 0xFFFF]),
            ("ui8", np.uint8, [0xFF, 0x80, 0, 1], [0, 1, 0x80, 0xFF]),
            ("i1", np.bool_, [True, False, True, False], [False, True, True, False]),
        ]
        for ty, dt, av, bv in cases:
            a = np.array(av, dtype=dt)
            b = np.array(bv, dtype=dt)
            for profile in ("mini", "ref"):
                for d in DIRS:
                    with self.subTest(ty=ty, profile=profile, dir=d):
                        out = _run_hlo(_compare_mlir(ty, 4, d, "UNSIGNED"), {"a": a, "b": b}, profile, False)
                        self._assert_bool_raw(out, _cmp_py(d, a, b), f"{ty} UNSIGNED {d} {profile}")

    def test_signed_and_notype_controls(self):
        si = np.array([-1, -2147483648, 0, 1], dtype=np.int32)
        si_b = np.array([0, 1, -2147483648, -1], dtype=np.int32)
        ui = np.array([0xFFFFFFFF, 0x80000000, 0, 1], dtype=np.uint32)
        ui_b = np.array([0, 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint32)
        for profile in ("mini", "ref"):
            for cmp_type in (None, "NOTYPE", "SIGNED"):
                for d in ("LT", "LE", "GT", "GE"):
                    with self.subTest(kind="si32", cmp_type=cmp_type, profile=profile, dir=d):
                        out = _run_hlo(_compare_mlir("i32", 4, d, cmp_type), {"a": si, "b": si_b}, profile, False)
                        self._assert_bool_raw(out, _cmp_py(d, si, si_b), f"i32 {cmp_type} {d}")
            for cmp_type in (None, "NOTYPE"):
                for d in ("LT", "GT"):
                    with self.subTest(kind="ui32_default", cmp_type=cmp_type, profile=profile, dir=d):
                        out = _run_hlo(_compare_mlir("ui32", 4, d, cmp_type), {"a": ui, "b": ui_b}, profile, False)
                        self._assert_bool_raw(out, _cmp_py(d, ui, ui_b), f"ui32 {cmp_type} {d}")

    def test_float_weakorder_totalorder_raw_controls(self):
        a = np.array([-0.0, np.inf, -np.inf, np.nan], dtype=np.float32)
        b = np.array([+0.0, np.inf, -np.inf, np.nan], dtype=np.float32)
        ka, kb = _totalorder_key_f32(a), _totalorder_key_f32(b)
        wa, wb = _weakorder_key_f32(a), _weakorder_key_f32(b)
        for profile in ("mini", "ref"):
            for d, want in (
                ("EQ", [True, True, True, False]),
                ("LT", [False, False, False, False]),
            ):
                with self.subTest(mode="FLOAT", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f32", 4, d, "FLOAT"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f32 FLOAT {d} {profile}")
            for d, want in (("LT", ka < kb), ("EQ", ka == kb)):
                with self.subTest(mode="TOTALORDER", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f32", 4, d, "TOTALORDER"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f32 TOTALORDER {d} {profile}")
            for d, want in (("LT", wa < wb), ("EQ", wa == wb)):
                with self.subTest(mode="WEAKORDER", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f32", 4, d, "WEAKORDER"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f32 WEAKORDER {d} {profile}")

    def test_mismatched_deprecated_compare_type_follows_operand(self):
        # Per StableHLO spec (C3) and linked interpreter, deprecated SIGNED/UNSIGNED
        # on integer/boolean operands is ignored; operand signedness always governs.
        si32 = np.array([-1, -2147483648, 0, 1], dtype=np.int32)
        si32_b = np.array([0, 1, -2147483648, -1], dtype=np.int32)
        ui32 = np.array([0xFFFFFFFF, 0x80000000, 0, 1], dtype=np.uint32)
        ui32_b = np.array([0, 1, 0x80000000, 0xFFFFFFFF], dtype=np.uint32)
        for profile in ("mini", "ref"):
            for opt in (False, True):
                for ty, attr, a, b in (
                    ("i32", "UNSIGNED", si32, si32_b),
                    ("ui32", "SIGNED", ui32, ui32_b),
                ):
                    for d in DIRS:
                        with self.subTest(ty=ty, attr=attr, profile=profile, opt=opt, dir=d, select=False):
                            out = _run_hlo(_compare_mlir(ty, 4, d, attr), {"a": a, "b": b}, profile, opt)
                            self._assert_bool_raw(out, _cmp_py(d, a, b), f"{ty} {attr} {d} {profile} opt={opt}")
                    for d in ("LT", "GT"):
                        with self.subTest(ty=ty, attr=attr, profile=profile, opt=opt, dir=d, select=True):
                            out = _run_hlo(_compare_mlir(ty, 4, d, attr, with_select=True), {"a": a, "b": b}, profile, opt)
                            want = np.where(_cmp_py(d, a, b), a, b).astype(a.dtype)
                            self.assertEqual(np.asarray(out).tobytes(), want.tobytes(), f"{ty} {attr} select {d} {profile} opt={opt}")

        extra = [
            ("i64", "UNSIGNED", np.int64, [-1, -9223372036854775808, 0, 1], [0, 1, -9223372036854775808, -1]),
            ("i64", "NOTYPE", np.int64, [-1, -9223372036854775808, 0, 1], [0, 1, -9223372036854775808, -1]),
            ("ui64", "SIGNED", np.uint64, [0xFFFFFFFFFFFFFFFF, 0x8000000000000000, 0, 1], [0, 1, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF]),
            ("ui16", "SIGNED", np.uint16, [0xFFFF, 0x8000, 0, 1], [0, 1, 0x8000, 0xFFFF]),
            ("ui8", "SIGNED", np.uint8, [0xFF, 0x80, 0, 1], [0, 1, 0x80, 0xFF]),
            ("i1", "SIGNED", np.bool_, [True, False, True, False], [False, True, True, False]),
        ]
        for ty, attr, dt, av, bv in extra:
            a = np.array(av, dtype=dt)
            b = np.array(bv, dtype=dt)
            for profile in ("mini", "ref"):
                for d in ("LT", "LE", "GT", "GE"):
                    with self.subTest(ty=ty, attr=attr, profile=profile, dir=d):
                        out = _run_hlo(_compare_mlir(ty, 4, d, attr), {"a": a, "b": b}, profile, False)
                        self._assert_bool_raw(out, _cmp_py(d, a, b), f"{ty} {attr} {d} {profile}")

    def test_f64_float_weakorder_totalorder_raw_controls(self):
        def _totalorder_key_f64(arr):
            bits = np.asarray(arr, dtype=np.float64).view(np.uint64)
            mask = np.where((bits & np.uint64(0x8000000000000000)) != 0, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0x8000000000000000))
            return bits ^ mask

        def _weakorder_key_f64(arr):
            raw = np.asarray(arr, dtype=np.float64).view(np.uint64)
            mag = raw & np.uint64(0x7FFFFFFFFFFFFFFF)
            zraw = np.where(mag == np.uint64(0), np.uint64(0), raw)
            keys = _totalorder_key_f64(zraw.view(np.float64))
            return keys, np.isnan(arr)

        a = np.array([-0.0, np.inf, -np.inf, np.nan], dtype=np.float64)
        b = np.array([+0.0, np.inf, -np.inf, np.nan], dtype=np.float64)
        ka, kb = _totalorder_key_f64(a), _totalorder_key_f64(b)
        wa, na = _weakorder_key_f64(a)
        wb, nb = _weakorder_key_f64(b)
        weak_lt = (~na & nb) | (~na & ~nb & (wa < wb))
        weak_eq = (na & nb) | (~na & ~nb & (wa == wb))
        for profile in ("mini", "ref"):
            for d, want in (("EQ", [True, True, True, False]), ("LT", [False, False, False, False])):
                with self.subTest(mode="FLOAT", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f64", 4, d, "FLOAT"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f64 FLOAT {d} {profile}")
            for d, want in (("LT", ka < kb), ("EQ", ka == kb)):
                with self.subTest(mode="TOTALORDER", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f64", 4, d, "TOTALORDER"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f64 TOTALORDER {d} {profile}")
            for d, want in (("LT", weak_lt), ("EQ", weak_eq)):
                with self.subTest(mode="WEAKORDER", profile=profile, dir=d):
                    out = _run_hlo(_compare_mlir("f64", 4, d, "WEAKORDER"), {"a": a, "b": b}, profile, False)
                    self._assert_bool_raw(out, want, f"f64 WEAKORDER {d} {profile}")

    def test_triangular_solve_transpose_attr(self):
        a = np.array([[2.0, 0.0], [1.0, 4.0]], dtype=np.float32)
        b = np.array([[4.0], [6.0]], dtype=np.float32)
        for profile in ("mini", "ref"):
            for mode in ("NO_TRANSPOSE", "TRANSPOSE", "ADJOINT"):
                with self.subTest(profile=profile, mode=mode):
                    mlir = (
                        "module {\n"
                        '  func.func @main(%a: tensor<2x2xf32> {opentsp.name = "a"}, '
                        '%b: tensor<2x1xf32> {opentsp.name = "b"}) -> tensor<2x1xf32> {\n'
                        f'    %r = "stablehlo.triangular_solve"(%a, %b) {{left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose {mode}>}} : (tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x1xf32>\n'
                        "    return %r : tensor<2x1xf32>\n"
                        "  }\n"
                        "}\n"
                    )
                    got = np.asarray(_run_hlo(mlir, {"a": a, "b": b}, profile, False), dtype=np.float32)
                    mat = a if mode == "NO_TRANSPOSE" else a.T
                    want = np.linalg.solve(mat, b).astype(np.float32)
                    self.assertEqual(got.tobytes(), want.tobytes(), f"trisolve {mode} {profile}: got={got.tolist()} want={want.tolist()}")

    def test_typed_dim_numbers_nontrivial(self):
        # 1. Permuted NHWC convolution: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
        conv_x = np.arange(1 * 3 * 3 * 2, dtype=np.float32).reshape(1, 3, 3, 2)
        conv_w = np.arange(2 * 2 * 2 * 1, dtype=np.float32).reshape(2, 2, 2, 1)
        conv_want = np.zeros((1, 2, 2, 1), dtype=np.float32)
        for oh in range(2):
            for ow in range(2):
                conv_want[0, oh, ow, 0] = np.sum(conv_x[0, oh:oh + 2, ow:ow + 2, :] * conv_w[:, :, :, 0])
        conv_mlir = (
            "module {\n"
            '  func.func @main(%x: tensor<1x3x3x2xf32> {opentsp.name = "x"}, '
            '%w: tensor<2x2x2x1xf32> {opentsp.name = "w"}) -> tensor<1x2x2x1xf32> {\n'
            "    %y = stablehlo.convolution(%x, %w)\n"
            "      dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],\n"
            "      window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [1, 1]}\n"
            "      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}\n"
            "      : (tensor<1x3x3x2xf32>, tensor<2x2x2x1xf32>) -> tensor<1x2x2x1xf32>\n"
            "    return %y : tensor<1x2x2x1xf32>\n"
            "  }\n"
            "}\n"
        )

        # 2. Batched dot_general with non-trivial contracting dims [2] x [1]
        dot_a = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        dot_b = np.arange(2 * 4 * 2, dtype=np.float32).reshape(2, 4, 2)
        dot_want = np.matmul(dot_a, dot_b).astype(np.float32)
        dot_mlir = (
            "module {\n"
            '  func.func @main(%a: tensor<2x3x4xf32> {opentsp.name = "a"}, '
            '%b: tensor<2x4x2xf32> {opentsp.name = "b"}) -> tensor<2x3x2xf32> {\n'
            "    %y = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [1]\n"
            "      : (tensor<2x3x4xf32>, tensor<2x4x2xf32>) -> tensor<2x3x2xf32>\n"
            "    return %y : tensor<2x3x2xf32>\n"
            "  }\n"
            "}\n"
        )

        # 3. Non-batched dot_general (empty batching_dims) with permuted contracting dims [0] x [1]
        da2 = np.arange(3 * 2, dtype=np.float32).reshape(3, 2)
        db2 = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
        dot2_want = (da2.T @ db2.T).astype(np.float32)
        dot2_mlir = (
            "module {\n"
            '  func.func @main(%a: tensor<3x2xf32> {opentsp.name = "a"}, '
            '%b: tensor<4x3xf32> {opentsp.name = "b"}) -> tensor<2x4xf32> {\n'
            "    %y = stablehlo.dot_general %a, %b, contracting_dims = [0] x [1]\n"
            "      : (tensor<3x2xf32>, tensor<4x3xf32>) -> tensor<2x4xf32>\n"
            "    return %y : tensor<2x4xf32>\n"
            "  }\n"
            "}\n"
        )

        # 4. Gather with empty collapsed_slice_dims = []
        g_in = np.arange(3 * 2, dtype=np.float32).reshape(3, 2)
        g_idx = np.array([[2], [0]], dtype=np.int32)
        g_want = g_in[[2, 0]][:, None, :].astype(np.float32)
        g_mlir = (
            "module {\n"
            '  func.func @main(%x: tensor<3x2xf32> {opentsp.name = "x"}, '
            '%idx: tensor<2x1xi32> {opentsp.name = "idx"}) -> tensor<2x1x2xf32> {\n'
            '    %y = "stablehlo.gather"(%x, %idx) {\n'
            "      dimension_numbers = #stablehlo.gather<\n"
            "        offset_dims = [1, 2],\n"
            "        collapsed_slice_dims = [],\n"
            "        start_index_map = [0],\n"
            "        index_vector_dim = 1>,\n"
            "      slice_sizes = array<i64: 1, 2>\n"
            "    } : (tensor<3x2xf32>, tensor<2x1xi32>) -> tensor<2x1x2xf32>\n"
            "    return %y : tensor<2x1x2xf32>\n"
            "  }\n"
            "}\n"
        )

        # 5. Scatter with empty inserted_window_dims = []
        s_in = np.zeros((3, 2), dtype=np.float32)
        s_idx = np.array([[2], [0]], dtype=np.int32)
        s_upd = np.array([[[10.0, 20.0]], [[30.0, 40.0]]], dtype=np.float32)
        s_want = np.zeros((3, 2), dtype=np.float32)
        s_want[2] = [10.0, 20.0]
        s_want[0] = [30.0, 40.0]
        s_mlir = (
            "module {\n"
            '  func.func @main(%x: tensor<3x2xf32> {opentsp.name = "x"}, '
            '%idx: tensor<2x1xi32> {opentsp.name = "idx"}, '
            '%u: tensor<2x1x2xf32> {opentsp.name = "u"}) -> tensor<3x2xf32> {\n'
            '    %y = "stablehlo.scatter"(%x, %idx, %u) ({\n'
            "      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n"
            "        stablehlo.return %rhs : tensor<f32>\n"
            "    }) {\n"
            "      scatter_dimension_numbers = #stablehlo.scatter<\n"
            "        update_window_dims = [1, 2],\n"
            "        inserted_window_dims = [],\n"
            "        scatter_dims_to_operand_dims = [0],\n"
            "        index_vector_dim = 1>,\n"
            "      indices_are_sorted = false,\n"
            "      unique_indices = true\n"
            "    } : (tensor<3x2xf32>, tensor<2x1xi32>, tensor<2x1x2xf32>) -> tensor<3x2xf32>\n"
            "    return %y : tensor<3x2xf32>\n"
            "  }\n"
            "}\n"
        )

        # 6. Scatter with permuted scatter_dims_to_operand_dims = [1] and inserted_window_dims = [1]
        sp_in = np.zeros((2, 4), dtype=np.float32)
        sp_idx = np.array([[3], [1]], dtype=np.int32)
        sp_upd = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        sp_want = np.zeros((2, 4), dtype=np.float32)
        sp_want[:, 3] = [5.0, 6.0]
        sp_want[:, 1] = [7.0, 8.0]
        sp_mlir = (
            "module {\n"
            '  func.func @main(%x: tensor<2x4xf32> {opentsp.name = "x"}, '
            '%idx: tensor<2x1xi32> {opentsp.name = "idx"}, '
            '%u: tensor<2x2xf32> {opentsp.name = "u"}) -> tensor<2x4xf32> {\n'
            '    %y = "stablehlo.scatter"(%x, %idx, %u) ({\n'
            "      ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):\n"
            "        stablehlo.return %rhs : tensor<f32>\n"
            "    }) {\n"
            "      scatter_dimension_numbers = #stablehlo.scatter<\n"
            "        update_window_dims = [1],\n"
            "        inserted_window_dims = [1],\n"
            "        scatter_dims_to_operand_dims = [1],\n"
            "        index_vector_dim = 1>,\n"
            "      indices_are_sorted = false,\n"
            "      unique_indices = true\n"
            "    } : (tensor<2x4xf32>, tensor<2x1xi32>, tensor<2x2xf32>) -> tensor<2x4xf32>\n"
            "    return %y : tensor<2x4xf32>\n"
            "  }\n"
            "}\n"
        )

        cases = [
            ("conv_nhwc", conv_mlir, {"x": conv_x, "w": conv_w}, conv_want),
            ("dot_batched", dot_mlir, {"a": dot_a, "b": dot_b}, dot_want),
            ("dot_empty_batch_permuted", dot2_mlir, {"a": da2, "b": db2}, dot2_want),
            ("gather_empty_collapsed", g_mlir, {"x": g_in, "idx": g_idx}, g_want),
            ("scatter_empty_inserted", s_mlir, {"x": s_in, "idx": s_idx, "u": s_upd}, s_want),
            ("scatter_permuted_axis1", sp_mlir, {"x": sp_in, "idx": sp_idx, "u": sp_upd}, sp_want),
        ]
        for profile in ("mini", "ref"):
            for label, mlir, feeds, want in cases:
                with self.subTest(case=label, profile=profile):
                    got = np.asarray(_run_hlo(mlir, feeds, profile, False), dtype=np.float32)
                    self.assertEqual(got.tobytes(), want.tobytes(), f"{label} {profile}: got={got.tolist()} want={want.tolist()}")


if __name__ == "__main__":
    unittest.main()
