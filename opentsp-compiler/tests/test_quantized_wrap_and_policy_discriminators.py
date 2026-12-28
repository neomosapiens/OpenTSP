"""Focused regression tests for signed i32 wrap boundaries, policy ties, and ml_dtypes compatibility."""
from __future__ import annotations

import struct
import unittest

import ml_dtypes
import numpy as np
import torch

from tspc import ops
from tspc.quantization import QuantizationSpec, pack_int4, quantize_weights, unpack_int4


def _i32_wrap(value: int) -> int:
    return ((value + (1 << 31)) % (1 << 32)) - (1 << 31)


def _i32_sat(value: int) -> int:
    return max(-(1 << 31), min((1 << 31) - 1, value))


def _f32_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().numpy().astype(np.float32, copy=False).tobytes()


class TestQuantizedWrapAndPolicyDiscriminators(unittest.TestCase):
    def test_k132097_and_k132104_do_not_wrap_while_k132105_wraps_all_policies(self):
        # Independent exact Python integer arithmetic (no BLAS oracle).
        for k, expect_wrap in ((132097, False), (132104, False), (132105, True)):
            exact_neg = -16256 * k  # 127 * (-128) * k
            self.assertEqual(exact_neg != _i32_wrap(exact_neg), expect_wrap)
            if not expect_wrap:
                self.assertEqual(_i32_wrap(exact_neg), _i32_sat(exact_neg))
            else:
                self.assertEqual(_i32_wrap(exact_neg), 2147468416)
                self.assertEqual(_i32_wrap(-exact_neg), -2147468416)

            for sign, exact in ((1, exact_neg), (-1, -exact_neg)):
                want = np.float32(_i32_wrap(exact)).tobytes()
                x = torch.full((k,), 127.0 * sign, dtype=torch.float32)
                w = torch.full((1, k), -128, dtype=torch.int8)
                s = torch.ones((1, 1), dtype=torch.float32)
                a = torch.tensor([1.0, 1.0], dtype=torch.float32)

                class WrapProbe(torch.nn.Module):
                    def forward(self, xx, ww, ss, aa):
                        return (
                            ops.quantized_linear(xx, ww, ss, aa, k),
                            ops.quantized_linear_dynamic(xx, ww, ss, k),
                            ops.quantized_linear_groupwise(xx, ww, ss, k),
                        )

                mod = WrapProbe()
                exported = torch.export.export(mod, (x, w, s, a), strict=False).module()
                for route, call in (("eager", mod), ("export", exported)):
                    ys = call(x, w, s, a)
                    for name, y in zip(("static", "dynamic", "groupwise"), ys, strict=True):
                        with self.subTest(k=k, sign=sign, route=route, policy=name):
                            self.assertEqual(tuple(y.shape), (1,))
                            self.assertEqual(y.dtype, torch.float32)
                            self.assertEqual(_f32_bytes(y), want)

    def test_tie_discriminator_all_policies_eager_export_and_porbeagle(self):
        class Probe(torch.nn.Module):
            def forward(self, x, w, s, a):
                return (
                    ops.quantized_linear(x, w, s, a, 2),
                    ops.quantized_linear_dynamic(x, w, s, 2),
                    ops.quantized_linear_groupwise(x, w, s, 2),
                )

        class AliasProbe(torch.nn.Module):
            def forward(self, x, w, s, a):
                return (
                    torch.ops.porbeagle.quantized_linear(x, w, s, a, 2),
                    torch.ops.porbeagle.quantized_linear_dynamic(x, w, s, 2),
                    torch.ops.porbeagle.quantized_linear_groupwise(x, w, s, 2),
                )

        x = torch.tensor([381.0, 4.5, 1.0], dtype=torch.float32)
        w = torch.tensor([[0, 1, 0], [0, 0, 1]], dtype=torch.int8)
        s = torch.ones(2, 2, dtype=torch.float32)
        a = torch.tensor([3.0, 1.0 / 3.0], dtype=torch.float32)
        args = (x, w, s, a)
        expected_pairs = ([6.0, 0.0], [3.0, 0.0], [3.0, 1.0])

        for label, mod in (("opentsp", Probe()), ("porbeagle", AliasProbe())):
            exported = torch.export.export(mod, args, strict=False).module()
            for route, call in (("eager", mod), ("export", exported)):
                for y, pair in zip(call(*args), expected_pairs, strict=True):
                    with self.subTest(ns=label, route=route, pair=pair):
                        want = torch.tensor(pair, dtype=torch.float32)
                        self.assertEqual(y.shape, want.shape)
                        self.assertEqual(y.dtype, want.dtype)
                        self.assertEqual(_f32_bytes(y), _f32_bytes(want))

        # Rank-4 alternating rows with N=1 must produce +0.0 on both rows.
        x4 = torch.stack([x, -x]).reshape(2, 1, 1, 3)
        w1 = w[1:2]
        s1 = s[:, 1:]
        y4 = ops.quantized_linear_dynamic(x4, w1, s1, 2)
        self.assertEqual(tuple(y4.shape), (2, 1, 1, 1))
        self.assertEqual(_f32_bytes(y4), struct.pack("<2I", 0, 0))

        # Rank-3 K=N=1 G=7 negative and positive rows.
        y3 = ops.quantized_linear(
            torch.tensor([[[1.0]], [[-2.0]]], dtype=torch.float32),
            torch.tensor([[-7]], dtype=torch.int8),
            torch.ones(1, 1, dtype=torch.float32),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            7,
        )
        self.assertEqual(tuple(y3.shape), (2, 1, 1))
        self.assertEqual(_f32_bytes(y3), struct.pack("<2f", -7.0, 14.0))

    def test_subnormal_overflow_order_and_asymmetric_packing_controls(self):
        # Dynamic floor G >= K
        x_sub = torch.tensor([0.0, 2.0 ** -149, 2.0 ** -121, 3.0 * (2.0 ** -121), -3.0 * (2.0 ** -121)], dtype=torch.float32)
        w_eye = torch.eye(5, dtype=torch.int8)
        s_eye = torch.ones((1, 5), dtype=torch.float32)
        y_sub = ops.quantized_linear_dynamic(x_sub, w_eye, s_eye, 5)
        self.assertEqual(_f32_bytes(y_sub), struct.pack("<5f", 0.0, 0.0, 0.0, 2.0 ** -119, -(2.0 ** -119)))

        # f32 max with tail group (v2 vs v3)
        fmax = np.finfo(np.float32).max
        xm = torch.tensor([float(fmax), 0.0, 1.0], dtype=torch.float32)
        wm = torch.tensor([[1, 0, 0], [0, 0, 1]], dtype=torch.int8)
        sm = torch.ones((2, 2), dtype=torch.float32)
        y_v2 = ops.quantized_linear_dynamic(xm, wm, sm, 2)
        y_v3 = ops.quantized_linear_groupwise(xm, wm, sm, 2)
        self.assertEqual(_f32_bytes(y_v2), struct.pack("<2I", 0x7F7FFFFE, 0))
        self.assertEqual(_f32_bytes(y_v3), struct.pack("<2I", 0x7F7FFFFE, 0x3F800000))

        # Static scaling order prevents premature overflow
        y_s1 = ops.quantized_linear(
            torch.tensor([2.0 ** -127], dtype=torch.float32),
            torch.tensor([[1]], dtype=torch.int8),
            torch.ones((1, 1), dtype=torch.float32),
            torch.tensor([2.0 ** -127, 2.0 ** 127], dtype=torch.float32),
            1,
        )
        self.assertEqual(_f32_bytes(y_s1), struct.pack("<f", 2.0 ** -127))

        y_s2 = ops.quantized_linear(
            torch.tensor([2.0 ** 127], dtype=torch.float32),
            torch.tensor([[2]], dtype=torch.int8),
            torch.tensor([[0.25]], dtype=torch.float32),
            torch.tensor([2.0 ** 127, 2.0 ** -127], dtype=torch.float32),
            1,
        )
        self.assertEqual(_f32_bytes(y_s2), struct.pack("<f", 2.0 ** 126))

        # Ascending f32 group accumulation from +0.0
        y_asc = ops.quantized_linear(
            torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
            torch.tensor([[1, 1, -1]], dtype=torch.int8),
            torch.tensor([[2.0 ** 24], [1.0], [2.0 ** 24]], dtype=torch.float32),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            1,
        )
        self.assertEqual(_f32_bytes(y_asc), struct.pack("<I", 0))

        # Asymmetric scales and exact packing
        w_asym = np.array([[7, -7, 14], [21, 0, -28]], dtype=np.float32)
        packed, scales = quantize_weights(w_asym, QuantizationSpec(group_size=2))
        self.assertEqual(packed.tolist(), [[0x97, 0x07], [0x07, 0x09]])
        resident_scales = scales.T
        self.assertEqual(resident_scales.tolist(), [[1.0, 3.0], [2.0, 4.0]])
        y_asym = ops.quantized_linear(
            torch.ones(3, dtype=torch.float32),
            torch.from_numpy(unpack_int4(packed, w_asym.shape)),
            torch.from_numpy(resident_scales.copy()),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            2,
        )
        self.assertEqual(_f32_bytes(y_asym), struct.pack("<2f", 14.0, -7.0))

        # Signed nibble control packing
        nib = np.array([[-7, -1, 0, 7, -2]], dtype=np.int8)
        self.assertEqual(pack_int4(nib).tobytes().hex(), "f9700e")

    def test_ml_dtypes_bfloat16_and_fp8_accepted_while_void_bool_complex_rejected(self):
        spec = QuantizationSpec(group_size=3)
        for dt in (ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2):
            with self.subTest(dtype=str(dt)):
                arr = np.array([[7, -7, 1]], dtype=dt)
                p_got, s_got = quantize_weights(arr, spec)
                p_ref, s_ref = quantize_weights(arr.astype(np.float32), spec)
                self.assertEqual(p_got.tolist(), [[0x97, 0x01]])
                self.assertEqual(s_got.tolist(), [[1.0]])
                self.assertEqual(p_got.tobytes(), p_ref.tobytes())
                self.assertEqual(s_got.tobytes(), s_ref.tobytes())

        for label, bad in (
            ("structured_void", np.array([(1.0, 2.0)], dtype=[("x", "f4"), ("y", "f4")])),
            ("raw_void", np.zeros((1, 3), dtype="|V2")),
            ("bool", np.array([[True, False, True]], dtype=np.bool_)),
            ("complex64", np.array([[1 + 2j, 0, 0]], dtype=np.complex64)),
            ("string", np.array([["1", "2", "3"]])),
        ):
            with self.subTest(rejected=label):
                with self.assertRaises(ValueError):
                    quantize_weights(bad, spec)


if __name__ == "__main__":
    unittest.main()
