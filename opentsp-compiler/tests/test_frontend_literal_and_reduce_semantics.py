"""Regression tests for tspc.frontend scalar literal precision and B.reduce identities."""
from __future__ import annotations

import math
import re
import struct
import unittest

import torch

from tspc import fx
from tspc.frontend import B, fl, format_scalar, t


class TestFrontendLiteralAndReduceSemantics(unittest.TestCase):
    def test_f64_literals_roundtrip_bit_exact(self):
        values = [
            1.0 + 2.0 ** -52,
            math.pi,
            5e-324,
            -0.0,
            +0.0,
            2.2250738585072014e-308,
            1.7976931348623157e+308,
            -1.7976931348623157e+308,
        ]
        for val in values:
            for lit in (fl(val), fl(val, "f64"), format_scalar(val, "f64")):
                with self.subTest(val=val, lit=lit):
                    self.assertEqual(struct.pack("d", float(lit)), struct.pack("d", val))

    def test_nonfinite_format_scalar_width_matched(self):
        self.assertEqual(format_scalar(float("nan"), "f16"), "0x7E00")
        self.assertEqual(format_scalar(float("inf"), "f16"), "0x7C00")
        self.assertEqual(format_scalar(float("-inf"), "f16"), "0xFC00")
        self.assertEqual(format_scalar(float("nan"), "bf16"), "0x7FC0")
        self.assertEqual(format_scalar(float("inf"), "bf16"), "0x7F80")
        self.assertEqual(format_scalar(float("-inf"), "bf16"), "0xFF80")
        self.assertEqual(format_scalar(float("nan"), "f32"), "0x7FC00000")
        self.assertEqual(format_scalar(float("inf"), "f32"), "0x7F800000")
        self.assertEqual(format_scalar(float("-inf"), "f32"), "0xFF800000")
        self.assertEqual(format_scalar(float("nan"), "f64"), "0x7FF8000000000000")
        self.assertEqual(format_scalar(float("inf"), "f64"), "0x7FF0000000000000")
        self.assertEqual(format_scalar(float("-inf"), "f64"), "0xFFF0000000000000")
        self.assertEqual(format_scalar(float("nan"), "f8E4M3FN"), "0x7F")
        with self.assertRaises(NotImplementedError):
            format_scalar(float("inf"), "f8E4M3FN")

    def test_reduce_initial_values_across_dtypes_and_kinds(self):
        cases = [
            ("f64", "maximum", "0xFFF0000000000000"),
            ("f64", "minimum", "0x7FF0000000000000"),
            ("f64", "add", "0.0"),
            ("f64", "multiply", "1.0"),
            ("f32", "maximum", "0xFF800000"),
            ("f32", "minimum", "0x7F800000"),
            ("f32", "multiply", "1.0"),
            ("f16", "maximum", "0xFC00"),
            ("f16", "minimum", "0x7C00"),
            ("bf16", "maximum", "0xFF80"),
            ("bf16", "minimum", "0x7F80"),
            ("i8", "maximum", "-128"),
            ("i8", "minimum", "127"),
            ("i8", "add", "0"),
            ("i8", "multiply", "1"),
            ("i32", "maximum", str(-(1 << 31))),
            ("i32", "minimum", str((1 << 31) - 1)),
            ("i32", "multiply", "1"),
            ("ui8", "maximum", "0"),
            ("ui8", "minimum", "255"),
            ("ui8", "add", "0"),
            ("ui8", "multiply", "1"),
            ("ui16", "minimum", "65535"),
            ("ui32", "minimum", str((1 << 32) - 1)),
            ("ui64", "minimum", str((1 << 64) - 1)),
            ("ui64", "multiply", "1"),
            ("i1", "maximum", "false"),
            ("i1", "minimum", "true"),
            ("i1", "add", "false"),
            ("i1", "multiply", "true"),
            ("i1", "and", "true"),
            ("i1", "or", "false"),
            ("f8E4M3FN", "add", "0.0"),
            ("f8E4M3FN", "multiply", "1.0"),
        ]
        for dt, kind, want in cases:
            with self.subTest(dt=dt, kind=kind):
                b = B()
                x = b.v(t([4], dt))
                b.reduce(x, 0, kind)
                self.assertIn(f"dense<{want}> : tensor<{dt}>", b.lines[0])
        with self.assertRaises(NotImplementedError):
            b = B()
            b.reduce(b.v(t([4], "f8E4M3FN")), 0, "maximum")

    def test_fx_emits_bit_exact_f64_literals_and_valid_reduce_inits(self):
        class AddEps(torch.nn.Module):
            def forward(self, x):
                return x + (1.0 + 2.0 ** -52)

        ir_add = fx.module(AddEps(), [("x", [2], "f64", "runtime")], [torch.zeros(2, dtype=torch.float64)])
        m = re.search(r"dense<([^>]+)> : tensor<2xf64>", ir_add)
        self.assertIsNotNone(m)
        self.assertEqual(struct.pack("d", float(m.group(1))), struct.pack("d", 1.0 + 2.0 ** -52))

        class FullNegZero(torch.nn.Module):
            def forward(self, x):
                return torch.full_like(x, -0.0)

        ir_nz = fx.module(FullNegZero(), [("x", [2], "f64", "runtime")], [torch.zeros(2, dtype=torch.float64)])
        m = re.search(r"dense<([^>]+)> : tensor<2xf64>", ir_nz)
        self.assertIsNotNone(m)
        self.assertEqual(struct.pack("d", float(m.group(1))), struct.pack("d", -0.0))

        class AmaxF64(torch.nn.Module):
            def forward(self, x):
                return x.amax(dim=-1)

        ir_max = fx.module(AmaxF64(), [("x", [2], "f64", "runtime")], [torch.tensor([-1.0, -2.0], dtype=torch.float64)])
        self.assertIn("dense<0xFFF0000000000000> : tensor<f64>", ir_max)

        class AmaxU8(torch.nn.Module):
            def forward(self, x):
                return x.amax(dim=-1)

        ir_u8 = fx.module(AmaxU8(), [("x", [2], "ui8", "runtime")], [torch.tensor([1, 5], dtype=torch.uint8)])
        self.assertIn("dense<0> : tensor<ui8>", ir_u8)

        class AminU8(torch.nn.Module):
            def forward(self, x):
                return x.amin(dim=-1)

        ir_u8min = fx.module(AminU8(), [("x", [2], "ui8", "runtime")], [torch.tensor([1, 5], dtype=torch.uint8)])
        self.assertIn("stablehlo.minimum", ir_u8min)
        self.assertIn("dense<255> : tensor<ui8>", ir_u8min)

        class ZeroExtentSum(torch.nn.Module):
            def forward(self, x):
                return x.sum(dim=-1)

        ir_ze = fx.module(ZeroExtentSum(), [("x", [2, 0], "f64", "runtime")], [torch.empty((2, 0), dtype=torch.float64)])
        self.assertIn("dense<0.0> : tensor<f64>", ir_ze)
        self.assertIn("(tensor<2x0xf64>, tensor<f64>) -> tensor<2xf64>", ir_ze)

    def test_fx_reduction_edge_cases_amin_scalar_empty_mean_and_softmax(self):
        class Mod(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        u8_2d = torch.tensor([[5, 2], [255, 0]], dtype=torch.uint8)
        for dims, out_ty in (
            ((-1,), "tensor<2xui8>"),
            ((0, 1), "tensor<ui8>"),
            ((), "tensor<ui8>"),
        ):
            with self.subTest(case="u8_amin", dims=dims):
                ir = fx.module(Mod(lambda x, d=dims: x.amin(d)), [("x", [2, 2], "ui8", "runtime")], [u8_2d])
                self.assertIn("stablehlo.minimum", ir)
                self.assertIn("dense<255> : tensor<ui8>", ir)
                self.assertIn(f"-> {out_ty}", ir)

        ir_keep = fx.module(Mod(lambda x: x.amin(0, keepdim=True)), [("x", [2, 2], "ui8", "runtime")], [u8_2d])
        self.assertIn("stablehlo.minimum", ir_keep)
        self.assertIn("dense<255> : tensor<ui8>", ir_keep)
        self.assertIn("tensor<1x2xui8>", ir_keep)

        s0 = torch.tensor(3.0, dtype=torch.float32)
        for label, fn in (
            ("sum_0", lambda x: x.sum(0)),
            ("sum_m1", lambda x: x.sum(-1)),
            ("amax_0", lambda x: x.amax(0)),
            ("amin_0", lambda x: x.amin(0)),
            ("mean_default", lambda x: x.mean()),
            ("mean_0", lambda x: x.mean(0)),
            ("softmax_0", lambda x: torch.softmax(x, dim=0)),
            ("log_softmax_0", lambda x: torch.log_softmax(x, dim=0)),
        ):
            with self.subTest(case="rank0", op=label):
                ir = fx.module(Mod(fn), [("x", [], "f32", "runtime")], [s0])
                self.assertIn("-> (tensor<f32>)", ir)
                if label == "softmax_0":
                    self.assertIn("stablehlo.exponential", ir)
                    self.assertIn("stablehlo.subtract", ir)
                elif label == "log_softmax_0":
                    self.assertIn("stablehlo.subtract", ir)

        x2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        ir_mean_empty = fx.module(Mod(lambda x: x.mean([])), [("x", [2, 2], "f32", "runtime")], [x2])
        self.assertEqual(ir_mean_empty.count("stablehlo.reduce("), 2)
        self.assertIn("2.500000000e-01", ir_mean_empty)
        self.assertIn("-> tensor<f32>", ir_mean_empty)

        ze = torch.empty((2, 0), dtype=torch.float32)
        eager_ze_mean = ze.mean(-1)
        self.assertEqual(tuple(eager_ze_mean.shape), (2,))
        self.assertEqual(eager_ze_mean.dtype, torch.float32)
        raw_ze_mean = eager_ze_mean.detach().contiguous().view(torch.uint8).numpy().tobytes()
        self.assertEqual(raw_ze_mean, struct.pack("<2I", 0xFFC00000, 0xFFC00000))
        ir_ze_mean = fx.module(Mod(lambda x: x.mean(-1)), [("x", [2, 0], "f32", "runtime")], [ze])
        self.assertIn("-> (tensor<2xf32>)", ir_ze_mean)
        self.assertNotIn("0x7FC00000", ir_ze_mean)
        self.assertNotIn("stablehlo.reduce(", ir_ze_mean)
        m_const = re.search(r"(%v\d+) = stablehlo\.constant dense<0xFFC00000> : tensor<2xf32>", ir_ze_mean)
        self.assertIsNotNone(m_const, ir_ze_mean)
        self.assertIn(f"return {m_const.group(1)} : tensor<2xf32>", ir_ze_mean)


if __name__ == "__main__":
    unittest.main()
