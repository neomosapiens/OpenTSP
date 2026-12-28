"""Regression tests for tspc.fx / tspc.frontend dtype promotion and integer literal validity."""
from __future__ import annotations

import unittest

import torch

from tspc import fx
from tspc.frontend import format_scalar


class Mod(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class TestFxDtypeLiteralSemantics(unittest.TestCase):
    def test_format_scalar_wraps_signed_and_unsigned_int_literals_to_width(self):
        cases = [
            (-1, "ui8", "255"),
            (300, "ui8", "44"),
            (0, "ui8", "0"),
            (255, "ui8", "255"),
            (-1, "ui16", "65535"),
            (-1, "ui32", str((1 << 32) - 1)),
            (-1, "ui64", str((1 << 64) - 1)),
            (200, "i8", "-56"),
            (-129, "i8", "127"),
            (-128, "i8", "-128"),
            (127, "i8", "127"),
            (32768, "i16", "-32768"),
            (-(1 << 63), "i64", str(-(1 << 63))),
        ]
        for val, dt, want in cases:
            with self.subTest(val=val, dt=dt):
                self.assertEqual(format_scalar(val, dt), want)

    def test_reciprocal_promotes_int_and_bool_inputs_before_divide(self):
        for dt, tag, sample in (
            (torch.int32, "i32", torch.tensor([2, 4], dtype=torch.int32)),
            (torch.int64, "i64", torch.tensor([2, 4], dtype=torch.int64)),
            (torch.int8, "i8", torch.tensor([2, 4], dtype=torch.int8)),
            (torch.uint8, "ui8", torch.tensor([2, 4], dtype=torch.uint8)),
            (torch.bool, "i1", torch.tensor([True, False], dtype=torch.bool)),
        ):
            with self.subTest(dtype=tag):
                ir = fx.module(Mod(lambda x: torch.reciprocal(x)), [("x", [2], tag, "runtime")], [sample])
                self.assertIn(f"stablehlo.convert %x : (tensor<2x{tag}>) -> tensor<2xf32>", ir)
                self.assertIn("dense<1.000000000e+00> : tensor<2xf32>", ir)
                self.assertIn("stablehlo.divide %v", ir)
                self.assertIn("-> (tensor<2xf32>)", ir)

    def test_pow_float_two_promotes_int_inputs_while_int_two_stays_typed(self):
        for tag, sample in (
            ("i32", torch.tensor([2, -3], dtype=torch.int32)),
            ("i64", torch.tensor([2, -3], dtype=torch.int64)),
            ("ui8", torch.tensor([2, 16], dtype=torch.uint8)),
        ):
            with self.subTest(dtype=tag, exp=2.0):
                ir_f = fx.module(Mod(lambda x: x ** 2.0), [("x", [2], tag, "runtime")], [sample])
                self.assertIn(f"stablehlo.convert %x : (tensor<2x{tag}>) -> tensor<2xf32>", ir_f)
                self.assertIn("stablehlo.multiply %v0, %v0 : tensor<2xf32>", ir_f)
                self.assertIn("-> (tensor<2xf32>)", ir_f)

            with self.subTest(dtype=tag, exp=2):
                ir_i = fx.module(Mod(lambda x: x ** 2), [("x", [2], tag, "runtime")], [sample])
                self.assertNotIn("stablehlo.convert", ir_i)
                self.assertIn(f"stablehlo.multiply %x, %x : tensor<2x{tag}>", ir_i)
                self.assertIn(f"-> (tensor<2x{tag}>)", ir_i)

    def test_out_of_range_int_scalars_emit_valid_wrapped_mlir_literals(self):
        u8 = torch.tensor([0, 255], dtype=torch.uint8)
        ir_gt = fx.module(Mod(lambda a: a > -1), [("a", [2], "ui8", "runtime")], [u8])
        self.assertIn("dense<255> : tensor<2xui8>", ir_gt)
        self.assertNotIn("dense<-1> : tensor<2xui8>", ir_gt)

        ir_lt = fx.module(Mod(lambda a: a < 300), [("a", [2], "ui8", "runtime")], [u8])
        self.assertIn("dense<44> : tensor<2xui8>", ir_lt)
        self.assertNotIn("dense<300> : tensor<2xui8>", ir_lt)

        ir_add = fx.module(Mod(lambda a: a + (-1)), [("a", [2], "ui8", "runtime")], [torch.tensor([5, 10], dtype=torch.uint8)])
        self.assertIn("dense<255> : tensor<2xui8>", ir_add)
        self.assertNotIn("dense<-1> : tensor<2xui8>", ir_add)

        ir_full = fx.module(Mod(lambda a: torch.full_like(a, -1)), [("a", [2], "ui8", "runtime")], [torch.zeros(2, dtype=torch.uint8)])
        self.assertIn("dense<255> : tensor<2xui8>", ir_full)
        self.assertNotIn("dense<-1> : tensor<2xui8>", ir_full)

        i8 = torch.tensor([-1, 127], dtype=torch.int8)
        ir_i8 = fx.module(Mod(lambda a: a < 200), [("a", [2], "i8", "runtime")], [i8])
        self.assertIn("dense<-56> : tensor<2xi8>", ir_i8)
        self.assertNotIn("dense<200> : tensor<2xi8>", ir_i8)

    def test_neg_zero_preserved_and_complex_remains_unsupported(self):
        ir_nz = fx.module(Mod(lambda a: torch.full_like(a, -0.0)), [("a", [2], "f32", "runtime")], [torch.zeros(2, dtype=torch.float32)])
        self.assertIn("dense<-0.000000000e+00> : tensor<2xf32>", ir_nz)
        with self.assertRaises(KeyError):
            fx.module(Mod(lambda x: x + x), [("x", [1], "c64", "runtime")], [torch.tensor([1 + 2j], dtype=torch.complex64)])


if __name__ == "__main__":
    unittest.main()
