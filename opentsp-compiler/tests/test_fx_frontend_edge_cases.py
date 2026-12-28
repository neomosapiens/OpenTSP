"""CPU-only frontend tests for tspc.fx emission correctness (no native tools required)."""
import unittest

import torch

from tspc import fx


class _Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class FxFrontendEdgeCasesTest(unittest.TestCase):
    def test_dummy_args_covers_all_declared_dtypes(self):
        for torch_dt, dt_name in fx.DT.items():
            with self.subTest(dt_name):
                args = fx.dummy_args([("x", [2, 3], dt_name, "data")])
                self.assertEqual(len(args), 1)
                self.assertEqual(args[0].dtype, torch_dt)
                self.assertEqual(list(args[0].shape), [2, 3])

    def test_scalar_like_integer_and_nonfinite_float_literals(self):
        cases = [
            ("add_i8", lambda x: (x + 1,), [("x", [4], "i8", "data")], [torch.ones(4, dtype=torch.int8)],
             "dense<1> : tensor<4xi8>"),
            ("relu_i8", lambda x: (torch.relu(x),), [("x", [4], "i8", "data")],
             [torch.tensor([-2, -1, 0, 3], dtype=torch.int8)], "dense<0> : tensor<4xi8>"),
            ("full_f16_inf", lambda x: (torch.full_like(x, float("inf")),), [("x", [4], "f16", "data")],
             [torch.ones(4, dtype=torch.float16)], "dense<0x7C00> : tensor<4xf16>"),
            ("full_bf16_ninf", lambda x: (torch.full_like(x, float("-inf")),), [("x", [4], "bf16", "data")],
             [torch.ones(4, dtype=torch.bfloat16)], "dense<0xFF80> : tensor<4xbf16>"),
            ("full_f32_nan", lambda x: (torch.full_like(x, float("nan")),), [("x", [4], "f32", "data")],
             [torch.ones(4, dtype=torch.float32)], "dense<0x7FC00000> : tensor<4xf32>"),
            ("full_f64_ninf", lambda x: (torch.full_like(x, float("-inf")),), [("x", [4], "f64", "data")],
             [torch.ones(4, dtype=torch.float64)], "dense<0xFFF0000000000000> : tensor<4xf64>"),
        ]
        for label, fn, specs, ex, expected in cases:
            with self.subTest(label):
                ir = fx.module(_Wrap(fn), specs, ex)
                self.assertIn(expected, ir)
                for bad in ("dense<nan>", "dense<-nan>", "dense<inf>", "dense<-inf>"):
                    self.assertNotIn(bad, ir)

    def test_cat_promotes_mixed_operand_dtypes(self):
        ir = fx.module(
            _Wrap(lambda a, b: (torch.cat([a, b], dim=0),)),
            [("a", [2], "f16", "data"), ("b", [2], "f32", "data")],
            [torch.ones(2, dtype=torch.float16), torch.ones(2, dtype=torch.float32)],
        )
        self.assertIn("stablehlo.convert %a : (tensor<2xf16>) -> tensor<2xf32>", ir)
        self.assertIn(": (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>", ir)

    def test_slice_normalizes_negative_and_oob_bounds(self):
        x = torch.arange(4.0)
        for label, fn, expected in [
            ("neg_end", lambda t: (t[:-1],), "start_indices = array<i64: 0>, limit_indices = array<i64: 3>"),
            ("neg_start", lambda t: (t[-2:],), "start_indices = array<i64: 2>, limit_indices = array<i64: 4>"),
            ("oob_start", lambda t: (t[10:20],), "start_indices = array<i64: 4>, limit_indices = array<i64: 4>"),
        ]:
            with self.subTest(label):
                ir = fx.module(_Wrap(fn), [("x", [4], "f32", "data")], [x])
                self.assertIn(expected, ir)
                self.assertNotIn("tensor<-", ir)

    def test_repeated_outputs_and_retained_transpose_fanout(self):
        ir = fx.module(
            _Wrap(lambda x, w: (x @ w.t(), w.t(), x)),
            [("x", [2, 3], "f32", "data"), ("w", [4, 3], "f32", "weight")],
            [torch.ones(2, 3), torch.ones(4, 3)],
        )
        self.assertIn("stablehlo.transpose %w, dims = [1, 0]", ir)
        self.assertIn("-> (tensor<2x4xf32>, tensor<3x4xf32>, tensor<2x3xf32>)", ir)


if __name__ == "__main__":
    unittest.main()
