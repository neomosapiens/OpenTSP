"""Regression tests for PyTorch +0.0 sum/mean identity (tspc/docs/numerics/README.md:265-266) and empty mean NaNs."""
from __future__ import annotations

import unittest

import torch

from tspc import fx


class Mod(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class TestFxSumMeanZeroAndEmptyNaN(unittest.TestCase):
    def test_rank0_float_sum_and_mean_start_from_pos_zero(self):
        cases = [
            ("f32_sum0", lambda x: x.sum(0), "f32", torch.float32, "f32"),
            ("f32_summ1", lambda x: x.sum(-1), "f32", torch.float32, "f32"),
            ("f32_mean_def", lambda x: x.mean(), "f32", torch.float32, "f32"),
            ("f32_mean0", lambda x: x.mean(0), "f32", torch.float32, "f32"),
            ("f64_sum0_cast_f16", lambda x: x.sum(0, dtype=torch.float16), "f64", torch.float64, "f16"),
            ("f32_mean_cast_bf16", lambda x: x.mean(dtype=torch.bfloat16), "f32", torch.float32, "bf16"),
        ]
        for name, fn, in_dt, t_dt, out_dt in cases:
            with self.subTest(case=name):
                ir = fx.module(Mod(fn), [("x", [], in_dt, "runtime")], [torch.tensor(-0.0, dtype=t_dt)])
                self.assertIn(f"dense<0.000000000e+00> : tensor<{out_dt}>", ir)
                self.assertIn("stablehlo.add %v", ir)
                self.assertNotIn("dense<-0.0", ir)
                self.assertIn(f"-> (tensor<{out_dt}>)", ir)

    def test_rank0_amax_amin_and_int_sum_do_not_add_pos_zero(self):
        for name, fn, dt, val in (
            ("amax0", lambda x: x.amax(0), "f32", torch.tensor(-0.0, dtype=torch.float32)),
            ("amin0", lambda x: x.amin(0), "f32", torch.tensor(-0.0, dtype=torch.float32)),
            ("int_sum0", lambda x: x.sum(0), "i64", torch.tensor(-3, dtype=torch.int64)),
        ):
            with self.subTest(case=name):
                ir = fx.module(Mod(fn), [("x", [], dt, "runtime")], [val])
                self.assertNotIn("stablehlo.add", ir)

    def test_empty_mean_matches_expected_bits_without_dead_reduces(self):
        cases = [
            ("f16_r0", lambda x: x.mean(), [0], "f16", torch.float16, "dense<0xFE00> : tensor<f16>"),
            ("f16_r1", lambda x: x.mean(-1), [2, 0], "f16", torch.float16, "dense<0xFE00> : tensor<2xf16>"),
            ("f16_keep", lambda x: x.mean(-1, keepdim=True), [2, 0], "f16", torch.float16, "dense<0xFE00> : tensor<2x1xf16>"),
            ("bf16_r0", lambda x: x.mean(), [0], "bf16", torch.bfloat16, "dense<0x7FC0> : tensor<bf16>"),
            ("bf16_2d01", lambda x: x.mean((0, 1)), [2, 0], "bf16", torch.bfloat16, "dense<0x7FC0> : tensor<bf16>"),
            ("bf16_r1", lambda x: x.mean(-1), [2, 0], "bf16", torch.bfloat16, "dense<0xFFFF> : tensor<2xbf16>"),
            ("bf16_keep", lambda x: x.mean(-1, keepdim=True), [2, 0], "bf16", torch.bfloat16, "dense<0xFFFF> : tensor<2x1xbf16>"),
            ("bf16_cast_r0", lambda x: x.mean(dtype=torch.bfloat16), [0], "f32", torch.float32, "dense<0x7FC0> : tensor<bf16>"),
            ("bf16_cast_r1", lambda x: x.mean(-1, dtype=torch.bfloat16), [2, 0], "f32", torch.float32, "dense<0xFFFF> : tensor<2xbf16>"),
            ("f32_r0", lambda x: x.mean(), [0], "f32", torch.float32, "dense<0xFFC00000> : tensor<f32>"),
            ("f32_r1", lambda x: x.mean(-1), [2, 0], "f32", torch.float32, "dense<0xFFC00000> : tensor<2xf32>"),
            ("f64_r0", lambda x: x.mean(), [0], "f64", torch.float64, "dense<0xFFF8000000000000> : tensor<f64>"),
            ("f64_r1", lambda x: x.mean(-1), [2, 0], "f64", torch.float64, "dense<0xFFF8000000000000> : tensor<2xf64>"),
        ]
        for name, fn, sh, in_dt, t_dt, want in cases:
            with self.subTest(case=name):
                ir = fx.module(Mod(fn), [("x", sh, in_dt, "runtime")], [torch.empty(sh, dtype=t_dt)])
                self.assertIn(want, ir)
                self.assertNotIn("stablehlo.reduce(", ir)

    def test_empty_mean_with_zero_output_extent_uses_scalar_broadcast(self):
        for tag, t_dt, lit in (
            ("f16", torch.float16, "0xFE00"),
            ("bf16", torch.bfloat16, "0xFFFF"),
            ("f32", torch.float32, "0xFFC00000"),
            ("f64", torch.float64, "0xFFF8000000000000"),
        ):
            with self.subTest(dtype=tag):
                ir = fx.module(Mod(lambda x: x.mean(-1)), [("x", [0, 0], tag, "runtime")], [torch.empty((0, 0), dtype=t_dt)])
                self.assertIn(f"dense<{lit}> : tensor<{tag}>", ir)
                self.assertIn("stablehlo.broadcast_in_dim", ir)
                self.assertIn(f"-> tensor<0x{tag}>", ir)
                self.assertNotIn(f": tensor<0x{tag}>\n", ir.split("broadcast_in_dim")[0])
                self.assertNotIn("stablehlo.reduce(", ir)

    def test_inline_aggregate_sum_plus_empty_mean(self):
        ir = fx.module(
            Mod(lambda x, y: x.sum(0) + y.mean(-1)),
            [("x", [], "f32", "runtime"), ("y", [2, 0], "f32", "runtime")],
            [torch.tensor(-0.0, dtype=torch.float32), torch.empty((2, 0), dtype=torch.float32)],
        )
        self.assertIn("dense<0.000000000e+00> : tensor<f32>", ir)
        self.assertIn("dense<0xFFC00000> : tensor<2xf32>", ir)
        self.assertNotIn("stablehlo.reduce(", ir)
        self.assertIn("-> (tensor<2xf32>)", ir)


if __name__ == "__main__":
    unittest.main()
