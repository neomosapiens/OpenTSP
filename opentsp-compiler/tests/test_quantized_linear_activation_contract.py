"""Contract regression tests for tspc.ops.quantized_linear{,_dynamic,_groupwise}."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch.export import Dim, export

from tspc import fx, ops


class TestQuantizedLinearActivationContract(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(1, 4, dtype=torch.float32)
        self.w = torch.ones(2, 4, dtype=torch.int8)
        self.ws = torch.ones(1, 2, dtype=torch.float32)

    def test_invalid_activation_scale_pairs_rejected(self):
        bad_pairs = [
            ("zero_inf", [0.0, float("inf")]),
            ("neg_zero_ninf", [-0.0, float("-inf")]),
            ("neg_scale", [-1.0, -1.0]),
            ("nan_pair", [float("nan"), float("nan")]),
            ("inf_zero", [float("inf"), 0.0]),
            ("subnormal_overflow_rec", [1e-40, float("inf")]),
            ("mismatch_rec", [2.0, 999.0]),
            ("near_mismatch_rec", [3.0, float(np.float32(1.0) / np.float32(3.0)) + 1e-6]),
        ]
        for label, pair in bad_pairs:
            with self.subTest(label=label), self.assertRaises(ValueError):
                ops.quantized_linear(self.x, self.w, self.ws, torch.tensor(pair, dtype=torch.float32), 4)

    def test_nonfinite_inputs_and_weight_scales_rejected_and_finite_zero_neg_allowed(self):
        callers = (
            ("v1", lambda x, ws: ops.quantized_linear(x, self.w, ws, torch.tensor([1.0, 1.0]), 4)),
            ("v2", lambda x, ws: ops.quantized_linear_dynamic(x, self.w, ws, 4)),
            ("v3", lambda x, ws: ops.quantized_linear_groupwise(x, self.w, ws, 4)),
        )
        for name, fn in callers:
            for bad_x in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(op=name, bad_x=bad_x), self.assertRaises(ValueError):
                    fn(torch.tensor([[bad_x, 0.0, 0.0, 0.0]], dtype=torch.float32), self.ws)
            for bad_ws in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(op=name, bad_ws=bad_ws), self.assertRaises(ValueError):
                    fn(self.x, torch.tensor([[bad_ws, 1.0]], dtype=torch.float32))
            # Contract requires weight scales to be finite (not strictly positive).
            y_zero = fn(self.x, torch.tensor([[0.0, 1.0]], dtype=torch.float32))
            y_neg = fn(self.x, torch.tensor([[-0.5, 1.0]], dtype=torch.float32))
            self.assertEqual(y_zero[0, 0].item(), 0.0)
            self.assertLess(y_neg[0, 0].item(), 0.0)

    def test_rank0_zero_extents_and_bad_group_rejected(self):
        act = torch.tensor([1.0, 1.0], dtype=torch.float32)
        with self.assertRaises(ValueError):
            ops.quantized_linear(torch.tensor(1.0, dtype=torch.float32), self.w, self.ws, act, 4)
        with self.assertRaises(ValueError):
            ops.quantized_linear(torch.empty(0, 4, dtype=torch.float32), self.w, self.ws, act, 4)
        with self.assertRaises(ValueError):
            ops.quantized_linear(self.x, torch.empty(0, 4, dtype=torch.int8), torch.empty(1, 0, dtype=torch.float32), act, 4)
        with self.assertRaises(ValueError):
            ops.quantized_linear(torch.empty(1, 0, dtype=torch.float32), torch.empty(2, 0, dtype=torch.int8), torch.empty(0, 2, dtype=torch.float32), act, 4)
        with self.assertRaises(ValueError):
            ops.quantized_linear(self.x, self.w, self.ws, act, 0)

    def test_modular_i32_wrap_ranks_partial_k_and_exact_oracle(self):
        # Modular 2^32 signed I32 accumulator wrap check.
        K = 132097
        x = torch.full((1, K), 127.0, dtype=torch.float32)
        w = torch.full((1, K), -128, dtype=torch.int8)
        ws = torch.ones((1, 1), dtype=torch.float32)
        act = torch.tensor([1.0, 1.0], dtype=torch.float32)
        got = ops.quantized_linear(x, w, ws, act, K)
        raw_mod32 = (127 * (-128) * K) & 0xFFFFFFFF
        want_i32 = np.int32(raw_mod32 if raw_mod32 < 0x80000000 else raw_mod32 - 0x100000000)
        self.assertEqual(got.numpy().tobytes(), np.array([[np.float32(want_i32)]], dtype=np.float32).tobytes())

        # Exact matches across ranks 1..4 with partial K (7 % 3 == 1).
        rng = np.random.default_rng(3301)
        scale = np.float32(0.3)
        rec = np.float32(1.0) / scale
        for shp in ((7,), (2, 7), (2, 3, 7), (1, 2, 3, 7)):
            xa = (rng.integers(-50, 50, shp) / 10).astype(np.float32)
            wa = rng.integers(-128, 128, (5, 7), dtype=np.int8)
            wsa = (rng.integers(1, 5, (3, 5)) / 16).astype(np.float32)
            q = np.clip(np.rint(xa * rec), -127, 127).astype(np.int64)
            want = np.zeros((*shp[:-1], 5), dtype=np.float32)
            for g, start in enumerate(range(0, 7, 3)):
                dot = (q[..., start:start+3] @ wa[:, start:start+3].astype(np.int64).T).astype(np.int32)
                want = want + (dot.astype(np.float32) * wsa[g]) * scale
            got = ops.quantized_linear(
                torch.from_numpy(xa), torch.from_numpy(wa), torch.from_numpy(wsa),
                torch.tensor([scale, rec], dtype=torch.float32), 3,
            )
            self.assertEqual(got.numpy().tobytes(), want.tobytes())

        # Zero input starts at +0.0.
        y0 = ops.quantized_linear(torch.zeros(1, 4), self.w, self.ws, act, 4)
        self.assertEqual(y0.numpy().tobytes()[:4].hex(), "00000000")

    def test_torch_export_preserves_zero_dummy_args_and_dynamic_shapes(self):
        class StaticMod(torch.nn.Module):
            def forward(self, x, w, ws, act):
                return ops.quantized_linear(x, w, ws, act, 4)

        class DynMod(torch.nn.Module):
            def forward(self, x, w, ws):
                return ops.quantized_linear_dynamic(x, w, ws, 4)

        specs_s = [("x", [2, 4], "f32", "runtime"), ("w", [2, 4], "i8", "weight"), ("ws", [1, 2], "f32", "weight"), ("act", [2], "f32", "weight")]
        specs_d = specs_s[:3]
        ep_s = export(StaticMod(), tuple(fx.dummy_args(specs_s)), strict=False)
        ep_d = export(DynMod(), tuple(fx.dummy_args(specs_d)), strict=False)
        self.assertTrue(len(list(ep_s.graph.nodes)) > 0)
        self.assertTrue(len(list(ep_d.graph.nodes)) > 0)

        B = Dim("B", min=1, max=8)
        ep_sym = export(
            StaticMod(),
            (torch.ones(2, 4), self.w, self.ws, torch.tensor([1.0, 1.0])),
            dynamic_shapes={"x": {0: B}, "w": None, "ws": None, "act": None},
            strict=False,
        )
        self.assertTrue(len(list(ep_sym.graph.nodes)) > 0)

        # Fake impl still rejects malformed static shapes at export time.
        with self.assertRaises(Exception):
            export(StaticMod(), (torch.ones(2, 4), self.w, torch.ones(2, 2), torch.tensor([1.0, 1.0])), strict=False)


if __name__ == "__main__":
    unittest.main()
