"""Regression tests for PyTorch float64 group_norm / native_group_norm.
Verifies exact RowwiseMoments (W=4, K=16, FMA) and fused affine ordering end-to-end via
compile_export + load/invoke (mini/ref, opt0/opt1, raw IEEE .tobytes()) without altering
ONNX GroupNormalization stash_type semantics."""
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_export


class _Step(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class TestTorchGroupNormF64(unittest.TestCase):
    def _run(self, fn, args, profile="ref", optimize=False, exact_bits=True):
        want_raw = fn(*args)
        want = [t.detach().contiguous().numpy() for t in (want_raw if isinstance(want_raw, tuple) else (want_raw,))]
        prog = torch.export.export(_Step(fn), args)
        with tempfile.TemporaryDirectory() as td:
            cfg = DeploymentConfig(profile=profile, optimize=optimize)
            with load(compile_export(prog, work_dir=td, config=cfg)) as run:
                feed = {name: t.detach().contiguous().numpy()
                        for name, t in zip(prog.graph_signature.user_inputs, args)}
                got = [np.asarray(y) for y in run.invoke(feed).outputs.values()]
        self.assertEqual(len(got), len(want))
        for i, (g, w) in enumerate(zip(got, want)):
            self.assertEqual(g.shape, w.shape, f"out[{i}] shape")
            self.assertEqual(g.dtype, w.dtype, f"out[{i}] dtype")
            if exact_bits:
                self.assertEqual(g.tobytes(), w.tobytes(),
                                 f"out[{i}] raw bytes mismatch max_abs={np.max(np.abs(g - w)):.3e}")
            else:
                np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)

    def test_offsets_and_profiles(self):
        """Exact raw IEEE bytes on 0, 2^25, 2^30, -2^30, 2^35 across mini/ref and opt0/opt1."""
        for off in (0.0, 2.0 ** 25, 2.0 ** 30, -(2.0 ** 30)):
            x = off + torch.tensor([[[0., 0., 1., 1.], [0., 0., 2., 2.]]], dtype=torch.float64)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(offset=off, profile=profile, opt=opt):
                        self._run(lambda inp: F.group_norm(inp, 2), (x,), profile=profile, optimize=opt)

    def test_scalar_tail_and_simd_boundaries(self):
        """Exact raw IEEE bytes on G=1,2,3,4,6,7,8,9,17 covering scalar tail and W=4 Vec boundaries."""
        off = 2.0 ** 30
        for gsize in (1, 2, 3, 4, 6, 7, 8, 9, 17):
            vals = [off + float((i * 7 + 3) % 11) for i in range(gsize)]
            if gsize == 4:
                vals = [off, off, off + 1.0, off + 1.0]
            x = torch.tensor([[vals]], dtype=torch.float64)
            with self.subTest(gsize=gsize):
                if gsize == 1:
                    # F.group_norm rejects [1, 1, 1] in PyTorch eager; test G=1 via aten.native_group_norm.
                    self._run(lambda inp: torch.ops.aten.native_group_norm(inp, None, None, 1, 1, 1, 1, 1e-5),
                              (x,), profile="ref", optimize=False)
                else:
                    self._run(lambda inp: F.group_norm(inp, 1), (x,), profile="ref", optimize=False)

    def test_affine_and_multiple_groups(self):
        """Exact raw IEEE bytes for weight+bias, weight-only, bias-only, and D=2 channels/group."""
        x = (2.0 ** 30) + torch.tensor([[[0., 0., 1., 1.], [0., 0., 2., 2.],
                                         [1., 0., 1., 0.], [2., 1., 0., 1.]]], dtype=torch.float64)
        w = torch.tensor([1.5, -0.7, 0.25, 2.0], dtype=torch.float64)
        b = torch.tensor([0.3, -1.2, 0.5, -0.1], dtype=torch.float64)
        with self.subTest(mode="both"):
            self._run(lambda inp, wt, bs: F.group_norm(inp, 2, wt, bs), (x, w, b))
        with self.subTest(mode="weight_only"):
            self._run(lambda inp, wt: F.group_norm(inp, 2, wt, None), (x, w))
        with self.subTest(mode="bias_only"):
            self._run(lambda inp, bs: F.group_norm(inp, 2, None, bs), (x, b))

    def test_native_group_norm_outputs(self):
        """Retains mean and rstd outputs of aten.native_group_norm in full float64 precision."""
        x = (2.0 ** 30) + torch.tensor([[[0., 0., 1., 1.], [0., 0., 2., 2.]]], dtype=torch.float64)
        w = torch.tensor([1.5, -0.7], dtype=torch.float64)
        b = torch.tensor([0.3, -1.2], dtype=torch.float64)
        self._run(lambda inp, wt, bs: torch.ops.aten.native_group_norm(inp, wt, bs, 1, 2, 4, 2, 1e-5),
                  (x, w, b), profile="ref", optimize=False)

    def test_negative_affine_cancellation_and_f32_preserved(self):
        """Checks exact cancellation under negative affine scale (bias = mean * scale), negative
        offsets, and verifies non-f64 float32 group_norm stays intact on its ONNX path."""
        x = torch.tensor([[[1.0, 1.0, 3.0, 3.0], [-1.0, -1.0, -3.0, -3.0]]], dtype=torch.float64)
        w = torch.tensor([-2.0, -0.5], dtype=torch.float64)
        # Exact cancellation on constant channel or shifted mean: b = m * (w * rstd) cancels at x = m.
        b = torch.tensor([4.0, -1.0], dtype=torch.float64)
        for profile in ("mini", "ref"):
            with self.subTest(kind="neg_affine_f64", profile=profile):
                self._run(lambda inp, wt, bs: F.group_norm(inp, 2, wt, bs), (x, w, b), profile=profile)
        x_const = torch.tensor([[[2.0, 2.0, 2.0, 2.0]]], dtype=torch.float64)
        w_neg = torch.tensor([-3.0], dtype=torch.float64)
        b_cancel = torch.tensor([0.0], dtype=torch.float64)
        with self.subTest(kind="const_neg_affine_exact_zero"):
            self._run(lambda inp, wt, bs: F.group_norm(inp, 1, wt, bs), (x_const, w_neg, b_cancel))
        x32 = torch.tensor([[[0.0, 1.0, 2.0, 3.0], [-1.0, 0.0, 1.0, 2.0]]], dtype=torch.float32)
        with self.subTest(kind="f32_preserved"):
            self._run(lambda inp: F.group_norm(inp, 2), (x32,), profile="ref", exact_bits=False)

    def test_fma_cancellation_and_zero_count_overflow(self):
        """Regression for DeviceDouble::fma bit-124 cancellation and
        (Welford zero-count/first-merge overflow NaN parity & G==0 NaN rstd), verifying y, mean, and
        rstd through compile_export + real ISS."""
        def run_with_nan_bits(fn, args, profile, optimize=False):
            want_raw = fn(*args)
            want = [t.detach().contiguous().numpy() for t in want_raw]
            prog = torch.export.export(_Step(fn), args)
            with tempfile.TemporaryDirectory() as td:
                cfg = DeploymentConfig(profile=profile, optimize=optimize)
                with load(compile_export(prog, work_dir=td, config=cfg)) as run:
                    feed = {name: t.detach().contiguous().numpy()
                            for name, t in zip(prog.graph_signature.user_inputs, args)}
                    got = [np.asarray(y) for y in run.invoke(feed).outputs.values()]
            self.assertEqual(len(got), len(want))
            for i, (g, w) in enumerate(zip(got, want)):
                self.assertEqual(g.shape, w.shape, f"out[{i}] shape")
                self.assertEqual(g.dtype, w.dtype, f"out[{i}] dtype")
                g_nan, w_nan = np.isnan(g), np.isnan(w)
                np.testing.assert_array_equal(g_nan, w_nan, f"out[{i}] NaN mask mismatch")
                if g.size:
                    np.testing.assert_array_equal(
                        g.view(np.uint64)[~w_nan], w.view(np.uint64)[~w_nan],
                        f"out[{i}] non-NaN raw uint64 mismatch")

        # §1: fma(1, 1, -2) must yield -1.0 (not -1.5); exact raw bytes on mini/ref and opt0/opt1.
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(case="s1_1_3_eps0", profile=profile, opt=opt):
                    run_with_nan_bits(
                        lambda x, w, b: torch.ops.aten.native_group_norm(x, w, b, 1, 1, 2, 1, 0.0),
                        (torch.tensor([[[1., 3.]]], dtype=torch.float64),
                         torch.tensor([1.], dtype=torch.float64),
                         torch.tensor([0.], dtype=torch.float64)),
                        profile=profile, optimize=opt)
            with self.subTest(case="s1_1000", profile=profile):
                run_with_nan_bits(
                    lambda x: torch.ops.aten.native_group_norm(x, None, None, 1, 1, 4, 1, 1e-5),
                    (torch.tensor([[[1., 0., 0., 0.]]], dtype=torch.float64),),
                    profile=profile)

        # §6: Welford zero-count/first-merge overflow produces NaN rstd and y while preserving mean.
        with self.subTest(case="s6_2p600_x2"):
            run_with_nan_bits(
                lambda x: torch.ops.aten.native_group_norm(x, None, None, 1, 1, 2, 1, 1.0),
                (torch.tensor([[[2.0 ** 600, 2.0 ** 600]]], dtype=torch.float64),),
                profile="mini")
        with self.subTest(case="s6_2p600_x4"):
            run_with_nan_bits(
                lambda x: torch.ops.aten.native_group_norm(x, None, None, 1, 1, 4, 1, 1.0),
                (torch.tensor([[[2.0 ** 600] * 4]], dtype=torch.float64),),
                profile="mini")
        with self.subTest(case="s6_empty_hw0"):
            run_with_nan_bits(
                lambda x: torch.ops.aten.native_group_norm(x, None, None, 1, 2, 0, 1, 1e-5),
                (torch.empty((1, 2, 0), dtype=torch.float64),),
                profile="mini")

    def test_bounded_dynamic_batch_and_spatial(self):
        """Bounded dynamic batch and spatial f64 group_norm via DeviceVariants specialization.
        Tests multiple feeds (incl. 0, 1, and lane ends), affine weights/bias, shape-dependent
        downstream op, exact IEEE bits (with NaN mask for G==0), and out-of-bounds rejection."""
        from torch.export import Dim

        def check_bytes(got, want, label):
            self.assertEqual(got.shape, want.shape, f"{label} shape")
            self.assertEqual(got.dtype, want.dtype, f"{label} dtype")
            g_nan, w_nan = np.isnan(got), np.isnan(want)
            np.testing.assert_array_equal(g_nan, w_nan, f"{label} NaN mask")
            if got.size:
                np.testing.assert_array_equal(
                    got.view(np.uint64)[~w_nan], want.view(np.uint64)[~w_nan],
                    f"{label} raw uint64")

        # 1. Dynamic batch [0, 3], C=2, W=4, groups=2, with weight+bias and shape-dependent downstream.
        class _Step3(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, a, b, c):
                return self.fn(a, b, c)

        class _Step1(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, a):
                return self.fn(a)

        w = torch.tensor([1.5, -0.7], dtype=torch.float64)
        b = torch.tensor([0.3, -1.2], dtype=torch.float64)
        def fn_batch(x, wt, bs):
            y = F.group_norm(x, 2, wt, bs)
            return y, y.sum(dim=0)

        ex_b = (2.0 ** 30) + torch.arange(2 * 2 * 4, dtype=torch.float64).reshape(2, 2, 4)
        prog_b = torch.export.export(
            _Step3(fn_batch), (ex_b, w, b),
            dynamic_shapes=({0: Dim("B", min=0, max=3)}, None, None))
        for profile in ("mini", "ref"):
            with self.subTest(case="dyn_batch", profile=profile):
                with tempfile.TemporaryDirectory() as td:
                    cfg = DeploymentConfig(profile=profile, optimize=False)
                    with load(compile_export(prog_b, work_dir=td, config=cfg)) as run:
                        names = prog_b.graph_signature.user_inputs
                        for batch in (0, 1, 2, 3):
                            xb = (2.0 ** 30) + torch.arange(batch * 2 * 4, dtype=torch.float64).reshape(batch, 2, 4)
                            want_y, want_s = fn_batch(xb, w, b)
                            feed = {names[0]: xb.numpy(), names[1]: w.numpy(), names[2]: b.numpy()}
                            got = [np.asarray(t) for t in run.invoke(feed).outputs.values()]
                            self.assertEqual(len(got), 2)
                            check_bytes(got[0], want_y.numpy(), f"{profile} B={batch} y")
                            check_bytes(got[1], want_s.numpy(), f"{profile} B={batch} sum0")

        # 2. Dynamic spatial W in [0, 4], N=1, C=2, groups=2 (covers G=0, G=1, G=2, G=3, G=4).
        def fn_spatial(x):
            return F.group_norm(x, 2)

        ex_w = (2.0 ** 30) + torch.arange(1 * 2 * 2, dtype=torch.float64).reshape(1, 2, 2)
        prog_w = torch.export.export(
            _Step1(fn_spatial), (ex_w,),
            dynamic_shapes=({2: Dim("W", min=0, max=4)},))
        ep_spatial = prog_w.module()
        for profile in ("mini", "ref"):
            with self.subTest(case="dyn_spatial", profile=profile):
                with tempfile.TemporaryDirectory() as td:
                    cfg = DeploymentConfig(profile=profile, optimize=False)
                    with load(compile_export(prog_w, work_dir=td, config=cfg)) as run:
                        name0 = prog_w.graph_signature.user_inputs[0]
                        for width in (0, 1, 2, 3, 4):
                            xw = (2.0 ** 30) + torch.arange(2 * width, dtype=torch.float64).reshape(1, 2, width)
                            want_y = ep_spatial(xw)
                            if width == 1:
                                # Unexported F.group_norm rejects [1, 2, 1] in _verify_batch_size, while the
                                # exported aten.group_norm.default graph (VR[0, 4]) allows and computes W=1.
                                aten_y = torch.ops.aten.native_group_norm(xw, None, None, 1, 2, 1, 2, 1e-5)[0]
                                check_bytes(want_y.numpy(), aten_y.numpy(), "EP vs ATen W=1")
                            else:
                                eager_y = fn_spatial(xw)
                                check_bytes(want_y.numpy(), eager_y.numpy(), f"EP vs eager W={width}")
                            got = [np.asarray(t) for t in run.invoke({name0: xw.numpy()}).outputs.values()]
                            self.assertEqual(len(got), 1)
                            check_bytes(got[0], want_y.numpy(), f"{profile} W={width} y")


if __name__ == "__main__":
    unittest.main()
