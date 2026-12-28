"""Durable selection-bit tests: verify unambiguous PyTorch 2.13.0 CPU rules end-to-end via
compile_export + real ISS (mini/ref, opt0/opt1, raw IEEE .tobytes()), OpenTSP's deterministic
-0.0 < +0.0 truth table, BF16 NaN payload/quieting & signbit consumers, and Torch empty mean
negative quiet-NaN sign (f16/f32/f64 exact bits, bf16 classified separately). Conflicting
PyTorch CPU AVX-512 lane/stride/size-dependent zero-tie rules remain documented separately."""
import tempfile
import unittest

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as F

from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_export

NAN = float("nan")
INF = float("inf")


def _npy(z):
    z = z.detach().contiguous()
    if z.dtype == torch.bfloat16:
        return z.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return z.numpy()


class _Step(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class TestTorchSelectionBits(unittest.TestCase):
    def _run_bits(self, fn, args, profile, optimize=False):
        raw_want = fn(*args)
        want = [_npy(z) for z in (raw_want if isinstance(raw_want, tuple) else (raw_want,))]
        prog = torch.export.export(_Step(fn), args)
        with tempfile.TemporaryDirectory() as td:
            cfg = DeploymentConfig(profile=profile, optimize=optimize)
            with load(compile_export(prog, work_dir=td, config=cfg)) as run:
                feed = {n: _npy(a) for n, a in zip(prog.graph_signature.user_inputs, args)}
                got = [np.asarray(y) for y in run.invoke(feed).outputs.values()]
        self.assertEqual(len(got), len(want))
        for idx, (g, w) in enumerate(zip(got, want, strict=True)):
            self.assertEqual(g.shape, w.shape, f"out[{idx}] shape")
            self.assertEqual(g.dtype, w.dtype, f"out[{idx}] dtype")
            self.assertEqual(g.tobytes(), w.tobytes(), f"out[{idx}] raw bytes mismatch")

    def test_clamp_scalar_preserves_signed_zero_all_9_widths_and_profiles(self):
        """Unambiguous rule: clamp.Scalar / hardtanh / relu / relu6 preserve x's zero sign across
        all 9 widths (1, 2, 7, 16, 31, 32, 33, 40, 64), f16/f32/f64, mini/ref, and opt0/opt1."""
        all_widths = (1, 2, 7, 16, 31, 32, 33, 40, 64)
        for dt in (torch.float16, torch.float32, torch.float64):
            for w in all_widths:
                edge = torch.tensor([-0., 0., NAN, -1., 2., 0.5, -7., INF] * ((w + 7) // 8), dtype=dt)[:w]
                opts = (False, True) if w in (1, 32, 40) else (False,)
                for profile in ("mini", "ref"):
                    for opt in opts:
                        with self.subTest(dtype=str(dt), width=w, profile=profile, opt=opt):
                            self._run_bits(
                                lambda x: (x.clamp(0., 1.), x.clamp(-0., 1.), x.clamp(-1., -0.),
                                           x.clamp_min(0.), x.clamp_max(-0.),
                                           x.clamp(NAN, 1.), x.clamp(0., NAN), x.clamp(2., 1.),
                                           torch.relu(x), F.relu6(x), F.hardtanh(x, -0., 0.)),
                                (edge,), profile, optimize=opt)

    def test_fmax_fmin_nan_inf_propagation(self):
        """Unambiguous rule: fmax/fmin ignore NaN on either side and propagate +/-inf accurately."""
        for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            rhs = torch.tensor([NAN, 0., -0., 1., NAN, -INF, INF, 0.], dtype=dt)
            x = torch.tensor([0., NAN, -0., NAN, NAN, NAN, -INF, INF], dtype=dt)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(dtype=str(dt), profile=profile, opt=opt):
                        self._run_bits(
                            lambda inp, r=rhs: (torch.fmax(inp, r), torch.fmin(inp, r)),
                            (x,), profile, optimize=opt)

    def test_amax_amin_nan_inf_and_non_leading_dim(self):
        """Unambiguous rule: amax/amin propagate NaN from any position and handle +/-inf and dim=0/-1."""
        for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            x = torch.tensor([[NAN, 0., 1.], [0., NAN, -1.], [-INF, 0., INF]], dtype=dt)
            for profile in ("mini", "ref"):
                for opt in (False, True):
                    with self.subTest(dtype=str(dt), profile=profile, opt=opt):
                        self._run_bits(
                            lambda inp: (torch.amax(inp, dim=-1), torch.amin(inp, dim=-1),
                                         torch.amax(inp, dim=0), torch.amin(inp, dim=0)),
                            (x,), profile, optimize=opt)

    def test_bf16_clamp_zero_signs_exact_nan_and_signbit_consumers(self):
        """BF16 packed qNaN/sNaN/custom payloads & signbit consumers: strict len/shape/dtype/zip,
        exact raw uint16 bits on all non-NaN lanes, NaN mask & signbit exactness across opt0/opt1."""
        nan_u16 = np.array([0x7FC0, 0xFFC0, 0x7FC3, 0xFFC3, 0x7F81, 0xFF81, 0x0000, 0x8000], dtype=np.uint16)
        edge = torch.from_numpy(np.tile(nan_u16, 5)).view(torch.bfloat16)
        fn = lambda x: (x.clamp(0., 1.), x.clamp(-0., 1.), x.clamp(-1., -0.),
                        x.clamp_min(0.), x.clamp_max(-0.), F.hardtanh(x, -0., 0.),
                        torch.signbit(x), x.clamp(0., 1.).view(torch.int16))
        want = [_npy(z) for z in fn(edge)]
        prog = torch.export.export(_Step(fn), (edge,))
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    cfg = DeploymentConfig(profile=profile, optimize=opt)
                    with load(compile_export(prog, work_dir=td, config=cfg)) as run:
                        got = [np.asarray(y) for y in run.invoke(
                            {prog.graph_signature.user_inputs[0]: _npy(edge)}).outputs.values()]
                    self.assertEqual(len(got), len(want))
                    for idx, (g, w) in enumerate(zip(got, want, strict=True)):
                        self.assertEqual(g.shape, w.shape, f"out[{idx}] shape")
                        self.assertEqual(g.dtype, w.dtype, f"out[{idx}] dtype")
                        if idx == 6:
                            # torch.signbit matches exactly on all 40 BF16 lanes (incl. -NaN/-0.0).
                            self.assertEqual(g.tobytes(), w.tobytes(), "bf16 signbit raw bytes")
                            continue
                        if idx == 7:
                            # view(int16) of clamp preserves raw scalar bits (PyTorch AVX-512 lanes 0..31 write 0xFFFF).
                            gu, wu = g.view(np.uint16), w.view(np.uint16)
                            np.testing.assert_array_equal(gu[32:], wu[32:], "view(int16) scalar tail raw bits")
                            np.testing.assert_array_equal(gu[:32], np.tile(nan_u16, 4), "view(int16) preserves input NaN bits")
                            continue
                        gu, wu = g.view(np.uint16), w.view(np.uint16)
                        g_nan = ((gu & 0x7F80) == 0x7F80) & ((gu & 0x007F) != 0)
                        w_nan = ((wu & 0x7F80) == 0x7F80) & ((wu & 0x007F) != 0)
                        np.testing.assert_array_equal(g_nan, w_nan, f"out[{idx}] NaN mask")
                        np.testing.assert_array_equal(gu[~w_nan], wu[~w_nan], f"out[{idx}] non-NaN raw uint16")
                        # OpenTSP preserves input NaN bits across all lanes (matching PyTorch scalar tail).
                        np.testing.assert_array_equal(gu[g_nan], np.tile(nan_u16, 5)[g_nan], f"out[{idx}] preserved NaN bits")

    def test_opentps_symmetric_zero_tie_truth_table(self):
        """Durable control pinning OpenTSP's documented symmetric -0.0 < +0.0 policy (tspc/docs/numerics/README.md:262-272),
        independent of PyTorch CPU AVX-512's lane/stride/size-dependent zero-tie rules."""
        a0 = torch.tensor([-0.0, -0.0, +0.0, +0.0], dtype=torch.float32)
        b0 = torch.tensor([-0.0, +0.0, -0.0, +0.0], dtype=torch.float32)
        red = torch.tensor([[-0.0, +0.0], [+0.0, -0.0]], dtype=torch.float32)
        expected = {
            "maximum": "-+++",
            "minimum": "---+",
            "fmax": "-+++",
            "fmin": "---+",
            "clamp_min_t": "-+++",
            "clamp_max_t": "---+",
            "amax": "++",
            "amin": "-+",
        }
        fn = lambda a, b, r: (
            torch.maximum(a, b), torch.minimum(a, b),
            torch.fmax(a, b), torch.fmin(a, b),
            torch.clamp_min(a, b), torch.clamp_max(a, b),
            torch.amax(r, dim=-1), torch.amin(r, dim=-1),
        )
        prog = torch.export.export(_Step(fn), (a0, b0, red))
        for profile in ("mini", "ref"):
            for opt in (False, True):
                with self.subTest(profile=profile, opt=opt), tempfile.TemporaryDirectory() as td:
                    cfg = DeploymentConfig(profile=profile, optimize=opt)
                    with load(compile_export(prog, work_dir=td, config=cfg)) as run:
                        names = prog.graph_signature.user_inputs
                        got = [np.asarray(y) for y in run.invoke(
                            {names[0]: _npy(a0), names[1]: _npy(b0), names[2]: _npy(red)}).outputs.values()]
                    self.assertEqual(len(got), len(expected))
                    for (k, want_signs), arr in zip(expected.items(), got, strict=True):
                        signs = "".join("-" if (u & 0x80000000) else "+" for u in arr.view(np.uint32).tolist())
                        self.assertEqual(signs, want_signs, f"{k} zero signs")

    def test_torch_empty_mean_negative_qnan(self):
        """Torch-only empty mean emits exact PyTorch 2.13 CPU NaN bits: f16 00fe, f32 0000c0ff,
        f64 000000000000f8ff, bf16 ffff (rank>=1) and c07f (0-D scalar)."""
        exact = [
            (torch.float16, bytes.fromhex("00fe00fe")),
            (torch.float32, bytes.fromhex("0000c0ff0000c0ff")),
            (torch.float64, bytes.fromhex("000000000000f8ff000000000000f8ff")),
        ]
        for dt, exp_bytes in exact:
            for axis in (0, -1):
                for kd in (False, True):
                    shp = (0, 2) if axis == 0 else (2, 0)
                    ex = torch.empty(shp, dtype=dt)
                    with self.subTest(dtype=str(dt), axis=axis, keepdim=kd):
                        fn = lambda a, ax=axis, k=kd: torch.mean(a, dim=ax, keepdim=k)
                        prog = torch.export.export(_Step(fn), (ex,))
                        with tempfile.TemporaryDirectory() as td:
                            with load(compile_export(prog, work_dir=td, config=DeploymentConfig(profile="ref"))) as run:
                                got = np.asarray(next(iter(run.invoke(
                                    {prog.graph_signature.user_inputs[0]: _npy(ex)}).outputs.values())))
                        self.assertEqual(got.tobytes(), exp_bytes)
        # BF16 empty mean: PyTorch 2.13 CPU emits 0xFFFF for rank>=1 (incl. w=1, signbit=True, view(i16)=-1)
        # and 0x7FC0 for 0-D scalar output (signbit=False, view(i16)=0x7FC0).
        for name, shp, ax, kd, exp_hex in [
            ("2x0_d1", (2, 0), -1, False, "ffffffff"),
            ("2x0_d1_kd", (2, 0), -1, True, "ffffffff"),
            ("1x0_d1", (1, 0), 1, False, "ffff"),
            ("0x2_d0", (0, 2), 0, False, "ffffffff"),
            ("3x0x2_d1", (3, 0, 2), 1, False, "ffffffffffffffffffffffff"),
            ("2x0_d01_0d", (2, 0), (0, 1), False, "c07f"),
            ("0d_1d", (0,), (0,), False, "c07f"),
        ]:
            ex_bf = torch.zeros(shp, dtype=torch.bfloat16)
            fn_bf = lambda a, axis=ax, k=kd: (
                torch.mean(a, dim=axis, keepdim=k),
                torch.signbit(torch.mean(a, dim=axis, keepdim=k)),
                torch.mean(a, dim=axis, keepdim=k).view(torch.int16),
            )
            want = [_npy(z) for z in fn_bf(ex_bf)]
            prog_bf = torch.export.export(_Step(fn_bf), (ex_bf,))
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                with load(compile_export(prog_bf, work_dir=td, config=DeploymentConfig(profile="ref"))) as run:
                    got = [np.asarray(y) for y in run.invoke(
                        {prog_bf.graph_signature.user_inputs[0]: _npy(ex_bf)}).outputs.values()]
                self.assertEqual(got[0].tobytes(), bytes.fromhex(exp_hex), f"{name} bf16 bytes")
                self.assertEqual(got[1].tobytes(), want[1].tobytes(), f"{name} signbit")
                self.assertEqual(got[2].tobytes(), want[2].tobytes(), f"{name} view(int16)")


if __name__ == "__main__":
    unittest.main()
