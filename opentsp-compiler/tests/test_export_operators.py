"""Exported PyTorch operators that have no device form of their own, against PyTorch, run on the ISS."""

import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_export

R = torch.Generator().manual_seed(1)


def f(*shape):
    return torch.randn(*shape, generator=R)


def n(low, high, *shape, dtype=torch.int64):
    return torch.randint(low, high, shape, generator=R, dtype=dtype)


A, B, SQ, CUBE, V = f(3, 4), f(3, 4), f(4, 4), f(2, 3, 4), f(4)
I, BYTE, AT = n(-5, 6, 3, 4), n(0, 250, 3, 4, dtype=torch.uint8), n(0, 3, 3, 4)
INT8, IMAGE, VOLUME = n(-100, 100, 3, 4, dtype=torch.int8), f(1, 2, 5, 7), f(1, 2, 3, 5, 4)
S = torch.tensor([0., -0., 1., -1., .1, -.3, 1e30, 1e-30, -2.5, float("inf"), -float("inf"), float("nan")])
PAIR = (S[:, None].clone(), S)

ELEMENTS = {
    **{name: (getattr(torch, name), S) for name in ("log1p", "expm1", "sign", "sgn", "trunc", "erfinv", "signbit", "atan")},
    **{name: (getattr(torch, name), *PAIR) for name in ("atan2", "hypot", "copysign", "fmod", "logaddexp")},
    # C leaves the sign of fmax(0.0, -0.0) open, so these two take no zeros.
    **{name: (getattr(torch, name), S[2:, None].clone(), S[2:].clone()) for name in ("fmax", "fmin")},
    **{name: (getattr(torch, name), A.tanh()) for name in ("tan", "asin", "acos", "sinh", "cosh", "asinh", "atanh", "exp2")},
    "logarithms": (lambda a: (a.abs().log2(), a.abs().log10(), (a.abs() + 1).acosh()), A),
    "sign_half": (lambda a, b: (a.half().signbit(), torch.copysign(a.half(), b.half())), *PAIR),
    "fmax_bool": (lambda a, b: (torch.fmax(a, b), torch.fmin(a, b)), torch.tensor([[True], [False]]), torch.tensor([True, False])),
    "alpha_int64": (lambda a: (torch.add(a, a, alpha=2**60 + 1), torch.sub(a, a, alpha=2**60 + 1)), I),
    "alpha_zero": (lambda a: (torch.add(a, a, alpha=0), torch.sub(a, a, alpha=0)), S),
    "sign_int": (torch.sign, I),
    "fmod_int": (lambda a: torch.fmod(a, 3), I),
    "log1p_half": (lambda a: a.abs().half().log1p(), A),
    "expm1_double": (lambda a: a.double().expm1(), A),
    "elu": (F.elu, S),
    "selu": (F.selu, A),
    "celu": (lambda a: F.celu(a, .5), A),
    "leaky_relu": (lambda a: F.leaky_relu(a, .2), S),
    "hardtanh": (lambda a: F.hardtanh(a, -.5, .7), S),
    "softplus": (F.softplus, S),
    "mish": (F.mish, A),
    "clamp_tensor": (lambda a, b: (torch.clamp(a, b, b + .5), a.clamp_min(b)), A, B),
    "shift_left": (lambda a: (a << 2, a << 70), I),
    "shift_right": (lambda a, k: a >> k, INT8, torch.tensor([0, 3, 7, 2], dtype=torch.int8)),
    "shift_byte": (lambda a: (a >> 3, a << 5), BYTE),
}
SLICES = {
    "addmv": (lambda a, b: torch.addmv(b, a, b, beta=.2, alpha=3), SQ, V),
    "addbmm": (lambda a, b, c: torch.addbmm(a, b, c, beta=.5, alpha=2), f(3, 3), f(2, 3, 4), f(2, 4, 3)),
    **{f"norm_{p}": (lambda a, p=p: torch.linalg.vector_norm(a, ord=p, dim=0), A) for p in (0, 1, 2, 3, float("inf"))},
    "cdist": (lambda a, b: (torch.cdist(a, b), torch.cdist(a, b, p=1)), A, B),
    "bilinear": (lambda a, b, w: F.bilinear(a, b, w), A, B, f(2, 4, 4)),
    "max_dim": (lambda a: a.max(1), I),
    "aminmax": (lambda a: torch.aminmax(a, dim=1), A),
    "sort": (lambda a: a.sort(1, descending=True), A),
    "cummax": (lambda a: a.cummax(0), S),
    "cummin": (lambda a: a.cummin(1), I),
    "logcumsumexp": (lambda a: a[:9].logcumsumexp(0), S),
    "median": (lambda a, b: (a.median(1)[0], a.median(), b.median(0)[0]), A, S),
    "kthvalue": (lambda a: a.kthvalue(2, 1), A),
    **{f"scatter_reduce_{mode}_{own}": (lambda a, k, b, mode=mode, own=own: a.scatter_reduce(0, k, b, mode, include_self=own), A, AT, B)
       for mode in ("sum", "prod", "mean", "amax", "amin") for own in (False, True)},
    "scatter_mean_int": (lambda a, k: a.scatter_reduce(0, k, a * 3, "mean", include_self=False), I, AT),
    "unfold": (lambda a: a.unfold(0, 2, 1).unfold(1, 2, 2), A),
    "diagonal": (lambda a, b: (a.diagonal(1), b.diagonal(-1, 0, 2), a.trace(), a.diagonal(9)), SQ, CUBE),
    "diagonal_scatter": (lambda a, b: torch.diagonal_scatter(a, b), SQ, V),
    "roll": (lambda a: (a.roll((1, -2), (0, 1)), a.roll(3)), A),
    "triangle": (lambda a: a[tuple(torch.triu_indices(4, 4, 1))] + torch.tril_indices(4, 4, -2)[1].sum(), SQ),
    "eye": (lambda a: torch.eye(4) * a, SQ),
    "one_hot": (lambda a: F.one_hot(a.abs(), 6), I),
    "bucketize": (lambda a, b: (torch.bucketize(a, b), torch.bucketize(a, b, right=True)), S, torch.tensor([-1., 0., 1.])),
    "searchsorted": (lambda a, b: torch.searchsorted(a.sort(1)[0], b, right=True, out_int32=True), A, B),
    "histc": (lambda a: (torch.histc(a, 4, -1, 1), torch.histc(a, 5)), A),
    "bool_sum": (lambda a: (a > 0) + (a < 1), A),
}


def update_in_place(a):
    b = a.clone()
    b[1:, ::2] += 2
    b[0] = b[1] * 3
    b.view(4, 3)[0, 0] = 9
    return b


def heads(x):
    q = x.view(1, 4, 2, 3).transpose(1, 2)
    return F.scaled_dot_product_attention(q, q, q, is_causal=True).transpose(1, 2).contiguous().view(1, 4, 6)


WINDOWS = {
    "batch_norm": (lambda a: F.batch_norm(a, torch.zeros(4), torch.ones(4) * 2, training=False), A),
    "batch_norm_training": (lambda a: F.batch_norm(a, None, None, training=True), f(3, 2, 4)),
    "instance_norm": (F.instance_norm, f(2, 4, 5)),
    "normalize": (lambda a, b: (F.normalize(a, dim=0), F.cosine_similarity(a, b)), A, B),
    "avg_pool_divisor": (lambda a: (F.avg_pool2d(a, 2, divisor_override=3),
                                    F.avg_pool2d(a, 3, 2, 1, ceil_mode=True, divisor_override=5)), f(1, 2, 6, 6)),
    "avg_pool3d": (lambda a: (F.avg_pool3d(a, 2, 1), F.adaptive_avg_pool3d(a, (2, 1, 3))), VOLUME),
    "max_pool3d": (lambda a: F.max_pool3d(a, 2, 2, return_indices=True), f(1, 2, 4, 4, 4)),
    "adaptive_max_pool": (lambda a: F.adaptive_max_pool2d(a, (3, 2), return_indices=True), IMAGE),
    "adaptive_max_pool3d": (lambda a: F.adaptive_max_pool3d(a, 2), VOLUME),
    "pad_circular": (lambda a: F.pad(a[None], (1, 2), mode="circular"), A),
    "nearest": (lambda a: F.interpolate(a, scale_factor=1.7), IMAGE),
    "bilinear_resize": (lambda a: (F.interpolate(a, (7, 3), mode="bilinear"),
                                   F.interpolate(a, (7, 3), mode="bilinear", align_corners=True)), IMAGE),
    "grid_sample": (lambda a, g: F.grid_sample(a, g, align_corners=False), IMAGE, f(1, 3, 3, 2)),
    "update_in_place": (update_in_place, A),
    "view_after_attention": (heads, f(1, 4, 6)),
}


class Step(torch.nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, *args):
        return self.body(*args)


class ExportedOperators(unittest.TestCase):
    def run_case(self, body, args, zeros=True, profile="mini", **options):
        want = body(*(a.clone() for a in args))
        want = list(want) if isinstance(want, (tuple, list)) else [want]
        program = torch.export.export(Step(body), tuple(args))
        feeds = {k: a.numpy() for k, a in zip(program.graph_signature.user_inputs, args)}
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_export(program, work_dir=folder, config=DeploymentConfig(profile=profile), **options)) as loaded:
                got = list(loaded.invoke(feeds).outputs.values())
        self.assertEqual(len(got), len(want))
        for x, y in zip(got, (w.numpy() for w in want)):
            self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape))
            if y.dtype.kind != "f":
                np.testing.assert_array_equal(x, y)
                continue
            np.testing.assert_allclose(x, y, rtol=1e-3 if y.dtype == np.float16 else 1e-5, atol=3e-6)
            zero = (y == 0) & zeros
            np.testing.assert_array_equal(np.signbit(x[zero]), np.signbit(y[zero]))

    def run_all(self, table, zeros=True):
        for name, (body, *args) in table.items():
            with self.subTest(name):
                self.run_case(body, args, zeros)

    def test_elements(self):
        self.run_all(ELEMENTS)

    def test_slices(self):
        self.run_all(SLICES)

    def test_windows_and_views(self):
        self.run_all(WINDOWS, zeros=False)  # PyTorch's kernels and its own definitions differ in the sign of a zero sum

    def test_operands_of_two_types(self):
        whole = {t: torch.tensor([high, 3, low], dtype=t) for t, high, low in (
            (torch.uint8, 200, 7), (torch.int8, 120, -7), (torch.int16, 30000, -7), (torch.int32, 70000, -7), (torch.int64, 70000, -7))}
        real = {t: torch.tensor([300., 3., -7.], dtype=t) for t in (torch.float16, torch.float32, torch.float64)}
        left = {**whole, **real}
        right = {t: torch.tensor([2, 3, 4] if t in whole else [2, .5, 3], dtype=t) for t in left}
        for name in ("mul", "add", "div", "remainder", "maximum", "lt"):
            pairs = [(a, b) for a in left for b in right if a != b]

            def body(*args, name=name, pairs=pairs):
                given = dict(zip([*left, *((t,) for t in right)], args))
                return [getattr(torch, name)(given[a], given[b,]) for a, b in pairs]
            with self.subTest(name):
                self.run_case(body, (*left.values(), *right.values()))

    def test_powers_of_two_types(self):
        T = torch.tensor
        cases = [(T([7, 3], dtype=torch.int32), T([.5, 2.])), (T([70000, 3], dtype=torch.int32), T([2, 3])),
                 (T([6, -9], dtype=torch.int8), T([4, 5], dtype=torch.int16)),
                 (T([200, 3], dtype=torch.uint8), T([2, 3], dtype=torch.int32)), (T([300., 3.]).half(), T([2., 3.]))]
        for profile in ("mini", "ref"):
            for a, b in cases:
                with self.subTest(profile=profile, base=a.dtype, exponent=b.dtype):
                    self.run_case(torch.pow, (a, b), profile=profile)

    def test_attention_of_a_position_that_sees_nothing(self):
        q = f(2, 3, 4)
        q[0, 0, 0] = torch.nan
        mask = torch.tensor([[True, True, False], [False, False, False], [False, True, False]])
        for profile in ("mini", "ref"):
            for kind in (mask, torch.where(mask, 0., -torch.inf), mask.expand(2, 3, 3), torch.where(mask, 0., -torch.inf)[None]):
                with self.subTest(profile=profile, mask=kind.dtype, rank=kind.ndim):
                    self.run_case(lambda q, m: F.scaled_dot_product_attention(q, q, q, m), (q[1:] if kind.ndim < 3 else q, kind),
                                  profile=profile)

    def test_size_from_data(self):
        def body(k, w):
            return torch.bincount(k, w, minlength=3)

        args = (torch.tensor([1, 0, 4, 4, 2]), f(5))
        with self.assertRaisesRegex(CompilationError, "sequence_capacity"):
            self.run_case(body, args)
        self.run_case(body, args, sequence_capacity=8)

    def test_operator_without_a_definition(self):
        with self.assertRaisesRegex(CompilationError, "torch.ops.aten.polygamma.default"):
            self.run_case(lambda x: torch.polygamma(1, x), (A,))


if __name__ == "__main__":
    unittest.main()
