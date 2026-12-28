"""PyTorch semantics that an ONNX-shaped lowering loses, against eager PyTorch, run on the ISS.

Each case was wrong without an error before its fix. The results must equal PyTorch's, NaN and the sign of zero included.
"""

import math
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
R = torch.Generator().manual_seed(5)


def t(*values, dtype=torch.float32):
    return torch.tensor(values, dtype=dtype)


def rows(scale, dtype, shape=(3, 64)):
    return (torch.randn(*shape, generator=R) * scale).to(dtype)


def spike(dtype):
    x = torch.randn(2, 64, generator=R).to(dtype)
    x[0, 5] = 300
    return x


SCALE = torch.rand(64, generator=R).half() + .5

RMS = {  # squares in f32 (300^2 overflows f16) and the default epsilon of f32
    "f16 spike": (lambda x: F.rms_norm(x, (64,), eps=1e-6), spike(torch.float16)),
    "bf16 spike": (lambda x: F.rms_norm(x, (64,), eps=1e-6), spike(torch.bfloat16)),
    "f16 default eps": (lambda x: F.rms_norm(x, (64,)), rows(.02, torch.float16)),
    "bf16 default eps": (lambda x: F.rms_norm(x, (64,)), rows(.02, torch.bfloat16)),
    "f16 weight": (lambda x, w: F.rms_norm(x, (64,), w), rows(.03, torch.float16), SCALE),
    "f32 default eps": (lambda x: F.rms_norm(x, (64,)), rows(.01, torch.float32)),
}
COMPARE = {  # a number or a 0-d tensor does not raise the type of a comparison
    "f32 == 0.1": (lambda x: (x == .1, x > .1, x <= .1), t(.1, .2, -.1)),
    "f16 >= 0.1": (lambda x: (x >= .1, x == .1), t(.1, .0999, .1001, dtype=torch.float16)),
    "bf16 == 0.1": (lambda x: x == .1, t(.1, .2, dtype=torch.bfloat16)),
    "f16 == 70000": (lambda x: x == 70000., t(float("inf"), 65504, dtype=torch.float16)),
    "i32 == 2^24": (lambda x: x == 16777216., t(16777217, 16777216, 3, dtype=torch.int32)),
    "i64 == 2^24": (lambda x: x == 16777216., t(16777217, 5, dtype=torch.int64)),
    "u8 == -1": (lambda x: (x == -1, x > -1), t(255, 0, 7, dtype=torch.uint8)),
    "f32 == 0-d f64": (lambda x, y: (x == y, x < y), t(.1, .3), torch.tensor(.1, dtype=torch.float64)),
    "i32 > 0-d f64": (lambda x, y: x > y, t(0, 1, -1, dtype=torch.int32), torch.tensor(.5, dtype=torch.float64)),
    "bool == 1": (lambda x: x == 1, torch.tensor([True, False])),
}
POOLS = {  # NaN anywhere in a window, and the index of the last NaN
    "1d": (lambda x: F.max_pool1d(x, 2), t([[NAN, 1., 2., NAN]])),
    "1d padded": (lambda x: F.max_pool1d(x, 3, 1, 1), t([[1., NAN, 3., 4.]])),
    "1d indices": (lambda x: F.max_pool1d(x, 2, return_indices=True), t([[NAN, 1., NAN, 2.]])),
    "2d": (lambda x: F.max_pool2d(x, 2), t([[1., NAN], [2., 3.]]).reshape(1, 1, 2, 2)),
    "2d indices": (lambda x: F.max_pool2d(x, 2, return_indices=True),
                   t([[NAN, 1., 5., 6.], [NAN, 3., 7., 8.]]).reshape(1, 1, 2, 4)),
    "2d f16": (lambda x: F.max_pool2d(x, 2), t([[1., 2.], [NAN, 3.]], dtype=torch.float16).reshape(1, 2, 2)),
    "3d indices": (lambda x: F.max_pool3d(x, 2, return_indices=True),
                   torch.cat([t([[NAN, 1.], [NAN, 3.]]), t([[1., 2.], [3., 4.]])]).reshape(1, 1, 2, 2, 2)),
}
EMPTY = {  # the mean of nothing is 0/0
    "f32 rows": (lambda x: x.mean(0), torch.zeros(0, 3)),
    "f16 rows": (lambda x: x.mean(0), torch.zeros(0, 3, dtype=torch.float16)),
    "f32 columns": (lambda x: (x.mean(1), x.sum(1)), torch.zeros(2, 0)),
}
NONZERO = {  # -0.0 is zero in bf16 too
    "bf16": (torch.nonzero, t(-0., 1., NAN, 0., -2., dtype=torch.bfloat16)),
    "f16": (torch.nonzero, t(-0., 1., NAN, dtype=torch.float16)),
}
IDX = torch.tensor([1, 1, 2])
SCATTER = {  # amax and amin keep NaN wherever it is written
    "amax new": (lambda x, s: x.scatter_reduce(0, IDX, s, "amax", include_self=False), torch.ones(4), t(NAN, -1., -2.)),
    "amax new last": (lambda x, s: x.scatter_reduce(0, IDX, s, "amax", include_self=False), torch.ones(4), t(-1., NAN, 5.)),
    "amax self": (lambda x, s: x.scatter_reduce(0, IDX, s, "amax"), torch.ones(4), t(-1., NAN, 0.)),
    "amax old nan": (lambda x, s: x.scatter_reduce(0, IDX, s, "amax"), t(0., NAN, 2., 3.), t(4., 5., 6.)),
    "amin new": (lambda x, s: x.scatter_reduce(0, IDX, s, "amin", include_self=False), torch.ones(4), t(NAN, 5., 0.)),
    "amin self": (lambda x, s: x.scatter_reduce(0, IDX, s, "amin"), torch.ones(4), t(NAN, 5., 0.)),
    "amax f16": (lambda x, s: x.scatter_reduce(0, IDX, s, "amax", include_self=False),
                 torch.ones(4, dtype=torch.float16), t(NAN, -1., 1., dtype=torch.float16)),
    "amax rows": (lambda x, s: x.scatter_reduce(1, torch.tensor([[0, 0], [1, 1]]), s, "amax", include_self=False),
                  torch.ones(2, 2), t([NAN, -1.], [-1., NAN])),
}

KV = torch.tensor([1., 2., 3., 4., 10., 20., 30., 40.]).reshape(1, 2, 4, 1).expand(1, 2, 4, 2).contiguous()
FORMS = {  # forms of valid programs that were refused or made invalid IR
    "cat i8 f32": (lambda a, b: torch.cat([a, b]), t(-3, 127, dtype=torch.int8), t(.5, -0.)),
    "cat i64 f16": (lambda a, b: torch.cat([a, b, a]), t(2049, -7, dtype=torch.int64), t(1.5, dtype=torch.float16)),
    "cat empty i8 f32": (lambda a, b: torch.cat([a, b], 1), torch.zeros(2, 0, dtype=torch.int8), t([1.], [-0.])),
    "sum f16 dtype f32": (lambda x: x.sum(dtype=torch.float32), t(60000., 60000., -1., dtype=torch.float16)),
    "mean f32 dtype f64": (lambda x: x.mean(dtype=torch.float64), t([1., 2.], [3., 5.])),
    "sum i32 dtype i64": (lambda x: x.sum(dtype=torch.int64), t(2 ** 31 - 1, 2 ** 31 - 1, 3, dtype=torch.int32)),
    "view f32 i32": (lambda x: x.view(torch.int32), t(-0., 1.5, float("-inf"), 1e-40)),
    "view i32 f32": (lambda x: x.view(torch.float32), t(-2 ** 31, 1069547520, 1, dtype=torch.int32)),
    "bf16 einsum matmul": (lambda a, b: (torch.einsum("ij,jk->ik", a, b), a @ b),
                           t([.1, .2, .3], dtype=torch.bfloat16), t([3.], [3.], [-3.], dtype=torch.bfloat16)),
    "bf16 masked_select": (lambda x: x.masked_select(x != 2), t(-0., 1.5, NAN, 2., -3., dtype=torch.bfloat16)),
    # Query heads 0 and 1 read key and value head 0, heads 2 and 3 read head 1; equal scores make exact means.
    "sdpa gqa": (lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
                 torch.zeros(1, 4, 3, 2), torch.zeros(1, 2, 4, 2), KV),
}

G = torch.Generator().manual_seed(7)
H = {d: [(torch.randn(*shape, generator=G) * scale).to(d) for shape, scale in (((4, 100), 3), ((2, 4, 12, 16), 1))]
     for d in (torch.float16, torch.bfloat16)}
MASK = torch.tensor([[True, False, True, True], [False] * 4, [True] * 4, [False, True, False, False]])
SIXTEEN = {}  # PyTorch's kernels compute f16 and bf16 composites in f32 and round where PyTorch rounds
for d, (rows16, heads) in H.items():
    n = str(d)[6:]
    SIXTEEN.update({
        f"{n} softmax": (lambda x: x.softmax(-1), rows16),
        f"{n} log_softmax": (lambda x: x.log_softmax(-1), rows16),  # the sum and its logarithm are rounded
        f"{n} silu": (F.silu, rows16),
        f"{n} var": (lambda x: (x.var(-1), *torch.var_mean(x, -1)), rows16),
        f"{n} cross_entropy": (lambda x: F.cross_entropy(x, torch.tensor([1, 0, 99, 5])), rows16),
        f"{n} sdpa": (lambda x: F.scaled_dot_product_attention(x[:, :, :5], x[:, :, 5:], x[:, :, 5:]), heads),
        f"{n} sdpa mask": (lambda x: F.scaled_dot_product_attention(x[:, :, :4], x[:, :, :4], x[:, :, 4:8], MASK), heads),
        f"{n} sdpa causal gqa": (lambda x: F.scaled_dot_product_attention(x, x[:, :2], x[:, 2:], is_causal=True,
                                                                         enable_gqa=True), heads),
        f"{n} native_layer_norm": (lambda x: torch.ops.aten.native_layer_norm(x, [100], None, None, 1e-5), rows16),
        f"{n} sum of i32 as {n}": (lambda x: x.sum(dtype=d), torch.tensor([2049, 1, 1, 3], dtype=torch.int32)),
    })


ZEROS = {}  # PyTorch's rules for the sign of zero, where its kernels have one at every size
for d in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
    k = str(d).removeprefix("torch.")
    edge = t(*[-0., 0., NAN, -1., 2., .5, -7., float("inf")] * 5, dtype=d)  # 40 values: SIMD body and scalar tail
    negative = torch.full((40,), -0., dtype=d)
    ZEROS |= {  # a bound given as a number replaces x only where x is beyond it
        f"{k} relu relu6 hardtanh": (lambda x: (torch.relu(x), F.relu6(x), F.hardtanh(x), F.hardtanh(x, -0., 0.)), edge),
        f"{k} clamp by zeros": (lambda x: (x.clamp(0., 1.), x.clamp(-0., 1.), x.clamp(-1., -0.), x.clamp_min(0.),
                                           x.clamp_max(-0.)), edge),
        f"{k} clamp by NaN or crossed bounds": (lambda x: (x.clamp(NAN, 1.), x.clamp(0., NAN), x.clamp(2., 1.)), edge),
        # sums start from +0.0
        f"{k} sums of -0.0": (lambda x: (x.sum(), x.reshape(2, -1).sum(1), x.mean(), torch.nansum(x)), negative),
    }


INF = float("inf")
GAMMA = t(*[1e-30, .25, .5, 1., 1.4616321, 1.9, 2., 2.5, 3.7, 7.9, 8., 100., 1e10, -.5, -2.4570248, -3.1565, -10.25,
            0., -0., -2., INF, -INF, NAN] * 2)
OPERATORS = {  # operators that were refused
    "frexp": (torch.frexp, t(8., .75, -0., 0., 1e-45, -1e-40, INF, -INF, NAN, -3., 3e38)),
    "frexp f16": (torch.frexp, t(8., .75, -0., 6e-8, INF, -3., NAN, 65504., dtype=torch.float16)),
    "frexp bf16": (torch.frexp, t(8., .75, -0., 1e-40, INF, -3., NAN, dtype=torch.bfloat16)),
    "frexp f64": (torch.frexp, t(8., .75, -0., 5e-324, INF, -3., NAN, 1e308, dtype=torch.float64)),
    "nextafter": (torch.nextafter, t(1., 0., -0., 0., INF, NAN, 1., -1e-45, 3.4028235e38, -1., 2.),
                  t(2., 1., -1., -0., 0., 1., NAN, 1., INF, -2., 1.)),
    "nextafter f16": (torch.nextafter, t(1., 0., -0., 0., 65504., INF, 2., 6e-5, -6.1035e-5, dtype=torch.float16),
                      t(2., 1., -1., -0., INF, 0., 1., 0., -1., dtype=torch.float16)),
    "nextafter bf16": (torch.nextafter, t(1., 0., 2., -1., -3., dtype=torch.bfloat16), t(2., -1., 1., -2., 0., dtype=torch.bfloat16)),
    "gcd": (torch.gcd, t(12, -18, 0, 7, 0, -4, 2**31 - 1, 1836311903, dtype=torch.int32),
            t(18, 12, 0, 0, -5, -6, 2**30, 1134903170, dtype=torch.int32)),
    "gcd i8 least": (torch.gcd, t(-128, 12, 0, dtype=torch.int8), t(6, -18, -128, dtype=torch.int8)),
    "gcd u8": (torch.gcd, t(200, 233, 0, dtype=torch.uint8), t(6, 144, 5, dtype=torch.uint8)),
    "gcd i64 broadcast": (torch.gcd, t([12], [2**40], [7540113804746346429], dtype=torch.int64),
                          t(18, 2**35, 4660046610375530309, dtype=torch.int64)),
    "unique": (lambda x: torch.unique(x, return_inverse=True, return_counts=True), t(0., -0., 1., NAN, NAN, 3., 1., -0.)),
    "unique -0 first": (lambda x: torch.unique(x, return_counts=True), t(-0., 0., 0., INF, -INF)),
    "unique int": (lambda x: torch.unique(x, sorted=False, return_inverse=True), t([3, 1], [3, 2], dtype=torch.int32)),
    "unique i64": (torch.unique, t(2**32, 2**32 + 1, -(2**40), 0, 2**32, dtype=torch.int64)),
    "unique dim": (lambda x: torch.unique(x, dim=1, return_inverse=True, return_counts=True),
                   t([1, 0, 1, 2], [2, 1, 2, -1], [0., 5., 0., 0.])),
    "unique_consecutive": (lambda x: torch.unique_consecutive(x, return_inverse=True, return_counts=True),
                           t(1., 1., NAN, NAN, -0., 0., 2.)),
    "unique_consecutive dim": (lambda x: torch.unique_consecutive(x, dim=0, return_counts=True),
                               t([1, 2], [1, 2], [0, 1], [1, 2])),
    "masked_scatter": (lambda x, m, v: x.masked_scatter(m, v), torch.zeros(3, 2),
                       t([True, False], [False, True], [True, True], dtype=torch.bool), torch.arange(6.).reshape(3, 2)),
    "masked_scatter bf16 broadcast": (lambda x, m, v: x.masked_scatter(m, v), torch.zeros(2, 3, dtype=torch.bfloat16),
                                      t(True, False, True, dtype=torch.bool), t(1.5, -0., -7., 9., dtype=torch.bfloat16)),
    "index_reduce amax": (lambda x, i, v: x.index_reduce(0, i, v, "amax", include_self=False), torch.zeros(2),
                          t(0, 0, dtype=torch.int64), t(1., NAN)),
    "index_reduce prod": (lambda x, i, v: x.index_reduce(0, i, v, "prod"), torch.full((3, 2), 2.), t(0, 2, 0, dtype=torch.int64),
                          torch.arange(6.).reshape(3, 2)),
    "index_reduce mean": (lambda x, i, v: x.index_reduce(1, i, v, "mean", include_self=False), torch.ones(2, 3),
                          t(2, 2, dtype=torch.int64), torch.arange(4.).reshape(2, 2)),
    "index_reduce mean int": (lambda x, i, v: x.index_reduce(0, i, v, "mean"), torch.ones(3, dtype=torch.int32),
                              t(0, 0, 2, dtype=torch.int64), t(4, 5, 7, dtype=torch.int32)),
    "index_reduce amin": (lambda x, i, v: x.index_reduce(0, i, v, "amin"), t(5., NAN, 1.), t(0, 2, dtype=torch.int64), t(-1., 3.)),
}
SIXTH = {  # unique rows with NaN, adaptive max pooling takes the last NaN, logsumexp
    "unique dim NaN rows": (lambda x: torch.unique(x, dim=0, return_inverse=True, return_counts=True),
                            t([NAN, 1.], [NAN, 2.], [0., 1.])),
    "unique dim zeros and NaN": (lambda x: torch.unique(x, dim=0, return_inverse=True, return_counts=True),
                                 t([-0., NAN], [0., NAN], [1., 2.], [-0., 3.], [0., 3.], [1., 2.])),
    "unique dim f16 NaN": (lambda x: torch.unique(x, dim=0, return_counts=True),
                           t([NAN, 1.], [NAN, 2.], [0., 1.], [0., 1.], dtype=torch.float16)),
    "adaptive_max_pool1d last NaN": (lambda x: F.adaptive_max_pool1d(x, 1, return_indices=True), t([[1., NAN, NAN, 2.]])),
    "adaptive_max_pool1d windows": (lambda x: F.adaptive_max_pool1d(x, 2, return_indices=True),
                                    t([[NAN, NAN, 1., NAN, NAN]])),
    "adaptive_max_pool2d": (lambda x: F.adaptive_max_pool2d(x, (1, 2), return_indices=True),
                            t([[NAN, 1., 5., 6.], [NAN, 3., 7., 8.], [2., NAN, 9., 1.]]).reshape(1, 1, 3, 4)),
    "adaptive_max_pool3d": (lambda x: F.adaptive_max_pool3d(x, 1, return_indices=True),
                            t([[1., NAN], [2., 3.], [NAN, 0.], [4., 5.]]).reshape(1, 2, 2, 2)),
    "adaptive_max_pool2d f16": (lambda x: F.adaptive_max_pool2d(x, 1, return_indices=True),
                                t([[2., NAN], [NAN, 1.]], dtype=torch.float16).reshape(1, 2, 2)),
    "logsumexp": (lambda x: (torch.logsumexp(x, 0), torch.logsumexp(x, 1, keepdim=True), torch.logsumexp(x, (0, 1))),
                  t([1., float("inf"), -float("inf")], [2., 3., -float("inf")], [NAN, 0., -float("inf")])),
    "logsumexp f16": (lambda x: torch.logsumexp(x, -1), rows(3, torch.float16, (4, 64))),
    "logsumexp int": (lambda x: torch.logsumexp(x, 0), t(1, 2, 3, dtype=torch.int32)),
    "logsumexp empty": (lambda x: (torch.logsumexp(x, 0), torch.logsumexp(x, 1)), torch.zeros(0, 3)),
}
for d in (torch.float16, torch.bfloat16):  # PyTorch computes these in f32 and rounds once: exact
    k = str(d).removeprefix("torch.")
    OPERATORS[f"lgamma digamma {k}"] = (lambda x: (torch.lgamma(x), torch.digamma(x)), GAMMA.to(d))


def numpy(x):
    return x.float().numpy().astype(ml_dtypes.bfloat16) if x.dtype == torch.bfloat16 else x.numpy()


def plain(x):
    x = np.asarray(x)
    return x.astype(np.float32) if x.dtype == ml_dtypes.bfloat16 else x


class Step(torch.nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, *args):
        return self.body(*args)


class TorchSemantics(unittest.TestCase):
    def check(self, table, profile="mini", decompose=False):
        for name, (body, *args) in table.items():
            with self.subTest(name):
                program = torch.export.export(Step(body), tuple(args))
                if decompose:  # PyTorch's own decomposition is another program, with its own roundings
                    program = program.run_decompositions()
                    body = program.module()
                want = body(*(a.clone() for a in args))
                want = list(want) if isinstance(want, (tuple, list)) else [want]
                feeds = {k: numpy(a) for k, a in zip(program.graph_signature.user_inputs, args)}
                with tempfile.TemporaryDirectory() as folder:
                    with load(compile_export(program, work_dir=folder, config=DeploymentConfig(profile=profile))) as run:
                        got = list(run.invoke(feeds).outputs.values())
                self.assertEqual(len(got), len(want))
                for x, y in zip(got, want):
                    x, y = plain(x), plain(numpy(y))
                    self.assertEqual(x.shape, y.shape)
                    np.testing.assert_array_equal(x, y)
                    if y.dtype.kind == "f":
                        np.testing.assert_array_equal(np.signbit(x[y == 0]), np.signbit(y[y == 0]))

    def test_rms_norm(self):
        self.check(RMS)

    def test_comparisons_with_numbers(self):
        self.check(COMPARE)

    def test_max_pool_nan(self):
        self.check(POOLS)

    def test_mean_of_nothing(self):
        self.check(EMPTY)

    def test_nonzero_negative_zero(self):
        self.check(NONZERO)

    def test_scatter_reduce_nan(self):
        self.check(SCATTER)

    def test_signed_zero(self):
        self.check(ZEROS)

    def test_refused_operators(self):
        self.check(OPERATORS)

    def test_gamma_bounds(self):
        """Float32 lgamma and digamma are series, within the bounds of tspc/docs/numerics/README.md of the exact value."""
        g = torch.Generator().manual_seed(11)
        x = torch.cat([torch.rand(300, generator=g) * .5, torch.rand(300, generator=g) * 8,
                       torch.exp(torch.rand(300, generator=g) * 60 - 20), -torch.rand(300, generator=g) * .5,
                       -torch.rand(300, generator=g) * 30, GAMMA])
        for body, bound in ((torch.lgamma, 4e-7), (torch.digamma, 1e-6)):
            with self.subTest(body.__name__):
                program = torch.export.export(Step(body), (x,))
                with tempfile.TemporaryDirectory() as folder:
                    with load(compile_export(program, work_dir=folder, config=DeploymentConfig(profile="mini"))) as run:
                        got = next(iter(run.invoke({program.graph_signature.user_inputs[0]: x.numpy()}).outputs.values()))
                got, exact, want = np.asarray(got, np.float64), body(x.double()).numpy(), body(x).numpy()
                np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
                np.testing.assert_array_equal(got[~np.isfinite(want)], want[~np.isfinite(want)])
                finite = np.isfinite(want) & np.isfinite(exact)
                error = np.abs(got[finite] - exact[finite]) / np.maximum(np.abs(exact[finite]), 1)
                self.assertLessEqual(error.max(), bound)

    def _check_gamma_reflection_edge(self, dtype, body, profile, optimize):
        """lgamma and digamma reflection on negative subnormals, pole neighbors, signed zeros, and infinities."""
        info = torch.finfo(dtype)
        tiny = float(info.tiny)
        small = tiny * float(info.eps)
        eps = float(info.eps)
        subnormals = [-small, -tiny / 8, -tiny / 4, -tiny / 2, -tiny, small, tiny / 8, tiny / 4, tiny / 2, tiny]
        crossover = [-(2.0**-29), -(2.0**-28), -(2.0**-27)] if dtype == torch.float64 else [-(2.0**-15), -(2.0**-14), -(2.0**-13)]
        special = [
            -1.0 - eps,
            -1.0 + eps / 2,
            -2.0 - 2 * eps,
            -2.0 + eps,
            -10.0 - 16 * eps,
            -10.0 + 8 * eps,
            *crossover,
            0.0,
            -0.0,
            -1.0,
            -2.0,
            INF,
            -INF,
            NAN,
            -0.5,
            0.5,
        ]
        # Keep every test value strictly representable in a single non-power-of-two batch.
        values = torch.tensor(subnormals + special, dtype=dtype)
        program = torch.export.export(Step(body), (values,))
        name = program.graph_signature.user_inputs[0]
        with tempfile.TemporaryDirectory() as folder:
            built = compile_export(
                program,
                work_dir=folder,
                config=DeploymentConfig(profile=profile, optimize=optimize),
            )
            with load(built) as run:
                feed = numpy(values)
                want_raw = numpy(body(values))
                got_raw = np.asarray(next(iter(run.invoke({name: feed}).outputs.values())))
        self.assertEqual(got_raw.dtype, want_raw.dtype)
        self.assertEqual(got_raw.shape, want_raw.shape)
        got = plain(got_raw)
        want = plain(want_raw)
        if dtype in (torch.float16, torch.bfloat16):
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            keep = ~np.isnan(want)
            self.assertEqual(
                got_raw[keep].view(np.uint16).tobytes(),
                want_raw[keep].view(np.uint16).tobytes(),
            )
            return
        if body is torch.lgamma:
            exact_vals = []
            for v in feed:
                fv = float(v)
                if math.isnan(fv):
                    exact_vals.append(math.nan)
                elif fv == 0.0 or math.isinf(fv) or (fv < 0.0 and fv.is_integer()):
                    exact_vals.append(math.inf)
                else:
                    exact_vals.append(math.lgamma(fv))
            exact = np.asarray(exact_vals, dtype=np.float64)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(exact))
            np.testing.assert_array_equal(np.isinf(got), np.isinf(exact))
            np.testing.assert_array_equal(got[np.isinf(exact)], exact[np.isinf(exact)])
            finite = np.isfinite(exact)
            self.assertTrue(np.all(np.isfinite(got[finite])))
            error = np.abs(got[finite].astype(np.float64) - exact[finite]) / np.maximum(
                np.abs(exact[finite]), 1.0
            )
            bound = 4e-7 if dtype == torch.float32 else 1e-14
            self.assertLessEqual(float(error.max()), bound)
        else:
            exact = body(values.double()).numpy()
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
            np.testing.assert_array_equal(got[~np.isfinite(want)], want[~np.isfinite(want)])
            finite = np.isfinite(want) & np.isfinite(exact)
            if dtype == torch.float32:
                error = np.abs(got[finite].astype(np.float64) - exact[finite]) / np.maximum(
                    np.abs(exact[finite]), 1.0
                )
                self.assertLessEqual(float(error.max()), 1e-6)
            else:
                # Independent reflection check for finite tiny-offset inputs (0 < |x - round(x)| <= 2^-28).
                offset = feed - np.rint(feed)
                tiny_off = finite & (feed < 0.0) & (np.abs(offset) > 0.0) & (np.abs(offset) <= 2.0**-28)
                if np.any(tiny_off):
                    pos_part = body(torch.tensor(1.0 - feed[tiny_off], dtype=torch.float64)).numpy()
                    ref_tiny = pos_part - 1.0 / offset[tiny_off]
                    rel = np.abs(got[tiny_off] - ref_tiny) / np.maximum(np.abs(ref_tiny), 1.0)
                    self.assertLessEqual(float(rel.max()), 1e-14)
                other = finite & ~tiny_off
                if np.any(other):
                    rel = np.abs(got[other] - exact[other]) / np.maximum(np.abs(exact[other]), 1.0)
                    self.assertLessEqual(float(rel.max()), 1e-13)
            # Explicit overflow classification check (f32 -2^-128, f64 -2^-1024 -> +inf).
            pole_edge = (feed < 0.0) & (
                np.abs(feed) <= (2.0**-128 if dtype == torch.float32 else 2.0**-1024)
            )
            if np.any(pole_edge):
                np.testing.assert_array_equal(got[pole_edge], np.full(int(pole_edge.sum()), INF))

    def test_gamma_reflection_edge_lgamma_f16_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float16, torch.lgamma, "mini", False)

    def test_gamma_reflection_edge_lgamma_f16_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float16, torch.lgamma, "mini", True)

    def test_gamma_reflection_edge_lgamma_f16_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float16, torch.lgamma, "ref", False)

    def test_gamma_reflection_edge_lgamma_f16_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float16, torch.lgamma, "ref", True)

    def test_gamma_reflection_edge_digamma_f16_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float16, torch.digamma, "mini", False)

    def test_gamma_reflection_edge_digamma_f16_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float16, torch.digamma, "mini", True)

    def test_gamma_reflection_edge_digamma_f16_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float16, torch.digamma, "ref", False)

    def test_gamma_reflection_edge_digamma_f16_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float16, torch.digamma, "ref", True)

    def test_gamma_reflection_edge_lgamma_bf16_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.lgamma, "mini", False)

    def test_gamma_reflection_edge_lgamma_bf16_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.lgamma, "mini", True)

    def test_gamma_reflection_edge_lgamma_bf16_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.lgamma, "ref", False)

    def test_gamma_reflection_edge_lgamma_bf16_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.lgamma, "ref", True)

    def test_gamma_reflection_edge_digamma_bf16_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.digamma, "mini", False)

    def test_gamma_reflection_edge_digamma_bf16_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.digamma, "mini", True)

    def test_gamma_reflection_edge_digamma_bf16_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.digamma, "ref", False)

    def test_gamma_reflection_edge_digamma_bf16_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.bfloat16, torch.digamma, "ref", True)

    def test_gamma_reflection_edge_lgamma_f32_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float32, torch.lgamma, "mini", False)

    def test_gamma_reflection_edge_lgamma_f32_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float32, torch.lgamma, "mini", True)

    def test_gamma_reflection_edge_lgamma_f32_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float32, torch.lgamma, "ref", False)

    def test_gamma_reflection_edge_lgamma_f32_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float32, torch.lgamma, "ref", True)

    def test_gamma_reflection_edge_digamma_f32_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float32, torch.digamma, "mini", False)

    def test_gamma_reflection_edge_digamma_f32_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float32, torch.digamma, "mini", True)

    def test_gamma_reflection_edge_digamma_f32_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float32, torch.digamma, "ref", False)

    def test_gamma_reflection_edge_digamma_f32_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float32, torch.digamma, "ref", True)

    def test_gamma_reflection_edge_lgamma_f64_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float64, torch.lgamma, "mini", False)

    def test_gamma_reflection_edge_lgamma_f64_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float64, torch.lgamma, "mini", True)

    def test_gamma_reflection_edge_lgamma_f64_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float64, torch.lgamma, "ref", False)

    def test_gamma_reflection_edge_lgamma_f64_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float64, torch.lgamma, "ref", True)

    def test_gamma_reflection_edge_digamma_f64_mini_opt0(self):
        self._check_gamma_reflection_edge(torch.float64, torch.digamma, "mini", False)

    def test_gamma_reflection_edge_digamma_f64_mini_opt1(self):
        self._check_gamma_reflection_edge(torch.float64, torch.digamma, "mini", True)

    def test_gamma_reflection_edge_digamma_f64_ref_opt0(self):
        self._check_gamma_reflection_edge(torch.float64, torch.digamma, "ref", False)

    def test_gamma_reflection_edge_digamma_f64_ref_opt1(self):
        self._check_gamma_reflection_edge(torch.float64, torch.digamma, "ref", True)

    def test_torch_semantics_edge_cases(self):
        self.check(SIXTH)

    def test_unique_rows_without_a_consistent_order(self):
        """[0, 1] < [2, 0] < [NaN, 1], while [NaN, 1] is neither less nor greater than [0, 1]. PyTorch's sort
        requires a consistent (strict weak) order, so its result here depends on its library's sort (libstdc++ keeps
        both [0, 1] rows). Under explicit unique_dim_order="legacy_rank", tspc orders the rows by the number of rows
        less than each, ties in input order: [0, 1] (none), [NaN, 1] ([2, 0]), [2, 0] (both [0, 1]); every row is one
        of the results, and equal neighbours are merged."""
        x = t([0., 1.], [NAN, 1.], [0., 1.], [2., 0.])
        program = torch.export.export(Step(lambda x: torch.unique(x, dim=0, return_inverse=True, return_counts=True)), (x,))
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_export(program, work_dir=folder,
                                     config=DeploymentConfig(profile="mini", unique_dim_order="legacy_rank"))) as run:
                values, inverse, counts = run.invoke({program.graph_signature.user_inputs[0]: x.numpy()}).outputs.values()
        np.testing.assert_array_equal(values[inverse], x.numpy())
        self.assertEqual(int(counts.sum()), 4)
        np.testing.assert_array_equal(np.bincount(inverse, minlength=len(values)), counts)
        np.testing.assert_array_equal(values, t([0., 1.], [NAN, 1.], [2., 0.]).numpy())
        np.testing.assert_array_equal(inverse, [0, 1, 0, 2])

    def test_unique_dim_order_config_and_digest(self):
        from tspc.contracts import digest
        c_def = DeploymentConfig(profile="mini")
        c_cpu = DeploymentConfig(profile="mini", unique_dim_order="pytorch_cpu")
        c_leg = DeploymentConfig(profile="mini", unique_dim_order="legacy_rank")
        self.assertEqual(c_def.unique_dim_order, "pytorch_cpu")
        self.assertEqual(digest(c_def), digest(c_cpu))
        self.assertNotEqual(digest(c_cpu), digest(c_leg))
        for bad in ("", "rank", "PYTORCH_CPU", 123, None, True):
            with self.assertRaises(ValueError):
                DeploymentConfig(profile="mini", unique_dim_order=bad)

    def _check_unique_dim_pytorch_cpu(self, profile, optimize):
        cases = (
            ("uniqfact4", 0, t([0., 1.], [NAN, 1.], [0., 1.], [2., 0.])),
            ("unique_orig", 0, t([NAN, 1.], [NAN, 2.], [0., 1.])),
            ("unique_gap", 0, t([1.], [NAN], [1.])),
            ("unique_cycle", 0, t([0., 2.], [1., 0.], [NAN, 1.])),
            ("unique_17zero", 0, torch.tensor([[-0.]] + [[0.]] * 16, dtype=torch.float32)),
            ("unique_17nan", 0, torch.tensor([[float(i % 3), NAN] for i in range(17)], dtype=torch.float32)),
            ("unique_20equal", 0, torch.tensor([[NAN, 1.]] + [[float(i % 3), float(i)] for i in range(19)],
                                               dtype=torch.float32)),
            ("unique_dim1_mixed", 1, t([0., NAN, 0., 2.], [1., 1., 1., 0.])),
        )
        for name, axis, x in cases:
            with self.subTest(case=name, profile=profile, optimize=optimize):
                def fn(inp, a=axis):
                    v, inv, cnt = torch.unique(inp, dim=a, return_inverse=True, return_counts=True)
                    return v, inv, cnt, inv == 0, cnt > 1
                program = torch.export.export(Step(fn), (x,))
                expected = [plain(numpy(y)) for y in fn(x)]
                with tempfile.TemporaryDirectory() as folder:
                    cfg = DeploymentConfig(profile=profile, optimize=optimize)
                    with load(compile_export(program, work_dir=folder, config=cfg)) as run:
                        got = [plain(y) for y in run.invoke(
                            {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values()]
                self.assertEqual(len(got), len(expected))
                for idx, (g, w) in enumerate(zip(got, expected)):
                    self.assertEqual(g.shape, w.shape, f"{name} out[{idx}] shape")
                    self.assertEqual(g.dtype, w.dtype, f"{name} out[{idx}] dtype")
                    self.assertEqual(g.tobytes(), w.tobytes(), f"{name} out[{idx}] raw bytes mismatch")

    def test_unique_dim_pytorch_cpu_mini_opt0(self):
        self._check_unique_dim_pytorch_cpu("mini", False)

    def test_unique_dim_pytorch_cpu_mini_opt1(self):
        self._check_unique_dim_pytorch_cpu("mini", True)

    def test_unique_dim_pytorch_cpu_ref_opt0(self):
        self._check_unique_dim_pytorch_cpu("ref", False)

    def test_unique_dim_pytorch_cpu_ref_opt1(self):
        self._check_unique_dim_pytorch_cpu("ref", True)

    def test_unique_dim_legacy_rank_raw_bytes(self):
        """Verify explicit legacy_rank order raw IEEE bytes (NaN, signed zeros, inverse, counts, downstream uses)
        across mini/ref and optimize=False/True."""
        cases = (
            ("legacy_uniqfact4", 0, t([0., 1.], [NAN, 1.], [0., 1.], [2., 0.]),
             t([0., 1.], [NAN, 1.], [2., 0.]), np.array([0, 1, 0, 2], dtype=np.int64),
             np.array([2, 1, 1], dtype=np.int64)),
            ("legacy_signed_zeros", 0, torch.tensor([[-0.], [0.], [0.]], dtype=torch.float32),
             torch.tensor([[-0.]], dtype=torch.float32), np.array([0, 0, 0], dtype=np.int64),
             np.array([3], dtype=np.int64)),
            ("legacy_cycle", 0, t([0., 2.], [1., 0.], [NAN, 1.]),
             t([0., 2.], [1., 0.], [NAN, 1.]), np.array([0, 1, 2], dtype=np.int64),
             np.array([1, 1, 1], dtype=np.int64)),
        )
        for profile in ("mini", "ref"):
            for optimize in (False, True):
                for name, axis, x, w_val, w_inv, w_cnt in cases:
                    with self.subTest(case=name, profile=profile, optimize=optimize):
                        def fn(inp, a=axis):
                            v, inv, cnt = torch.unique(inp, dim=a, return_inverse=True, return_counts=True)
                            return v, inv, cnt, inv == 0, cnt > 1
                        program = torch.export.export(Step(fn), (x,))
                        want = [plain(numpy(w_val)), w_inv, w_cnt, w_inv == 0, w_cnt > 1]
                        with tempfile.TemporaryDirectory() as folder:
                            cfg = DeploymentConfig(profile=profile, optimize=optimize, unique_dim_order="legacy_rank")
                            with load(compile_export(program, work_dir=folder, config=cfg)) as run:
                                got = [plain(y) for y in run.invoke(
                                    {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values()]
                        self.assertEqual(len(got), len(want))
                        for idx, (g, w) in enumerate(zip(got, want)):
                            self.assertEqual(g.shape, w.shape, f"{name} out[{idx}] shape")
                            self.assertEqual(g.dtype, w.dtype, f"{name} out[{idx}] dtype")
                            self.assertEqual(g.tobytes(), w.tobytes(), f"{name} out[{idx}] raw bytes")

    def test_group_norm_f64_stash_type(self):
        """PyTorch float64 group_norm runs on the native Torch f64 route (matching PyTorch CPU RowwiseMoments/FMA)."""
        x = (2.0 ** 30) + torch.tensor([[[0., 0., 1., 1.], [0., 0., 2., 2.]]], dtype=torch.float64)
        def fn(inp):
            return F.group_norm(inp, 2)
        program = torch.export.export(Step(fn), (x,))
        want = plain(numpy(fn(x)))
        with tempfile.TemporaryDirectory() as folder:
            with load(compile_export(program, work_dir=folder, config=DeploymentConfig(profile="ref"))) as run:
                got = plain(next(iter(run.invoke(
                    {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values())))
        self.assertEqual(got.dtype, want.dtype)
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

    def test_unique_dim_depth0_heapsort_n37(self):
        """Depth-budget parity: constructive n=37 trigger (floor(log2)=5, rawDepth=10) leaving segment
        [20, 37) at depth 0, verifying GCC 13.3 make_heap/sort_heap representative tie/NaN selection."""
        def make_n37(tail):
            rows = []
            for j in range(10):
                rows.append([float(2 * j + 1), 0.0])
                rows.append([float(2 * j), 0.0])
            rows.extend(tail)
            for j in range(9, -1, -1):
                s = 2 * j
                mid = (s + 37) // 2
                rows[s], rows[mid] = rows[mid], rows[s]
            return rows

        cases = (
            ("neg0_then_pos0", 0, [[20.0, -0.0]] + [[20.0, 0.0]] * 16),
            ("pos0_then_neg0", 0, [[20.0, 0.0]] + [[20.0, -0.0]] * 16),
            ("nan_pm0", 0, [[20.0, NAN if i == 0 else (-0.0 if i % 2 else 0.0)] for i in range(17)]),
            ("neg0_then_pos0_dim1", 1, [[20.0, -0.0]] + [[20.0, 0.0]] * 16),
        )
        for name, axis, tail in cases:
            with self.subTest(case=name, axis=axis):
                x = torch.tensor(make_n37(tail), dtype=torch.float32)
                if axis == 1:
                    x = x.T.contiguous()

                def fn(inp, a=axis):
                    v, inv, cnt = torch.unique(inp, dim=a, return_inverse=True, return_counts=True)
                    return v, inv, cnt, inv == 20, cnt == 17

                want = [plain(numpy(y)) for y in fn(x)]
                program = torch.export.export(Step(fn), (x,))
                with tempfile.TemporaryDirectory() as folder:
                    with load(compile_export(program, work_dir=folder,
                                             config=DeploymentConfig(profile="ref", optimize=False))) as run:
                        got = [plain(y) for y in run.invoke(
                            {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values()]
                self.assertEqual(len(got), len(want))
                for idx, (g, w) in enumerate(zip(got, want)):
                    self.assertEqual(g.shape, w.shape, f"{name} out[{idx}] shape")
                    self.assertEqual(g.dtype, w.dtype, f"{name} out[{idx}] dtype")
                    self.assertEqual(g.tobytes(), w.tobytes(), f"{name} out[{idx}] raw bytes")

    def test_unique_dim_sorted_false_and_mixed_flags(self):
        """sorted10: PyTorch 2.13.0 Unique.cpp:439-442 always sorts dim inputs regardless of bool sorted,
        and all return_inverse/return_counts combinations including unused outputs must match raw bytes."""
        x0 = t([0., 1.], [NAN, 1.], [0., 1.], [2., 0.])
        x1 = t([0., NAN, 0., 2.], [1., 1., 1., 0.])
        combos = (
            ("sorted_false_both", x0, 0, False, True, True),
            ("sorted_false_inv_only", x0, 0, False, True, False),
            ("sorted_false_cnt_only", x0, 0, False, False, True),
            ("sorted_false_val_only", x0, 0, False, False, False),
            ("dim1_sorted_false_both", x1, 1, False, True, True),
            ("dim1_sorted_true_cnt_only", x1, 1, True, False, True),
        )
        for name, x, axis, is_sorted, ret_inv, ret_cnt in combos:
            with self.subTest(case=name):
                def fn(inp, a=axis, s=is_sorted, ri=ret_inv, rc=ret_cnt):
                    res = torch.unique(inp, sorted=s, return_inverse=ri, return_counts=rc, dim=a)
                    return res if isinstance(res, tuple) else (res,)

                want = [plain(numpy(y)) for y in fn(x)]
                program = torch.export.export(Step(fn), (x,))
                with tempfile.TemporaryDirectory() as folder:
                    cfg = DeploymentConfig(profile="mini", optimize=False)
                    with load(compile_export(program, work_dir=folder, config=cfg)) as run:
                        got = [plain(y) for y in run.invoke(
                            {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values()]
                self.assertEqual(len(got), len(want))
                for idx, (g, w) in enumerate(zip(got, want)):
                    self.assertEqual(g.shape, w.shape, f"{name} out[{idx}] shape")
                    self.assertEqual(g.dtype, w.dtype, f"{name} out[{idx}] dtype")
                    self.assertEqual(g.tobytes(), w.tobytes(), f"{name} out[{idx}] raw bytes")

    def test_unique_dim_outer_stride_packed(self):
        """unative14: when outer > 1 and uniqueCount < n, values must pack contiguously at runtime stride
        uniqueCount * inner (not padded stride n * inner) across mini/ref, orders, dtypes, and lane crossings."""
        oi = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2).clone()
        oi[:, 2, :] = oi[:, 0, :]
        lc = torch.cat([torch.arange(20, dtype=torch.float32).repeat(2, 1).unsqueeze(-1)] * 2, dim=-1)
        lc[:, 10:, :] = lc[:, :10, :]
        cases = (
            ("n3_dim1_signed0", "pytorch_cpu", 1, torch.tensor([[10., -0., 0.], [20., 1., 1.]], dtype=torch.float32)),
            ("n5_dim1_dup_nan", "pytorch_cpu", 1, torch.tensor([[1., 1., NAN, 2., 1.], [5., 5., 0., 6., 5.]], dtype=torch.float32)),
            ("n5_dim_neg1_legacy", "legacy_rank", -1, torch.tensor([[1., 1., NAN, 2., 1.], [5., 5., 0., 6., 5.]], dtype=torch.float32)),
            ("multi_outer_2_2_5_d2", "pytorch_cpu", 2,
             torch.tensor([[[1., 1., 2., 3., 1.], [4., 4., 5., 6., 4.]],
                           [[7., 7., 8., 9., 7.], [-0., 0., 1., 2., -0.]]], dtype=torch.float32)),
            ("outer_inner_2_4_2_d1", "pytorch_cpu", 1, oi),
            ("dim_neg2_3d", "pytorch_cpu", -2, oi.clone()),
            ("f64_n4_dim1", "pytorch_cpu", 1, torch.tensor([[1., -0., 0., 2.], [3., 4., 4., 5.]], dtype=torch.float64)),
            ("i64_n4_dim1", "pytorch_cpu", 1, torch.tensor([[1, 2, 2, 3], [10, 20, 20, 30]], dtype=torch.int64)),
            ("n17_dim1_zero", "pytorch_cpu", 1, torch.tensor([[-0.] + [0.] * 16, [7.] + [7.] * 16], dtype=torch.float32)),
            ("lane_cross_2_20_2_d1", "pytorch_cpu", 1, lc),
        )
        for profile in ("mini", "ref"):
            for name, order, axis, x in cases:
                with self.subTest(case=name, profile=profile, order=order):
                    def fn(inp, a=axis):
                        v, inv, cnt = torch.unique(inp, dim=a, return_inverse=True, return_counts=True)
                        return v, inv, cnt, torch.signbit(v) if v.is_floating_point() else v == 0, cnt > 1

                    want = [plain(numpy(y)) for y in fn(x)]
                    program = torch.export.export(Step(fn), (x,))
                    with tempfile.TemporaryDirectory() as folder:
                        cfg = DeploymentConfig(profile=profile, optimize=False, unique_dim_order=order)
                        with load(compile_export(program, work_dir=folder, config=cfg)) as run:
                            got = [plain(y) for y in run.invoke(
                                {program.graph_signature.user_inputs[0]: numpy(x)}).outputs.values()]
                    self.assertEqual(len(got), len(want))
                    for idx, (g, w) in enumerate(zip(got, want)):
                        self.assertEqual(g.shape, w.shape, f"{name} out[{idx}] shape")
                        self.assertEqual(g.dtype, w.dtype, f"{name} out[{idx}] dtype")
                        self.assertEqual(g.tobytes(), w.tobytes(), f"{name} out[{idx}] raw bytes")

    def test_logsumexp_runtime_extent(self):
        """One program for every extent from 0 on; at 0 the result is -inf, as PyTorch's."""
        rows_ = torch.export.Dim("n", min=0, max=16)

        class Rows(torch.nn.Module):
            def __init__(self, axis):
                super().__init__()
                self.axis = axis

            def forward(self, x):
                return torch.logsumexp(x, self.axis)

        for dtype in (torch.float32, torch.float16):
            for axis in (0, 1):
                with self.subTest(dtype=str(dtype), axis=axis):
                    body = Rows(axis)
                    program = torch.export.export(body, (torch.randn(2, 3, generator=R).to(dtype),),
                                                  dynamic_shapes=({0: rows_},))
                    name = program.graph_signature.user_inputs[0]
                    with tempfile.TemporaryDirectory() as folder:
                        with load(compile_export(program, work_dir=folder,
                                                 config=DeploymentConfig(profile="mini"))) as run:
                            for n in (2, 0, 5, 1):
                                x = (torch.randn(n, 3, generator=R) * 4).to(dtype)
                                got = plain(next(iter(run.invoke({name: numpy(x)}).outputs.values())))
                                want = plain(numpy(body(x)))
                                self.assertEqual(got.shape, want.shape, f"n = {n}")
                                np.testing.assert_array_equal(got, want, f"n = {n}")

    def test_program_forms(self):
        self.check(FORMS)

    def test_sixteen_bit_composites(self):
        # tspc compiles cross_entropy_loss through PyTorch's decomposition, which rounds differently from PyTorch's
        # eager kernel (bf16: 10.125 against 10.1875); it is checked against that decomposition below.
        self.check({k: v for k, v in SIXTEEN.items() if "cross_entropy" not in k})

    def test_sixteen_bit_decomposed(self):
        self.check({k: v for k, v in SIXTEEN.items() if any(w in k for w in ("softmax", "layer_norm", "cross_entropy"))},
                   decompose=True)


if __name__ == "__main__":
    unittest.main()
