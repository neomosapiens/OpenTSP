"""PyTorch programs against PyTorch: the public `compile_fx` and `compile_export`, run on the ISS."""

import io
from pathlib import Path
import tempfile
import unittest

import ml_dtypes
import numpy as np
import torch

from tspc import fx
from tspc.contracts import CompilationError, DeploymentConfig
from tspc.deployment import load
from tspc.pipeline import compile_export, compile_fx, compile_stablehlo

R = torch.Generator().manual_seed(0)


def f(*shape):
    return torch.randn(*shape, generator=R)


A, B, SQ = f(2, 3), f(4, 3), f(3, 3)
N = torch.arange(6, dtype=torch.int32).reshape(2, 3) - 2
X, Y = torch.tensor([-7, -6, -1, 0, 1, 6, 7]).reshape(-1, 1), torch.tensor([-3, -2, 2, 3, 7])
SPECIAL = torch.tensor([0., -0., 1., -1., .1, -.3, 1e30, 3e-39, float("inf"), -float("inf"), float("nan")])

FACTORS = {
    "permute_identity": (lambda a, b: a @ b.permute(0, 1), SQ, f(3, 3)),
    "permute_swap": (lambda a, b: a @ b.permute(-1, 0), A, B),
    "both_operands": (lambda a: a.t() @ a.t(), SQ),
    "addmm": (lambda c, a, b: torch.addmm(c, a, b, beta=.5, alpha=2), f(2, 4), A, f(3, 4)),
    "addmm_no_bias": (lambda c, a, b: torch.addmm(c, a, b, beta=0), f(2, 4), A, f(3, 4)),
    "sum_bool": (lambda a: (a > 0).sum(1), A),
    "sum_int32": (lambda a: a.sum(1), N),
    "sum_dtype": (lambda a: a.sum(1, dtype=torch.float32), N),
}
OPERATORS = {
    **FACTORS,
    "sum_all": (lambda a: a.sum(), A),
    "number_minus": (lambda a: 1 - a, A),
    "integer_minus": (lambda a: 3 - a, N),
    "rsub_alpha": (lambda a: torch.rsub(a, 1.5, alpha=2), A),
    "number_over": (lambda a: 2. / a, A),
    "number_power": (lambda a: 2. ** a, A),
    "constant": (lambda a: a + torch.tensor([1., 2., 3.]), A),
    "scalar_constant": (lambda a: torch.tensor(2.) - a, A),
    "matrix_T": (lambda a, b: a @ b.T, A, B),
    "masked_fill": (lambda a: a.masked_fill(a > 0, -5.), A),
    "logsumexp": (lambda a: torch.logsumexp(a, 1), A),
    "slice_negative": (lambda a: a[:, -2:], A),
    **{f"divide_{mode}_{str(t)[6:]}": (lambda a, b, mode=mode: torch.div(a, b, rounding_mode=mode), X.to(t), Y.to(t))
       for mode in ("floor", "trunc") for t in (torch.int8, torch.int16, torch.int32, torch.int64)
       + (torch.float16, torch.bfloat16, torch.float32, torch.float64)},
    "divide_uint8": (lambda a, b: torch.div(a, b, rounding_mode="floor"), X.abs().to(torch.uint8) * 30, Y.abs().to(torch.uint8)),
    "divide_special": (lambda a, b: torch.div(a, b, rounding_mode="floor"), SPECIAL.reshape(-1, 1), SPECIAL),
    "divide_number": (lambda a: torch.div(a, 3, rounding_mode="floor"), N),
    "layer_norm": (lambda a: torch.nn.functional.layer_norm(a, (3,)), A),
    "attention": (lambda a: torch.nn.functional.scaled_dot_product_attention(a, a, a), f(1, 3, 4)),
}


def no_grad_scope(x):
    with torch.no_grad():
        y = torch.cos(x * 2.)
    return x + y


def array(x):
    if x.dtype == torch.bfloat16:
        return x.float().numpy().astype(ml_dtypes.bfloat16)
    return x.numpy()


class Step(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, *args):
        return self.f(*args)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 4)
        self.register_buffer("scale", torch.tensor(1.5))
        self.register_buffer("shift", torch.arange(4, dtype=torch.bfloat16), persistent=False)

    def forward(self, x):
        return self.linear(x) * self.scale + self.shift.float()


class Export(unittest.TestCase):
    def compare(self, bundle, feeds, want):
        with load(bundle) as program:
            got, = program.invoke({k: array(v) for k, v in feeds.items()}).outputs.values()
        if want.dtype == torch.bfloat16:
            got, want = got.astype(np.float32), want.float()
        want = want.detach().numpy()
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
        if want.dtype.kind == "f":
            zero = want == 0
            np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(want[zero]))
            np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6)
        else:
            np.testing.assert_array_equal(got, want)

    def specs(self, args):
        return [(f"x{i}", list(a.shape), fx.DT[a.dtype], "data") for i, a in enumerate(args)]

    def test_01_operators(self):
        for name, (step, *args) in OPERATORS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                specs = self.specs(args)
                bundle = compile_fx(Step(step), specs, args, work_dir=folder, config=DeploymentConfig(profile="mini"))
                self.compare(bundle, {s[0]: a for s, a in zip(specs, args)}, step(*args))

    def test_02_serving_emitter_keeps_every_argument(self):
        for name, (step, *args) in FACTORS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                specs = self.specs(args)
                text = fx.module(Step(step), specs, args)
                bundle = compile_stablehlo(
                    text, output_names=["y"], work_dir=folder, config=DeploymentConfig(profile="mini"))
                self.compare(bundle, {s[0]: a for s, a in zip(specs, args)}, step(*args))

    def test_03_program_with_a_gradient_scope(self):
        program = torch.export.export(Step(no_grad_scope), (A,))
        self.assertTrue(any("set_grad" in str(n.target) for n in program.graph.nodes))
        with tempfile.TemporaryDirectory() as folder:
            bundle = compile_export(program, work_dir=folder, config=DeploymentConfig(profile="mini"))
            self.compare(bundle, {program.graph_signature.user_inputs[0]: A}, no_grad_scope(A))

    def test_04_program_archive_bytes_and_path(self):
        net = Net()
        program = torch.export.export(net, (A,))
        archive = io.BytesIO()
        torch.export.save(program, archive)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "net.pt2"
            path.write_bytes(archive.getvalue())
            for i, source in enumerate((program, archive.getvalue(), path)):
                with self.subTest(type(source).__name__):
                    bundle = compile_export(source, output_names=["y"], work_dir=Path(folder) / str(i),
                                            config=DeploymentConfig(profile="mini"))
                    self.compare(bundle, {"x": A}, net(A))

    def test_05_requests_that_do_not_fit(self):
        program = torch.export.export(Net(), (A,))
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(CompilationError, "ConflictingConstraints"):
                compile_export(program, work_dir=folder, config=DeploymentConfig(profile="mini", route="kernel"))
            with self.assertRaises(TypeError):
                compile_export(Net(), work_dir=folder)
            with self.assertRaisesRegex(ValueError, "declared"):
                compile_fx(Net(), [("x", [2, 4], "f32", "data")], (A,), work_dir=folder)


if __name__ == "__main__":
    unittest.main()
