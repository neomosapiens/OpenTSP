"""Run every ATen operator that the structured inventory calls supported on the ISS and compare it with PyTorch.

The inventory is the denominator: a supported operator without a case here fails the test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import warnings

import torch
import torch.nn.functional as F

import compiler_device_execution as d
import compiler_device_fx as fx
import compiler_export_check as cec

A = torch.ops.aten


def reals(*shape, dtype=torch.float32, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed + sum(shape))).to(dtype)


def whole(*shape, low=0, high=4, dtype=torch.int64, seed=0):
    return torch.randint(low, high, shape, generator=torch.Generator().manual_seed(seed + sum(shape)), dtype=dtype)


X, Y = reals(3, 4), reals(3, 4, seed=5)
CUBE = reals(2, 3, 4)
ODD = torch.tensor([0.0, -0.0, 0.5, 1.5, 2.5, -2.5, -1.25, float("inf"), float("-inf"), float("nan"), 7.0, -7.0])
IMAGE = reals(2, 4, 7, 6)
MASK = X > 0


def updated(method, *args, **kwargs):
    """Apply an in-place method to a copy, and return the copy as well as what the method returns."""
    def run(x, *rest):
        y = x.clone()
        z = getattr(y, method)(*args, *rest, **kwargs)
        return z + 0, y
    return run


# name: (function, inputs)
CASES = {
    **{n: (getattr(torch, n), (ODD,)) for n in ("sin", "cos", "erf", "ceil", "floor", "round", "isinf", "isnan", "neg",
                                                "abs", "relu", "sigmoid", "tanh")},
    **{n: (getattr(torch, n), (X.abs() + 0.1,)) for n in ("exp", "sqrt", "rsqrt", "reciprocal", "log")},
    "sin_f16": (torch.sin, (X.half(),)),
    "cos_bf16": (torch.cos, (X.bfloat16(),)),
    "sin_f64": (torch.sin, (X.double(),)),
    "sin_int": (torch.sin, (whole(4),)),
    "round_int": (lambda x: (torch.round(x), torch.ceil(x), torch.isnan(x)), (whole(4),)),
    "round_decimals": (lambda x: (torch.round(x, decimals=2), torch.round(100 * x, decimals=-1)), (X,)),
    "gelu": (lambda x: (F.gelu(x), F.gelu(x, approximate="tanh"), F.silu(x)), (X,)),
    **{n: (getattr(torch, n), (X, Y)) for n in ("add", "sub", "mul", "div", "gt", "lt", "le", "ge", "eq", "ne",
                                                "minimum", "maximum", "logical_or", "logical_and")},
    "pow": (lambda x, y: (torch.pow(x.abs() + 0.1, y), x**2), (X, Y)),
    "remainder": (lambda x, y: (torch.remainder(x, y), torch.remainder(x, 0.75), torch.remainder(x, -0.75)), (X, Y)),
    "remainder_int": (torch.remainder, (whole(9, low=-9, high=9), torch.tensor([3, -3, 5, -5, 7, -7, 1, -1, 2]))),
    "rounded_divide": (lambda x, y: tuple(torch.div(x, d, rounding_mode=m) for m in ("floor", "trunc") for d in (y, 0.75, -0.75)), (X, Y)),
    "rounded_divide_int": (lambda x, y: tuple(torch.div(x, d, rounding_mode=m) for m in ("floor", "trunc") for d in (y, 3, -3)),
                           (whole(9, low=-9, high=9), torch.tensor([3, -3, 5, -5, 7, -7, 1, -1, 2]))),
    "rounded_divide_special": (lambda x, y: tuple(torch.div(x[:, None], y, rounding_mode=m) for m in ("floor", "trunc")),
                               (torch.tensor([0., -0., 1., -1., .1, 1e30, float("inf"), float("nan")]),
                                torch.tensor([0., -0., 1., -.3, 3e-39, -float("inf")]))),
    "number_first": (lambda x: (A.pow.Scalar(2.0, x), A.sub.Tensor(1.5, x), A.div.Tensor(2.0, x), A.mul.Tensor(3, x)), (X,)),
    "bitwise": (lambda x, y: (x & y, x | y, x ^ y, ~x, x & 3, x | 5, torch.bitwise_and(x, y), torch.bitwise_or(x, 5), torch.bitwise_xor(x, y)), (whole(6, high=64), whole(6, high=64, seed=1))),
    "bitwise_bool": (lambda x, y: (x & y, x | y, x ^ y, torch.logical_not(x), torch.logical_xor(x, y)), (MASK, Y > 0)),
    "where": (torch.where, (MASK, X, Y)),
    "clamp": (lambda x: (x.clamp(-0.5, 0.5), x.clamp_min(0.1), x.clamp_max(0.1)), (X,)),
    "to": (lambda x, n: (x.to(torch.float16), x.to(torch.int64), n.type_as(x), x.to(torch.bool), x.to(x.dtype) + 0),
           (X, whole(3))),
    "foreach": (lambda x, y: (*torch._foreach_add([x, y], 1.5), *torch._foreach_sub([x, y], [y, x]),
                              *torch._foreach_mul([x, y], [y, x]), *torch._foreach_div([x, y], 2.0)), (X, Y)),
    # Views and movement
    "view": (lambda x: (x.view(4, 3), x.reshape(-1), x.flatten(), x.unsqueeze(1).squeeze(1), x.t(), x.detach()), (X,)),
    "flatten": (lambda x: (x.flatten(1), x.flatten(0, 1), x.permute(2, 0, 1), x.transpose(0, 2)), (CUBE,)),
    "slice": (lambda x: (x.select(1, 2), x[:, 1:3], x[-2:], x.narrow(1, 1, 2), x[:, ::2]), (X,)),
    "expand": (lambda x: x.unsqueeze(1).expand(-1, 2, -1), (X,)),
    "repeat": (lambda x: (x.repeat(2, 1), x.repeat(2, 1, 3)), (X,)),
    "split": (lambda x: (*x.split(3, 1), *x.split([1, 3], 1), *x.chunk(3, 1), *x.unbind(1)), (X,)),
    "strided": (lambda x: torch.as_strided(x, (3, 2), (2, 3), 1), (X,)),
    "cat": (lambda x, y: (torch.cat([x, y]), torch.cat([x, y], -1), torch.stack([x, y], 1), torch.stack([x, y], -1)), (X, Y)),
    "copies": (lambda x: (x.clone(), x.t().contiguous(), torch.triu(x), torch.tril(x, -1), x.flip(0), x.flip((0, 1))), (X,)),
    "fill": (lambda x: (torch.zeros_like(x), torch.ones_like(x), torch.full_like(x, 2.5), torch.zeros(2, 2),
                        torch.ones(2), torch.full((2,), 1.5)), (X,)),
    "arange": (lambda x: (torch.arange(5), torch.arange(2, 11, 3), torch.arange(5, 0, -2), torch.arange(0, 1, 0.25),
                          x + 0), (X,)),
    "pad": (lambda x: (F.pad(x, (1, 2)), F.pad(x, (0, 1, 2, 0), value=1.5), F.pad(x, (-1, 1))), (X,)),
    # Contraction
    "matmul": (lambda x, y: (x @ y, torch.mm(x, y), torch.addmm(torch.ones(3, 3), x, y, beta=0.5, alpha=2.0)), (X, Y.t())),
    "batched": (lambda x, y: (torch.bmm(x, y), torch.baddbmm(torch.ones(2, 3, 3), x, y, beta=0.5, alpha=2.0),
                              torch.einsum("bij,bjk->bki", x, y)), (CUBE, reals(2, 4, 3))),
    "linear": (lambda x, w, b: (F.linear(x, w), F.linear(x, w, b)), (CUBE, reals(5, 4), reals(5))),
    # Reductions and normalization
    "reduce": (lambda x: (x.sum(1), x.sum(), x.mean((0, 2)), x.amax(1), x.amin(1, keepdim=True), x.max(), x.min(),
                          x.prod(1), x.prod()), (CUBE,)),
    "extremes": (lambda x, y: (*x.max(1), *x.min(0), x.argmax(1), x.argmin(1, keepdim=True), x.argmax(),
                               torch.max(x, y), torch.min(x, y)), (X, Y)),
    "ties": (lambda x: (x.argmax(0), x.argmin(0), *torch.sort(x, stable=True), *torch.sort(x, stable=True, descending=True)),
             (torch.tensor([2.0, 1.0, 2.0, 1.0, 3.0, 3.0]),)),
    "truth": (lambda x: (x.all(1), x.any(1, keepdim=True), x.all(), x.any()), (MASK,)),
    "truth_empty": (lambda x: (x.all(1), x.any(1)), (torch.zeros(2, 0, dtype=torch.bool),)),
    "var": (lambda x: (x.var(1), x.var(1, correction=0, keepdim=True), x.var(), *torch.var_mean(x, (1, 2))), (CUBE,)),
    "scan": (lambda x: (x.cumsum(1), x.cumprod(0)), (X,)),
    "scan_int": (lambda x: (x.cumsum(0), x.cumprod(0)), (whole(5, low=1),)),
    "softmax": (lambda x: (x.softmax(1), x.log_softmax(0), A._softmax(x, 1, False), A._log_softmax(x, 1, False)), (X,)),
    "layer_norm": (lambda x, w, b: (F.layer_norm(x, (4,)), F.layer_norm(x, (4,), w, b), F.layer_norm(x, (3, 4)),
                                    *torch.native_layer_norm(x, (4,), w, b, 1e-5)), (CUBE, reals(4), reals(4, seed=1))),
    "group_norm": (lambda x, w, b: (F.group_norm(x, 2), F.group_norm(x, 2, w, b),
                                    *torch.native_group_norm(x, w, b, 2, 4, 42, 2, 1e-5)), (IMAGE, reals(4), reals(4, seed=1))),
    "rms_norm": (lambda x, w: (F.rms_norm(x, (4,)), F.rms_norm(x, (4,), w, 1e-3)), (CUBE, reals(4))),
    "attention": (lambda q, k, v: (F.scaled_dot_product_attention(q, k, v),
                                   F.scaled_dot_product_attention(q, k, v, is_causal=True),
                                   F.scaled_dot_product_attention(q, k, v, scale=0.5)),
                  (reals(2, 3, 4), reals(2, 3, 4, seed=1), reals(2, 3, 5))),
    "attention_mask": (lambda q, k, m, a: (F.scaled_dot_product_attention(q, k, k, attn_mask=m),
                                           F.scaled_dot_product_attention(q, k, k, attn_mask=a)),
                       (reals(3, 4), reals(2, 4), torch.tensor([[True, False], [True, True], [False, True]]), reals(3, 2))),
    # Indexed access
    "embedding": (lambda w, i: (F.embedding(i, w), w.index_select(1, i[0])), (X, whole(2, 3, high=3))),
    "index": (lambda x, i: (x[i], x[:, i], x[i, :, i], x[:, i, i], x[i, i]), (CUBE, whole(3, high=2))),
    "index_broadcast": (lambda x, i, j: (x[i, j], x[:, i, j], x[i, :, j]), (reals(3, 3, 3), whole(2, 1, high=3), whole(3, low=-3, high=3))),
    "gather": (lambda x, i: (torch.gather(x, 1, i), torch.gather(x, 0, i % 3)), (X, whole(2, 3))),
    "topk": (lambda x: (*torch.topk(x, 2, 1), *torch.topk(x, 2, 0, largest=False), *torch.sort(x, 0)), (X,)),
    "scatter": (lambda x, i, s: (x.scatter(1, i, s), x.scatter(1, i, 2.5), x.scatter_add(0, i % 3, s)),
                (X, torch.tensor([[0, 2], [3, 1]]), reals(2, 3))),
    "scatter_reduce": (lambda x, i, s: (torch.scatter(x, 1, i, s, reduce="add"), torch.scatter(x, 1, i, s, reduce="multiply")),
                       (X, torch.tensor([[0, 2], [3, 1]]), reals(2, 2))),
    "index_put": (lambda x, i, v: (x.index_put((i,), v[0]), x.index_put((i,), v, accumulate=True),
                                   x.index_put((i, i), v[:, 0]), x.index_copy(1, i, v.t()[:3])),
                  (X, torch.tensor([2, 0]), reals(2, 4))),
    "region_scatter": (lambda x, s: (torch.slice_scatter(x, s, 1, 1, 3), torch.slice_scatter(x, s, 1, 0, 4, 2),
                                     torch.select_scatter(x, s[:, 0], 1, -1)), (X, reals(3, 2))),
    # Windows
    "conv1d": (lambda x, w, b: (F.conv1d(x, w, b, stride=2, padding=1), F.conv1d(x, w, padding="same"), F.conv1d(x[0], w)),
               (reals(2, 3, 7), reals(4, 3, 3), reals(4))),
    "conv2d": (lambda x, w, g: (F.conv2d(x, w, stride=(2, 1), padding=1, dilation=(1, 2)), F.conv2d(x, g, groups=2)),
               (IMAGE, reals(3, 4, 3, 3), reals(4, 2, 2, 2))),
    "conv3d": (F.conv3d, (reals(1, 2, 4, 3, 3), reals(2, 2, 2, 2, 2))),
    "convolution": (lambda x, w, t: (torch.convolution(x, w, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1),
                                     torch.convolution(x, t, None, [2, 2], [1, 1], [1, 1], True, [1, 0], 1)),
                    (IMAGE, reals(3, 4, 3, 3), reals(4, 2, 3, 3))),
    "max_pool": (lambda x: (F.max_pool2d(x, 2), F.max_pool2d(x, 3, 2, 1, ceil_mode=True), F.max_pool2d(x[0], (2, 3), 1, dilation=2)),
                 (IMAGE,)),
    "avg_pool": (lambda x: (F.avg_pool2d(x, 2), F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), F.avg_pool2d(x[0], 2, 1)), (IMAGE,)),
    "adaptive_pool": (lambda x: (F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool2d(x, (3, 4)), F.adaptive_avg_pool2d(x, (7, 2))), (IMAGE,)),
    # Updates through storage
    "add_": (updated("add_", 1.5), (X,)),
    "sub_": (updated("sub_"), (X, Y)),
    "mul_": (updated("mul_", 1.5), (X,)),
    "div_": (updated("div_", 2.0), (X,)),
    "relu_": (updated("relu_"), (X,)),
    "zero_": (updated("zero_"), (X,)),
    "fill_": (updated("fill_", 1.5), (X,)),
    "copy_": (updated("copy_"), (X, Y)),
    "detach_": (updated("detach_"), (X,)),
    "scatter_": (updated("scatter_", 1, torch.tensor([[0, 2], [3, 1]]), 2.5), (X,)),
    "scatter_add_": (updated("scatter_add_", 1, torch.tensor([[0, 2], [3, 1]])), (X, reals(2, 2))),
    "index_put_mask": (lambda x, m, v: (x.index_put((m,), v[0, 0]), x.index_put((m,), v[0, :1], accumulate=True),
                                        x.index_put((m[:, 0],), v[0]), x.index_put((m[:, 0],), v[:1])),
                       (X, MASK, reals(2, 4))),
    "index_put_": (updated("index_put_", (torch.tensor([2, 0]),)), (X, reals(2, 4))),
    "index_copy_": (updated("index_copy_", 0, torch.tensor([2, 0])), (X, reals(2, 4))),
}
# Results whose size depends on the data: the public extent and the capacity that the compiler has to reserve.
SIZED = {
    "nonzero": (torch.nonzero, (MASK,), {0: ([-1, 2], 24)}),
    "masked_select": (lambda x, m: torch.masked_select(x, m), (X, MASK), {0: ([-1], 12)}),
    "index_mask": (lambda x, m: x[m], (X, MASK), {0: ([-1], 12)}),
    "index_columns": (lambda x, m: x[:, m], (X, MASK[0]), {0: ([3, -1], 12)}),
    "index_planes": (lambda x, m: x[m], (reals(3, 4, 2), MASK), {0: ([-1, 2], 24)}),
    "index_rows": (lambda x, m: x[m], (X, torch.tensor([True, False, True])), {0: ([-1, 4], 12)}),
}
# The runtime faults that the program of a case declares, because an index or a shape is an operand there. The test
# compares the whole interface, so a fault that appears or disappears fails. "name/form" stands for one form alone.
INDEX, SHAPE = {"index_out_of_range": 1}, {"invalid_shape": 2}
FAULTS = {
    **dict.fromkeys(("embedding", "index", "index_broadcast", "gather", "scatter", "scatter_reduce", "scatter_",
                     "scatter_add_", "index_put", "index_put_", "index_copy_", "max_pool/core"), INDEX),
    **dict.fromkeys(("masked_select", "index_mask", "index_columns", "index_planes", "index_rows", "arange", "extremes",
                     "ties", "group_norm", "topk", "copies/core", "attention/core"), SHAPE),
    **dict.fromkeys(("strided", "region_scatter"), {**INDEX, **SHAPE}),
}
# Applications that have no tensor result, checked where they guard or size another one.
SYMBOLIC = {"_assert_async", "_assert_scalar", "_local_scalar_dense", "item", "scalar_tensor", "size", "sym_numel",
            "sym_size", "sym_constrain_range_for_size", "lift_fresh_copy", "alias", "_to_copy", "_unsafe_view"}


class Case(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args):
        return self.function(*args)


def build(only=None):
    population, seen = [], set()
    for name, (function, inputs, *sized) in {**CASES, **SIZED}.items():
        if only and name not in only:
            continue
        module = Case(function)
        for form in ("export", "core"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                program = torch.export.export(module, inputs, strict=False)
                if form == "core":
                    program = program.run_decompositions()
            seen.update(str(n.target).split(".")[1] for n in program.graph.nodes
                        if n.op == "call_function" and str(n.target).startswith("aten."))
            feeds, roles = fx.export_feeds(program, inputs)
            expected, _ = fx.check_outputs({}, module(*inputs))
            call = dict(label="values", inputs=feeds, input_roles=roles, expected=expected)
            if faults := FAULTS.get(f"{name}/{form}", FAULTS.get(name)):
                call.update(required_status=0, codes={"success": 0, **faults})
            if sized:
                call["dynamic"] = sized[0]
            population.append((f"{name}/{form}", cec.archive(program), dict(calls=[call])))
    return population, seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    inventory = json.loads(subprocess.check_output([args.driver, "--structured-inventory"]))["accounting"]["export"]
    supported = {k.split(".")[3] for k, v in inventory.items()
                 if k.startswith("torch.ops.aten.") and v["status"] == "supported"}
    population, seen = build(args.only)
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for group in pool.map(lambda c: fx.run_fx_case(args, c), population):
            rows += group
            for row in group:
                if "failure" in row:
                    print(row["id"], row["failure"].splitlines()[-1][:300], flush=True)
    failed = [r for r in rows if "failure" in r]
    uncovered = sorted(supported - seen - SYMBOLIC)
    args.report.write_text(json.dumps(dict(rows=rows, uncovered=uncovered), indent=2) + "\n")
    print(f"{len(rows) - len(failed)}/{len(rows)} runs match PyTorch, {len(supported)} supported operators, no case: {uncovered}")
    if not args.only:
        assert {r["id"] for r in rows} == {f"{n}/{p}/{m}" for n, _, _ in population for p in d.PROFILES
                                           for m in ("mandatory", "selected")}
        assert not failed and not uncovered
