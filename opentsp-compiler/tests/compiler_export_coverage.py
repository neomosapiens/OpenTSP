"""Track every concrete overload from the historical FX lowering surface."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import torch

from compiler_export_check import archive


HISTORICAL = """_log_softmax.default _softmax.default _to_copy.default _unsafe_view.default abs.default
add.Scalar add.Tensor addmm.default alias.default amax.default bitwise_not.default bmm.default cat.default
clamp.default clamp_max.default clamp_min.default clone.default contiguous.default detach.default div.Scalar
div.Tensor eq.Scalar eq.Tensor exp.default expand.default full.default full_like.default ge.Scalar ge.Tensor
gt.Scalar gt.Tensor le.Scalar le.Tensor log.default logical_not.default lt.Scalar lt.Tensor maximum.default
mean.dim minimum.default mm.default mul.Scalar mul.Tensor ne.Scalar ne.Tensor neg.default ones_like.default
permute.default pow.Tensor_Scalar reciprocal.default relu.default reshape.default rsqrt.default select.int
sigmoid.default slice.Tensor sqrt.default squeeze.default squeeze.dim squeeze.dims sub.Scalar sub.Tensor
sum.dim_IntList t.default tanh.default unsqueeze.default view.default where.self zeros_like.default""".split()


class Matrix(torch.nn.Module):
    def forward(self, x, y, flags, volume):
        aten = torch.ops.aten
        out = []
        for name in ("add", "sub", "mul", "div", "eq", "ge", "gt", "le", "lt", "ne"):
            out.extend([getattr(aten, name).Tensor(x, y), getattr(aten, name).Scalar(x, 2)])
        for name in ("abs", "alias", "clone", "detach", "exp", "log", "neg", "ones_like",
                     "reciprocal", "relu", "rsqrt", "sigmoid", "sqrt", "t", "tanh", "zeros_like"):
            out.append(getattr(aten, name).default(x))
        out.extend([
            aten._log_softmax.default(x, 1, False), aten._softmax.default(x, 1, False),
            aten._to_copy.default(x, dtype=torch.float16), aten._unsafe_view.default(x, [4]),
            aten.addmm.default(x, x, y), aten.amax.default(x, [1]), aten.bitwise_not.default(flags),
            aten.bmm.default(volume, volume), aten.cat.default([x, y, x], 1), aten.clamp.default(x, 1, 3),
            aten.clamp_max.default(x, 2), aten.clamp_min.default(y, 2),
            aten.contiguous.default(aten.t.default(y)), aten.expand.default(x, [3, 2, 2]),
            aten.full.default([2, 3], 1.5), aten.full_like.default(y, 2.5), aten.logical_not.default(flags),
            aten.maximum.default(x, y), aten.mean.dim(x, [1]), aten.minimum.default(x, y),
            aten.mm.default(x, y), aten.permute.default(volume, [1, 2, 0]), aten.pow.Tensor_Scalar(x, 2),
            aten.reshape.default(x, [4]), aten.select.int(x, 0, 0), aten.slice.Tensor(x, 1, 0, 1),
            aten.squeeze.default(volume), aten.squeeze.dim(volume, 0), aten.squeeze.dims(volume, [0]),
            aten.sum.dim_IntList(x, [1]), aten.unsqueeze.default(x, 0), aten.view.default(x, [4]),
            aten.where.self(flags, x, y)])
        return tuple(out)


def capture():
    x = torch.arange(1., 5.).reshape(2, 2)
    return torch.export.export(Matrix(), (x, x.flip(0), x > 2, x[None].clone()), strict=False)


def targets(ep):
    return [str(n.target).removeprefix("aten.") for n in ep.graph.nodes if n.op == "call_function"]


def edges(program):
    values, uses = {}, []
    for n in program.graph.nodes:
        if n.op != "placeholder":
            use = []
            torch.fx.map_arg((n.args, n.kwargs), lambda arg: use.append(values[arg]))
            uses.append(use)
        values[n] = len(values)
    return uses


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    ep = capture()
    calls = targets(ep)
    assert len(set(HISTORICAL)) == 69 and Counter(calls) == Counter([*HISTORICAL, "t.default"])
    orders = edges(ep)
    blob = archive(ep)
    src = subprocess.run([args.driver, "--format=export"], input=blob, capture_output=True)
    result = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=src.stdout,
                            capture_output=True) if src.returncode == 0 else src
    text = result.stdout.decode()
    actual = re.findall(r'operator = "torch\.ops\.aten\.([^"]+)"', "\n".join(text.splitlines()[1:]))
    graph = re.search(r'tsp\.graph = \{.*?uses = \[(.*?)\]', text)
    uses = [list(map(int, row.split(", "))) if row else []
            for row in re.findall(r"array<i64(?:: ([^>]+))?>", graph[1])] if graph else []
    ok = not result.returncode and calls == actual and orders == uses
    row = dict(id="historical-fx", expected=calls, actual=actual, edges=orders, observed=uses,
               error=result.stderr.decode(errors="replace")[:320], matched=ok)
    args.report.write_text(json.dumps([row], indent=2) + "\n")
    if not ok:
        raise AssertionError(f"missing overloads {sorted(set(calls)-set(actual))[:4]} or changed FX edges {row['error'][:105]}")
