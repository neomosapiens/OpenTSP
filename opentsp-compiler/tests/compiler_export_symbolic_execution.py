"""Compare symbolic Python arithmetic on runtime extents through scalar tensors."""
import argparse
import json
from pathlib import Path

import torch

import compiler_export_graph_execution as graph


class Symbols(torch.nn.Module):
    def forward(self, x, y):
        a, b = x.shape[0], y.shape[0]
        values = (a / b, (a - b) // b, (a - b) % b, a ** 2, a <= b, a < b, a >= b, a > b,
                  a == b, a != b, (a < b) & (b < 5), (a > b) | (b > 4))
        tensors = tuple(torch.scalar_tensor(v, dtype=torch.float64) for v in values)
        return (a, b, -a, a + b, a - b, a * b, *tensors, tensors[4])


class Split(torch.nn.Module):
    def forward(self, x):
        a, b, c = torch.split(x, [1, 0, 4], dim=-1)
        d, e = torch.unbind(c, dim=0)
        l, r = torch.split(c, 2, dim=-1)
        minimum, first = torch.min(d, -1)
        maximum, second = torch.max(e, -1, keepdim=True)
        return e, minimum, first, maximum, second, c, a, b, d, l, r, e


def cases():
    def data(a, b):
        return torch.ones(a, 2), torch.ones(b, 7)
    ep = torch.export.export(Symbols(), data(4, 3), strict=False, dynamic_shapes=(
        {0: torch.export.Dim("n", min=2, max=8)}, {0: torch.export.Dim("m", min=2, max=8)}))
    ops = {n.target.__name__ for n in ep.graph.nodes if n.op == "call_function" and n.target.__module__ == "_operator"}
    assert ops == set("add sub mul truediv floordiv mod pow le lt ge gt eq ne and_ or_ neg".split()), ops
    for a, b in ((2, 8), (3, 4), (4, 4), (7, 3), (8, 2)):
        yield graph.check(f"symbol/{a}/{b}", ep, data(a, b))
    x = torch.tensor([[0., 3., -7., -7., 1.], [1., 3., 4., 4., 2.]])
    ep = torch.export.export(Split(), (x,), strict=False)
    for i, feed in enumerate((x, torch.zeros_like(x), x.flip(-1), torch.full_like(x, float("nan")))):
        yield graph.check(f"views/{i}", ep, (feed,))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report", "evaluator"):
        p.add_argument("--" + k, required=True)
    graph.args = p.parse_args()
    rows = list(cases())
    Path(graph.args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 9 and not failed, f"runtime scalar or multi-result observations lost {failed}"
