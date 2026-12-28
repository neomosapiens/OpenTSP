"""Check every out-of-place arithmetic Tensor[] overload and all flattened uses."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import zipfile

import torch

from compiler_fx_execution import archive, run


# Derive the expected calls independently of native dispatch.
KINDS = {op: ["List", "Scalar", "ScalarList"] + ([] if op == "sub" else ["Tensor"])
         for op in ("add", "sub", "mul", "div")}
TARGETS = ["torch.ops.aten._foreach_" + op + "." + overload
           for op, overloads in KINDS.items() for overload in overloads]


class Arithmetic(torch.nn.Module):
    def forward(self, x, y, z, scalar):
        out = []
        for op, overloads in KINDS.items():
            calls = getattr(torch.ops.aten, "_foreach_" + op)
            operands = [x, y, z, y]
            for overload in overloads:
                other = dict(Scalar=2., List=[x, y, z, y], ScalarList=[3., -4., 2., 5.], Tensor=scalar)[overload]
                alpha = dict(alpha=-.5) if op in ("add", "sub") and overload in ("List", "Tensor") else {}
                result = getattr(calls, overload)(operands, other, **alpha)
                out.extend([result[3], result[2], result[0], result[1], result[0]])
        return tuple(out)


class Chain(torch.nn.Module):
    def forward(self, x, y, z, scalar):
        a = torch.ops.aten
        u = a._foreach_mul.ScalarList([x, y, z], [-0., 2., .5])
        v = a._foreach_div.Tensor([u[1], u[2], u[1]], scalar)
        w = a._foreach_sub.List(v, [y, z, y], alpha=2.)
        p = a._foreach_add.ScalarList([w[2], w[1], w[0]], [1, 2, -3])
        return (w[2], p[0], u[0], torch.reciprocal(u[0]) < 0, v[1], u[2], p[1], p[2], p[0])


class Extreme(torch.nn.Module):
    def forward(self, x, y, z, scalar):
        a = torch.ops.aten._foreach_mul.ScalarList([x, y, z], [float("inf"), -float("inf"), float("nan")])
        return a[1], a[2], a[0], a[1] < 0, a[0] > 0, a[2] != a[2]


def check(module, key, sample):
    ep = torch.export.export(module, sample, strict=False)
    blob = archive(ep)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        graph = json.loads(z.read(next(k for k in z.namelist() if k.endswith("/models/model.json"))))
    calls = [n["target"] for n in graph["graph_module"]["graph"]["nodes"]]
    if isinstance(module, Arithmetic):
        assert calls == TARGETS and len(set(calls)) == 15
    raw = blob
    for command in ([args.driver, "--format=export"], [args.opt, "--tsp-semantics", "--tsp-structure"]):
        p = subprocess.run(command, input=raw, capture_output=True)
        if p.returncode:
            return dict(id=key, stage=command[1], error=p.stderr.decode()[:220], calls=calls, matched=False)
        raw = p.stdout
    row = run(args, key, ep, sample, blob)
    row["matched"] &= calls == row["operators"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    rows = []
    for kind in (torch.float32, torch.float64):
        for name, module in (("arithmetic", Arithmetic()), ("chain", Chain()), ("extreme", Extreme())):
            values = (torch.tensor([1., -2.]), torch.tensor([[3., 4.], [-1., 2.]]),
                      torch.tensor([2., -3., 5.]), torch.tensor(2.))
            rows.append(check(module, f"{name}/{kind}", tuple(v.to(kind) for v in values)))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 6 and not failed, f"list results, optional alpha or sign changed {failed}"
