"""Specialize variable shapes across ordinary StableHLO and export graphs."""
import argparse
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

import compiler_shape_check as check


HLO = """module {
  func.func @main(%x: tensor<?x?xf32>, %w: tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xi1>) {
    %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    %b = stablehlo.transpose %a, dims = [1, 0] : (tensor<?x?xf32>) -> tensor<?x?xf32>
    %c = stablehlo.concatenate %b, %b, dim = 1 : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xf32>
    %d = stablehlo.negate %c : tensor<?x?xf32>
    %e = stablehlo.compare GT, %c, %d, FLOAT : (tensor<?x?xf32>, tensor<?x?xf32>) -> tensor<?x?xi1>
    return %d, %e : tensor<?x?xf32>, tensor<?x?xi1>
  }
}"""


class Projection(torch.nn.Module):
    def forward(self, x, weight):
        a = x @ weight
        b = a.permute(1, 0)
        c = torch.cat([b, b], dim=1)
        d = -c
        return d, c > d, c.reshape(-1)


def project():
    dims = [torch.export.Dim(label, min=2, max=13) for label in ("rows", "columns")]
    ep = torch.export.export(Projection(), (torch.ones(4, 3), torch.ones(3, 7)),
                             dynamic_shapes=({0: dims[0]}, {1: dims[1]}))
    buf = io.BytesIO()
    torch.export.save(ep, buf)
    return buf.getvalue(), ep.module()


def main():
    hlo = subprocess.check_output([args.driver, "--format=stablehlo"], input=HLO.encode()).decode()
    blob, eager = project()
    exported = subprocess.check_output([args.driver, "--format=export"], input=blob).decode()
    for m, k, n in ((0, 3, 5), (1, 0, 3), (2, 3, 2), (4, 3, 7), (10, 3, 5), (13, 3, 13)):
        x, w = np.zeros((m, k), np.float32), np.zeros((k, n), np.float32)
        a = x @ w
        b = a.T
        c = np.concatenate([b, b], axis=1)
        values = [x, w, a, b, c, -c, c > -c]
        shapes = {i: list(v.shape) for i, v in enumerate(values)}
        inputs = [(0, shapes[0]), (1, shapes[1])]
        check.compare(f"stable-{m}-{k}-{n}", hlo, inputs, shapes)
        if m >= 2:
            outputs = eager(torch.from_numpy(x), torch.from_numpy(w))
            shapes[len(shapes)] = list(c.reshape(-1).shape)
            assert [list(v.shape) for v in outputs] == [shapes[i] for i in (5, 6, 7)]
            check.compare(f"export-{m}-{n}", exported, inputs, shapes)
    for k in (0, 2, 4):
        check.compare(f"bad-dot-{k}", hlo, [(0, [3, 3]), (1, [k, 2])], None, "incompatible StableHLO shapes")
    args.report.write_text(json.dumps(check.rows, indent=2) + "\n")
    bad = [r["id"] for r in check.rows if not r["matched"]]
    if bad or len(check.rows) != 13:
        raise AssertionError(f"{len(bad)} inconsistent exported or StableHLO shape observations: {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    args.historical = False
    check.args, check.rows = args, []
    main()
