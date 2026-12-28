"""Check equalities beyond the argument list and exact affine inversion."""
import argparse
import io
import json
from pathlib import Path
import subprocess

from onnx import helper as h
import torch

import compiler_shape_check as check
from compiler_onnx_import_check import model, tensor


class Affine(torch.nn.Module):
    def forward(self, data, tail):
        return data.relu(), -tail


def affine():
    n = torch.export.Dim("length", min=2, max=12)
    ep = torch.export.export(Affine(), (torch.ones(7, 2), torch.ones(5, 2)),
                             dynamic_shapes=({0: 2 * n + 1}, {0: 2 * n - 1}))
    blob = io.BytesIO()
    torch.export.save(ep, blob)
    return subprocess.check_output([args.driver, "--format=export"], input=blob.getvalue()).decode()


def main():
    ir = affine()
    check.compare("non-integral", ir, [(0, [8, 2])], None, "nonintegral affine")
    check.compare("wrong-joint-root", ir, [(1, [7, 2]), (0, [7, 2])], None, "conflicting affine",
                  ["input 0 axis 0", "input 1 axis 0"])
    check.compare("below-domain", ir, [(0, [3, 2])], None, "bounds")
    for root in (2, 3, 8, 12):
        dims = {i: [2 * root + (1 if i % 2 == 0 else -1), 2] for i in range(4)}
        for ordinal in (0, 1):
            check.compare(f"affine-{root}-{ordinal}", ir, [(ordinal, dims[ordinal])], dims)
    check.compare("pending-affine", ir, [], {i: [-1, 2] for i in range(4)}, markers=['"affine"'])

    # y is a public bypass. Its global symbol also constrains the result of a
    # different input's identity. Binding either argument must reach both.
    for middle in (False, True):
        calls = [h.make_node("Identity", ["x"], ["r"])]
        info = tensor("r", ["M", 2])
        if middle:
            calls.append(h.make_node("Identity", ["r"], ["z"]))
        source = model(calls, [tensor("x", ["N", 2]), tensor("y", ["M", 2])],
                       [tensor("z", [None, 2]) if middle else info, tensor("y", ["M", 2])])
        if middle:
            source.graph.value_info.append(info)
        ir = check.import_model(source)
        for ordinal in (0, 1):
            check.compare(f"global-{middle}-{ordinal}", ir, [(ordinal, [9, 2])],
                          {i: [9, 2] for i in range(3 + int(middle))})
        check.compare(f"global-conflict-{middle}", ir, [(0, [1, 2]), (1, [3, 2])], None, "symbol M")
    args.report.write_text(json.dumps(check.rows, indent=2) + "\n")
    failures = [r["id"] for r in check.rows if not r["matched"]]
    if failures:
        raise AssertionError(f"unresolved or mistaken affine and global bindings: {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    args.historical = False
    check.args = args
    check.rows = []
    main()
