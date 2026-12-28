"""Observe destination aliasing and write versions for dispatcher out arguments."""
import argparse
import json
from pathlib import Path
import subprocess

import torch

from compiler_export_check import archive
from compiler_export_graph_execution import Capture, encode
from compiler_ir_evaluation import digest
from compiler_structured_execution import execute, lower


class Destinations(torch.nn.Module):
    def forward(self, x, storage, z):
        a = torch.ops.aten
        before = z.clone()
        one = a.scalar_tensor.out(x.shape[0], out=z)
        saved = one.clone()
        two = a.scalar_tensor.out(x.shape[0] + 1, out=z)
        view = storage.transpose(0, 1)
        write = a.sub.out(x, x, alpha=2, out=view)
        prior = storage.clone()
        last = a.add.out(x, write, alpha=-1, out=view)
        return before, saved, one, two, z, last, prior, storage, write, x


class Extreme(torch.nn.Module):
    def forward(self, x, out, indices):
        values, locs = torch.ops.aten.max.dim_max(x, -1, max=out, max_values=indices)
        return indices, values, out, locs, values, x


def trial(key, program, data, writes):
    # Snapshot every call before any later update to the same storage.
    inputs = [v.clone() for v in data]
    ref = Capture(program)
    out = [encode(v) for v in ref.run(*inputs)]
    actual_state = [dict(input=i, version=version, tensor=encode(inputs[i])) for i, version in writes]
    code = lower(args, archive(program), "export")
    row = dict(id=key, expected=digest([ref.rows, out, actual_state]), operators=[v["op"] for v in ref.rows],
               versions=writes, matched=True)
    for mode in ("mandatory", "selected"):
        proc, d = execute(args, code, [v.numpy() for v in data], mode)
        if proc.returncode:
            row["matched"] = False
            row[mode] = dict(exit=proc.returncode, error=proc.stderr.decode()[:190])
            continue
        trace = [{k: r[k] for k in ("op", "results")} for r in d["trace"]]
        transitions = [r for r in d["events"] if r["access"][-2] != r["access"][-1]]
        expected = [(i, j, j + 1) for i, v in writes for j in range(v)]
        observed = [tuple(e["access"][-3:]) for e in transitions]
        state = [s for s in d["state"] if s["version"]]
        ok = (d["level"] == 1 and d["mode"] == mode and trace == ref.rows and out == d["outputs"] and
              state == actual_state and sorted(expected) == sorted(observed) and
              all(mode == "selected" or not v["optional"] and v["provider"] == "mandatory" for v in d["dispatch"]))
        row[mode] = dict(exit=0, observed=digest([trace, d["outputs"], state]), transitions=observed, valid=ok)
        row["matched"] &= ok
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    def feeds(n):
        return torch.arange(n * 3, dtype=torch.float32).reshape(n, 3), torch.ones(3, n), torch.tensor(-1.)
    dim = torch.export.Dim("rows", min=2, max=8)
    ep = torch.export.export(Destinations(), feeds(4), dynamic_shapes=({0: dim}, {1: dim}, {}), strict=False)
    rows = [trial(f"repeated/{n}", ep, feeds(n), [(1, 2), (2, 2)]) for n in (2, 4, 7, 8)]
    x = torch.tensor([[1., 7., 7.], [-2., -1., -7.]])
    inputs = (x, torch.zeros(2), torch.zeros(2, dtype=torch.int64))
    ep = torch.export.export(Extreme(), inputs, strict=False)
    rows.append(trial("pair", ep, inputs, [(1, 1), (2, 1)]))
    inventory = json.loads(subprocess.check_output([args.driver, "--structured-inventory"]))["export"]
    actual = [inventory[f"torch.ops.aten.scalar_tensor.{k}"] for k in ("default", "out")]
    rows.append(dict(id="independent-routes", observed=actual, matched=actual == ["result", "write-version"]))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    assert not bad, f"lost output alias, storage write or version {bad}"
