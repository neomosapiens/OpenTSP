"""Eager observed alias identity, including layout-dependent reshape copies."""
import argparse
import io
import json
from pathlib import Path
import re

import torch
from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor


class Change(torch.nn.Module):
    def __init__(self, rank, flatten):
        super().__init__()
        self.flatten = flatten
        self.register_buffer("acc", torch.arange(3*rank, dtype=torch.float32).reshape(rank, 3))

    def forward(self, x):
        alias = self.acc.permute(1, 0)
        target = alias.reshape(-1) if self.flatten else alias
        before = target.clone()
        target.add_(x)
        middle = self.acc.clone()
        self.acc.sub_(middle)
        return before, middle, target, alias, self.acc


def exercise(n, flatten):
    values = torch.arange(3*n, dtype=torch.float32).reshape(3, n)
    if flatten:
        values = values.flatten()
    exported = torch.export.export(Change(n, flatten), (values,))
    buf = io.BytesIO()
    torch.export.save(exported, buf)
    ir, bc = binary(args, buf.getvalue(), "export")
    match = re.search(r"state_accesses = \[(.*?)\]", ir)
    accesses = [list(map(int, item.split(", "))) for item in re.findall(r"array<i64: (.*?)>", match[1])]
    changes = [(slot, a, b) for _, slot, resource, a, b in accesses if resource == 0 and a != b]
    for i, delta in enumerate((values + 3, -values - 11)):
        ref = Change(n, flatten)
        initial = ref.acc.clone()
        alias = ref.acc.permute(1, 0)
        target = alias.reshape(-1) if flatten else alias
        shared = target.untyped_storage().data_ptr() == ref.acc.untyped_storage().data_ptr()
        outputs = ref(delta)
        first, middle, *_ = outputs
        steps = [initial.permute(1, 0), *([first] if flatten else []), first, first+delta, middle, ref.acc]
        versions = [(0, 0, 1), (0, 1, 2)] if shared else [(0, 0, 1)]
        expected = dict(outputs=[tensor(t.numpy()) for t in outputs], trace=[[tensor(t.numpy())] for t in steps],
                        state=[dict(input=0, version=len(versions), tensor=tensor(ref.acc.numpy()))])
        run = invoke(args, bc, [initial.numpy(), delta.numpy()])
        actual = {}
        if not run.returncode:
            data = json.loads(run.stdout)
            actual = dict(outputs=data["outputs"], state=data.get("state"), trace=[r["results"] for r in data["trace"]])
        rows.append(dict(id=f"{n}-{flatten}-{i}", **evidence(run, bc, [initial.numpy(), delta.numpy()]),
                         shared=shared, expected=digest(expected), actual=digest(actual),
                         expected_versions=versions, actual_versions=changes, error=run.stderr.decode()[:240],
                         matched=changes == versions and actual == expected))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for n in (1, 2, 7):
        for flatten in (False, True):
            exercise(n, flatten)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 12:
        raise AssertionError(f"{len(bad)} incorrect storage aliases or version histories: {bad}")
