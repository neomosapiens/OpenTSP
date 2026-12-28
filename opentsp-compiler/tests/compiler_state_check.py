"""Reconcile mutable and functional torch.export state with eager histories."""
import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor


class Counter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acc", torch.tensor([3., -2.]))

    def forward(self, x):
        before = self.acc.clone()
        self.acc.add_(x)
        middle = self.acc.clone()
        self.acc.sub_(before)
        return before, middle, self.acc, self.acc + x


class InputCounter(torch.nn.Module):
    def forward(self, state, x):
        before = state.clone()
        state.add_(x)
        middle = state.clone()
        state.sub_(before)
        return before, middle, state, state + x


class Aliased(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acc", torch.tensor([[2., 3.], [-1., 9.]]))

    def forward(self, x):
        flat = self.acc.view(-1)
        before = self.acc.clone()
        # The in-place result is unused. The original matrix is a live alias.
        flat.add_(x)
        return before, self.acc, self.acc + x.reshape(2, 2)


class OrderedWrite(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acc", torch.tensor([3.0, -2.0]))

    def forward(self, x, y):
        self.acc.add_(x)
        self.acc.mul_(y)
        return self.acc.clone()


class ReorderedWrite(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("acc", torch.tensor([3.0, -2.0]))

    def forward(self, x, y):
        self.acc.mul_(y)
        self.acc.add_(x)
        return self.acc.clone()


def behavioral_reorder_control():
    x = torch.tensor([2.0, 5.0])
    y = torch.tensor([4.0, -3.0])
    results = {}
    for label, cls in (("ordered", OrderedWrite), ("reordered", ReorderedWrite)):
        mod = cls()
        ep = torch.export.export(mod, (x, y), strict=False)
        blob = io.BytesIO()
        torch.export.save(ep, blob)
        ir_text, bc = binary(args, blob.getvalue(), "export")
        ir1_bc = subprocess.check_output([args.opt, "--tsp-structure", "--emit-bytecode"], input=bc)
        state = np.array([3.0, -2.0], dtype=np.float32)
        eager = cls()
        eager_out = eager(x, y).numpy()
        with tempfile.TemporaryDirectory() as tmp:
            feeds_path = Path(tmp) / "feeds.json"
            feeds_path.write_text(json.dumps([tensor(state), tensor(x.numpy()), tensor(y.numpy())]))
            p0 = subprocess.run([args.evaluator, str(feeds_path), "."], input=bc, capture_output=True, check=True)
            p1 = subprocess.run([args.evaluator, str(feeds_path), "."], input=ir1_bc, capture_output=True, check=True)
        d0 = json.loads(p0.stdout)
        d1 = json.loads(p1.stdout)
        if d0["state"] != d1["state"] or d0["outputs"] != d1["outputs"]:
            raise AssertionError(f"IR-0 vs IR-1 state divergence for {label}")
        if d0["outputs"][0] != tensor(eager_out) or d0["state"][0]["tensor"] != tensor(eager_out):
            raise AssertionError(f"eager mismatch for {label}")
        results[label] = (d0["state"][0]["tensor"], d0["trace"])
    if results["ordered"][0] == results["reordered"][0] or results["ordered"][1] == results["reordered"][1]:
        raise AssertionError("reordering non-commuting writes failed to alter state/trace behaviorally")


def mutation(text, rows):
    # A stale read still names the correct value, type, dimensions and slot.
    for i, (node, slot, resource, before, after) in enumerate(rows):
        if before == after and before:
            target = f"array<i64: {node}, {slot}, {resource}, {before}, {after}>"
            assert text.count(target) == 1
            corrupt = text.replace(target, f"array<i64: {node}, {slot}, {resource}, 0, 0>")
            p = subprocess.run([args.opt], input=corrupt, capture_output=True, text=True)
            return p.returncode == 1 and "stale semantic facts" in p.stderr
    return False


def exercise(case, functional):
    view = case is Aliased
    values = torch.arange(4 if view else 2, dtype=torch.float32)
    example = (torch.tensor([3., -2.]), values) if case is InputCounter else (values,)
    program = torch.export.export(case(), example)
    if functional:
        program = program.run_decompositions({})
    blob = io.BytesIO()
    torch.export.save(program, blob)
    ir, bc = binary(args, blob.getvalue(), "export")
    if view:
        expected = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [2, 0, 0, 0, 1],
                    [4, 0, 0, 1, 1], [5, 1, 0, 1, 1]]
    elif functional:
        expected = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [5, 0, 0, 0, 1]]
    else:
        expected = [[0, 0, 0, 0, 0], [1, 0, 0, 0, 1], [2, 0, 0, 1, 1], [3, 0, 0, 1, 2],
                    [4, 0, 0, 2, 2], [5, 2, 0, 2, 2]]
    match = re.search(r'state_accesses = \[(.*?)\]', ir)
    actual = [] if not match else [list(map(int, item.split(", ")))
                                  for item in re.findall(r"array<i64: (.*?)>", match[1])]
    controls = actual == expected and (functional or mutation(ir, actual))
    eager = case()
    if case is InputCounter:
        eager.acc = torch.tensor([3., -2.])
    state = eager.acc.clone().numpy()
    for n, x in enumerate((values + 5, -values, values * 7 - 3)):
        before = eager.acc.clone()
        middle = before + x.reshape(before.shape)
        result = eager(eager.acc, x) if case is InputCounter else eager(x)
        outputs = [tensor(y.numpy()) for y in result]
        if functional:
            outputs.insert(0, tensor(eager.acc.numpy()))
        states = [dict(input=0, version=1 if view or functional else 2, tensor=tensor(eager.acc.numpy()))]
        if view:
            intermediates = [before.flatten(), before, middle.flatten(), x.view(2, 2), eager.acc + x.view(2, 2)]
        else:
            intermediates = [before, middle, middle, eager.acc, eager.acc + x]
        trace = [[tensor(v.numpy())] for v in intermediates]
        want = dict(outputs=outputs, state=states, trace=trace)
        run = invoke(args, bc, [state, x.numpy()])
        got = {}
        if run.returncode == 0:
            data = json.loads(run.stdout)
            got = dict(outputs=data["outputs"], state=data.get("state"), trace=[o["results"] for o in data["trace"]])
        rows.append(dict(id=f"{case.__name__}-{functional}-{n}", **evidence(run, bc, [state, x.numpy()]),
                         expected=expected, accesses=actual, checks=controls,
                         reference=digest(want), execution=digest(got), error=run.stderr.decode()[:250],
                         matched=controls and got == want))
        if got.get("state"):
            import numpy as np
            value = got["state"][0]["tensor"]
            state = np.frombuffer(bytes.fromhex(value["bytes"]), dtype=value["dtype"]).reshape(value["shape"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    exercise(Counter, False)
    exercise(Counter, True)
    exercise(Aliased, False)
    exercise(InputCounter, False)
    exercise(InputCounter, True)
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    behavioral_reorder_control()
    bad = [r for r in rows if not r["matched"]]
    if bad or len(rows) != 15:
        raise AssertionError(f"{len(bad)} state transition or stale read failures: {[r['id'] for r in bad]}")
