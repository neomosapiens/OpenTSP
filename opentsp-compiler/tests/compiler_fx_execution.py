"""Compare actual exported programs to every executed FX call and returned slot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import operator
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from compiler_export_coverage import HISTORICAL, Matrix, archive, targets
from compiler_ir_evaluation import tensor, digest
from compiler_upstream_execution import equal


class Mixed(torch.nn.Module):
    def forward(self, x, y, flags, volume):
        a = torch.ops.aten
        left = a.addmm.default(y, x, a.t.default(y), beta=-2., alpha=.25)
        right = a.sub.Tensor(x, left, alpha=.5)
        block = a.where.self(flags, right, left)
        t = a.transpose.int(block, 0, 1)
        v = a.slice.Tensor(t, -1, 0, 2, 2)
        w = a.expand.default(v, [-1, 2])
        z = a.cat.default([a.unsqueeze.default(w, 0), volume, volume], 0)
        u = a.sum.dim_IntList(z, [0, -1], True)
        p = a.clamp.default(a.mul.Tensor(z, u), None, 3.5)
        q = a._softmax.default(p, -1, False)
        return q, z, left, w, a.select.int(z, -1, -1), a.mean.dim(q, [], False), q


class Rounded(torch.nn.Module):
    """Rounding modes, a number as the first operand, and a layer kept as one operator."""

    def forward(self, x, y, n, d, w, b):
        a = torch.ops.aten
        out = [a.div.Tensor_mode(v, u, rounding_mode=m) for m in ("floor", "trunc") for v, u in ((x, y), (n, d))]
        numbers = a.pow.Scalar(2., x), a.sub.Tensor(1.5, x), a.div.Tensor(2., y), a.mul.Tensor(3, n)
        return *out, *numbers, a.linear.default(x, w, b), a.linear.default(x, w)


class History(torch.fx.Interpreter):
    def __init__(self, exported):
        super().__init__(exported.graph_module)
        self.rows = []

    def call_function(self, target, args, kwargs):
        result = super().call_function(target, args, kwargs)
        # The PT2 serializer resolves tuple/list projections into direct
        # result references. Tensor indexing remains an actual operation.
        if target is operator.getitem and isinstance(args[0], (tuple, list)):
            return result
        name = "torch.ops." + str(target)
        self.rows.append(dict(op=name, results=encode(result)))
        return result


def encode(value):
    if not isinstance(value, (list, tuple)):
        value = [value]
    return [tensor(x.detach().contiguous().numpy()) for x in value]


# Keep both obligations. Compare an uninterrupted source run to capture
# accumulated error and decisions. Then use the actual intermediate values
# as inputs to each source operation to check local propagation exactly.
EXACT = set("""
    alias cat clone contiguous detach expand permute reshape select slice squeeze t transpose unsqueeze
    view _unsafe_view full full_like ones_like zeros_like _to_copy where amax amin maximum minimum split
    split_with_sizes chunk unbind stack gather index_select
""".split())


class Replay(torch.fx.Interpreter):
    def __init__(self, ep, got):
        super().__init__(ep.graph_module)
        self.got, self.index, self.errors = got, 0, []

    def call_function(self, target, args, kwargs):
        result = super().call_function(target, args, kwargs)
        # The PT2 serializer resolves tuple/list projections into direct
        # result references. Tensor indexing remains an actual operation.
        if target is operator.getitem and isinstance(args[0], (tuple, list)):
            return result
        row = self.got[self.index]
        self.index += 1
        name = row["op"].split(".")[-2]
        exact = name in EXACT
        if not equal(encode(result), row["results"], exact):
            self.errors.append(f"local/{self.index - 1}/{name}")
            return result
        if exact:
            return result
        # Restrict replacement to arithmetic results. Never replace live
        # view objects with a contiguous copy (that loses strides).
        def bind(t, payload):
            buf = np.frombuffer(bytes.fromhex(payload["bytes"]), np.dtype(payload["dtype"]))
            current = torch.from_numpy(buf.copy().reshape(payload["shape"]))
            return t.copy_(current)
        if isinstance(result, (list, tuple)):
            return type(result)(bind(x, v) for x, v in zip(result, row["results"], strict=True))
        return bind(result, row["results"][0])


def verify_history(ep, values, trace, expected, got, outputs):
    if len(trace) != len(got):
        return [f"visits/{len(trace)}/{len(got)}"]
    errors = [f"global/{i}/{v['op']}" for i, (v, g) in enumerate(zip(trace, got))
              if v["op"] != g["op"] or not equal(v["results"], g["results"], False)]
    if not equal(expected, outputs, False):
        errors.append("outputs")
    if errors:
        return errors
    replay = Replay(ep, got)
    if encode(replay.run(*values)) != outputs:
        replay.errors.append("returned-slots")
    if replay.index != len(trace):
        replay.errors.append("unused-intermediates")
    return replay.errors


def run(args, name, ep, values, payload):
    history = History(ep)
    expected = encode(history.run(*values))
    inputs = encode(values)
    source = [r["op"] for r in history.rows]
    key = dict(id=name, operators=source, feeds=digest(inputs), expected=digest(expected),
               intermediates=digest(history.rows), archive=sha256(payload).hexdigest(), matched=True)
    assert source == ["torch.ops." + str(n.target) for n in ep.graph.nodes
                      if n.op == "call_function" and not (
                          n.target is operator.getitem and isinstance(n.args[0].meta["val"], (tuple, list)))]
    for command in ([args.driver, "--format=export"], [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        r = subprocess.run(command, input=payload, capture_output=True)
        if r.returncode:
            return dict(key, matched=False, stage=command[1], error=r.stderr.decode()[:300])
        payload = r.stdout
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "feed.json"
        path.write_text(json.dumps(inputs))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, str(path), "."], input=payload, capture_output=True, env=env)
            if proc.returncode:
                key[mode] = dict(exit=proc.returncode, error=proc.stderr.decode()[:320])
                key["matched"] = False
                continue
            data = json.loads(proc.stdout)
            dispatch = data["dispatch"]
            differences = verify_history(ep, values, history.rows, expected, data["trace"], data["outputs"])
            output = equal(expected, data["outputs"], False)
            valid = (not differences and output and data["level"] == 1 and data["mode"] == mode and
                     [r["node"] for r in dispatch] == [r["node"] for r in data["trace"]] and
                     all(mode == "selected" or r["provider"] == "mandatory" and not r["optional"] for r in dispatch))
            key[mode] = dict(exit=0, values=digest(data["trace"]), returned=digest(data["outputs"]),
                             differences=differences, outputs=output, dispatch=digest(dispatch), valid=valid)
            key["matched"] &= valid
    key["matched"] &= all(
        key["mandatory"][k] == key["selected"][k]
        for k in ("exit", "values", "returned", "differences", "outputs", "valid")
    )
    return key


def arguments(seed):
    if seed == 0:
        x = torch.arange(1., 5.).reshape(2, 2)
        return x, x.flip(0), x > 2, x[None].clone()
    r = np.random.default_rng(seed)
    x, y = [torch.from_numpy(r.uniform(.125, 3.75, (2, 2)).astype(np.float32)) for _ in range(2)]
    return x, y, x <= y, (x + y)[None].clone()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report", "evaluator"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = []
    for family, module in [("historical", Matrix()), ("composition", Mixed())]:
        ep = torch.export.export(module, arguments(0), strict=False)
        if family == "historical":
            assert Counter(targets(ep)) == Counter([*HISTORICAL, "t.default"]) and len(set(HISTORICAL)) == 69
        blob = archive(ep)
        for seed in (0, 31, 654):
            rows.append(run(args, f"{family}/{seed}", ep, arguments(seed), blob))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 6 and not failed, f"FX calls, reused results or returns disagree {failed}"
    values = torch.tensor([[-7., 0.], [5.5, -1e30]]), torch.tensor([[2., -3.], [-0., .3]]), torch.tensor([[-7, 6], [2, -3]]), \
        torch.tensor([[2, 4], [-7, 2]]), torch.tensor([[1., 2.], [-3., .5]]), torch.tensor([.5, -1.])
    ep = torch.export.export(Rounded(), values, strict=False)
    row = run(args, "rounded", ep, values, archive(ep))
    assert row["matched"], row
