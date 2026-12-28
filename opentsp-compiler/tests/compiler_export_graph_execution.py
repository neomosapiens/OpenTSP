"""Invoke PT2 examples, including lifted bindings, control values and state outputs."""
import argparse
from hashlib import sha256
import json
import operator
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from compiler_export_check import (Lifted, Many, Mixed, SharedState, SparseIndices,
                                   Stateful, archive)
from compiler_ir_evaluation import tensor, digest


def encode(x):
    if x is None:
        return {"none": True}
    if isinstance(x, torch.Tensor):
        return tensor(x.detach().contiguous().numpy())
    return tensor(np.asarray(x))


class Capture(torch.fx.Interpreter):
    def __init__(self, ep):
        super().__init__(ep.graph_module)
        self.rows = []

    def call_function(self, target, inputs, kwargs):
        result = super().call_function(target, inputs, kwargs)
        if target is operator.getitem and isinstance(inputs[0], (list, tuple)):
            return result
        name = "_operator." + target.__name__ if target.__module__ == "_operator" else "torch.ops." + str(target)
        values = result if isinstance(result, (list, tuple)) else () if result is None else (result,)
        self.rows.append(dict(op=name, results=[encode(x) for x in values]))
        return result


def reference(ep, args):
    data = iter(args)
    state = ep.state_dict
    actual = []
    for spec in ep.graph_signature.input_specs:
        if spec.kind.name == "USER_INPUT":
            value = next(data)
        else:
            value = state[spec.target] if spec.target in state else ep.constants[spec.target]
        actual.append(value.detach().clone())
    assert next(data, None) is None
    feeds = [encode(x) for x in actual]
    recorder = Capture(ep)
    results = recorder.run(*actual)
    for spec, result in zip(ep.graph_signature.output_specs, results, strict=True):
        if type(spec.arg).__name__ == "ConstantArgument":
            recorder.rows.append(dict(op="constant", results=[encode(result)]))
    observed = {}
    for i, spec in enumerate(ep.graph_signature.input_specs):
        if spec.kind.name == "BUFFER" and spec.target == "running":
            writes = [j for j, out in enumerate(ep.graph_signature.output_specs)
                      if out.kind.name == "BUFFER_MUTATION" and out.target == spec.target]
            observed[i] = dict(version=1, tensor=encode(results[writes[0]] if writes else actual[i]))
    return feeds, dict(trace=recorder.rows, outputs=list(map(encode, results)), writes=observed)


def check(key, ep, values):
    feeds, expected = reference(ep, values)
    raw = archive(ep)
    row = dict(id=key, source=sha256(raw).hexdigest(), feeds=digest(feeds), expected=digest(expected),
               operators=[s["op"] for s in expected["trace"]], writes=expected["writes"], matched=True)
    for command in ([args.driver, "--format=export"], [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        p = subprocess.run(command, input=raw, capture_output=True)
        if p.returncode:
            return dict(row, error=p.stderr.decode()[:260], matched=False)
        raw = p.stdout
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "inputs"
        path.write_text(json.dumps(feeds))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            r = subprocess.run([args.evaluator, str(path), "."], input=raw, capture_output=True, env=env)
            if r.returncode:
                row[mode] = dict(exit=r.returncode, error=r.stderr.decode()[:220])
                row["matched"] = False
                continue
            d = json.loads(r.stdout)
            dispatch = d["dispatch"]
            trace = [{k: x[k] for k in ("op", "results")} for x in d["trace"]]
            state = {x["input"]: {k: x[k] for k in ("version", "tensor")} for x in d["state"] if x["version"]}
            actual = dict(outputs=d["outputs"], trace=trace, writes=state)
            unequal = [k for k in expected if actual[k] != expected[k]]
            valid = (d["level"] == 1 and d["mode"] == mode and not unequal and
                     [v["node"] for v in dispatch] == [v["node"] for v in d["trace"]] and
                     all(mode == "selected" or not s["optional"] and s["provider"] == "mandatory" for s in dispatch))
            row[mode] = dict(exit=0, observed=digest(actual), unequal=unequal, dispatch=digest(dispatch), valid=valid)
            if unequal:
                row[mode]["observations"] = {k: (expected[k], actual[k]) for k in unequal}
            row["matched"] &= valid
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


def cases():
    x = torch.arange(6.).reshape(2, 3)
    y = torch.tensor([[2., -3.], [1., 0.]])
    for name, module, inputs in [("many", Many(), (x, y)), ("lifted", Lifted(), (x,)), ("mixed", Mixed(), (x,)),
                                 ("shared", SharedState(), (y,)), ("raw", Stateful(), (x,)),
                                 ("functional", Stateful(), (x,)), ("sparse", SparseIndices(), (x,))]:
        graph = torch.export.export(module, inputs, strict=False)
        if name == "functional":
            graph = graph.run_decompositions()
        for variant, values in [("ordinary", inputs), ("empty-support", tuple(torch.zeros_like(z) for z in inputs)),
                                ("dense", tuple(-z.abs() - 1 for z in inputs))]:
            yield check(f"{name}/{variant}", graph, values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report", "evaluator"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = list(cases())
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 21 and not failed, f"wrong values, effects or outputs in {len(failed)} PT2 invocations {failed[:4]}"
