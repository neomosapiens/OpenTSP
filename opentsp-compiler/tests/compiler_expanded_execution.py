"""Cross-check every dynamic source result of each deterministic ONNX expansion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np
from onnx import helper as h, TensorProto as T
from onnx.reference import ReferenceEvaluator

from compiler_expanded_oracle_check import deterministic, inputs
from compiler_ir_evaluation import digest, source_trace
from compiler_upstream_execution import _float_tolerances, comparison, equal, numerical, pack


def attribute_cases():
    # Every constant encoding must preserve both the declared rank and bits.
    for version in (18, 21):
        for attribute, value, dtype, ty in [
            ("value_int", 2**53 + 9, np.int64, T.INT64),
            ("value_ints", [-2**63, 0, 2**63 - 1], np.int64, T.INT64),
            ("value_float", -0., np.float32, T.FLOAT),
            ("value_floats", [-0., 1., 2.5], np.float32, T.FLOAT),
        ]:
            x = np.array(value, dtype)
            values = [x, x.reshape(-1)]
            nodes = [h.make_node("Constant", [], ["t"], **{attribute: value}),
                     h.make_node("Constant", [], ["s"], value_ints=[-1]),
                     h.make_node("Reshape", ["t", "s"], ["u"])]
            ports = [h.make_tensor_value_info(name, ty, v.shape) for name, v in zip(("t", "u"), values)]
            model = h.make_model(h.make_graph(nodes, "constant", [], ports),
                                 opset_imports=[h.make_opsetid("", version)])
            model.ir_version = 9
            yield (f"direct{version}/test_attr_{attribute}", "attribute", model, ([], values))


def precision(kind):
    return True if kind in ("Constant", "ConstantOfShape") else comparison(kind)


def drift(expected, bound, got, exact):
    """Compare a value with the independent whole-graph value.

    `bound` is what the source operator itself returns for the observed operands. An element may differ by the
    tolerance of its own type, and by as much as the source operator moves when its operands change from the
    independent values to the observed ones. With equal operands nothing is added, and no precision is inherited
    by name or from an earlier operator.
    """
    if numerical(expected, got, exact):
        return True
    if not isinstance(got, dict) or got.keys() != expected.keys() or bound.keys() != expected.keys():
        return False
    for key in ("sequence", "optional"):
        if key in expected:
            triples = [[v] if key == "optional" else v for v in (expected[key], bound[key], got[key])]
            return (None not in (*triples[0], *triples[1], *triples[2]) and len({len(v) for v in triples}) == 1
                    and all(drift(*v, exact) for v in zip(*triples)))
    if "bytes" not in expected or len({(v["dtype"], *v["shape"]) for v in (expected, bound, got)}) != 1:
        return False
    dtype = np.dtype(expected["dtype"])
    if exact is True or not (dtype.name.startswith("float") or dtype.name == "bfloat16"):
        return False
    a, m, b = [np.frombuffer(bytes.fromhex(v["bytes"]), dtype).astype(np.float64) for v in (expected, bound, got)]
    rtol, atol = (0, 0) if exact else _float_tolerances(dtype.name)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(m) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        near = np.abs(b - a) <= atol + rtol * np.abs(m) + np.abs(m - a)
    return bool(np.all(same | (finite & near)))


def differences(trace, data, *, bound=None):
    """Against the source steps on observed operands. With `bound`, against the independent whole-graph values."""
    actual = data["trace"]
    differences = []
    if len(trace) != len(actual):
        differences.append(dict(reason="visits", expected=len(trace), observed=len(actual)))
    for i, (source, target) in enumerate(zip(trace, actual)):
        kind = source["op"]
        expected = source["results"]
        got = target["results"]
        if target["op"] != kind or len(expected) != len(got):
            differences.append(dict(step=i, op=kind, reason="operation or arity", observed=target["op"]))
            break
        for j, (a, b) in enumerate(zip(expected, got)):
            if not (numerical(a, b, precision(kind)) if bound is None else
                    drift(a, bound[i]["results"][j], b, False)):
                differences.append(dict(step=i, op=kind, reason="value", slot=j, name=source["names"][j],
                                        expected=str(a)[:148], observed=str(b)[:148]))
    return differences


def verify_history(model, feed, trace, data):
    # The replay runs each source operator on the observed operands. That gives the check of each step, and how far
    # each end-to-end value may move. The branch conditions, shapes, index tensors and integer results are exact in
    # both, and a structure that differs cannot be replayed.
    changed = [d for d in differences(trace, data, bound=trace) if d["reason"] != "value"]
    if changed:
        return changed
    entries = data.get("region_arguments", [])
    consumed = 0

    def bind(expected):
        nonlocal consumed
        actual = entries[consumed]
        consumed += 1
        if not equal(expected["inputs"], actual["inputs"], False):
            changed.append(dict(reason="modifier input", step=expected["start"]))
        return actual["inputs"][0]

    if entries or any(step["op"] == "FlexAttention" for step in trace):
        # The modifier arguments are computed by the parent before any
        # subgraph step is visible. Check the independent whole-graph values
        # first, then check them again with observed upstream operands.
        original = []
        source_trace(model, feed, region_input=original.append)
        if len(entries) != len(original):
            return [dict(reason="modifier entry count", expected=len(original), observed=len(entries))]
        for expected, actual in zip(original, entries, strict=True):
            if (actual.get("name") != expected["name"] or actual.get("start") != expected["start"]
                    or not equal(expected["inputs"], actual.get("inputs"), False)):
                return [dict(reason="modifier entry", step=expected["start"])]
    bound, _ = source_trace(model, feed, observed=data["trace"], region_input=bind)
    if changed or consumed != len(entries):
        return changed or [dict(reason="unused modifier entry")]
    return differences(bound, data) + differences(trace, data, bound=bound)


def run(code, path, mode):
    env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
    return subprocess.run([args.evaluator, str(path), "."], input=code, capture_output=True, env=env)


def check(case):
    key, _, model, (feeds, expected) = case
    graph = model.graph
    x, y = [[pack(v.type, a) for v, a in zip(ports, values, strict=True)]
            for ports, values in ((graph.input, feeds), (graph.output, expected))]
    trace, source = source_trace(model, inputs(graph, feeds))
    assert equal(y, source, False), key
    # Retain the independent backend fixtures and stock evaluator outputs.
    # For the scalar Loop rank defect, require the stock payload to match
    # after restoring the declared rank, and keep the original stock digest.
    stock = ReferenceEvaluator(model).run(None, inputs(graph, feeds))
    original = [pack(port.type, a) for port, a in zip(graph.output, stock, strict=True)]
    stock_values = original
    if not equal(y, original, False):
        assert any(n.op_type == "Loop" for n in graph.node) and len(y) == 1
        assert original[0]["shape"] == y[0]["shape"] + [1]
        stock_values = [dict(original[0], shape=y[0]["shape"])]
        assert stock_values == y
    code = model.SerializeToString(deterministic=True)
    row = dict(id=key, source=sha256(code).hexdigest(), feeds=digest(x), expected=digest(y),
               history=digest(trace), stock=digest(original), visits=len(trace), values=sum(len(t["results"]) for t in trace),
               matched=False)
    for command in ([args.driver, "--format=onnx"],
                    [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        process = subprocess.run(command, input=code, capture_output=True)
        if process.returncode:
            row.update(stage=command[1], error=process.stderr.decode(errors="replace")[:400], exit=process.returncode)
            return row
        code = process.stdout
    row["structured"] = sha256(code).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "inputs.json"
        path.write_text(json.dumps(x))
        for mode in ("mandatory", "selected"):
            process = run(code, path, mode)
            if process.returncode:
                row[mode] = dict(matched=False, exit=process.returncode,
                                 error=process.stderr.decode(errors="replace")[:400])
                continue
            data = json.loads(process.stdout)
            changes = verify_history(model, inputs(graph, feeds), trace, data)
            direct = differences(trace, data)
            dispatch = data["dispatch"]
            permitted = all(mode == "selected" or (r["provider"] == "mandatory" and not r["optional"])
                            for r in dispatch)
            produced = [r["node"] for r in dispatch if r["step"] == 0]
            visits = [r["node"] for r in data["trace"]]
            same = all(equal(expected, data["outputs"], case[1] == "attribute")
                       for expected in (y, source, stock_values))
            good = (data["level"] == 1 and data["mode"] == mode and not changes and permitted
                    and produced == visits and same)
            row[mode] = dict(matched=good, exit=0, outputs=same, ordered=produced == visits, permitted=permitted,
                             returned=digest(data["outputs"]), trace=digest(data["trace"]), actions=digest(dispatch),
                             direct_differences=len(direct), mismatches=len(changes), changes=changes[:4])
            if "region_arguments" in data:
                row[mode]["entries"] = [dict(name=r["name"], start=r["start"], digest=digest(r["inputs"]))
                                        for r in data["region_arguments"]]
    row["matched"] = (row["mandatory"]["matched"] and row["selected"]["matched"] and
                      row["mandatory"].get("entries") == row["selected"].get("entries") and
                      all(row["mandatory"][k] == row["selected"][k] for k in ("returned", "trace")))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--prefix", nargs="+", help="Diagnostic subset only")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frozen = deterministic() + list(attribute_cases())
        assert len(frozen) == 1189
        tests = [c for c in frozen if not args.prefix or any("/test_" + p in c[0] for p in args.prefix)]
        assert tests
        with ThreadPoolExecutor(max_workers=12) as pool:
            rows = list(pool.map(check, tests))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    assert [r["id"] for r in rows] == [c[0] for c in tests]
    assert len(set(r["id"] for r in rows)) == len(rows)
    bad = [r for r in rows if not r["matched"]]
    assert not bad, f"{len(bad)}/{len(rows)} expanded graphs disagree with source traces, including {[r['id'] for r in bad[:4]]}"
