"""Execute independently selected upstream ONNX nodes with the structured suite's frozen oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

import compiler_device_execution as d
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import (
    FOUR_DECIMAL_GOLDEN_CASES,
    _matches_4dec_stored,
    comparison,
    fingerprint,
    inventory,
    numerical,
)
from worker_pool import available_jobs


def bindings(ports, arrays):
    def array(v):
        return numpy_helper.to_array(v) if isinstance(v, TensorProto) else np.asarray(v)
    return {port.name: array(data) for port, data in zip(ports, arrays, strict=True)}


def check(case):
    key, _, graph, (xs, ys) = case
    source = graph.SerializeToString(deterministic=True)
    inputs, expected = bindings(graph.graph.input, xs), bindings(graph.graph.output, ys)
    exact = (
        comparison(graph.graph.node[0].op_type)
        if len(graph.graph.node) == 1
        else all(comparison(n.op_type) is True for n in graph.graph.node)
    )
    case_name = key.split("/", 1)[1] if "/" in key else key
    use_ref = case_name in FOUR_DECIMAL_GOLDEN_CASES
    if use_ref:
        ref_raw = ReferenceEvaluator(graph).run(None, inputs)
        ref_expected = {
            port.name: tensor(np.asarray(v))
            for port, v in zip(graph.graph.output, ref_raw, strict=True)
        }
    else:
        ref_expected = None
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(id=f"{key}/{profile}/{mode}", source=d.digest(source), comparison=exact,
                       feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                       expected={k: tensor(x) for k, x in expected.items()}, observed={})
            if use_ref:
                row["oracle"] = "onnx-reference-1e-5+stored-4dec"
            def compare(port, actual, ref):
                value = tensor(actual)
                row["observed"][port] = value
                if use_ref:
                    assert numerical(ref_expected[port], value, exact), (port, actual, ref_expected[port])
                    assert _matches_4dec_stored([row["expected"][port]], [value]), (port, actual, ref)
                else:
                    assert numerical(row["expected"][port], value, exact), (port, actual, ref)
            try:
                elf, manifest, info = d.compile_program(args, profile, mode, source)
                row.update(info)
                codes = args.status
                if args.runtime_axes and len(inputs) > 1 and list(inputs.values())[1].size:
                    codes = {"success": 0, "invalid_shape": 2}
                status = 0 if codes else None
                result = d.execute(profile, elf, manifest, inputs, expected, status, codes,
                                   comparator=compare)
                row.update(cycles=result["cycles"], status=result["status"])
                assert row["observed"].keys() == row["expected"].keys() and row["cycles"] > 0
            except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--operators", nargs="+", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--worker-gib", type=int, default=0, help="memory that one case can need")
    parser.add_argument("--status", type=json.loads)
    parser.add_argument("--runtime-axes", action="store_true")
    args = parser.parse_args()
    population = inventory()
    assert len(population) == 4816 and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in population if c[1] == "numeric" and c[2].graph.node[0].op_type in args.operators]
    assert len(cases) == args.count and {c[2].graph.node[0].op_type for c in cases} == set(args.operators)
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs, args.worker_gib << 30)) as pool, args.report.open("w") as stream:
        rows = []
        stream.write("[\n")
        for group in pool.map(check, cases):
            for row in group:
                if rows:
                    stream.write(",\n")
                stream.write(json.dumps(row))
                rows.append(row)
            stream.flush()
        stream.write("\n]\n")
    assert {r["id"] for r in rows} == {
        f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == d.VARIANTS_PER_CASE * args.count
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(r.get("observed") and r.get("cycles", 0) > 0 for r in rows)
