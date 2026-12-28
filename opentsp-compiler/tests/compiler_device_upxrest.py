"""Execute upstream ONNX MaxUnpool and mixed-status expanded graphs with ONNX-derived faults on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import compiler_device_execution as d
import compiler_device_upstream as upstream
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import comparison, fingerprint, inventory, numerical
from worker_pool import available_jobs


def derive_status_codes(graph, inputs):
    nodes = list(graph.graph.node)
    ops = {n.op_type for n in nodes}
    if len(nodes) == 1 and nodes[0].op_type == "MaxUnpool":
        codes = {"success": 0, "index_out_of_range": 1}
        if len(nodes[0].input) > 2 and nodes[0].input[2]:
            codes["invalid_shape"] = 2
        return 0, codes
    if len(nodes) == 1 and nodes[0].op_type == "Loop":
        return 0, {"success": 0, "invalid_shape": 2, "capacity_exceeded": 3}
    if len(nodes) == 1 and nodes[0].op_type == "Identity":
        return None, None
    codes = {"success": 0}
    if ops & {"Gather", "GatherElements", "NegativeLogLikelihoodLoss"}:
        codes["index_out_of_range"] = 1
    has_runtime_reduce_axes = any(
        n.op_type.startswith("Reduce") and len(n.input) > 1 and n.input[1] in inputs and inputs[n.input[1]].size > 0
        for n in nodes
    )
    if (
        (ops & {"ConstantOfShape", "Reshape", "Range", "Scan"})
        or ("NegativeLogLikelihoodLoss" in ops and "LogSoftmax" in ops)
        or has_runtime_reduce_axes
    ):
        codes["invalid_shape"] = 2
    if len(codes) == 1:
        return None, None
    return 0, codes


def check(case):
    key, _, graph, (xs, ys) = case
    source = graph.SerializeToString(deterministic=True)
    inputs = upstream.bindings(graph.graph.input, xs)
    expected = upstream.bindings(graph.graph.output, ys)
    exact = (
        comparison(graph.graph.node[0].op_type)
        if len(graph.graph.node) == 1
        else all(comparison(n.op_type) is True for n in graph.graph.node)
    )
    required_status, codes = derive_status_codes(graph, inputs)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{key}/{profile}/{mode}",
                source=d.digest(source),
                comparison=exact,
                feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                expected={k: tensor(x) for k, x in expected.items()},
                observed={},
            )

            def compare(port, actual, ref, row=row):
                value = tensor(actual)
                row["observed"][port] = value
                assert numerical(row["expected"][port], value, exact), (port, actual, ref)

            try:
                elf, manifest, info = d.compile_program(args, profile, mode, source)
                row.update(info)
                result = d.execute(profile, elf, manifest, inputs, expected, required_status, codes, comparator=compare)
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
    parser.add_argument("--operators", nargs="+", default=[])
    parser.add_argument("--prefixes", nargs="+", default=[])
    parser.add_argument("--exclude-prefixes", nargs="+", default=[])
    parser.add_argument("--shard", default=None)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    assert bool(args.operators) ^ bool(args.prefixes), "specify either --operators or --prefixes"
    population = inventory()
    assert (
        len(population) == 4816
        and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    )
    if args.operators:
        cases = [
            c
            for c in population
            if c[1] == "numeric"
            and not any(p.type.WhichOneof("value") in ("sequence_type", "optional_type") for p in c[2].graph.input)
            and c[2].graph.node[0].op_type in args.operators
        ]
    else:
        excl = tuple(args.exclude_prefixes)
        cases = [
            c
            for c in population
            if c[1] == "expanded"
            and not any(p.type.WhichOneof("value") in ("sequence_type", "optional_type") for p in c[2].graph.input)
            and c[0].split("/test_")[-1].startswith(tuple(args.prefixes))
            and not (excl and c[0].split("/test_")[-1].startswith(excl))
        ]
        if args.shard is not None:
            idx_s, total_s = map(int, args.shard.split("/"))
            cases = [c for i, c in enumerate(cases) if i % total_s == idx_s]
    assert len(cases) == args.count > 0, (len(cases), args.count)
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool, args.report.open("w") as stream:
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
        f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES for m in ("mandatory", "selected")
    }
    assert len(rows) == d.VARIANTS_PER_CASE * args.count
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
