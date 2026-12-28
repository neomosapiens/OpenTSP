"""Execute all 33 upstream FlexAttention graphs against the frozen reference oracle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import compiler_device_execution as d
from compiler_device_upstream import bindings
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import fingerprint, inventory, numerical
from worker_pool import available_jobs


def region_status_codes(graph):
    ops = {
        gn.op_type
        for node in graph.graph.node
        for attr in node.attribute
        if attr.type == attr.GRAPH
        for gn in attr.g.node
    }
    has_gather = "Gather" in ops
    has_shape = bool({"Range", "Reshape"} & ops)
    if not (has_gather or has_shape):
        return None
    codes = {"success": 0}
    if has_gather:
        codes["index_out_of_range"] = 1
    if has_shape:
        codes["invalid_shape"] = 2
    return codes


def check(case):
    key, _, graph, (xs, ys) = case
    source = graph.SerializeToString(deterministic=True)
    inputs, expected = bindings(graph.graph.input, xs), bindings(graph.graph.output, ys)
    codes = region_status_codes(graph)
    status = 0 if codes is not None else None
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{key}/{profile}/{mode}",
                source=d.digest(source),
                comparison=False,
                feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                expected={k: tensor(x) for k, x in expected.items()},
                observed={},
            )

            def compare(port, actual, ref):
                value = tensor(actual)
                row["observed"][port] = value
                assert numerical(row["expected"][port], value, False), (port, actual, ref)

            try:
                elf, manifest, info = d.compile_program(args, profile, mode, source)
                row.update(info)
                result = d.execute(profile, elf, manifest, inputs, expected, status, codes, comparator=compare)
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
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    population = inventory()
    assert (
        len(population) == 4816
        and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    )
    cases = [c for c in population if c[1] == "registered-domain" and c[2].graph.node[0].op_type == "FlexAttention"]
    assert len(cases) == 33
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
    assert len(rows) == d.VARIANTS_PER_CASE * 33
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
