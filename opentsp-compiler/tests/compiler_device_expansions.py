"""Trace official function bodies as ordinary source graphs on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import compiler_device_execution as device
import compiler_device_upstream as upstream


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefixes", nargs="+", required=True)
    parser.add_argument("--shard", default=None)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--faults", type=int, nargs="*", default=[])
    args = parser.parse_args()
    args.status = None
    faults = {1: "index_out_of_range", 2: "invalid_shape", 3: "capacity_exceeded"}
    if args.faults:
        args.status = {"success": 0, **{faults[i]: i for i in args.faults}}
    args.runtime_axes = False
    upstream.args = args
    population = upstream.inventory()
    assert len(population) == 4816 and upstream.fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in population if c[1] == "expanded" and
             c[0].split("/test_")[-1].startswith(tuple(args.prefixes))]
    if args.shard is not None:
        idx_s, total_s = map(int, args.shard.split("/"))
        cases = [c for i, c in enumerate(cases) if i % total_s == idx_s]
    assert len(cases) == args.count > 0 and all(len(c[2].graph.node) > 1 for c in cases)
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool, args.report.open("w") as stream:
        stream.write("[\n")
        for chunk in pool.map(upstream.check, cases):
            for row in chunk:
                if rows:
                    stream.write(",\n")
                stream.write(json.dumps(row))
                rows.append(row)
            stream.flush()
        stream.write("\n]\n")
    assert len(rows) == args.count * device.VARIANTS_PER_CASE
    assert {r["id"] for r in rows} == {f"{c[0]}/{p}/{m}" for c in cases for p in device.PROFILES
                                       for m in ("mandatory", "selected")}
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert all(r["cycles"] > 0 and r["observed"] for r in rows)
