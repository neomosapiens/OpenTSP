"""Replay source rotary tests with the index fault ABI only when indices are present."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import compiler_device_execution as device
import compiler_device_upstream as upstream


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    args.runtime_axes = False
    upstream.args = args
    population = upstream.inventory()
    assert len(population) == 4816
    assert upstream.fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in population if c[1] == "numeric" and c[2].graph.node[0].op_type == "RotaryEmbedding"]
    assert len(cases) == 8
    rows = []
    for arity, count in ((3, 3), (4, 5)):
        group = [c for c in cases if len(c[2].graph.input) == arity]
        assert len(group) == count
        args.status = {"success": 0, "index_out_of_range": 1} if arity == 4 else None
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows.extend(row for outputs in pool.map(upstream.check, group) for row in outputs)
    args.report.write_text(json.dumps(rows) + "\n")
    assert {r["id"] for r in rows} == {f"{c[0]}/{p}/{m}" for c in cases for p in device.PROFILES
                                       for m in ("mandatory", "selected")}
    failures = [r for r in rows if "failure" in r]
    assert not failures, (len(failures), failures[0]["id"], failures[0]["failure"])
    assert len(rows) == len(cases) * device.VARIANTS_PER_CASE and all(r["cycles"] > 0 for r in rows)
