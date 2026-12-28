"""Run multiple independent exact test vectors against a single scheduled program."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import compiler_device_execution as d


def run(cases, names, *, codes=None, varying=None):
    parser = argparse.ArgumentParser()
    for option in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    population = list(cases)
    assert {item[0] for item in population} == names and len(population) == len(names) > 0

    def task(item):
        name, graph, examples = item
        assert examples
        payload = graph.SerializeToString(deterministic=True)
        def hashes(values):
            return [d.digest(x.tobytes()) for x in values.values()]
        rows = []
        for profile in d.PROFILES:
            for mode in ("mandatory", "selected"):
                row = dict(id=f"{name}/{profile}/{mode}", source=d.digest(payload), calls=[
                    dict(feeds=hashes(inputs), expected=[] if status else hashes(ref), required=status or 0)
                    for inputs, ref, status in examples])
                try:
                    elf, manifest, compilation = d.compile_program(args, profile, mode, payload)
                    row.update(compilation)
                    for (inputs, ref, status), call in zip(examples, row["calls"], strict=True):
                        result = d.execute(profile, elf, manifest, inputs, ref, status, codes,
                                           varying(name, inputs) if varying else None)
                        call.update(cycles=result["cycles"], observed=result.get("observed", []),
                                    status=result.get("status"), dimensions=result.get("dimensions"))
                except (AssertionError, KeyError, ValueError, RuntimeError) as exc:
                    row["failure"] = str(exc)[:720]
                rows.append(row)
        return rows

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for results in pool.map(task, population) for r in results]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    expected = {f"{name}/{p}/{m}" for name in names for p in d.PROFILES for m in ("mandatory", "selected")}
    assert len(rows) == len(expected) and {r["id"] for r in rows} == expected
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
    assert sum(len(r["calls"]) for r in rows) == d.VARIANTS_PER_CASE * sum(len(tests) for _, _, tests in population)
    assert all(c["cycles"] > 0 and c["expected"] == c["observed"] and c["required"] == (c["status"] or 0)
               for r in rows for c in r["calls"])
