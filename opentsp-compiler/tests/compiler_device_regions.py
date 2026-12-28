"""Replay the same source graphs, live conditions and outputs as the IR region suite."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
import onnx

import compiler_device_execution as d
import compiler_region_check as fixtures


def histories():
    groups = {}

    def source(g, rules):
        onnx.checker.check_model(g)
        return g

    def save(name, graph, inputs, steps, outputs, issue=None):
        family = name.split("-")[0]
        key = name if family == "scan" else family
        data = {v.name: x for v, x in zip(graph.graph.input, inputs, strict=True)}
        results = {} if issue else {v.name: x for v, x in zip(graph.graph.output, outputs, strict=True)}
        raw = graph.SerializeToString(deterministic=True)
        rows = groups.setdefault(key, (raw, []))
        assert raw == rows[0]
        rows[1].append((name, data, results, 1 if issue else 0))

    with patch.object(fixtures, "setup", source), patch.object(fixtures, "run", save):
        fixtures.branch()
        fixtures.loop()
        fixtures.growth()
        fixtures.scan()
    assert len(groups) == 11 and len({r[0] for _, calls in groups.values() for r in calls}) == 24
    for key in ("loop", "grow"):
        _, calls = groups[key]
        for n in (5, 6, 2**32 + 1):
            data = dict(calls[0][1], trips=np.array(n, np.int64))
            expected = {}
            if key == "loop":
                data.update(start=np.array(True), stop=np.array(12, np.int64), positive=np.array(True))
                if n == 5:
                    samples = [data["x"] + (i+1)*data["delta"] for i in range(n)]
                    expected = {"scan": np.stack(samples), "y": samples[-1], "x": data["x"]}
            elif n == 5:
                expected = {"y": np.repeat(data["delta"], n)}
            calls.append((f"bound-{n}", data, expected, 0 if expected else 3))
    return groups


def evaluate(spec):
    key, (raw, calls), profile, mode = spec
    limit = 5 if key in ("loop", "grow") else None
    codes = {"success": 0, "capacity_exceeded": 3} if limit else None
    dynamic = {"branch": {0: ([-1], 3)}, "loop": {0: ([-1, 2], 10)}, "grow": {0: ([-1], 5)}}.get(key)

    def hashes(values):
        return [d.digest(v.tobytes()) for v in values.values()]

    row = dict(id=f"{key}/{profile}/{mode}", source=d.digest(raw), feeds=hashes(calls[0][1]),
               expected=hashes(calls[0][2]), replays=[])
    try:
        shapes = [x.shape for x in calls[0][1].values()]
        elf, manifest, compilation = d.compile_program(a, profile, mode, raw, shapes, sequence_capacity=limit)
        row.update(compilation)
        for j, (label, data, outputs, required) in enumerate(calls):
            status = required if dynamic else None
            result = d.execute(profile, elf, manifest, data, outputs or calls[0][2], status, codes, dynamic)
            if not j:
                row.update(result)
            if not required:
                assert hashes(outputs) == result["observed"]
            row["replays"].append(dict(id=label, feeds=hashes(data), expected=hashes(outputs), status=result["status"],
                                       dimensions=result.get("dimensions"), observed=result.get("observed"), cycles=result["cycles"]))
    except (AssertionError, RuntimeError) as e:
        row["failure"] = str(e)[:850]
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + flag, type=Path, required=True)
    a = p.parse_args()
    population = histories()
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(evaluate, ((k, v, profile, mode) for k, v in population.items()
                                        for profile in ("mini", "ref") for mode in ("mandatory", "selected"))))
    bad = [r for r in runs if "failure" in r]
    a.report.write_text(json.dumps(dict(runs=runs), indent=2) + "\n")
    assert len(runs) == 44 and not bad, (len(bad), bad[0]["id"], bad[0]["failure"])
    assert sum(len(r["replays"]) for r in runs) == 120
