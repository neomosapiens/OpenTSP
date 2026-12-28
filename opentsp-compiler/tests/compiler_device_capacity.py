"""Carry a sequence storage constraint through native and explicit compilation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
from onnx import helper as h
from compiler_device_execution import digest, invoke
from compiler_device_range import cases
from compiler_onnx_import_check import tensor


def compare(entry):
    duplicate, profile, merge, size = entry
    source = sources[duplicate]
    target = "--tspc-machine=" + profile
    common = [target, "--tsp-semantics"]
    constraint = f"sequence-capacity={size}"
    option = "--tsp-compile=" + ("merge=true " if merge else "") + constraint
    native = invoke(a.opt, common + [option], source)
    passes = ["--tsp-structure"] + (["--tsp-merge"] if merge else [])
    ir = invoke(a.opt, common + passes, source)
    assert (b"tsp.transform =" in ir) == (merge and duplicate)
    passes += ["--tsp-distribute", "--tsp-tile=" + constraint, "--tsp-schedule"]
    explicit = invoke(a.opt, common + passes, source)
    field = f"sequence_capacity = {size} : i64".encode()
    assert explicit == native and native.count(field) == 1 and b"tsp.schedule =" in native
    changed = native.replace(field, f"sequence_capacity = {size+1} : i64".encode())
    check = subprocess.run([a.opt, target], input=changed, capture_output=True)
    assert check.returncode == 1 and b"inconsistent tile" in check.stderr, check.stderr[:180]
    return dict(profile=profile, merge=merge, capacity=size, duplicate=duplicate, native=digest(native),
                explicit=digest(explicit), changed=digest(changed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report"):
        p.add_argument("--" + flag, type=Path, required=True)
    a = p.parse_args()
    _, graph, _ = next(cases())
    sources = []
    for duplicate in (False, True):
        if duplicate:
            for name in ("a", "b"):
                graph.graph.node.append(h.make_node("Add", ["start", "stop"], [name]))
                graph.graph.output.append(tensor(name, []))
        sources.append(invoke(a.driver, ["--format=onnx"], graph.SerializeToString(deterministic=True)))
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(compare, product((False, True), ("mini", "ref"), (False, True), (0, 1, 9))))
    assert len(rows) == 24
    # The original graph has no mergeable pair. Adding two identical
    # producers makes the optional transformation observable.
    assert len({r["native"] for r in rows if not r["duplicate"]}) == 6
    assert len({r["native"] for r in rows if r["duplicate"]}) == 12
    a.report.write_text(json.dumps(rows, indent=2) + "\n")
