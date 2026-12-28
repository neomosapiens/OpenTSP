"""Make singleton page-slot retries reproducible through bytecode and assembly."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import compiler_device_execution as device
from compiler_device_extents import cases


def check(args, name, graph, dims, mode):
    model = graph.SerializeToString(deterministic=True)
    root = device.invoke(args.driver, ["--format=onnx"], model)
    machine = "--tspc-machine=mini"
    base_flags = [machine, "--tsp-semantics=bind=0:" + "x".join(map(str, dims)), "--tsp-structure"]
    if mode == "selected":
        base_flags.append("--tsp-merge")
    base_flags += ["--tsp-distribute", "--tsp-tile"]

    # 1. Authentic default schedule (do not force retries; verify exact corruption detection & ISS execution).
    def_sched = "--tsp-schedule=mandatory-only=true" if mode == "mandatory" else "--tsp-schedule"
    def_ir = device.invoke(args.opt, base_flags + [def_sched], root)
    def_levels = re.search(rb"fetch_density = array<i64: ([\d, ]+)>", def_ir)
    assert def_levels is not None, "missing schedule fetch_density on default schedule"
    def_values = list(map(int, def_levels[1].split(b",")))
    assert def_values and all(v >= 0 for v in def_values), def_values
    # Verify reparsing untampered default schedule succeeds.
    ok_def = subprocess.run([args.opt, machine], input=def_ir, capture_output=True)
    assert ok_def.returncode == 0, ok_def.stderr[:300]
    # Corrupt default density (0 -> 1, or nonzero -> 0) and assert verifier rejects.
    def_mut = [1 if v == 0 else 0 for v in def_values]
    def_mut_bytes = (", ".join(map(str, def_mut))).encode()
    def_changed = def_ir[:def_levels.start(1)] + def_mut_bytes + def_ir[def_levels.end(1):]
    assert def_changed != def_ir
    def_rejected = subprocess.run([args.opt, machine], input=def_changed, capture_output=True)
    assert def_rejected.returncode == 1 and b"inconsistent schedule fetch_density" in def_rejected.stderr, def_rejected.stderr[:300]
    _, def_manifest, def_record = device.compile_program(args, "mini", mode, model, [dims])
    assert def_record["dispatch"]["verified_blocks"] == def_manifest["text_blocks"] > 0

    # 2. Explicit min-fetch-density=1 (exercises original nonzero retry assertion verbatim + tamper + ISS execution).
    floor_sched = "--tsp-schedule=" + ("mandatory-only=true " if mode == "mandatory" else "") + "min-fetch-density=1"
    ir = device.invoke(args.opt, base_flags + [floor_sched], root)
    assert ir.count(b"min_fetch_density = 1 : i64") == 1, "missing min_fetch_density = 1 record"
    levels = re.search(rb"fetch_density = array<i64: ([\d, ]+)>", ir)
    assert levels and any(map(int, levels[1].split(b","))), "missing retried page slot reservations"
    floor_values = list(map(int, levels[1].split(b",")))
    assert all(v >= 1 for v in floor_values), floor_values
    ok_floor = subprocess.run([args.opt, machine], input=ir, capture_output=True)
    assert ok_floor.returncode == 0, ok_floor.stderr[:300]
    # Corrupt floor density (1 -> 0 / all -> 0) and assert verifier rejects.
    changed = ir[:levels.start(1)] + re.sub(rb"\d+", b"0", levels[1]) + ir[levels.end(1):]
    assert changed != ir
    rejected = subprocess.run([args.opt, machine], input=changed, capture_output=True)
    assert rejected.returncode == 1 and b"inconsistent schedule fetch_density" in rejected.stderr, rejected.stderr[:300]
    # Corrupt floor metadata (1 -> 0) and assert verifier rejects.
    floor_changed = ir.replace(b"min_fetch_density = 1 : i64", b"min_fetch_density = 0 : i64", 1)
    assert floor_changed != ir
    floor_rej = subprocess.run([args.opt, machine], input=floor_changed, capture_output=True)
    assert floor_rej.returncode == 1, floor_rej.stderr[:300]
    # Execute forced-floor program through full assembly and ISS verification.
    _, manifest, record = device.compile_program(
        args, "mini", mode, model, [dims], schedule_opts="min-fetch-density=1"
    )
    assert record["dispatch"]["verified_blocks"] == manifest["text_blocks"] > 0
    return dict(
        id=name + "/" + mode,
        default_density=def_values,
        default_cycles=def_record.get("cycles"),
        default_verified_blocks=def_record["dispatch"]["verified_blocks"],
        density=floor_values,
        floor_cycles=record.get("cycles"),
        **record,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("opt", "sched", "driver", "report"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    _, graph, _ = next(cases())
    targets = (("nonzero-4x5", (4, 5)), ("nonzero-2x11", (2, 11)))
    results = [check(args, name, graph, dims, mode) for name, dims in targets for mode in ("mandatory", "selected")]
    assert len(results) == 4
    args.report.write_text(json.dumps(results, indent=2) + "\n")
