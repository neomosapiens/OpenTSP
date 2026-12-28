"""The timing table of a compiled step function.

A tspc program is static: every instruction has its dispatch cycle, the instruction fetches are planned, and every
C2C receive waits for the link's longest latency. So one run of the step function takes the same number of device
cycles every time, whatever the inputs and at every link latency. `tspc-sched --system` writes the schedule's end
into the manifest (`timing_table.schedule_end`: one more than the last dispatch cycle of any chip, the result
writes). The ISS runs a few cycles past that (2 to 10 in the programs measured: it retires when its queues and
fetch front ends are quiescent), so the build measures the exact figure once on the ISS (`calibrate`): one run
with zero inputs whose rows are all padding rows (they write only the pools' sink words), recorded as
`timing_table.run_cycles`. The backend then checks every real run against it, and the simulator uses it.
"""
import json

import numpy as np

from tspc import iss


def rows_of(manifest):
    """The rows per wave (R) of a system manifest: one runtime map set per wave row."""
    rows = [m.get("row", 0) for c in manifest["chip"] for m in c.get("runtime", [])]
    return 1 + max(rows, default=0)


def zero_args(manifest):
    """Arguments for a calibration run: zero vectors, and 0 for the runtime rows the patch sites read."""
    idx = {a["index"]: a["home"] for c in manifest["chip"] for a in c["args"]}
    patched = {p["arg"] for c in manifest["chip"] for p in c.get("patches", [])}
    runtime = [r for c in manifest["chip"] for r in c.get("runtime", []) if "arg" in r]
    gmap = {r["arg"] for r in runtime if r.get("kind") == "gmap"}
    n = 1 + max([*idx, *patched, *(r["arg"] for r in runtime)], default=-1)      # a row can have no other use than a map
    from tspc import tile_ref
    return [0 if (i in patched or i in gmap or idx.get(i) is None) else np.zeros(tile_ref.VL, np.float32) for i in range(n)]


def calibrate(rt, path=None, *, args=None, rows=None):
    """Measure one run of `rt` (a tspc.runtime.Runtime) on the ISS and record it in the manifest's timing table
    (and in the manifest file at `path`). Returns the run cycles."""
    m = rt.m
    table = m.setdefault("timing_table", {})
    rows = rows_of(m) if rows is None else rows
    with iss.calibration():
        _, cycles = rt.step(zero_args(m) if args is None else args, [None] * rows)
    table["run_cycles"] = int(cycles)
    table["source"] = "iss"
    table["rows"] = rows
    if path:
        with open(path, "w") as f:
            json.dump(m, f)
    return int(cycles)
