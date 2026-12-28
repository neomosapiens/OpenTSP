#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline, model-independent stream placement for an indexed-I/O implementation.

Generate a deterministic integer-valued, two-matrix test from the machine
geometry. The normal IR-0..IR-4 passes produce every candidate. Only the
assignment of physical resources changes. The score is the sum of measured
RTL clocks for the two contractions, with and without a first-index reduction.
No model files, saved instruction streams or input text are accepted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper

from tspc import machine
from tspc.compilation import file_digest
from tspc._indexed_io import _encode, flat


def workload(lanes, columns, groups):
    n, k = lanes * groups - 3, lanes * columns
    rng = np.random.default_rng(90)
    ports = lambda name: h.make_tensor_value_info(name, T.INT32, [1])
    samples = {name: rng.integers(-1, 2, size=shape).astype(np.float32) for name, shape in [
        ("a", (n + 2, k)), ("b", (7, k)), ("u", (k, k)), ("v", (n, k))]}
    nodes = [h.make_node("Gather", ["a", "address"], ["x"]),
             h.make_node("Gather", ["b", "tick"], ["y"]), h.make_node("Add", ["x", "y"], ["z"])]
    src = "z"
    for weight in ("u", "v"):
        low, high, dst = weight + "_low", weight + "_high", weight + "_out"
        nodes += [h.make_node("Cast", [src], [low], to=T.FLOAT16),
                  h.make_node("Cast", [low], [high], to=T.FLOAT),
                  h.make_node("Gemm", [high, weight], [dst], transB=1)]
        src = dst
    nodes += [h.make_node("ArgMax", [src], ["index"], axis=1, keepdims=0),
              h.make_node("Cast", ["index"], ["selection"], to=T.INT32)]
    graph = h.make_graph(nodes, "retrieval", [ports("address"), ports("tick")], [ports("selection")],
                         [numpy_helper.from_array(val, name) for name, val in samples.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    # No rounding is lost on these small integer dot products.
    x = samples["a"][0] + samples["b"][0]
    expected = int(np.argmax((x @ samples["u"].T) @ samples["v"].T))
    return model, expected


def run(cmd, payload=None):
    p = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError((p.stderr[:512] + p.stdout[:224]).decode(errors="replace"))
    return p.stdout


def probe(path, lanes, columns, groups):
    model, expected = workload(lanes, columns, groups)
    model_file = path / "probe.onnx"
    model_file.write_bytes(model.SerializeToString(deterministic=True))
    raw = run([os.environ["TSPC_IMPORT"], "--format=onnx", "--expand-estimators", model_file])
    ir1 = run([os.environ["TSPC_OPT"], "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], raw)
    return ir1, expected, file_digest(model_file)


def measure(core, target, prefix, root, program, expected):
    folder = root / str(prefix)
    folder.mkdir()
    m = folder / (target["profile"] + ".json")
    m.write_text(json.dumps(target))
    code = run([os.environ["TSPC_OPT"], f"--tspc-machine={m}", "--tsp-distribute",
                "--tsp-tile=approximate-f32-matmul=true", "--tsp-schedule", "--emit-bytecode",
                "--mlir-print-op-on-diagnostic=false"], program)
    frozen, payload = folder / "plan", folder / "data"
    run([os.environ["TSPC_SCHED"], f"--machine={m}", "-", "-o", payload, "--manifest", frozen], code)
    plan = json.loads(frozen.read_bytes())
    images, data, _ = _encode(machine.load(m), payload.read_bytes(), plan, 65535)
    ir, ext = folder / "flat", folder / "ddr.bin"
    with ir.open("w") as stream:
        flat(images, stream)
    ext.write_bytes(data)
    (folder / "program.json").write_text(json.dumps(images))
    dump = folder / "dump"
    iss = run([os.environ["TANG_SIM"], os.environ["TANG_PROFILE"], folder, "--dump", dump, "1", "0"])
    if iss.decode().splitlines()[0] != f"tokens {expected}":
        raise RuntimeError("incorrect ISS index " + iss.decode().splitlines()[0])
    result = run([core, ir, ext, "--check", dump, "1", "0"]).decode().splitlines()
    if result[-1] != "passed" or f"token {expected}" not in result:
        raise RuntimeError(f"invalid probe result {result[:2]}")
    clocks = [int(line.split()[-1]) for line in result if line.startswith(("matvec", "contract"))]
    if not all(any(line.startswith(kind) for line in result) for kind in ("matvec", "contract")):
        raise RuntimeError("missing contraction")
    placement = dict(ingress=plan["ingress"], assignment=plan["timing"] + plan["slices"])
    return dict(clocks=sum(clocks), stages=clocks, placement=placement)

def gap(m, q, row, write):
    return m.queues[q][2 + 2 * int(row == "W") + int(write)]


def times(m, row, first, i, q):
    write = i + m.timing["receive"][0] + gap(m, q, row, False) - m.layout["c2c_rx_gap"]
    read = first - m.timing["read"][0] - m.layout["mxm_in_gap"] + gap(m, q, "W", True)
    return write, read


def edges(m, streams, west, east, pattern, first):
    candidates = {}
    for i in range(streams):
        slot = []
        for q, name, *g in m.queues:
            if not name.startswith("MEM[") or q // 4 in (west // 4, east // 4) or min(g) < 0:
                continue
            w, r = times(m, pattern[i % len(pattern)], first, i, q)
            d = r - w
            if 2 < d < 2 * streams and d != streams:
                slot.append((d, q, w, r))
        if not slot:
            return {}
        candidates[i] = sorted(slot)
    return candidates


def match(m, west, east, pattern, first, delay, phase):
    streams = 16
    available = edges(m, streams, west, east, pattern, first)
    if not available:
        return None
    owner = {}
    assigned = [None] * streams

    def add(i, used):
        for edge in available[i]:
            _, q, _, _ = edge
            if q not in used:
                used.add(q)
                if q not in owner or add(owner[q], used):
                    assigned[i], owner[q] = edge, i
                    return True
        return False

    if not all(add(i, set()) for i in range(streams)):
        return None
    load = {}
    for _, q, w, r in assigned:
        for t in (w, r):
            k = (q % 4, t % streams)
            load[k] = load.get(k, 0) + 1
    collisions = sum(n * (n - 1) // 2 for n in load.values())
    key = collisions, sum(slot[0] for slot in assigned), pattern
    return key, dict(ingress=pattern, assignment=[west, east, first, delay, phase, *[slot[1] for slot in assigned]])


def representatives(m):
    west = list(range(0, m.slices_per_hemisphere, 4))
    east = [44 + i for i in west]
    start = m.timing["read"][0] + m.layout["mxm_in_gap"] - m.layout["c2c_rx_gap"] + m.timing["receive"][0]
    delay = m.vlanes - m.timing["abc"][0]
    for w, e in itertools.product(west, east):
        for t in range(start, start + 3 * 16):
            valid = []
            for p in itertools.product("EW", repeat=4):
                pattern = "".join(p)
                if p[:2] == p[2:]:
                    pattern = pattern[:2] if p[0] != p[1] else p[0]
                if len(pattern) == 4 and pattern.count("W") > 1:
                    continue  # Xlb3 has only one physical west receive queue
                candidate = match(m, w, e, pattern, t, delay, m.fetch_rate)
                if candidate:
                    valid.append(candidate)
            if valid:
                yield min(valid, key=lambda item: item[0])[1]


def neighbors(m, plan):
    pattern = plan["ingress"]
    west, east, first, delay, phase, *assignment = plan["assignment"]
    for i, j in itertools.combinations(range(len(assignment)), 2):
        perm = assignment.copy()
        perm[i], perm[j] = perm[j], perm[i]
        for p in (i, j):
            w, r = times(m, pattern[p % len(pattern)], first, p, perm[p])
            if not (2 < r-w < 32 and r-w != 16):
                break
        else:
            yield dict(ingress=pattern, assignment=[west, east, first, delay, phase, *perm])


def phases(m, plan, *, step):
    west, east, first, _, _, *permutation = plan["assignment"]
    # Half a block is available after accounting for instruction fetch.
    period = m.f16_rows * 2
    slack = period - m.fetch_latency - (m.fetch_block + m.fetch_rate-1)//m.fetch_rate - 1
    center = period//2 - m.timing["abc"][0]
    for delay in range(0, period - m.timing["abc"][0], step):
        for phase in range(0, slack, step):
            if phase and 0 < phase + center - delay < slack:
                yield dict(ingress=plan["ingress"], assignment=[west, east, first, delay, phase, *permutation])


def trial(task):
    core, root, plain, programs, i, placement = task
    spec = dict(plain, stream_placement=placement) if placement else plain
    try:
        with tempfile.TemporaryDirectory(dir=root) as case:
            results = [measure(core, spec, j, Path(case), ir, expected)
                       for j, (ir, expected, _) in enumerate(programs)]
    except (ValueError, RuntimeError) as exc:
        return dict(id=i, placement=placement, failure=str(exc))
    return dict(id=i, placement=results[0]["placement"], clocks=sum(r["clocks"] for r in results),
                stages=[r["stages"] for r in results])


def search(profile, core, jobs, output, workloads):
    m = machine.load(profile)
    plain = m.raw.copy()
    plain.pop("stream_placement", None)
    with tempfile.TemporaryDirectory() as work, ProcessPoolExecutor(max_workers=jobs) as pool:
        root = Path(work)
        programs = []
        for i, (cols, rows) in enumerate(workloads):
            sub = root / str(i)
            sub.mkdir()
            programs.append(probe(sub, m.vlanes, cols, rows))

        baseline = trial((core, root, plain, programs, 0, None))
        if "failure" in baseline:
            raise RuntimeError(baseline["failure"])
        observations = [baseline]
        seen = set()

        def stage(candidates):
            batch = []
            for candidate in candidates:
                key = json.dumps(candidate, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    batch.append((core, root, plain, programs, len(seen), candidate))
            observations.extend(pool.map(trial, batch))
            best = min((r for r in observations if "clocks" in r), key=lambda item: (item["clocks"], item["id"]))
            print(len(observations), "placements, best RTL clocks", best["clocks"], flush=True)
            report = dict(profile=m.profile, core_sha256=file_digest(core), shapes=workloads,
                          model_sha256=[p[2] for p in programs], baseline=baseline, best=best, trials=observations)
            output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
            return best

        best = stage(representatives(m))
        # First search in fetch quanta, then allow each legal clock
        # offset. Keep the coarse incumbent in the comparison.
        for step in (m.fetch_rate, 1):
            while True:
                old = best
                best = stage(neighbors(m, best["placement"]))
                best = stage(phases(m, best["placement"], step=step))
                if best["clocks"] >= old["clocks"]:
                    break
        return best["placement"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", required=True)
    cli.add_argument("--core", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("-j", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(search(args.profile, args.core, args.j, args.report, [(10, 15), (12, 11)])))


if __name__ == "__main__":
    main()
