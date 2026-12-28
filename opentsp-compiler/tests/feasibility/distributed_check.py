"""Compile a residual diamond with an owner revisit. Reconcile OTS with real ISS events."""

import json
import os
import re
import subprocess
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import permutations
from pathlib import Path
from queue import Queue

import numpy as np
from onnx.reference import ReferenceEvaluator
from tspc import iss, machine, runtime

from compiler_check import source
from planner import check, lower

NODES = [("Add", -2, -1), ("Mul", 0, -2), ("Sub", 0, -1), ("Sub", 1, 2), ("Add", 3, 0)]


def compile_static(graph, owners, profile, directory):
    v = f"vector<{graph.shape[1]}xf32>"
    mlir = ["module {", f"func.func @tile(%a: {v}, %b: {v}) -> {v} {{"]
    names = {-2: "%a", -1: "%b"}
    for i, ((op, x, y), rank) in enumerate(zip(graph.ops, owners, strict=True)):
        names[i] = f"%v{i}"
        mlir.append(
            f"{names[i]} = arith.{op}f {names[x]}, {names[y]} {{tsp_part.chip = {rank} : i64}} : {v}"
        )
    mlir.extend([f"return {names[i]} : {v}", "}", "}"])
    prefix = Path(directory).resolve() / "diamond"
    l1 = prefix.with_suffix(".mlir")
    l1.write_text(
        subprocess.run(
            [os.environ["TSPC_OPT"], f"--tspc-machine={profile}", "--mlir-print-op-generic"],
            text=True,
            input="\n".join(mlir),
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
    )
    manifest = prefix.with_suffix(".json")
    subprocess.run(
        [
            os.environ["TSPC_SCHED"],
            "--system",
            l1,
            "-o",
            prefix,
            "--manifest",
            manifest,
            "--ots-asm",
            os.environ["OTS_ASM"],
            f"--machine={profile}",
        ],
        check=True,
    )
    return json.loads(manifest.read_text())


def parse(manifest):
    events = []
    for chip, c in enumerate(manifest["chip"]):
        for line in Path(c["ots"]).read_text().splitlines():
            if line.startswith("bundle"):
                time = int(re.search(r"@cycle=(\d+)", line)[1])
            if "C2C." in line:
                op, peer, link = re.search(r": (send|receive) (0x\w+), (0x\w+),", line).groups()
                events.append((op, chip, int(peer, 16), int(link, 16), time))
    return events


def audit(events, m, owners, limits):
    # Static four-chip experiment. A topology endpoint has one peer.
    peer = {}
    for a, b in m["topology"]:
        for x, y in [(a, b), (b, a)]:
            check(tuple(x) not in peer, "duplicate endpoint")
            peer[tuple(x)] = tuple(y)
    tx, rx = defaultdict(list), defaultdict(list)
    for op, c, d, port, t in events:
        check((c, port) in peer and peer[c, port][0] == d, "peer")
        (tx[c, d] if op == "send" else rx[d, c]).append(t)
    a, b, c, d, again = owners
    # One copy may be forwarded from the first consumer to its sibling.
    # The fan-out must be rooted at a, with causal order at the relay.
    fan = set(tx) - {(b, d), (c, d), (d, again)}
    trees = ({(a, b), (a, c)}, {(a, b), (b, c)}, {(a, c), (c, b)})
    check(
        again == a
        and len(set(owners)) == 4
        and set(tx) == set(rx)
        and len(tx) == 5
        and fan in trees,
        "edge set",
    )
    check(m["transfers"] == 5 and m["transferred_planes"] == 20, "payload")
    peak = 0
    for e, send in tx.items():
        recv = rx[e]
        check(len(send) == len(recv) == 4, "plane count")
        check(all(y - x >= limits["cycles_per_vector"] for x, y in zip(send, send[1:])), "spacing")
        check(all(y > x for x, y in zip(recv, recv[1:])), "FIFO")
        for i, (x, y) in enumerate(zip(send, recv)):
            check(y - x >= limits["link_latency_max"], "early")
            # Count equal-cycle releases conservatively after arrival.
            peak = max(peak, i + 1 - sum(t < x + limits["link_latency_min"] for t in recv))
    check(peak <= limits["rx_depth"], "overflow")
    for first, second in ((b, c), (c, b)):
        if (first, second) in fan:
            check(all(y > x for x, y in zip(rx[a, first], tx[first, second])), "relay causality")
    return peak


class Observed:
    """Count every host SRAM access to the ISS used by Runtime."""

    def __init__(self, device):
        self.device = device
        self.io = []
        self.done = False

    def run(self, **options):
        check(not self.done, "duplicate issue")
        result = self.device.run(**options)
        check(result["reason"] == "done", "incomplete launch")
        self.done = True
        return result

    def __getattr__(self, name):
        return getattr(self.device, name)

    def read_words(self, c, s, a, n):
        check(self.done, "premature return")
        self.io.append(("read", c, s, a, n))
        return self.device.read_words(c, s, a, n)

    def write_words(self, c, s, a, data):
        check(not self.done and len(data) % self.device.vlanes == 0, "late write or short word")
        self.io.append(("write", c, s, a, len(data) // self.device.vlanes))
        return self.device.write_words(c, s, a, data)

    def restart(self):
        check(self.done, "in-flight restart")
        self.device.restart()
        self.done = False
        self.device.observe_link_receives()


def run(m, model, profile, options, events):
    device = Observed(iss.load_binding().System(profile, 4, **options))
    rt = runtime.Runtime(m, {}, os.environ["OTS_ASM"], device=device)
    device.observe_link_receives()
    requests = Queue()
    width = device.vlanes
    barrier = threading.Barrier(2, timeout=20)
    expected = Counter((c, t, link) for op, c, d, link, t in events if op == "receive")
    allowed = []
    for c, chip in enumerate(m["chip"]):
        for item in chip["args"]:
            home = item["home"]
            allowed.extend(("write", c, s, home["addr"], 1) for s in home["slices"])
    for item in m["results"]:
        home = item["home"]
        allowed.extend(("read", item["chip"], s, home["addr"], 1) for s in home["slices"])

    def invoke(seed):
        rng = np.random.default_rng(seed)
        args = [rng.integers(-7, 8, (1, width)).astype(np.float32) for _ in range(2)]
        ref = ReferenceEvaluator(model).run(None, dict(zip(("a", "b"), args)))[0]
        barrier.wait()
        reply = Future()
        requests.put((args, ref, seed, reply))
        return reply.result(timeout=30)

    def service():
        args, ref, seed, reply = requests.get(timeout=30)
        try:
            device.io.clear()
            results, cycles = rt.step([a[0] for a in args], [None])
            check(Counter(allowed) == Counter(device.io), "unexpected host payload")
            got = Counter(
                (c, t, port) for c in range(4) for t, port in device.drain_link_receives(c)
            )
            check(got == expected, ("receipt mismatch", expected, got))
            check(cycles >= m["timing_table"]["schedule_end"], "early completion")
            per_chip = [device.cycles(i) for i in range(4)]
            check(min(per_chip) > 0 and max(per_chip) == cycles, "idle chip")
            np.testing.assert_array_equal(results[0].view("u4"), ref[0].view("u4"), strict=True)
            reply.set_result(
                dict(
                    seed=seed,
                    cycles=cycles,
                    per_chip=per_chip,
                    receives=sum(got.values()),
                    host_words=len(device.io),
                )
            )
        except BaseException as e:
            reply.set_exception(e)

    with ThreadPoolExecutor(2) as pool:
        clients = [pool.submit(invoke, s) for s in (53, 97)]
        for _ in clients:
            service()
        return [c.result() for c in clients]


def experiment(profile, order):
    machine.use(profile)
    w = machine.load(profile).vlanes
    model = source(1, w, NODES)
    limits = machine.load(profile).c2c
    with tempfile.TemporaryDirectory() as work:
        m = compile_static(lower(model, w), order, profile, work)
        check(
            m["chips"] == 4 and len(m["results"]) == 1 and m["results"][0]["chip"] == order[-1],
            "mapping",
        )
        # Source operands of the four operations, excluding all produced
        # intermediates. A synthesized extra host input must fail.
        external = dict(zip(order[:4], ([0, 1], [0], [1], [])))
        for c, chip in enumerate(m["chip"]):
            check(sorted(a["index"] for a in chip["args"]) == external[c], "host operands")
            desired = [op for (op, _, _), rank in zip(lower(model, w).ops, order) if rank == c]
            actual = re.findall(r"VXM\[\d+\]: (\w+)\.f32", Path(chip["ots"]).read_text())
            check(actual == desired, "rank computation")
        events = parse(m)
        peak = audit(events, m, order, limits)
        negatives = {}
        for i, (op, c, d, link, t) in enumerate(events):
            for reason, change in (("plane count", []), ("peer", [(op, c, c, link, t)])):
                try:
                    audit(events[:i] + change + events[i + 1 :], m, order, limits)
                except ValueError as exc:
                    check(str(exc) == reason, "wrong verifier diagnostic")
                    negatives[reason] = negatives.get(reason, 0) + 1
                else:
                    raise ValueError("surviving mutation")
        for reason, key, val in [
            ("early", "link_latency_max", 229),
            ("overflow", "rx_depth", 0),
            ("spacing", "cycles_per_vector", 25),
        ]:
            try:
                audit(events, m, order, {**limits, key: val})
            except ValueError as exc:
                check(str(exc) == reason, exc)
                negatives[reason] = 1
            else:
                raise ValueError("accepted invalid limits")
        calls = []
        for opts in (dict(link_latency=209), dict(link_latency=228), dict(link_jitter_seed=7)):
            calls.extend(dict(item, **opts) for item in run(m, model, profile, opts, events))
        check(len({r["cycles"] for r in calls}) == 1, "unstable timing")
        return dict(
            profile=profile,
            order=order,
            peak=peak,
            events=events,
            rejections=negatives,
            calls=calls,
        )


if __name__ == "__main__":
    print(
        json.dumps(
            [
                experiment(p, o)
                for p in ("mini", "ref")
                for ranks in permutations(range(4))
                for o in [ranks + ranks[:1]]
            ],
            indent=2,
            sort_keys=True,
        )
    )
