"""Cross-check placement feasibility and run selected emitted images on the ISS."""

import json
import resource
import time
from collections import Counter
from hashlib import sha256

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

import oracle
import planner
from planner import check


def source(rows, width, nodes):
    def value(name):
        return h.make_tensor_value_info(name, T.FLOAT, [rows, width])

    names = {-2: "a", -1: "b"}
    ops = []
    for i, (op, x, y) in enumerate(nodes):
        names[i] = f"t{i}"
        ops.append(h.make_node(op, [names[x], names[y]], [names[i]]))
    graph = h.make_graph(ops, "pointwise", [value("a"), value("b")], [value(names[i])])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)])


def exhaustive():
    frozen = oracle.inventory()
    digest = sha256(json.dumps(frozen).encode()).hexdigest()
    check(
        digest == "8cad7e3e61ce0961b6ff6c93c3d8220ec8db2e06ca4c259012ef1c7f09795fac",
        "inventory changed",
    )
    results = Counter()
    start = time.monotonic()
    for d, s, m, expected in frozen:
        steps = planner.plan(d, s, m)
        exact = planner.search(d, s, m, True)
        check(bool(exact) == expected, "inconsistent exhaustive verdict")
        if exact:
            oracle.verify(d, s, m, exact)
        check((steps is not None) == expected, (d, s, m, steps, expected))
        if steps:
            oracle.verify(d, s, m, steps)
            results["feasible"] += 1
            if not planner.serial(d, s, m):
                results["rescued"] += 1
            if not planner.plan(d, s, m, replay=False):
                results["replay_required"] += 1
        else:
            results["infeasible_in_model"] += 1
    return dict(results, inventory=digest, seconds=round(time.monotonic() - start, 3))


def native():
    from tspc import machine

    # Three-slot pressure at t3. Keep t0 and discard t1 before t3,
    # then recompute t1. All arithmetic is exact on these inputs.
    diamond = [("Add", -2, -1), ("Sub", 0, -1), ("Add", 0, 1), ("Sub", 0, 2), ("Mul", 1, 3)]
    chain = [("Add", i - 1 if i else -2, -1) for i in range(24)]
    cases = [
        ("chain", 1, 2, chain),
        ("recompute", 1, 3, diamond),
        ("stream", 8, 2, diamond[:2]),
        ("both", 4, 3, diamond),
        ("repeat", 3, 2, [("Mul", -2, -1), ("Add", 0, 0)]),
    ]
    verdict = []
    for profile in ("mini", "ref"):
        width = machine.load(profile).vlanes
        for label, rows, s, nodes in cases:
            model = source(rows, width, nodes)
            p = planner.lower(model, width)
            if label in ("recompute", "both"):
                check(oracle.once_peak(p.deps) == 4, "single evaluation bound")
                check(planner.plan(p.deps, 3, (7,) * 5, replay=False) is None, "replay necessary")
                check(planner.plan(p.deps, 2, (3,) * 5) is None, "minimum")
            if label == "stream":
                check(rows > s, "full producer fits")
            for seed in (42, 99):
                rng = np.random.default_rng(seed)
                feeds = {k: rng.integers(1, 7, (rows, width)).astype(np.float32) for k in p.names}
                ref = ReferenceEvaluator(model).run(None, feeds)[0]
                got, record = planner.run(model, profile, feeds, s)
                np.testing.assert_array_equal(got.view("u4"), ref.view("u4"), strict=True)
                verdict.append(dict(record, profile=profile, case=label, seed=seed))
    return verdict


def sweep(profile):
    from tspc import machine

    w = machine.load(profile).vlanes
    counts = Counter()
    dig = sha256()
    for index, (d, s, m, expected) in enumerate(oracle.inventory()):
        if not expected:
            continue
        # Use distinct, order-sensitive graph instances. No floating-point
        # tolerance, host arithmetic fallback or reuse of a previous image.
        nodes = []
        for i, parents in enumerate(d):
            x, y = parents if len(parents) == 2 else (parents[0], -1) if parents else (-2, -1)
            nodes.append(("Sub" if (index + i) % 2 else "Add", x, y))
        model = source(1, w, nodes)
        rng = np.random.default_rng(1000 + index)
        feeds = {k: rng.integers(-15, 16, (1, w)).astype(np.float32) for k in ("a", "b")}
        expected_result = ReferenceEvaluator(model).run(None, feeds)[0]
        got, record = planner.run(model, profile, feeds, s, m)
        oracle.verify(d, s, m, record["steps"])
        np.testing.assert_array_equal(got.view("u4"), expected_result.view("u4"), strict=True)
        dig.update(json.dumps([index, record], sort_keys=True).encode())
        counts["matched"] += 1
        counts["cycles"] += record["cycles"]
        counts["max_image_bytes"] = max(counts["max_image_bytes"], record["image_bytes"])
    check(counts["matched"] == 632, "missing witness")
    return dict(counts, receipts=dig.hexdigest())


def scale():
    data = []
    for n in (256, 4096, 65536):
        d = ((),) + tuple((i - 1,) for i in range(1, n))
        start = time.monotonic()
        steps = planner.plan(d, 2, (3,) * n)
        elapsed = time.monotonic() - start
        check(len(steps) == 2 * n - 1, "unbounded chain")
        oracle.verify(d, 2, (3,) * n, steps)
        data.append(
            dict(
                vertices=n,
                seconds=round(elapsed, 6),
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    return data


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                planner=exhaustive(),
                scale=scale(),
                native=native(),
                sweep={p: sweep(p) for p in ("mini", "ref")},
            ),
            sort_keys=True,
            indent=2,
        )
    )
