"""Require automatic and requested cuts with retained SSA values on one chip."""
import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch
import subprocess

import numpy as np
from onnx import helper as h, numpy_helper as nh
from compiler_onnx_import_check import model, tensor
import compiler_device_execution as d


def chain(size, steps):
    nodes = [h.make_node("Sub", ["x", "y"], ["first"])]
    previous = "first"
    for i in range(steps):
        rhs = ("x", "y", "first")[i % 3]
        out = f"v{i}"
        nodes.append(h.make_node("Sub" if i % 2 else "Add", [rhs, previous], [out]))
        previous = out
    nodes += [h.make_node("Add", ["offset", previous], ["biased"]), h.make_node("Neg", ["biased"], ["last"])]
    return model(nodes, [tensor(k, [size]) for k in ("x", "y")],
                 [tensor(k, [size]) for k in ("last", "first", "x", "biased")],
                 [nh.from_array(np.asarray(-7, np.float32), "offset")])


def compare(args, profile, mode, large):
    size, steps, limit = (2065, 34, 0) if large else (41, 17, 5)
    graph = chain(size, steps)
    raw = graph.SerializeToString(deterministic=True)
    root = d.invoke(args.driver, ["--format=onnx"], raw)
    flags = ["--tspc-machine=" + profile, "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    options = [f"image-limit={limit}"] * bool(limit) + ["mandatory-only=true"] * (mode == "mandatory")
    flags += ["--tsp-distribute", "--tsp-tile", "--tsp-schedule=" + " ".join(options)]
    ir = d.invoke(args.opt, flags, root)
    n = ir.count(b"begin_op = ")
    assert n > 1 and b"tsp.schedule =" in ir, "no executable image cuts"
    ops = len(re.findall(rb"^    %", ir, re.M))
    changed, count = re.subn(rb"begin_op = 0 : i64", b"begin_op = 1 : i64", ir, count=1)
    assert count == 1
    rejected = subprocess.run([args.opt, flags[0]], input=changed, capture_output=True)
    assert rejected.returncode == 1 and b"inconsistent schedule images" in rejected.stderr

    def build():
        return d.compile_program(args, profile, mode, raw, image_limit=limit)

    image, meta, record = build()
    assert len(meta["images"]) == n == len(record["dispatch"]["images"])
    assert meta["images"][0]["begin_op"] == 0 and meta["images"][-1]["end_op"] == ops
    for block in meta["images"]:
        assert block["end_op"] > block["begin_op"]
        if limit:
            assert block["end_op"] - block["begin_op"] <= limit
    assert all(block["live_out"] for block in meta["images"][:-1])
    results = []
    for j in range(2):
        original = d.iss.Machine
        actions = []

        class Audited(original):
            def read_vec(self, *a, **kw):
                actions.append("read")
                return super().read_vec(*a, **kw)

            def run(self, *a, **kw):
                actions.append("run")
                return super().run(*a, **kw)

        inputs = {"x": (np.arange(size) % 11 - 8 + j).astype(np.float32),
                  "y": (np.arange(size) % 7 - j * 3).astype(np.float32)}
        ys = d.ReferenceEvaluator(graph).run(None, inputs)
        expected = {o.name: y for o, y in zip(graph.graph.output, ys, strict=True)}
        with patch.object(d.iss, "Machine", Audited):
            observed = d.execute(profile, image, meta, inputs, expected)
        assert actions == ["run"] * n + ["read"] * len(meta["results"]), actions[:15]
        assert len(observed["image_cycles"]) == n and sum(observed["image_cycles"]) == observed["cycles"]
        results.append({k: observed[k] for k in ("observed", "cycles", "image_cycles")})
    assert results[0]["observed"] != results[1]["observed"]
    mutations = {}
    if not large:
        original = d.invoke
        for fault in ("omit", "reverse", "binding", "clobber"):
            def change(tool, flags, data):
                result = original(tool, flags, data)
                if tool != args.sched:
                    return result
                path = Path(flags[flags.index("--manifest") + 1])
                damaged = json.loads(path.read_text())
                images = damaged["images"]
                if fault == "omit":
                    images.pop(1)
                elif fault == "reverse":
                    images[0], images[1] = images[1], images[0]
                elif fault == "binding":
                    images[1]["live_in"][0][1] += 1
                else:
                    _, addr, *slices = images[1]["live_in"][0]
                    images[1]["preload"].append(dict(kind="const", home=dict(addr=addr, slices=slices, dtype="f32"),
                                                     hex="00" * (4 * d.PROFILES[profile])))
                path.write_text(json.dumps(damaged))
                return result
            with patch.object(d, "invoke", side_effect=change):
                try:
                    build()
                except AssertionError as error:
                    assert "image" in str(error) or "live" in str(error), str(error)[:100]
                    mutations[fault] = str(error)[:100]
            assert fault in mutations, ("accepted image corruption", fault)
    return dict(id=f"{profile}/{mode}/{limit}", count=n, ops=ops, rejected=mutations, runs=results, **record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    rows = [compare(args, profile, mode, large) for large in (True, False)
            for profile in (("mini",) if large else ("mini", "ref")) for mode in ("mandatory", "selected")]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
