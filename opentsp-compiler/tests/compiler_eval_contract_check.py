#!/usr/bin/env python3
"""Compiler-side evaluation contract, runtime capabilities, and direct-path check.

Must execute cleanly with zero dependency on `opentsp_configurator`, `torch`,
`transformers`, or `opentsp_models`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from onnx import TensorProto as T, helper as h

from tspc import machine
from tspc.contracts import DeploymentConfig
from tspc.deployment import ISSDriver, load
from tspc.evaluation import (
    estimate,
    evaluate,
    observe,
    runtime_capabilities_record,
)
from tspc.pipeline import compile_onnx
from tspc.semantic import import_program


def _build_f32_graph(length: int = 47):
    def vec(name: str):
        return h.make_tensor_value_info(name, T.FLOAT, [length])

    nodes = [
        h.make_node("Mul", ["x", "y"], ["t0"]),
        h.make_node("Add", ["t0", "x"], ["t1"]),
        h.make_node("Sub", ["t1", "y"], ["t2"]),
        h.make_node("Add", ["t2", "t0"], ["z"]),
    ]
    graph = h.make_graph(nodes, "eval_contract_dag", [vec("x"), vec("y")], [vec("z")])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)])


def _expected(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    t0 = x * y
    t1 = t0 + x
    t2 = t1 - y
    return t2 + t0


def check_eval_and_capabilities(work_dir: Path) -> dict:
    model = _build_f32_graph(47)
    rng = np.random.default_rng(703)
    feeds = {
        "x": rng.standard_normal(47, dtype=np.float32),
        "y": rng.standard_normal(47, dtype=np.float32),
    }
    expected = _expected(feeds["x"], feeds["y"])

    program, _ = import_program(model)
    e0 = estimate(program)
    assert e0["level"] == "E0" and e0["operators"]["Mul"] == 1 and e0["operators"]["Add"] == 2

    configs = [
        ("ref_1r", DeploymentConfig(profile="mini", ranks=1, stages=1, route="reference")),
        ("static_1r", DeploymentConfig(profile="mini", ranks=1, stages=1, route="static")),
        ("static_2r", DeploymentConfig(profile="mini", ranks=2, stages=2, route="static")),
    ]
    observed_rows = []
    target = machine.load("mini")

    for label, cfg in configs:
        e1 = estimate(program, cfg)
        assert e1["level"] == "E1"
        dep = compile_onnx(model, config=cfg, work_dir=work_dir)
        e2 = evaluate(dep)
        assert e2["level"] == "E2"
        assert e2["profile"] == "mini", f"missing profile on evaluate(): {e2}"
        assert e2["machine"] == target.sha256
        assert isinstance(e2["requires"], list) and "quiescent-run" in e2["requires"]
        assert e2["input_signatures"] == [
            {"name": "x", "shape": [47], "dtype": "float32"},
            {"name": "y", "shape": [47], "dtype": "float32"},
        ], f"unexpected input_signatures: {e2['input_signatures']}"
        assert isinstance(e2["plane_hops"], int) and e2["plane_hops"] >= 0
        if cfg.ranks == 2:
            assert e2["plane_hops"] > 0 and "observe-c2c" in e2["requires"]

        e3_a = observe(dep, feeds, scenario="eval_s0")
        e3_b = observe(dep, feeds, scenario="eval_s0")
        assert e3_a["level"] == "E3" and e3_a["evidence"] == "ISS"
        assert e3_a["measurement"] == e3_b["measurement"], "observe() measurement must be deterministic"
        assert e3_a["profile"] == "mini"
        assert e3_a["input_signatures"] == e2["input_signatures"]
        assert e3_a["plane_hops"] == e2["plane_hops"]

        # Runtime capabilities from live handle.capabilities AND ISSDriver.describe()
        driver = ISSDriver("mini", cfg.ranks)
        snap_rec = runtime_capabilities_record(
            driver,
            available_chips=cfg.ranks,
            overlap=False,
            max_inflight=1,
            buffer_versions=1,
            input_signatures=e2["input_signatures"],
        )
        assert snap_rec["profile"] == "mini"
        assert snap_rec["machine"] == target.sha256
        assert snap_rec["available_chips"] == cfg.ranks
        assert isinstance(snap_rec["capabilities_digest"], str) and len(snap_rec["capabilities_digest"]) == 64

        with load(dep, driver=driver) as handle:
            live_caps = handle.capabilities
            cap_rec = runtime_capabilities_record(
                live_caps,
                available_chips=cfg.ranks,
                input_signatures=e2["input_signatures"],
            )
            assert cap_rec["profile"] == "mini"
            assert cap_rec["machine"] == target.sha256
            assert cap_rec["transfer_policy"] == cfg.policy
            assert set(e2["requires"]) <= set(cap_rec["features"])
            out = handle.invoke(feeds)
            np.testing.assert_array_equal(out.outputs["z"], expected, strict=True)
            assert out.cycles == e3_a["cycles"]

        observed_rows.append(
            {
                "label": label,
                "deployment": dep.identity,
                "ranks": cfg.ranks,
                "route": dep.route,
                "cycles": e3_a["cycles"],
                "plane_hops": e3_a["plane_hops"],
                "measurement": e3_a["measurement"],
                "capabilities_digest": cap_rec["capabilities_digest"],
            }
        )

    # Impossible overlap flag rejection on runtime_capabilities_record.
    for bad_kw in (
        {"overlap": True, "max_inflight": 1, "buffer_versions": 1},
        {"overlap": True, "max_inflight": 2, "buffer_versions": 1},
        {"overlap": True, "max_inflight": 1, "buffer_versions": 2},
    ):
        try:
            runtime_capabilities_record(ISSDriver("mini", 2), available_chips=2, **bad_kw)
            raise AssertionError(f"expected ValueError for unproved overlap capability {bad_kw}")
        except ValueError:
            pass

    return {"cases": observed_rows}


def check_direct_configuration_isolated() -> dict:
    """Verify direct DeploymentConfig compiles, admits, and executes without configurator/models."""
    script = """
import sys
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        head = fullname.split(".")[0]
        if head in ("opentsp_configurator", "torch", "transformers") or fullname.startswith(
            ("opentsp_models",)
        ):
            raise ModuleNotFoundError("blocked by isolation check: " + fullname)
sys.meta_path.insert(0, Blocker())

import json
from tempfile import TemporaryDirectory
import numpy as np
from onnx import TensorProto as T, helper as h
from tspc.contracts import DeploymentConfig
from tspc.deployment import ISSDriver, admit, load
from tspc.evaluation import evaluate, observe, runtime_capabilities_record
from tspc.pipeline import compile_onnx

def vec(n):
    return h.make_tensor_value_info(n, T.FLOAT, [47])

g = h.make_model(
    h.make_graph(
        [
            h.make_node("Mul", ["x", "y"], ["t0"]),
            h.make_node("Add", ["t0", "x"], ["t1"]),
            h.make_node("Sub", ["t1", "y"], ["t2"]),
            h.make_node("Add", ["t2", "t0"], ["z"]),
        ],
        "direct_dag",
        [vec("x"), vec("y")],
        [vec("z")],
    ),
    opset_imports=[h.make_opsetid("", 18)],
)
rng = np.random.default_rng(703)
x = rng.standard_normal(47, dtype=np.float32)
y = rng.standard_normal(47, dtype=np.float32)
exp = (x * y + x - y) + (x * y)
out_rows = []
with TemporaryDirectory() as td:
    for ranks, stages in ((1, 1), (2, 2)):
        cfg = DeploymentConfig(profile="mini", ranks=ranks, stages=stages, route="static")
        dep = compile_onnx(g, config=cfg, work_dir=td)
        drv = ISSDriver("mini", ranks)
        adm = admit(dep.path, expected_identity=dep.identity, driver=drv)
        assert adm.identity == dep.identity
        with load(dep, driver=drv) as hdl:
            caps = runtime_capabilities_record(hdl.capabilities, available_chips=ranks)
            res = hdl.invoke({"x": x, "y": y})
            np.testing.assert_array_equal(res.outputs["z"], exp, strict=True)
            ev2 = evaluate(dep)
            ev3 = observe(dep, {"x": x, "y": y}, scenario="direct")
            assert res.cycles == ev3["cycles"] and ev2["profile"] == "mini"
            out_rows.append({"ranks": ranks, "cycles": res.cycles, "caps_digest": caps["capabilities_digest"]})
print(json.dumps({"passed": True, "rows": out_rows}))
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"isolated direct-path check failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("driver", "opt", "sched", "report"):
        ap.add_argument("--" + flag, type=Path, required=True)
    args = ap.parse_args()
    os.environ["TSPC_IMPORT"] = str(args.driver)
    os.environ["TSPC_OPT"] = str(args.opt)
    os.environ["TSPC_SCHED"] = str(args.sched)
    if "OTS_ASM" not in os.environ:
        raise RuntimeError("OTS_ASM environment variable is required")

    with TemporaryDirectory(prefix="tspc-eval-contract-") as td:
        eval_report = check_eval_and_capabilities(Path(td))
    direct_report = check_direct_configuration_isolated()
    report = {
        "gate": "7c-eval-contract",
        "eval_and_capabilities": eval_report,
        "isolated_direct_path": direct_report,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
