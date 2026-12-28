"""Exercise advisory replay on two real compiler candidates and held-out ISS feeds."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx import TensorProto, helper
from opentsp_configurator import recommend, validate
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.evaluation import observe
from tspc.pipeline import compile_onnx


def run():
    def v(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [47])

    graph = helper.make_graph(
        [helper.make_node("Mul", ["x", "y"], ["p"]), helper.make_node("Sub", ["p", "x"], ["z"])],
        "cost",
        [v("x"), v("y")],
        [v("z")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    rng = np.random.default_rng(614)
    arrivals = [(i * 50, "A") for i in range(12)]
    training = {k: rng.standard_normal(47, dtype=np.float32) for k in ("x", "y")}
    hidden = [{k: rng.standard_normal(47, dtype=np.float32) for k in training} for _ in arrivals]
    with TemporaryDirectory() as d:
        candidates = [
            compile_onnx(m, config=DeploymentConfig(route=kind), work_dir=d)
            for kind in ("reference", "static")
        ]
        evidence = [observe(c, training, scenario="A") for c in candidates]
        advice = recommend(evidence, arrivals, chips=1, deadline_cycles=500)
        predicted = {r["deployment"]: r["p99"] for r in advice["candidates"]}
        measured = {}
        for c in candidates:
            finish = 0
            latencies = []
            with load(c) as handle:
                for (start, _), args in zip(arrivals, hidden, strict=True):
                    got = handle.invoke(args)
                    np.testing.assert_array_equal(
                        got.outputs["z"], args["x"] * args["y"] - args["x"]
                    )
                    finish = max(start, finish) + got.cycles
                    latencies.append(finish - start)
            measured[c.identity] = max(latencies)
        results = validate(predicted, measured)
        if results["reversals"] or results["worst_error"]:
            raise ValueError("serial replay differs from observed device cycles")
        return dict(advice=advice, measured=measured, check=results, observations=evidence)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(), indent=2, sort_keys=True) + "\n")
