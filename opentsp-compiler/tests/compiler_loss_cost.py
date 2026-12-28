"""Bound scheduled traffic in the class traversal, independently of host clock speed."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from onnx import helper as h, TensorProto as T
from compiler_onnx_import_check import model, tensor


def build(rows, mode):
    shape = [2, 5, rows // 2]
    g = model([h.make_node("SoftmaxCrossEntropyLoss", ["x", "labels", "weights"], ["loss", "scores"])],
              [tensor("x", shape), tensor("labels", [2, rows // 2], T.INT64), tensor("weights", [5])],
              [tensor("loss", []), tensor("scores", shape)])
    source = g.SerializeToString(deterministic=True)
    ir = subprocess.run([args.driver, "--format=onnx"], input=source, stdout=subprocess.PIPE, check=True)
    flags = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"]
    if mode == "selected":
        flags.append("--tsp-merge")
    flags += ["--tsp-distribute", "--tsp-tile", "--tsp-schedule"]
    scheduled = subprocess.run([args.opt, *flags], input=ir.stdout, stdout=subprocess.PIPE, check=True)
    code = scheduled.stdout.rsplit(b"tsp.schedule = ", 1)[1].split(b"\n", 1)[0]
    issued = re.findall(rb'\{cycle = \d+ : i64, queue = \d+ : i64, text = "([^ "]+)', code)
    return dict(id=f"{rows}/{mode}", source=hashlib.sha256(source).hexdigest(),
                schedule=hashlib.sha256(code).hexdigest(), instructions=len(issued),
                reads=issued.count(b"read"), writes=issued.count(b"write"),
                exp=issued.count(b"exp.f32"), expected_exp=rows * 5 // 16,
                budget=37000 if rows == 256 else 66000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = [build(n, mode) for n in (256, 512) for mode in ("mandatory", "selected")]
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    assert all(r["exp"] == r["expected_exp"] and r["reads"] > r["writes"] > 0 for r in result), result
    assert all(r["instructions"] <= r["budget"] for r in result), result
