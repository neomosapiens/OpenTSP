# SPDX-License-Identifier: Apache-2.0
"""Compile a tiny two-table classifier for an indexed target. No external checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from tspc.contracts import DeploymentConfig
from tspc.pipeline import compile_onnx


def classifier(tie=False):
    # A row votes for its successor. On odd steps the position table supplies
    # a stronger vote. Each result selects the input row of the next step.
    rows = np.roll(np.eye(64, dtype=np.float32), 1, axis=1)
    offset = np.zeros((8, 64), dtype=np.float32)
    for position in range(1, 8, 2):
        offset[position, 10 + position] = 2
    weights = np.roll(np.eye(64, dtype=np.float32), 2, axis=1)
    if tie:
        weights.fill(0)

    def port(name):
        return helper.make_tensor_value_info(name, T.INT32, [1])

    node = helper.make_node
    nodes = [
        node("Gather", ["rows", "row"], ["a"]),
        node("Gather", ["offset", "position"], ["b"]),
        node("Add", ["a", "b"], ["x"]),
        node("Cast", ["x"], ["half"], to=T.FLOAT16),
        node("Cast", ["half"], ["wide"], to=T.FLOAT),
        node("MatMul", ["wide", "weights"], ["scores"]),
        node("ArgMax", ["scores"], ["winner"], axis=1, keepdims=0, select_last_index=0),
        node("Cast", ["winner"], ["index"], to=T.INT32),
    ]
    tables = [numpy_helper.from_array(a, k) for k, a in
              (("rows", rows), ("offset", offset), ("weights", weights))]
    graph = helper.make_graph(nodes, "vote", [port("row"), port("position")], [port("index")], tables)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    expected, row = [], 6
    for position in range(4):
        row = int(((rows[row] + offset[position]) @ weights).argmax())
        expected.append(row)
    return model, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--tie", action="store_true", help="make all classes score zero")
    parser.add_argument("--sim", type=Path, help="tang-sim binary for a differential check")
    parser.add_argument("--profile", type=Path, help="tang138k.json for tang-sim")
    args = parser.parse_args()
    if (args.sim is None) != (args.profile is None):
        parser.error("supply --sim and --profile together")
    model, expected = classifier(args.tie)
    config = DeploymentConfig(profile="tang138k", approximate_f32_matmul=True, optimize=True)
    result = compile_onnx(model, work_dir=args.output, config=config, stop_index=65535)
    report = json.loads(result.path.read_bytes())
    if result.route != "indexed-dma-v1" or report["native_manifest"]["ports"]:
        raise RuntimeError("expected an indexed deployment without persistent state")
    print(result.pipeline, result.route)
    print("reference", *expected)
    if args.sim is not None:
        run = subprocess.run([args.sim.resolve(), args.profile, args.output, "4", "6"],
                             check=True, text=True, stdout=subprocess.PIPE)
        line = run.stdout.splitlines()[0]
        if line != "tokens " + " ".join(map(str, expected)):
            raise RuntimeError(f"unexpected simulator output: {line}")
        print(line)


if __name__ == "__main__":
    main()
