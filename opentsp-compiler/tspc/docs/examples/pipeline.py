"""Compile a split diamond and check an ISS invocation."""

from tempfile import TemporaryDirectory

import numpy as np
from onnx import TensorProto, helper
from tspc.contracts import DeploymentConfig
from tspc.deployment import load
from tspc.evaluation import observe
from tspc.pipeline import compile_onnx


def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 3])


def main():
    node = helper.make_node
    graph = helper.make_graph(
        [
            node("Add", ["x", "y"], ["s"]),
            node("Mul", ["s", "x"], ["l"]),
            node("Sub", ["s", "y"], ["r"]),
            node("Sub", ["l", "r"], ["joined"]),
            node("Add", ["joined", "s"], ["z"]),
        ],
        "diamond",
        [port("x"), port("y")],
        [port("z")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    request = DeploymentConfig(ranks=4, owners=(0, 1, 2, 3, 0), binding=(2, 0, 3, 1))
    x = np.arange(6, dtype="f").reshape(2, 3)
    y = x - 4
    with TemporaryDirectory() as directory:
        artifact = compile_onnx(model, config=request, work_dir=directory)
        with load(artifact) as instance:
            result = instance.invoke({"x": x, "y": y})
            s = x + y
            np.testing.assert_array_equal(result.outputs["z"], s * x - (s - y) + s)
        evidence = observe(artifact, dict(x=x, y=y), scenario="example")
        print(artifact.identity, evidence["rank_cycles"], evidence["receives"])


if __name__ == "__main__":
    main()
