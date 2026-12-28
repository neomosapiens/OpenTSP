"""Carry exact integer metadata through unary operators into unannotated shapes."""
import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    for operation in ("Abs", "Neg"):
        for n in (0, 3, 11):
            nodes = [h.make_node("Shape", ["x"], ["dims"]),
                     h.make_node("Sub", ["zero", "dims"], ["negative"]),
                     h.make_node(operation, ["negative"], ["extent"]),
                     h.make_node("ConstantOfShape", ["extent"], ["a"], value=nh.from_array(np.array([-7], np.int64))),
                     h.make_node("Shape", ["a"], ["size"]),
                     h.make_node("Add", ["a", "a"], ["y"])]
            graph = model(nodes, [tensor("x", [2, n])], [tensor("size", [2], T.INT64), tensor("y", [2, n], T.INT64)],
                          [nh.from_array(np.array(0, np.int64), name="zero")], version=21)
            expected = dict(size=np.array([2, n], np.int64), y=np.full((2, n), -14, np.int64))
            yield f"{operation}-{n}", graph, [(dict(x=np.zeros((2, n), np.float32)), expected, 0)]


if __name__ == "__main__":
    run(cases(), {f"{op}-{n}" for op in ("Abs", "Neg") for n in (0, 3, 11)},
        codes={"success": 0, "invalid_shape": 2})
