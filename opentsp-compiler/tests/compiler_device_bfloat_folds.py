"""Verify bfloat16 reductions with exact products and cancellation across the device word."""
import numpy as np
from ml_dtypes import bfloat16
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for op in ("ReduceProd", "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin"):
        shape = [6, 4]
        name = op[6:].lower()
        constant = nh.from_array(np.array([-1], np.int64), name="axis")
        graph = model([h.make_node(op, ["x", "axis"], ["y"], keepdims=0)],
                      [tensor("x", shape, T.BFLOAT16)], [tensor("y", [6], T.BFLOAT16)], [constant])
        samples = []
        for step in (1., -0.5, 1.5):
            x = np.array([[1, 1, 1, 1], [0.5, 0.125, 8, 0.25], [-1, 0.5, -0.25, 4],
                          [100, 0.25, 0.25, -100], [-5, 1, -5, 1], [-9, -3, -2, -1]], np.float32)
            x = (x*step).astype(bfloat16)
            v = getattr(np, name)(x.astype(np.float32), axis=-1).astype(bfloat16)
            samples.append(({"x": x}, {"y": v}, None))
        yield name, graph, samples


if __name__ == "__main__":
    run(cases(), {"prod", "sum", "mean", "max", "min"})
