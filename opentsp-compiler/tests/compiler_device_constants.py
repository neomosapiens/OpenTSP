"""Check source Constant variants as both public results and live operands."""
import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dtype in (np.float32, np.float16, np.float64, np.int8, np.uint16, np.uint32, np.int64, np.uint64, np.bool_):
        x = (np.arange(325) % 7).reshape(5, 65).astype(dtype)
        if dtype in (np.int64, np.uint64):
            x[:, 1::3] += 2**48
        if dtype == np.int64:
            x[1] *= -1
        if dtype in (np.float16, np.float32, np.float64):
            x[0, :4] = [-0., -2.25, np.inf, -np.inf]
        data = nh.from_array(x)
        y = x.T.copy()
        graph = model([h.make_node("Constant", [], ["c"], value=data),
                       h.make_node("Transpose", ["c"], ["out"], perm=[1, 0])], [],
                      [tensor("out", y.shape, data.data_type), tensor("c", x.shape, data.data_type)])
        yield dtype.__name__, graph, {}

    graph = model([h.make_node("Constant", [], ["a"], value_int=-2**44),
                   h.make_node("Constant", [], ["b"], value_ints=[-2**44 + 1, 13, 2**49]),
                   h.make_node("Constant", [], ["c"], value_float=-0.25),
                   h.make_node("Constant", [], ["d"], value_floats=[3., -0., 1.125]),
                   h.make_node("Add", ["b", "a"], ["z"]),
                   h.make_node("Mul", ["d", "c"], ["y"])], [],
                  [tensor("a", [], T.INT64), tensor("z", [3], T.INT64), tensor("y", [3]),
                   tensor("c", []), tensor("d", [3]), tensor("b", [3], T.INT64)])
    yield "attributes", graph, {}

    graph = model([h.make_node("Constant", [], ["start"], value_ints=[-2]),
                   h.make_node("Constant", [], ["end"], value_ints=[7]),
                   h.make_node("Constant", [], ["axes"], value=nh.from_array(np.array([-1], np.int64))),
                   h.make_node("Slice", ["x", "start", "end", "axes"], ["out"]),
                   h.make_node("ReduceSum", ["out", "axes"], ["sum"], keepdims=0)],
                  [tensor("x", [5, 7])], [tensor("out", [5, 2]), tensor("sum", [5]), tensor("axes", [1], T.INT64)])
    yield "parameters", graph, {"x": np.arange(35, dtype=np.float32).reshape(5, 7)}


if __name__ == "__main__":
    run(cases(), {"attributes", "parameters", "float32", "float64", "float16", "bool", "int8", "uint16",
                  "uint32", "int64", "uint64"})
