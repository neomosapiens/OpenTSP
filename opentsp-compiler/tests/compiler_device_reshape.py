"""Shape tensors are model data. Only the dimensions of entry arguments specialize this image."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    calls = [h.make_node("Reshape", ["x", "s"], ["r"]), h.make_node("Shape", ["r"], ["dims"]),
             h.make_node("Size", ["r"], ["size"])]
    graph = model(calls, [tensor("x", ["A", "B"]), tensor("s", ["R"], T.INT64)],
                  [tensor("size", [], T.INT64), tensor("dims", [None], T.INT64)])
    for dims, wanted in [((2, 3), [3, 2]), ((2, 3), [-1]), ((2, 3), [0, 1, -1]),
                         ((2, 0), [0, 0]), ((1, 1), []), ((0, 2), [2, -1])]:
        x = np.arange(np.prod(dims), dtype=np.float32).reshape(dims)
        yield f"reshape-{dims}-{wanted}", graph, {"x": x, "s": np.array(wanted, np.int64)}
    for dims in ((2, 3, 5), (2, 0, 5)):
        calls = [h.make_node("Shape", ["x"], ["batch"], end=1),
                 h.make_node("Concat", ["batch", "rest"], ["s"], axis=0),
                 h.make_node("Reshape", ["x", "s"], ["y"])]
        graph = model(calls, [tensor("x", ["B", "R", "D"])], [tensor("y", [None, None])],
                      [nh.from_array(np.array([-1], np.int64), "rest")])
        yield "computed-" + str(dims), graph, dict(x=np.ones(dims, np.float32))


def challenges(name, graph, feeds):
    if "s" not in feeds:
        x = feeds["x"]
        yield "new-data", dict(x=np.arange(x.size, dtype=x.dtype).reshape(x.shape)), 0
        return
    x, shape = feeds.values()
    if x.size != 6:
        return
    valid = {1: [[6]], 2: [[1, 6], [6, -1], [0, 3], [2, 3]], 3: [[3, -1, 1], [1, 2, 3]]}
    invalid = {1: [[7], [-2]], 2: [[2**62, 4], [2**32 + 2, 3], [4, -1], [3, 3]],
               3: [[3, -1, -1], [2, 3, 0]]}
    for code, alternatives in ((0, valid), (2, invalid)):
        for alt in alternatives[len(shape)]:
            yield str(alt), dict(x=x, s=np.asarray(alt, dtype=np.int64)), code


if __name__ == "__main__":
    ids = {"reshape-(2, 3)-[3, 2]", "reshape-(2, 3)-[-1]", "reshape-(2, 3)-[0, 1, -1]",
           "reshape-(2, 0)-[0, 0]", "reshape-(1, 1)-[]", "reshape-(0, 2)-[2, -1]",
           "computed-(2, 3, 5)", "computed-(2, 0, 5)"}
    run(cases(), ids, challenges, bind=True, codes={"success": 0, "invalid_shape": 2})
