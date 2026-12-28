"""Permute and replace runtime reduction axes without recompilation or host routing."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for keep in (0, 1):
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) - 7
        ops = ("ReduceSum", "ReduceMax", "ReduceL2")
        graph = model([h.make_node(op, ["x", "axes"], [op], keepdims=keep) for op in ops],
                      [tensor("x", x.shape), tensor("axes", [2], T.INT64)],
                      [tensor(op, [None]*(3 if keep else 1)) for op in ops])
        yield f"keep-{keep}", graph, {"x": x, "axes": np.array([0, -1], np.int64)}


def challenges(name, graph, feeds):
    x = 2. - feeds["x"]
    for a, b in ((-1, 0), (-3, 1), (2, 1), (1, -1), (-2, -3), (0, 0), (1, -2),
                 (3, 0), (-4, 2), (2**32+1, 0), (2, -2**32+1)):
        ok = -3 <= a < 3 and -3 <= b < 3 and a % 3 != b % 3
        yield f"{a}/{b}", {"x": x, "axes": np.array([a, b], np.int64)}, 0 if ok else 2


def varying(name, feeds):
    return {i: ([-1]*(3 if name == "keep-1" else 1), feeds["x"].size) for i in range(3)}


if __name__ == "__main__":
    run(cases(), {"keep-0", "keep-1"}, challenges, codes={"success": 0, "invalid_shape": 2}, varying=varying)
