"""Read rank, actual extents and compacted payloads through device homes."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    graph = model([h.make_node("NonZero", ["x"], ["z"]), h.make_node("Shape", ["z"], ["dims"]),
                   h.make_node("Gather", ["dims", "which"], ["n"])],
                  [tensor("x", ["R", "C"])], [tensor("n", [], T.INT64), tensor("z", [2, None], T.INT64)],
                  [nh.from_array(np.array(1, np.int64), "which")])
    for index, x in enumerate([np.empty((0, 5)), np.zeros((2, 7)), np.eye(4),
                               np.array([[0, -3, 1], [1, 2, 0]]), np.ones((3, 5)),
                               np.array([[0, np.nan, -0., np.inf, -np.inf, 1, 0, 3, -6]] * 2)]):
        yield f"nonzero-{index}", graph, {"x": x.astype(np.float32)}

    graph = model([h.make_node("Reshape", ["x", "s"], ["r"])],
                  [tensor("x", [2, 3]), tensor("s", [2], T.INT64)], [tensor("r", [None, None])])
    yield "public-reshape", graph, {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "s": np.array([3, 2], np.int64)}


def varying(name, feeds):
    if name == "public-reshape":
        return {0: ([-1, -1], 6)}
    n = feeds["x"].size
    return {1: ([2, -1], 2*n)} if n else {}


def codes(name):
    return {"success": 0, "invalid_shape": 2} if name == "public-reshape" else {"success": 0, "index_out_of_range": 1}


def challenges(name, graph, feeds):
    x = feeds["x"]
    if name == "public-reshape":
        for s in ([0, -1], [1, 6], [-1, 1], [3, 3]):
            yield str(s), dict(x=-x, s=np.asarray(s, np.int64)), 2 if s == [3, 3] else 0
    elif x.size:
        for k in sorted({0, 1, x.size // 2, x.size-1, x.size}):
            new = np.zeros_like(x)
            if k:
                new.flat[-k:] = 1
            yield f"count-{k}", dict(x=new), 0


if __name__ == "__main__":
    run(cases(), {f"nonzero-{k}" for k in range(6)} | {"public-reshape"},
        challenges, bind=True, codes=codes, varying=varying)
