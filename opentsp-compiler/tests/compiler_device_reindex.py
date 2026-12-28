"""Carry old operator graphs and cross-window reindex compositions to real assembly."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor
from onnx_contract_cases import corpus
from onnx_breadth_cases import models


def cases():
    for r in corpus():
        if r.op in ("Transpose", "Flatten", "Squeeze", "Unsqueeze", "Concat", "Expand", "Slice", "Pad"):
            yield "typed/" + r.identity, r.model, r.feeds
    for name, graph, feeds, _ in models():
        if name in ("Split", "Resize"):
            yield "breadth/" + name, graph, feeds
    # Uneven multi-result split, transpose, repeated concatenation, negative
    # steps and result reordering. The last tile contains invalid storage.
    for dt, ty in ((np.int64, T.INT64), (np.float16, T.FLOAT16), (np.float32, T.FLOAT)):
        nodes = [h.make_node("Split", ["x", "sizes"], ["a", "b", "c"], axis=-1),
                 h.make_node("Concat", ["c", "a", "b", "c"], ["y"], axis=1),
                 h.make_node("Transpose", ["y"], ["z"], perm=[1, 0]),
                 h.make_node("Slice", ["z", "starts", "ends", "axes", "steps"], ["w"])]
        init = [nh.from_array(np.array(values, np.int64), name) for name, values in (
            ("sizes", [1, 3, 2]), ("starts", [-1, 0]), ("ends", [-(2**63), 5]),
            ("axes", [-2, 1]), ("steps", [-2, 2]))]
        outputs = [tensor(n, shape, ty) for n, shape in (
            ("w", [4, 3]), ("a", [5, 1]), ("b", [5, 3]), ("y", [5, 8]), ("c", [5, 2]), ("z", [8, 5]))]
        graph = model(nodes, [tensor("x", [5, 6], ty)], outputs, init)
        x = np.arange(30).reshape(5, 6) - 10
        if dt == np.int64:
            x = (x << 37) + x
        yield f"multi/{dt.__name__}", graph, {"x": x.astype(dt)}


if __name__ == "__main__":
    ids = {f"typed/{op}/{ty}" for op in ("Transpose", "Flatten", "Squeeze", "Unsqueeze", "Concat",
                                         "Expand", "Slice", "Pad") for ty in ("int32", "float32", "float16")}
    ids.update({"breadth/Split", "breadth/Resize", "multi/int64", "multi/float16", "multi/float32"})
    run(cases(), ids)
