"""Exercise every historical Cast pair, independent CastLike shapes and integer widths."""
import numpy as np
from onnx import helper as h, TensorProto as T

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor
from onnx_contract_cases import corpus


def cases():
    for row in corpus():
        if row.op in ("Cast", "CastLike", "Size", "Shape"):
            yield row.identity, row.model, row.feeds
    feeds = {"x": np.asarray([-3.99, -2.5, -.99, -0., 0., 0.999, 1.5, 2.9, 65535.75], np.float32),
             "like": np.full([2, 3, 0], 0, np.int32)}
    graph = model([h.make_node("CastLike", ["x", "like"], ["cast"])],
                  [tensor("x", [9]), tensor("like", [2, 3, 0], T.INT32)],
                  [tensor("cast", [9], T.INT32)])
    yield "type-only", graph, feeds
    for dt in (np.int8, np.int16, np.uint8, np.uint16, np.uint32, np.int64, np.uint64):
        lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
        x = np.array([lo, lo + 1, 0, 1, hi // 2, hi - 1, hi], dt)
        nodes, outputs = [], []
        for target in (np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
            name = "to_" + target.__name__
            ty = h.np_dtype_to_tensor_dtype(np.dtype(target))
            nodes.append(h.make_node("Cast", ["x"], [name], to=ty))
            outputs.append(tensor(name, x.shape, ty))
        yield "widths-" + dt.__name__, model(nodes, [tensor("x", x.shape, h.np_dtype_to_tensor_dtype(x.dtype))],
                                             outputs), {"x": x}


if __name__ == "__main__":
    pairs = ("int8", "int32", "bool", "float16", "float32")
    ids = {f"{op}/{src}_to_{dst}" for src in pairs for dst in pairs for op in ("Cast", "CastLike")}
    ids.update(f"{op}/{dt}" for op in ("Cast", "CastLike") for dt in ("float16", "float32", "int32"))
    ids.update("widths-" + dt for dt in ("int8", "int16", "uint8", "uint16", "uint32", "int64", "uint64"))
    run(cases(), ids | {"type-only", "Size/float32", "Shape/float32"})
