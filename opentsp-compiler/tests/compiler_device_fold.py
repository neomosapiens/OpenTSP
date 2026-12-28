"""Windowed reduction and scan results, ties, empty identities and nonadjacent axes."""
import numpy as np
from onnx import helper as h, TensorProto as T, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor
from onnx_contract_cases import corpus
from onnx_breadth_cases import models


def cases():
    for row in corpus():
        if row.op in ("ReduceMax", "ReduceMin", "ReduceSum"):
            yield row.identity, row.model, row.feeds
    for name, graph, feeds, _ in models():
        if name in ("CumSum", "ArgMax"):
            yield name, graph, feeds

    for ty, dt in ((T.INT64, np.int64), (T.INT32, np.int32), (T.FLOAT, np.float32), (T.FLOAT16, np.float16)):
        x = (np.arange(60).reshape(2, 3, 10) % 7 - 4).astype(dt)
        x[:, 1] = x[:, 0]
        x[:, 2, ::2] = x[:, 0, ::2]
        if dt == np.int64:
            x = (x << 36) - x
        nodes, outputs = [], []
        for op in ("ArgMin", "ArgMax"):
            for last in range(2):
                k = op + str(last)
                nodes.append(h.make_node(op, ["x"], [k], axis=-2, keepdims=last, select_last_index=last))
                outputs.append(tensor(k, [2, 1, 10] if last else [2, 10], T.INT64))
        yield "arg-" + dt.__name__, model(nodes, [tensor("x", x.shape, ty)], outputs), {"x": x}
    for reverse in range(2):
        for exclusive in range(2):
            x = (np.arange(36, dtype=np.int32) - 13).reshape(2, 3, 6)
            op = h.make_node("CumSum", ["x", "axis"], ["y"], reverse=reverse, exclusive=exclusive)
            graph = model([op], [tensor("x", x.shape, T.INT32)], [tensor("y", x.shape, T.INT32)],
                          [nh.from_array(np.array(-2, np.int64), "axis")])
            yield f"scan-{reverse}-{exclusive}", graph, {"x": x}
    for n in (0, 2):
        x = (np.arange(n * 12, dtype=np.float32) % 4 - 2).reshape(n, 3, 4)
        names = ["ReduceSum", "ReduceProd", "ReduceL1", "ReduceSumSquare"]
        nodes = [h.make_node(k, ["x", "axes"], [k], keepdims=0) for k in names]
        graph = model(nodes, [tensor("x", x.shape)], [tensor(k, [3]) for k in names],
                      [nh.from_array(np.array([-1, 0], np.int64), "axes")])
        yield f"multi-{n}", graph, {"x": x}
    x = np.asarray([[-4, 7., 7., 0.], [1., 2., 3., 4.], [0., -12., 0., 0.]], np.float32)
    yield "hard", model([h.make_node("Hardmax", ["x"], ["y"], axis=1)],
                        [tensor("x", x.shape)], [tensor("y", x.shape)]), {"x": x}


if __name__ == "__main__":
    ids = {f"{op}/{dt}" for op in ("ReduceMax", "ReduceMin", "ReduceSum") for dt in ("float32", "float16", "int32")}
    ids.update(f"arg-{dt}" for dt in ("int32", "int64", "float16", "float32"))
    ids.update(f"scan-{r}-{e}" for r in range(2) for e in range(2))
    run(cases(), ids | {"CumSum", "ArgMax", "multi-0", "multi-2", "hard"})
