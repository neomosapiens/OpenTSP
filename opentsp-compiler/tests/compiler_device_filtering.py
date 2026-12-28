"""Changing filter cardinalities and several optional Unique result combinations."""
from onnx import helper as h, TensorProto as T
import numpy as np
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for axis in (-2, None):
        n = 4 if axis else 21
        shape = [2, None, 2] if axis else [None]
        nodes = [h.make_node("Compress", ["x", "mask"], ["part"], **({"axis": axis} if axis else {})),
                 h.make_node("Identity", ["part"], ["y"]), h.make_node("Shape", ["part"], ["dims"])]
        graph = model(nodes, [tensor("x", [2, 5, 2], T.INT64), tensor("mask", [n], T.BOOL)],
                      [tensor("y", shape, T.INT64), tensor("dims", [len(shape)], T.INT64)], version=21)
        x = (np.arange(20, dtype=np.int64)*2**37-4).reshape(2, 5, 2)
        samples = []
        for v in (0, 1, 6, 15, (1 << n)-1, 0x5a5a5):
            mask = np.array([v >> i & 1 for i in range(n)], np.bool_)
            y = np.compress(mask[:5 if axis else 20], x, axis=axis)
            samples.append((dict(x=x, mask=mask), dict(y=y, dims=np.array(y.shape, np.int64)), 0))
        yield "axis" if axis else "linear", graph, samples
    for ordered in (0, 1):
        n = 6
        fields = ["values", "first" if ordered else "", "inverse", "counts"]
        ports = [tensor("values", [None], T.INT64)]
        if ordered:
            ports.append(tensor("first", [None], T.INT64))
        ports += [tensor("inverse", [n], T.INT64), tensor("counts", [None], T.INT64)]
        graph = model([h.make_node("Unique", ["x"], fields, sorted=ordered)],
                      [tensor("x", [n], T.INT64)], ports, version=21)
        tests = []
        for raw in ([3, 4, -1, 4, 3, 4], [0]*n, [2**32, 0, -(2**32), 7, 2**32, 0],
                    [2**63-1, -2**63, -1, 0, 4, 8], [1, 0, 1, 1, 1, 1]):
            distinct = list(dict.fromkeys(raw))
            if ordered:
                distinct.sort()
            y = dict(values=np.array(distinct, np.int64))
            if ordered:
                y.update(first=np.array([raw.index(v) for v in distinct], np.int64))
            y.update(inverse=np.array([distinct.index(v) for v in raw], np.int64),
                     counts=np.array([raw.count(v) for v in distinct], np.int64))
            tests.append((dict(x=np.array(raw, np.int64)), y, None))
        yield f"unique-{ordered}", graph, tests


def layout(name, inputs):
    if name == "axis":
        return {0: ([2, -1, 2], 16)}
    if name == "linear":
        return {0: ([-1], 20)}
    return {i: ([-1], 6) for i in ((0, 1, 3) if name == "unique-1" else (0, 2))}


if __name__ == "__main__":
    run(cases(), {"axis", "linear", "unique-0", "unique-1"}, varying=layout,
        codes={"success": 0, "invalid_shape": 2})
