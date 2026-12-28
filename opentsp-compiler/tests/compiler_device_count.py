"""Range capacity is determined at the producer even through rank changes."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor
from compiler_range_execution import reference


def cases():
    for name, start, limit, delta in (
        ("unit", 0, 6, 1), ("scalar", 7, -7, -3),
        ("reverse", 10, 13, -2), ("rounded", 0, (1 << 24) + 1, 1 << 24),
        ("high", (1 << 47) - 19, 1 << 47, 7)
    ):
        nodes = [h.make_node("Shape", ["x"], ["dim"], start=1)]
        initial = []

        def const(key, value):
            initial.append(nh.from_array(np.array(value, np.int64), name=key))
            return key

        if name == "scalar":
            nodes += [h.make_node("Unsqueeze", ["dim", const("axes", [-1])], ["padded"]),
                      h.make_node("Reshape", ["padded", const("zero_rank", [])], ["size"])]
        else:
            nodes.append(h.make_node("Squeeze", ["dim"], ["size"]))
        nodes += [h.make_node("Add", ["size", const("bias", limit - 6)], ["limit"]),
                  h.make_node("Range", [const("start", start), "limit", const("delta", delta)], ["r"]),
                  h.make_node("Shape", ["r"], ["len"]),
                  h.make_node("Sub", ["r", "start"], ["distance"])]
        r = reference(18, [np.array(k, np.int64) for k in (start, limit, delta)])
        if name == "rounded":
            assert r.size == 1 and -(-limit // delta) == 2
        outputs = [tensor("len", [1], T.INT64), tensor("distance", list(r.shape), T.INT64)]
        graph = model(nodes, [tensor("x", [2, 6])], outputs, initial, version=18)
        expected = dict(len=np.array(r.shape, np.int64), distance=r - start)
        yield name, graph, [(dict(x=np.full((2, 6), v, np.float32)), expected, 0) for v in (-7, 19)]


if __name__ == "__main__":
    run(cases(), {"unit", "scalar", "reverse", "rounded", "high"}, codes={"success": 0, "invalid_shape": 2})
