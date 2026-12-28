"""Actual extents must survive intermediate results, arbitrary uses and broadcasts."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    x = np.arange(8, dtype=np.float32).reshape(2, 4) % 3
    a = tensor("x", [2, 4])
    nz = h.make_node("NonZero", ["x"], ["u"])
    size = h.make_node("Size", ["u"], ["n"])
    yield "actual-size", model([nz, size], [a], [tensor("n", [], T.INT64)]), {"x": x}
    init = [nh.from_array(np.array(v, np.int64), k) for k, v in (("scale", 7), ("axis", [[3], [-9]]))]
    nodes = [nz, h.make_node("Mul", ["u", "scale"], ["v"]), h.make_node("Sub", ["axis", "v"], ["z"]),
             h.make_node("Add", ["z", "z"], ["q"]), h.make_node("Shape", ["q"], ["shape"]),
             h.make_node("Size", ["z"], ["n"])]
    outputs = [tensor(k, [2, None], T.INT64) for k in ("q", "v", "u", "z")]
    outputs += [tensor("shape", [2], T.INT64), tensor("n", [], T.INT64)]
    yield "chain", model(nodes, [a], outputs, init), {"x": x}
    nodes = [nz, h.make_node("NonZero", ["y"], ["v"]), h.make_node("Sub", ["v", "u"], ["q"])]
    yield "joint", model(nodes, [a, tensor("y", [2, 4])], [outputs[0]]), {"x": x, "y": -x[:, ::-1].copy()}
    nodes = [h.make_node("Reshape", ["x", "s"], ["r"]), h.make_node("Sub", ["bias", "r"], ["v"]),
             h.make_node("Neg", ["v"], ["q"]), h.make_node("Shape", ["q"], ["shape"])]
    args = [a, tensor("bias", [2, 1, 1]), tensor("s", [2], T.INT64)]
    outs = [tensor("q", [2, None, None]), tensor("shape", [3], T.INT64)]
    yield "view", model(nodes, args, outs), {"x": x, "bias": np.array([[[3]], [[9]]], np.float32),
                                            "s": np.array([4, 2], np.int64)}


def varying(name, _):
    if name == "view":
        return {0: ([2, -1, -1], 16)}
    return {i: ([2, -1], 16) for i in range({"chain": 4, "joint": 1, "actual-size": 0}[name])}


def codes(name):
    table = {"success": 0}
    if name != "view":
        table["index_out_of_range"] = 1
    if name != "actual-size":
        table["invalid_shape"] = 2
    return table


def challenges(name, _, feeds):
    if name == "view":
        for shape in ([1, 8], [8, 1], [2, 4], [4, 2], [3, 3]):
            yield str(shape), dict(feeds, x=-feeds["x"], s=np.asarray(shape, np.int64)), 2 if shape == [3, 3] else 0
        return
    for count in range(9):
        x = np.zeros_like(feeds["x"])
        x.flat[:count] = 1
        if name == "joint":
            for m in {0, 1, count, 8}:
                y = np.zeros_like(x)
                y.flat[x.size-m:] = 2
                yield f"{count}/{m}", {"x": x, "y": y}, 0 if count == m or 1 in (count, m) else 2
        else:
            yield str(count), {"x": x}, 0


if __name__ == "__main__":
    run(cases(), {"actual-size", "chain", "joint", "view"}, challenges, varying=varying, codes=codes)
