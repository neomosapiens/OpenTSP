"""Vary live strides, signed edge displacement and batch sequence lengths on one image."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def samples():
    for ty, dtype in ((T.INT64, np.int64), (T.INT32, np.int32)):
        shape = (3, 5)
        args = ["start", "end", "axes", "steps"]
        graph = model([h.make_node("Slice", ["x", *args], ["y"])],
                      [tensor("x", shape, T.INT64)] + [tensor(k, [2], ty) for k in args], [tensor("y", [2, 3], T.INT64)])
        tests = []
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        for i, (v, slices) in enumerate((
            (([0, 0], [2, 5], [0, 1], [1, 2]), (slice(0, 2), slice(0, 5, 2))),
            (([-1, -1], [low, low], [-1, -2], [-2, -2]), (slice(None, None, -2), slice(None, None, -2))),
            (([1, 2], [high, high], [0, -1], [1, 1]), (slice(1, 3), slice(2, 5))),
            (([1, 1], [3, 4], [0, 0], [1, 1]), None),
            (([1, 1], [3, 4], [0, -2], [1, 1]), None),
            (([1, 1], [3, 4], [0, 2], [1, 1]), None),
            (([1, 1], [3, 4], [0, 1], [1, 0]), None),
            (([1, 1], [3, 4], [0, 1], [1, low]), None),
            (([1, 1], [3, 4], [0, 1], [high, 1]), None),
            (([1, 1], [3, 5], [0, 1], [1, 1]), None),
        )):
            x = np.arange(15, dtype=np.int64).reshape(shape) + (1 << 48) - i
            params = dict(zip(args, (np.array(value, dtype) for value in v)))
            tests.append((dict(x=x, **params), {"y": x[slices] if slices else x[:2, :3]}, 2 if slices is None else 0))
        yield "slice-"+dtype.__name__, graph, tests

    for mode in ("constant", "edge", "wrap", "reflect"):
        ins = [tensor("x", [3, 4], T.INT32), tensor("pads", [4], T.INT64)]
        names = ["x", "pads", "fill" if mode == "constant" else "", "axes"]
        if mode == "constant":
            ins.append(tensor("fill", [], T.INT32))
        graph = model([h.make_node("Pad", names, ["y"], mode=mode)],
                      [*ins, tensor("axes", [2], T.INT64)], [tensor("y", [5, 6], T.INT32)])
        tests = []
        for i, (a, b, axes) in enumerate(((1, 1, [0, 1]), (2, 0, [-1, 0]), (-1, 0, [0, 1]),
                                          (0, 3, [0, -1]), (1, 1, [0, -2]), (2**32+1, 0, [0, 1]))):
            x = np.arange(12, dtype=np.int32).reshape(3, 4) - 11*i
            widths = [(a, 2-a), (b, 2-b)]
            pads = np.array([widths[j % 2][k] for k in (0, 1) for j in axes], np.int64)
            ins = {"x": x, "pads": pads}
            if mode == "constant":
                ins["fill"] = np.array(i-23, np.int32)
            ins["axes"] = np.array(axes, np.int64)
            ok = i < 4
            y = np.zeros((5, 6), np.int32)
            if ok:
                crop = tuple(slice(max(0, -w), n+min(0, e)) for (w, e), n in zip(widths, x.shape))
                kwargs = dict(constant_values=i-23) if mode == "constant" else {}
                y = np.pad(x[crop], np.maximum(widths, 0), mode=mode, **kwargs)
            tests.append((ins, {"y": y}, 0 if ok else 2))
        yield mode, graph, tests

    graph = model([h.make_node("ReverseSequence", ["x", "n"], ["y"], time_axis=2, batch_axis=0)],
                  [tensor("x", [3, 2, 4]), tensor("n", [3], T.INT64)], [tensor("y", [3, 2, 4])])
    tests = []
    for i, sizes in enumerate(([0, 1, 2], [4, 2, 3], [4, 4, 4], [-1, 2, 1], [3, 5, 4], [2**32+1, 1, 2])):
        x = np.arange(24, dtype=np.float32).reshape(3, 2, 4)-i
        y = x.copy()
        for j, length in enumerate(sizes):
            y[j, :, :length] = x[j, :, :length][:, ::-1]
        tests.append(({"x": x, "n": np.array(sizes, np.int64)}, {"y": y}, 0 if i < 3 else 2))
    yield "prefix", graph, tests


if __name__ == "__main__":
    run(samples(), {"slice-int64", "slice-int32", "constant", "edge", "wrap", "reflect", "prefix"},
        codes={"success": 0, "invalid_shape": 2})
