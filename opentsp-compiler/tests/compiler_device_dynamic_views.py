"""One compiled image must consume live extents across consecutive changes of index space."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def ints(*values):
    return np.array(values, dtype=np.int64)


def cases():
    data = np.arange(12, dtype=np.float32).reshape(3, 4) - 7
    x = tensor("x", [3, 4])
    dyn = [None, None]
    args = ["start", "stop", "axis", "step"]
    graph = model([h.make_node("Slice", ["x", *args], ["short"]),
                   h.make_node("Transpose", ["short"], ["t"]),
                   h.make_node("Add", ["t", "t"], ["y"]),
                   h.make_node("Shape", ["y"], ["shape"])],
                  [x, *(tensor(k, [1], T.INT64) for k in args)],
                  [tensor("y", dyn), tensor("shape", [2], T.INT64), tensor("short", dyn)])
    yield "slice", graph, dict(x=data, start=ints(0), stop=ints(3), axis=ints(0), step=ints(2))
    graph = model([h.make_node("Unsqueeze", ["x", "axes"], ["t"]),
                   h.make_node("Squeeze", ["t", "axes"], ["back"])],
                  [x, tensor("axes", [2], T.INT64)], [tensor("t", [None]*4), tensor("back", [3, 4])])
    yield "units", graph, dict(x=data, axes=ints(0, 3))
    graph = model([h.make_node("Split", ["x", "sizes"], ["a", "b", "c"], axis=-1),
                   h.make_node("Concat", ["c", "a", "b", "a"], ["y"], axis=1)],
                  [x, tensor("sizes", [3], T.INT64)],
                  [tensor("y", [3, None]), tensor("a", [3, None]), tensor("c", [3, None])])
    yield "split", graph, dict(x=data, sizes=ints(1, 1, 2))
    for mode in ("constant", "reflect", "wrap", "edge"):
        graph = model([h.make_node("Pad", ["x", "pads"], ["y"], mode=mode),
                       h.make_node("Size", ["y"], ["n"])],
                      [x, tensor("pads", [4], T.INT64)], [tensor("y", dyn), tensor("n", [], T.INT64)])
        yield "pad-"+mode, graph, dict(x=data, pads=ints(1, 0, 0, 2))
    graph = model([h.make_node("Tile", ["x", "repeats"], ["y"])],
                  [x, tensor("repeats", [2], T.INT64)], [tensor("y", dyn)])
    yield "tile", graph, dict(x=data, repeats=ints(1, 2))
    graph = model([h.make_node("Expand", ["x", "shape"], ["y"])],
                  [tensor("x", [1, 4]), tensor("shape", [2], T.INT64)], [tensor("y", dyn)])
    yield "expand", graph, dict(x=data[:1].copy(), shape=ints(2, 1))


def changes(name, graph, feeds):
    x = -feeds["x"]
    if name == "slice":
        for a, b, c, d, status in ((-1, -5, 1, -1, 0), (0, 4, -1, 3, 0), (2, 0, 0, 1, 0),
                                   (4, -8, -2, -2, 0), (0, 4, 1, 0, 2), (0, 2, 2**32, 1, 2)):
            yield str((a, b, c, d)), dict(x=x, start=ints(a), stop=ints(b), axis=ints(c), step=ints(d)), status
        return
    if name.startswith("pad-"):
        options = [((0, 0, 0, 0), 0), ((0, 2, 1, 0), 0), ((1, 1, 1, 0), 3),
                   ((2**62, 1, 0, 0), 3), ((-5, 0, 7, 0), 2)]
    else:
        options = {
            "units": [((1, 2), 0), ((-1, -4), 0), ((3, -1), 2), ((2**32, 1), 2)],
            "split": [((4, 0, 0), 0), ((0, 4, 0), 0), ((0, 1, 3), 0), ((1, 2, 2), 2),
                      ((-1, 3, 2), 2), ((2**32+4, 0, 0), 2)],
            "tile": [((2, 1), 0), ((0, 2), 0), ((1, 1), 0), ((2, 2), 3), ((-1, 0), 2), ((2**32, 1), 3)],
            "expand": [((6, 4), 0), ((1, 4), 0), ((1, 3), 2), ((2**32, 1), 3), ((-1, 1), 2)],
        }[name]
    for parameters, status in options:
        yield str(parameters), {"x": x, list(feeds)[1]: ints(*parameters)}, status


def bound(name):
    return 24 if name.startswith("pad-") or name in ("tile", "expand") else None


def layout(name, feeds):
    # A legal broadcast of width 4 has width 4 for either request 1 or 4.
    if name == "expand":
        return {0: ([-1, 4], 24)}
    if name == "units":
        return {0: ([-1]*4, 12)}
    if name == "split":
        return {0: ([3, -1], 48), 1: ([3, -1], 12), 2: ([3, -1], 12)}
    if name == "slice":
        return {0: ([-1]*2, 12), 2: ([-1]*2, 12)}
    return {0: ([-1]*2, bound(name))}


def codes(name):
    return dict(success=0, invalid_shape=2, **({"capacity_exceeded": 3} if bound(name) else {}))


if __name__ == "__main__":
    run(cases(), {"pad-constant", "pad-reflect", "pad-edge", "pad-wrap", "slice", "units", "split", "tile", "expand"},
        changes, codes=codes, sequence_capacity=bound, varying=layout)
