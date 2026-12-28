"""Replay all 3b rounded recurrences and observe live lengths, tails and consumers."""
from unittest.mock import patch
import numpy as np
from onnx import helper as h, TensorProto as T
import compiler_device_execution as device
from compiler_device_fixedrange import args
from compiler_onnx_import_check import model, tensor
from compiler_range_execution import reference

SEEDS = {"float32": [(0., 0.3, 0.1), (1., -0.7, -0.1), (0., 1., 0.1), (4., 0., 1.)],
         "float64": [(0., 0.3, 0.01), (1.1, -0.8, -0.03)],
         "int64": [(2**46, 2**46+12, 2), (-2**35, -2**35-21, -3)]}
LIMIT = {"float32": 18, "float64": 64, "int64": 9}


class Oracle:
    def __init__(self, g):
        self.version = g.opset_import[0].version

    def run(self, _, feeds):
        r = reference(self.version, list(feeds.values()))
        return [np.array(r.shape, np.int64), r - feeds["start"], r]


def cases():
    differences = 0
    for version in (18, 21):
        for kind, seeds in SEEDS.items():
            dt = np.dtype(kind)
            ty = h.np_dtype_to_tensor_dtype(dt)
            inputs = [tensor(n, [], ty) for n in ("start", "stop", "delta")]
            outputs = [tensor("s", [1], T.INT64), tensor("d", [None], ty), tensor("r", [None], ty)]
            graph = model([h.make_node("Range", ["start", "stop", "delta"], ["r"]),
                           h.make_node("Sub", ["r", "start"], ["d"]), h.make_node("Shape", ["r"], ["s"])],
                          inputs, outputs, version=version)
            for seed in seeds:
                feeds = args(dt, seed)
                r = Oracle(graph).run(None, feeds)[2]
                direct = feeds["start"] + np.arange(r.size, dtype=dt) * feeds["delta"]
                differences += r.tobytes() != direct.tobytes()
            yield f"{version}/{kind}", graph, args(dt, seeds[0])
    assert differences >= 8


def capacity(name):
    return LIMIT[name.split("/")[1]]


def changes(name, graph, feeds):
    kind = name.split("/")[1]
    dt = np.dtype(kind)
    for seed in SEEDS[kind][1:]:
        yield str(seed), args(dt, seed), 0
    n = LIMIT[kind]
    for count in (0, 1, n - 1, n, n + 1):
        yield f"count-{count}", args(dt, (42, 42 - count, -1)), 0 if count <= n else 3
    yield "zero-step", args(dt, (1, 2, 0)), 2


if __name__ == "__main__":
    ids = {f"{v}/{k}" for v in (18, 21) for k in ("float32", "float64", "int64")}
    with patch.object(device, "ReferenceEvaluator", Oracle):
        device.run(cases(), ids, changes, codes={"success": 0, "invalid_shape": 2, "capacity_exceeded": 3},
                   varying=lambda name, _: {i: ([-1], capacity(name)) for i in (1, 2)}, sequence_capacity=capacity)
