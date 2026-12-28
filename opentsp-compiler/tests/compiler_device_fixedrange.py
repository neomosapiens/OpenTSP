"""A declared Range length constrains the runtime count, never the carry values."""
from unittest.mock import patch
import numpy as np
from onnx import helper as h
import compiler_device_execution as device
from compiler_onnx_import_check import model, tensor
from compiler_range_execution import reference


class Oracle:
    def __init__(self, graph):
        self.version = graph.opset_import[0].version

    def run(self, _, feeds):
        return [reference(self.version, list(feeds.values()))]


def args(dt, seed):
    return dict(zip(("start", "stop", "delta"), (np.array(x, dtype=dt) for x in seed), strict=True))


def cases():
    for dt in (np.float32, np.float64, np.int16, np.int32, np.int64):
        seed = (0., 0.3, 0.1) if np.issubdtype(dt, np.floating) else (7, -2, -3)
        feeds = args(dt, seed)
        ty = h.np_dtype_to_tensor_dtype(np.dtype(dt))
        graph = model([h.make_node("Range", list(feeds), ["r"])], [tensor(n, [], ty) for n in feeds],
                      [tensor("r", [3], ty)], version=18)
        yield dt.__name__, graph, feeds


def changes(name, graph, feeds):
    for test in ((1, 7, 2), (10, 1, -3), (3, 7, 1), (1, 2, 1), (7, 1, 1), (1, 2, 0)):
        yield str(test), args(feeds["start"].dtype, test), 0 if test in ((1, 7, 2), (10, 1, -3)) else 2


if __name__ == "__main__":
    with patch.object(device, "ReferenceEvaluator", Oracle):
        device.run(cases(), {"float32", "float64", "int16", "int32", "int64"}, changes,
                   codes={"success": 0, "invalid_shape": 2})
