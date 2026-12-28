"""Padded sort lanes must lose ties with real values, including extrema and NaNs."""
import numpy as np
from onnx import helper as h, TensorProto as T, numpy_helper as nh
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor

KINDS = [(T.INT8, np.int8), (T.UINT16, np.uint16), (T.UINT32, np.uint32),
         (T.UINT64, np.uint64), (T.INT64, np.int64), (T.FLOAT16, np.float16), (T.FLOAT, np.float32)]


def cases():
    for ty, dtype in KINDS:
        if np.issubdtype(dtype, np.integer):
            low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
            data = [low, high, low + 1, high - 1, 0, 1, high // 2, high // 2 + 1]
        else:
            data = [-np.inf, np.nan, np.inf, -0., 0., np.finfo(dtype).smallest_subnormal, -1., 1.]
        x = np.array([data * 2 + [data[0]], list(reversed(data)) * 2 + [data[1]]], dtype)
        assert x.shape == (2, 17)
        for largest in (0, 1):
            nodes = [h.make_node("TopK", ["x", "length"], ["v", "i"], largest=largest),
                     h.make_node("Identity", ["i"], ["copy"])]
            graph = model(nodes, [tensor("x", [2, 17], ty)],
                          [tensor("copy", [2, 17], T.INT64), tensor("v", [2, 17], ty)],
                          [nh.from_array(np.array([17], np.int64), "length")])
            yield f"{dtype.__name__}/{largest}", graph, {"x": x}


if __name__ == "__main__":
    ids = {f"{dtype.__name__}/{i}" for _, dtype in KINDS for i in (0, 1)}
    run(cases(), ids, lambda *args: (), codes={"success": 0, "invalid_shape": 2})
