"""Overflow, all-infinite and empty domains for log-sum-exp."""
import numpy as np
from onnx import helper as h, numpy_helper as nh
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    inf = np.inf
    for dtype in (np.float32, np.float16):
        for n in (0, 3):
            ty = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
            graph = model([h.make_node("ReduceLogSumExp", ["x", "axes"], ["out"], keepdims=0)],
                          [tensor("x", [5, n], ty)], [tensor("out", [5], ty)],
                          [nh.from_array(np.array([-1], np.int64), name="axes")], version=18)
            x = np.array([[1001, -1001, -inf], [-2001, -3001, -1001], [inf, 1000, inf],
                          [-inf, -inf, -inf], [500, 500, -1000]], dtype=dtype)[:, :n].copy()
            with np.errstate(divide="ignore"):
                y = np.logaddexp.reduce(x.astype(np.float64), axis=1).astype(dtype)
            yield f"{dtype.__name__}_{n}", graph, [
                (dict(x=np.roll(x, shift, axis=1)), dict(out=y), None) for shift in range(max(1, n))]


if __name__ == "__main__":
    run(cases(), {"float32_3", "float32_0", "float16_3", "float16_0"})
