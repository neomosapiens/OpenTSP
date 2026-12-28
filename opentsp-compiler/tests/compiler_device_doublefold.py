"""Packed reductions must keep both words and handle infinities and ties."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    inf = np.inf
    data = np.array([[np.nextafter(1001., inf), -1001, -inf], [-1.e234, -1.e245, -1.e210],
                     [inf, 1000, inf], [-inf, -inf, -inf], [500., 500., -1000.],
                     [np.nextafter(1., 0.), -100., -100.], [0., -inf, -inf]], np.float64)
    for n in (0, 3):
        x = data[:, :n].T.copy()
        graph = model([h.make_node("ReduceLogSumExp", ["x", "axes"], ["out"], keepdims=0)],
                      [tensor("x", list(x.shape), T.DOUBLE)], [tensor("out", [len(data)], T.DOUBLE)],
                      [nh.from_array(np.array([0], np.int64), name="axes")], version=18)
        with np.errstate(divide="ignore"):
            y = np.logaddexp.reduce(x, axis=0)
        yield str(n), graph, [(dict(x=np.roll(x, i, axis=0)), dict(out=y), None) for i in range(max(n, 1))]


if __name__ == "__main__":
    run(cases(), {"0", "3"})
