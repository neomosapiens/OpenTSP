"""Recover binary64 low words through products, a scaled bias and a diagonal."""
import numpy as np
from onnx import helper as h, TensorProto as T
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for mode in ("matrix", "scaled", "labels"):
        samples = []
        for delta in (2.**-52, -2.**-52, 2.**-38, 0.):
            a = np.array([[1+delta, -1.], [1., 2.**-500], [1-delta, -(1+delta)]])
            b = np.array([[1., 2.**-500], [1., -(1+delta)]])
            feeds = dict(a=a, b=b)
            prod = a[:, :1]*b[0]+a[:, 1:]*b[1]
            if mode == "matrix":
                op = h.make_node("MatMul", list(feeds), ["y"])
                y = prod
            elif mode == "scaled":
                feeds["c"] = np.array([.25, .5])
                op = h.make_node("Gemm", list(feeds), ["y"], alpha=-.5, beta=1.25)
                y = prod*(-.5)+feeds["c"]*1.25
            else:
                feeds["c"] = np.array([[1., 78.], [42., 1.]])
                op = h.make_node("Einsum", list(feeds), ["y"], equation="ik,kj,jj->ji")
                y = prod.T.copy()
            samples.append((feeds, dict(y=y), None))
        graph = model([op], [tensor(k, v.shape, T.DOUBLE) for k, v in feeds.items()],
                      [tensor("y", y.shape, T.DOUBLE)], version=21)
        yield mode, graph, samples


if __name__ == "__main__":
    run(cases(), {"matrix", "scaled", "labels"})
