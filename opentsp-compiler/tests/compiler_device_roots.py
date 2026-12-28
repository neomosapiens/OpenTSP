"""Exact integer floors of dyadic roots next to large perfect powers."""
from math import isqrt
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    tests = []
    for k in range(1, 6):
        seeds = [1, 2, min(3, int(2.**(62/(1 << k)))), int(2.**(62/(1 << k)))]
        x = np.array([v**(1 << k)+d for v in seeds for d in (-1, 0, 1, 2)], np.int64)
        expected = x
        for _ in range(k):
            expected = np.array([isqrt(int(v)) for v in expected], np.int64)
        tests.append((dict(x=x, e=np.array(2.**-k, np.float64)), dict(y=expected), None))
    graph = model([h.make_node("Pow", ["x", "e"], ["y"])],
                  [tensor("x", [16], T.INT64), tensor("e", [], T.DOUBLE)], [tensor("y", [16], T.INT64)], version=21)
    yield "root", graph, tests


if __name__ == "__main__":
    run(cases(), {"root"})
