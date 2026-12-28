"""Live odd and even FFT sizes, coincident triangle edges and shape faults."""
import math
import numpy as np
from onnx import helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    tests = []
    for n, length, rate, low, high in [(4, 16, 16000, 0, 8000), (4, 17, 8000, 350, 4000),
                                       (4, 17, 44100, 120, 2000), (4, 16, 9000, 0, 3000),
                                       (4+2**32, 16, 8000, 0, 4000), (4, 18, 200, 10, 15),
                                       (4, 17, 0, 0, 20), (4, 16, 8000, 20, 19), (4, 16, 1000, 0, 501)]:
        x = dict(n=np.array(n, np.int64), length=np.array(length, np.int64), rate=np.array(rate, np.int64),
                 low=np.array(low, np.float32), high=np.array(high, np.float32))
        y = np.zeros((9, 4), np.float32)
        valid = n == 4 and length // 2 == 8 and 0 <= low < high <= rate/2
        if valid:
            # Equally spaced Mel edges are a geometric progression in f + 700 Hz.
            q = ((high + 700) / (low + 700))**(1/(n+2))
            edges = [math.floor(((low + 700)*q**j - 700)*(length+1)/rate) for j in range(n+2)]
            for k in range(n):
                a, b, c = edges[k:k+3]
                for j in range(a, min(9, c+1)):
                    y[j, k] = 1. if j == b else (j-a)/(b-a) if j < b else (c-j)/(c-b)
        tests.append((x, dict(y=y), 0 if valid else 2))
    graph = model([h.make_node("MelWeightMatrix", list(x), ["y"])],
                  [tensor(k, [], h.np_dtype_to_tensor_dtype(v.dtype)) for k, v in x.items()], [tensor("y", [9, 4])],
                  version=21)
    yield "mel", graph, tests


if __name__ == "__main__":
    run(cases(), {"mel"}, codes={"success": 0, "invalid_shape": 2})
