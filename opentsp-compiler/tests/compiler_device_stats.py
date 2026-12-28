"""Observe statistics, output slot omission and use of statistics on a second data path."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for kind, dtype in [(T.FLOAT, np.float32), (T.FLOAT16, np.float16)]:
        for last in ("mean", "inv"):
            dims, summary = [5, 4], [5, 1]
            slots = ["y", "mean"] if last == "mean" else ["y", "", "inv"]
            graph = model([h.make_node("LayerNormalization", ["x", "gain"], slots, axis=-1, epsilon=0.),
                           h.make_node("Mul", [last, "z"], ["p"])],
                          [tensor("x", dims, kind), tensor("gain", [4], kind), tensor("z", dims)],
                          [tensor("p", dims), tensor("y", dims, kind), tensor(last, summary)])
            samples = []
            for i in range(3):
                gain = np.array([1, 2, -4, .25], dtype)
                sign = np.roll(np.array([1., -1., 1., -1.], dtype), i)
                width = np.array([[.25], [1], [4], [2], [8]], np.float32)
                center = np.array([[128], [4], [32], [-16], [-7]], np.float32)+i
                x = (center + sign * width).astype(dtype)
                z = np.arange(20, dtype=np.float32).reshape(dims)+1
                y = np.broadcast_to(gain * sign, x.shape).copy()
                value = center if last == "mean" else 1/width
                samples.append((dict(x=x, gain=gain, z=z), {"p": z*value, "y": y, last: value}, None))
            yield last + dtype.__name__, graph, samples


if __name__ == "__main__":
    run(cases(), {name + dtype for name in ("mean", "inv") for dtype in ("float16", "float32")})
