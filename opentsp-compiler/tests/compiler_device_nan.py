"""Keep NaN sign and payload through arithmetic and distinguish new invalid operations."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dtype, ty, bits, payload in ((np.float16, T.FLOAT16, np.uint16, 0xfe17),
                                      (np.float32, T.FLOAT, np.uint32, 0xffc00017)):
        q = np.asarray(payload, bits).view(dtype)[()]
        x = np.asarray([q, -q, 3, 4, np.inf, -np.inf, 0, -0., 4], dtype)
        y = np.asarray([-4, 3, -q, q, np.inf, np.inf, -np.inf, np.inf, -3], dtype)
        ops = ["Add", "Sub", "Mul"]
        yield dtype.__name__, model([h.make_node(op, ["x", "y"], [op]) for op in ops],
                                    [tensor(name, x.shape, ty) for name in ("x", "y")],
                                    [tensor(name, x.shape, ty) for name in ops]), {"x": x, "y": y}


if __name__ == "__main__":
    run(cases(), {"float16", "float32"})
