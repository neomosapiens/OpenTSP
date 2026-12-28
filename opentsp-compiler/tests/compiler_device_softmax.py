"""At opset 13 normalization changed from a suffix to one axis. Distinguish the two."""
import numpy as np
from onnx import helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for ty in (np.float16, np.float32):
        for v in (11, 13, 21):
            dtype = h.np_dtype_to_tensor_dtype(np.dtype(ty))
            shape = (2, 2, 2)
            ops = ("Softmax", "LogSoftmax")
            graph = model([h.make_node(op, ["x"], [op], axis=1) for op in ops],
                          [tensor("x", shape, dtype)], [tensor(op, shape, dtype) for op in ops], version=v)
            n = 4 if v == 11 else 2
            samples = []
            for offset in (0, 4096, -8192):
                x = np.full(shape, offset, ty)
                x[1] += 32
                samples.append(({"x": x}, {"Softmax": np.full(shape, 1/n, ty),
                                           "LogSoftmax": np.full(shape, -np.log(n), ty)}, None))
            yield f"{v}/{ty.__name__}", graph, samples


if __name__ == "__main__":
    run(cases(), {f"{v}/float{bits}" for v in (11, 13, 21) for bits in (16, 32)})
