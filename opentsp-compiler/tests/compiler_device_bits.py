"""Lane-varying shifts and Boolean word operations at every integer width."""
import numpy as np
from onnx import helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor

KINDS = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


def cases():
    for dt in KINDS:
        d = np.iinfo(dt)
        ty = h.np_dtype_to_tensor_dtype(np.dtype(dt))
        n = d.bits
        counts = [0, 1, 2, 3, 4, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, n-1, n, n+1, 63, 64, d.max]
        if n == 64:
            counts.extend([2**32+1, 2**44+9])
        y = np.asarray(counts, dtype=dt)
        data = np.random.default_rng(n + 10).integers(d.min, d.max, size=y.size, dtype=dt)
        data[:3] = d.max, d.min, d.max-1
        data[10:18] = d.max
        inputs = [tensor(key, y.shape, ty) for key in ("x", "y")]
        nodes = [h.make_node("BitwiseNot", ["x"], ["inv"]),
                 h.make_node("BitwiseXor", ["inv", "y"], ["diff"]),
                 h.make_node("BitwiseOr", ["x", "y"], ["either"]),
                 h.make_node("BitwiseAnd", ["either", "diff"], ["both"])]
        if d.min == 0:
            nodes.extend(h.make_node("BitShift", ["x", "y"], [k], direction=k.upper()) for k in ("left", "right"))
        outputs = [tensor(node.output[0], y.shape, ty) for node in nodes]
        yield dt.__name__, model(nodes, inputs, outputs), {"x": data, "y": y}


if __name__ == "__main__":
    run(cases(), {t.__name__ for t in KINDS})
