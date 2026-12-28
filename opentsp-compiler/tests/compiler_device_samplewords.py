"""Nearest sampling moves the original payload, including non-canonical NaN bits."""
import numpy as np
from ml_dtypes import bfloat16
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor

TYPES = {
    "f16": (T.FLOAT16, np.array([0x7e83, 0x8000, 1, 0xfbff], np.uint16).view(np.float16)),
    "bf16": (T.BFLOAT16, np.array([0x7fc5, 0x8000, 1, 0xff7f], np.uint16).view(bfloat16)),
    "f64": (T.DOUBLE, np.array([0x7ff8000000001234, 1 << 63, 1, 0x3ff0000000000001], np.uint64).view(np.float64)),
    "i64": (T.INT64, np.array([0, -(1 << 63), (1 << 63)-1, (1 << 53)+1], np.int64)),
    "u8": (T.UINT8, np.array([0, 127, 128, 255], np.uint8)),
    "bool": (T.BOOL, np.array([True, False, True, True])),
}


def cases():
    for name, (ty, raw) in TYPES.items():
        x = tensor("x", [1, 1, 4], ty)
        for kind in ("grid", "resize"):
            samples = []
            if kind == "grid":
                graph = model([h.make_node("GridSample", ["x", "g"], ["out"], mode="nearest")],
                              [x, tensor("g", [1, 6, 1])], [tensor("out", [1, 1, 6], ty)], version=22)
            else:
                graph = model([h.make_node("Resize", ["x", "", "", "sizes"], ["out"], axes=[2])],
                              [x, tensor("sizes", [1], T.INT64)], [tensor("out", [1, 1, 8], ty)], version=18)
            for shift in range(3):
                values = np.roll(raw, shift).reshape(1, 1, 4)
                if kind == "grid":
                    g = np.array([-2., -1., -.375, .25, .75, 1.5], np.float32).reshape(1, 6, 1)
                    y = np.zeros((1, 1, 6), values.dtype)
                    y[..., 1:5] = values
                    samples.append((dict(x=values, g=g), dict(out=y), None))
                else:
                    samples.append((dict(x=values, sizes=np.array([8], np.int64)), dict(out=values.repeat(2, 2)), 0))
            yield f"{kind}-{name}", graph, samples


if __name__ == "__main__":
    run(cases(), {f"{kind}-{name}" for kind in ("grid", "resize") for name in TYPES},
        codes={"success": 0, "invalid_shape": 2})
