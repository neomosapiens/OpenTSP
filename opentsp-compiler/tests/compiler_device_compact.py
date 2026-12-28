"""Expose packed literals and intermediate rounding at a public device boundary."""
import ml_dtypes
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


FORMATS = {
    "int2": T.INT2, "uint2": T.UINT2, "int4": T.INT4, "uint4": T.UINT4,
    "float4_e2m1fn": T.FLOAT4E2M1, "float8_e4m3fn": T.FLOAT8E4M3FN,
    "float8_e4m3fnuz": T.FLOAT8E4M3FNUZ, "float8_e5m2": T.FLOAT8E5M2,
    "float8_e5m2fnuz": T.FLOAT8E5M2FNUZ, "float8_e8m0fnu": T.FLOAT8E8M0,
}


def cases():
    for name, code in FORMATS.items():
        # Odd tail and non-repeating first/last packed words. Preserve the
        # representation, including NaNs and negative zero, across movement.
        width = 8 if name.startswith("float8") else 4 if "4" in name else 2
        raw = np.array([(j*31+1) % (1 << width) for j in range(21)], np.uint8)
        payload = raw.view(getattr(ml_dtypes, name)).reshape(3, 7)
        a = numpy_helper.from_array(payload, "a")
        b = T(name="b", data_type=code, dims=[3, 7], int32_data=list(a.raw_data))
        assert numpy_helper.to_array(b).tobytes() == payload.tobytes()
        graph = model([h.make_node("Transpose", ["x"], ["y"], perm=[1, 0]),
                       h.make_node("Identity", ["a"], ["z"])],
                      [tensor("x", [3, 7], code)], [tensor("y", [7, 3], code),
                      tensor("z", [3, 7], code), tensor("b", [3, 7], code)], [a, b], version=25)
        samples = []
        for i in (0, 1, 2):
            x = np.roll(payload, i+1)
            samples.append((dict(x=x), dict(y=x.T.copy(), z=payload, b=payload), None))
        yield name, graph, samples

    # Adjacent binary64 values round to the same binary32 midpoint, but
    # the correct directly rounded result can differ on either side.
    lower = np.array([0, 1, 2, 0x3ff, 0x400, 0x3bff, 0x3c00, 0x3c01, 0x7bfe], np.uint16)
    midpoint = (lower.view(np.float16).astype(np.float64)
                + (lower+1).view(np.float16).astype(np.float64))/2
    half = np.append(midpoint, 65520.)
    x = np.concatenate([half, -half])
    samples = []
    for data in (x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf)):
        with np.errstate(over="ignore"):
            y = data.astype(np.float16)
        samples.append((dict(x=data), dict(y=y), None))
    graph = model([h.make_node("Cast", ["x"], ["y"], to=T.FLOAT16)],
                  [tensor("x", [20], T.DOUBLE)], [tensor("y", [20], T.FLOAT16)])
    yield "direct-rounding", graph, samples


if __name__ == "__main__":
    run(cases(), set(FORMATS) | {"direct-rounding"})
