"""Observe individual activation and weight codes through an ordinary ONNX contraction."""
import numpy as np
from ml_dtypes import int4
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    a = [3, 7]
    w = [7, 4]
    grid = [3, 4]
    # Final block contains one row. Axes resolve from different ends.
    graph = model([
        h.make_node("QuantizeLinear", ["x", "s", "z"], ["a"], axis=-2),
        h.make_node("DequantizeLinear", ["a", "s", "z"], ["left"], axis=0),
        h.make_node("QuantizeLinear", ["w", "g", "offset"], ["b"], axis=0, block_size=3),
        h.make_node("DequantizeLinear", ["b", "g", "offset"], ["right"], axis=-2, block_size=3),
        h.make_node("MatMul", ["left", "right"], ["y"])],
        [tensor("x", a), tensor("s", [3]), tensor("z", [3], T.INT8), tensor("w", w),
         tensor("g", grid), tensor("offset", grid, T.INT4)],
        [tensor("a", a, T.INT8), tensor("left", a), tensor("b", w, T.INT4),
         tensor("right", w), tensor("y", [3, 4])])
    samples = []
    for i in range(3):
        s = np.roll(np.array([.25, 1, 2], np.float32), i)
        z = np.roll(np.array([-5, 0, 11], np.int8), i)
        g = np.resize(s, grid)
        offset = np.resize(np.array([-3, 1, 2, 7, 0, -8], np.int8), grid).astype(int4)
        scale = np.repeat(g, 3, axis=0)[:7]
        bias = np.repeat(offset.astype(np.float32), 3, axis=0)[:7]
        x = np.resize(np.array([-511., -127.5, -2.5, -.5, .5, 1.5, 126.5, 511.], np.float32), a) * s[:, None]
        weights = (np.arange(28, dtype=np.float32).reshape(w)-13.5) * scale
        for direction in (0., -np.inf, np.inf):
            def perturb(v):
                return np.nextafter(v, np.float32(direction)) if direction else v
            xx, ww = map(perturb, (x, weights))
            aa = np.clip(np.rint(xx/s[:, None])+z[:, None], -128, 127).astype(np.int8)
            bb = np.clip(np.rint(ww/scale)+bias, -8, 7).astype(int4)
            left = (aa.astype(np.float32)-z[:, None])*s[:, None]
            right = (bb.astype(np.float32)-bias)*scale
            samples.append((dict(x=xx, s=s, z=z, w=ww, g=g, offset=offset),
                            dict(a=aa, left=left, b=bb, right=right, y=left @ right), None))
    yield "mixed", graph, samples

    graph = model([h.make_node("DynamicQuantizeLinear", ["x"], ["a", "s", "z"]),
                   h.make_node("DequantizeLinear", ["a", "s", "z"], ["out"])],
                  [tensor("x", a)], [tensor("a", a, T.UINT8), tensor("s", []),
                                    tensor("z", [], T.UINT8), tensor("out", a)])
    samples = []
    for lo in (0, -127, -255, -64, None):
        x = np.zeros(a, np.float32) if lo is None else np.linspace(lo, lo+255, 21, dtype=np.float32).reshape(a)
        zero = np.array(-(lo or 0), np.uint8)
        q = np.clip(np.rint(x)+zero, 0, 255).astype(np.uint8)
        samples.append((dict(x=x), dict(a=q, s=np.array(1., np.float32), z=zero,
                                         out=q.astype(np.float32)-zero), None))
    yield "dynamic", graph, samples


if __name__ == "__main__":
    run(cases(), {"mixed", "dynamic"})
