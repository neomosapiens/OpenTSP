"""Row/column parameters, optional zero points, exact half ties and saturation."""
from fractions import Fraction
import numpy as np
from onnx import helper as h
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def port(name, a):
    return tensor(name, list(a.shape), h.np_dtype_to_tensor_dtype(a.dtype))


def quantized(a, sa, za, b, sb, zb, sy, zy):
    s = (a.astype(np.int64) - za) @ (b.astype(np.int64) - zb)
    s = s.astype(np.int32)
    result = np.empty(s.shape, zy.dtype)
    low, high = np.iinfo(zy.dtype).min, np.iinfo(zy.dtype).max
    arrays = [np.broadcast_to(v, s.shape) for v in (sa, sb, sy, zy)]
    for i in np.ndindex(s.shape):
        x, w, y, z = (Fraction(float(v[i])) for v in arrays)
        value = round(int(s[i]) * x * w / y) + int(z)
        result[i] = max(low, min(high, value))
    return result


def cases():
    rng = np.random.default_rng(2233)
    for name in ("broadcast", "ties", "wide"):
        samples = []
        for j in range(5):
            if name == "broadcast":
                a = rng.integers(0, 256, (2, 1, 2, 3), np.uint8)
                b = rng.integers(-128, 128, (1, 2, 3, 4), np.int8)
                za = rng.integers(0, 256, (2, 1, 2, 1), np.uint8)
                zb = rng.integers(-128, 128, (1, 2, 1, 4), np.int8)
                zy = rng.integers(-128, 128, (1, 1, 1, 4), np.int8)
                sa, sb, sy = (rng.uniform(.03, .15, v.shape).astype(np.float32) for v in (za, zb, zy))
            elif name == "ties":
                a = np.array([[-1], [1], [3], [5], [127], [-128]], np.int8)
                b = np.array([[1, 5, -3, 127]], np.int8)
                za, zb, zy = (np.array(k, np.int8) for k in (0, 0, -3+j))
                sa = np.array([.5, np.nextafter(np.float32(.5), np.float32(0)),
                               np.nextafter(np.float32(.5), np.float32(1)), 2**-145, 2**120][j], np.float32)
                sb, sy = np.array(1., np.float32), np.array(1., np.float32)
            else:
                a = np.full((1, 265), 255, np.uint8)
                b = np.full((265, 1), 255, np.uint8)
                a[0, 0] -= j
                za, zb, zy = (np.array(k, np.uint8) for k in (0, 0, 7))
                sa, sb = np.array(1., np.float32), np.array(1., np.float32)
                sy = np.array((int(a.sum())*255)/99.5, np.float32)
            feeds = dict(a=a, sa=sa, za=za, b=b, sb=sb, zb=zb, sy=sy, zy=zy)
            y = quantized(**feeds)
            samples.append((feeds, dict(y=y), None))
        graph = model([h.make_node("QLinearMatMul", list(feeds), ["y"])],
                      [port(k, v) for k, v in feeds.items()], [port("y", y)], version=21)
        yield name, graph, samples

    for mask in range(4):
        a = np.arange(15, dtype=np.uint8).reshape(3, 5)
        b = np.arange(-10, 10, dtype=np.int8).reshape(5, 4)
        feeds = dict(a=a, b=b)
        if mask & 1:
            feeds["za"] = np.array([3, 7, 19], np.uint8)
        if mask & 2:
            feeds["zb"] = np.array([0, -2, 3, 4], np.int8)
        y = (a.astype(np.int32) - np.asarray(feeds.get("za", 0), np.int32).reshape(-1, 1)) @ (
            b.astype(np.int32) - np.asarray(feeds.get("zb", 0), np.int32))
        slots = ["a", "b", "za" if mask & 1 else "", "zb" if mask & 2 else ""]
        graph = model([h.make_node("MatMulInteger", slots, ["y"])],
                      [port(k, v) for k, v in feeds.items()], [port("y", y)], version=21)
        yield f"slots-{mask}", graph, [(feeds, dict(y=y), None)]


if __name__ == "__main__":
    run(cases(), {"broadcast", "ties", "wide"} | {f"slots-{m}" for m in range(4)})
