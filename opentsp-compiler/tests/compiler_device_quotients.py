"""Compute signed and unsigned reference quotients with unbounded integer arithmetic."""
import numpy as np
from onnx import helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def expected(x, y):
    def trunc(a, b):
        magnitude = abs(a) // abs(b)
        return -magnitude if (a < 0) != (b < 0) else magnitude
    pairs = list(zip(x.tolist(), y.tolist(), strict=True))
    q = [trunc(a, b) for a, b in pairs]
    r = [a - b*item for (a, b), item in zip(pairs, q, strict=True)]
    return {k: np.array(v, dtype=x.dtype) for k, v in (("div", q), ("mod", [a % b for a, b in pairs]), ("rem", r))}


def cases():
    for width in (8, 16, 32, 64):
        for sign in ("int", "uint"):
            name = sign + str(width)
            dtype = np.dtype(name)
            ty = h.np_dtype_to_tensor_dtype(dtype)
            lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
            signed = lo < 0
            neg = -1 if signed else 1
            shape = [16]
            inputs = [tensor(k, shape, ty) for k in ("x", "y")]
            outputs = [tensor(k, shape, ty) for k in ("div", "mod", "rem")]
            graph = model([h.make_node("Div", ["x", "y"], ["div"]),
                           h.make_node("Mod", ["x", "y"], ["mod"]),
                           h.make_node("Mod", ["x", "y"], ["rem"], fmod=1)], inputs, outputs)
            pairs = [(hi, 1), (lo, 1), (hi, 3), (lo, 7), (lo+1, neg*3), (hi, hi), (hi-1, hi), (0, hi),
                     (lo, neg*hi), (hi, neg*7), (7*neg, neg*3), (11*neg, 3), (9, neg*3), (hi, lo or hi),
                     (hi, 2**(width//2)+1), (lo+1, neg)]
            a, b = (np.asarray(v, dtype=dtype) for v in zip(*pairs))
            samples = [({"x": a, "y": b}, expected(a, b), None)]
            rng = np.random.default_rng(width)
            for i in range(7):
                x = rng.integers(lo, hi, size=shape, dtype=dtype)
                y = rng.integers(lo, hi, size=shape, dtype=dtype)
                if i % 2:
                    y >>= width // 2
                y[y == 0] = 3
                if signed:
                    y[(y == -1) & (x == lo)] = 1
                samples.append(({"x": x, "y": y}, expected(x, y), None))
            yield name, graph, samples


if __name__ == "__main__":
    run(cases(), {f"{sign}{bits}" for sign in ("int", "uint") for bits in (8, 16, 32, 64)})
