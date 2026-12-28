"""Exact independent signed floating remainders across the full exponent range."""
import math
from fractions import Fraction
import numpy as np
from onnx import helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def reference(x, y, trunc):
    a, b = Fraction(float(x)), Fraction(float(y))
    q = int(a/b) if trunc else a//b
    r = a - b*q
    return float(r) if r else math.copysign(0., float(x if trunc else y))


def cases():
    rng = np.random.default_rng(771)
    for dtype in (np.float16, np.float32, np.float64):
        info = np.finfo(dtype)
        tiny, large = info.smallest_subnormal, info.max
        start = np.array([large, tiny, info.smallest_normal, 0., -0., 1., 2., -4., 7.,
                          large, large, 1., 8., large, .25, info.smallest_normal], dtype)
        divisor = np.array([3*tiny, large, 3*tiny, -1., 1., 3., -2., 1., 5.,
                            tiny, 11., large, 3., 3., .0625, tiny], dtype)
        tag = h.np_dtype_to_tensor_dtype(np.dtype(dtype))
        for trunc in (0, 1):
            tests = []
            for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1), (0, 0), (0, 0)]:
                if sx:
                    a, b = start*sx, divisor*sy
                else:
                    def random():
                        m = rng.uniform(.5, 1., size=16)*rng.choice([-1., 1.], 16)
                        return np.ldexp(m, rng.integers(info.minexp-info.nmant+1, info.maxexp, 16)).astype(dtype)
                    a, b = random(), random()
                ref = np.array([reference(x, y, trunc) for x, y in zip(a, b)], dtype)
                tests.append((dict(a=a, b=b), dict(y=ref), None))
            graph = model([h.make_node("Mod", ["a", "b"], ["y"], fmod=trunc)],
                          [tensor(k, [16], tag) for k in ("a", "b")], [tensor("y", [16], tag)], version=21)
            yield f"{info.bits}-{trunc}", graph, tests


if __name__ == "__main__":
    run(cases(), {f"{n}-{m}" for n in (16, 32, 64) for m in (0, 1)})
