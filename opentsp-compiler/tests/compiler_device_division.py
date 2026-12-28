"""IEEE quotient rounding, gradual underflow and signed zeros on real VXM words."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import tensor, model


def cases():
    for dtype, ty, bits in ((np.float32, T.FLOAT, np.uint32), (np.float16, T.FLOAT16, np.uint16)):
        f = np.finfo(dtype)
        low, high, u = f.smallest_normal, f.max, f.smallest_subnormal
        a = [0., -0., 1., -1., 0., np.inf, np.inf, np.nan, 1., low, -low, high, u, u*3, u*5, -u, low,
             0.1, 0.3, -4., 2., -1., 1., 5., high, -high, -np.inf, -0., 1., 1., 3.]
        b = [-1., -1., -0., -0., 0., np.inf, -2., 1., np.nan, 2., 3., u, 2., 2., 2., 4., u,
             3., 0.1, 2., 3., 9., low, high, high, -2., 3., 3., -np.inf, np.inf, -7.]
        random = np.random.default_rng(20261214)
        def mix(values):
            words = random.integers(0, np.iinfo(bits).max, size=49, dtype=bits).view(dtype)
            words[np.isnan(words)] = 1.
            return np.concatenate([np.array(values, dtype), words])
        x, y = mix(a), mix(b)
        assert x.shape == y.shape == (80,)
        args = [tensor(k, [80], ty) for k in ("x", "y")]
        nodes = [h.make_node("Div", ["x", "y"], ["q"]), h.make_node("Less", ["q", "x"], ["decision"])]
        outs = [tensor("q", [80], ty), tensor("decision", [80], T.BOOL)]
        yield "division/" + dtype.__name__, model(nodes, args, outs), dict(x=x, y=y)
        nodes = [h.make_node("Reciprocal", ["x"], ["q"])]
        yield "reciprocal/" + dtype.__name__, model(nodes, args[:1], outs[:1]), dict(x=x)


if __name__ == "__main__":
    run(cases(), {f"{kind}/float{w}" for kind in ("division", "reciprocal") for w in (16, 32)})
