"""Exercise both binary64 words over a wide distribution of exponents on a reused image."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def choose(numpy_choice, zero):
    """Max or Min, where -0.0 is less than +0.0. NumPy returns either operand for two zeros."""
    def impl(x, y):
        both = (x == 0) & (y == 0)
        return np.where(both, np.copysign(0., np.where(zero(np.signbit(x), np.signbit(y)), -1., 1.)), numpy_choice(x, y))
    return impl


def cases():
    d = np.finfo(np.float64)
    hi, lo, u = d.max, d.smallest_normal, d.smallest_subnormal
    tests = [
        ([0., -0., 0., -0., np.inf, np.inf, -np.inf, -np.inf, np.nan, 1., hi, -hi, lo, u, 3*u, 5*u],
         [0., 0., -0., -0., 0., -np.inf, np.inf, -np.inf, -1., np.nan, 2., -2., .5, .5, .5, .5]),
        ([u, -u, 3*u, 5*u, u, lo, -hi, hi, 1., 1.+2**-52, 1., -1., 1., 3., 17., -lo],
         [2., 2., 2., 2., u, hi, lo, u, 3., 1.+2**-52, -0., 0., np.inf, -np.inf, 5., 1.5])]
    rng = np.random.default_rng(6161)
    for _ in range(24):
        a, b = rng.integers(0, np.iinfo(np.uint64).max, size=(2, 16), dtype=np.uint64).view(np.float64)
        a[np.isnan(a)] = 1
        b[np.isnan(b)] = -1
        tests.append((a, b))
    for op, impl in (("Mul", np.multiply), ("Div", np.divide), ("Max", choose(np.maximum, np.logical_and)),
                     ("Min", choose(np.minimum, np.logical_or))):
        graph = model([h.make_node(op, ["x", "y"], ["z"])], [tensor(k, [16], T.DOUBLE) for k in ("x", "y")],
                      [tensor("z", [16], T.DOUBLE)])
        samples = []
        with np.errstate(all="ignore"):
            for a, b in tests:
                x, y = np.array(a, np.float64), np.array(b, np.float64)
                samples.append(({"x": x, "y": y}, {"z": impl(x, y)}, None))
        yield op, graph, samples


if __name__ == "__main__":
    run(cases(), {"Mul", "Div", "Max", "Min"})
