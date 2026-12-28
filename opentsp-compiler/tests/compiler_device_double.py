"""Observe both words of binary64, including cancellation and midpoint carries."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    f = np.finfo(np.float64)
    tiny, u, maximum = f.smallest_normal, f.smallest_subnormal, f.max
    a = [0., -0., 0., -0., np.inf, np.inf, -np.inf, -np.inf, np.nan, 1., 1., -1., 1., 1., tiny, tiny,
         u, -u, maximum, -maximum, 1.e300, 1.e-300, 0.1, 1., 1. + 2**-52, 2.**-150, -2.**-150,
         np.nextafter(2.**-150, 1.), 2.**-126, 1. + 2.**-24, np.nextafter(1. + 2.**-24, 2.)]
    b = [0., 0., -0., -0., np.inf, -np.inf, np.inf, -np.inf, 1., np.nan, 2**-53, 2**-53,
         np.nextafter(2**-53, 1.), np.nextafter(1., 0.), -u, u, u, -u, maximum, -maximum, 1.e-300, 1.e300,
         0.2, -1., 2**-53, 2.**-160, -2.**-160, 1., u, -2.**-54, 2.**-54]
    rng = np.random.default_rng(470429)
    extra = rng.standard_normal((2, 17))
    x = np.concatenate([np.array(a, np.float64), extra[0]])
    y = np.concatenate([np.array(b, np.float64), extra[1]])
    assert x.shape == y.shape == (48,)
    ty = T.DOUBLE
    inputs = [tensor(name, [48], ty) for name in ("x", "y")]
    specs = [("Add", "sum", ty), ("Sub", "diff", ty), ("Less", "lt", T.BOOL), ("Equal", "eq", T.BOOL)]
    nodes = [h.make_node(op, ["x", "y"], [k]) for op, k, _ in specs]
    nodes += [h.make_node("Neg", ["x"], ["minus"]), h.make_node("Abs", ["y"], ["magnitude"]),
              h.make_node("Where", ["lt", "sum", "diff"], ["chosen"])]
    outputs = [tensor(k, [48], t) for _, k, t in specs]
    outputs.extend(tensor(k, [48], ty) for k in ("minus", "magnitude", "chosen"))
    yield "sum-difference", model(nodes, inputs, outputs), dict(x=x, y=y)
    nodes = [h.make_node("Cast", ["x"], ["narrow"], to=T.FLOAT), h.make_node("Cast", ["narrow"], ["back"], to=ty)]
    yield "conversion", model(nodes, inputs[:1], [tensor("back", [48], ty), tensor("narrow", [48])]), dict(x=x)
    for name, data in (("typed", h.make_tensor("c", ty, x.shape, x.tolist())), ("raw", nh.from_array(x, "c"))):
        nodes = [h.make_node("Identity", ["c"], ["copy"])]
        yield name, model(nodes, inputs[:1], [tensor("copy", [48], ty), inputs[0]], [data]), dict(x=y)


if __name__ == "__main__":
    run(cases(), {"sum-difference", "conversion", "typed", "raw"})
