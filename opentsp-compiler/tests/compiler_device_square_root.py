"""Binary32 and binary16 square root. Compare every output bit, including signed zeros."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dtype, ty, bits in ((np.float32, T.FLOAT, np.uint32), (np.float16, T.FLOAT16, np.uint16)):
        f = np.finfo(dtype)
        edges = np.array([-0., 0., -1., np.inf, -np.inf, np.nan, 1., 2., 3., 4., 5., 9., 10., 257.,
                          f.smallest_subnormal, 3*f.smallest_subnormal, f.smallest_normal, f.max], dtype)
        squares = np.array([.25, .5, 1., 4., 9., 16., 25., 1024.], dtype)
        rnd = np.random.default_rng(1389).integers(0, np.iinfo(bits).max//2, 46, dtype=bits).view(dtype)
        rnd[np.isnan(rnd)] = 1
        x = np.concatenate([edges, np.nextafter(squares, dtype(0)), np.nextafter(squares, dtype(np.inf)), rnd])
        assert x.shape == (80,)
        node = h.make_node("Sqrt", ["x"], ["root"])
        graph = model([node, h.make_node("Mul", ["root", "root"], ["back"])],
                      [tensor("x", [80], ty)], [tensor("root", [80], ty), tensor("back", [80], ty)])
        yield dtype.__name__, graph, {"x": x}


if __name__ == "__main__":
    with np.errstate(all="ignore"):
        run(cases(), {"float16", "float32"})
