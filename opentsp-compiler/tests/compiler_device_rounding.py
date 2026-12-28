"""Check discrete rounding decisions, nonfinite classification and signed zero."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dtype, ty in ((np.float16, T.FLOAT16), (np.float32, T.FLOAT)):
        f = np.finfo(dtype)
        far = np.array(2**(f.nmant+1), dtype)
        seeds = np.array([0., -0., np.inf, -np.inf, np.nan, f.max, -f.max, f.smallest_subnormal,
                          -f.smallest_subnormal, far, -far, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.01, -3.01], dtype)
        sample = seeds[11:]
        x = np.concatenate([seeds, np.nextafter(sample, dtype(np.inf)), np.nextafter(sample, dtype(-np.inf))])
        shape = [x.size]
        ops = [("Round", "rn", ty, {}), ("Ceil", "up", ty, {}), ("Floor", "down", ty, {}),
               ("IsNaN", "nan", T.BOOL, {}), ("IsInf", "inf", T.BOOL, {}),
               ("IsInf", "pos", T.BOOL, {"detect_negative": 0}), ("IsInf", "neg", T.BOOL, {"detect_positive": 0})]
        nodes = [h.make_node(op, ["x"], [name], **attrs) for op, name, _, attrs in ops]
        outs = [tensor(name, shape, tag) for _, name, tag, _ in ops]
        yield dtype.__name__, model(nodes, [tensor("x", shape, ty)], outs, version=21), dict(x=x)


if __name__ == "__main__":
    run(cases(), {"float16", "float32"})
