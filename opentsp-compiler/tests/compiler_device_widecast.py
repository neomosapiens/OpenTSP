"""Full-width casts must keep low-word contributions to rounding and truncation."""
import numpy as np
from onnx import helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def case(source, target, seeds):
    x = np.asarray(seeds, dtype=source)
    to = h.np_dtype_to_tensor_dtype(np.dtype(target))
    ty = h.np_dtype_to_tensor_dtype(x.dtype)
    graph = model([h.make_node("Cast", ["x"], ["y"], to=to)], [tensor("x", x.shape, ty)], [tensor("y", x.shape, to)])
    return f"{source.__name__}-{target.__name__}", graph, {"x": x}


def cases():
    for kind in (np.int64, np.uint64, np.uint32):
        d = np.iinfo(kind)
        values = [d.min, d.max, d.min + 1, 0, 1, 65519, 65520]
        for bit in (24, 30, 31, 32, 45, 55, 56, 57, 62, 63):
            if 1 << bit > d.max:
                continue
            midpoint = (1 << bit) + (1 << (bit - 24))
            for step in (-1, 0, 1, 2 << (bit - 24)):
                values.append(midpoint + step)
                if d.min:
                    values.append(-midpoint - step)
        yield case(kind, np.float32, values)
        yield case(kind, np.float16, values)
        common = [0., -0., 0.99, 1.99, 3.5, 10., 65504., 2.**-24]
        for fp in (np.float32, np.float16):
            data = common.copy()
            if fp == np.float32:
                data += [2.**31, np.nextafter(np.float32(d.max), np.float32(0.))]
                if d.bits == 64:
                    data += [2.**32 + 512, 2.**40, 2.**52, 2.**60]
            if d.min:
                data += [-x for x in data]
                if fp == np.float32:
                    data += [d.min]
            yield case(fp, kind, data)


if __name__ == "__main__":
    ids = {f"{a}-{b}" for a in ("uint32", "int64", "uint64") for b in ("float16", "float32")}
    run(cases(), ids | {"-".join(reversed(s.split("-"))) for s in ids})
