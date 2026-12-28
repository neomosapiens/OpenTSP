"""Independent binary64 conversion decisions without an intermediate f32."""
import numpy as np
from onnx import helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    rng = np.random.default_rng(914)
    for kind in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, np.bool_):
        boolean = kind == np.bool_
        low, high = (0, 1) if boolean else (np.iinfo(kind).min, np.iinfo(kind).max)
        signed = low < 0
        edges = [low, high, low+1, high-1, 0, 1, -1 if signed else 1]
        for k in (24, 32, 53, 62, 63):
            for off in (-1, 0, 1, 2, 3, 511, 512, 513, 1023, 1024, 1025):
                for v in (2**k+off, -2**k-off):
                    if low <= v <= high:
                        edges.append(v)
        for from_double in (True, False):
            dest, src = (kind, np.float64) if from_double else (np.float64, kind)
            def tag(t):
                return h.np_dtype_to_tensor_dtype(np.dtype(t))
            if from_double:
                values = [float(n) for n in edges if low <= int(float(n)) <= high]
                values += [0., -0., .9999999999999999, -0.2, 1.9999999999999998, 5e-324]
                if boolean:
                    values += [np.inf, -np.inf, np.nan, -1e-224]
                else:
                    values += [v for v in (low+.9, np.nextafter(float(high), 0.),
                                            np.nextafter(float(low), 0.)) if low <= int(v) <= high]
                    for _ in range(46):
                        v = rng.uniform(max(low, -1e12), min(high, 1e12))
                        if low <= int(v) <= high:
                            values.append(v)
            else:
                values = edges+[int.from_bytes(rng.bytes(8), "little") % (high-low+1)+low for _ in range(46)]
            x = np.resize(np.asarray(values, src), ((len(values)+15)//16)*16).reshape(-1, 16)
            tests = [(dict(x=a), dict(y=a.astype(dest)), None) for a in x]
            graph = model([h.make_node("Cast", ["x"], ["y"], to=tag(dest))],
                          [tensor("x", [16], tag(src))], [tensor("y", [16], tag(dest))], version=21)
            yield f"{tag(src)}-{tag(dest)}", graph, tests


if __name__ == "__main__":
    tags = (2, 3, 4, 5, 6, 7, 9, 12, 13)
    run(cases(), {f"{t}-11" for t in tags} | {f"11-{t}" for t in tags})
