"""Power must preserve exponent type, parity, exact decisions and operand order."""
import numpy as np
from onnx import helper as h
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    for base, exponent in [(np.int32, np.int32), (np.int64, np.uint64), (np.int64, np.float32),
                           (np.float32, np.int64), (np.float16, np.uint64), (np.float64, np.float64)]:
        kind = np.dtype(base).kind
        floating = np.dtype(exponent).kind == "f"
        samples = []
        for i in range(3):
            if kind == "i":
                a = [3, -2, -1, 0, 1, 2, 3, 5, 7, 9, -5, -11, 12, 6, 4, 0]
                b = [i+3, 4+i, 1, 0, 1, i, i+6, 4, i+2, 2, 5, 3, 4, 0, 2, 1]
                if floating:
                    a[12:] = [9, 64, 27, 256]
                    b[12:] = [.5, -.5, 1.5, .25]
                else:
                    a[7] = 2**(np.dtype(base).itemsize*8-3)+i
                    b[2] = int(np.iinfo(exponent).max)-i
            else:
                a = [-0., -0., -1, -1, 1, 2, -2, -2, .5, 4, 0, 1, 2, -1, 1, 4]
                b = [3, 2, 1, 2, 4, i, 3, 2, 3, 1, 0, 0, 4, i, 0, 2]
                if not floating:
                    b[2] = int(np.iinfo(exponent).max)-2*i
                    b[3] = b[2]-1
                else:
                    a[9:13] = [-0., 0., -np.inf, np.inf]
                    b[9:13] = [-3., -2., -3., -4.]
            x = np.array(a, base)
            t = np.array(b, exponent)
            if kind == "i":
                width = np.dtype(base).itemsize*8
                def oracle(x, e):
                    if floating:
                        return int(float(x)**float(e))
                    return (pow(int(x), int(e), 1 << width)+(1 << (width-1))) % (1 << width)-(1 << (width-1))
                y = np.array([oracle(v, e) for v, e in zip(x, t)], base)
            else:
                with np.errstate(divide="ignore"):
                    y = np.array([np.power(v, int(e) if abs(int(e)) < 100 else 1+int(e % 2 == 0))
                                  for v, e in zip(x, t)], base)
            samples.append((dict(x=x, t=t), dict(y=y), None))
        a, b = (h.np_dtype_to_tensor_dtype(v.dtype) for v in (x, t))
        graph = model([h.make_node("Pow", ["x", "t"], ["y"])],
                      [tensor("x", [16], a), tensor("t", [16], b)], [tensor("y", [16], a)], version=21)
        yield f"{a}-{b}", graph, samples


if __name__ == "__main__":
    run(cases(), {"6-6", "7-13", "7-1", "1-7", "10-13", "11-11"})
