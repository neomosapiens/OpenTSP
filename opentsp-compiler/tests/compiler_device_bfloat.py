"""Preserve bfloat16 payloads and round at every declared arithmetic boundary."""
import numpy as np
from ml_dtypes import bfloat16
from onnx import TensorProto as T, helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def bf(name, shape):
    return tensor(name, shape, T.BFLOAT16)


def cases():
    payload = np.array([0, 0x8000, 0x7fc5, 0xffd3, 1, 0x7f81, 0x7f80, 0xff80,
                        0x4080, 0x007f, 0x8001, 0x0080, 0x7f7f, 0x800f, 0x4321,
                        0xffff, 0xc090, 0x00ff], dtype=np.uint16)
    typed = T(name="fixed", data_type=T.BFLOAT16, dims=[18], int32_data=payload.tolist())
    graph = model([h.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
                  [bf("x", [3, 6])], [bf("y", [6, 3]), bf("fixed", [18])], [typed])
    samples = []
    for i in range(3):
        x = np.roll(payload, i).view(bfloat16).reshape(3, 6)
        samples.append(({"x": x}, {"y": x.T.copy(), "fixed": payload.view(bfloat16)}, None))
    yield "movement", graph, samples

    graph = model([h.make_node("Cast", ["x"], ["y"], to=T.BFLOAT16),
                   h.make_node("Cast", ["y"], ["z"], to=T.FLOAT)],
                  [tensor("x", [64])], [bf("y", [64]), tensor("z", [64])])
    samples = []
    for offset in (0, 1, 0x7fff, 0x8000, 0x8001, 0xffff):
        high = np.array([0, 1, 0x7f, 0x80, 0x3f80, 0x3f81, 0x7f7e, 0x7f7f,
                         0x8000, 0x8001, 0x807f, 0x8080, 0xbf80, 0xbf81, 0xff7e, 0xff7f]*4, np.uint32)
        x = ((high << 16) + offset).view(np.float32)
        with np.errstate(over="ignore"):
            y = x.astype(bfloat16)
        samples.append(({"x": x}, {"y": y, "z": y.astype(np.float32)}, None))
    yield "round", graph, samples

    graph = model([h.make_node("Add", ["x", "b"], ["a"]),
                   h.make_node("Mul", ["a", "b"], ["p"]),
                   h.make_node("MatMul", ["p", "w"], ["y"])],
                  [bf("x", [3, 5]), bf("b", [5]), bf("w", [5, 4])],
                  [bf("a", [3, 5]), bf("p", [3, 5]), bf("y", [3, 4])])
    samples = []
    for seed in range(5):
        gen = np.random.default_rng(seed)
        x, b, w = [gen.standard_normal(shape).astype(bfloat16) for shape in ((3, 5), (5,), (5, 4))]
        a = (x + b).astype(bfloat16)
        p = (a * b).astype(bfloat16)
        y = np.zeros((3, 4), dtype=np.float32)
        for j in range(5):
            y += p[:, j:j+1].astype(np.float32) * w[j].astype(np.float32)
        samples.append((dict(x=x, b=b, w=w), dict(a=a, p=p, y=y.astype(bfloat16)), None))
    yield "chain", graph, samples


if __name__ == "__main__":
    run(cases(), {"movement", "round", "chain"})
