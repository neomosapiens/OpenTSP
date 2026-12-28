"""Vary live scalar/shape inputs, including high words, on the same device image."""
import numpy as np
from onnx import helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def graph(name, feeds, y, **attrs):
    def port(key, x):
        return tensor(key, x.shape, h.np_dtype_to_tensor_dtype(x.dtype))
    return model([h.make_node(name, list(feeds), ["y"], **attrs)], [port(k, x) for k, x in feeds.items()],
                 [port("y", y)], version=21)


def cases():
    samples = []
    for i, depth in enumerate((3, 2, 3 + 2**32, 3, -1, 3)):
        x = np.array([-1, -3, 0, -4, 1, 2, 3, 2**32+1, -2**32+2, -(2**63)], np.int64)+i%2
        values = np.array([-2**40+11, 2**62-i], np.int64)
        feeds = dict(x=x, depth=np.array(depth, np.int64), values=values)
        y = np.array([[values[int(v == j or v == j-3)] for v in x] for j in range(3)])
        samples.append((feeds, dict(y=y), 0 if depth == 3 else 2))
    yield "indicators", graph("OneHot", feeds, y, axis=0), samples
    for rank in (2, 3):
        samples = []
        for i in range(5):
            shape = [1, 7+i]+[1]*(rank-1)+[2]
            y = np.zeros([1]+shape[2:]+[rank], np.float32)
            theta = np.arange(rank*(rank+1), dtype=np.float32).reshape(1, rank, rank+1) + i
            y.reshape(2, rank)[:] = theta[0, :, -1] + np.array([[-1], [1]]) * theta[0, :, 0]
            if i in (1, 2, 3):
                shape[[0, -1, 2][i-1]] += [2**32, 1, -1][i-1]
            feeds = dict(theta=theta, size=np.array(shape, np.int64))
            samples.append((feeds, dict(y=y), 0 if i in (0, 4) else 2))
        yield f"affine-{rank}", graph("AffineGrid", feeds, y, align_corners=1), samples
    for name in ("BlackmanWindow", "HammingWindow", "HannWindow"):
        y = np.ones(1, np.float32)
        samples = [(dict(n=np.array(k, np.int64)), dict(y=y), 0 if k == 1 else 2)
                   for k in (1, 2, 0, -1, 2**32+1, 1)]
        yield name, graph(name, samples[0][0], y, periodic=0), samples


if __name__ == "__main__":
    run(cases(), {"indicators", "affine-2", "affine-3", "BlackmanWindow", "HammingWindow", "HannWindow"},
        codes={"success": 0, "invalid_shape": 2})
