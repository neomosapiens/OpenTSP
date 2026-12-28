"""Check label width, ignored entries, weighted reductions and reused loss tensors."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    shape, grid = [2, 3, 9], [2, 9]
    for bits, ty in [(32, T.INT32), (64, T.INT64)]:
        skip = -3 if bits == 32 else 1 << 32
        dtype = np.int32 if bits == 32 else np.int64
        for mode in ("none", "mean", "sum"):
            outshape = grid if mode == "none" else []
            graph = model([h.make_node("NegativeLogLikelihoodLoss", ["x", "labels", "w"], ["loss"],
                                       reduction=mode, ignore_index=skip),
                           h.make_node("Add", ["loss", "loss"], ["twice"])],
                          [tensor("x", shape), tensor("labels", grid, ty), tensor("w", [3])],
                          [tensor("twice", outshape), tensor("loss", outshape)])
            samples = []
            for shift in range(3):
                x = -(np.arange(54, dtype=np.float32).reshape(shape)+1+shift)
                labels = ((np.arange(18, dtype=dtype)+shift) % 3).reshape(grid)
                labels[0, 0] = skip
                labels[1, -1] = skip
                w = np.roll(np.array([1, .5, 2], np.float32), shift)
                weight = np.zeros(grid, np.float32)
                value = np.zeros(grid, np.float32)
                for i, j in np.ndindex(*grid):
                    k = int(labels[i, j])
                    if k != skip:
                        weight[i, j] = w[k]
                        value[i, j] = -w[k]*x[i, k, j]
                loss = value if mode == "none" else value.sum()
                if mode == "mean":
                    loss /= weight.sum()
                expected = dict(twice=np.asarray(loss+loss), loss=np.asarray(loss))
                samples.append((dict(x=x, labels=labels, w=w), expected, 0))
                bad = labels.copy()
                bad[1, 7] = [-1, 3, (1 << 32)+1 if bits == 64 else 2147483647][shift]
                samples.append((dict(x=x, labels=bad, w=w), expected, 1))
            yield mode + str(bits), graph, samples


if __name__ == "__main__":
    run(cases(), {m + str(b) for b in (32, 64) for m in ("none", "mean", "sum")})
