"""Verify padded and dilated windows, ties, index order and counted boundary cells."""
from itertools import product

import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for rank in (1, 2, 3):
        spatial = (4, 3, 5)[:rank]
        shape = (1, 2) + spatial
        kernel = (2, 2, 2)[:rank]
        stride = (2, 1, 2)[:rank]
        dilation = (2, 1, 1)[:rank]
        pads = (1, 1, 1)[:rank] + (1, 0, 0)[:rank]
        out = (1, 2) + tuple((n + pads[i] + pads[i+rank] - 1 - dilation[i]) // stride[i]+1
                              for i, n in enumerate(spatial))
        options = dict(kernel_shape=kernel, strides=stride, dilations=dilation, pads=pads)
        for kind in ("AveragePool", "MaxPool", "LpPool"):
            for variant in (0, 1):
                extra = {"AveragePool": dict(count_include_pad=variant), "MaxPool": dict(storage_order=variant),
                         "LpPool": dict(p=variant+1)}[kind]
                outputs = [tensor("y", out)]
                if kind == "MaxPool":
                    outputs.append(tensor("indices", out, T.INT64))
                node = h.make_node(kind, ["x"], [v.name for v in outputs], **options, **extra)
                graph = model([node], [tensor("x", shape)], outputs, version=22)
                samples = []
                for offset in (0, 3):
                    x = (np.arange(np.prod(shape)).reshape(shape) % 7 - 5 + offset).astype(np.float32)
                    y = np.empty(out, np.float32)
                    indices = np.empty(out, np.int64)
                    for pos in np.ndindex(out):
                        cells = []
                        for k in product(*(range(n) for n in kernel)):
                            q = tuple(pos[i+2] * stride[i] + k[i]*dilation[i] - pads[i] for i in range(rank))
                            if all(0 <= q[i] < spatial[i] for i in range(rank)):
                                cells.append((float(x[pos[:2]+q]), q))
                        vals = [item[0] for item in cells]
                        if kind == "MaxPool":
                            y[pos], where = max(cells, key=lambda item: item[0])
                            indices[pos] = pos[1]*np.prod(spatial) + np.ravel_multi_index(
                                where, spatial, order="F" if variant else "C")
                        elif kind == "AveragePool":
                            y[pos] = sum(vals) / (np.prod(kernel) if variant else len(vals))
                        else:
                            y[pos] = np.sqrt(sum(v*v for v in vals)) if variant else sum(map(abs, vals))
                    expected = {"y": y}
                    if kind == "MaxPool":
                        expected["indices"] = indices
                    samples.append(({"x": x}, expected, None))
                yield f"{rank}/{kind}/{variant}", graph, samples


if __name__ == "__main__":
    run(cases(), {f"{r}/{op}/{v}" for r in (1, 2, 3) for op in ("AveragePool", "MaxPool", "LpPool") for v in (0, 1)})
