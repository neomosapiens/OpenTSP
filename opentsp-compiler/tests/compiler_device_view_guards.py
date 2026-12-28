"""Fixed output shapes still require validating live indexing parameters on chip."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    large = 1 << 32
    for kind, shape, output, attrs, good, bad in (
        ("Squeeze", (1, 1, 3, 1), [(1, 3)], {}, [[0, 3], [3, 1], [-1, -4]],
         [[0, -4], [0, 2], [large, 3], [1, -5]]),
        ("Unsqueeze", (1, 3), [(1, 1, 3, 1)], {}, [[0, 3], [3, 1], [-1, -4]],
         [[1, -3], [1, 2], [0, large + 3], [-1, 4]]),
        ("Split", (2, 3), [(2, 1), (2, 0), (2, 2)], dict(axis=-1), [[1, 0, 2]],
         [[1, 1, 1], [large+1, 0, 2], [0, 0, 2], [2, -1, 2]]),
        ("Expand", (2, 1), [(2, 4)], {}, [[2, 4], [1, 4]],
         [[2, 1], [2, 4-large], [2, -1], [0, 4]]),
        ("Tile", (2, 3), [(2, 6)], {}, [[1, 2]], [[2, 1], [1, -2], [1, 2+large], [0, 2]]),
        ("Tile", (2, 0), [(4, 0)], {}, [[2, 0], [2, 13], [2, 2**60]], [[2, -1], [1, 3]]),
        ("CenterCropPad", (4, 5), [(6, 2)], dict(axes=[-1, 0]), [[2, 6]],
         [[6, 2], [2, 6+large], [2, -1]]),
    ):
        outputs = [tensor(f"out{i}", dims) for i, dims in enumerate(output)]
        graph = model([h.make_node(kind, ["x", "axes"], [o.name for o in outputs], **attrs)],
                      [tensor("x", shape), tensor("axes", [len(good[0])], T.INT64)], outputs)
        samples = []
        for i, values in enumerate(good + bad):
            x = (np.arange(np.prod(shape), dtype=np.float32) - i).reshape(shape)
            if kind == "Split":
                arrays = np.split(x, [1, 1], axis=1)
            elif kind == "Expand":
                arrays = [np.broadcast_to(x, output[0])]
            elif kind == "Tile":
                arrays = [np.tile(x, good[0])]
            elif kind == "CenterCropPad":
                arrays = [np.pad(x[:, 1:3], [(1, 1), (0, 0)])]
            else:
                arrays = [x.reshape(output[0])]
            expected = dict(zip([o.name for o in outputs], arrays, strict=True))
            samples.append(({"x": x, "axes": np.array(values, np.int64)}, expected, 0 if i < len(good) else 2))
        yield kind + ("Empty" if 0 in shape else ""), graph, samples


if __name__ == "__main__":
    run(cases(), {"Squeeze", "Unsqueeze", "Split", "Expand", "Tile", "TileEmpty", "CenterCropPad"},
        codes={"success": 0, "invalid_shape": 2})
