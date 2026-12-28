"""Rotations must leave the unrotated suffix intact and reject full-width invalid positions."""
import numpy as np
from ml_dtypes import bfloat16
from onnx import helper as h, TensorProto as T
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    for packed, inter, ty, dtype in ((True, False, T.FLOAT16, np.float16), (False, True, T.BFLOAT16, bfloat16)):
        dims = [2, 2, 12] if packed else [2, 2, 2, 6]
        x = np.arange(48, dtype=np.float32).reshape(dims).astype(dtype)
        x.reshape(-1, 6)[:, 4:] = np.array([-0., np.nan], dtype=dtype)
        cos = np.array([[1, 0], [0, -1], [1, 1]], dtype)
        sin = np.array([[0, 1], [-1, 0], [0, 0]], dtype)
        attrs = {"num_heads": 2} if packed else {}
        op = h.make_node("RotaryEmbedding", ["x", "c", "s", "ids"], ["y"],
                         rotary_embedding_dim=4, interleaved=int(inter), **attrs)
        graph = model([op], [tensor("x", dims, ty), tensor("c", [3, 2], ty),
                            tensor("s", [3, 2], ty), tensor("ids", [2, 2], T.INT64)],
                      [tensor("y", dims, ty)], version=23)
        samples = []
        for k in (1, 0, 2, -1, 3, 1 << 32, (1 << 32) + 1, -(1 << 32)):
            pos = np.array([[2, 1], [0, k]], np.int64)
            valid = 0 <= k < 3
            out = x.copy()
            data = x.reshape(2, 2, 2, 6)
            if valid:
                for i, j, hidx in np.ndindex(2, 2, 2):
                    idx = (i, j, hidx) if packed else (i, hidx, j)
                    for p, (l, r) in enumerate(((0, 1), (2, 3)) if inter else ((0, 2), (1, 3))):
                        a, b = float(data[idx][l]), float(data[idx][r])
                        c, s = float(cos[pos[i, j], p]), float(sin[pos[i, j], p])
                        out.reshape(2, 2, 2, 6)[idx][[l, r]] = [a*c - b*s, a*s + b*c]
            samples.append((dict(x=x, c=cos, s=sin, ids=pos), dict(y=out), 0 if valid else 1))
        yield "packed" if packed else "interleaved", graph, samples


if __name__ == "__main__":
    run(cases(), {"packed", "interleaved"}, codes={"success": 0, "index_out_of_range": 1})
