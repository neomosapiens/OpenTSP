"""Replay the IR-0 Gather population with the original indices and adversarial full words."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dims, axis in [((3, 4), 0), ((2, 3, 4), -2), ((2, 3, 4), -1)]:
        data = np.arange(np.prod(dims), dtype=np.float32).reshape(dims)
        bias = np.arange(dims[-1], dtype=np.float32) + np.float32(1.5)
        n = dims[axis]
        for dtype, code in [(np.int64, T.INT64), (np.int32, T.INT32)]:
            for indices in (np.asarray(-1, dtype), np.array([0, -n, -1, 0], dtype),
                            np.array([[1, -1], [1, 0]], dtype), np.empty((1, 0), dtype)):
                key = f"axis-{axis}-{np.dtype(dtype).name}-{indices.ndim}-{indices.size}"
                picked = np.take(data - bias, indices, axis=axis)
                source = model([h.make_node("Sub", ["x", "bias"], ["t"]),
                                h.make_node("Gather", ["t", "idx"], ["y"], axis=axis),
                                h.make_node("Add", ["y", "y"], ["d"])],
                               [tensor("x", dims), tensor("bias", bias.shape), tensor("idx", indices.shape, code)],
                               [tensor("d", picked.shape), tensor("t", dims), tensor("y", picked.shape)])
                yield key, source, dict(x=data, bias=bias, idx=indices)


def challenges(name, graph, feeds):
    idx = feeds["idx"]
    if not idx.size:
        return
    n = feeds["x"].shape[graph.graph.node[1].attribute[0].i]
    invalid = [n, -n - 1]
    if idx.dtype == np.int64:
        invalid.extend([2**32, -(2**63)])
    for value in invalid:
        other = idx.copy()
        other.reshape(-1)[-1] = value
        yield f"invalid-{value}", dict(feeds, idx=other), 1
    other = np.where(idx == 0, n - 1, 0).astype(idx.dtype)
    yield "changed-table-and-index", dict(feeds, x=-feeds["x"], idx=other), 0


if __name__ == "__main__":
    ids = {f"axis-{axis}-{dtype}-{tail}" for axis in (0, -2, -1) for dtype in ("int32", "int64")
           for tail in ("0-1", "1-4", "2-4", "2-0")}
    run(cases(), ids, challenges)
