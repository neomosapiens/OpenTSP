"""Unannotated reduction values retain their rank, live extents and order at every use."""
import numpy as np
from onnx import TensorProto as T, helper as h
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for name, count, keep, noop in (("axis", 1, 0, 0), ("multiple", 2, 1, 0),
                                    ("whole", 0, 1, 0), ("noop", 0, 0, 1), ("fixed", 2, 0, 0)):
        dims = [2, 3, 4]
        rank = 3 if keep or noop else 3-count
        out = {"whole": [1, 1, 1], "noop": dims, "fixed": [4]}.get(name, [None]*rank)
        nodes = [h.make_node("ReduceSum", ["data", "axes"], ["fold"], keepdims=keep, noop_with_empty_axes=noop),
                 h.make_node("Neg", ["fold"], ["negative"]),
                 h.make_node("Cast", ["negative"], ["half"], to=T.FLOAT16),
                 h.make_node("CastLike", ["half", "data"], ["restored"]),
                 h.make_node("Shape", ["negative"], ["shape"]),
                 h.make_node("Add", ["restored", "negative"], ["out"])]
        graph = model(nodes, [tensor("data", dims), tensor("axes", [count], T.INT64)],
                      [tensor("shape", [rank], T.INT64), tensor("out", out)], version=18)
        samples = []
        choices = {0: [[], []], 1: [[1], [0], [-1], [-4], [1 << 32]],
                   2: [[0, 1], [-2, 0], [0, -1], [-1, 1], [2, -1], [1, 1 << 32]]}[count]
        for j, axes in enumerate(choices):
            x = np.arange(24, dtype=np.float32).reshape(dims) - 5 - j
            valid = all(-3 <= k < 3 for k in axes) and len({k % 3 for k in axes}) == count
            chosen = axes if valid else choices[0]
            if name == "fixed":
                valid &= {k % 3 for k in axes} == {0, 1}
                chosen = choices[0]
            total = x if noop else np.sum(x, axis=tuple(chosen) if chosen else None, keepdims=bool(keep))
            expected = dict(shape=np.array(total.shape, np.int64), out=-2*total)
            status = (0 if valid else 2) if count else None
            samples.append((dict(data=x, axes=np.array(axes, np.int64)), expected, status))
        yield name, graph, samples


def varying(name, _):
    if name in {"axis", "multiple"}:
        return {1: ([-1] * (2 if name == "axis" else 3), 24)}
    return None


if __name__ == "__main__":
    run(cases(), {"axis", "multiple", "whole", "noop", "fixed"}, varying=varying,
        codes={"success": 0, "invalid_shape": 2})
