"""Compute target shapes with the integer operators that model exporters write.

Every graph expands x to a shape that no value states directly: vector operators compute it from constants. The
expected shapes come from NumPy. In the last program an input selects the target, and one choice is not a valid extent.
"""
import numpy as np
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run

VERSIONS = (13, 18)


def const(**values):
    return [nh.from_array(np.asarray(v, np.int64), name=k) for k, v in values.items()]


def node(kind, inputs, output, **attrs):
    return h.make_node(kind, inputs.split(","), [output], **attrs)


def splat(value, dtype=np.int64):
    return nh.from_array(np.array([value], dtype))


# name: (nodes that compute s, constants, the shape). x has the shape [1, 4].
SHAPES = {
    "minus-one-mask": ([node("ConstantOfShape", "r", "ones", value=splat(1)), node("Mul", "ones,m", "n"),
                        node("Equal", "k,n", "c"), node("Where", "c,ones,k", "s")],
                       dict(r=[2], m=-1, k=[2, -1]), (2, 1)),
    "splat-min": ([node("ConstantOfShape", "r", "o", value=splat(4)), node("Min", "o,k", "s")],
                  dict(r=[2], k=[2, 9]), (2, 4)),
    "splat-int32": ([node("ConstantOfShape", "r", "o", value=splat(2, np.int32)), node("Cast", "o", "w", to=T.INT64),
                     node("Mul", "w,k", "s")], dict(r=[2], k=[1, 2]), (2, 4)),
    "max": ([node("Max", "a,b,c", "s")], dict(a=[-3, 4], b=[3, 1], c=[1, 2]), (3, 4)),
    "range": ([node("Range", "a,b,c", "s")], dict(a=2, b=6, c=2), (2, 4)),
    "range-down": ([node("Range", "a,b,c", "q"), node("Div", "q,k", "s")], dict(a=8, b=0, c=-4, k=[4, 1]), (2, 4)),
    "tile": ([node("Tile", "p,t", "q"), node("Mul", "q,k", "s")], dict(p=[2], t=[2], k=[1, 2]), (2, 4)),
    "expand": ([node("Expand", "p,t", "q"), node("Mul", "q,k", "s")], dict(p=[2], t=[2], k=[1, 2]), (2, 4)),
    "cumsum": ([node("CumSum", "p,z", "s")], dict(p=[2, 2], z=0), (2, 4)),
    "cumsum-exclusive": ([node("CumSum", "p,z", "q", exclusive=1), node("Add", "q,k", "s")],
                         dict(p=[4, 9], z=0, k=[3, 0]), (3, 4)),
    "cumsum-reverse": ([node("CumSum", "p,z", "s", reverse=1)], dict(p=[-2, 4], z=0), (2, 4)),
    "sum": ([node("ReduceSum", "p", "q"), node("Mul", "q,k", "s")], dict(p=[1, 1], k=[1, 2]), (2, 4)),
    "product": ([node("ReduceProd", "p", "q"), node("Mul", "q,k", "s")], dict(p=[2, 1], k=[1, 2]), (2, 4)),
    "largest": ([node("ReduceMax", "p", "q"), node("Mul", "q,k", "s")], dict(p=[1, 2], k=[1, 2]), (2, 4)),
    "smallest": ([node("ReduceMin", "p", "q"), node("Mul", "q,k", "s")], dict(p=[2, 7], k=[1, 2]), (2, 4)),
    # 2^63 - 1 + 3 wraps to -(2^63 - 2). The payload is not usable as an exact integer, so the device computes it.
    "wrapped-values": ([node("CumSum", "p,z", "s2"), node("Identity", "k", "s")],
                       dict(p=[2**63 - 1, 3], z=0, k=[2, 4]), (2, 4)),
}


# ConstantOfShape and Range report an invalid request at run time. Nothing can fail in the other programs.
CHECKED = {"minus-one-mask", "splat-min", "splat-int32", "range", "range-down"}


def cases():
    x = np.array([[1, -2, 3, -4]], np.float32)
    for name, (nodes, constants, shape) in SHAPES.items():
        for version in VERSIONS:
            dims = [max(a, b) for a, b in zip(shape, x.shape)]
            outputs, expected = [tensor("y", [None, None])], dict(y=np.broadcast_to(-x, dims).copy())
            if name == "wrapped-values":
                outputs.append(tensor("s2", [2], T.INT64))
                expected["s2"] = np.cumsum(np.array(constants["p"], np.int64))
            graph = model(nodes + [node("Expand", "x,s", "e"), node("Neg", "e", "y")], [tensor("x", [1, 4])], outputs,
                          const(**constants), version=version)
            yield f"{name}@{version}", graph, [(dict(x=x), expected, 0 if name in CHECKED else None)]


def selected():
    """The target comes from a mask that is an input. A selected -1 is not a valid extent, and the device reports it."""
    nodes = [node("Where", "m,a,p", "s"), node("Expand", "x,s", "e"), node("Neg", "e", "y")]
    graph = model(nodes, [tensor("x", [1, 4]), tensor("m", [2], T.BOOL)], [tensor("y", [None, None])],
                  const(a=[1, 1], p=[2, -1]), version=18)
    x = np.array([[1, -2, 3, -4]], np.float32)
    samples = [(dict(x=x, m=np.array(mask)), dict(y=np.repeat(-x, rows, axis=0)), code)
               for mask, rows, code in (((True, True), 1, 0), ((False, True), 2, 0),
                                        ((True, False), 1, 2), ((False, False), 2, 2))]
    yield "selected-target@18", graph, samples


if __name__ == "__main__":
    run(selected(), {"selected-target@18"}, codes={"success": 0, "invalid_shape": 2, "capacity_exceeded": 3},
        varying=lambda *_: {0: ([-1, 4], 8)})
    run(cases(), {f"{name}@{version}" for name in SHAPES for version in VERSIONS},
        codes={"success": 0, "invalid_shape": 2})
