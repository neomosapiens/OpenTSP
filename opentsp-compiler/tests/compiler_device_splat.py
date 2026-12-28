"""Check the shape, zero-padded payload, volume, error precedence and capacity on one image."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for name, ty, value in (("default", T.FLOAT, None), ("negative", T.INT32, np.int32(-37)),
                            ("wide", T.INT64, np.int64(2**55-1)), ("signed-zero", T.DOUBLE, np.float64(-0.))):
        kwargs = {} if value is None else {"value": nh.from_array(np.asarray([value]))}
        graph = model([h.make_node("ConstantOfShape", ["shape"], ["values"], **kwargs),
                       h.make_node("Size", ["values"], ["count"]),
                       h.make_node("Shape", ["values"], ["dims"])], [tensor("shape", [3], T.INT64)],
                      [tensor("values", [None]*3, ty), tensor("count", [], T.INT64), tensor("dims", [3], T.INT64)])
        yield name, graph, {"shape": np.array([2, 3, 4], np.int64)}


def challenges(name, graph, feeds):
    for request, status in (((1, 1, 1), 0), ((2, 0, 7), 0), ((2**32+1, 0, 2), 0), ((1, 5, 3), 0),
                            ((1, 1, 24), 0), ((25, 1, 1), 3), ((2**32, 2**32, 1), 3),
                            ((2**62, 4, 3), 3), ((2**32+1, 1, 1), 3), ((1, -1, 0), 2),
                            ((2**62, 1, -1), 2), ((-2**63, 1, 2), 2)):
        yield str(request), {"shape": np.asarray(request, np.int64)}, status


if __name__ == "__main__":
    run(cases(), {"default", "negative", "wide", "signed-zero"}, challenges,
        codes={"success": 0, "invalid_shape": 2, "capacity_exceeded": 3},
        varying=lambda *_: {0: ([-1]*3, 24)}, sequence_capacity=lambda _: 24)
