"""Check arbitrary projections including repeats and reads across physical windows."""
import numpy as np
from onnx import helper

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dtype in (np.float32, np.float16, np.int32):
        ty = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
        for xshape, yshape in (([2, 1, 3], [1, 5, 1]), ([2, 1, 17], [2, 2, 1]), ([2, 161], [161])):
            shape = list(np.broadcast_shapes(xshape, yshape))
            inputs = [tensor("x", xshape, ty), tensor("y", yshape, ty), tensor("bias", [], ty)]
            nodes = [helper.make_node("Sub", ["x", "y"], ["delta"]),
                     helper.make_node("Sum", ["bias", "delta", "x", "delta"], ["mixed"]),
                     helper.make_node("Mul", ["mixed", "y"], ["out"])]
            outputs = [tensor(name, shape, ty) for name in ("out", "delta", "mixed")]
            feeds = {"x": (np.arange(np.prod(xshape)) % 31 - 13).astype(dtype).reshape(xshape),
                     "y": (np.arange(np.prod(yshape)) % 9 - 2).astype(dtype).reshape(yshape),
                     "bias": np.asarray(5, dtype=dtype)}
            yield f"broadcast/{dtype.__name__}/{np.prod(shape)}", model(nodes, inputs, outputs), feeds


if __name__ == "__main__":
    run(cases(), {f"broadcast/{ty}/{n}" for ty in ("float32", "float16", "int32") for n in (30, 68, 322)})
