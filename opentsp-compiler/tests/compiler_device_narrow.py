"""Typed and raw constants, explicit integer modular arithmetic and unsigned comparisons."""
import numpy as np
from onnx import helper as h, TensorProto as T, numpy_helper as nh
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    for dt in (np.uint64, np.uint32, np.uint16, np.int16, np.uint8, np.int8):
        info = np.iinfo(dt)
        x = np.asarray([info.max, 2, 5, info.min, info.min + 1, info.max//2, 0], dt)
        y = np.asarray([2, info.max, 1, info.max, 1, 3, info.max], dt)
        ty = h.np_dtype_to_tensor_dtype(x.dtype)
        for storage in ("typed", "raw"):
            initial = h.make_tensor("y", ty, y.shape, y.tolist()) if storage == "typed" else nh.from_array(y, "y")
            nodes = [h.make_node("Add", ["x", "y"], ["s"]), h.make_node("Mul", ["x", "y"], ["p"]),
                     h.make_node("Sub", ["s", "y"], ["back"]), h.make_node("Less", ["p", "y"], ["cmp"]),
                     h.make_node("Where", ["cmp", "p", "back"], ["pick"])]
            outputs = [tensor(k, x.shape, ty) for k in ("p", "s", "pick", "back", "y")]
            outputs.append(tensor("cmp", x.shape, T.BOOL))
            yield f"{storage}-{dt.__name__}", model(nodes, [tensor("x", x.shape, ty)], outputs, [initial]), {"x": x}


if __name__ == "__main__":
    run(cases(), {f"{storage}-{dt}" for storage in ("raw", "typed")
                  for dt in ("int8", "int16", "uint8", "uint16", "uint32", "uint64")})
