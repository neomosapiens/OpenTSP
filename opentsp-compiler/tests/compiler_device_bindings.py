"""Check all frozen ternary bindings, constant payloads and complete integer words."""
from itertools import product

import numpy as np
from onnx import TensorProto as T, helper, numpy_helper

from compiler_device_execution import run
from compiler_mapped_execution import cases as historical
from compiler_onnx_import_check import model, tensor


def cases():
    for name, graph, feeds, _ in historical():
        if name != "helper":
            yield name, graph, feeds

    for dtype, ty in ((np.int32, T.INT32), (np.int64, T.INT64)):
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        data = [low, low + 1, high, high - 1, -1, 0, 1, 65535, 65536, 65537, -12345, -1073741824]
        if dtype == np.int64:
            data.extend([2**32 + 1, 2**32 - 1, -(2**40), 2**54 + 17, 2**62 - 19, -(2**48) - 1])
        x = np.array(data, dtype)
        y = np.roll(x, 5)
        for source in ("input", "raw", "fields"):
            dims = list(x.shape)
            inputs, constants = [tensor("x", dims, ty)], []
            feeds = {"x": x}
            if source == "input":
                inputs.append(tensor("y", dims, ty))
                feeds["y"] = y
            elif source == "raw":
                constants.append(numpy_helper.from_array(y, "y"))
            else:
                constants.append(helper.make_tensor("y", ty, dims, y.tolist()))
            nodes = [helper.make_node(op, ["x", "y"], [op]) for op in ("Add", "Sub", "Mul", "Less")]
            nodes += [helper.make_node("Where", ["Less", "Sub", "Mul"], ["picked"]),
                      helper.make_node("Neg", ["x"], ["negative"]),
                      helper.make_node("Abs", ["x"], ["absolute"])]
            outputs = [tensor(n.output[0], dims, T.BOOL if n.op_type == "Less" else ty) for n in nodes]
            yield f"words/{dtype.__name__}/{source}", model(nodes, inputs, outputs, constants), feeds


if __name__ == "__main__":
    ids = {f"{v}/{ty}/{mask:03b}" for v, ty, mask in product(
        (18, 21), ("float16", "float32", "int32", "int64"), range(8))}
    ids.update(f"words/{ty}/{src}" for ty in ("int32", "int64") for src in ("input", "raw", "fields"))
    run(cases(), ids)
