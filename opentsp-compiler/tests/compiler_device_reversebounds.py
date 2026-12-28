"""A downstream shape constrains a producer without fixing a broadcast choice."""
import numpy as np
from onnx import helper as h, numpy_helper as nh
from compiler_onnx_import_check import model, tensor
from compiler_device_exact import run


def cases():
    for mode, n in (("repeat", 6), ("broadcast", 5), ("zero", 0), ("fill", 4)):
        scalars = [nh.from_array(np.array(x, np.float32), name=k) for x, k in ((0, "zero"), (1, "step"))]
        nodes = [h.make_node("Range", ["zero", "n", "step"], ["r"])]
        if mode == "fill":
            nodes = [h.make_node("ConstantOfShape", ["n"], ["r"])]
        nodes += [h.make_node("Neg", ["r"], ["t"]), h.make_node("Identity", ["t"], ["u"])]
        plus = "r" if mode == "repeat" else "offset"
        nodes.append(h.make_node("Sub", [plus, "u"], ["y"]))
        samples = []
        for size in (1, n, 2, 0, n+1, n):
            x = np.arange(size, dtype=np.float32)
            if mode == "fill":
                x = np.zeros(size, np.float32)
                inputs = dict(n=np.array([size], np.int64))
            else:
                inputs = dict(n=np.array(size, np.float32))
            if mode == "repeat":
                y = x+x if size == n else np.empty(n, np.float32)
                success = size == n
            else:
                inputs["offset"] = np.arange(n, dtype=np.float32)+1
                success = size in (1, n)
                y = inputs["offset"] + x if success else np.empty(n, np.float32)
            samples.append((inputs, dict(y=y), 0 if success else 2))
        graph = model(nodes, [tensor(k, v.shape, h.np_dtype_to_tensor_dtype(v.dtype)) for k,v in inputs.items()],
                      [tensor("y", [n])], [] if mode == "fill" else scalars, version=21)
        yield mode, graph, samples


if __name__ == "__main__":
    run(cases(), {"repeat", "broadcast", "zero", "fill"},
        codes={"success": 0, "invalid_shape": 2, "capacity_exceeded": 3})
