"""Exercise both directions of SRAM pressure with independent input and output counts."""
import numpy as np
from onnx import helper as h, numpy_helper
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    # 2,837 four-plane vectors on mini exceed even the sum of bank
    # zero across all 22 quads. Keep every argument live to the return.
    n = 45392
    graph = model([h.make_node("Slice", ["x", "a", "b"], ["slice"]),
                   h.make_node("Neg", ["slice"], ["last"]),
                   h.make_node("Identity", ["x"], ["copy"])],
                  [tensor("x", [n])], [tensor("last", [31]), tensor("copy", [n])],
                  [numpy_helper.from_array(np.array([k], np.int64), name)
                   for k, name in [(n-31, "a"), (n, "b")]])
    values = [(np.arange(n, dtype=np.float32) + i) * (-1 if i else 1) for i in (0, 1000)]
    yield "inputs", graph, [(dict(x=x), dict(last=-x[-31:], copy=x), None) for x in values]

    # 2,126 independent results cannot fit below the text reservation
    # in bank one. A later image must reuse dead input addresses safely.
    n = 34001
    graph = model([h.make_node("Neg", ["x"], ["neg"])], [tensor("x", [n])], [tensor("neg", [n])])
    values = [np.arange(n, dtype=np.float32) - i for i in (12, 34100)]
    yield "outputs", graph, [(dict(x=x), dict(neg=-x), None) for x in values]


if __name__ == "__main__":
    run(cases(), {"inputs", "outputs"})
