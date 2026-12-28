"""A shape computed by ordinary operators must remain usable at every consumer."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    def const(name, value):
        return nh.from_array(np.array(value, dtype=np.int64), name=name)
    inputs = [tensor("x", [2, 6, 4])]
    for name in ("quotient", "product", "sum", "difference", "view", "narrow", "ranges", "expand", "bounds"):
        nodes = [h.make_node("Shape", ["x"], ["dims"])]
        initial = [const("start", [1]), const("stop", [3]), const("two", [2])]
        if name in {"quotient", "product", "sum", "difference"}:
            op, rhs = {
                "quotient": ("Div", [1, 2, 1]),
                "product": ("Mul", [1, 2, 1]),
                "sum": ("Add", [0, -3, 4]),
                "difference": ("Sub", [0, 3, -4]),
            }[name]
            initial.append(const("r", rhs))
            nodes.append(h.make_node(op, ["dims", "r"], ["a"]))
            dims = {"quotient": [2, 3, 4], "product": [2, 12, 4],
                    "sum": [2, 3, 8], "difference": [2, 3, 8]}[name]
        elif name == "narrow":
            nodes += [h.make_node("Cast", ["dims"], ["z"], to=T.INT32),
                      h.make_node("Cast", ["z"], ["a"], to=T.INT64)]
            dims = [2, 6, 4]
        else:
            nodes.append(h.make_node("Slice", ["dims", "start", "stop"], ["a"]))
            dims = [6, 4]
        nodes += [h.make_node("ConstantOfShape", ["a"], ["buffer"]),
                  h.make_node("Transpose", ["buffer"], ["out"])]
        outputs = [tensor("a", [len(dims)], T.INT64), tensor("out", dims[::-1])]
        if name == "view":
            nodes += [h.make_node("Concat", ["a", "two"], ["request"], axis=0),
                      h.make_node("Reshape", ["x", "request"], ["v"]),
                      h.make_node("Transpose", ["v"], ["transposed"])]
            outputs.append(tensor("transposed", [2, 4, 6]))
        if name == "ranges":
            nodes += [h.make_node("Slice", ["dims", "start", "two"], ["len"]),
                      h.make_node("Sub", ["len", "two"], ["step"]),
                      h.make_node("Slice", ["x", "start", "len", "start", "step"], ["y"])]
            outputs.append(tensor("y", [2, 2, 4]))
        if name == "bounds":
            initial.append(const("reverse", [-1]))
            nodes += [h.make_node("Slice", ["dims", "two", "start", "", "reverse"], ["endpoint"]),
                      h.make_node("Slice", ["x", "start", "endpoint", "start"], ["y"])]
            outputs.append(tensor("y", [2, 3, 4]))
        if name == "expand":
            nodes += [h.make_node("Shape", ["buffer"], ["request"]),
                      h.make_node("Expand", ["one", "request"], ["expanded"])]
            initial.append(nh.from_array(np.array([1., -2., 3., 4.], np.float32), name="one"))
            outputs.append(tensor("expanded", [6, 4]))
        graph = model(nodes, inputs, outputs, [k for k in initial if any(k.name in n.input for n in nodes)])
        examples = []
        for offset in (-17, 33):
            x = np.arange(offset, offset + 48).astype(np.float32).reshape(2, 6, 4)
            expected = dict(a=np.array(dims, dtype=np.int64), out=np.zeros(dims, np.float32).T.copy())
            if name == "view":
                expected.update(transposed=x.reshape(6, 4, 2).T.copy())
            if name == "ranges":
                expected.update(y=x[:, 1:6:4].copy())
            if name == "bounds":
                expected.update(y=x[:, 1:4].copy())
            if name == "expand":
                expected.update(expanded=np.tile([1., -2., 3., 4.], (6, 1)).astype(np.float32))
            examples.append(({"x": x}, expected, 0))
        yield name, graph, examples


if __name__ == "__main__":
    run(cases(), {"quotient", "product", "sum", "difference", "view", "narrow", "ranges", "expand", "bounds"},
        codes={"success": 0, "invalid_shape": 2})
