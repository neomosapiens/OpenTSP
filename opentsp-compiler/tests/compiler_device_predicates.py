"""Static shape facts may flow through predicates without specializing runtime values."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for name in ("divide", "uneven", "less", "greater", "mod", "fmod", "live"):
        nodes, initial = [], []

        def node(op, *inputs, out, **attrs):
            nodes.append(h.make_node(op, list(inputs), [out], **attrs))
            return out

        def const(key, value):
            initial.append(nh.from_array(np.array(value, dtype=np.int64), name=key))
            return key

        inputs = [tensor("x", [2, 6]), tensor("src", [1, 1])]
        dims = node("Shape", "x", out="dims")
        if name in ("divide", "uneven"):
            left = node("Shape", "x", start=1, out="left")
            right = const("divisor", [2 if name == "divide" else 4])
            diff = node("Not", node("Equal", left, right, out="equal"), out="different")
            rem = node("Mod", left, right, out="remainder")
            exact = node("Equal", rem, const("zero", [0]), out="divisible")
            pred = node("And", diff, exact, out="pred")
            quotient = node("Div", left, right, out="quotient")
            count = node("Where", pred, quotient, const("unit", [1]), out="count")
            selected = node("Concat", count, dims, axis=0, out="requested")
            expected = (3 if name == "divide" else 1, 2, 6)
        elif name in ("less", "greater"):
            relation = "Less" if name == "less" else "Greater"
            first = node(relation, dims, const("cut", 4), out="first")
            second = node(relation + "OrEqual", dims, const("boundary", 2), out="second")
            pred = node("Or" if name == "less" else "Xor", first, second, out="pred")
            selected = node("Where", pred, dims, const("alternate", 3), out="requested")
            expected = (2, 3)
        elif name in ("mod", "fmod"):
            negative = node("Sub", const("one", 1), dims, out="negative")
            rem = node("Mod", negative, const("denominator", [3, -3]), fmod=int(name == "fmod"), out="rem")
            selected = node("Add", rem, const("base", 3), out="requested")
            expected = (5, 1) if name == "mod" else (2, 1)
        else:
            inputs.append(tensor("condition", [], T.BOOL))
            selected = node("Where", "condition", dims, const("other", [6, 2]), out="requested")
            expected = (2, 6)
        expanded = node("Expand", "src", selected, out="view" if name != "live" else "out")
        if name != "live":
            node("Transpose", expanded, out="out")
        outputs = [tensor("requested", [len(expected)], T.INT64),
                   tensor("out", expected if name == "live" else expected[::-1])]
        graph = model(nodes, inputs, outputs, initial)
        samples = []
        for value in (-2., 7.):
            feeds = dict(x=np.full((2, 6), -value, np.float32), src=np.array([[value]], np.float32))
            if name == "live":
                feeds["condition"] = np.array(value < 0, np.bool_)
            ref = dict(requested=np.array(expected, np.int64),
                       out=np.full(expected if name == "live" else expected[::-1], value, np.float32))
            samples.append((feeds, ref, (2 if value > 0 else 0) if name == "live" else None))
        yield name, graph, samples


if __name__ == "__main__":
    run(cases(), {"divide", "uneven", "less", "greater", "mod", "fmod", "live"},
        codes={"success": 0, "invalid_shape": 2})
