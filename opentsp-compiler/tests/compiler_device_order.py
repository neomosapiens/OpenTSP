"""Ordered comparison truth tables, Boolean consumers and actual selected bytes."""
import numpy as np
from onnx import helper as h, TensorProto as T

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor
from onnx_contract_cases import corpus

LEGACY = ("Equal", "Greater", "Less", "LessOrEqual", "GreaterOrEqual", "Min", "Max", "Relu", "Sum", "Where")


def cases():
    for row in corpus():
        if row.op in LEGACY:
            yield row.identity, row.model, row.feeds
    for ty, dt in ((T.INT64, np.int64), (T.INT32, np.int32), (T.FLOAT, np.float32), (T.FLOAT16, np.float16)):
        if np.issubdtype(dt, np.integer):
            spec = np.iinfo(dt)
            vals = [spec.min, spec.max, 0, -1, 1, spec.max // 2, spec.min // 2 + 1]
        else:
            vals = [0., -0., -np.inf, np.inf, np.nan, 1., -0.5, np.finfo(dt).smallest_subnormal]
        n = len(vals)
        inputs = [tensor("x", [n, 1], ty), tensor("y", [1, n], ty)]
        pairs = [("Equal", "eq"), ("LessOrEqual", "le"), ("GreaterOrEqual", "ge"), ("Greater", "gt"), ("Less", "lt")]
        nodes = [h.make_node(op, ["x", "y"], [name]) for op, name in pairs]
        nodes += [h.make_node("Or", ["lt", "ge"], ["ordered"]), h.make_node("Not", ["ordered"], ["nan"]),
                  h.make_node("And", ["le", "ge"], ["same"]), h.make_node("Xor", ["same", "le"], ["different"]),
                  h.make_node("Where", ["different", "x", "y"], ["select"])]
        outputs = [tensor(k, [n, n], T.BOOL) for k in ("ordered", "eq", "nan", "ge", "same", "lt", "le", "gt", "different")]
        outputs.append(tensor("select", [n, n], ty))
        a = np.asarray(vals, dt)
        yield "truth/" + dt.__name__, model(nodes, inputs, outputs), {"x": a[:, None], "y": a[None, :]}


if __name__ == "__main__":
    ids = {f"{op}/{ty}" for ty in ("float16", "float32", "int32") for op in LEGACY}
    run(cases(), ids | {"truth/" + ty for ty in ("float16", "float32", "int32", "int64")})
