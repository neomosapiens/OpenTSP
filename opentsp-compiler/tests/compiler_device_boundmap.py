"""Invocation shape binding must also govern internal operand projections."""
import numpy as np
from onnx import helper as h
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    calls = [h.make_node("Add", ["x", "y"], ["sum"]), h.make_node("Sub", ["x", "sum"], ["diff"])]
    for n, m in ((3, 7), (7, 3), (1, 19), (4, 0)):
        x = np.arange(n, dtype=np.float32)[:, None]
        y = np.arange(m, dtype=np.float32)[None, :] - 1
        args = [tensor("x", ["N", 1]), tensor("y", [1, "M"])]
        outs = [tensor(name, ["N", "M"]) for name in ("diff", "sum")]
        yield f"outer-{n}-{m}", model(calls, args, outs), dict(x=x, y=y)
        args = [tensor(k, [None, None]) for k in ("x", "y")]
        yield f"anon-{n}-{m}", model(calls, args, outs), dict(x=x, y=y)


if __name__ == "__main__":
    ids = {f"{kind}-{n}-{m}" for n, m in ((3, 7), (7, 3), (1, 19), (4, 0)) for kind in ("outer", "anon")}
    run(cases(), ids, bind=True)
