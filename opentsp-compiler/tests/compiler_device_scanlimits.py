"""Infer a loop bound from scan users and test both sides of the declared count."""
from onnx import helper as h, TensorProto as T
import numpy as np
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for fixed in (0, 3):
        for via_map in (False, True):
            body = h.make_graph([
                h.make_node("Add", ["carry", "step"], ["v"]),
                h.make_node("Sub", ["v", "step"], ["prior"]),
                h.make_node("Less", ["i", "stop"], ["next"])], "accumulate",
                [tensor("i", [], T.INT64), tensor("running", [], T.BOOL), tensor("carry", None)],
                [tensor("next", [], T.BOOL), tensor("v", None), tensor("prior", None)])
            nodes = [h.make_node("Loop", ["n", "enter", "x"], ["final", "history"], body=body)]
            if via_map:
                nodes.append(h.make_node("Neg", ["history"], ["negative"]))
            graph = model(nodes, [tensor("n", [], T.INT64), tensor("enter", [], T.BOOL),
                                  tensor("x", [2]), tensor("step", []), tensor("stop", [], T.INT64)],
                          [tensor("negative" if via_map else "history", [fixed, 2]), tensor("final", [2])],
                          version=21)
            tests = []
            for n, enter, stop in ((0, True, 9), (3, True, 9), (7, True, 2), (2**32+3, True, 5),
                                   (5, False, 1), (3, True, 0), (3, True, 1)):
                count = min(n, stop + 1) if enter else 0
                x = np.array([1., -9.], np.float32)
                feeds = dict(n=np.array(n, np.int64), enter=np.array(enter), x=x,
                             step=np.array(2., np.float32), stop=np.array(stop, np.int64))
                y = x + 2*np.arange(fixed, dtype=np.float32)[:, None]
                expect = {"negative": -y} if via_map else {"history": y}
                expect["final"] = x + 2*fixed
                tests.append((feeds, expect, 0 if count == fixed else 2 if count < fixed else 3))
            yield f"{fixed}-{int(via_map)}", graph, tests


if __name__ == "__main__":
    run(cases(), {"0-0", "0-1", "3-0", "3-1"},
        codes={"success": 0, "invalid_shape": 2, "capacity_exceeded": 3})
