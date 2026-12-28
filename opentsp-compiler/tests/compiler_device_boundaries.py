"""Reindex defaults, optional holes, border conditions and empty result partitions."""
import numpy as np
from onnx import helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator
from copy import deepcopy
from unittest.mock import patch

from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor


def cases():
    x = (np.arange(24, dtype=np.float32) - 5).reshape(2, 3, 4)
    arg = tensor("x", x.shape)
    for mode in ("constant", "edge", "reflect", "wrap"):
        pad = h.make_node("Pad", ["x", "p", "", "axes"], ["y"], mode=mode)
        init = [nh.from_array(np.array(v, np.int64), n) for n, v in (("p", [2, 1, 0, -1]), ("axes", [-1, 1]))]
        yield "pad-" + mode, model([pad], [arg], [tensor("y", [2, 3, 6])], init), {"x": x}
    for coord, mode in (("align_corners", "ceil"), ("asymmetric", "floor"),
                        ("half_pixel", "round_prefer_ceil"), ("pytorch_half_pixel", "round_prefer_floor")):
        op = h.make_node("Resize", ["x", "", "", "sizes"], ["y"], coordinate_transformation_mode=coord,
                         nearest_mode=mode, axes=[1, -1])
        init = [nh.from_array(np.asarray([1, 7], np.int64), "sizes")]
        yield "resize-" + coord, model([op], [arg], [tensor("y", [2, 1, 7])], init), {"x": x}
    split = h.make_node("Split", ["x", "sizes"], ["a", "b", "c"], axis=-2)
    init = [nh.from_array(np.array([2, 0, 1], np.int64), "sizes")]
    reverse = h.make_node("Transpose", ["x"], ["out"])
    outs = [tensor("b", [2, 0, 4]), tensor("c", [2, 1, 4]), tensor("out", [4, 3, 2]), tensor("a", [2, 2, 4])]
    yield "empty-split", model([split, reverse], [arg], outs, init), {"x": x}
    sl = h.make_node("Slice", ["x", "starts", "ends", "", "strides"], ["y"])
    init = [nh.from_array(np.array(v, np.int32), n) for n, v in (
        ("starts", [0, -1, 2**31-1]), ("ends", [2**31-1, -(2**31), -(2**31)]), ("strides", [1, -1, -2]))]
    yield "saturating-slice", model([sl], [arg], [tensor("y", [2, 3, 2])], init), {"x": x}


class BoundaryOracle(ReferenceEvaluator):
    def __init__(self, graph):
        self.node = graph.graph.node[0]
        # Resolve the equivalent positive axes for the oracle only.
        # Its transpose helper otherwise counts the last axis twice.
        if self.node.op_type == "Resize":
            graph = deepcopy(graph)
            axes = next(a for a in graph.graph.node[0].attribute if a.name == "axes")
            axes.ints[:] = [axis % 3 for axis in axes.ints]
        super().__init__(graph)

    def run(self, output_names, feeds):
        # The ONNX evaluator forwards negative pads to NumPy, which
        # rejects them. Crop, then pad the remaining two axes explicitly.
        if self.node.op_type == "Pad":
            mode = h.get_attribute_value(self.node.attribute[0]).decode()
            return [np.pad(feeds["x"][:, :2], ((0, 0), (1, 0), (2, 0)), mode)]
        return super().run(output_names, feeds)


if __name__ == "__main__":
    with patch("compiler_device_execution.ReferenceEvaluator", BoundaryOracle):
        run(cases(), {"pad-constant", "pad-edge", "pad-reflect", "pad-wrap", "empty-split", "saturating-slice",
                  "resize-align_corners", "resize-asymmetric", "resize-half_pixel", "resize-pytorch_half_pixel"})
