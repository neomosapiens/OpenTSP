"""Reuse one device image when scale, crop or requested shape changes."""
import numpy as np
from onnx import TensorProto as T, helper as h

from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def cases():
    for width in (0, 3):
        x = np.array([[-0., 5, 9, 12], [21, -2, 3, 4]], np.float32)
        graph = model([h.make_node("Resize", ["x", "", "scale"], ["out"], axes=[-1])],
                      [tensor("x", list(x.shape)), tensor("scale", [1])], [tensor("out", [2, width])], version=18)
        values = [0.125, 0.25, 0.5, 0.75, np.float32(5/6), 0.875, 0.999, 1., -1., np.inf, np.nan]
        cases = []
        for scale in np.array(values, np.float32):
            ok = np.isfinite(scale) and 0 <= scale and int(float(scale) * 4) == width
            index = np.zeros(width, np.int64)
            if ok:
                index = np.ceil((np.arange(width) + 0.5) / float(scale) - 1).astype(np.int64).clip(0, 3)
            cases.append((dict(x=x, scale=np.array([scale], np.float32)), dict(out=x[:, index]), 0 if ok else 2))
        yield f"factor-{width}", graph, cases

    graph = model([h.make_node("Resize", ["x", "", "", "sizes"], ["out"], keep_aspect_ratio_policy="not_larger")],
                  [tensor("x", [2, 4]), tensor("sizes", [2], T.INT64)], [tensor("out", [4, 8])], version=18)
    results = dict(out=x.repeat(2, 0).repeat(2, 1))
    good = [[4, 8], [8, 8], [4, 1 << 40]]
    bad = [[3, 8], [4, 6], [4 + (1 << 32), 8 + (1 << 32)], [4, -1]]
    yield "aspect", graph, [(dict(x=x, sizes=np.array(k, np.int64)), results, 0 if k in good else 2) for k in good + bad]

    x = np.arange(1, 11, dtype=np.float32).reshape(2, 5)
    graph = model([h.make_node("Resize", ["x", "region", "", "sizes"], ["out"], mode="linear",
                               axes=[1], coordinate_transformation_mode="tf_crop_and_resize", extrapolation_value=-8.)],
                  [tensor("x", [2, 5]), tensor("region", [2]), tensor("sizes", [1], T.INT64)],
                  [tensor("out", [2, 3])], version=18)
    samples = []
    for start, end, width in [(0, 1, 3), (1, 0, 3), (-.5, .5, 3), (.25, .75, 3), (0, 1, (1 << 32) + 3)]:
        p = np.linspace(start, end, 3) * 4
        y = np.array([np.interp(p, np.arange(5), row, left=-8., right=-8.) for row in x], np.float32)
        samples.append((dict(x=x, region=np.array([start, end], np.float32), sizes=np.array([width], np.int64)),
                        dict(out=y), 0 if width == 3 else 2))
    yield "crop", graph, samples


if __name__ == "__main__":
    run(cases(), {"factor-0", "factor-3", "aspect", "crop"}, codes={"success": 0, "invalid_shape": 2})
