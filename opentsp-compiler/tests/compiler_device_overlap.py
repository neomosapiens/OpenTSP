"""Stable selection with exact rational overlaps, changing thresholds and class quotas."""
from fractions import Fraction
from onnx import helper as h, TensorProto as T
import numpy as np
from compiler_device_exact import run
from compiler_onnx_import_check import model, tensor


def oracle(boxes, scores, limit, iou, floor):
    def rect(row):
        a, b, c, d = (Fraction(float(v)) for v in row)
        return min(a, c), min(b, d), max(a, c), max(b, d)

    def suppress(left, right):
        x, y, u, v = left
        X, Y, U, V = right
        overlap = max(0, min(u, U)-max(x, X)) * max(0, min(v, V)-max(y, Y))
        union = (u-x)*(v-y) + (U-X)*(V-Y) - overlap
        return overlap > Fraction(float(iou))*union

    out = []
    for category, values in enumerate(scores[0]):
        kept = []
        for i in sorted(range(len(values)), key=lambda i: -values[i]):
            if len(kept) >= int(limit) or floor is not None and values[i] <= floor:
                break
            box = rect(boxes[0, i])
            if not any(suppress(box, prev) for prev in kept):
                kept.append(box)
                out.append([0, category, i])
    return np.array(out, np.int64).reshape(-1, 3)


def cases():
    for minimum in (0, 1):
        tests = []
        for i, (scale, limit, boundary) in enumerate([
                (0, 5, 5/6), (0, 5, np.nextafter(np.float32(5/6), np.float32(1))),
                (0, 1, .5), (0, 0, 1.), (72, 2**32, .25), (-90, 3, .25), (3, 4, 0.)]):
            boxes = np.ldexp(np.array([[[0, 0, 1, 6], [1, 5, 0, 0], [0, 3, 1, 6],
                                        [1, 1, 1, 1], [0, 0, 1, 6]]], np.float32), scale)
            scores = np.array([[[1., 1., .8, .5, 1.], [-.5, .75, .5, 1., .9]]], np.float32)
            if i % 2:
                scores = scores[:, :, ::-1].copy()
            feeds = dict(boxes=boxes, scores=scores, limit=np.array([limit], np.int64),
                         iou=np.array([boundary], np.float32))
            if minimum:
                feeds.update(floor=np.array([.5], np.float32))
            expected = oracle(boxes, scores, limit, feeds["iou"][0], .5 if minimum else None)
            tests.append((feeds, dict(y=expected), None))
        graph = model([h.make_node("NonMaxSuppression", list(feeds), ["y"])],
                      [tensor(k, v.shape, h.np_dtype_to_tensor_dtype(v.dtype)) for k, v in feeds.items()],
                      [tensor("y", [None, 3], T.INT64)], version=21)
        yield str(minimum), graph, tests


if __name__ == "__main__":
    run(cases(), {"0", "1"}, varying=lambda name, _: {0: ([-1, 3], 30)})
