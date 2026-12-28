"""Replay the exact 2b TopK sources and exercise runtime K on the original images."""
from hashlib import sha256
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnx.reference import ReferenceEvaluator
from compiler_device_execution import run
from compiler_ranking_check import ARCHIVE


def case(name, x, k, axis, largest, fixed):
    shape = list(x.shape)
    shape[axis] = k if fixed else None
    ty = {"values": T.FLOAT, "indices": T.INT64}
    public = ["values"] if fixed else ["indices", "values"]
    attrs = {} if fixed else {"axis": axis, "largest": int(largest)}
    node = h.make_node("TopK", ["x", "k"], list(ty), **attrs)
    ports = [h.make_tensor_value_info("x", T.FLOAT, list(x.shape))]
    count = np.array([k], np.int64)
    feeds = {"x": x}
    if not fixed:
        ports.append(h.make_tensor_value_info("k", T.INT64, [1]))
        feeds.update(k=count)
    g = h.make_graph([node], "rank", ports, [h.make_tensor_value_info(n, ty[n], shape) for n in public],
                     [nh.from_array(count, "k")] if fixed else [])
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 18)])
    onnx.checker.check_model(model, full_check=True)
    if fixed:
        assert sha256(model.SerializeToString(deterministic=True)).hexdigest() == ARCHIVE[x.shape[-1], k][0]
    check(model, feeds, axis, largest, k)
    return name, model, feeds


def check(graph, feeds, axis, largest, k):
    x = feeds["x"]
    order = np.argsort(-x if largest else x, axis=axis, kind="stable")
    indices = np.take(order, np.arange(k), axis=axis).astype(np.int64)
    truth = dict(indices=indices, values=np.take_along_axis(x, indices, axis=axis))
    for name, arr in zip(graph.graph.output, ReferenceEvaluator(graph).run(None, feeds), strict=True):
        np.testing.assert_array_equal(arr.view(np.uint32) if arr.dtype == np.float32 else arr,
                                      truth[name.name].view(np.uint32) if arr.dtype == np.float32 else truth[name.name])


def cases():
    assert len(ARCHIVE) == 10
    for n, k in ARCHIVE:
        x = np.random.default_rng(n + k).integers(-4, 5, (1, n)).astype(np.float32)
        yield case(f"historical-{n}-{k}", x, k, -1, True, True)
    for axis in (0, 1, -1):
        x = np.random.default_rng(140 + axis).integers(-2, 3, (3, 5, 7)).astype(np.float32)
        for k in (1, x.shape[axis] - 1, x.shape[axis]):
            for largest in (True, False):
                yield case(f"live-{axis}-{k}-{largest}", x, k, axis, largest, False)


def varying(name, feeds):
    if "k" not in feeds:
        return {}
    shape = list(feeds["x"].shape)
    shape[int(name[5:].rsplit("-", 2)[0])] = -1
    return {i: (shape, feeds["x"].size) for i in (0, 1)}


def challenges(name, graph, feeds):
    x = feeds["x"]
    if "k" not in feeds:
        yield "different", {"x": np.flip(-x, axis=-1).copy()}, 0
        return
    key, _, order = name[5:].rsplit("-", 2)
    axis = int(key)
    n = x.shape[axis]
    for k in sorted({1, n // 2, n}):
        changed = {"x": np.flip(-x, axis=axis).copy(), "k": np.array([k], np.int64)}
        check(graph, changed, axis, order == "True", k)
        yield f"K={k}", changed, 0
    for k in (0, -1, n + 1, 2**32 + 1):
        yield f"invalid-K={k}", {"x": x, "k": np.array([k], np.int64)}, 2


if __name__ == "__main__":
    ids = {f"historical-{n}-{k}" for n in (16, 32, 64, 128, 256) for k in (2, n // 2)}
    ids |= {f"live-{axis}-{k}-{largest}" for axis, n in ((0, 3), (1, 5), (-1, 7))
            for k in (1, n - 1, n) for largest in (True, False)}
    run(cases(), ids, challenges, varying=varying, codes={"success": 0, "invalid_shape": 2})
