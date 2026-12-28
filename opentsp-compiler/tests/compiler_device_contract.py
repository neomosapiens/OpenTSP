"""Device products with empty contraction, batch broadcasts and diagonal constraints."""
import numpy as np
from onnx import helper as h, defs, checker
import subprocess
import sys
from compiler_device_execution import run
from compiler_onnx_import_check import model, tensor
from onnx_contract_cases import corpus
from onnx_breadth_cases import models


def cases():
    for row in corpus():
        if row.op in ("MatMul", "Gemm"):
            yield row.identity, row.model, row.feeds
    for name, graph, feeds, _ in models():
        if name == "Einsum":
            yield name, graph, feeds
    for i, (a, b) in enumerate([((5,), (5,)), ((4,), (2, 4, 3)), ((3, 2, 6), (6,)),
                                ((2, 1, 3, 4), (3, 4, 2)), ((2, 0), (0, 3))]):
        feeds = {"a": (np.arange(np.prod(a)).reshape(a) % 13 - 8).astype(np.float32),
                 "b": (np.arange(np.prod(b)).reshape(b) % 7 + 3).astype(np.float32)}
        result = np.matmul(feeds["a"], feeds["b"])
        graph = model([h.make_node("MatMul", ["a", "b"], ["p"]), h.make_node("Sub", ["p", "p"], ["zero"])],
                      [tensor("a", a), tensor("b", b)], [tensor(k, result.shape) for k in ("zero", "p")])
        yield f"multiply-{i}", graph, feeds
    for i, (equation, shapes) in enumerate([("ii->i", [(5, 5)]), ("ii->", [(3, 3)]),
            ("...ji,...jk->...ik", [(2, 3, 2), (1, 3, 4)]), ("ba,c,ad->bcd", [(2, 3), (2,), (3, 4)]),
            ("ij,jk", [(4, 5), (5, 2)]), ("...ji,jk->...ik", [(2, 3, 2), (3, 4)])]):
        feeds = {f"x{k}": (np.arange(np.prod(s)).reshape(s) % 5 - 2).astype(np.float32) for k, s in enumerate(shapes)}
        result = np.einsum(equation, *feeds.values())
        node = h.make_node("Einsum", list(feeds), ["out"], equation=equation)
        yield f"contract-{i}", model([node], [tensor(k, v.shape) for k,v in feeds.items()],
                                    [tensor("out", result.shape)]), feeds
    x = np.arange(24, dtype=np.float32).reshape(4, 6)
    feeds = {"x": x, "b": np.flip(x[:, :3], 1).copy(), "c": np.array([-3., 5., 7.], np.float32)}
    graph = model([h.make_node("Transpose", ["b"], ["y"]), h.make_node("Gemm", ["x", "y", "c"], ["out"],
                   transA=1, transB=1, alpha=-.25, beta=2.)],
                  [tensor(k, v.shape) for k, v in feeds.items()], [tensor("out", [6, 3]), tensor("y", [3, 4])])
    yield "transposed", graph, feeds


if __name__ == "__main__":
    # NumPy accepts differing ellipsis ranks. The pinned ONNX definition
    # explicitly requires the same count at every occurrence.
    assert "every occurrence of ellipsis" in defs.get_schema("Einsum", 21).doc
    bad = model([h.make_node("Einsum", ["x", "y"], ["z"], equation="...ji,...jk->...ik")],
                [tensor("x", [2, 3, 2]), tensor("y", [3, 4])], [tensor("z", [2, 2, 4])])
    rejected = subprocess.run([sys.argv[sys.argv.index("--driver") + 1], "--format=onnx"],
                              input=bad.SerializeToString(), capture_output=True)
    assert rejected.returncode == 1 and b"Ellipsis for input" in rejected.stderr
    ids = {"MatMul/float32", "MatMul/int32", "MatMul/float16", "Gemm/float32", "Gemm/float16",
           "Einsum", "transposed"}
    rows = list(cases())
    for _, graph, _ in rows:
        checker.check_model(graph, full_check=True)
    run(rows, ids | {f"{key}-{i}" for key in ("multiply", "contract") for i in range(5)} | {"contract-5"})
