"""Dynamic intermediate tensors, precision decisions and non-leading dot axes."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from onnx import TensorProto as T, helper as h
import torch

from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor
from compiler_onnx_import_check import model, tensor as port
from compiler_shape_dialects import HLO, project


BATCH = """module {
  func.func @main(%x: tensor<?x?x?xf32>, %y: tensor<?x?x?xf32>) -> tensor<?x?x?xf32> {
    %out = stablehlo.dot_general %x, %y, batching_dims = [1] x [0], contracting_dims = [0] x [2]
      : (tensor<?x?x?xf32>, tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    return %out : tensor<?x?x?xf32>
  }
}"""


def observe(name, artifact, feeds, steps, results, decision=()):
    text, code = artifact
    marked = set(map(int, re.findall(r"sensitive = true, value = (\d+) : i64", text)))
    p = invoke(args, code, feeds)
    expected = dict(trace=[[tensor(x)] for x in steps], outputs=[tensor(v) for v in results])
    actual = {}
    if not p.returncode:
        data = json.loads(p.stdout)
        actual = dict(trace=[r["results"] for r in data["trace"]], outputs=data["outputs"])
    rows.append(dict(id=name, **evidence(p, code, feeds), expected=digest(expected),
                     actual=digest(actual), missing=sorted(set(decision) - marked), error=p.stderr.decode()[:220],
                     matched=actual == expected and not set(decision) - marked))


def data(*dims):
    return (np.arange(np.prod(dims), dtype=np.float32).reshape(dims) % 7 - 3) / 4


def main():
    blob, eager = project()
    a, b = binary(args, HLO.encode(), "stablehlo"), binary(args, blob, "export")
    for m, k, n in ((0, 3, 2), (2, 0, 3), (2, 3, 4), (4, 3, 7), (10, 3, 5), (13, 3, 2)):
        x, w = data(m, k), data(k, n)
        mat = x @ w
        t = mat.T
        c = np.concatenate((t, t), axis=1)
        steps = [mat, t, c, -c, c > -c]
        observe(f"hlo-{m}-{k}-{n}", a, [x, w], steps, steps[-2:], range(7))
        if m >= 2 and k:
            outputs = [y.numpy() for y in eager(torch.from_numpy(x), torch.from_numpy(w))]
            for i, value in enumerate([*steps[-2:], c.reshape(-1)]):
                assert tensor(outputs[i]) == tensor(value)
            observe(f"torch-{m}-{n}", b, [x, w], [*steps, c.reshape(-1)], outputs, range(7))
    batch = binary(args, BATCH.encode(), "stablehlo")
    for i, (g, m, k, n) in enumerate(((0, 2, 3, 4), (2, 3, 5, 4), (1, 7, 2, 9), (3, 1, 0, 4))):
        x, w = data(k, g, m), data(g, n, k)
        out = np.einsum("kgm,gnk->gmn", x, w)
        observe(f"batch-{i}", batch, [x, w], [out], [out])
    source = model([h.make_node("Mul", ["x", "y"], ["a"]), h.make_node("Cast", ["a"], ["code"], to=T.INT32)],
                   [port("x", [2]), port("y", [2])], [port("code", [2], T.INT32)])
    graph = binary(args, source.SerializeToString())
    for i, n in enumerate((-1., 1.)):
        x = np.array([n, np.nextafter(np.float32(n), np.float32(0))], np.float32)
        y = np.ones(2, np.float32)
        observe(f"boundary-{i}", graph, [x, y], [x*y, (x*y).astype(np.int32)], [x.astype(np.int32)], range(4))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 16:
        raise AssertionError(f"{len(bad)} wrong dynamic values or missing exact decision dependencies: {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    main()
