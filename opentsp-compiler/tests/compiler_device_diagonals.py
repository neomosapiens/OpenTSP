"""Keep a signed diagonal live on device, including large offsets and batched empty planes."""
import numpy as np
from onnx import helper as h

from compiler_device_exact import run
from compiler_upstream_execution import fingerprint, inventory


def cases():
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    for key, group, graph, (xs, ys) in entries:
        node = graph.graph.node[0]
        if group != "numeric" or node.op_type not in ("Trilu", "EyeLike"):
            continue
        feeds = {p.name: np.asarray(x) for p, x in zip(graph.graph.input, xs, strict=True)}
        name = graph.graph.output[0].name
        tests = [(feeds, {name: ys[0]}, None)]
        if node.op_type == "Trilu" and len(feeds) == 2:
            upper = next((h.get_attribute_value(a) for a in node.attribute if a.name == "upper"), 1)
            x = np.asarray(xs[0]) + np.int64(2**44)
            i, j = np.indices(x.shape[-2:])
            for k in (2**32-1, -2**32+1, 1, -2, 0):
                mask = j-i >= k if upper else j-i <= k
                tests.append((dict(zip(feeds, (x, np.full_like(xs[1], k)), strict=True)),
                              {name: np.where(mask, x, 0)}, None))
        yield key, graph, tests


if __name__ == "__main__":
    inputs = list(cases())
    assert len(inputs) == 63
    run(inputs, {r[0] for r in inputs})
