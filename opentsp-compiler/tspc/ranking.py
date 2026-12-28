"""Vector bitonic network for a last-axis selection that fits a physical vector."""

import math

import numpy as np

from .packing import pack


def eligible(builder, node):
    if (
        node.kind != "TopK"
        or builder.index != len(builder.p.nodes) - 1
        or len(set(builder.plan.owners)) > 1
        or not set(t.name for t in builder.p.outputs) <= set(node.results)
    ):
        return False
    x = builder.table[node.operands[0]]
    k = builder.table[node.results[0]].shape[-1]
    n = x.shape[-1]
    return (
        x.dtype == "float32"
        and dict(node.attrs).get("axis", -1) in (-1, len(x.shape) - 1)
        and 8 <= n
        and 1 << (n - 1).bit_length() <= builder.width
        and k >= 4
        and all(
            op.kind in ("Add", "Sub", "Mul", "Abs", "Neg", "Relu", "Identity", "TopK")
            for op in builder.p.nodes
        )
    )


def network(builder, node):
    from .vector_ir import Wire

    inputs = builder.load(node.operands[0])
    n = inputs.shape[-1]
    k = int(builder.fixed(node, 1)[0])
    if not 0 < k <= n:
        builder.reject("selection bounds")
    origin, rank = builder.index, builder.owner
    values, lengths = pack(builder, [list(row) for row in inputs.reshape(-1, n)])
    if any(row != [n] for row in lengths):
        builder.reject("selection requires uniform lanes")
    builder.owner = rank
    builder.index = origin
    width = builder.width
    size = 1 << (n - 1).bit_length()
    largest = dict(node.attrs).get("largest", 1)
    b, s = builder.binary, builder.select

    def literal(data):
        return builder.constant(np.broadcast_to(data, (width,)), "f32")

    def permute(x, order):
        arg = Wire(x.name + " " + str(order), x.dtype)
        return builder.emit("tsp_tile.permute", [arg], x.dtype, builder.ty(x.dtype))

    one, zero = literal(1), literal(0)
    positions = literal(np.arange(width))
    results = {k: [] for k in node.results}
    for row in values:
        ids = positions
        row = s(b("lt", ids, literal(n)), row, literal(-math.inf if largest else math.inf))
        span = 2
        while span <= size:
            gap = span // 2
            while gap:
                order = [(i ^ gap) if i < size else i for i in range(width)]
                prefer = literal([float(bool(i & span) == bool(i & gap)) for i in range(width)])
                other = permute(row, order)
                index = permute(ids, order)
                better = b("gt" if largest else "lt", row, other)
                earlier = b("lt", ids, index)
                # Both halves of each comparator must agree on ties.
                win = s(b("eq", row, other), s(earlier, one, zero), s(better, one, zero))
                keep = b("eq", win, prefer)
                row, ids = s(keep, row, other), s(keep, ids, index)
                gap //= 2
            span *= 2
        results[node.results[0]].append(row)
        results[node.results[1]].append(
            builder.emit(
                "tsp_tile.convert", [ids], "i32", builder.ty("f32") + " -> " + builder.ty("i32")
            )
        )
    outputs = builder.p.outputs
    return [w for t in outputs for w in results[t.name]], dict(
        ports=builder.ports,
        counts=[len(values)] * len(outputs),
        lengths=[[k] * len(values) for _ in outputs],
        packed=True,
        origins=builder.origins,
        width=width,
        selection_bound=n,
    )
