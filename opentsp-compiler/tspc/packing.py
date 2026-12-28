"""Demand-driven packing of isomorphic scalar expressions into device vectors."""

from .contracts import CompilationError


def pack(builder, outputs):
    """Form homogeneous SIMD groups. Work backwards to layout external ports.

    A lane can only refer to its own parents, including when two output
    occurrences name the same scalar. Terminal row sums reserve their input
    lanes explicitly. Other operations never cross lanes.
    """
    width = builder.width
    args = {v.name: p for v, p in zip(builder.args, builder.ports, strict=True)}
    classes = {}
    kinds = {}
    nodes = {}

    def number(name, key):
        classes[name] = kinds.setdefault(key, len(kinds))

    for name, p in args.items():
        number(name, ("leaf", p["dtype"]))
    for (name, op, inputs, owner, signature), origin in zip(
        builder.lines, builder.origins, strict=True
    ):
        parents = tuple(inputs.split(", "))
        nodes[name] = (op, parents, owner, signature, origin)
        key = (op, owner, signature, tuple(classes[x] for x in parents))
        number(name, name if op == "sum_row" else key)
    types = builder.types
    builder.types = {}
    builder.args = []
    builder.ports = []
    builder.lines = []
    builder.origins = []
    builder.constants = {}
    cache = {}

    def groups(names):
        i = 0
        while i < len(names):
            j = i + 1
            while j < min(i + width, len(names)) and classes[names[i]] == classes[names[j]]:
                j += 1
            yield names[i:j]
            i = j

    def consume(request):
        # Use an explicit stack since the source can be arbitrarily deep.
        pending = [request]
        while pending:
            keys = pending[-1]
            first = keys[0]
            if keys in cache:
                pending.pop()
                continue
            if first in args:
                ports = [args[k] for k in keys]
                cache[keys] = builder.port(ports[0]["dtype"], lanes=ports)
                continue
            op, parents, owner, sig, origin = nodes[first]
            if op == "sum_row":
                deps = list(groups(parents))
            else:
                deps = list(zip(*(nodes[k][1] for k in keys), strict=True))
            missing = [d for d in deps if d not in cache]
            if missing:
                pending.extend(reversed(missing))
                continue
            builder.index = origin
            builder.owner = owner
            values = [cache[k] for k in deps]
            if op == "sum_row":
                # A partial vector can contain nonzero padding after operations
                # such as Exp. Zero those lanes before any horizontal fold.
                for i, d in enumerate(deps):
                    if len(d) < width:
                        mask = builder.constant([1] * len(d) + [0] * (width - len(d)), "i32")
                        live = builder.binary("eq", mask, builder.constant([1] * width, "i32"))
                        values[i] = builder.select(
                            live, values[i], builder.constant([0] * width, sig)
                        )
                v = builder.fold("add", values)
                if sig == "f32":
                    v = builder.emit('tsp_tile.reduce_bcast "add"', [v], sig, builder.ty(sig))
                else:
                    # For signed I32 the sum in lane zero is sufficient.
                    by = 1
                    while by < width:
                        shifted = builder.emit("tsp_tile.shift", [v], sig, builder.ty(sig))
                        name, code, operand, rank, ty = builder.lines[-1]
                        builder.lines[-1] = (name, code, operand + f" by -{by}", rank, ty)
                        v = builder.binary("add", v, shifted)
                        by *= 2
                cache[keys] = v
            else:
                # The rendered operation and its type signature are unchanged.
                cache[keys] = builder.emit(op, values, types[first], sig)
        return cache[request]

    returns = []
    lengths = []
    for values in outputs:
        chunks = []
        for group in groups(tuple(v.name for v in values)):
            wire = consume(group)
            returns.append(type(wire)(wire.name, values[0].dtype))
            chunks.append(len(group))
        lengths.append(chunks)
    if sum(map(len, lengths)) > builder.limit:
        raise CompilationError("PlanningUnresolved", "packing", "result vector budget")
    return returns, lengths
