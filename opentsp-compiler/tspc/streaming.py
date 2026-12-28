"""Closed output slices of pure device SSA with rematerialization at each launch."""

import math
from copy import copy
from hashlib import sha256

from .contracts import CompilationError
from .coordinator import compile_group, qualify
from .vector_ir import Wire


def _slice(builder, roots):
    required = {w.name for w in roots}
    active = []
    for i in reversed(range(len(builder.lines))):
        name, op, inputs, rank, signature = builder.lines[i]
        if name in required:
            required.update(x.split(" ")[0] for x in inputs.split(", "))
            active.append(i)
    group = copy(builder)
    group.ports = []
    group.args = []
    group.lines = []
    group.origins = []
    group.types = {}
    ids = {}
    for w, p in zip(builder.args, builder.ports, strict=True):
        if w.name in required:
            ids[w.name] = group.port(**p)
    for i in reversed(active):
        name, op, inputs, rank, signature = builder.lines[i]
        group.index = builder.origins[i]
        group.owner = rank
        args = []
        for x in inputs.split(", "):
            base, _, suffix = x.partition(" ")
            w = ids[base]
            args.append(Wire(w.name + " " + suffix, w.dtype) if suffix else w)
        ids[name] = group.emit(op, args, builder.types[name], signature)
    return group, [ids[w.name] for w in roots]


def stream(common, builder, returns, layout, config, target, tools):
    """One private allocation. Never materialize an internal graph edge on the host."""
    if config.ranks != 1 or any(rank is None for _, _, _, rank, _ in builder.lines):
        raise CompilationError("PlanningUnresolved", "stream", "distributed slicing unavailable")
    images = {}
    launches = []

    def split(roots, lengths, output, offset):
        def halves():
            mid = len(roots) // 2
            split(roots[:mid], lengths[:mid], output, offset)
            split(roots[mid:], lengths[mid:], output, offset + sum(lengths[:mid]))

        group, wires = _slice(builder, roots)
        if len(roots) > 1 and len(group.lines) + len(group.ports) > 160:
            halves()
            return
        mlir = group.render(wires, (0,))
        key = sha256(mlir.encode()).hexdigest()
        if key not in images:
            spec = dict(output, shape=[sum(lengths)])
            local = dict(
                layout,
                ports=group.ports,
                counts=[len(roots)],
                lengths=[lengths],
                origins=group.origins,
            )
            try:
                texts, system = compile_group(mlir, config.profile, tools)
                r = qualify(
                    dict(common, outputs=[spec]),
                    texts,
                    system,
                    local,
                    (0,),
                    config,
                    target,
                    tools[2],
                )
            except CompilationError as e:
                if len(roots) == 1 or e.verdict != "PlanningUnresolved":
                    raise
                halves()
                return
            images[key] = {
                k: r[k] for k in ("system", "objects", "cycles", "assembly", "image_bytes")
            }
        launches.append(
            dict(
                image=key,
                ports=group.ports,
                origins=group.origins,
                lengths=lengths,
                output=output["name"],
                offset=offset,
            )
        )

    start = 0
    for i, (out, n) in enumerate(zip(common["outputs"], layout["counts"], strict=True)):
        size = math.prod(out["shape"])
        if out["dtype"] == "int64":
            size *= 2
            out = dict(out, dtype="int32")
        lengths = (
            layout["lengths"][i]
            if layout["lengths"] is not None
            else [min(target.vlanes, size - j * target.vlanes) for j in range(n)]
        )
        if sum(lengths) != size or min(lengths) <= 0:
            raise CompilationError("InvariantViolation", "stream", "output fragment coverage")
        split(returns[start : start + n], lengths, out, 0)
        start += n
    record = dict(
        common,
        binding=(0,),
        route="static",
        requires=["static-system", "quiescent-run", "replace-objects"],
        objects=[images],
        launches=launches,
        receives=[],
        image_bytes=sum(v["image_bytes"] for v in images.values()),
        cycles=sum(images[op["image"]]["cycles"] for op in launches),
        layout=dict(width=target.vlanes),
    )
    from . import iss
    from ._execution import Static, checked_run, prepare, zeros

    device = iss.create_system(target.asm_name, 1)
    engine = None
    try:
        engine = Static(record, device)
        checked_run(engine, prepare(record["inputs"], zeros(record)))
    finally:
        if engine is not None:
            engine.close()
            engine = None
        if hasattr(device, "close"):
            device.close()
        device = None
    return record
