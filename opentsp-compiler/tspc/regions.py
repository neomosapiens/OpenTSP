"""Specialize bounded pure ONNX regions to device predicates before tensor legalization."""

from itertools import count

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from .contracts import CompilationError

# Both arms are evaluated. Include only total, effect-free operations with
# no dynamic memory, external calls, communication or arithmetic traps.
_TOTAL = frozenset(
    "Add Sub Mul Identity Neg Abs Max Min Relu Less Greater Equal Where Constant".split()
)


def expand(model, *, limit=4096):
    graph = model.graph
    if not any(n.op_type in ("If", "Loop", "Scan") for n in graph.node):
        return

    def reject(reason):
        raise CompilationError("UnsupportedSignature", "region", reason)

    default_opset = next((v.version for v in model.opset_import if v.domain in ("", "ai.onnx")), None)
    if default_opset != 18:
        reject("requires opset 18")
    used = set()

    def _collect_used(g):
        for n in g.node:
            used.update(n.input)
            used.update(n.output)
            for a in n.attribute:
                if a.HasField("g"):
                    _collect_used(a.g)
                for sub in a.graphs:
                    _collect_used(sub)
        used.update(v.name for v in (*g.input, *g.output, *g.value_info, *g.initializer))

    _collect_used(graph)
    serial = count()
    new = []
    constants = {
        t.name: t for t in graph.initializer if t.name not in {v.name for v in graph.input}
    }
    types = {v.name: v.type.tensor_type for v in (*graph.input, *graph.output, *graph.value_info)}

    def fresh():
        while True:
            name = f"@region/{next(serial)}"
            if name not in used:
                used.add(name)
                return name

    def emit(kind, inputs, output=None, **attrs):
        name = output or fresh()
        if len(new) >= limit:
            raise CompilationError("PlanningUnresolved", "region", "expansion budget")
        new.append(h.make_node(kind, inputs, [name], **attrs))
        return name

    def literal(value, dtype=np.int64):
        return emit("Constant", [], value=nh.from_array(np.array(value, dtype)))

    def inline(body, args):
        if body.initializer or body.sparse_initializer or len(args) != len(body.input):
            reject("region inputs or local weights")
        mapping = {v.name: name for v, name in zip(body.input, args)}
        for op in body.node:
            if op.domain or op.op_type not in _TOTAL or len(op.output) != 1:
                reject(f"predication cannot speculate {op.op_type}")
            attrs = {a.name: h.get_attribute_value(a) for a in op.attribute}
            mapping[op.output[0]] = emit(op.op_type, [mapping.get(x, x) for x in op.input], **attrs)
        return [mapping.get(v.name, v.name) for v in body.output]

    def signature(value):
        if not value.type.HasField("tensor_type"):
            reject("unproven region extent")
        t = value.type.tensor_type
        if not t.HasField("shape") or any(not d.HasField("dim_value") for d in t.shape.dim):
            reject("unproven region extent")
        return t.elem_type, tuple(d.dim_value for d in t.shape.dim)

    for node in graph.node:
        k = node.op_type
        if k == "Constant" and len(node.attribute) == 1:
            attr = node.attribute[0]
            if attr.name == "value":
                constants[node.output[0]] = attr.t
            elif attr.name == "value_int":
                constants[node.output[0]] = nh.from_array(np.array(attr.i, dtype=np.int64))
        if node.domain or k not in ("If", "Loop", "Scan"):
            new.append(node)
            continue
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        if k == "If":
            a, b = attrs["then_branch"], attrs["else_branch"]
            if list(map(signature, a.output)) != list(map(signature, b.output)):
                reject("branch results differ")
            for left, right, name in zip(inline(a, ()), inline(b, ()), node.output, strict=True):
                emit("Where", [node.input[0], left, right], name)
            continue
        body = attrs["body"]
        if k == "Loop":
            bound, predicate, *state = node.input
            if (
                bound not in constants
                or len(body.output) != len(state) + 1
                or len(node.output) != len(state)
                or not state
            ):
                reject("Loop requires a fixed maximum, carries and no scans")
            t = constants[bound]
            if t.data_type != T.INT64 or t.dims or t.data_location == T.EXTERNAL:
                reject("requires inline scalar trip bound")
            trips = int(nh.to_array(t))
            if list(map(signature, body.input[2:])) != list(map(signature, body.output[1:])):
                reject("loop changes carry representation")
            has_cond = bool(predicate)
            if not has_cond and trips > 0:
                predicate = literal(True, np.bool_)
            for i in range(max(0, trips)):
                cond, *updates = inline(body, [literal(i), predicate, *state])
                if has_cond:
                    state = [
                        emit("Where", [predicate, x, y]) for x, y in zip(updates, state, strict=True)
                    ]
                    predicate = emit("Where", [predicate, cond, predicate])
                else:
                    # Per ONNX Loop spec, (trip_count, "") ignores cond_out for
                    # termination; keep cond_out only as the loop-carried cond_in.
                    state = updates
                    predicate = cond
            for x, y in zip(state, node.output, strict=True):
                emit("Identity", [x], y)
            continue
        if attrs["num_scan_inputs"] != 1 or set(attrs) - {"num_scan_inputs", "body"}:
            reject("Scan requires one forward leading-axis input")
        *state, seq = node.input
        if seq not in types or not types[seq].shape.dim:
            reject("Scan extent unavailable")
        dim = types[seq].shape.dim[0]
        if not dim.HasField("dim_value") or dim.dim_value < 1:
            reject("Scan requires a positive fixed extent")
        parts = [[] for _ in node.output[len(state) :]]
        axis = literal([0])
        for i in range(dim.dim_value):
            x = emit("Gather", [seq, literal(i)], axis=0)
            values = inline(body, [*state, x])
            state = values[: len(state)]
            for dest, v in zip(parts, values[len(state) :], strict=True):
                dest.append(emit("Unsqueeze", [v, axis]))
        for x, y in zip(state, node.output[: len(state)], strict=True):
            emit("Identity", [x], y)
        for segment, y in zip(parts, node.output[len(state) :], strict=True):
            emit("Concat", segment, y, axis=0)
    del graph.node[:]
    graph.node.extend(new)
