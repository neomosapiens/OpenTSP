"""Experimental resource-bounded pointwise ONNX compiler for the reference ISS."""

import os
from collections import deque
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import onnx
from onnx import TensorProto as T

OPS = {"Add": "add", "Mul": "mul", "Sub": "sub"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def serial(deps, slots, masks):
    """Sufficient construction for arbitrary depth, without a search budget."""
    last = {p: i for i, parents in enumerate(deps) for p in parents}
    live = {}
    path = []
    for i, parents in enumerate(deps):
        free = next((s for s in range(slots) if s not in live.values() and masks[i] >> s & 1), None)
        if free is None:
            return None
        live[i] = free
        path.append(("emit", i, free))
        for p in parents:
            if last[p] == i:
                path.append(("drop", p, live.pop(p)))
        if i not in last and i != len(deps) - 1:
            path.append(("drop", i, live.pop(i)))
    return path


def plan(deps, slots, masks, replay=True):
    cheap = serial(deps, slots, masks)
    return cheap or search(deps, slots, masks, replay)


def search(deps, slots, masks, replay=True):
    # Live homes determine future actions. Without rematerialization we
    # must additionally remember which values have ever been produced.
    start = ((-1,) * slots, 0)
    queue = deque([start])
    prev = {start: None}
    while queue:
        state = queue.popleft()
        live, done = state
        if len(deps) - 1 in live:
            path = []
            while prev[state] is not None:
                state, action = prev[state]
                path.append(action)
            return path[::-1]

        def push(dest, n, bits, action):
            new = (live[:dest] + (n,) + live[dest + 1 :], bits)
            if new not in prev:
                prev[new] = (state, action)
                queue.append(new)

        for s, node in enumerate(live):
            if node >= 0:
                push(s, -1, done, ("drop", node, s))
                continue
            for v, parents in enumerate(deps):
                if v in live or done >> v & 1 or not (masks[v] >> s & 1):
                    continue
                if all(p in live for p in parents):
                    push(s, v, 0 if replay else done | (1 << v), ("emit", v, s))
    return None


@dataclass(frozen=True)
class Program:
    names: tuple
    shape: tuple
    ops: tuple

    @property
    def deps(self):
        return tuple(tuple(sorted(set(x for x in (a, b) if x >= 0))) for _, a, b in self.ops)


def lower(model, width):
    # All input rows are fixed, equal-width vectors. Separate inputs and
    # output are reserved outside scratch. -2 and -1 denote x and y.
    onnx.checker.check_model(model, full_check=True)
    check([(o.domain, o.version) for o in model.opset_import] == [("", 18)], "opset")
    g = model.graph
    check(
        len(g.input) == 2
        and len(g.output) == 1
        and g.node
        and not g.initializer
        and not g.sparse_initializer
        and not model.functions,
        "interface",
    )
    shape = None
    for value in (*g.input, *g.output):
        ty = value.type.tensor_type
        dims = tuple(d.dim_value for d in ty.shape.dim)
        check(
            ty.elem_type == T.FLOAT and len(dims) == 2 and dims[0] > 0 and dims[1] == width,
            "tensor",
        )
        shape = shape or dims
        check(dims == shape, "shape")
    ids = {v.name: i - 2 for i, v in enumerate(g.input)}
    ops = []
    for i, n in enumerate(g.node):
        check(
            n.domain == ""
            and n.op_type in OPS
            and not n.attribute
            and len(n.input) == 2
            and len(n.output) == 1,
            "operation",
        )
        ops.append((OPS[n.op_type], *(ids[v] for v in n.input)))
        ids[n.output[0]] = i
    check(ids[g.output[0].name] == len(ops) - 1, "output")
    return Program(tuple(v.name for v in g.input), shape, tuple(ops))


def instruction(v, op, a, b, z):
    # A home is (west quad, address). Distinct live operands in this
    # encoding occupy different quads. A repeated operand shares a read.
    events = []
    for home, stream in [(a, 0)] + ([] if a == b else [(b, 4)]):
        q, addr = home
        events.append(
            (v - 6 - q, [f"MEM[{4*q+k}]: read {addr:#x}, E:{stream+k}, 0x0" for k in range(4)])
        )
    events.append((v, [f"VXM[0]: {op}.f32 W:0, E:0, E:{0 if a==b else 4}"]))
    q, addr = z
    events.append((v + 8 + q, [f"MEM[{4*q+k}]: write {addr:#x}, W:{k}, 0x0" for k in range(4)]))
    return "".join(
        f"bundle @cycle={t} {{\n  " + "\n  ".join(lines) + "\n}\n" for t, lines in sorted(events)
    )


def text(profile, program, steps, slots):
    check(1 <= slots <= 4 and 1 <= program.shape[0] <= 8, "template bounds")
    out = f".arch opentsp-tsa\n.profile {profile}\n.section text\n"
    v = 24
    for row in range(program.shape[0]):
        live = {-2: (0, row), -1: (1, row)}
        for kind, n, s in steps:
            if kind == "drop":
                del live[n]
                continue
            op, x, y = program.ops[n]
            # Reserve an individual public result for each completed row.
            target = (s + 2, 64 if n != len(program.ops) - 1 else row)
            out += instruction(v, op, live[x], live[y], target)
            live[n] = target
            v += 36
    return out, live[len(program.ops) - 1][0]


def run(model, profile, feeds, slots, masks=None):
    from tspc import iss, machine

    w = machine.load(profile).vlanes
    g = lower(model, w)
    masks = masks or ((1 << slots) - 1,) * len(g.ops)
    steps = plan(g.deps, slots, masks)
    check(steps is not None, "no witness within scratch model")
    source, out = text(profile, g, steps, slots)
    image = iss.assemble(source, os.environ["OTS_ASM"])
    device = iss.Machine(profile)
    for q, name in enumerate(g.names):
        x = feeds[name]
        check(x.shape == g.shape and x.dtype == np.float32, "input")
        for i, row in enumerate(x):
            device.write_vec(range(4 * q, 4 * q + 4), i, row)
    _, cycles, diagnostics = device.run(image)
    check(cycles > 0 and not diagnostics, "ISS")
    result = np.stack(
        [device.read_vec(range(4 * out, 4 * out + 4), i, np.float32) for i in range(g.shape[0])]
    )
    return result, dict(
        cycles=cycles,
        slots=slots,
        steps=steps,
        rows=g.shape[0],
        source=sha256(source.encode()).hexdigest(),
        image_bytes=len(image),
    )
