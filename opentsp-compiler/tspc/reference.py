"""Mandatory register allocation and direct emission for pure pointwise expressions."""

import math
from collections import deque

from .contracts import CompilationError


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


def plan(deps, slots, masks, replay=True, *, max_states=100000):
    cheap = serial(deps, slots, masks)
    return cheap or search(deps, slots, masks, replay, max_states=max_states)


def search(deps, slots, masks, replay=True, *, max_states=100000):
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
                if len(prev) >= max_states:
                    raise CompilationError(
                        "PlanningUnresolved", "placement", "visited-state limit", states=len(prev)
                    )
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


def instruction(v, op, a, b, z, machine):
    latency, skew = machine.timing[f"{op}.f32"]
    read = machine.timing["read"][0]
    gap = machine.layout["vxm_gap"]
    # Public ports stay on the west. Map private temporaries exceeding
    # that hemisphere to the east and derive travel times from the
    # selected row's station gaps in the machine description.
    def quad(index):
        side, slot = divmod(index, machine.slices_per_hemisphere // 4)
        return side, 44 * side + 4 * slot

    events, operands = [], []
    for home, stream in [(a, 0), (b, 0 if a == b else 4)]:
        index, addr = home
        side, base = quad(index)
        row = "EW"[side]
        ref = f"{row}:{stream}"
        if ref not in operands:
            when = v + skew - read - gap + machine.queues[base][3 + 2 * side]
            events.append((when, [f"MEM[{base+k}]: read {addr:#x}, {row}:{stream+k}, 0x0" for k in range(4)]))
        operands.append(ref)
    side, base = quad(z[0])
    row = "WE"[side]
    events.append((v, [f"VXM[0]: {op}.f32 {row}:0, {operands[0]}, {operands[1]}"]))
    when = v + latency + machine.queues[base][4 - 2 * side] - gap
    events.append((when, [f"MEM[{base+k}]: write {z[1]:#x}, {row}:{k}, 0x0" for k in range(4)]))
    bundles = {}
    for t, lines in events:
        bundles.setdefault(t, []).extend(lines)
    return "".join(
        f"bundle @cycle={t} {{\n  " + "\n  ".join(lines) + "\n}\n" for t, lines in sorted(bundles.items())
    )


def verify(deps, slots, masks, steps):
    live = {}
    for action, node, slot in steps:
        if action == "drop":
            if live.pop(slot, None) != node:
                raise ValueError("invalid release")
        elif (
            action != "emit"
            or not 0 <= slot < slots
            or not 0 <= node < len(deps)
            or not masks[node] & (1 << slot)
            or slot in live
            or node in live.values()
            or not set(deps[node]).issubset(live.values())
        ):
            raise ValueError("invalid reference placement")
        else:
            live[slot] = node
    if len(deps) - 1 not in live.values():
        raise ValueError("missing reference return")


def _expression(deps, root, slots, limit):
    # Excluding other outputs and dead branches keeps the search domain
    # independent of unrelated scratch pressure.
    needed = {root}
    for i in range(root, -1, -1):
        if i in needed:
            needed.update(deps[i])
    source = sorted(needed)
    ids = {n: i for i, n in enumerate(source)}
    local = [tuple(ids[k] for k in deps[n]) for n in source]
    masks = ((1 << slots) - 1,) * len(local)
    path = plan(local, slots, masks, max_states=limit)
    if not path:
        raise CompilationError("PlanningUnresolved", "reference", "scratch pressure")
    verify(local, slots, masks, path)
    return [(kind, source[i], slot) for kind, i, slot in path]


def emit(program, config, machine):
    def decline(reason):
        raise CompilationError("UnsupportedSignature", "reference", reason)

    slots = config.scratch_slots or 4
    inputs = len(program.inputs)
    if (
        config.ranks != 1
        or inputs + 1 > machine.slices_per_hemisphere // 4
        or inputs + slots > 2 * (machine.slices_per_hemisphere // 4)
        or machine.streams < 8
    ):
        decline("insufficient single-chip input or scratch quads")
    resident = bool(config.state and config.policy == "device-resident")
    if resident and (
        len(config.state) != 1
        or len(program.outputs) < 2
        or config.state[0][1] != program.outputs[-1].name
    ):
        decline("resident reference needs public outputs followed by one state update")
    if not program.nodes or not program.outputs or program.weights:
        decline("pointwise runtime expression required")
    shape = program.outputs[0].shape
    if any(t.shape != shape or t.dtype != "float32" for t in program.values) or not math.prod(
        shape
    ):
        decline("requires matching nonempty F32 shapes")
    ids = {v.name: -(i + 1) for i, v in enumerate(program.inputs)}
    deps = []
    ops = []
    for i, node in enumerate(program.nodes):
        if node.kind not in ("Add", "Sub", "Mul") or node.attrs or len(node.operands) != 2:
            decline(node.kind)
        a, b = (ids[k] for k in node.operands)
        deps.append(tuple(sorted({x for x in (a, b) if x >= 0})))
        ops.append((node.kind.lower(), a, b))
        ids[node.results[0]] = i
    if any(ids[out.name] < 0 for out in program.outputs):
        decline("requires computed outputs")
    vectors = (math.prod(shape) + machine.vlanes - 1) // machine.vlanes
    rows = vectors if resident else 1
    if vectors > config.max_vectors or rows * len(program.outputs) + 4 > machine.words:
        raise CompilationError("PlanningUnresolved", "reference", "row or return buffer limit")
    order = [_expression(deps, ids[out.name], slots, config.max_states) for out in program.outputs]
    layout = dict(vectors=vectors, slots=slots, steps=order)
    if resident:
        src, _ = config.state[0]
        layout.update(resident=src, state_quad=-ids[src] - 1)
    # Nonresident rows reuse a single image. Each public result has a
    # separate range on quad 'inputs'. Finish all public expressions before
    # writing the transition over its old input.
    text = [f".arch opentsp-tsa\n.profile {machine.asm_name}\n.section text\n"]
    v = 32
    for row in range(rows):
        for j, path in enumerate(order):
            live = {-(i + 1): (i, 4 + row) for i in range(inputs)}
            home = (inputs, 4 + j * rows + row)
            if resident and j == len(order) - 1:
                home = (layout["state_quad"], 4 + row)
            for action, n, s in path:
                if action == "drop":
                    del live[n]
                    continue
                op, x, y = ops[n]
                target = home if n == ids[program.outputs[j].name] else (inputs + s, 2)
                text.append(instruction(v, op, live[x], live[y], target, machine))
                live[n] = target
                v += 48
    return "".join(text), layout
