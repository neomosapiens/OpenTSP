# SPDX-License-Identifier: Apache-2.0
"""The operations of the TinyStories stages: vector loops, reductions over all lanes, host transfers and the streamed matrix loop."""
import json
import math
import os

from stage import (ABC, ACC, DST, HERE, IWS, PRM, PROFILE, RX, SHF, TX, VXM, Op, ScheduleError, delay, encode, gap, nop, ref)

ROW_FROM = {0: "E", 1: "W"}                    # the row on which a hemisphere's slices reach the VXM
ROW_TO = {0: "W", 1: "E"}                      # and the row that leads from the VXM to them
SWAP_MAP = 15                                  # SXM map numbers: map e copies lane e of a superlane to all its lanes, until a
                                               # stage has loaded map 15 with the exchange of the two superlanes


def side(arr):
    """0 for west slices, 1 for east; an operand keeps to one hemisphere."""
    sides = {s // 44 for s in arr.slices}
    if len(sides) != 1:
        raise ScheduleError(f"slices {arr.slices} are in both hemispheres")
    return sides.pop()


def vop(st, op, dst, *srcs, at=0):
    """dst[i] = op(srcs[i]...) for every vector, one per cycle."""
    dst, srcs = ref(dst), [ref(s) for s in srcs]
    n = len(dst.index())
    o, names, seen = Op(), [], {}
    for s in srcs:
        if len(s.index()) != n:
            raise ScheduleError(f"{op}: operands of {len(s.index())} and {n} vectors")
        if s not in seen:
            seen[s] = o.read(s, ROW_FROM[side(s.arr)], VXM[0], 0)
        names.append(seen[s])
    row = ROW_TO[side(dst.arr)]
    out = o.value(row, len(dst.arr.slices), gap(VXM[0], row, "write"), delay(op), n, op=op)
    o.write(out, dst)
    o.unit(VXM, 0, lambda q: f"{op} {row}:{out.base}, " + ", ".join(f"{v.row}:{v.base}" for v in names), n)
    return st.place(o, at)


def load_maps(st, maps, words, at=0):
    """LoadMap of (unit queue, map number, vector) triples from cycle `at`; later operations of the stage wait for them."""
    ready = 0
    for queue, number, i in maps:
        o = Op()
        v = o.read(words.ref(i, (1, 1)), "W", queue, 0)
        o.unit((queue,), 0, lambda q, v=v, number=number: f"loadmap {number:#x}, W:{v.base}", 1)
        ready = max(ready, st.place(o, at) + delay("loadmap") + PROFILE.superlanes + 1)
    st.maps_ready = ready


def turn(st, src, *outs):
    """Copy src through the SXM: outs are (dst, "swap" or "same"); swap exchanges the two superlanes. One plane after another."""
    src, o = ref(src), Op()
    n = len(src.index())
    for k, s in enumerate(src.arr.slices):
        plane = src.arr.planes(k)
        v = o.read(type(src)(plane, src.start, src.levels), "W", PRM[0], k * n)
        _turn(o, v, k, k * n, n, outs)
    return st.place(o, st.maps_ready)


def _turn(o, v, k, cycle, n, outs):
    for dst, how in outs:
        dst = ref(dst)
        queue, op = (PRM, "permute") if how == "swap" else (SHF, "shift")
        w = o.value("E", 1, gap(queue[0], "E", "write"), cycle + delay(op), n, op=op)
        text = (lambda q, v=v, w=w: f"permute W:{v.base}, {SWAP_MAP:#x}, E:{w.base}") if how == "swap" else (
            lambda q, v=v, w=w: f"shift W:{v.base}, up, 0x0, E:{w.base}")
        o.unit(queue, cycle, text, n)
        o.write(w, type(dst)(dst.arr.planes(k), dst.start, dst.levels))


def across(st, op, dtype, dst, src, tmp):
    """dst[i] = op over all 32 lanes of src[i], in every lane. tmp: (one operand, two operands on separate slices), n vectors each."""
    reduced, same, swapped = tmp
    vop(st, f"reduce.{op}.{dtype}", reduced, src)
    r, o = ref(reduced), Op()
    n, d = len(r.index()), gap(PRM[0], "W", "read") - gap(DST[0], "W", "write") + delay("distribute")
    for k in range(len(r.arr.slices)):
        v = o.read(reduced.planes(k), "W", DST[k], k * n - d)
        w = o.value("W", 1, gap(DST[k], "W", "write"), k * n - d + delay("distribute"), n, op="distribute")
        w.last = gap(PRM[0], "W", "read")
        o.unit((DST[k],), k * n - d, lambda q, v=v, w=w: f"distribute W:{v.base}, 0x0, W:{w.base}", n)
        _turn(o, w, k, k * n, n, ((same, "same"), (swapped, "swap")))
    st.place(o, st.maps_ready)
    return vop(st, f"{op}.{dtype}", dst, same, swapped)


def receive(st, dsts, desc, at=0):
    """Vectors from the host, plane after plane of each vector: dsts are equal-width arrays filled one after another."""
    o = Op()
    width = len(dsts[0].slices)
    n = sum(d.n for d in dsts) * width
    v = o.value("E", 1, gap(RX["E"], "E", "write"), delay("pci_receive"), n, streams=range(24, 32), op="pci_receive")
    o.unit((RX["E"],), 0, lambda q: f"pci_receive E:{v.base}", n)
    k = 0
    for d in dsts:
        for s in d.slices:
            shifted = o.meet(v, s) + k
            o.refs.append((s, "W", shifted, d.ref(), width, v, 0))
            k += 1
        k += (d.n - 1) * width
    t = st.place(o, at)
    st.host_in.append((t, n, desc))
    return t


def send(st, src, desc):
    """Vectors to the host, plane after plane of each vector."""
    src, o = ref(src), Op()
    width, n = len(src.arr.slices), len(src.index())
    v = None
    for k, s in enumerate(src.arr.slices):
        g = gap(s, "W", "write")
        c = k - (gap(TX["W"], "W", "read") - g)
        if v is None:
            v = o.value("W", 1, g, c, n * width)
        v.gap, v.last = min(v.gap, g), gap(TX["W"], "W", "read")
        o.refs.append((s, "R", c - delay("read"), type(src)(src.arr.planes(k), src.start, src.levels), width, v, 0))
    o.unit((TX["W"],), 0, lambda q: f"pci_send W:{v.base}", n * width)
    t = st.place(o)
    st.host_out.append((t, n * width, desc))
    return t


def send_lanes(st, src, desc):
    """For each lane e of a superlane, every byte plane of every vector of src with lane e copied to the whole superlane."""
    o, width, n = Op(), len(src.slices), src.n
    burst = width * n
    d = gap(SHF[0], "W", "read") - gap(DST[0], "W", "write") + delay("distribute")
    v = None
    for k, s in enumerate(src.slices):
        g = gap(s, "W", "write")
        c = k - d - (gap(DST[0], "W", "read") - g)
        if v is None:
            v = o.value("W", 1, g, c, 16 * burst)
        v.gap, v.last = min(v.gap, g), gap(DST[0], "W", "read")
        o.refs.append((s, "R", c - delay("read"), src.planes(k).ref(0, (1, n), (0, 16)), width, v, 0))
    w = o.value("W", 1, gap(DST[0], "W", "write"), delay("distribute") - d, 16 * burst, op="distribute")
    w.last = gap(SHF[0], "W", "read")
    for e in range(16):
        o.unit((DST[0],), e * burst - d, lambda q, e=e: f"distribute W:{v.base}, {e:#x}, W:{w.base}", burst)
    x = o.value("E", 1, gap(SHF[0], "E", "write"), delay("shift"), 16 * burst, op="shift")
    o.unit(SHF, 0, lambda q: f"shift W:{w.base}, up, 0x0, E:{x.base}", 16 * burst)
    c = o.meet(x, TX["E"])
    o.unit((TX["E"],), c, lambda q: f"pci_send E:{x.base}", 16 * burst)
    t = st.place(o, st.maps_ready)
    st.host_out.append((t + c, 16 * burst, desc))
    return t


# -- the matrix loop --------------------------------------------------------------------------------------------------------------
with open(os.path.join(HERE, "weight_map.json")) as _f:
    WEIGHTS = json.load(_f)                    # stream -> slice of the sixteen staging slices, and the first install's offset
STAGING_WORDS = (0, 1, 128, 129)
BLOCK = 64                                     # vectors, and cycles, of one 32 x 32 block of f16
SECOND = 32                                    # cycles from the first ACC of a block to its second: the time the engine takes per product


def _sums(block, cols):
    """The first of the four streams on row E for a block's results. An accumulator is written long before its commit cycle, so the
    word must have had its last reader by the next dispatch. A store in the near hemisphere is in time after 64 cycles; the other
    readers follow sums of several blocks, which take turns."""
    return 4 * (block % 2) if cols > 1 else 0


def matrix(st, groups, cols, x, x_levels, modes, text, desc, store=None, last=None):
    """`groups` row groups of `cols` blocks, streamed from the host. x (two planes) is read in the order of x_levels, once per
    product. modes(j): the (mode, accumulator) of each product of block j of a group, one or two. The two ABCs are
    adjacent, before the next install starts. text: SRAM slice, base, blocks per refill, extra resident blocks and fetch phase.
    store: destination of the results that end a row group; last(st, cycle, group): another consumer of them."""
    t0, blocks, per = 2, groups * cols, len(modes(0))
    pair = per == 2
    head = st.name == "head" and "head" in WEIGHTS
    config = WEIGHTS["head"] if head else WEIGHTS
    first = t0 + config["off"]
    n = blocks * BLOCK
    if head:
        # E, W, E, E in time order. The two eastern queues share a station.
        # One weight vector per cycle, identical DMA order and block contents.
        st.repeat(RX["W"], t0 + 1, "pci_receive W:24", n // 4, 4)
        st.repeat(RX["E"], t0, "pci_receive E:24", n // 2, 2)
        st.repeat(RX["E"] + 1, t0 + 3, "pci_receive E:24", n // 4, 4)
    else:
        _receive_long(st, t0, n)
    st.host_in.append((t0, n, desc))
    for v, h, quad, j in config["map"]:
        s = (44 if h == "E" else 0) + 4 * quad + j
        row = "W" if head and v % 4 == 1 else "E"
        w = t0 + v + delay("pci_receive") + gap(s, row, "read") - gap(RX[row], row, "write")
        r = first - delay("read") - (gap(IWS, "W", "read") - gap(s, "W", "write"))
        nest = ["countdown 0xf", "step 0x80", "step 0xff81", "step 0xff7f", f"iterations {blocks:#x}"]
        for c, text_, path in ((w, f"write 0x0, {row}:24, 0x0", "W"), (r, f"read 0x0, W:{v}, 0x0", "R")):
            st.put(s, c, text_)
            for i, rec in enumerate(nest):
                st.put(s, c + 1 + i, rec)
            st.take(s, c, c + len(nest))
            st.take((s, path), c, c + 16 * 4 * blocks)
            st.written.update({(s, word): c + 64 * blocks for word in STAGING_WORDS})
            for i in range(4 * blocks):
                g = gap(s, row if path == "W" else "W", "read" if path == "W" else "write")
                st.ports.append(("r", c + 16 * i, row, 24, g) if path == "W" else ("w", c + 16 * i + delay("read"), "W", v, g))
    last_iw = st.repeat(IWS, first, "iw.f16 W:0", 4 * blocks, 16)
    st.take(IWS, first, last_iw)
    use = first + 48 + delay("iw")                              # the first ABC
    for k, s in enumerate(x.slices):
        c = use - delay("read") - (gap(ABC, "W", "read") - gap(s, "W", "write"))
        _loop(st, s, c, f"read {x.base:#x}, W:{16 + k}, 0x0", _spaced(x_levels, pair))
    acc = use + delay("abc")
    _fetched_text(st, groups, cols, pair, modes, use, acc, text)
    done = [acc + (cols * (g + 1) - 1) * BLOCK + delay("acc") for g in range(groups)]
    for b in range(blocks):
        st.ports += [("r", use + b * BLOCK + j, "W", 16 + k, 43) for j in range(per) for k in range(2)]
        st.ports += [("w", acc + b * BLOCK + SECOND * j + delay("acc"), "E", _sums(b, cols) + k, gap(ACC, "E", "write"))
                     for j in range(per) for k in range(4)]
    if store is not None:
        for k, s in enumerate(store.slices):
            c = done[0] + gap(s, "E", "read") - gap(ACC, "E", "write")
            levels, wait = [(SECOND - 1, 1, 2)] if pair else [], cols * BLOCK - (2 * SECOND if pair else 1)
            _loop(st, s, c, f"write {store.base:#x}, E:{_sums(cols - 1, cols) + k}, 0x0", levels + [(wait, 1, groups)])
            for i in range(store.n):
                st.written[(s, store.base + i)] = done[-1] + 64
    if last is not None:
        last(st, done)
    st.blocks, st.products = blocks, blocks * per
    st.end = max(st.end, done[-1] + 45)


def _receive_long(st, t0, n):
    """n consecutive receives; one queue's text holds 500,000, the hemisphere's second queue takes the rest."""
    first = min(n, 120 * 4095)
    st.repeat(RX["E"], t0, "pci_receive E:24", first)
    if n > first:
        st.repeat(RX["E"] + 1, t0 + first, "pci_receive E:24", n - first)


def _spaced(levels, pair):
    """AGT levels (countdown, step, count) for one read per product: products of a pair are adjacent, blocks 64 cycles apart."""
    out, back = [], 0
    for i, (stride, count) in enumerate(levels):
        if pair:
            cd = BLOCK - 2 if i == 1 else 0
        else:
            cd = BLOCK - 1 if i == 0 else 0
        out.append((cd, stride - back, count))
        back += stride * (count - 1)
    return out


def _loop(st, s, c, text, levels):
    path = "R" if text.startswith("read") else "W"
    st.put(s, c, text)
    i, refs = 1, 1
    for cd, step, count in levels:
        for rec in ([f"countdown {cd:#x}"] if cd else []) + [f"step {step & 0xffff:#x}"] + ([f"iterations {count:#x}"] if count != 2 else []):
            st.put(s, c + i, rec)
            i += 1
        refs *= count
    st.take(s, c, c + i - 1)
    st.take((s, path), c, c + refs * 8)


def _fetched_text(st, groups, cols, pair, modes, use, acc, text):
    """The ABC and ACC queues run longer than their queues hold. Their text is cut into chunks that end with the fetch of the next
    chunk; one read loop on one slice delivers the chunks of both queues in turn, the ACC queue's first."""
    s, base, per_chunk, lead, phase = text
    # Leave lead extra blocks in the initial IQ image. ABC and ACC
    # otherwise consume the same periodic text, including the final tail.
    if lead > groups * cols:
        raise ScheduleError(f"{st.name}: initial image exceeds the block count")
    period, blocks = per_chunk * BLOCK, groups * cols
    rotation = cols // math.gcd(cols, per_chunk)                         # chunks after which the ACC text repeats
    chunks = (blocks - lead) // per_chunk
    # The ACC refill leads the ABC refill by half a period.
    fetch = use + (lead + per_chunk // 2 - 1) * BLOCK + phase
    units = {ABC: [], ACC: []}
    for q, start, shift in ((ACC, acc, 0), (ABC, use, period // 2)):
        prev = -1
        events = []
        for b in range(blocks):
            c = start + b * BLOCK
            if q == ABC:
                events.append((c, "abc.f16 W:16"))
                if pair:
                    events.append((c + 1, "repeat 0x1, 0x0"))
            else:
                mode = modes(b % cols)
                events += [(c + SECOND * j, f"acc.f32 E:{_sums(b, cols)}, {m}, {a}") for j, (m, a) in enumerate(mode)]
        for i in range(chunks):
            at = fetch + shift + i * period
            st.reserve_fetch(q, at)
            events.append((at, "ifetch W:18"))
        chunk = []
        for c, x in sorted(events):
            chunk += nop(c - prev - 1) + encode(q, x)
            prev = c
            if x.startswith("ifetch"):
                units[q].append(chunk)
                chunk = []
        units[q].append(chunk)
    turns = {ABC: 1, ACC: rotation}
    for q in (ABC, ACC):
        st.streamed[q] = units[q][0]
        for i, u in enumerate(units[q][1:-1]):
            if len(u) > 16 or u != units[q][1 + i % turns[q]]:
                raise ScheduleError(f"{st.name}: chunk {i} of queue {q} has {len(u)} units or does not repeat")
        if chunks and len(units[q][-1]) > 16:
            raise ScheduleError("the last chunk is too long")
    if not chunks:
        return
    words = []
    for i in range(rotation):
        for q in (ACC, ABC):
            u = units[q][1 + i % turns[q]] if chunks > 1 else []
            u = u + [0xffffffff] * (16 - len(u))
            words += [u[:8], u[8:]]
    for q in (ACC, ABC):
        u = units[q][-1] + [0xffffffff] * (16 - len(units[q][-1]))
        words += [u[:8], u[8:]]
    st.words = [(s, base + i, w) for i, w in enumerate(words)]
    c = fetch - delay("read") - (gap(ABC, "W", "read") - gap(s, "W", "write"))
    half = period // 2
    full, rest = divmod(chunks - 1, rotation)

    def nest(c, turns_, count):
        levels = [(0, 1, 2), (half - 2, 1, 2)]
        if turns_ > 1:
            levels.append((0, 1, turns_))
        if count > 1:
            levels.append((0, -(4 * turns_ - 1), count))
        st.put(s, c, f"read {base:#x}, W:18, 0x0")
        i = 1
        for cd, step, n in levels:
            for rec in ([f"countdown {cd:#x}"] if cd else []) + [f"step {step & 0xffff:#x}"] + ([f"iterations {n:#x}"] if n != 2 else []):
                st.put(s, c + i, rec)
                i += 1
        st.take(s, c, c + i - 1)
    if full:
        nest(c, rotation, full)
    if rest:
        nest(c + full * rotation * period, rest, 1)
    end = c + (chunks - 1) * period
    for j in range(2):
        st.put(s, end + j * half, f"read {base + 4 * rotation + 2 * j:#x}, W:18, 0x0")
        st.put(s, end + j * half + 1, "step 0x1")
    st.take((s, "R"), c, end + period)


def best_of_groups(st, done, spacing, best, group, text):
    """Each row group's 32 results (committed at done[g] on E:4..7, an odd block's) against the best so far, lane by lane. Word `best` holds the best
    f32; word `group` the current group number in planes 0 and 1 and the best one's in planes 2 and 3, as u16."""
    t = done[0] + gap(VXM[0], "E", "read") - gap(ACC, "E", "write")
    later = t + delay("cmp.gt.f32") + 1                          # an operation chained to the comparison
    apart, groups = later - t, len(done)
    chain = {VXM[13]: [(t, "cmp.gt.f32 E:16, E:4, E:12"), (later, "select.u16 W:22, E:12, E:14, E:16.chain")],
             VXM[14]: [(t, "max.f32 W:20, E:4, E:12")],
             VXM[15]: [(t, "cmp.eq.f32 E:20, E:12, E:12"), (later, "sub_mod.u16 W:20, E:12, E:20.chain")]}     # minus all ones: plus one
    for k, s in enumerate(best.slices):
        levels = [(apart - 1, group.base - best.base, 2)]
        if groups > 1:
            levels.append((spacing - 2 * apart, best.base - group.base, groups))
        _loop(st, s, t - (gap(VXM[0], "E", "read") - gap(s, "E", "write")) - delay("read"), f"read {best.base:#x}, E:{12 + k}, 0x0", levels)
        _loop(st, s, t + delay("max.f32") + gap(s, "W", "read") - gap(VXM[0], "W", "write"), f"write {best.base:#x}, W:{20 + k}, 0x0", levels)
    s, base = text
    # Two groups of compare/select fit in the sixteen 32-bit instruction units
    # of one fetch. Consume the odd group in the initial image. The last
    # transferred block contains no fetch, so there is no post-loop empty read.
    batch = 2
    lead = (groups - 1) % batch + 1
    chunks = (groups - lead) // batch
    share, period = spacing // 4, batch * spacing
    fetch = later + 20 + (lead - 1) * spacing
    body, last = [], []
    for i, (q, events) in enumerate(chain.items()):
        # pack() emits one template. Reserve every dynamic issuance.
        for j in range(chunks):
            st.reserve_fetch(q, fetch + i * share + j * period)

        def pack(start, count, prev, continuation):
            units = []
            for g in range(start, start + count):
                for at, x in events:
                    c = at + g * spacing
                    units += nop(c - prev - 1) + encode(q, x)
                    prev = c
            if continuation:
                at = fetch + i * share + (start + count - lead) * spacing
                units += nop(at - prev - 1) + encode(q, "ifetch E:28")
            return units

        st.streamed[q] = pack(0, lead, -1, chunks > 0)
        if not chunks:
            continue
        for words, extra in ((body, True), (last, False)):
            units = pack(lead, batch, fetch + i * share, extra)
            if len(units) > 16:
                raise ScheduleError("the text of the comparison is too long")
            padded = units + [0xffffffff] * (16 - len(units))
            words += [padded[:8], padded[8:]]
    st.more_words = [(s, base + i, w) for i, w in enumerate(body + last)]
    c = fetch - (gap(VXM[0], "E", "read") - gap(s, "E", "write")) - delay("read")
    if chunks > 1:
        levels = [(0, 1, 2), (share - 2, 1, 3)]
        if chunks > 2:
            levels.append((period - 3 * share, -5, chunks - 1))
        _loop(st, s, c, f"read {base:#x}, E:28, 0x0", levels)
    if chunks:
        for i in range(3):
            at = c + (chunks - 1) * period + i * share
            st.put(s, at, f"read {base + 6 + 2 * i:#x}, E:28, 0x0")
            st.put(s, at + 1, "step 0x1")
    st.vector_ops += 5 * groups
    for g in range(groups):
        for at in (t, later):
            st.ports += [("r", at + g * spacing, "E", 12 + k, 21) for k in range(4)]
        st.ports += [("r", t + g * spacing, "E", 4 + k, 21) for k in range(4)]
