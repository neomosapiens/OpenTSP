"""Reference scheduler helpers from tsp_tile (L1) to OpenTSP assembly.

Every inter-op value lives in SRAM ("home"),
so dependences between ops are inequalities (read after the write commits) and each op is a small
fixed-timing template. The templates overlap freely across units; ops are placed in program order at
their earliest feasible cycle (resources reserved as they are placed). The native scheduler additionally supports stream chaining with exact-gap timing clusters.

Machine model (ref profile; opentsp-arch-spec topology.md §4, microarchitecture.md, assembly.md):
- slice s: west 0..43 (quad q = s // 4), east 44..87 (q = (s - 44) // 4). A west slice is at gap
  18 - q on the E row and 24 + q on the W row; an east slice at 24 + q on E and 18 - q on W.
- a value written at gap g in cycle c is at gap G > g in cycle c + (G - g); a reader must meet it.
- MEM: Read dispatched at d puts the word on its stream at gap g at d + 5; Write at w takes the stream
  at gap g at w. One R and one W per slice per cycle (thread 0), in different banks (bank = addr bit 12).
- VXM (gap 21, both rows): reads at v + 2, result at v + 5. MXM (input gap 43 on the row flowing
  toward it; ACC output gap 2 on the row flowing back): LW reads at L, IW >= last LW + 20, ABC >= IW + 1
  reads at A, ACC >= A + 20, writes 4 streams at A' + 20. f16 runs on even planes 0 (west, W row in)
  and 2 (east, E row in).
- f32 vector = 4 byte planes in the 4 slices of a quad at one address (streams 4-aligned); f16 = 2
  planes in 2 slices of a quad (streams 2-aligned).
"""
import zlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

VL = 320
BANK_BIT = 12
VALUE_BASE = 1 << BANK_BIT        # values in bank 1, weights and constants in bank 0
TEXT_BASE = 7168                  # words 7168..8191 of every slice are left to paged instruction text
T = dict(mem=5, vxm_f=5, vxm_s=2, lw=20, iw=1, abc=20, acc=20, sxm_cross=20, sxm=5)


def quad_of(s):
    return (s % 44) // 4


def hemi(s):
    return "W" if s < 44 else "E"


def gap(s, row):
    """Station gap of slice s on row E or W."""
    q = quad_of(s)
    up = (hemi(s) == "W") == (row == "E")          # west slices are upstream on the E row
    return 18 - q if up else 24 + q


def quad_slices(h, q):
    base = 0 if h == "W" else 44
    return [base + 4 * q + k for k in range(4)]


@dataclass
class Home:
    slices: list            # plane k in slices[k]
    addr: int
    dtype: str              # "f32" | "f16"

    @property
    def width(self):
        return {"f32": 4, "f16": 2, "u8": 1, "e4m3": 1, "i8": 1, "i32": 4}[self.dtype]


@dataclass
class Program:
    bundles: dict = field(default_factory=lambda: defaultdict(list))   # cycle -> ["queue: insn"]
    preload: list = field(default_factory=list)                        # (kind, key, home, payload)
    last: int = 0

    log = None

    def at(self, cycle, queue, insn):
        assert cycle >= 0, (cycle, queue, insn)
        self.bundles[cycle].append((queue, insn))
        prev = self.last
        self.last = max(self.last, cycle)
        if self.log is not None:
            def undo():
                self.bundles[cycle].pop()
                if not self.bundles[cycle]:
                    del self.bundles[cycle]
                self.last = prev
            self.log.append(undo)

    def ots(self):
        text = [".arch opentsp-tsa", ".profile ref", ".section text"]
        for c in sorted(self.bundles):
            text.append(f"bundle @cycle={c} {{")
            text += [f"  {q}: {i}" for q, i in self.bundles[c]]
            text.append("}")
        return "\n".join(text) + "\n"


class Resources:
    def __init__(self):
        self.mem = {}                        # (slice, cycle) -> {"R": bank, "W": bank}
        self.queue = set()                   # (queue, cycle) for non-MEM queues
        self.streams = defaultdict(list)     # (row, stream, diag) -> [(lo, hi)] occupied gap ranges

    # Fetch holes: every queue leaves one cycle in HOLE free of dispatch (a MEM slice also leaves the next cycle's
    # R path free), so the instruction pager always finds a legal ifetch / ifetchm cycle for a queue that
    # outgrows its IQ (icu.iq_depth / 4 = 320 units; one fetch brings 160).
    HOLE = 64

    def hole(self, q, c):
        return (c + self.phase(q)) % self.HOLE == 0

    _phases = {}

    def phase(self, q):
        # MEM slices share one phase (a read diagonal spans 4 quads, so a 16-slice group loses 8 cycles in HOLE,
        # not all of them); other queues get spread phases (their ifetch hosts read where they are idle)
        if q not in self._phases:
            self._phases[q] = 0 if isinstance(q, int) and q < 88 else zlib.crc32(str(q).encode()) % self.HOLE
        return self._phases[q]

    def mem_free(self, s, c, path, bank):
        if self.hole(s, c) or self.hole(s, c - 1):        # ifetchm: dispatch at t, reads at t and t + 1
            return False
        u = self.mem.get((s, c), {})
        if path in u:
            return False
        other = "W" if path == "R" else "R"
        return other not in u or u[other] != bank

    log = None

    def mem_take(self, s, c, path, bank):
        self.mem.setdefault((s, c), {})[path] = bank
        if self.log is not None:
            self.log.append(lambda: self.mem[(s, c)].pop(path))

    def q_free(self, q, c):
        return (q, c) not in self.queue and not self.hole(q, c)

    def q_take(self, q, c):
        self.queue.add((q, c))
        if self.log is not None:
            self.log.append(lambda: self.queue.discard((q, c)))

    def stream_free(self, row, st, diag, lo, hi):
        return all(hi < a or lo > b for a, b in self.streams[(row, st, diag)])

    def stream_take(self, row, st, diag, lo, hi):
        self.streams[(row, st, diag)].append((lo, hi))
        if self.log is not None:
            self.log.append(lambda: self.streams[(row, st, diag)].pop())

    def find_group(self, row, width, diag, lo, hi, avoid=()):
        """An aligned stream group free over gaps [lo, hi] on its diagonal."""
        for s0 in range(0, 32, width):
            if any(s in avoid for s in range(s0, s0 + width)):
                continue
            if all(self.stream_free(row, s, diag, lo, hi) for s in range(s0, s0 + width)):
                return s0
        return None


class Allocator:
    """SRAM bump allocation per slice, in bank 0 (preloaded data) or bank 1 (values)."""

    def __init__(self):
        self.next = {(s, b): (0 if b == 0 else VALUE_BASE) for s in range(88) for b in (0, 1)}
        self.rr = 0

    log = None

    def words(self, slices, n, bank):
        a = max(self.next[(s, bank)] for s in slices)
        old = {s: self.next[(s, bank)] for s in slices}
        for s in slices:
            self.next[(s, bank)] = a + n
        if self.log is not None:
            self.log.append(lambda: self.next.update({(s_, bank): v for s_, v in old.items()}))
        assert a + n <= (VALUE_BASE if bank == 0 else TEXT_BASE), f"slice {slices[0]} bank {bank} full"
        return a

    def home(self, dtype, bank, h=None, q=None):
        """A home in quad q of hemisphere h (round robin when not given)."""
        if h is None:
            h, q = ("W", "E")[self.rr % 2], (self.rr // 2) % MAP_QUAD
            self.rr += 1
        sl = quad_slices(h, q)[:4 if dtype == "f32" else 2]
        return Home(sl, self.words(sl, 1, bank), dtype)


def read_onto(prog, res, home, row, arrive_gap, arrive_cycle, avoid=(), not_before=0):
    """Reads of a home timed so the planes are at `arrive_gap` on `row` at `arrive_cycle`; returns the
    stream group, or None if the slots or streams are taken (nothing reserved then)."""
    g = gap(home.slices[0], row)
    if g >= arrive_gap:
        return None
    d = arrive_cycle - T["mem"] - (arrive_gap - g)
    if d < max(0, not_before):
        return None
    bank = (home.addr >> BANK_BIT) & 1
    if not all(res.mem_free(s, d, "R", bank) for s in home.slices):
        return None
    diag = d + T["mem"] - g
    s0 = res.find_group(row, home.width, diag, g + 1, arrive_gap, avoid)
    if s0 is None:
        return None
    for k, s in enumerate(home.slices):
        res.mem_take(s, d, "R", bank)
        res.stream_take(row, s0 + k, diag, g + 1, arrive_gap)
        prog.at(d, f"MEM[{s}]", f"read {home.addr:#x}, {row}:{s0 + k}, 0x0")
    return s0


MAP_QUAD = 9                      # quads 9 and 10 of each hemisphere hold the host-written runtime maps only:
QUADS = [(h, q) for q in range(MAP_QUAD) for h in ("W", "E")]   # maps read on one diagonal need distinct slices
_rot = [0]


def _quad_order():
    """Store targets in a rotating order, so consecutive values land in different quads."""
    _rot[0] = (_rot[0] + 1) % len(QUADS)
    return QUADS[_rot[0]:] + QUADS[:_rot[0]]


def write_from(prog, res, alloc, dtype, row, src_gap, src_cycle, s0, homes_ok):
    """Store a value that is on `row` streams s0.. at gap src_gap in cycle src_cycle into a quad
    downstream of it; returns (home, write cycle) or None."""
    width = 4 if dtype == "f32" else 2
    for h, q in _quad_order():
        if True:
            sl = quad_slices(h, q)[:width]
            g = gap(sl[0], row)
            if g <= src_gap or not homes_ok(h, q):
                continue
            w = src_cycle + (g - src_gap)
            if not all(res.mem_free(s, w, "W", 1) for s in sl):
                continue
            diag = src_cycle - src_gap
            if not all(res.stream_free(row, s0 + k, diag, src_gap + 1, g) for k in range(width)):
                continue
            home = Home(sl, alloc.words(sl, 1, 1), dtype)
            for k, s in enumerate(sl):
                res.mem_take(s, w, "W", 1)
                res.stream_take(row, s0 + k, diag, src_gap + 1, g)
                prog.at(w, f"MEM[{s}]", f"write {home.addr:#x}, {row}:{s0 + k}, 0x0")
            return home, w
    return None


# ---------------------------------------------------------------------------------------- transactions
class Txn:
    """Undo log over Resources, Program and Allocator, so a template that fails half-way leaves nothing."""

    def __init__(self, res, prog, alloc):
        self.res, self.prog, self.alloc = res, prog, alloc

    def __enter__(self):
        self.log = []
        for o in (self.res, self.prog, self.alloc):
            o.log = self.log
        return self

    def rollback(self):
        for undo in reversed(self.log):
            undo()
        self.log.clear()

    def __exit__(self, *a):
        for o in (self.res, self.prog, self.alloc):
            o.log = None
        return False


# ---------------------------------------------------------------------------------------- the scheduler
VXM_TEXT = {"arith.addf": "add", "arith.subf": "sub", "arith.mulf": "mul", "arith.maxnumf": "max",
            "arith.negf": "neg", "math.exp": "exp", "math.rsqrt": "rsqrt", "math.tanh": "tanh", "arith.select": "select"}
GROUPS = [list(range(0, 16)), list(range(16, 32)), list(range(44, 60)), list(range(60, 76))]


class Scheduler:
    def __init__(self):
        self.res, self.prog, self.alloc = Resources(), Program(), Allocator()
        self.homes = {}            # L1 value -> (Home, cycle its write committed is safe to read)
        self.blocks = {}           # (sym, row, rows, col, cols) -> (group slices, base)
        self.vecs = {}             # (sym, row, col, lanes, dtype) -> Home
        self.group_rr = 0
        self.stats = defaultdict(int)
        self.fail = defaultdict(int)
        self.alu_rr = 0
        _rot[0] = 0                # store-target rotation starts afresh, so a program's schedule does not depend on earlier ones

    # ---- preloaded data
    def preload_vec(self, kind, key, dtype, payload_fn):
        h = self.alloc.home(dtype, 0)
        self.prog.preload.append((kind, key, h, payload_fn))
        return h

    def block(self, sym, row, rows, col, cols):
        key = (sym, row, rows, col, cols)
        if key not in self.blocks:
            g = GROUPS[self.group_rr % len(GROUPS)]
            self.group_rr += 1
            lws = (rows + 7) // 8
            base = self.alloc.words(g, lws, 0)
            self.blocks[key] = (g, base)
            self.prog.preload.append(("block", key, (g, base), None))
        return self.blocks[key]

    # ---- templates
    def move(self, h, safe, avoid=frozenset()):
        """Copy a home to the other hemisphere with no VXM: read onto the row its hemisphere feeds and
        written by a quad of the other hemisphere as it passes; returns (Home, safe cycle)."""
        row = "E" if hemi(h.slices[0]) == "W" else "W"
        other = "E" if hemi(h.slices[0]) == "W" else "W"
        d = max(safe, 0)
        while True:
            for q in range(MAP_QUAD):
                sl = quad_slices(other, q)[:h.width]
                if set(sl) & avoid:
                    continue
                G = gap(sl[0], row)
                with Txn(self.res, self.prog, self.alloc) as tx:
                    g = gap(h.slices[0], row)
                    w = d + T["mem"] + (G - g)
                    if all(self.res.mem_free(x, w, "W", 1) for x in sl):
                        s0 = read_onto(self.prog, self.res, h, row, G, w, not_before=safe)
                        if s0 is not None:
                            home = Home(sl, self.alloc.words(sl, 1, 1), h.dtype)
                            for k, x in enumerate(sl):
                                self.res.mem_take(x, w, "W", 1)
                                self.prog.at(w, f"MEM[{x}]", f"write {home.addr:#x}, {row}:{s0 + k}, 0x0")
                            self.stats["move"] += 1
                            return home, w + 6
                    tx.rollback()
            d += 1

    def vxm(self, name, ins, out_dtype, mnemonic):
        """One VXM op: operands from their homes, result stored downstream; returns (Home, safe cycle)."""
        width_out = 4 if out_dtype == "f32" else 2
        ins = list(ins)
        for i in range(len(ins)):                  # operands read in one cycle need distinct slices
            others = set().union(*[set(ins[j][0].slices) for j in range(len(ins)) if j != i])
            if any(set(ins[i][0].slices) & set(ins[j][0].slices) for j in range(i)):
                ins[i] = self.move(*ins[i], avoid=frozenset(others))
        assert all(not (set(ins[i][0].slices) & set(ins[j][0].slices)) for i in range(len(ins)) for j in range(i))
        v = 0
        for h, safe in ins:
            g = gap(h.slices[0], "E" if hemi(h.slices[0]) == "W" else "W")
            v = max(v, safe + T["mem"] + (21 - g) - T["vxm_s"])
        while True:
            # round robin over the 16 ALUs: spreads each queue's text, so its paging fetches find free cycles
            alu = next(((self.alu_rr + k) % 16 for k in range(16) if self.res.q_free(88 + (self.alu_rr + k) % 16, v)), None)
            if alu is None:
                v += 1
                continue
            q = 88 + alu
            with Txn(self.res, self.prog, self.alloc) as tx:
                ops, ok = [], True
                for h, _ in ins:
                    row = "E" if hemi(h.slices[0]) == "W" else "W"
                    s0 = read_onto(self.prog, self.res, h, row, 21, v + T["vxm_s"])
                    if s0 is None:
                        ok = False
                        self.fail["vxm_read"] += 1
                        break
                    ops.append(f"{row}:{s0}")
                if ok:
                    for row_out in ("E", "W"):
                        diag = v + T["vxm_f"] - 21
                        s0 = self.res.find_group(row_out, width_out, diag, 22, 34)
                        if s0 is None:
                            continue
                        got = write_from(self.prog, self.res, self.alloc, out_dtype, row_out, 21, v + T["vxm_f"], s0,
                                         lambda h, q: True)
                        if got:
                            home, w = got
                            self.res.q_take(q, v)
                            self.alu_rr = alu + 1
                            self.prog.at(v, f"VXM[{alu}]", f"{mnemonic} {row_out}:{s0}, " + ", ".join(ops))
                            self.stats["vxm"] += 1
                            return home, w + 6
                    self.fail["vxm_write"] += 1
                tx.rollback()
            v += 1

    # ---- MXM (stage B/D): planes with an install cache; installs overlap the previous matrix's ABCs
    def plane_state(self, p):
        if not hasattr(self, "planes"):
            self.planes = {q: dict(key=None, iw=-1, last_abc=-1, buf_free=0) for q in (0, 2)}
        return self.planes[p]

    def replicas(self, val, n, avoid):
        """n homes holding the f16 value `val` (its (Home, safe)), on distinct slice pairs not in `avoid`;
        new copies come from one read written by several quads of the other hemisphere as it passes."""
        if not hasattr(self, "copies"):
            self.copies = {}
        key = (tuple(val[0].slices), val[0].addr)
        lst = self.copies.setdefault(key, [val])
        free = [c for c in lst if not set(c[0].slices) & avoid]
        while len(free) < n:
            h, safe = val
            row = "E" if hemi(h.slices[0]) == "W" else "W"
            other = "E" if row == "E" else "W"
            g = gap(h.slices[0], row)
            d, made = max(safe, 0), None
            while made is None:
                with Txn(self.res, self.prog, self.alloc) as tx:
                    # targets: slice pairs of the other hemisphere's quads, not yet used for this value
                    used = set().union(*[set(c[0].slices) for c in lst]) | avoid
                    targets = [quad_slices(other, q)[k:k + 2] for q in range(MAP_QUAD) for k in (0, 2)]
                    targets = [t for t in targets if not set(t) & used][:max(1, n - len(free))]
                    Gmax = max(gap(t[0], row) for t in targets)
                    s0 = read_onto(self.prog, self.res, h, row, Gmax, d + T["mem"] + (Gmax - g), not_before=safe)
                    if s0 is not None:
                        ok, new = True, []
                        for t in targets:
                            w = d + T["mem"] + (gap(t[0], row) - g)
                            if not all(self.res.mem_free(x, w, "W", 1) for x in t):
                                ok = False
                                break
                            home = Home(t, self.alloc.words(t, 1, 1), "f16")
                            for k, x in enumerate(t):
                                self.res.mem_take(x, w, "W", 1)
                                self.prog.at(w, f"MEM[{x}]", f"write {home.addr:#x}, {row}:{s0 + k}, 0x0")
                            new.append((home, w + 6))
                        if ok:
                            made = new
                            break
                    tx.rollback()
                d += 1
            lst += made
            self.stats["replicate"] += 1
            free = [c for c in lst if not set(c[0].slices) & avoid]
        return free[:n]

    def install(self, p, key, sources, lws, not_before):
        """Install a matrix on plane p: `sources(j)` gives the 16 (slice, addr, bank) words of LW j (stream
        pair 2i, 2i+1 = row 8j + i). Returns the IW cycle, or None. LWs fill the buffer while the previous
        matrix serves ABCs; the IW waits for the last of them."""
        st = self.plane_state(p)
        row_in = "E" if p == 2 else "W"
        qlw = 104 + 3 * p
        L = max(not_before, st["buf_free"], T["mem"] + 43 - 8)
        for _ in range(20000):
            IW = max(L + lws - 1 + T["lw"], st["last_abc"] + 1)
            if all(self.res.q_free(qlw, L + j) for j in range(lws)) and self.res.q_free(qlw, IW):
                with Txn(self.res, self.prog, self.alloc) as tx:
                    ok = True
                    for j in range(lws):
                        c, words = L + j, sources(j)
                        diag = c - 43
                        base_st = None
                        for b0 in (0, 16):
                            if all(self.res.stream_free(row_in, b0 + i, diag, gap(s_, row_in) + 1, 43) for i, (s_, _, _) in enumerate(words)) and \
                               all(self.res.mem_free(s_, c - T["mem"] - (43 - gap(s_, row_in)), "R", bk) for s_, _, bk in words) and \
                               all(c - T["mem"] - (43 - gap(s_, row_in)) >= nb for (s_, _, _), nb in zip(words, [not_before] * 16)):
                                base_st = b0
                                break
                        if base_st is None:
                            ok = False
                            break
                        for i, (s_, a, bk) in enumerate(words):
                            d = c - T["mem"] - (43 - gap(s_, row_in))
                            self.res.mem_take(s_, d, "R", bk)
                            self.res.stream_take(row_in, base_st + i, diag, gap(s_, row_in) + 1, 43)
                            self.prog.at(d, f"MEM[{s_}]", f"read {a:#x}, {row_in}:{base_st + i}, 0x0")
                        self.res.q_take(qlw, c)
                        self.prog.at(c, f"MXM[{p}].LW", f"lw.f16 {row_in}:{base_st}")
                    if ok:
                        self.res.q_take(qlw, IW)
                        self.prog.at(IW, f"MXM[{p}].LW", "iw.f16")
                        st.update(key=key, iw=IW, buf_free=IW + 1)
                        self.stats["install"] += 1
                        return IW
                    tx.rollback()
            L += 1
        return None

    def abc_acc(self, p, xh, xsafe):
        """ABC on plane p's installed matrix with x, ACC (replace) out, stored; returns (Home, safe)."""
        st = self.plane_state(p)
        row_in, row_out = ("E", "W") if p == 2 else ("W", "E")
        qabc, qacc = 105 + 3 * p, 106 + 3 * p
        gx = gap(xh.slices[0], row_in)
        A = max(st["iw"] + T["iw"], xsafe + T["mem"] + (43 - gx))
        while True:
            C = A + T["abc"]
            if self.res.q_free(qabc, A) and self.res.q_free(qacc, C):
                with Txn(self.res, self.prog, self.alloc) as tx:
                    sx = read_onto(self.prog, self.res, xh, row_in, 43, A, not_before=xsafe)
                    if sx is not None:
                        diag = C + T["acc"] - 2
                        s0 = self.res.find_group(row_out, 4, diag, 3, 34)
                        got = None if s0 is None else write_from(self.prog, self.res, self.alloc, "f32", row_out, 2, C + T["acc"], s0,
                                                                 lambda h, q: True)
                        if got:
                            self.res.q_take(qabc, A)
                            self.res.q_take(qacc, C)
                            self.prog.at(A, f"MXM[{p}].ABC", f"abc.f16 {row_in}:{sx}")
                            self.prog.at(C, f"MXM[{p}].ACC", f"acc.f32 {row_out}:{s0}, replace, 0")
                            st["last_abc"] = max(st["last_abc"], A)
                            self.stats["abc"] += 1
                            return got[0], got[1] + 6
                    tx.rollback()
            A += 1

    def pick_plane(self, key):
        for p in (2, 0):
            if self.plane_state(p)["key"] == key:
                return p, True
        # the plane whose current matrix was used least recently
        return min((0, 2), key=lambda p: self.plane_state(p)["last_abc"]), False

    def matvec(self, key, xh, xsafe, nb=0):
        """A resident block: installed from its install-layout image (cached per plane), then ABC + ACC."""
        sym, row, rows, col, cols = key
        g, base = self.block(*key)
        p, hit = self.pick_plane(("res", key))
        if not hit:
            lws = (rows + 7) // 8
            assert self.install(p, ("res", key), lambda j: [(s_, base + j, 0) for s_ in g], lws, nb) is not None, key
        self.stats["matvec"] += 1
        return self.abc_acc(p, xh, xsafe)

    def matvec_dyn(self, rows, xh, xsafe):
        """Weights from value homes: 8 rows per LW from 16 distinct slices (replicated as needed)."""
        key = ("dyn", tuple((tuple(h.slices), h.addr) for h, _ in rows))
        p, hit = self.pick_plane(key)
        if not hit:
            lws = (len(rows) + 7) // 8
            plan, nb = [], 0
            for j in range(lws):
                group, avoid = [], set()
                for r in range(8 * j, min(len(rows), 8 * j + 8)):
                    h, safe = self.replicas(rows[r], 1, avoid)[0]
                    avoid |= set(h.slices)
                    nb = max(nb, safe)
                    group.append(h)
                # rows beyond the matrix are zero (L1: lanes past the rows are +0): replicas of a zero vector
                zero = self.const_home(np.zeros(VL, np.float16), "f16")
                while len(group) < 8:
                    h, safe = self.replicas(zero, 1, avoid)[0]
                    avoid |= set(h.slices)
                    group.append(h)
                words = []
                for h in group:
                    words += [(h.slices[0], h.addr, (h.addr >> BANK_BIT) & 1), (h.slices[1], h.addr, (h.addr >> BANK_BIT) & 1)]
                plan.append(words)
            assert self.install(p, key, lambda j: plan[j], lws, nb) is not None, key
        self.stats["matvec_dyn"] += 1
        return self.abc_acc(p, xh, xsafe)

    # ---- SXM (stage C)
    SXM_Q = {"shf": {"E": [136, 137], "W": [122, 123]}, "prm": {"E": [138], "W": [124]}, "dst": {"E": [130, 131, 132, 133], "W": [116, 117, 118, 119]}}

    def read_plane(self, h, k, row, arrive_gap, arrive_cycle, not_before=0):
        """Read plane k of home h so it is at arrive_gap on row at arrive_cycle; returns its stream or None."""
        s = h.slices[k]
        g = gap(s, row)
        d = arrive_cycle - T["mem"] - (arrive_gap - g)
        bank = (h.addr >> BANK_BIT) & 1
        if g >= arrive_gap or d < max(0, not_before) or not self.res.mem_free(s, d, "R", bank):
            return None
        diag = d + T["mem"] - g
        st = self.res.find_group(row, 1, diag, g + 1, arrive_gap)
        if st is None:
            return None
        self.res.mem_take(s, d, "R", bank)
        self.res.stream_take(row, st, diag, g + 1, arrive_gap)
        self.prog.at(d, f"MEM[{s}]", f"read {h.addr:#x}, {row}:{st}, 0x0")
        return st

    def store_planes(self, dtype, row, waves):
        """Store the planes of a value, plane k on `row` stream waves[k] = (stream, gap, cycle), into one home
        quad downstream of every plane; returns (Home, safe cycle) or None."""
        width = 4 if dtype == "f32" else 2
        for h, q in _quad_order():
            if True:
                sl = quad_slices(h, q)[:width]
                g = gap(sl[0], row)
                if any(g <= sg for _, sg, _ in waves):
                    continue
                ws = [c + (g - sg) for _, sg, c in waves]
                if not all(self.res.mem_free(sl[k], ws[k], "W", 1) for k in range(width)):
                    continue
                if not all(self.res.stream_free(row, st, c - sg, sg + 1, g) for st, sg, c in waves):
                    continue
                home = Home(sl, self.alloc.words(sl, 1, 1), dtype)
                for k, (st, sg, c) in enumerate(waves):
                    self.res.mem_take(sl[k], ws[k], "W", 1)
                    self.res.stream_take(row, st, c - sg, sg + 1, g)
                    self.prog.at(ws[k], f"MEM[{sl[k]}]", f"write {home.addr:#x}, {row}:{st}, 0x0")
                return home, max(ws) + 6
        return None

    def map_ready(self, side, unit, entries, wide):
        """Load a map into the SXM of `side` (input row) once; returns (map id, ready cycle)."""
        key = (side, tuple(int(e) for e in entries))
        if not hasattr(self, "maps"):
            self.maps, self.map_ids = {}, defaultdict(int)
        if key in self.maps:
            return self.maps[key]
        mid = self.map_ids[side]
        self.map_ids[side] += 1
        assert mid < 16, "16 maps per SXM"
        e = np.asarray(entries, np.uint16)
        lo = self.preload_vec("const", ("maplo", key), "f16", None)      # two words: low bytes, high bits
        self.prog.preload[-1] = ("bytes", ("map", key), lo, [bytes((e & 0xFF).astype(np.uint8)), bytes((e >> 8).astype(np.uint8))])
        queue = self.SXM_Q["prm"][side][0] if wide else self.SXM_Q["dst"][side][0]
        station = 40 if wide else 39
        c = 60
        while True:
            if self.res.q_free(queue, c):
                with Txn(self.res, self.prog, self.alloc) as tx:
                    sts = [self.read_plane(lo, k, side, station, c) for k in range(2 if wide else 1)]
                    if all(x is not None for x in sts):
                        self.res.q_take(queue, c)
                        if wide:
                            self.prog.at(c, self.qname(queue), f"loadmapwide {mid:#x}, {side}:{sts[0]}, {side}:{sts[1]}")
                        else:
                            self.prog.at(c, self.qname(queue), f"loadmap {mid:#x}, {side}:{sts[0]}")
                        self.maps[key] = (mid, c + (T["sxm_cross"] if wide else 1))
                        return self.maps[key]
                    tx.rollback()
            c += 1

    @staticmethod
    def qname(q):
        names = {116: "SXM.W.DST[0]", 117: "SXM.W.DST[1]", 118: "SXM.W.DST[2]", 119: "SXM.W.DST[3]", 122: "SXM.W.SHF[0]", 123: "SXM.W.SHF[1]",
                 124: "SXM.W.PRM", 130: "SXM.E.DST[0]", 131: "SXM.E.DST[1]", 132: "SXM.E.DST[2]", 133: "SXM.E.DST[3]",
                 136: "SXM.E.SHF[0]", 137: "SXM.E.SHF[1]", 138: "SXM.E.PRM"}
        return names[q]

    def turn(self, xh, xsafe, unit, text_fn, pre=None):
        """A per-plane SXM turn-round op (shift, permute): plane k read at gap 40 of the input row, written at
        gap 4 of the other row 20 cycles later, stored. `pre(side)` returns (map id, ready) for permutes."""
        width = xh.width
        c0 = xsafe + T["mem"] + 40
        while True:
            for side in ("E", "W"):
                other = "W" if side == "E" else "E"
                qs = self.SXM_Q[unit][side]
                mid, ready = pre(side) if pre else (None, 0)
                if c0 < ready:
                    continue
                with Txn(self.res, self.prog, self.alloc) as tx:
                    waves, ok, used = [], True, []
                    for k in range(width):
                        c, q = c0 + k // len(qs), qs[k % len(qs)]
                        if not self.res.q_free(q, c):
                            ok = False
                            break
                        st = self.read_plane(xh, k, side, 40, c, not_before=xsafe)
                        if st is None:
                            ok = False
                            break
                        diag = c + T["sxm_cross"] - 4
                        taken = [w[0] for w in waves if w[2] - w[1] == diag]       # same-diagonal planes of this value
                        so = self.res.find_group(other, 1, diag, 5, 34, avoid=taken)
                        if so is None:
                            ok = False
                            break
                        waves.append((so, 4, c + T["sxm_cross"]))
                        used.append((q, c, f"{text_fn(mid)}".format(src=f"{side}:{st}", dst=f"{other}:{so}")))
                    if ok:
                        got = self.store_planes(xh.dtype, other, waves)
                        if got:
                            for q, c, text in used:
                                self.res.q_take(q, c)
                                self.prog.at(c, self.qname(q), text)
                            self.stats[unit] += 1
                            return got
                    tx.rollback()
            c0 += 1
            if c0 > xsafe + 100000:
                raise RuntimeError("sched v0: no feasible SXM turn")

    def shift(self, xh, xsafe, n):
        d, a = ("up", n) if n >= 0 else ("down", -n)
        return self.turn(xh, xsafe, "shf", lambda _m: f"shift {{src}}, {d}, {a:#x}, {{dst}}")

    def permute(self, xh, xsafe, lane_map):
        return self.turn(xh, xsafe, "prm", lambda m: f"permute {{src}}, {m:#x}, {{dst}}",
                         pre=lambda side: self.map_ready(side, "prm", lane_map, True))

    def distribute_first(self, xh, xsafe):
        """Distribute (all-zero map, gap 39, same row) chained into a zero shift that turns it round (gap 40)."""
        width = xh.width
        c0 = xsafe + T["mem"] + 40
        while True:
            for side in ("E", "W"):
                other = "W" if side == "E" else "E"
                mid, ready = self.map_ready(side, "dst", np.zeros(VL, np.int64), False)
                if c0 < ready:
                    continue
                with Txn(self.res, self.prog, self.alloc) as tx:
                    waves, used, ok = [], [], True
                    for k in range(width):
                        t = c0 + k // 2
                        qd, qs = self.SXM_Q["dst"][side][k % 4], self.SXM_Q["shf"][side][k % 2]
                        ts = t + T["sxm"] + 1                    # the distribute's result reaches gap 40 at t + 6
                        if not (self.res.q_free(qd, t) and self.res.q_free(qs, ts)):
                            ok = False
                            break
                        st = self.read_plane(xh, k, side, 39, t, not_before=xsafe)
                        if st is None:
                            ok = False
                            break
                        dd = t + T["sxm"] - 39
                        sm = self.res.find_group(side, 1, dd, 40, 40)
                        diag = ts + T["sxm_cross"] - 4
                        taken = [w[0] for w in waves if w[2] - w[1] == diag]
                        so = self.res.find_group(other, 1, diag, 5, 34, avoid=taken)
                        if sm is None or so is None:
                            ok = False
                            break
                        self.res.stream_take(side, sm, dd, 40, 40)
                        waves.append((so, 4, ts + T["sxm_cross"]))
                        used += [(qd, t, f"distribute {side}:{st}, {mid:#x}, {side}:{sm}"), (qs, ts, f"shift {side}:{sm}, up, 0x0, {other}:{so}")]
                    if ok:
                        got = self.store_planes(xh.dtype, other, waves)
                        if got:
                            for q, c, text in used:
                                self.res.q_take(q, c)
                                self.prog.at(c, self.qname(q), text)
                            self.stats["dst"] += 1
                            return got
                    tx.rollback()
            c0 += 1

    def const_home(self, vals, dtype="f32"):
        key = (dtype, bytes(np.asarray(vals, np.float32 if dtype == "f32" else np.float16).view(np.uint8)))
        if not hasattr(self, "consts"):
            self.consts = {}
        if key not in self.consts:
            self.consts[key] = (self.preload_vec("const", len(self.prog.preload), dtype, np.asarray(vals)), 0)
        return self.consts[key]

    def reduce_bcast(self, kind, x):
        """The fixed sequence of tile_ref.reduce_bcast, in primitive templates."""
        op = "add.f32" if kind == "add" else "max.f32"
        lanes = np.arange(VL)
        p = self.vxm("reduce", [x], "f32", f"reduce.{kind}.f32")
        q = self.permute(*p, np.where(lanes < VL // 16, lanes * 16, VL))
        r = self.vxm("reduce", [q], "f32", f"reduce.{kind}.f32")
        lo = self.vxm("op", [r, self.shift(*r, -16)], "f32", op)
        hi = self.vxm("op", [r, self.shift(*r, 16)], "f32", op)
        m0 = self.const_home((lanes == 0).astype(np.float32))
        m16 = self.const_home((lanes == 16).astype(np.float32))
        zero = self.const_home(np.zeros(VL, np.float32))
        t = self.vxm("select", [lo, self.vxm("select", [hi, zero, m16], "f32", "select.f32"), m0], "f32", "select.f32")
        u = self.distribute_first(*t)
        spread = np.full(VL, VL)
        spread[lanes[::16]] = np.arange(VL // 16)
        w = self.permute(*u, spread)
        return self.distribute_first(*w)

    # ---- KV pools (stage E): layouts by use, runtime slot as host-written address maps, byte scatters
    def pool_setup(self, residents, uses):
        """residents: {sym: (rows, cols, role)}; uses: {sym: set of 'load' | 'matvec' | 'write'}."""
        self.pools, self.runtime = {}, []
        gi = 0
        for sym, (rows, cols, role) in residents.items():
            if role != "state":
                continue
            P = dict(rows=rows, cols=cols, uses=uses.get(sym, set()), ready=0, version=0, v={}, k={})
            chunks = (cols + VL - 1) // VL
            for k in range(chunks):
                if "load" in P["uses"]:                 # value layout: word base + slot of a slice pair
                    h = ("W", "E")[k % 2]
                    q = 8 - (k // 2) % 4
                    pair = quad_slices(h, q)[0:2]
                    base = self.alloc.words(pair, rows, 1)
                    P.setdefault("vsink", {})[k] = self.alloc.words(pair, 1, 1)
                    mh = self.runtime_map(("vmap", sym, k), "E" if h == "W" else "W")
                    P["v"][k] = (pair, base, mh)
                if "matvec" in P["uses"]:               # install layout: both slot blocks in one 16-slice group
                    g = GROUPS[gi % len(GROUPS)]
                    gi += 1
                    bases = {b: self.alloc.words(g, (min(160, rows - b) + 7) // 8, 0) for b in range(0, rows, 160)}
                    sink = self.alloc.words(g, 1, 0)
                    other = "E" if hemi(g[0]) == "W" else "W"
                    maps = [self.runtime_map(("kmap", sym, k, i), other, i) for i in range(8)]
                    P["k"][k] = (g, bases, sink, maps)
            self.pools[sym] = P

    def runtime_map(self, desc, h, k=0):
        """A one-word map the host writes before each step (address in bytes 0..1 of every superlane), in
        slice k of the map quad of hemisphere h (maps read in one cycle use different slices)."""
        sl = quad_slices(h, 10 - (k // 4) % 2)[k % 4]
        home = Home([sl], self.alloc.words([sl], 1, 1), "u8")
        self.runtime.append((desc, home))
        return home

    def map_words(self, slot):
        """The runtime map words of a step that writes pool row `slot`: [(slice, addr, bytes)]. Superlane g of a
        map carries the word address in bytes 16g, 16g + 1: the slot's word for the pair that holds the row and
        for superlanes inside the written lanes, a sink word otherwise (a scatter writes every superlane)."""
        out = []
        for desc, h in self.runtime:
            sym, k = desc[1], desc[2]
            P = self.pools[sym]
            lanes = min(VL, P["cols"] - VL * k)
            if desc[0] == "vmap":
                real, sink = P["v"][k][1] + slot, P["vsink"][k]
                live = True
            else:
                g, bases, sink, _ = P["k"][k]
                b0 = 160 * (slot // 160)
                r = slot - b0
                real, live = bases[b0] + r // 8, desc[3] == r % 8
            word = np.zeros(VL, np.uint8)
            for sg in range(VL // 16):
                a = real if (live and 16 * sg < lanes) else sink
                word[16 * sg], word[16 * sg + 1] = a & 0xFF, a >> 8
            out.append((h.slices[0], h.addr, bytes(word)))
        return out

    def scatter_word(self, src, targets, kb):
        """Byte kb of the f16 value src = (Home, safe) into every target (lo slice, hi slice, map Home);
        the targets are in one hemisphere and src in the other. Returns the last scatter cycle."""
        h, safe = src
        th = hemi(targets[0][0])
        row = "W" if th == "W" else "E"                 # targets downstream on this row
        Gs = [gap(lo, row) for lo, _, _ in targets]
        Gmin, Gmax = min(Gs), max(Gs)
        g_src = gap(h.slices[0], row)
        t0 = safe + T["mem"] + (Gmin - g_src)
        while True:
            with Txn(self.res, self.prog, self.alloc) as tx:
                ok = all(self.res.mem_free(x, t0 + (G - Gmin), p_, b_) for (lo, hi, _), G in zip(targets, Gs)
                         for x in (lo, hi) for p_, b_ in (("W", 1), ("R", 0), ("R", 1), ("W", 0)))
                s0 = read_onto(self.prog, self.res, h, row, Gmax, t0 + (Gmax - Gmin), not_before=safe) if ok else None
                if s0 is not None:
                    done = []
                    for (lo, hi, mh), G in zip(targets, Gs):
                        t = t0 + (G - Gmin)
                        sm = self.read_plane(mh, 0, row, G, t)
                        if sm is None:
                            ok = False
                            break
                        done.append((lo, hi, sm, t))
                    if ok:
                        for lo, hi, sm, t in done:
                            for x, st in ((lo, s0), (hi, s0 + 1)):
                                self.res.mem_take(x, t, "W", 1)
                                self.res.mem_take(x, t, "R", 1)
                                self.prog.at(t, f"MEM[{x}]", f"scatter {row}:{st}, {row}:{sm}, {kb:#x}, 0x0")
                        self.stats["scatter"] += 2 * len(done)
                        return max(t for *_, t in done)
                tx.rollback()
            t0 += 1

    def write_row(self, src, sym, col, lanes):
        P = self.pools[sym]
        k = col // VL
        th = None
        jobs = []
        if k in P["v"]:
            pair, base, mh = P["v"][k]
            jobs.append([(pair[0], pair[1], mh)])
        if k in P["k"]:
            g, bases, sink, maps = P["k"][k]
            jobs.append([(g[2 * i], g[2 * i + 1], maps[i]) for i in range(8)])
        last = 0
        for targets in jobs:
            th = hemi(targets[0][0])
            v = src
            if hemi(v[0].slices[0]) == th:              # the source must be upstream of the targets
                v = self.move(*v)
            for kb in range(16):
                last = max(last, self.scatter_word(v, targets, kb))
        P["ready"] = max(P["ready"], last + 6)
        P["version"] += 1

    def pool_load(self, sym, row, col):
        P = self.pools[sym]
        pair, base, _ = P["v"][col // VL]
        return Home(list(pair), base + row, "f16"), P["ready"]

    def pool_matvec(self, key, xh, xsafe):
        sym, row, rows, col, cols = key
        P = self.pools[sym]
        g, bases, sink, maps = P["k"][col // VL]
        base = bases[row]
        ckey = ("pool", key, P["version"])
        p, hit = self.pick_plane(ckey)
        if not hit:
            assert self.install(p, ckey, lambda j: [(s_, base + j, 0) for s_ in g], (rows + 7) // 8, P["ready"]) is not None, ckey
        self.stats["matvec"] += 1
        return self.abc_acc(p, xh, max(xsafe, P["ready"]))

    # ---- the L1 walk
    def run(self, module_text, func="tile"):
        from mlir import ir
        from tspc.tile_interp import _dense, _int, _sym
        self.args, self.results = [], []
        with ir.Context() as ctx:
            ctx.allow_unregistered_dialects = True
            m = ir.Module.parse(module_text)
            fn = next(op for op in m.body.operations if op.operation.name == "func.func"
                      and str(op.attributes["sym_name"]).strip('"') == func)
            block = fn.regions[0].blocks[0]
            residents, uses = {}, defaultdict(set)
            for op in m.body.operations:
                if op.operation.name == "tsp_tile.resident":
                    t = str(op.attributes["type"])
                    dims = [int(x) for x in t[t.index("<") + 1:t.index(">")].split("x")[:-1]]
                    rows, cols = (dims[0], dims[1]) if len(dims) == 2 else (1, dims[0])
                    residents[str(op.attributes["sym_name"]).strip('"')] = (rows, cols, str(op.attributes["role"]).strip('"'))
            for op in block.operations:
                n = op.operation.name
                if n in ("tsp_tile.load", "tsp_tile.matvec", "tsp_tile.write_row"):
                    sym = _sym(op, "table" if n != "tsp_tile.matvec" else "weight")
                    uses[sym].add({"tsp_tile.load": "load", "tsp_tile.matvec": "matvec", "tsp_tile.write_row": "write"}[n])
            self.pool_setup(residents, uses)
            for i, a in enumerate(block.arguments):
                t = str(a.type)
                if t.startswith("vector"):
                    dt = "f16" if "xf16>" in t else "f32"
                    h = self.preload_vec("arg", i, dt, None)
                    self.homes[a] = (h, 0)
                    self.args.append((i, h))
                else:
                    self.args.append((i, None))       # runtime scalars (the KV write slot): stage E
            self.trace = []            # (L1 op index, name, the cycle its result is safe to read): profiling only
            for op in block.operations:
                name = op.operation.name
                ins = [self.homes[o] for o in op.operands if o in self.homes]
                rt = str(op.results[0].type) if len(op.results) else ""
                odt = "f16" if "xf16>" in rt else "f32"
                if name == "arith.constant":
                    vals = _dense(op.attributes["value"], rt)
                    if vals.dtype == bool:
                        vals = np.where(vals, np.float32(1.0), np.float32(0.0))
                        odt = "f32"
                    self.homes[op.results[0]] = (self.preload_vec("const", len(self.prog.preload), odt, vals), 0)
                elif name == "tsp_tile.load" and _sym(op, "table") in self.pools:
                    self.homes[op.results[0]] = self.pool_load(_sym(op, "table"), _int(op, "row"), _int(op, "col"))
                elif name == "tsp_tile.write_row":
                    self.write_row(self.homes[op.operands[0]], _sym(op, "table"), _int(op, "col"), _int(op, "lanes"))
                elif name == "tsp_tile.matvec" and _sym(op, "weight") in self.pools:
                    key = (_sym(op, "weight"), _int(op, "row"), _int(op, "rows"), _int(op, "col"), _int(op, "cols"))
                    self.homes[op.results[0]] = self.pool_matvec(key, *ins[0])
                elif name == "tsp_tile.load":
                    key = (_sym(op, "table"), _int(op, "row"), _int(op, "col"), _int(op, "lanes"), odt)
                    if key not in self.vecs:
                        self.vecs[key] = self.preload_vec("vec", key, odt, None)
                    self.homes[op.results[0]] = (self.vecs[key], 0)
                elif name == "tsp_tile.matvec":
                    key = (_sym(op, "weight"), _int(op, "row"), _int(op, "rows"), _int(op, "col"), _int(op, "cols"))
                    self.homes[op.results[0]] = self.matvec(key, *ins[0])
                elif name == "tsp_tile.matvec_dyn":
                    *rows, x = [self.homes[o] for o in op.operands]
                    self.homes[op.results[0]] = self.matvec_dyn(rows, *x)
                elif name in VXM_TEXT:
                    mn = f"{VXM_TEXT[name]}.f32"
                    if name == "arith.select":                     # select(cond, a, b) -> select a, b, mask=cond
                        ins = [ins[1], ins[2], ins[0]]
                    self.homes[op.results[0]] = self.vxm(name, ins, odt, mn)
                elif name == "tsp_tile.shift":
                    self.homes[op.results[0]] = self.shift(*ins[0], _int(op, "by"))
                elif name == "tsp_tile.reduce":
                    k = str(op.attributes["kind"]).strip('"')
                    self.homes[op.results[0]] = self.vxm(name, ins, odt, f"reduce.{k}.f32")
                elif name == "tsp_tile.reduce_bcast":
                    self.homes[op.results[0]] = self.reduce_bcast(str(op.attributes["kind"]).strip('"'), ins[0])
                elif name == "tsp_tile.permute":
                    m = [int(x) for x in str(op.attributes["map"]).split(":")[1].strip(" >").split(",")]
                    self.homes[op.results[0]] = self.permute(*ins[0], m)
                elif name == "tsp_tile.distribute_first":
                    self.homes[op.results[0]] = self.distribute_first(*ins[0])
                elif name == "arith.truncf":
                    self.homes[op.results[0]] = self.vxm(name, ins, "f16", "conv_f32_f16.f32")
                elif name == "arith.extf":
                    self.homes[op.results[0]] = self.vxm(name, ins, "f32", "conv_f16_f32.f16")
                elif name == "func.return":
                    self.results = [self.homes[o][0] for o in op.operands]
                else:
                    raise NotImplementedError(f"sched v0: {name}")
                if len(op.results) and op.results[0] in self.homes:
                    self.trace.append((len(self.trace), name, self.homes[op.results[0]][1]))
                else:
                    self.trace.append((len(self.trace), name, self.prog.last))
        return self.prog
