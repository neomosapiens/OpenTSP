# SPDX-License-Identifier: Apache-2.0
"""A loop scheduler for one stage: one set of initial queue images that runs between two restarts of the chip.

Every operation covers n vectors and is emitted as hardware loops (AGT loops on the MEM queues, Repeat elsewhere). `Stage.place`
puts an operation at the first cycle at which its operands are ready and no queue, SRAM port, SRAM bank or stream register is
taken twice. All latencies and stations come from the profile. A schedule that cannot be placed is an error here, never a
silent delay in the machine.
"""
import collections
import os
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "opentsp-sw-toolchain", "python"))

from opentsp_tools import refasm, stations                                              # noqa: E402
from opentsp_tools.profile import Profile                                               # noqa: E402
from opentsp_tools.stations import ScheduleError                                        # noqa: E402

PROFILE = Profile(os.path.join("..", "..", "opentsp-fpga", "config", "tang138k"))
VXM = tuple(range(88, 104))
ABC, ACC, IWS = 105, 106, 104
RX, TX = {"E": 128, "W": 142}, {"W": 126, "E": 140}       # the queue whose station is on that stream row
DST, SHF, PRM = (116, 117, 118, 119), (122, 123), (124,)  # west SXM: reads row W, turns onto row E
DIAGONALS = 64                                            # diagonals of a stream that the prototype tells apart
CYCLES = 1 << 20                                          # of a stage, at most
SWEEP = 6000                                              # cycles searched for a free slot before giving up
_text = {}


def encode(queue, text):
    """The instruction units of one instruction on a queue, by the reference assembler."""
    asm = refasm.load()
    name = asm.queue_name(queue)
    key = (name.split("[")[0], text)
    if key not in _text:
        config = text.split()[0] in ("countdown", "step", "streamstep", "iterations", "repeat")
        lead = {True: "read 0x0, E:0, 0x0", False: "sync"}[queue < 88] if config else None
        lines = ([lead] if lead else []) + [text]
        source = ".arch opentsp-tsa\n.profile tang138k\n.section text\n" + "".join(
            f"bundle @cycle={i} {{\n  {name}: {x}\n}}\n" for i, x in enumerate(lines))
        _, program = asm.assemble(source, config=PROFILE.path)
        _text[key] = asm.word_units(program.records[-1][3])
    return _text[key]


def nop(n):
    out = []
    while n > 0:
        k = min(n, 65535)
        out.append(k)
        n -= k
    return out


def gap(queue, row, kind):
    return stations.need_gap(PROFILE, queue, row, kind)


def delay(op):
    return PROFILE.timing(op)[0]


@dataclass(frozen=True)
class Arr:
    """n vectors: plane k of vector i is word base + i of slices[k]."""
    slices: tuple
    base: int
    n: int

    def ref(self, start=0, *levels):
        """Vectors start + sum of i_k * stride_k, inner level first; levels are (stride, count)."""
        return Ref(self, start, levels or ((1, self.n - start),))

    def part(self, start, n):
        return Arr(self.slices, self.base + start, n)

    def planes(self, *k):
        return Arr(tuple(self.slices[i] for i in k), self.base, self.n)


@dataclass(frozen=True)
class Ref:
    arr: Arr
    start: int
    levels: tuple

    def index(self):
        out = [self.start]
        for stride, count in self.levels:
            out = [a + i * stride for i in range(count) for a in out]
        return out


def ref(x):
    return x if isinstance(x, Ref) else x.ref()


def agt(levels, period):
    """The configuration records of a loop nest with a constant reference period."""
    levels = [lv for lv in levels if lv[1] > 1]
    out, back = [], 0
    for i, (stride, count) in enumerate(levels):
        if i == 0 and period > 1:
            out.append(f"countdown {period - 1:#x}")
        out.append(f"step {stride - back:#x}" if stride >= back else f"step {(stride - back) & 0xffff:#x}")
        if count != 2:
            out.append(f"iterations {count:#x}")
        back += stride * (count - 1)
    if len(levels) > 4:
        raise ScheduleError("more than four loop levels")
    return out


@dataclass
class Value:
    """A stream group: written at gap `gap`, on diagonal cycle - gap = `diag` (relative to the operation's cycle)."""
    row: str
    width: int
    gap: int
    diag: int
    last: int
    n: int
    period: int
    streams: range
    early: int                                 # cycles before `gap` on the diagonal at which its writer dispatches
    base: int = None


@dataclass
class Op:
    """One operation being placed: relative cycles, fixed by the first of its instructions."""
    units: list = field(default_factory=list)      # (queues, cycle, text(queue) -> str, n, period)
    refs: list = field(default_factory=list)       # (slice, path, cycle, Ref, period, value, plane)
    values: list = field(default_factory=list)

    def value(self, row, width, g, cycle, n, period=1, streams=range(32), op="read"):
        """The value that instruction `op` commits at gap g in `cycle`."""
        v = Value(row, width, g, cycle - g, g, n, period, streams, delay(op))
        self.values.append(v)
        return v

    def meet(self, v, queue):
        """The cycle at which `queue` reads value v."""
        g = gap(queue, v.row, "read")
        if g <= v.gap:
            raise ScheduleError(f"queue {queue} is not downstream of gap {v.gap} on row {v.row}")
        v.last = max(v.last, g)
        return v.diag + g

    def read(self, r, row, queue, cycle, period=1, plane_step=0, v=None, first=0):
        """Read every plane of r on `row` to meet `queue` at `cycle` (plane k plane_step cycles later)."""
        r = ref(r)
        n = len(r.index())
        for k, s in enumerate(r.arr.slices):
            g = gap(s, row, "write")
            c = cycle + k * plane_step - (gap(queue, row, "read") - g)
            if v is None or plane_step:
                w = self.value(row, 1 if plane_step else len(r.arr.slices), g, c, n, period)
                if not plane_step:
                    v = w
            else:
                w = v
                w.gap = min(w.gap, g)
            w.last = max(w.last, gap(queue, row, "read"))
            self.refs.append((s, "R", c - delay("read"), r, period, w, 0 if plane_step else k + first))
        return v

    def write(self, v, r, period=None, planes=None):
        r = ref(r)
        for k, s in enumerate(r.arr.slices):
            self.refs.append((s, "W", self.meet(v, s), r, period or v.period, v, k if planes is None else planes[k]))

    def unit(self, queues, cycle, text, n, period=1):
        self.units.append((queues, cycle, text, n, period))


class Stage:
    def __init__(self, name):
        self.name = name
        self.text = collections.defaultdict(dict)           # queue -> {cycle: instruction}
        self.busy = collections.defaultdict(list)           # queue, or (slice, path) -> [(first, last)]
        self.bank = {}                                      # (slice, cycle, path) -> bank
        self.srf = collections.defaultdict(list)            # (row, stream, diagonal) -> [(gap, last gap, early)]
        self.written, self.read = {}, {}                    # (slice, word) -> first readable cycle, last read cycle
        self.host_in, self.host_out = [], []                # (cycle, vectors, descriptor)
        self.streamed = {}                                  # queue -> units of its initial image, when text is fetched
        self.fetch_cycles = {}                              # issue date -> owner of the shared fetch port
        self.vector_ops = 0
        self.ports = []                                     # (kind, cycle, row, stream, gap), one per vector access
        self.end = 0

    # -- queues
    def reserve_fetch(self, queue, cycle):
        if cycle in self.fetch_cycles:
            other = self.fetch_cycles[cycle]
            raise ScheduleError(f"{self.name}: simultaneous Ifetch on queues {other} and {queue} at cycle {cycle}")
        self.fetch_cycles[cycle] = queue

    def free(self, key, first, last):
        return all(b < first or a > last for a, b in self.busy[key])

    def take(self, key, first, last):
        if not self.free(key, first, last):
            raise ScheduleError(f"{self.name}: {key} is busy in {first}..{last}")
        self.busy[key].append((first, last))

    def put(self, queue, cycle, text):
        if cycle in self.text[queue] or cycle < 0:
            raise ScheduleError(f"{self.name}: queue {queue} cycle {cycle}: {text}")
        self.text[queue][cycle] = text

    def repeat(self, queue, cycle, text, n, period=1):
        """n issues of an instruction, `period` cycles apart (1 to 16)."""
        self.put(queue, cycle, text)
        last, n = cycle, n - 1
        while n:
            k = min(n, 4095)
            self.put(queue, last + 1, f"repeat {k:#x}, {period - 1:#x}")
            last, n = last + k * period, n - k
        return last

    # -- placement
    @staticmethod
    def _apart(first, second, diagonals=0):
        """Whether every read of value `first` precedes the dispatch of the writer of `second`, which lies downstream on the same
        diagonal or `diagonals` cycles behind it. The prototype keeps a diagonal in one memory word and may store a result long
        before its commit cycle, so the older value must not be needed any more by then."""
        return first[1] < second[0] - second[2] + diagonals

    def _clear(self, key, new, mine):
        row, s, d = key
        for away in (-DIAGONALS, 0, DIAGONALS):
            for table in (self.srf, mine):
                for old in table.get((row, s, d + away), ()):
                    if not ((away <= 0 and self._apart(old, new, -away)) or (away >= 0 and self._apart(new, old, away))):
                        return False
        return True

    def _streams(self, op, t):
        """A stream group for every value of the operation at cycle t, or None."""
        mine, bases = {}, []
        for v in op.values:
            cells = [t + v.diag + i * v.period for i in range(v.n)]
            for s in range(v.streams.start, v.streams.stop, v.width):
                keys = [(v.row, s + k, d) for d in cells for k in range(v.width)]
                if all(self._clear(key, (v.gap, v.last, v.early), mine) for key in keys):
                    break
            else:
                return None
            for key in keys:
                mine.setdefault(key, []).append((v.gap, v.last, v.early))
            bases.append(s)
        for key, used in mine.items():
            self.srf[key] += used
        return bases

    def _queue(self, t, queues, cycle, n, period):
        for q in queues:
            if self.free(q, t + cycle, t + cycle + max((n - 1) * period, 1 if n > 1 else 0)):
                return q
        return None

    def place(self, op, at=0):
        plan = []
        for s, path, c, r, period, v, k in op.refs:
            words = [r.arr.base + i for i in r.index()]
            records = agt(r.levels, period)
            tail = period - 1 if len(words) > 1 else 0
            plan.append((s, path, c, words, records, tail, period))
            for i, w in enumerate(words):                   # data dependences
                if path == "R":
                    at = max(at, self.written.get((s, w), 0) - c - i * period)
                else:
                    at = max(at, self.written.get((s, w), 0) - c - i * period, self.read.get((s, w), -1) + 1 - c - i * period)
            at = max(at, -c)
        for _, c, _, _, _ in op.units:
            at = max(at, -c)
        self._alone(plan)
        for t in range(at, at + SWEEP):
            queues = [self._queue(t, q, c, n, p) for q, c, _, n, p in op.units]
            if None in queues or not self._memory(t, plan):
                continue
            bases = self._streams(op, t)
            if bases is None:
                continue
            return self._commit(op, plan, t, queues, bases)
        raise ScheduleError(f"{self.name}: no slot in {at}..{at + SWEEP}")

    def _alone(self, plan):
        """The references of one operation against each other: their cycles are fixed, so a clash is an error."""
        for i, (s, path, c, words, records, tail, period) in enumerate(plan):
            last = c + (len(words) - 1) * period
            for s2, path2, c2, words2, records2, tail2, period2 in plan[:i]:
                if s != s2:
                    continue
                same_path = path == path2 and c <= c2 + (len(words2) - 1) * period2 + tail2 and c2 <= last + tail
                at = {c + j * period: PROFILE.bank(w) for j, w in enumerate(words)}
                if (same_path or (c <= c2 + len(records2) and c2 <= c + len(records)) or path != path2
                        and any(at.get(c2 + j * period2) == PROFILE.bank(w) for j, w in enumerate(words2))):
                    raise ScheduleError(f"{self.name}: slice {s} is used twice at once by one operation")

    def _memory(self, t, plan):
        for s, path, c, words, records, tail, period in plan:
            first, last = t + c, t + c + (len(words) - 1) * period
            if not self.free((s, path), first, last + tail) or not self.free(s, first, first + len(records)):
                return False
            other = "W" if path == "R" else "R"
            for i, w in enumerate(words):
                if self.bank.get((s, first + i * period, other)) == PROFILE.bank(w):
                    return False
        return True

    def _commit(self, op, plan, t, queues, bases):
        for v, s in zip(op.values, bases):
            v.base = s
        end = t
        for (qs, c, text, n, p), q in zip(op.units, queues):
            last = self.repeat(q, t + c, text(q), n, p)
            self.take(q, t + c, max(last, t + c + (n > 1)))
            self.vector_ops += n if q in VXM else 0
            end = max(end, last)
        for (s, path, c, r, _, v, k), (_, _, _, words, records, tail, period) in zip(op.refs, plan):
            first = t + c
            self.put(s, first, f"{'read' if path == 'R' else 'write'} {words[0]:#x}, {v.row}:{v.base + k}, 0x0")
            for i, x in enumerate(records):
                self.put(s, first + 1 + i, x)
            self.take(s, first, first + len(records))
            last = first + (len(words) - 1) * period
            self.take((s, path), first, last + tail)
            g = gap(s, v.row, "write" if path == "R" else "read")
            for i, w in enumerate(words):
                at = first + i * period
                self.bank[(s, at, path)] = PROFILE.bank(w)
                if path == "R":
                    self.read[(s, w)] = max(self.read.get((s, w), -1), at)
                    self.ports.append(("w", at + delay("read"), v.row, v.base + k, g))
                else:
                    self.written[(s, w)] = at + 1
                    self.ports.append(("r", at, v.row, v.base + k, g))
            end = max(end, last)
        self.end = max(self.end, end)
        return t

    # -- the image
    def image(self):
        if self.end >= CYCLES:
            raise ScheduleError(f"{self.name}: {self.end} cycles, and the prototype counts fewer than {CYCLES}")
        out = {}
        for q, lines in sorted(self.text.items()):
            units, prev = [], -1
            for c in sorted(lines):
                held = lines[c].startswith("repeat") and lines.get(prev, "").startswith("repeat")
                units += ([] if held else nop(c - prev - 1)) + encode(q, lines[c])     # a running Repeat holds the next one back
                prev = c
            out[q] = units
        if set(out) & set(self.streamed):
            raise ScheduleError(f"{self.name}: queues {set(out) & set(self.streamed)} have both fixed and fetched text")
        out.update(self.streamed)
        limit = PROFILE.icu["iq_depth"] // 4
        for q, u in out.items():
            if len(u) > limit:
                raise ScheduleError(f"{self.name}: queue {q} holds {len(u)} units, at most {limit} fit")
        return out
