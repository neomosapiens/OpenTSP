"""The C++ L3 (compiler/tools/tspc-sched) behind the interface of the Python prototype (`tspc.sched.Scheduler`), so
the harnesses run either: `Scheduler(tspc_sched, ots_asm).run(l1)` returns a program with `preload` and `last`; the
scheduler has `args`, `results`, `pools`, `runtime`, `stats`, `map_words(slot)`, and `paged()` gives what
`tspc.paging.page` gives for the Python one: (ots text, [(slice, addr, bytes)] text words, number of blocks).
"""
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np

from tspc import sched as py

DT = {"f32": np.float32, "f16": np.float16, "e4m3": np.uint8, "i8": np.int8, "i32": np.int32}


def _home(j):
    return py.Home(list(j["slices"]), j["addr"], j["dtype"])


@dataclass
class Program:
    preload: list = field(default_factory=list)
    last: int = 0
    instructions: int = 0
    text: str = ""


class Scheduler:
    def __init__(self, tspc_sched=None, ots_asm=None, paged=True, extra=()):
        self.tool, self.ots_asm, self.paging = tspc_sched, ots_asm, paged and ots_asm is not None
        self.extra = list(extra)

    def run(self, module_text):
        with tempfile.TemporaryDirectory() as d:
            src, ots, man = (os.path.join(d, n) for n in ("l1.mlir", "p.ots", "m.json"))
            open(src, "w").write(module_text)
            cmd = [self.tool, src, "-o", ots, "--manifest", man] + self.extra
            cmd += ["--ots-asm", self.ots_asm] if self.paging else ["--unpaged"]
            subprocess.run(cmd, check=True)
            text, m = open(ots).read(), json.load(open(man))
        self.load(m)
        self.prog.text = text
        return self.prog

    @classmethod
    def view(cls, m):
        """A chip of a system manifest, without a tool."""
        return cls().load(m)

    def load(self, m):
        """This view from a chip's manifest (the single-chip one, or one entry of a system manifest's `chip`)."""
        self.manifest = m
        self.args = [(a["index"], None if a["home"] is None else _home(a["home"])) for a in m["args"]]
        self.results = [_home(h) for h in m["results"]]
        self.stats = m["stats"]
        self.timing = m.get("timing", {})
        prog = Program(last=m["last"], instructions=m["instructions"])
        for p in m["preload"]:
            k = p["kind"]
            if k == "const":
                h = _home(p["home"])
                prog.preload.append(("const", None, h, np.frombuffer(bytes.fromhex(p["hex"]), DT[h.dtype]).copy()))
            elif k == "bytes":
                prog.preload.append(("bytes", None, _home(p["home"]), [bytes.fromhex(x) for x in p["planes"]]))
            elif k == "vec":
                h = _home(p["home"])
                prog.preload.append(("vec", (p["sym"], p["row"], p["col"], p["lanes"], h.dtype), h, None))
            elif k == "block":
                prog.preload.append(("block", (p["sym"], p["row"], p["rows"], p["col"], p["cols"], p.get("dtype", "f16")), (p["group"], p["base"]), None))
            elif k == "arg":
                prog.preload.append(("arg", p["index"], _home(p["home"]), None))
        self.spools = {P["sym"]: P for P in m.get("spools", [])}
        self.pools = {}
        for P in m["pools"]:
            v = {int(k): (pv["pair"], pv["base"], _home(pv["map"])) for k, pv in P["v"].items()}
            kk = {int(k): (pk["group"], {int(b): base for b, base in pk["bases"].items()}, pk["sink"], [_home(x) for x in pk["maps"]])
                  for k, pk in P["k"].items()}
            self.pools[P["sym"]] = dict(rows=P["rows"], cols=P["cols"], v=v, k=kk,
                                        vsink={int(k): pv["sink"] for k, pv in P["v"].items()})
        self.runtime, self.runtime_rows, self.runtime_args, self.gmaps = [], [], [], []
        self.slot_spans = dict(m.get("slot_spans", {}))
        for r in m["runtime"]:
            if r["kind"] == "gmap":
                self.gmaps.append((r["sym"], r["base"], r["stride"], r["arg"], _home(r["home"])))
                continue
            desc = ("vmap", r["sym"], r["chunk"]) if r["kind"] == "vmap" else ("kmap", r["sym"], r["chunk"], r["lane"])
            self.runtime.append((desc, _home(r["home"])))
            self.runtime_rows.append(r.get("row", 0))
            self.runtime_args.append(r.get("arg"))
        self.prog = prog
        return self

    def gmap_words(self, args):
        """Runtime gather map words: [(slice, addr, bytes)] encoding base + int(args[arg]) * stride."""
        if not self.gmaps:
            return []
        from tspc import tile_ref
        VL, out = tile_ref.VL, []
        for _sym, base, stride, arg, h in self.gmaps:
            a = base + int(args[arg]) * stride
            word = np.zeros(VL, np.uint8)
            lo, hi = a & 0xFF, (a >> 8) & 0xFF
            for sg in range(VL // 16):
                word[16 * sg], word[16 * sg + 1] = lo, hi
            out.append((h.slices[0], h.addr, bytes(word)))
        return out

    def map_words(self, slots, slot_spans=None, *, args=None):
        """Encode the scatter addresses for live wave rows. A None slot sends that row's writes to the sink.

        Use the compiled address argument when available. Older manifests and callers that supply only slots
        use slots[row] as the pool address.
        """
        if not isinstance(slots, (list, tuple)):
            slots = [slots]
        from tspc import machine, tile_ref
        VL, out, BR = tile_ref.VL, [], machine.get().f16_rows
        spans = slot_spans if slot_spans is not None else getattr(self, "slot_spans", {})
        for (desc, h), row, arg in zip(self.runtime, self.runtime_rows, self.runtime_args):
            slot = slots[row] if row < len(slots) else None
            if slot is not None and slot >= 0 and arg is not None and args is not None:
                slot = int(args[arg])
            sym, k = desc[1], desc[2]
            P = self.pools[sym]
            lanes = min(VL, P["cols"] - VL * k)
            s0, cnt = spans.get(sym, (0, P["rows"]))
            loc_slot = (slot - s0) if (slot is not None and s0 <= slot < s0 + cnt) else None
            if desc[0] == "vmap":
                sink = P["vsink"][k]
                real, live = (P["v"][k][1] + loc_slot, True) if loc_slot is not None else (sink, False)
            else:
                g, bases, sink, _ = P["k"][k]
                if loc_slot is None:
                    real, live = sink, False
                else:
                    b0 = BR * (loc_slot // BR)
                    r = loc_slot - b0
                    real, live = bases[b0] + r // 8, desc[3] == r % 8
            word = np.zeros(VL, np.uint8)
            for sg in range(VL // 16):
                a = real if (live and 16 * sg < lanes) else sink
                word[16 * sg], word[16 * sg + 1] = a & 0xFF, a >> 8
            out.append((h.slices[0], h.addr, bytes(word)))
        return out

    def paged(self):
        m = self.manifest
        words = [(w["slice"], w["addr"], bytes.fromhex(w["hex"])) for w in m.get("text_words", [])]
        return self.prog.text, words, m.get("text_blocks", 0)
