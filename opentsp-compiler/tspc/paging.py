"""Instruction-text paging for scheduled tspc programs, with OpenTSP's pager (`opentsp_tools.pager`) as a library.

A queue's instruction queue holds icu.iq_depth / 4 units (320 on `ref`); a longer queue must fetch the rest of its
text from SRAM (`ifetchm` on MEM queues, `ifetch` from a stream pair elsewhere). The pager plans those fetches
against the program's own resource use, which it reads from a `sched.Tracker`; `tracker_of` rebuilds one from the
reservations of `tspc.sched.Resources`. Text blocks go in the words above the scheduler's allocations (`regions`).

`page(scheduler)` returns (ots text with externs, [(slice, addr, bytes)] text words the host writes before the run).
"""
from opentsp_tools import pager, profile, refasm
from opentsp_tools import sched as tsched

TSP = refasm.load()


def tracker_of(res, p):
    t = tsched.Tracker(p)
    for (s, c), use in res.mem.items():
        for path, bank in use.items():
            t.slots.setdefault((s, c), set()).add((path, 0))
            t.banks.setdefault((s, c, 0), {})[path] = bank
    for q, c in res.queue:
        t.slots.setdefault((q, c), set()).add("insn")
    n = 0
    for (row, st, diag), spans in res.streams.items():
        for lo, hi in spans:
            n += 1
            w = (row, st, lo - 1, diag + lo - 1)
            if w not in t.writes:
                t.write(row, st, lo - 1, diag + lo - 1, f"v{n}")
            t.read(row, st, hi, diag + hi, t.writes[w])
    return t


def page(s, profile_name="ref"):
    """Page the program of scheduler `s` (after `s.run`)."""
    p = profile.load(profile_name)
    prog = s.prog
    entries = [(c, TSP.queue_id(q), text) for c in sorted(prog.bundles) for q, text in prog.bundles[c]]
    view = pager.CycleView(entries, [])
    regions = {sl: (max(s.alloc.next[(sl, 1)], 7168), 8192) for sl in range(88)}
    view2, blocks, externs = pager.page(view, p, tracker_of(s.res, p), regions=regions)
    words = [(sl, addr, data) for b in blocks for _, sl, addr, data in b.tensors]
    return view2.program(p).text(), words, len(blocks)
