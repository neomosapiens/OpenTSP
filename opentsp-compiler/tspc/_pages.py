"""Rebuild the whole program of a chip from what is loaded on it: the initial image and the text pages in SRAM."""

from collections import defaultdict
from pathlib import Path
import re
import subprocess
import tempfile

_BUNDLE = re.compile(r"bundle @cycle=(\d+)")
_FETCH_LOCAL = re.compile(r"ifetchm 0x([0-9a-fA-F]+)$")
_FETCH = re.compile(r"ifetch ([EW]):(\d+)$")
_READ = re.compile(r"read 0x([0-9a-fA-F]+), ([EW]):(\d+)")


def _instructions(listing):
    """Yield `(cycle, queue name, instruction)`."""
    cycle = None
    for line in listing.splitlines():
        line = line.strip()
        bundle = _BUNDLE.match(line)
        if bundle:
            cycle = int(bundle[1])
        elif cycle is not None and line and line != "}":
            queue, _, instruction = line.partition(": ")
            yield cycle, queue, instruction


def _parse_int_field(word, key):
    val = word.get(key)
    if type(val) is not int:
        raise ValueError(f"malformed text word {key}: {val!r}")
    if val < 0:
        raise ValueError(f"negative text word {key}: {val}")
    return val


def decode_program(ots, text_words, machine, assembler):
    """The listing of every instruction that the chip runs, its fetches included.

    `text_words` are the manifest's records of slice, address and bytes. Each queue (including MEM queues)
    is followed in exact per-queue issue order through both local `ifetchm` and streamed `ifetch` fetches.
    A streamed `ifetch` is only consumed once no strictly closer upstream MEM queue can still reveal a read
    on the same propagation diagonal. Raises ValueError when a fetch has no page, a page is never fetched,
    a text word is malformed or conflicting, or the text does not decode.
    """
    vlanes = machine.vlanes
    fetch_bytes = 4 * machine.raw["fetch_block"]
    if type(vlanes) is not int or vlanes <= 0 or type(fetch_bytes) is not int or fetch_bytes <= 0 or fetch_bytes % vlanes != 0:
        raise ValueError("invalid machine fetch geometry")
    per_fetch = fetch_bytes // vlanes

    words = {}
    for word in text_words:
        if not isinstance(word, dict) or not {"slice", "addr", "hex"}.issubset(word):
            raise ValueError("malformed text word entry")
        slice_id = _parse_int_field(word, "slice")
        addr = _parse_int_field(word, "addr")
        raw_hex = word["hex"]
        if not isinstance(raw_hex, str) or not raw_hex:
            raise ValueError(f"malformed text word hex at slice {slice_id} address {addr:#x}")
        try:
            data = bytes.fromhex(raw_hex)
        except ValueError as exc:
            raise ValueError(f"invalid hex at slice {slice_id} address {addr:#x}") from exc
        if not data or len(data) % vlanes != 0:
            raise ValueError(f"misaligned text word bytes at slice {slice_id} address {addr:#x}")
        for i in range(0, len(data), vlanes):
            slot = (slice_id, addr + i // vlanes)
            chunk = data[i : i + vlanes]
            if words.setdefault(slot, chunk) != chunk:
                raise ValueError(f"two texts at slice {slice_id} address {addr:#x}")

    ids = {name: number for number, name, *_ in machine.raw["queues"]}
    names_by_id = {number: name for number, name, *_ in machine.raw["queues"]}
    gaps = {name: {"E": e, "W": w} for _, name, e, _, w, _ in machine.raw["queues"]}
    unused = set(words)
    latency = machine.timing["read"][0]

    def assembler_run(*args):
        done = subprocess.run([str(assembler), *map(str, args)], capture_output=True, text=True)
        if done.returncode and not done.stdout:
            raise ValueError(f"ots-asm {args[0]}: {done.stderr[-1000:]}")
        return done.stdout

    with tempfile.TemporaryDirectory(prefix="tspc-pages-") as work:
        image = Path(work) / "units.txt"

        def listing(queues):
            image.write_text("".join(f"Q {q:x} {' '.join(units[q])}\n" for q in sorted(queues)))
            return assembler_run("dis", "--profile", machine.asm_name, image)

        def take(keys):
            data = b""
            for key in keys:
                if key not in words:
                    raise ValueError(f"a fetch without a page at slice {key[0]} address {key[1]:#x}")
                unused.discard(key)
                data += words[key]
            data = data[:fetch_bytes]
            return [f"{int.from_bytes(data[i:i + 4], 'little'):08x}" for i in range(0, len(data), 4)]

        units = defaultdict(list)
        for line in assembler_run("asm", "--input", Path(ots).resolve()).splitlines():
            if line.startswith("Q "):
                _, queue, *rest = line.split()
                units[int(queue, 16)] += rest

        memory = {q for q in units if names_by_id[q].startswith("MEM[")}
        mem_slice = {q: int(names_by_id[q][4:-1]) for q in memory}

        # Cache per-queue disassembly so unchanged queues are never re-disassembled.
        parsed = {q: [] for q in units}
        done = defaultdict(int)
        dirty = set(units)
        reads = defaultdict(dict)

        def scan_queue_fetches_and_reads(q):
            """Extract ordered fetch ops and MEM read ops from `parsed[q]`."""
            fetches = []
            for cycle, name, text in parsed[q]:
                if q in memory:
                    read = _READ.match(text)
                    if read:
                        row = read[2]
                        gap = gaps[name][row]
                        diag_key = (row, int(read[3]), cycle + latency - gap)
                        src = (mem_slice[q], int(read[1], 16))
                        prev = reads[diag_key].get(gap)
                        if prev is not None and prev != src:
                            raise ValueError(f"conflicting reads on {row}:{read[3]} at cycle {cycle}")
                        reads[diag_key][gap] = src
                    local_m = _FETCH_LOCAL.match(text)
                    if local_m:
                        base = int(local_m[1], 16)
                        fetches.append((cycle, name, "local", base))
                        continue
                stream_m = _FETCH.match(text)
                if stream_m:
                    fetches.append((cycle, name, "stream", (stream_m[1], int(stream_m[2]))))
            return fetches

        fetches_by_q = {q: [] for q in units}

        def refresh_dirty():
            if not dirty:
                return
            by_q = defaultdict(list)
            for cycle, name, text in _instructions(listing(dirty)):
                q = ids[name]
                if q in dirty:
                    by_q[q].append((cycle, name, text))
            for q in dirty:
                parsed[q] = by_q[q]
                fetches_by_q[q] = scan_queue_fetches_and_reads(q)
            dirty.clear()

        def upstream_can_affect(q_row, q_gap, target_diag):
            """True if any strictly closer MEM queue still has an unresolved fetch that could reach target_diag."""
            for u in memory:
                u_name = names_by_id[u]
                u_gap = gaps[u_name][q_row]
                if u_gap >= q_gap:
                    continue
                if u in dirty:
                    return True
                flist = fetches_by_q[u]
                if done[u] < len(flist):
                    u_cycle = flist[done[u]][0]
                    if u_cycle + latency - u_gap <= target_diag:
                        return True
            return False

        # Unified fixed-point loop over ALL queues (MEM and non-MEM) in exact per-queue fetch order.
        while True:
            refresh_dirty()
            # Phase 1: Batch-advance all consecutive local `ifetchm` fetches on MEM queues.
            progressed = False
            for q in sorted(memory):
                flist = fetches_by_q[q]
                while done[q] < len(flist) and flist[done[q]][2] == "local":
                    _, name, _, base = flist[done[q]]
                    keys = [(mem_slice[q], base + i) for i in range(per_fetch)]
                    units[q] += take(keys)
                    done[q] += 1
                    dirty.add(q)
                    progressed = True
            if progressed:
                continue

            # Phase 2: Batch-advance all causally final streamed `ifetch` fetches on ANY queue (MEM or non-MEM).
            pending_stream = []
            for q in sorted(units):
                flist = fetches_by_q[q]
                while done[q] < len(flist):
                    cycle, name, kind, payload = flist[done[q]]
                    if kind == "local":
                        keys = [(mem_slice[q], payload + i) for i in range(per_fetch)]
                        units[q] += take(keys)
                        done[q] += 1
                        dirty.add(q)
                        progressed = True
                        continue
                    row, stream = payload
                    gap = gaps[name][row]
                    if any(upstream_can_affect(row, gap, cycle + i - gap) for i in range(per_fetch)):
                        pending_stream.append((cycle, name, row, stream, gap))
                        break
                    keys = []
                    for i in range(per_fetch):
                        upstream = {g: key for g, key in reads[row, stream, cycle + i - gap].items() if g < gap}
                        if not upstream:
                            raise ValueError(f"{name} fetches at cycle {cycle}, and no page reaches it")
                        keys.append(upstream[max(upstream)])
                    units[q] += take(keys)
                    done[q] += 1
                    dirty.add(q)
                    progressed = True
            if progressed:
                continue
            if pending_stream:
                cycle, name, row, stream, gap = pending_stream[0]
                raise ValueError(
                    f"{name} fetches {row}:{stream} at cycle {cycle}, blocked by unresolved upstream memory queue"
                )
            break

        whole = listing(units)
    if unused:
        raise ValueError(f"{len(unused)} text words are never fetched")
    broken = [f"{name} at cycle {cycle}" for cycle, name, text in _instructions(whole) if text.startswith("illegal")]
    if broken:
        raise ValueError(f"text that does not decode: {broken[:3]}")
    return whole
