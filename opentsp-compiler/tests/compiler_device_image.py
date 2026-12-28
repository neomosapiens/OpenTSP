"""Independently reconstruct the issued program from the ELF and SRAM text words."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import tempfile
import threading

from compiler_execution_check import digest, instructions, invoke


_BUNDLE_RE = re.compile(r"bundle @cycle=(\d+) \{")
_PAGE_FRAG_RE = re.compile(r'\{load = array<i64: ([0-9, ]+)>, symbol = "([^"]+)"\}')
_PAGES_RE = re.compile(r"pages = (\d+) : i64")
_I64_ARR_RE = re.compile(r"array<i64: ([0-9, ]+)>")


def _fast_temp_root(min_bytes=64 * 1024 * 1024):
    shm = "/dev/shm"
    if hasattr(os, "statvfs") and os.path.isdir(shm) and os.access(shm, os.W_OK):
        try:
            st = os.statvfs(shm)
            if st.f_bavail * st.f_frsize >= min_bytes:
                return shm
        except OSError:
            pass
    return os.environ.get("TMPDIR", "/tmp")


def _without_instructions(text):
    inst_pos = text.find("instructions = [")
    if inst_pos < 0:
        return text
    end_pos = text.find("], last = ", inst_pos)
    if end_pos < 0:
        return text
    return text[:inst_pos] + text[end_pos + 2:]


def operations(text):
    cycle = None
    for line in text.splitlines():
        if line.startswith("bundle "):
            cycle = int(_BUNDLE_RE.fullmatch(line)[1])
        elif line == "}":
            cycle = None
        elif cycle is not None:
            queue, body = line.strip().split(": ", 1)
            yield cycle, queue, body
        elif line.strip() and not line.startswith("."):
            raise AssertionError(("invalid assembly directive", line))


def image_units(assembler, path, text):
    path.write_text(text)
    lines = invoke([assembler, "asm", "--input", path]).decode().splitlines()
    queues = defaultdict(list)
    for line in lines:
        if line.startswith("Q "):
            _, queue, *words = line.split()
            queues[int(queue, 16)].extend(int(word, 16) for word in words)
    return dict(queues)


_RECORDED_RE = re.compile(r'\{cycle = (\d+) : i64, queue = (\d+) : i64, text = "([^"]+)"\}')


def recorded(text, machine):
    names = {number: queue for number, queue, *_ in machine["queues"]}
    inst_pos = text.find("instructions = [")
    if inst_pos >= 0:
        end_pos = text.find("], last = ", inst_pos)
        span = text[inst_pos:end_pos] if end_pos >= 0 else text[inst_pos:]
    else:
        span = text
    items = _RECORDED_RE.findall(span)
    return sorted(((int(c), names[int(q)], op) for c, q, op in items), key=lambda entry: entry[0])


def page_table(text, machine, manifest):
    regions, symbols, pages, occupied = {}, {}, defaultdict(list), set()
    meta = _without_instructions(text.rsplit("tsp.schedule = ", 1)[-1])
    for entry in manifest["text_words"]:
        address = entry["slice"], entry["addr"]
        data = bytes.fromhex(entry["hex"])
        assert len(data) in (machine["vlanes"], machine["vlanes"] * 2), "bad text size"
        for i in range(len(data) // machine["vlanes"]):
            cell = address[0], address[1] + i
            assert cell not in occupied, "overlapping text words"
            assert 0 <= cell[1] < machine["words"], "text memory outside chip"
            occupied.add(cell)
        regions[address] = data
    for values, name in _PAGE_FRAG_RE.findall(meta):
        queue, block, cycle, sl, address, count = map(int, values.split(", "))
        assert name not in symbols
        symbols[name] = (sl, address, count)
        data = regions.pop((sl, address), None)
        assert data and len(data) == count * machine["vlanes"], "missing page load"
        pages[queue, block, cycle].append((name, data))
    assert not regions, "unclaimed instruction pages"
    assert len(pages) == manifest["text_blocks"] == int(_PAGES_RE.search(meta)[1])
    return pages, symbols


def full_listing(machine, rows, symbols):
    listing = [".arch opentsp-tsa", ".profile " + machine["asm_name"]]
    for name, (sl, address, count) in symbols.items():
        listing.append(f".extern {name}, slice={sl}, addr={address:#x}, size={count:#x}")
    listing.append(".section text")
    current = None
    for cycle, name, text in rows:
        if cycle != current:
            if current is not None:
                listing.append("}")
            listing.append(f"bundle @cycle={cycle} {{")
            current = cycle
        listing.append(f"  {name}: {text}")
    if current is not None:
        listing.append("}")
    return "\n".join(listing) + "\n"


def delivery(machine, rows, queue_name, initial, complete, pages):
    # A nonempty parcel consumes its entire prefix of idle units. Check
    # the last requested unit against the issue time of each parcel.
    last, end, boundaries = -1, 0, {}
    for cycle, name, text in rows:
        if name != queue_name:
            continue
        if cycle != last:
            gap = cycle - last - 1
            end += (gap + machine["nop_max"] - 1) // machine["nop_max"]
            last = cycle
        one = name.startswith("MXM") or text.split()[0] in ("ifetch", "ifetchm", "send", "receive")
        end += 1 if one else 2
        boundaries[cycle] = end
    assert end == len(complete) and len(initial) in boundaries.values(), "initial queue parcel boundary"
    assert len(initial) <= machine["iq_units"], "initial queue capacity"
    assert initial == complete[:len(initial)], "initial queue differs from scheduled prefix"
    required, next_slot = len(complete) - len(initial), 0
    block = machine["fetch_block"]
    assert len(pages) == (required + block - 1) // block, "missing page load"
    arrival = [0] * len(initial)
    observed = list(initial)
    for number, (cycle, data) in enumerate(pages):
        assert len(data) == 4 * block
        start = len(initial) + number * block
        wanted = complete[start:start + block]
        values = [int.from_bytes(data[i:i+4], "little") for i in range(0, len(data), 4)]
        assert values == wanted + [0xffffffff] * (block - len(wanted)), "instruction page bytes"
        observed.extend(values[:len(wanted)])
        rate = machine["fetch_rate"]
        ready = cycle + machine["timing"]["ifetch"][1] + 1 + machine["fetch_latency"]
        next_slot = max(next_slot, rate * ready)
        arrival.extend((next_slot + i) // rate for i in range(len(wanted)))
        next_slot += block
    for cycle, position in boundaries.items():
        assert arrival[position - 1] <= cycle, ("early instruction read", queue_name, cycle, position)

    return observed


def disassemble(assembler, folder, machine, queues, most=1 << 16):
    """Decode complete queues. The time of `ots-asm dis` grows with cycles times instructions of its input. It decodes
    and checks each queue alone, so batches of whole queues with about `most` words give the same instructions."""
    batches, size = [[]], 0
    for q, units in sorted(queues.items()):
        if batches[-1] and size + len(units) > most:
            batches.append([])
            size = 0
        batches[-1].append(q)
        size += len(units)
    path = Path(folder) / "reassembled.txt"
    for batch in batches:
        path.write_text("".join(
            f"Q {q:x} " + " ".join(f"{word:08x}" for word in queues[q][start:start + 32]) + "\n"
            for q in batch for start in range(0, len(queues[q]), 32)) or "\n")
        yield from operations(invoke([assembler, "dis", "--profile", machine["asm_name"], path]).decode())


def compare_queues(assembler, folder, machine, queues, rows, symbols):
    observed = list(disassemble(assembler, folder, machine, queues))
    expected = []
    for cycle, queue, op in rows:
        for name in re.findall(r"\btx[0-9]+b[0-9]+[ab]?\b", op):
            op = op.replace(name, hex(symbols[name][1]))
        expected.append((cycle, queue, op))
    if Counter(expected) != Counter(observed):
        missing = (Counter(expected) - Counter(observed)).most_common(3)
        extra = (Counter(observed) - Counter(expected)).most_common(3)
        raise AssertionError(("decoded instruction mismatch", missing, extra))
    occupied = defaultdict(set)
    for t, q, op in observed:
        if q.startswith("MEM["):
            fields = re.fullmatch(r"(read|write|ifetchm) (0x[0-9a-fA-F]+|[0-9]+)(?:, .*)?", op)
            if not fields:
                assert op.startswith("ifetch "), ("unknown MEM operation", op)
                continue
            action, literal = fields.groups()
            for offset in range(2 if action == "ifetchm" else 1):
                address = int(literal, 0) + offset
                direction = "write" if action == "write" else "read"
                bank = (address >> machine["bank_bit"]) & 1
                slots = occupied[t + offset, q]
                assert 0 <= address < machine["words"]
                assert bank not in slots and direction not in slots, ("MEM conflict", t, q, op)
                slots.update((direction, bank))
        else:
            assert not occupied[t, q], ("duplicate issue", t, q, op)
            occupied[t, q].add(op)
    return dict(recorded=len(expected), observed=len(observed),
                recorded_sha256=digest(json.dumps(sorted(expected)).encode()),
                observed_sha256=digest(json.dumps(sorted(observed)).encode()))


def verify_homes(physical, manifest):
    schedule = _without_instructions(physical.rsplit("tsp.schedule = ", 1)[-1])
    for field, key in (("arguments", "args"), ("results", "results")):
        payload = re.search(r"\b" + field + r" = \[([^\]]*)\]", schedule)
        assert payload is not None, "missing physical binding table"
        homes = [list(map(int, fields.split(","))) for fields in
                 _I64_ARR_RE.findall(payload[1])]
        actual = []
        for ordinal, row in enumerate(manifest[key]):
            home = row["home"] if key == "args" else row
            actual.append([row.get("index", ordinal), home["addr"], *home["slices"]])
        assert homes == actual, ("physical binding mismatch", field, homes, actual)


def state_cells(physical, manifest):
    """Derive every terminal write address from IR, entry homes and the logical ABI."""
    layout = physical.rsplit("tsp.layout = ", 1)[-1].split("tsp.parent = ", 1)[0]
    field = re.search(r"\bstate = \[([^\]]*)\]", layout)
    expected = [] if not field else [list(map(int, p.split(","))) for p in
                                     re.findall(r"array<i64: ([0-9, ]+)>", field[1])]
    abi = manifest["vector_abi"]
    assert expected == abi.get("state", []), "state publication differs from IR-3"
    slots = {i for i, v in expected if v > 0 and 0 <= i < len(abi["input_types"])}
    assert len(slots) == len(expected), "invalid state generations"
    targets = [i for i, binding in enumerate(abi["inputs"]) if binding[0] in slots]
    commit = re.findall(r"^    tsp_tile\.commit (.*) :", physical, re.M)
    assert len(commit) == int(bool(targets)), "missing or extra state commit"
    cells = set()
    if targets:
        operands = re.findall(r"%[\w.$-]+", commit[0])
        assert len(operands) == 2 * len(targets), "state commit arity"
        assert operands[::2] == [f"%arg{i}" for i in targets], "state target changed"
        for i in targets:
            home = manifest["args"][i]["home"]
            for sl in home["slices"]:
                cell = sl, home["addr"]
                assert cell not in cells, "overlapping state storage"
                cells.add(cell)
    return cells


def state_accesses(rows, cells, terminal):
    """A state byte plane is immutable until its sole final commit."""
    writes = {}
    for cycle, queue, op in rows:
        if not queue.startswith("MEM["):
            continue
        access = re.match(r"(read|write) (0x[0-9a-fA-F]+|[0-9]+),", op)
        if not access:
            continue
        cell = int(queue[4:-1]), int(access[2], 0)
        if cell not in cells:
            continue
        assert cell not in writes, "access after state publication"
        if access[1] == "write":
            assert terminal, "early state publication"
            writes[cell] = cycle
    if terminal:
        assert cells == set(writes), "incomplete state publication"
    return len(writes)


def verify_memory_safety(rows, symbols, manifest, machine, state_cells_set=frozenset()):
    """Verify intra-image SRAM write safety, RAW read timing, and binding initialization."""
    text_cells = set()
    for entry in manifest.get("text_words", []):
        count = len(bytes.fromhex(entry["hex"])) // machine["vlanes"]
        for i in range(count):
            text_cells.add((entry["slice"], entry["addr"] + i))

    immutable_cells = set()
    for item in manifest.get("preload", []):
        kind = item.get("kind")
        if kind in ("arg", "const", "bytes", "vec"):
            home = item["home"]
            for s in home["slices"]:
                cell = (s, home["addr"])
                if cell not in state_cells_set:
                    immutable_cells.add(cell)
        elif kind == "block":
            rows_per_lw = 8 if item.get("dtype", "f16") == "f16" else 16
            lws = max(1, (item["rows"] + rows_per_lw - 1) // rows_per_lw)
            for s in item["group"]:
                for off in range(lws):
                    immutable_cells.add((s, item["base"] + off))

    for row in manifest.get("live_in", []):
        addr = row[1]
        for s in row[2:]:
            cell = (s, addr)
            if cell not in state_cells_set:
                immutable_cells.add(cell)

    initialized_cells = text_cells | immutable_cells | set(state_cells_set)
    for m in manifest.get("runtime", []):
        home = m["home"]
        for s in home["slices"]:
            initialized_cells.add((s, home["addr"]))
    for sp in manifest.get("spools", []):
        words_per_q = max(1, (sp["rows"] + sp["nq"] - 1) // sp["nq"])
        for quad, base in zip(sp["quads"], sp["bases"], strict=True):
            for s in quad:
                for off in range(words_per_q):
                    initialized_cells.add((s, base + off))
    for pool in manifest.get("pools", []):
        for pv in pool.get("v", {}).values():
            for s in pv["pair"]:
                initialized_cells.add((s, pv["sink"]))
                for off in range(pool["rows"]):
                    initialized_cells.add((s, pv["base"] + off))
        for pk in pool.get("k", {}).values():
            b_keys = sorted(int(k) for k in pk.get("bases", {}))
            block_rows = (b_keys[1] - b_keys[0]) if len(b_keys) > 1 else pool["rows"]
            for s in pk["group"]:
                initialized_cells.add((s, pk["sink"]))
                for b_str, base in pk.get("bases", {}).items():
                    span = min(block_rows, pool["rows"] - int(b_str))
                    lws = max(1, (span + 7) // 8)
                    for off in range(lws):
                        initialized_cells.add((s, base + off))

    written_at = {}
    ordered = sorted(rows, key=lambda r: (r[0], 0 if r[2].startswith("write ") else 1))
    for cycle, queue, op in ordered:
        if not queue.startswith("MEM["):
            continue
        sl = int(queue[4:-1])
        resolved = op
        for name in re.findall(r"\btx[0-9]+b[0-9]+[ab]?\b", resolved):
            resolved = resolved.replace(name, hex(symbols[name][1]))
        match = re.fullmatch(r"(read|write|ifetchm) (0x[0-9a-fA-F]+|[0-9]+)(?:, .*)?", resolved)
        if not match:
            continue
        action, literal = match.groups()
        addr = int(literal, 0)
        if action == "write":
            cell = (sl, addr)
            assert cell not in text_cells, ("write clobbers instruction text", cycle, cell)
            assert cell not in immutable_cells, ("live-buffer overwrite", cycle, cell)
            written_at[cell] = cycle
        else:
            for off in range(2 if action == "ifetchm" else 1):
                cell = (sl, addr + off)
                if cell in written_at:
                    assert cycle > written_at[cell], ("early data read", cycle, written_at[cell], cell)
                else:
                    assert cell in initialized_cells, ("early data read", "uninitialized cell", cycle, cell)

    for home in manifest.get("results", []):
        for s in home["slices"]:
            cell = (s, home["addr"])
            assert cell in initialized_cells or cell in written_at, ("uninitialized physical binding", cell)
    for row in manifest.get("live_out", []):
        addr = row[1]
        for s in row[2:]:
            cell = (s, addr)
            assert cell in initialized_cells or cell in written_at, ("uninitialized physical binding", cell)


def verify_static_dispatch(runs):
    """Require a single compiled static image across calls with zero host reads before run."""
    assert runs, "expected at least one static dispatch run"
    reference_elf = runs[0]["elf"]
    for idx, entry in enumerate(runs):
        assert entry["elf"] == reference_elf, ("host decision on model data", idx, entry["elf"], reference_elf)
        assert entry.get("host_reads_before_run", 0) == 0, ("host decision on model data", idx, entry)


def _verify_image_in_folder(physical, listing, machine, elf, manifest, assembler, rows, pages, symbols, names, folder,
                            state_cells_set=frozenset()):
    obj, src = Path(folder) / "image.elf", Path(folder) / "queues.ots"
    obj.write_bytes(elf)
    decoded = invoke([assembler, "dis", obj]).decode()
    assert ".profile " + machine["asm_name"] in decoded.splitlines(), "ELF target profile"
    actual = image_units(assembler, src, decoded)
    if not pages and not rows:
        # An input, literal, empty tensor or storage-preserving view
        # can return only initial homes. A missing dispatch record
        # cannot authorize a computed result with no instructions.
        assert "instructions = []" in physical.rsplit("tsp.schedule = ", 1)[-1]
        assert not actual and not list(operations(decoded)) and not list(operations(listing))
        initial = [entry["home"] for entry in manifest["preload"] if entry["kind"] in ("arg", "const")]
        assert all(home in initial for home in manifest["results"]), "uninitialized physical binding"
        facts = dict(recorded=0, observed=0, recorded_sha256=digest(b"[]"), observed_sha256=digest(b"[]"))
    elif not pages:
        facts = instructions(physical, decoded, machine, issued=rows)
        assert actual == image_units(assembler, src, listing), "initial queue changed during encoding"
    else:
        full = full_listing(machine, rows, symbols)
        expected = image_units(assembler, src, full)
        assert set(actual) == set(expected), "initial queue set"
        tails = defaultdict(list)
        row_set = set(rows)
        ifetch_by_ctq = defaultdict(list)
        read_by_qs = defaultdict(list)
        for cycle, queue, s in rows:
            if s.startswith("ifetch "):
                ifetch_by_ctq[cycle, queue].append(s)
            elif s.startswith("read "):
                read_by_qs[queue, s].append(cycle)
        for (q, n, t), entries in sorted(pages.items()):
            assert n == len(tails[q])
            assert not n or t > tails[q][-1][0], "page order"
            if len(entries) == 1:
                name = entries[0][0]
                assert symbols[name][0] == q and (t, names[q], "ifetchm " + name) in row_set
            else:
                assert len(entries) == 2
                fetch = ifetch_by_ctq[t, names[q]]
                assert len(fetch) == 1, "missing stream fetch"
                stream = fetch[0].split()[1]
                reads = []
                for name, _ in entries:
                    match = read_by_qs[names[symbols[name][0]], f"read {name}, {stream}, 0x0"]
                    assert len(match) == 1, "missing text stream read"
                    reads.append(match[0])
                assert reads[1] == reads[0] + 1, "nonconsecutive text stream reads"
            tails[q].append((t, b"".join(raw for _, raw in entries)))
        issued = defaultdict(list)
        for row in rows:
            issued[row[1]].append(row)
        recovered = {q: delivery(machine, issued[names[q]], names[q], actual[q], units, tails[q])
                     for q, units in expected.items()}
        facts = compare_queues(assembler, folder, machine, recovered, rows, symbols)
    facts.update(verified_blocks=len(pages), decoded_units=sum(map(len, actual.values())),
                 initial_sha256=digest(json.dumps(actual, sort_keys=True).encode()),
                 page_sha256=digest(json.dumps(manifest["text_words"], sort_keys=True).encode()))
    cells = state_cells_set
    if "vector_abi" in manifest:
        cells = state_cells(physical, manifest)
        if cells:
            facts["state_writes"] = state_accesses(rows, cells, True)
    verify_memory_safety(rows, symbols, manifest, machine, cells)
    return facts


def verify_image(physical, listing, machine, elf, manifest, *, rows=None, folder=None, state_cells_set=frozenset()):
    assembler = os.environ["OTS_ASM"]
    verify_homes(physical, manifest)
    rows = recorded(physical, machine) if rows is None else rows
    pages, symbols = page_table(physical, machine, manifest)
    names = {number: name for number, name, *_ in machine["queues"]}
    if folder is None:
        with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as tmp:
            return _verify_image_in_folder(physical, listing, machine, elf, manifest, assembler, rows, pages, symbols,
                                           names, tmp, state_cells_set=state_cells_set)
    return _verify_image_in_folder(physical, listing, machine, elf, manifest, assembler, rows, pages, symbols,
                                   names, folder, state_cells_set=state_cells_set)


def live_intervals(physical, op_order=None, demand_args=False):
    """Recover use intervals independently from printed IR-3 SSA names."""
    body = physical.rsplit("func.func @tile(", 1)[-1]
    names = re.findall(r"(%[\w.$-]+)\s*:", body.split(")", 1)[0])
    lines = re.findall(r"^    (?:(%[\w.$-]+) = |(?=tsp_tile\.commit ))(.+)$", body, flags=re.M)
    ids = {k: i for i, k in enumerate(names)}
    for name, _ in lines:
        if not name:
            continue
        assert name not in ids
        ids[name] = len(ids)
    total_values = len(ids)
    order = list(range(len(lines))) if op_order is None else list(op_order)
    assert len(order) == len(lines) and sorted(order) == list(range(len(lines))), "invalid op_order"
    defined = set(range(len(names)))
    born = [None] * total_values if demand_args else [-1] * total_values
    end = [-1] * total_values
    for pos, orig_idx in enumerate(order):
        name, rhs = lines[orig_idx]
        for arg in re.findall(r"%[\w.$-]+", rhs):
            vid = ids[arg]
            assert vid in defined, ("use before def in op_order", pos, orig_idx, arg)
            if demand_args and vid < len(names) and born[vid] is None:
                born[vid] = pos
            end[vid] = pos
        if not name:
            continue
        vid = ids[name]
        defined.add(vid)
        born[vid] = pos
    returned = re.search(r"^    return(.*)$", body, flags=re.M)
    assert returned is not None
    for arg in re.findall(r"%[\w.$-]+", returned[1]):
        vid = ids[arg]
        assert vid in defined, ("use before def in op_order", "return", arg)
        if demand_args and vid < len(names) and born[vid] is None:
            born[vid] = len(lines)
        end[vid] = len(lines)
    if demand_args:
        for vid in range(total_values):
            if born[vid] is None:
                born[vid] = -1
                end[vid] = -1
    return len(lines), list(zip(born, end, strict=True))


def _verify_image_item(item, machine, cells, folder=None):
    record, image, elf, pinned, is_last, live_count = item
    rows = recorded(record, machine)
    sw = state_accesses(rows, cells, is_last) if cells else 0
    for t, q, operation in rows:
        if q.startswith("MEM[") and operation.startswith("write "):
            cell = int(q[4:-1]), int(operation.split(",")[0].split()[1], 0)
            assert cell not in pinned or (is_last and cell in cells), (
                "image instruction clobbers live word", image["ordinal"], t, cell
            )
    facts = verify_image(record, image["assembly"], machine, elf, image, rows=rows, folder=folder,
                         state_cells_set=(cells if is_last else frozenset()))
    facts.update(begin=image["begin_op"], end=image["end_op"], live_out=live_count, elf=digest(elf))
    return facts, sw


_VERIFY_CTX = None


def _verify_image_slice(bounds):
    start, stop = bounds
    pending, machine, cells = _VERIFY_CTX
    with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as folder:
        return [_verify_image_item(pending[idx], machine, cells, folder) for idx in range(start, stop)]


def _verify_image_items(batch, machine, cells):
    with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as folder:
        return [_verify_image_item(item, machine, cells, folder) for item in batch]


def verify_images(physical, listing, machine, binaries, manifest):
    images = manifest["images"]
    assert manifest["format"] == "opentsp.image-sequence.v1", "image format"
    assert images[0]["assembly"] == listing, "entry image"
    demand_args = bool(manifest.get("demand_args", False))
    op_order = manifest.get("op_order")
    if demand_args:
        assert manifest["args"] == [] and manifest["results"] == images[-1]["results"], "image endpoints"
    else:
        assert manifest["args"] == images[0]["args"] and manifest["results"] == images[-1]["results"], "image endpoints"
    cells = state_cells(physical, manifest)
    state_writes = 0
    num_args = len(re.findall(r"(%[\w.$-]+)\s*:", physical.rsplit("func.func @tile(", 1)[-1].split(")", 1)[0]))
    ops, lifetimes = live_intervals(physical, op_order=op_order, demand_args=demand_args)
    sched_pos = max(0, physical.rfind("tsp.schedule = "))
    images_tag = "images = ["
    i_start = physical.find(images_tag, sched_pos)
    end_match = re.search(r" : i64\}\], (?:op_order|pages) = ", physical[i_start:]) if i_start >= 0 else None
    m_end = (i_start + end_match.start()) if end_match is not None else physical.rfind(" : i64}], pages = ")
    if i_start >= 0 and m_end > i_start:
        sched_meta = physical[sched_pos:i_start] + physical[m_end + 8:]
        records = physical[i_start + len(images_tag):m_end + 7].split("}, {arguments = ")
        for idx in range(len(records)):
            if idx > 0:
                records[idx] = "{arguments = " + records[idx]
            if idx + 1 < len(records):
                records[idx] = records[idx] + "}"
    else:
        sched_meta = physical[sched_pos:i_start] if i_start >= 0 else physical[sched_pos:]
        span = physical[i_start + len(images_tag):] if i_start >= 0 else physical[sched_pos:]
        records = re.findall(r"\{arguments = .*?revision = \d+ : i64\}", span, re.S)
    if demand_args:
        assert "demand_args = true" in sched_meta, "missing demand_args in tsp.schedule"
    else:
        assert "demand_args = true" not in sched_meta, "unexpected demand_args in tsp.schedule"
    if op_order is not None:
        ord_m = re.search(r"\bop_order = array<i64:\s*([^>]+)>", sched_meta)
        assert ord_m is not None, "missing op_order in tsp.schedule"
        assert [int(x.strip()) for x in ord_m.group(1).split(",")] == list(op_order), "op_order mismatch"
    else:
        assert "op_order = " not in sched_meta, "unexpected op_order in tsp.schedule"
    del physical
    assert len(images) == len(records) == len(binaries) > 0, "missing image"
    by_birth = defaultdict(list)
    by_death = defaultdict(list)
    for k, (first, last) in enumerate(lifetimes):
        if first < last:
            by_birth[first].append(k)
            by_death[last].append(k)
    active = set()
    cursor = -1
    previous, end, pending = [], 0, []
    seen_demand_args = set()
    for i, (record, image, elf) in enumerate(zip(records, images, binaries, strict=True)):
        inst_pos = record.find("instructions = [")
        head = record[:inst_pos] if inst_pos >= 0 else record
        tail_pos = record.find("], last = ", inst_pos) if inst_pos >= 0 else -1
        tail = record[tail_pos:] if tail_pos >= 0 else record
        assert image["ordinal"] == i, "image order"
        for key in ("begin_op", "end_op"):
            position = int(re.search(rf"\b{key} = (\d+) : i64", head)[1])
            assert image[key] == position, ("image boundary mismatch", key)
        assert image["begin_op"] == end < image["end_op"], "image operation gap"
        end = image["end_op"]
        if demand_args:
            if i + 1 < len(images):
                assert not image["results"], "intermediate host result readback in demand_args image sequence"
            expected_frame_args = {
                k for k in range(num_args)
                if lifetimes[k][0] != -1
                and ((image["begin_op"] <= lifetimes[k][0] < image["end_op"]) or
                     (image["end_op"] == ops and lifetimes[k][0] == ops))
            }
            frame_arg_ids = [a["index"] for a in image["args"]]
            assert len(frame_arg_ids) == len(expected_frame_args), (
                "wrong count of demand args", i, len(frame_arg_ids), len(expected_frame_args)
            )
            assert set(frame_arg_ids) == expected_frame_args, (
                "demand arg mismatch", i, set(frame_arg_ids), expected_frame_args
            )
            assert seen_demand_args.isdisjoint(expected_frame_args), (
                "reloaded demand arg across frames", i, seen_demand_args & expected_frame_args
            )
            seen_demand_args.update(expected_frame_args)
        for key in ("live_in", "live_out"):
            fields = re.search(rf"\b{key} = \[([^\]]*)\]", tail)[1]
            homes = [list(map(int, data.split(","))) for data in re.findall(r"array<i64: ([0-9, ]+)>", fields)]
            assert image[key] == homes, ("live binding mismatch", i, key)
        assert previous == image["live_in"], "image changes live locations"
        while cursor < end:
            for k in by_birth.get(cursor, ()):
                active.add(k)
            for k in by_death.get(cursor, ()):
                active.discard(k)
            cursor += 1
        live_ids = [] if end == ops else sorted(active)
        assert live_ids == [row[0] for row in image["live_out"]], ("live interval mismatch", i)
        pinned = {(slot, address) for _, address, *slots in previous for slot in slots}
        for item in image["preload"]:
            if item.get("kind") == "block":
                rows_per_lw = 8 if item.get("dtype", "f16") == "f16" else 16
                lws = max(1, (item["rows"] + rows_per_lw - 1) // rows_per_lw)
                assert all((s, item["base"] + off) not in pinned for s in item["group"] for off in range(lws)), (
                    "image preload block clobbers live word"
                )
            else:
                h = item["home"]
                assert all((s, h["addr"]) not in pinned for s in h["slices"]), "image preload clobbers live word"
        for item in image["text_words"]:
            for j in range(len(bytes.fromhex(item["hex"])) // machine["vlanes"]):
                assert (item["slice"], item["addr"] + j) not in pinned, "image text clobbers live word"
        pending.append((record, image, elf, pinned, end == ops, len(live_ids)))
        previous = image["live_out"]
    del records
    assert end == ops and not previous, "incomplete image coverage"

    is_daemon = multiprocessing.current_process().daemon
    in_worker = multiprocessing.current_process().name != "MainProcess"
    multi_threaded = threading.active_count() > 1
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    can_spawn = bool(main_file and os.path.isfile(main_file))
    if len(pending) <= 8:
        with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as folder:
            results = [_verify_image_item(item, machine, cells, folder) for item in pending]
    elif len(pending) <= 64 or is_daemon or (multi_threaded and not can_spawn):
        workers = min(len(pending), 4 if (is_daemon or multi_threaded) else 8)
        chunk = (len(pending) + workers - 1) // workers
        batches = [pending[i:i + chunk] for i in range(0, len(pending), chunk)]
        with ThreadPoolExecutor(max_workers=len(batches)) as pool:
            results = [entry for group in pool.map(lambda b: _verify_image_items(b, machine, cells), batches)
                       for entry in group]
    elif multi_threaded:
        workers = min(12, max(2, len(pending) // 32))
        chunk = (len(pending) + workers - 1) // workers
        batches = [(pending[s:s + chunk], machine, cells) for s in range(0, len(pending), chunk)]
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            batch_results = pool.starmap(_verify_image_items, batches)
        results = [entry for group in batch_results for entry in group]
    else:
        global _VERIFY_CTX
        workers = 2 if in_worker else min(8, max(2, len(pending) // 32))
        chunk = (len(pending) + workers - 1) // workers
        slices = [(s, min(len(pending), s + chunk)) for s in range(0, len(pending), chunk)]
        _VERIFY_CTX = (pending, machine, cells)
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                batch_results = pool.map(_verify_image_slice, slices)
        finally:
            _VERIFY_CTX = None
        results = [entry for group in batch_results for entry in group]

    checks = []
    for facts, sw in results:
        state_writes += sw
        checks.append(facts)
    totals = {key: sum(check[key] for check in checks)
              for key in ("observed", "recorded", "verified_blocks", "decoded_units")}
    if cells:
        totals["state_writes"] = state_writes
    return dict(images=checks, **totals)


_STREAM_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|[{}\[\]]')
_VERIFY_STREAM_CTX = None


def _extract_dict_array(text, tag):
    start = text.find(tag)
    assert start >= 0, f"missing {tag}"
    records = []
    br_depth = 0
    brace_depth = 0
    rec_start = -1
    closed = False
    for m in _STREAM_TOKEN_RE.finditer(text, start + len(tag) - 1):
        tok = m.group(0)
        if tok == "[":
            br_depth += 1
        elif tok == "]":
            br_depth -= 1
            if br_depth == 0:
                closed = True
                break
        elif tok == "{":
            if br_depth == 1 and brace_depth == 0:
                rec_start = m.start()
            brace_depth += 1
        elif tok == "}":
            brace_depth -= 1
            if br_depth == 1 and brace_depth == 0 and rec_start >= 0:
                records.append(text[rec_start:m.end()])
                rec_start = -1
    assert closed, f"unterminated {tag}"
    return records


def _verify_stream_item(item, machine, folder=None):
    idx, rec, launch, elf, stream_limit = item
    assert launch["ordinal"] == idx, "launch order"
    if launch.get("format") == "opentsp.image-sequence.v1":
        assert stream_limit > 0 and launch.get("image_limit") == stream_limit, (
            "nested stream launch image_limit mismatch", idx, launch.get("image_limit"), stream_limit
        )
        images = launch["images"]
        assert isinstance(elf, list) and len(elf) == len(images) > 0
        from tspc import iss as _iss
        _iss.image_transfers(launch, machine["profile"], len(elf))
        nested_recs = _extract_dict_array(rec, "images = [")
        assert len(nested_recs) == len(images), (idx, len(nested_recs), len(images))
        totals = dict(observed=0, recorded=0, verified_blocks=0, decoded_units=0)
        expected_begin = 0
        for img_idx, (n_rec, img, img_elf) in enumerate(zip(nested_recs, images, elf, strict=True)):
            assert img["ordinal"] == img_idx
            assert img["begin_op"] == expected_begin < img["end_op"]
            assert img["end_op"] - img["begin_op"] <= stream_limit, (
                "nested stream image exceeds image_limit", idx, img["begin_op"], img["end_op"], stream_limit
            )
            expected_begin = img["end_op"]
            img_facts = verify_image(n_rec, img["assembly"], machine, img_elf, img, folder=folder)
            for k in totals:
                totals[k] += img_facts[k]
        assert expected_begin == len(launch["op_indices"]), (idx, expected_begin, len(launch["op_indices"]))
        return dict(
            ordinal=idx,
            nested_images=len(images),
            elf=digest("".join(map(digest, elf)).encode()),
            **totals,
        )
    if stream_limit > 0:
        assert len(launch["op_indices"]) <= stream_limit, (
            "stream launch exceeds image_limit", idx, len(launch["op_indices"]), stream_limit
        )
    facts = verify_image(rec, launch["assembly"], machine, elf, launch, folder=folder)
    facts.update(ordinal=idx, elf=digest(elf))
    return facts


def _verify_stream_slice(bounds):
    start, stop = bounds
    items, machine = _VERIFY_STREAM_CTX
    with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as folder:
        return [_verify_stream_item(items[idx], machine, folder) for idx in range(start, stop)]


def _verify_stream_items(batch, machine):
    with tempfile.TemporaryDirectory(dir=_fast_temp_root()) as folder:
        return [_verify_stream_item(item, machine, folder) for item in batch]


def verify_stream(physical, listing, machine, binaries, manifest):
    assert manifest.get("format") == "opentsp.stream-sequence.v1", manifest.get("format")
    launches = manifest["launches"]
    assert len(launches) == len(binaries) > 0, "missing stream launches"
    entry_asm = (
        launches[0]["images"][0]["assembly"]
        if launches[0].get("format") == "opentsp.image-sequence.v1"
        else launches[0]["assembly"]
    )
    assert entry_asm == listing, "entry launch assembly"

    sched_pos = max(0, physical.rfind("tsp.schedule = "))
    lim_match = re.search(r"\bimage_limit = (\d+) : i64\b", physical[sched_pos:physical.find("launches = [", sched_pos)])
    stream_limit = int(lim_match.group(1)) if lim_match else 0
    if stream_limit > 0:
        assert manifest.get("image_limit") == stream_limit, (manifest.get("image_limit"), stream_limit)
    else:
        assert "image_limit" not in manifest, manifest.get("image_limit")
    tag = "launches = ["
    l_start = physical.find(tag, sched_pos)
    assert l_start >= 0, "missing launches in tsp.schedule"

    records = []
    br_depth = 0
    brace_depth = 0
    rec_start = -1
    closed = False
    for m in _STREAM_TOKEN_RE.finditer(physical, l_start + len(tag) - 1):
        tok = m.group(0)
        if tok == "[":
            br_depth += 1
        elif tok == "]":
            br_depth -= 1
            if br_depth == 0:
                closed = True
                break
        elif tok == "{":
            if br_depth == 1 and brace_depth == 0:
                rec_start = m.start()
            brace_depth += 1
        elif tok == "}":
            brace_depth -= 1
            if br_depth == 1 and brace_depth == 0 and rec_start >= 0:
                records.append(physical[rec_start:m.end()])
                rec_start = -1
    assert closed, "unterminated launches list"
    del physical
    assert len(records) == len(launches), (len(records), len(launches))

    total_res = sum(len(l["result_indices"]) for l in launches)
    seen_res = []
    for l in launches:
        seen_res.extend(l["result_indices"])
    assert sorted(seen_res) == list(range(total_res)), "incomplete stream result coverage"

    flat_items = [(idx, rec, launch, elf, stream_limit)
                  for idx, (rec, launch, elf) in enumerate(zip(records, launches, binaries, strict=True))]
    del records

    is_daemon = multiprocessing.current_process().daemon
    in_worker = multiprocessing.current_process().name != "MainProcess"
    multi_threaded = threading.active_count() > 1
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    can_spawn = bool(main_file and os.path.isfile(main_file))

    if len(flat_items) <= 8:
        checks = _verify_stream_items(flat_items, machine)
    elif len(flat_items) <= 32 or is_daemon or (multi_threaded and not can_spawn):
        workers = min(len(flat_items), 4 if (is_daemon or multi_threaded) else 8)
        chunk = (len(flat_items) + workers - 1) // workers
        batches = [flat_items[i:i + chunk] for i in range(0, len(flat_items), chunk)]
        with ThreadPoolExecutor(max_workers=len(batches)) as pool:
            checks = [entry for group in pool.map(lambda b: _verify_stream_items(b, machine), batches)
                      for entry in group]
    elif multi_threaded:
        workers = min(12, max(2, len(flat_items) // 16))
        chunk = (len(flat_items) + workers - 1) // workers
        batches = [(flat_items[s:s + chunk], machine) for s in range(0, len(flat_items), chunk)]
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            batch_results = pool.starmap(_verify_stream_items, batches)
        checks = [entry for group in batch_results for entry in group]
    else:
        global _VERIFY_STREAM_CTX
        workers = 2 if in_worker else min(8, max(2, len(flat_items) // 16))
        chunk = (len(flat_items) + workers - 1) // workers
        slices = [(s, min(len(flat_items), s + chunk)) for s in range(0, len(flat_items), chunk)]
        _VERIFY_STREAM_CTX = (flat_items, machine)
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                batch_results = pool.map(_verify_stream_slice, slices)
        finally:
            _VERIFY_STREAM_CTX = None
        checks = [entry for group in batch_results for entry in group]

    totals = {key: sum(c[key] for c in checks)
              for key in ("observed", "recorded", "verified_blocks", "decoded_units")}
    return dict(launches=checks, **totals)
