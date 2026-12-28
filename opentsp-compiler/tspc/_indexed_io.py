# SPDX-License-Identifier: Apache-2.0
"""Encode a frozen IR-4 indexed-I/O schedule and link its separate data image.

No graph, MLIR parent, tensor values or optimizer enter instruction selection
here. Only the SDK turns a frozen text unit into instruction bits.
"""
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import struct
import tempfile

from opentsp_tools import refasm, profile

from .compilation import file_digest
from .contracts import CompilationError, config_dict, digest

# The external sequencer ABI (independent of the number of tensor axes).
W = 32
HOST = {None: 0, "position": 1, "token": 2}


def require(test, detail):
    if not test:
        raise ValueError(detail)


class Encoder:
    """Use the SDK encoder for every opcode, including payloads of stream Ifetch."""
    def __init__(self, target):
        self.target = target
        self.asm = refasm.load()
        self.cfg = profile.load(target.profile).path
        self.cache = {}

    def instruction(self, q, text):
        key = q, text
        if key not in self.cache:
            name = self.asm.queue_name(q)
            prefix = text.split()[0]
            context = {'countdown', 'step', 'iterations', 'streamstep', 'repeat'}
            lines = []
            if prefix in context:
                lines.append("read 0x0, E:0, 0x0" if q < 88 else "sync")
            lines.append(text)
            asm = f".arch opentsp-tsa\n.profile {self.target.profile}\n.section text\n"
            for i, line in enumerate(lines):
                asm += f"bundle @cycle={i} {{\n  {name}: {line}\n}}\n"
            _, code = self.asm.assemble(asm, config=self.cfg)
            self.cache[key] = tuple(self.asm.word_units(code.records[-1][3]))
        return self.cache[key]

    def encode(self, q, events, last=-1):
        data = []
        for t, op in events:
            require(t > last, f"queue {q} issue collision {last}, {t} {op}")
            distance = t-last-1
            while distance:
                n = min(distance, self.target.nop_max)
                data.append(n)
                distance -= n
            data.extend(self.instruction(q, op))
            last = t
        return data, last


def checksum(raw):
    value = 0
    for (word,) in struct.iter_unpack('<I', raw):
        value = (((value << 1) | (value >> 31)) + word) & 0xffffffff
    return value


def pack_desc(d):
    if d is None:
        return struct.pack('<8I', 1 << 29, 0, 0, 0, 4096, 4096, 4096, 8192)
    levels = [(1, 0)] * (4-len(d['levels'])) + list(d['levels'])
    require(len(levels) == 4 and all(0 < n < 1 << 20 and 0 <= s < 4096 for n, s in levels),
            f"invalid DMA levels {levels}")
    require(all(0 <= v < 1 << 25 for v in [d['base'], *d['row'], d['layer']]), 'DMA address field')
    tag = d['base'] | (HOST[d['index']] << 26) | (int(d['lane']) << 28)
    return struct.pack('<8I', tag, d['layer'], *d['row'], *(n << 12 | s for n, s in levels))


def flat(program, file):
    for name, obj in program['stages'].items():
        print("stage", name, file=file)
        for q, data in obj['images'].items():
            print("queue", q, *(f"{u:x}" for u in data), file=file)
        for k in ('in', 'out'):
            for r in obj[k]:
                t = r['transfer']
                if t is None:
                    print('out host', file=file)
                else:
                    print(k, t['base'], t['layer'], HOST[t['index']], *t['row'], int(t['lane']),
                          *itertools.chain.from_iterable(t['levels']), file=file)
    for k in ('boot', 'prompt', 'generate'):
        steps = [program[k]] if k == 'boot' else program[k]
        print(k, *itertools.chain.from_iterable(steps), file=file)


def link(program, external, eos, dest):
    """Emit the sequencer's existing vector-addressed binary ABI, no host schedule."""
    start = len(external)//W
    fixed = bytearray()

    def here():
        return start+len(fixed)//W

    def emit(items):
        for n in items:
            fixed.extend(struct.pack('<I', n))
        fixed.extend(bytes(-len(fixed) % W))

    stages = {}
    for name, obj in program["stages"].items():
        text = here()
        emit(itertools.chain.from_iterable(
            [int(q) << 24 | len(blob), *blob] for q, blob in obj['images'].items()))
        stages[name] = here()
        require(max(len(obj['in']), len(obj['out'])) <= 255, "too many DMA descriptors")
        emit([text, here()-text, len(obj['in']) + (len(obj['out']) << 8)])
        for d in obj['in'] + obj['out']:
            fixed.extend(pack_desc(d['transfer']))
    entries = []
    for seq in ([program["boot"]], program["prompt"], program["generate"]):
        entries.append(here())
        require(all(0 <= layer < 64 for _, layer in seq), 'invalid sequencer layer')
        emit([*(0x80000000 | layer << 25 | stages[key] for key, layer in seq), 0])
    header = here()
    emit([*entries, program["positions"], eos])
    lo, hi = program.get("kv_vectors", (0, 0))
    require(0 <= lo <= hi <= start and here() <= 1 << 25, "board image exceeds addressable memory")
    whole = external + fixed
    meta = dict(header=header, positions=program["positions"], vectors=here(), checksum=checksum(whole),
                vocabulary=program['vocabulary'])
    if hi > lo:
        meta["fixed"] = [[0, lo, checksum(whole[:lo*W])], [hi, here()-hi, checksum(whole[hi*W:])]]
    (dest/'ddr.bin').write_bytes(external)
    (dest/'program.json').write_text(json.dumps(program, separators=(',', ':'))+'\n')
    (dest/'image.bin').write_bytes(whole)
    (dest/'image.json').write_text(json.dumps(meta)+'\n')
    with (dest/'flat').open('w') as fp:
        flat(program, fp)
    return meta



def _transfer(row):
    _, base, index, major, minor, lane, *steps = row
    if base == -1:
        return dict(transfer=None)
    require(index in (0, 1, 2) and len(steps) % 2 == 0, "invalid transfer")
    levels = list(zip(steps[::2], steps[1::2]))
    return dict(transfer=dict(base=base, levels=levels, layer=0, index=(None, "position", "token")[index],
                              row=(major, minor), lane=bool(lane)))


def _images(encoder, launch):
    # Repeat continuations issue from the last dispatch. Their dates
    # describe a running loop and must not introduce intervening NOPs.
    images, last = {}, {}
    for q, t, op in launch["dispatch"]:
        prev, repeating = last.get(q, (-1, False))
        require(t > prev and t <= launch["last"], f"invalid dispatch at q{q} cycle {t}")
        again = op.startswith("repeat ")
        data = images.setdefault(str(q), [])
        if again and repeating:
            data.extend(encoder.instruction(q, op))
        else:
            data.extend(encoder.encode(q, [(t, op)], prev)[0])
        last[q] = t, again
    return images


def _encode(target, payload, schedule, eos):
    require(schedule["level"] == 4, "indexed I/O requires IR-4")
    require(target.external_io == schedule["format"] and target.vlanes == W, "incompatible sequencer interface")
    require(target.sha256 == schedule["machine_sha256"] and target.profile == schedule["profile"],
            "machine changed after scheduling")
    require(len(payload) % W == 0, "unaligned data image")
    encoder = Encoder(target)
    require(file_digest(encoder.cfg) == target.profile_sha256, "assembler profile does not match machine")
    external = bytearray(payload)
    pages = schedule["refills"]
    require(len(pages) == schedule["pages"], "refill count")
    size = 4 * target.fetch_block
    for i, page in enumerate(pages):
        images = _images(encoder, page)
        require(len(images) == 1, "mixed instruction page")
        units = next(iter(images.values()))
        pos = page["word"] * W
        require(pos == len(external) - (len(pages) - i) * size and external[pos:pos+size] == bytes(size),
                "invalid refill relocation")
        require(0 < len(units) <= target.fetch_block, "instruction page overflow")
        external[pos:pos+size] = struct.pack(f"<{target.fetch_block}I",
                                             *(units + [0xffffffff] * (target.fetch_block - len(units))))
    stages, seq, report = {}, [], []
    for i, launch in enumerate(schedule["launches"]):
        role = launch["role"]
        name = "boot" if role == "boot" else f"{role}{i}"
        images = _images(encoder, launch)
        peak = max(map(len, images.values()), default=0)
        require(peak == launch["iq"] and peak <= target.iq_units,
                f"{name} IQ units: encoded {peak}, planned {launch['iq']}, capacity {target.iq_units}")
        stages[name] = {"images": images, "in": list(map(_transfer, launch["receive"])),
                        "out": list(map(_transfer, launch["send"]))}
        seq.append([name, 0])
        report.append(dict(name=name, role=role, iq=peak, last=launch["last"],
                           instructions=len(launch["dispatch"])))
    require(seq and seq.pop() == ["boot", 0] and 0 <= schedule["prefix"] < len(seq), "launch order")
    program = dict(boot=["boot", 0], stages=stages, generate=seq, prompt=seq[:schedule["prefix"]],
                   end_token=eos, vocabulary=schedule["symbols"], positions=schedule["positions"],
                   kv_vectors=[schedule["state_begin"], schedule["state_end"]])
    if not schedule["state"]:
        del program["kv_vectors"]
    return program, external, report


def qualify(texts, schedule, ir_hash, target, config, optimized, end_token):
    """Check the ABI at the same boundary as native tensor-image qualification."""
    if config.policy != "device-resident" or config.ranks != 1 or config.stages != 1 or schedule["rank"] != 0:
        raise CompilationError("ConflictingConstraints", "indexed-io", "one device-resident rank required")
    if config.image_limit is not None or config.sram_words is not None:
        raise CompilationError("ConflictingConstraints", "indexed-io", "resource ceiling not supported by this ABI")
    ports = {schedule["inputs"][i]["name"]: schedule["outputs"][j]["name"] for i, j, _, _ in schedule["state"]}
    if config.state and sorted(config.state) != sorted(ports.items()):
        raise CompilationError("ConflictingConstraints", "state", "declared state must match all device updates")
    eos = 65535 if end_token is None else end_token
    if type(eos) is not int or not (0 <= eos < schedule["result_range"] or eos == 65535):
        raise CompilationError("ConflictingConstraints", "indexed-io", "invalid stop index")
    try:
        program, data, stages = _encode(target, texts[0], schedule, eos)
    except (ValueError, KeyError, TypeError, IndexError, struct.error, OverflowError) as exc:
        raise CompilationError("InvariantViolation", "indexed-io", str(exc)) from exc
    score = sum(item["last"] + 1 for item in stages[:-1])
    plan = dict(kind="native-ir0-ir4", format=schedule["format"], level=schedule["level"], revision=schedule["revision"],
                optimized=optimized, end_token=eos, schedule=digest(schedule))
    summary = {key: value for key, value in schedule.items() if key not in ("launches", "refills")}
    summary.update(stages=stages, ports=ports, prefill=len(program["prompt"]), decode=len(program["generate"]),
                   ir_sha256=ir_hash, instructions=dict(Counter(op.split()[0] for stage in schedule["launches"]
                                             for _, _, op in stage["dispatch"])))
    return dict(route="indexed-dma-v1", source=schedule["source_sha256"], semantics=ir_hash,
                machine=target.sha256, profile=target.profile, profile_sha256=file_digest(profile.load(target.profile).path),
                config=config_dict(config), inputs=schedule["inputs"], outputs=schedule["outputs"],
                plan=plan, program=program, data=data, native_manifest=summary,
                cycles=score, image_bytes=len(data), receives=[])


def publish(record, directory):
    """Atomically publish the board image, exact input data and a reproducibility record."""
    from .contracts import build_seal

    dest = Path(directory)
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise CompilationError("ConflictingConstraints", "output", "use a new or empty output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        bundle = Path(tmp) / "image"
        bundle.mkdir()
        program, data = record.pop("program"), record.pop("data")
        record["schedule_span"] = record.pop("cycles")
        record["cycles"] = None  # issue span is not execution time
        record.pop("receives")
        record["image"] = link(program, data, program["end_token"], bundle)
        record["artifacts"] = {f.name: file_digest(f) for f in sorted(bundle.iterdir())}
        record["weight_digests"] = [record["artifacts"]["ddr.bin"]]
        record["object_digests"] = record["artifacts"]
        record["provenance"]["build"] = build_seal(record)
        report = bundle / "lowering.json"
        report.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        identity = file_digest(report)
        os.replace(bundle, dest)
    return dest / "lowering.json", identity
