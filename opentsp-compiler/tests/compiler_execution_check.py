"""Compare the physical witness to actual assembly, SRAM bindings and device outputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


BASE = Path(__file__).resolve().parents[1]
if __package__:
    from .tspc_layout import native_source_root
else:
    from tspc_layout import native_source_root
PROFILES = {"ref": 320, "mini": 16, "tang138k": 32}
SIZE = 321
PIPELINE = ["--tsp-structure", "--tsp-distribute", "--tsp-tile", "--tsp-schedule"]


def digest(payload):
    return sha256(payload).hexdigest()


def inventory(count, lanes):
    return [[ordinal, start, min(SIZE - start, lanes)] for ordinal in range(count)
            for start in range(0, SIZE, lanes)]


def expected_abi(lanes):
    ty = {"dtype": "f32", "shape": [SIZE], "role": "data"}
    return {"version": 1, "rank": 0, "lanes": lanes, "inputs": inventory(2, lanes),
            "outputs": inventory(4, lanes), "input_types": [ty] * 2, "output_types": [ty] * 4}


_BUNDLE_RE = re.compile(r"bundle @cycle=(\d+) \{")
_MEM_OP_RE = re.compile(r"(read|write) (0x[0-9a-fA-F]+|[0-9]+),")
_ISSUED_RE = re.compile(r'\{cycle = (\d+) : i64, queue = (\d+) : i64, text = "([^"]+)"\}')


def instructions(physical, assembly, profile, *, issued=None):
    if issued is None:
        queues = {number: name for number, name, *_ in profile["queues"]}
        issued = [(int(cycle), queues[int(queue)], op) for cycle, queue, op in _ISSUED_RE.findall(physical)]
    actual = []
    cycle = None
    for line in assembly.splitlines():
        if line.startswith("bundle ") and (match := _BUNDLE_RE.fullmatch(line)):
            cycle = int(match.group(1))
        elif line == "}":
            cycle = None
        elif cycle is not None:
            queue, op = line.strip().split(": ", 1)
            actual.append((cycle, queue, op))
        elif line.strip() and not line.startswith("."):
            raise AssertionError(f"unexpected assembly outside bundle: {line}")
    if not issued or Counter(issued) != Counter(actual):
        raise AssertionError(("dispatch mismatch", Counter(issued) - Counter(actual), Counter(actual) - Counter(issued)))
    # OpenTSP assembly, MEM queue slots. One read and one write may
    # share a dispatch cycle when they access opposite SRAM banks.
    occupied = {}
    for t, q, op in actual:
        slots = occupied.setdefault((t, q), set())
        if q.startswith("MEM["):
            match = _MEM_OP_RE.match(op)
            if not match:
                raise AssertionError(("unaccounted MEM operation", op))
            direction, address = match.groups()
            bank = (int(address, 0) >> profile["bank_bit"]) & 1
            if direction in slots or bank in slots:
                raise AssertionError(("MEM conflict", t, q, op))
            slots.update((direction, bank))
        elif slots:
            raise AssertionError("duplicate queue issue")
        else:
            slots.add(op)
    return {"recorded": len(issued), "observed": len(actual),
            "recorded_sha256": digest(json.dumps(sorted(issued)).encode()),
            "observed_sha256": digest(json.dumps(sorted(actual)).encode())}


def invoke(command, data=None):
    p = subprocess.run(command, input=data, capture_output=True)
    if p.returncode:
        raise AssertionError((command, p.returncode, p.stderr.decode(errors="replace")[:2000]))
    return p.stdout


def execute(source, profile, lanes, pipeline):
    import numpy as np
    from tspc import iss

    opt, sched, asm = (os.environ[name] for name in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM"))
    machine = json.loads((native_source_root(Path(__file__).resolve().parent) / "compiler/machines" / f"{profile}.json").read_text())
    bytecode = invoke([opt, "--tspc-machine=" + profile, *pipeline, "--emit-bytecode"], source)
    physical = invoke([opt, "--tspc-machine=" + profile, "--verify-roundtrip"], bytecode).decode()
    with tempfile.TemporaryDirectory() as work:
        target, metadata = Path(work) / "run.ots", Path(work) / "run.json"
        invoke([sched, "-", "--machine=" + profile, "-o", target,
                "--ots-asm", asm, "--manifest", metadata], bytecode)
        assembly, manifest = target.read_text(), json.loads(metadata.read_text())
    expected = expected_abi(lanes)
    if manifest.get("vector_abi") != expected:
        raise AssertionError(("logical vector ABI", expected, manifest.get("vector_abi")))
    dispatch = instructions(physical, assembly, machine)
    # All operations are exactly representable, including an asymmetric
    # subtraction and the last valid lane. Deliberately poison padding.
    x = np.arange(SIZE, dtype=np.float32) - 137
    y = (np.arange(SIZE, dtype=np.float32) % 29) * 3 + 1
    reference = [x + y, x + y, (x + y) - x, x]
    elf = iss.assemble(assembly, asm)
    chip = iss.Machine(profile)
    for i, (binding, arg) in enumerate(zip(expected["inputs"], manifest["args"], strict=True)):
        slot, start, valid = binding
        if arg["index"] != i:
            raise AssertionError("argument ordinal")
        vec = np.full(lanes, -16384 - i, dtype=np.float32)
        vec[:valid] = (x, y)[slot][start:start + valid]
        chip.write_vec(arg["home"]["slices"], arg["home"]["addr"], vec)
    outcome = chip.run(elf)
    if isinstance(outcome, tuple) and len(outcome) >= 3 and outcome[2]:
        raise AssertionError(("ISS diagnostics", outcome[2]))
    cycles = outcome[1] if isinstance(outcome, tuple) else outcome
    observed = [np.empty_like(x) for _ in reference]
    for binding, home in zip(expected["outputs"], manifest["results"], strict=True):
        slot, start, valid = binding
        actual = chip.read_vec(home["slices"], home["addr"], np.float32)
        observed[slot][start:start + valid] = actual[:valid]
    for actual, wanted in zip(observed, reference, strict=True):
        np.testing.assert_array_equal(actual.view(np.uint32), wanted.view(np.uint32))
    return {"profile": profile, "pipeline": pipeline, "words_per_output": SIZE, "cycles": int(cycles),
            "expected": [digest(x.tobytes()) for x in reference], "observed": [digest(x.tobytes()) for x in observed],
            "elf_sha256": digest(elf), "assembly_sha256": digest(assembly.encode()),
            "input_sha256": digest(source), "dispatch": dispatch, "abi": expected,
            "results": manifest["results"], "args": manifest["args"]}


def main():
    from tspc import iss

    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    source = (native_source_root(Path(__file__).resolve().parent) / "compiler/test/IR/mix.mlir").read_bytes()
    runs = []
    for profile, lanes in PROFILES.items():
        original = execute(source, profile, lanes, PIPELINE)
        runs.append(original)
        if args.merge:
            pipeline = [PIPELINE[0], "--tsp-merge", *PIPELINE[1:]]
            merged = execute(source, profile, lanes, pipeline)
            tiles = (SIZE + lanes - 1) // lanes
            # One redundant FP32 producer costs two four-byte reads, a
            # vector instruction and four writes. The unmerged mini run
            # also needs 24 additional MEM reads for its operand placement.
            extra = {"mini": 24, "ref": 0, "tang138k": 0}[profile]
            if (original["dispatch"]["observed"] != tiles * 35 + extra
                    or merged["dispatch"]["observed"] != tiles * 22):
                raise AssertionError("expected exactly one of two equal producers to be removed")
            if original["observed"] != merged["observed"]:
                raise AssertionError("CSE changed a public result")
            runs.append(merged)
    tools = {key: digest(Path(os.environ[key]).read_bytes()) for key in ("TSPC_OPT", "TSPC_SCHED", "OTS_ASM")}
    tools["iss"] = digest(Path(iss.load_binding().__file__).read_bytes())
    args.report.write_text(json.dumps({"tools": tools, "runs": runs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
