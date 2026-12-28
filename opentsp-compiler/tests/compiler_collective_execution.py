"""Logical collective order and exact rank-local values independently of scheduling."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from compiler_collective_source_check import collectives, embedded, extended_fixtures, fixtures
from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor


def combine(data, kind, tree):
    operation = np.add if kind == "add" else np.maximum
    pending = list(data)
    while len(pending) > 1:
        pairs = len(pending) // 2 if tree == "balanced" else 1
        front = [operation(pending[2*i], pending[2*i+1]) for i in range(pairs)]
        pending = front + pending[2*pairs:]
    return pending[0]


def encode(values):
    return [tensor(v) for v in values]


def samples():
    for key, source, _ in fixtures():
        op, dtype, algo, kind, tree, ranks, counts = key
        width = len(ranks)
        n = 5 * {"all_gather": 1, "all_to_all": width**2}.get(op, width)
        dt = np.float16 if dtype == "f16" else np.float32
        inputs = np.arange(n*16, dtype=dt).reshape(n, 16) - 39
        if op in ("all_gather", "all_to_all"):
            # Keep signed zero, NaN payload, subnormal, and maximum finite bits.
            words = inputs.view("u" + str(inputs.itemsize))
            words[0, :4] = ([0x8000, 0x7e58, 1, 0x7bff] if dtype == "f16" else
                            [0x80000000, 0x7fc00441, 1, 0x7f7fffff])
        if op == "all_to_all":
            out = inputs.reshape(width, width, 5, 16).swapaxes(0, 1).reshape(n, 16)
        elif op == "all_gather":
            out = np.tile(inputs, (width, 1))
        else:
            reduced = combine(inputs.reshape(width, 5, 16), kind, tree)
            out = np.tile(reduced, (width, 1)) if op == "all_reduce" else reduced
        yield key, source, inputs, [out], out, [[0, 0, 0, 1]]
    for dtype, dt, high in (("f32", np.float32, 2**26), ("f16", np.float16, 2**12)):
        inputs = np.broadcast_to(np.asarray([high, 1, -high, 1, 3], dtype=dt)[:, None], (5, 16))
        for tree, expected in (("linear", 4), ("balanced", 3)):
            source = collectives.all_reduce([5, 3, 2, 4, 0], 1, lanes=16, dtype=dtype, tree=tree)
            out = np.full_like(inputs, expected)
            assert np.array_equal(combine(inputs, "add", tree), out[0])
            yield ["cancellation", dtype, tree], source, inputs, [out], out, [[0, 0, 0, 1]]
    inputs = np.arange(32, dtype=np.float32).reshape(2, 16) - 21
    r = np.maximum(inputs[0], inputs[1])
    s = r + r
    yield ["embedded"], embedded(), inputs, [[r, r], [s], [s, s], [s+r]], [s+r, s], [
        [0, 0, 0, 1], [1, 1, 0, 1], [2, 1, 1, 2]]


def _dtype_to_numpy(dtype):
    return {
        "f16": np.float16,
        "f32": np.float32,
        "i32": np.int32,
        "i8": np.int8,
        "ui8": np.uint8,
    }[dtype]


def _a2a_explicit_outputs(inputs, width, counts):
    in_off = [0] * (width * width)
    cur = 0
    for s in range(width):
        for d in range(width):
            in_off[s * width + d] = cur
            cur += counts[s * width + d]
    out_rows = []
    for d in range(width):
        for s in range(width):
            c = counts[s * width + d]
            base = in_off[s * width + d]
            out_rows.extend(inputs[base:base + c])
    return np.stack(out_rows, axis=0)


def extended_samples():
    """Typed exact-.tobytes() oracle samples for all 33 extended_fixtures() rows."""
    for key, source, _ in extended_fixtures():
        op, dtype, algo, kind, tree, ranks, counts = key
        width = len(ranks)
        dt = _dtype_to_numpy(dtype)
        if op == "all_to_all" and counts is not None:
            n = sum(counts)
        elif op == "all_to_all":
            n = width * width
        elif op == "all_gather":
            n = 2
        else:
            n = width
        if dtype == "i32":
            base = np.array([-5, 3, 2147483647, -1, 7, -10, -2, 1, 100, -16, 4, 0, 9, -8, 15, -3], dtype=np.int32)
            inputs = np.stack([np.roll(base, i) for i in range(n)], axis=0).astype(np.int32)
        elif dtype == "i8":
            base = np.array([-128, -1, 0, 127, 10, 20, 30, 40, -64, 63, -2, 2, -127, 126, -3, 3], dtype=np.int8)
            inputs = np.stack([np.roll(base, i) for i in range(n)], axis=0).astype(np.int8)
        elif dtype == "ui8":
            base = np.array([0, 128, 255, 1, 10, 20, 30, 40, 64, 191, 254, 2, 127, 129, 3, 253], dtype=np.uint8)
            inputs = np.stack([np.roll(base, i) for i in range(n)], axis=0).astype(np.uint8)
        else:
            inputs = (np.arange(n * 16, dtype=dt).reshape(n, 16) - 11).astype(dt)
        if op == "all_to_all" and counts is not None:
            out = _a2a_explicit_outputs(inputs, width, counts)
        elif op == "all_to_all":
            out = inputs.reshape(width, width, 1, 16).swapaxes(0, 1).reshape(n, 16)
        elif op == "all_gather":
            out = np.tile(inputs, (width, 1))
        else:
            with np.errstate(over="ignore"):
                reduced = combine(inputs.reshape(width, 1, 16), kind, tree)
            out = np.tile(reduced, (width, 1)) if op == "all_reduce" else reduced
        yield ["extended"] + key, source, inputs, [out], out, [[0, 0, 0, 1]]


def check(item):
    key, src, inputs, intermediates, outputs, order = item
    text, code = binary(args, src.encode(), "stablehlo")
    match = re.search(r'communicator_accesses = \[(.*?)\]', text)
    observed = [list(map(int, r.split(", "))) for r in re.findall(r"array<i64: (.*?)>", match[1] if match else "")]
    control = True
    if key == ["embedded"]:
        changed = text.replace("array<i64: 2, 1, 1, 2>", "array<i64: 2, 1, 0, 1>", 1)
        result = subprocess.run([args.opt], input=changed, capture_output=True, text=True)
        control = result.returncode == 1 and "stale semantic facts" in result.stderr
    process = invoke(args, code, inputs)
    expected = dict(outputs=encode(outputs), intermediates=[encode(g) for g in intermediates])
    actual = {}
    if not process.returncode:
        parsed = json.loads(process.stdout)
        actual = dict(outputs=parsed["outputs"], intermediates=[r["results"] for r in parsed["trace"]])
    return dict(id=key, **evidence(process, code, inputs), reference=digest(expected), actual=digest(actual),
                order=order, observed=observed, control=control, error=process.stderr.decode()[:190],
                matched=control and expected == actual and order == observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    population = list(samples()) + list(extended_samples())
    assert len({digest(r[0]) for r in population}) == len(population) == 200
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(check, population))
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [row for row in rows if not row["matched"]]
    if bad:
        raise AssertionError(f"{len(bad)} unresolved collective observations, first {bad[0]['id']} {bad[0]['error']}")
