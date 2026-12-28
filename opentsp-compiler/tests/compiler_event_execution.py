"""Reconstruct state and communicator occurrences from physical input values in the observer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compiler_export_check import archive
from compiler_ir_evaluation import tensor
from compiler_serving_semantics import Branching
from compiler_structured_effects import cases
from compiler_structured_execution import execute, lower


def snapshots(key, tokens):
    if key == "ranks":
        feeds = np.arange(32, dtype=np.float32).reshape(2, 16) - 21
        r = np.maximum(feeds[0], feeds[1])
        s = r + r
        return feeds, [(feeds, [r, r]), ([r, r], [s]), ([s], [s, s])]
    if key == "Aliased":
        pool = np.array([[2., 3.], [-1., 9.]], np.float32)
        x = np.array([1, 3, -5, 7], np.float32)
        feeds = [pool, x]
        new = pool + x.reshape(2, 2)
        return feeds, [([pool], [pool]), ([pool], [pool]), ([pool.ravel()], [new.ravel()]),
                       ([new], [new]), ([new], [new])]
    value = np.array([3, -2], np.float32)
    x = np.array([-7, 19], np.float32)
    middle = value + x
    end = middle - value
    states = [value, end] if key.startswith("functional/") else [value, middle, end]
    return [value, x], [([states[t[-2]]], [states[t[-1]]]) for t in tokens]


def fixtures():
    for key, fmt, source, accesses in cases():
        if key != "merge":
            feeds, pairs = snapshots(key, accesses)
            yield key, fmt, source, accesses, feeds, pairs
    pool = np.arange(12, dtype=np.float32).reshape(4, 3)
    index = np.array([2], np.int64)
    a = np.array([[8, 10, -1]], np.float32)
    b = np.array([[-3, -2, 16]], np.float32)
    inputs = [pool, index, a, b]
    source = archive(torch.export.export(Branching(), tuple(map(torch.from_numpy, inputs))))
    states = [pool, pool.copy(), pool.copy()]
    states[1][index] = a
    states[2][index] = b
    accesses = [[0,0,0,0,1], [1,0,0,0,2], [2,0,0,0,0], [3,0,0,1,1], [4,0,0,2,2],
                [5,3,0,1,1], [5,4,0,0,0], [5,5,0,2,2]]
    yield "fork", "export", source, accesses, inputs, [([states[a[-2]]], [states[a[-1]]]) for a in accesses]


def check(key, fmt, source, accesses, feeds, pairs):
    code = lower(args, source, fmt)
    expected = [dict(access=t, before=list(map(tensor, x)), after=list(map(tensor, y)))
                for t, (x, y) in zip(accesses, pairs, strict=True)]
    row = dict(id=key, expected=expected, matched=True)
    for mode in ("mandatory", "selected"):
        p, data = execute(args, code, feeds, mode)
        observed = data.get("events", [])
        row[mode] = dict(exit=p.returncode, error=p.stderr.decode()[:280], observed=observed)
        row["matched"] &= data.get("mode") == mode and expected == observed
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    records = [check(*fixture) for fixture in fixtures()]
    Path(args.report).write_text(json.dumps(records) + "\n")
    bad = [r["id"] for r in records if not r["matched"]]
    if bad or len({r["id"] for r in records}) != 7:
        raise AssertionError(f"Incorrect dynamic access order, versions or storage bytes for {bad}")
