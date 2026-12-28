"""Require deterministic text payloads, never a platform object layout."""
import argparse
import json
from pathlib import Path

import numpy as np

from compiler_ir_evaluation import tensor, digest
from compiler_upstream_execution import equal


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    observations = []
    for key, a, values in [
        ("zero", np.empty((2, 0), object), []),
        ("scalar", np.asarray("ß🍉"), ["c39ff09f8d89"]),
        ("utf8", np.asarray([[b"ab", "天", "a\0b", "", "Ñ"]], object),
         ["6162", "e5a4a9", "610062", "", "c391"]),
        ("strided", np.asarray([["a", "á"], ["b", "c"]]).T, ["61", "62", "c3a1", "63"]),
        ("bytes", np.asarray([b"hello", b"x"]), ["68656c6c6f", "78"]),
    ]:
        expected = dict(dtype="string", shape=list(a.shape), strings=values)
        actual = tensor(a)
        changed = dict(expected, strings=values + [""])
        valid = (expected == actual == tensor(a.copy()) and equal([expected], [actual], True)
                 and not equal([expected], [changed], False))
        observations.append(dict(id=key, expected=expected, matched=valid,
                                 observed=digest(actual) if actual.get("dtype") == "string" else "wrong kind"))
    try:
        tensor(np.array([object()], object))
    except TypeError:
        valid = True
    else:
        valid = False
    observations.append(dict(id="invalid-member", matched=valid))
    Path(args.report).write_text(json.dumps(observations) + "\n")
    failures = [r["id"] for r in observations if not r["matched"]]
    assert not failures, f"unsafe or lossy tensor string representation {failures}"
