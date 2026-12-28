"""Negative controls for extracting and applying pinned StableHLO expectations."""
import argparse
import json
from pathlib import Path

try:
    from compiler_stable_fixtures import fixtures, judge
except ModuleNotFoundError as e:
    if e.name != "compiler_stable_fixtures":
        raise
    fixtures = None


def controls():
    if fixtures is None:
        yield dict(id="population", matched=False, error="missing independent extraction and comparison")
        return
    cases = list(fixtures(args))
    active = [c for c in cases if "checks" in c]
    count = (len(cases), len(active), sum(len(c["checks"]) for c in active))
    yield dict(id="population", observed=count, matched=count == (560, 502, 513))
    # Check the encoder independently of tspc-ir-check, including MLIR's
    # packed Boolean convention, little endian FP and complex lanes.
    probes = [
        ("i1", "bool", "010001", "[true, false, true]"),
        ("i2", "int2", "ff0001", "[-1, 0, 1]"),
        ("ui4", "uint4", "0e0003", "[14, 0, 3]"),
        ("f32", "float32", "0000803f0000004000004040", "[1.0, 2.0, 3.0]"),
        ("complex<f32>", "complex64", "0000803f0000004000004040000080400000a0400000c040",
         "[(1.0,2.0),(3.0,4.0),(5.0,6.0)]"),
    ]
    for ty, dtype, value, want in probes:
        typ = f"tensor<3x{ty}>"
        check = f'"check.expect_eq_const"(%r) <{{value = dense<{want}> : {typ}}}> : ({typ}) -> ()'
        v = dict(dtype=dtype, shape=[3], bytes=value)
        bad = dict(v, bytes="00" * (len(value) // 2))
        results = [judge(args, [check], r) is None for r in
                   ([v], [bad], [], [v, v], [dict(v, dtype="wrong")], [dict(v, shape=[1, 3])], [dict(v, bytes=value[2:])])]
        yield dict(id=ty, results=results, matched=results == [True] + [False] * 6)
    check = '"check.expect_almost_eq_const"(%r) <{tolerance = 1.000000e-01 : f64, value = dense<5.0> : tensor<f32>}> : (tensor<f32>) -> ()'
    import struct
    results = [judge(args, [check], [dict(dtype="float32", shape=[], bytes=struct.pack("<f", v).hex())]) is None
               for v in (5.05, 5.21)]
    yield dict(id="tolerance", results=results, matched=results == [True, False])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report", "source", "tools"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    rows = list(controls())
    args.report.write_text(json.dumps(rows) + "\n")
    bad = [x["id"] for x in rows if not x["matched"]]
    assert len(rows) == 7 and not bad, f"StableHLO example accounting or verdict controls failed {bad}"
