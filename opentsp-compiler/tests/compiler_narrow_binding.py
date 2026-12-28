"""Check canonical word transport independently of the compiler's target and type table."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import ml_dtypes
import numpy as np

import compiler_device_execution as d


FORMATS = {
    "i2": ("int2", 2), "u2": ("uint2", 2), "i4": ("int4", 4), "u4": ("uint4", 4),
    "f4E2M1FN": ("float4_e2m1fn", 4),
    "f8E4M3FN": ("float8_e4m3fn", 8), "f8E4M3FNUZ": ("float8_e4m3fnuz", 8),
    "f8E5M2": ("float8_e5m2", 8), "f8E5M2FNUZ": ("float8_e5m2fnuz", 8),
    "f8E8M0FNU": ("float8_e8m0fnu", 8),
}


def test(profile, name, dtype, bits):
    lanes = d.PROFILES[profile]
    size = (1 << bits) + 1
    words = np.arange(size, dtype=np.int32) % (1 << bits)
    payload = words.astype(np.uint8).view(getattr(ml_dtypes, dtype))
    if name.startswith("i"):
        words[words >= 1 << (bits - 1)] -= 1 << bits
    ports = [dict(dtype=name, role="data", name="x", shape=[size])]
    windows = [[0, i, min(lanes, size-i), 0] for i in range(0, size, lanes)]
    abi = dict(version=2, rank=0, lanes=lanes, inputs=windows, outputs=windows, input_types=ports, output_types=ports)
    homes = [dict(addr=i, slices=[0, 1, 2, 3], dtype="i32") for i in range(len(windows))]
    m = dict(vector_abi=abi, text_words=[], preload=[], results=homes,
             args=[dict(index=i, home=h) for i, h in enumerate(homes)])

    class Transport:
        def __init__(self):
            self.memory = {}
        def write_vec(self, slices, addr, data):
            _, start, n, _ = windows[addr]
            assert data.dtype == np.int32
            np.testing.assert_array_equal(data[:n], words[start:start+n])
            self.memory[addr] = data.copy()
        def run(self, delta):
            self.memory[0][0] += delta
            return 1
        def read_vec(self, slices, addr, dtype):
            assert dtype == np.int32
            return self.memory[addr]
    row = dict(id=profile+"/"+name, accepted=False, rejected=[])
    for delta in (0, 1, 1 << bits, -(1 << bits)):
        with patch.object(d.iss, "Machine", return_value=Transport()):
            try:
                d.execute(profile, delta, m, {"x": payload}, {"x": payload})
            except (RuntimeError, StopIteration) as exc:
                row["missing"] = str(exc) or type(exc).__name__
            except AssertionError as exc:
                assert delta and ("noncanonical" in str(exc) if abs(delta) > 1 else "x" in str(exc)), exc
                row["rejected"].append(delta)
            else:
                assert delta == 0
                row["accepted"] = True
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    rows = [test(p, k, *v) for p in ("ref", "mini") for k, v in FORMATS.items()]
    args.report.write_text(json.dumps(rows) + "\n")
    assert len(rows) == 20
    assert all(r["accepted"] and len(r["rejected"]) == 3 for r in rows), rows
