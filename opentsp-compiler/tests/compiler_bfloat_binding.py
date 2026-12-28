"""Adverse controls for the test runner's split-word ABI, independent of lowering."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ml_dtypes import bfloat16

import compiler_device_execution as d


def check(profile):
    lanes = d.PROFILES[profile]
    raw = np.arange(lanes + 1, dtype=np.uint16) + 0x8000
    raw[-3:] = (0x7f81, 0xffc2, 0x3f80)
    payload = raw.view(bfloat16)
    ports = [dict(name="x", shape=[lanes+1], role="data", dtype="bf16")]
    windows = [[0, 0, lanes, 0], [0, lanes, 1, 0]]
    abi = dict(version=2, rank=0, input_types=ports, output_types=ports, inputs=windows, outputs=windows, lanes=lanes)
    home = [dict(addr=i, dtype="i32", slices=[0, 1, 2, 3]) for i in range(2)]
    manifest = dict(vector_abi=abi, text_words=[], preload=[], results=home,
                    args=[dict(index=i, home=h) for i, h in enumerate(home)])
    class Transport:
        def __init__(self):
            self.memory = {}
        def write_vec(self, slices, addr, data):
            assert data.dtype == np.int32
            n = windows[addr][2]
            np.testing.assert_array_equal(data[:n], raw[addr*lanes:addr*lanes+n].astype(np.int32))
            self.memory[addr] = data.copy()
        def run(self, elf):
            self.memory[1][0] += elf
            return 1
        def read_vec(self, slices, addr, dtype):
            assert dtype == np.int32
            return self.memory[addr]

    row = dict(id=profile, accepted=False, rejected=[])
    for corruption in (0, 1, 65536, -65536):
        with patch.object(d.iss, "Machine", return_value=Transport()):
            try:
                d.execute(profile, corruption, manifest, {"x": payload}, {"x": payload})
            except (RuntimeError, StopIteration) as exc:
                row["missing"] = str(exc) or type(exc).__name__
                continue
            except AssertionError as exc:
                assert corruption and ("noncanonical" in str(exc) if abs(corruption) >= 65536 else "x" in str(exc))
                row["rejected"].append(corruption)
            else:
                assert corruption == 0
                row["accepted"] = True
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    rows = [check(p) for p in ("mini", "ref")]
    args.report.write_text(json.dumps(rows) + "\n")
    assert all(r["accepted"] and r["rejected"] == [1, 65536, -65536] for r in rows), rows
