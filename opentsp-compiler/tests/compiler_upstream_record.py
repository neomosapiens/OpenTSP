"""Write the record of the upstream population that compiler_upstream_execution.fingerprint checks.

Some upstream feeds and results are computed with NumPy when they are collected, so their last bits depend on the
vector instructions of the host. Those are found by collecting twice, the second time without them, and stored as values.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import compiler_upstream_execution as upstream


def main():
    entries = upstream.inventory()
    digests = {e[0]: [bytes(d) for d in upstream.contents(e)] for e in entries}
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({k: [d.hex() for d in v] for k, v in digests.items()}))
        return
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    second = upstream.RECORD.with_suffix(".tmp")
    features = ",".join(f for f in __cpu_dispatch__ if __cpu_features__.get(f))
    subprocess.run([sys.executable, "-W", "ignore", __file__, second], check=True,
                   env=dict(os.environ, NPY_DISABLE_CPU_FEATURES=features))
    plain = json.loads(second.read_text())
    second.unlink()
    arrays, stored = {}, {}
    for entry in entries:
        for column in (1, 2):
            known = digests[entry[0]][column]
            if known.hex() != plain[entry[0]][column] and known not in stored:
                stored[known] = len(stored)
                for i, value in enumerate(upstream.values(entry, column)):
                    arrays[f"{known.hex()}/{i}"] = value
    names = sorted(digests)
    table = np.frombuffer(b"".join(b"".join(digests[n]) for n in names), np.uint8).reshape(len(names), 3, -1)
    np.savez_compressed(upstream.RECORD, names=np.array(names), digests=table, **arrays)
    print(f"{len(names)} entries, {len(stored)} stored feed or result sets, {upstream.RECORD.stat().st_size} bytes")


if __name__ == "__main__":
    main()
