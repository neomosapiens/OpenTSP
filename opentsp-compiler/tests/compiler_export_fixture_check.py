"""A PT2 evidence fixture must not serialize uninitialized example tensors."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import torch
from compiler_export_numbers import captured, samples


def check(name, options):
    archives = []
    finite = []
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    for pattern in (0.5, -7.):
        # Perturb allocator reuse, then inspect the actual public archive.
        torch.full((2,), pattern, dtype=torch.float64)
        blob, example, _ = captured(options)
        (x,), _ = torch.export.load(io.BytesIO(blob)).example_inputs
        finite.append(bool(torch.isfinite(x).all() and torch.equal(example, x)))
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            archives.append({k: sha256(z.read(k)).hexdigest() for k in z.namelist()})
    changed = [k for k in archives[0] if archives[0][k] != archives[1].get(k)]
    return dict(id=name, initialized=finite, changed=changed, matched=all(finite) and archives[0] == archives[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    rows = [check(*case) for case in samples()]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    assert not bad, f"uninitialized or unstable PT2 example inputs {bad}"
