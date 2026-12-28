"""Require signed and exceptional elements in typed export list arguments."""
import argparse
import json
import re
from pathlib import Path
import subprocess

import torch

from compiler_export_check import archive, replace_json
from compiler_export_numbers import encode


class Scale(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = values

    def forward(self, x, y, z):
        return torch.ops.aten._foreach_mul.ScalarList([x, y, z], self.values)


def check(key, values, bad=False):
    ep = torch.export.export(Scale(values), (torch.ones(1), torch.ones(2), torch.ones(3)), strict=False)
    payload = archive(ep)
    if bad:
        def invalid(obj):
            for f in obj["graph_module"]["graph"]["nodes"][0]["inputs"]:
                if "as_floats" in f["arg"]:
                    f["arg"]["as_floats"][1] = "bad"
        payload = replace_json(payload, invalid)
    p = subprocess.run([args.driver, "--format=export"], input=payload, capture_output=True)
    if bad:
        return dict(id=key, matched=p.returncode == 1 and b"torch argument type differs" in p.stderr,
                    error=p.stderr.decode()[:180])
    expected = list(map(encode, values))
    row = dict(id=key, expected=expected, matched=False)
    if p.returncode:
        return dict(row, error=p.stderr.decode()[:200])
    ir = subprocess.check_output([args.opt, "--verify-roundtrip"], input=p.stdout)
    lists = re.findall(rb"as_floats = \[([^\]]*)\]", ir)
    def decode(v):
        raw = v.strip().split()[0].decode()
        if raw.startswith("0x"):
            import struct
            return encode(struct.unpack(">d", bytes.fromhex(raw[2:]))[0])
        return encode(raw)
    observed = [[decode(v) for v in group.split(b",")] for group in lists]
    return dict(row, observed=observed, matched=observed == [expected, expected])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = [check("signed", [-0., 2., .5]), check("special", [float("inf"), float("-inf"), float("nan")]),
            check("invalid", [3., 2., 1.], True)]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert not failed, f"invalid PT2 floating lists {failed}"
