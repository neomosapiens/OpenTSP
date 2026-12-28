"""Track the exact binary64 meaning of scalars written by the public PT2 exporter."""
import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import zipfile

import torch

from compiler_export_check import archive, replace_json


class Fill(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = values

    def forward(self, x):
        return tuple(torch.full_like(x, a) for a in self.values)


def samples():
    return [("signed", [-0., 0., -0.]), ("integer-valued", [1., -2., float(2**53)]),
            ("tiny", [5e-324, -5e-324, 2.2250738585072014e-308]),
            ("extreme", [1.7976931348623157e+308, -1.7976931348623157e+308]),
            ("exceptions", [float("inf"), float("-inf"), float("nan")])]


def encode(v):
    f = float(v)
    return "nan" if math.isnan(f) else struct.pack(">d", f).hex()


def captured(values):
    module = Fill(values)
    x = torch.ones(2, dtype=torch.float64)
    ep = torch.export.export(module, (x,), strict=False)
    source = archive(ep)
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        name, = [k for k in z.namelist() if k.endswith("/models/model.json")]
        body = json.loads(z.read(name))["graph_module"]["graph"]
        raw = [next(item["arg"]["as_float"] for item in node["inputs"] if item["name"] == "fill_value")
               for node in body["nodes"]]
        assert list(map(encode, raw)) == list(map(encode, values))
    return source, x, module(x)


def floats(text):
    pairs = re.findall(r"as_float = ([^ ]+) : (i64|f64)", text)
    return [encode(struct.unpack(">d", bytes.fromhex(s[2:]))[0] if s.startswith("0x") else s)
            for s, _ in pairs]


def check(key, values):
    data, _, _ = captured(values)
    row = dict(id=key, expected=[encode(v) for v in values for _ in range(2)],
               source=sha256(data).hexdigest(), matched=True)
    for stage, command in [("imported", [args.driver, "--format=export"]),
                           ("semantic", [args.opt, "--tsp-semantics"]),
                           ("structured", [args.opt, "--tsp-structure"])]:
        r = subprocess.run(command, input=data, capture_output=True)
        if r.returncode:
            return dict(row, matched=False, stage=stage, error=r.stderr.decode()[:240])
        data = r.stdout
        row[stage] = floats(data.decode())
        row["matched"] &= row[stage] == row["expected"]
    return row


def malformed(value):
    source, _, _ = captured([1.])

    def change(obj):
        inputs = obj["graph_module"]["graph"]["nodes"][0]["inputs"]
        record = next(i for i in inputs if i["name"] == "fill_value")
        record["arg"]["as_float"] = value

    raw = replace_json(source, change)
    r = subprocess.run([args.driver, "--format=export"], input=raw, capture_output=True)
    return dict(id="invalid/" + str(value), exit=r.returncode, diagnostic=r.stderr.decode()[:180],
                matched=r.returncode == 1 and not r.stdout and b"torch argument type differs" in r.stderr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = [check(*case) for case in samples()] + [malformed(v) for v in ("Inf", "NaN!", "2.0", True)]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 9 and not failed, f"export scalar identity or diagnostic lost {failed}"
