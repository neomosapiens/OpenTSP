"""Check frontend-specific iteration, effects, protocol binding and helper order."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import torch

from compiler_alias_execution import Change
from compiler_collective_source_check import fixtures as collectives, embedded
from compiler_composite_check import capture, fixtures, fx, SERVING
from compiler_dialect_execution import source as control
from compiler_export_check import (Conditional, Lifted, Loop, Many, Mixed, SharedState,
                                   SparseIndices, Stateful, archive)
from compiler_projection_execution import BATCH
from compiler_shape_dialects import HLO, project
from compiler_stablehlo_import_check import ANNOTATED


def inputs():
    for i, (key, text, fields) in enumerate(collectives()):
        yield "library/" + str(i), "stablehlo", text.encode(), [fields]
    yield "embedded", "stablehlo", embedded().encode(), [
        dict(name=f'"{name}"') for name in ("all_reduce", "reduce_scatter", "all_gather")]
    for name, text in (("loop", control), ("project", HLO), ("batch", BATCH), ("annotated", ANNOTATED)):
        yield "hlo/" + name, "stablehlo", text.encode(), []
    yield "torch/project", "export", project()[0], []
    x = torch.ones(2, 3)
    for module, args in (
        (Stateful(), (torch.ones(3, 3),)),
        (torch.fx.symbolic_trace(Many()), (torch.ones(4, 3), torch.zeros(4, 3))),
        (Conditional(), (torch.tensor(True), x, x.clone())),
        (Loop(), (x, torch.tensor(2), x.clone())), (Mixed(), (x,)), (Lifted(), (x, 2)),
        (SharedState(), (torch.zeros(2, 2),)), (SparseIndices(), (x,)),
        (Change(2, False), (torch.zeros(3, 2),)), (Change(2, True), (torch.zeros(6),))):
        program = torch.export.export(module, args, strict=False)
        yield "torch/" + type(module).__name__ + str(len(args[0].shape)), "export", archive(program), []
        if isinstance(module, Stateful):
            yield "torch/functional", "export", archive(program.run_decompositions()), []
    table = fixtures()
    assert table.keys() == SERVING.keys()
    for domain in ("opentsp", "porbeagle"):
        for name, values in table.items():
            step, args = capture(domain, name, values)
            specs = [(f"a{i}", list(t.shape), fx.DT[t.dtype], "runtime") for i, t in enumerate(args)]
            text = fx.module(step, specs, args).replace("opentsp.", domain + ".")
            yield f"composite/{domain}/stablehlo/{name}", "stablehlo", text.encode(), []
            yield f"composite/{domain}/export/{name}", "export", archive(torch.export.export(step, args)), []


def check(key, fmt, blob, requests):
    row = dict(id=key, source=sha256(blob).hexdigest(), matched=False)
    raw = subprocess.check_output([args.driver, "--format="+fmt], input=blob)
    result = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=raw, capture_output=True)
    if result.returncode:
        return dict(row, code=result.returncode, error=result.stderr.decode(errors="replace")[:250])
    row["lowered"] = sha256(result.stdout).hexdigest()
    text = result.stdout.decode()
    body = "\n".join(text.splitlines()[1:])
    errors = []
    if re.search(r'"tsp_source\.\w+"\(', body) or '"stablehlo.composite"(' in body:
        errors.append("residual")
    operations = re.search(r'tsp\.graph = \{.*?operations = \[(.*?)\]', text)
    if operations is None or not operations[1]:
        errors.append("missing graph")
    else:
        row["ops"] = json.loads("[" + operations[1] + "]")
    if requests:
        lines = [s for s in body.splitlines() if '"tsp_struct.collective"(' in s]
        if len(lines) != len(requests):
            errors.append("missing transactions")
        for line, fields in zip(lines, requests):
            for field, value in fields.items():
                if field + " = " + value not in line:
                    errors.append(field)
            if 'progress = "advance-rank-event"' not in line or 'guard = "all"' not in line:
                errors.append("missing protocol progress")
    elif key.startswith("composite/"):
        op = key.split("/")[-1]
        lines = [s for s in body.splitlines() if '"tsp_struct.serving"(' in s]
        if len(lines) != 1 or f'kernel = "{op}"' not in lines[0] or 'guard = "all"' not in lines[0]:
            errors.append("missing serving kernel")
        else:
            steps = re.findall(r'"([a-z_]+)"', lines[0].split('stages = [')[-1].split("]")[0])
            row["stages"] = steps
            if not steps or not all(k in lines[0] for k in ("reads =", "updates =", "attributes =")):
                errors.append("missing body")
            if op.startswith("quantized_linear"):
                if steps[-4:] != ["round_clip", "integer_dot", "scale_weight", "scale_activation"]:
                    errors.append("group arithmetic")
            if op in ("state_write", "kv_write") and "updates = array<i64: 0, 0>" not in lines[0]:
                errors.append("state successor")
    elif fmt == "export":
        count = raw.count(b'"tsp_source.torch"(')
        if not count or body.count('guard = "all"') != count or body.count('progress = "') != count:
            errors.append("incomplete iteration domain")
        if not re.search(r'"tsp_struct\.\w+"\(', body):
            errors.append("missing structured ops")
    elif "stablehlo." not in body:
        errors.append("lost dialect")
    if key in ("embedded", "composite/opentsp/stablehlo/quantized_linear", "torch/project"):
        assert 'progress = "' in body
        broken = text.replace('progress = "', 'progress = "bad-', 1)
        check = subprocess.run([args.opt], input=broken, text=True, capture_output=True)
        row["diagnostic"] = check.stderr[:200]
        if check.returncode != 1 or check.stdout or "structured" not in check.stderr:
            errors.append("corrupted iteration accepted")
    return dict(row, matched=not errors, errors=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = [check(*case) for case in inputs()]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["id"] for r in rows}) == len(rows) == 247
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or sum("diagnostic" in r for r in rows) != 3:
        raise AssertionError(f"{len(bad)}/{len(rows)} missing structured framework, serving or collective routes {bad[:4]}")
