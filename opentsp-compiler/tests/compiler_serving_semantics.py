"""Native serving-composite execution versus independent eager tensor operations."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

from compiler_composite_check import SERVING, archive, capture, expected_reads, fixtures, fx
from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor


def cases():
    table = fixtures()
    assert table.keys() == SERVING.keys()
    for name, values in table.items():
        for domain in ("opentsp", "porbeagle"):
            call, inputs = capture(domain, name, values)
            for fmt in ("export", "stablehlo"):
                yield f"{domain}/{fmt}/{name}", name, fmt, call, inputs
    q = torch.tensor([[.125, -.375, .625, -.625, 1.e3, -1.e3, .25], [0.] * 7,
                      [2.**-125] * 7, [1.25, 2.25, -1.7, 7., 11., -0.5, 1.]])
    w = (torch.arange(21).reshape(3,7).to(torch.int8) % 15) - 7
    for op in ("quantized_linear", "quantized_linear_dynamic", "quantized_linear_groupwise"):
        for group in (1, 3, 9):
            scale = torch.arange(1, 1+3*((7+group-1)//group)).reshape(-1, 3).float() * 0.003
            params = [torch.tensor([.25, 4.])] if op == "quantized_linear" else []
            call, args = capture("opentsp", op, [q, w, scale, *params, group])
            yield f"quantization/{op}/{group}", op, "export", call, args
    x = torch.tensor([[3., 1., 3., 3.], [-2., -2., -3., -5.]])
    for name, scalars in (("vocab_argmax", []), ("topk_mask", [2])):
        call, inputs = capture("opentsp", name, [x, *scalars])
        yield "tied/" + name, name, "export", call, inputs
    inputs = (torch.arange(12).reshape(4, 3).float(), torch.tensor([[-1, 0], [-3, 2]]))
    call, args = capture("opentsp", "read_rows", inputs)
    yield "negative-read", "read_rows", "export", call, args
    q = torch.arange(32).reshape(2, 4, 4).float() / 8 - 2
    k = torch.arange(64).reshape(8, 2, 4).half() / 32
    v = 1-k
    for name in ("rope", "rope_partial", "rope_interleaved"):
        call, inputs = capture("opentsp", name, [q, q.flip(-1), -q, *([] if name == "rope" else [2])])
        yield "rotate/" + name, name, "export", call, inputs
    mask = torch.zeros(2, 8)
    mask[0, 2] = mask[1, 4] = -torch.inf
    pages = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    lengths = torch.tensor([7, 5], dtype=torch.int32)
    sink = torch.tensor([0., 1., 2., -1.])
    for name, vals in [
        ("paged_attention", [q, k, v, pages, lengths, 4]),
        ("paged_attention_masked", [q, k, v, pages, lengths, mask, 4]),
        ("attn_pool_sink", [q, k, v, mask, sink]),
        ("dual_attn_pool_sink", [q, k[:3].clone(), mask[:, :3].contiguous(),
                                  v[3:].clone(), mask[:, 3:].contiguous(), sink])]:
        call, inputs = capture("opentsp", name, vals)
        yield "group-query/" + name, name, "export", call, inputs
    for act, clamp, pre, rounded in [("silu", 0.6, True, True), ("situ", 1.2, False, False),
                                      ("situ", 2.0, True, True)]:
        call, inputs = capture("opentsp", "moe_ffn", [q[:, 0].clone(), torch.tensor([[.1, .9], [.75, .25]]),
                               k.reshape(2, 8, 4), v.reshape(2, 4, 8)[:, :, :4].contiguous(),
                               act, clamp, .7, pre, rounded])
        yield f"experts/{act}/{pre}", "moe_ffn", "export", call, inputs


def check(case, name, fmt, step, inputs):
    if fmt == "export":
        blob = archive(torch.export.export(step, inputs, strict=False))
    else:
        specs = [(f"a{i}", list(t.shape), fx.DT[t.dtype], "runtime") for i, t in enumerate(inputs)]
        blob = fx.module(step, specs, inputs).replace("opentsp.", case.split("/")[0] + ".").encode()
    text, code = binary(args, blob, fmt)
    process = invoke(args, code, [t.numpy() for t in inputs])
    expected = step(*inputs).numpy()
    exact = name not in ("attn_pool_sink", "dual_attn_pool_sink", "paged_attention",
                         "paged_attention_masked", "moe_ffn")
    ok = False
    actual, decisions = None, []
    if process.returncode == 0:
        data = json.loads(process.stdout)
        actual, = data["outputs"]
        raw = np.frombuffer(bytes.fromhex(actual["bytes"]), actual["dtype"]).reshape(actual["shape"])
        ok = raw.shape == expected.shape and raw.dtype == expected.dtype and (
            actual == tensor(expected) if exact else np.allclose(raw, expected, rtol=2e-5, atol=2e-6))
        ok &= len(data["trace"]) == 1 and data["trace"][0]["results"] == [actual]
        decisions = data["trace"][0].get("codes", [])
    guards = []
    if name.startswith("quantized_linear"):
        x = inputs[0]
        group = step.scalars[0]
        if name == "quantized_linear":
            reciprocal = inputs[3][1]
        else:
            pieces = x.split(group, dim=-1) if name.endswith("groupwise") else (x,)
            inv = []
            for part in pieces:
                scale = (part.abs().amax(-1, True) * (1/127)).clamp_min(2.**-120)
                inv.append(torch.rsqrt(scale.double()).float().square().expand_as(part))
            reciprocal = torch.cat(inv, dim=-1)
        wanted = (x*reciprocal).round().clamp(-127, 127).int().flatten().tolist()
        ok &= decisions == wanted
        guards = ['rounding = "nearest-even"', 'clip = array<i64: -127, 127>', 'accumulator = "i32-wrap"',
                  'group_order = "ascending"', f'group_size = {group} : i64']
        if case.endswith("quantized_linear") and fmt == "export":
            changed = text.replace('rounding = "nearest-even"', 'rounding = "away"', 1)
            proc = subprocess.run([args.opt], input=changed, text=True, capture_output=True)
            ok &= proc.returncode == 1 and "stale semantic facts" in proc.stderr
    if name in ("topk_mask", "vocab_argmax"):
        guards = ['order = "value-then-lower-index"']
    missing = [g for g in guards if g not in text]
    accesses = state(text)
    write = name in ("kv_write", "state_write")
    required = [[slot, slot, 0, int(write)] for slot in expected_reads(name)]
    if write:
        required.append([0, 0, 1, 1])
    good_effect = [r[1:] for r in accesses] == required
    return dict(id=case, **evidence(process, code, [t.numpy() for t in inputs]), reference=tensor(expected),
                observed=actual, exact=exact, missing=missing, accesses=accesses,
                required=required, codes=decisions, error=process.stderr.decode()[:160],
                matched=bool(ok and good_effect and not missing))


def state(text):
    match = re.search(r'state_accesses = \[(.*?)\]', text)
    return [list(map(int, item.split(", "))) for item in re.findall(r'array<i64: (.*?)>', match[1] if match else "")]


class Branching(torch.nn.Module):
    def forward(self, pool, index, a, b):
        first = torch.ops.opentsp.state_write.default(pool, index, a)
        second = torch.ops.opentsp.state_write.default(pool, index, b)
        r0 = torch.ops.opentsp.state_read.default(pool, index)
        r1 = torch.ops.opentsp.state_read.default(first, index)
        r2 = torch.ops.opentsp.state_read.default(second, index)
        return r2, r0, r1, first, pool, second


def forks():
    inputs = torch.ones(4, 3), torch.tensor([2]), torch.ones(1, 3) * 2, torch.ones(1, 3) * -4
    step = Branching()
    text, code = binary(args, archive(torch.export.export(step, inputs)), "export")
    expected = [tensor(x.numpy()) for x in step(*inputs)]
    trace = [[expected[i]] for i in (3, 5, 1, 2, 0)]
    required = [[0,0,0,0,1], [1,0,0,0,2], [2,0,0,0,0], [3,0,0,1,1], [4,0,0,2,2],
                [5,3,0,1,1], [5,4,0,0,0], [5,5,0,2,2]]
    process = invoke(args, code, [v.numpy() for v in inputs])
    parsed = json.loads(process.stdout) if process.returncode == 0 else {}
    ok = parsed.get("outputs") == expected and [r["results"] for r in parsed.get("trace", [])] == trace
    return dict(id="fork", **evidence(process, code, [v.numpy() for v in inputs]), accesses=state(text), required=required, reference=digest([expected, trace]),
                observed=digest(parsed), matched=ok and state(text) == required)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = [check(*case) for case in cases()] + [forks()]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != len({r["id"] for r in rows}) or len(rows) != 91:
        raise AssertionError(f"{len(bad)} of {len(rows)} serving execution or effect failures including {bad[:4]}")
