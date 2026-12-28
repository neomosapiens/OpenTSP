"""Reconstruct each requested serving stage from original eager input tensors."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from compiler_serving_semantics import cases, archive, fx
from compiler_ir_evaluation import digest, tensor


def stages(name, options, args):
    rows = []
    x = args[0]

    def put(key, value):
        rows.append([key, tensor(value.detach().flatten().numpy())])

    if name.startswith("quantized_linear"):
        size = options[0]
        for row in x:
            def dynamic(chunk):
                peak = chunk.abs().max()
                scale = (peak * (1 / 127)).clamp_min(2.**-120)
                inv = torch.rsqrt(scale.double()).float().square()
                put("absolute_max", peak)
                put("reciprocal_scale", torch.stack([scale, inv]))
                return scale, inv

            if name == "quantized_linear":
                scale, inv = args[3]
            elif name.endswith("_dynamic"):
                scale, inv = dynamic(row)
            total = torch.zeros(args[1].shape[0])
            for i, piece in enumerate(row.split(size)):
                if name.endswith("_groupwise"):
                    scale, inv = dynamic(piece)
                codes = (piece * inv).round().clamp(-127, 127).long()
                dots = args[1][:, i*size:(i+1)*size].long() @ codes
                weighted = dots.int().float() * args[2][i]
                total += weighted * scale
                put("round_clip", codes)
                put("integer_dot", dots.int().long())
                put("scale_weight", weighted)
                put("scale_activation", total)
    elif name in ("kv_write", "state_write", "state_read", "read_rows"):
        ids = args[2 if name == "kv_write" else 1].long().flatten() % len(x)
        current = x.clone()
        for i, slot in enumerate(ids):
            put("resolve_row", slot)
            if name.endswith("write"):
                current[slot] = args[1 if name == "kv_write" else 2][i]
                put("ordered_update", current)
            else:
                put("take_row", x[slot])
    elif name in ("vocab_argmax", "topk_mask"):
        for row in x:
            k = options[0] if options else 1
            order = torch.argsort(row, stable=True, descending=True)[:k]
            put("rank_pair", order)
            if name == "vocab_argmax":
                put("emit_pair", torch.stack([row[order[0]], order[0].float()]))
            else:
                put("emit_mask", torch.zeros_like(row).index_fill(0, order, 1))
    elif name.startswith("rope"):
        d = options[0] if options else x.shape[-1]
        ids = torch.arange(x.numel()).reshape(x.shape)
        if name.endswith("interleaved"):
            ids[..., -d:] = ids[..., -d:].reshape(-1, 2).flip(1).reshape(ids[..., -d:].shape)
        else:
            ids[..., :d] = ids[..., :d].roll(d // 2, -1)
        put("pair_coordinates", ids)
        put("weighted_pair", x * args[1] + x.flatten()[ids] * args[2])
    elif name == "moe_ffn":
        act, p0, p1, pre, half = options or ("silu", 0., 0., False, True)
        cast = lambda v: v.half().float() if half else v
        for t, token in enumerate(x):
            total = torch.zeros_like(token)
            for e, weight in enumerate(args[1][t]):
                gate, up = (args[2][e].float() @ cast(token)).chunk(2)
                put("gate_product", gate)
                put("up_product", up)
                if act == "silu" and p0:
                    gate, up = gate.clamp_max(p0), up.clamp(-p0, p0)
                sigmoid = gate.sigmoid()
                if act == "situ":
                    gate = p0 * (gate / p0).tanh()
                    if p1:
                        up = p1 * (up / p1).tanh()
                value = cast(gate * sigmoid * up * (weight if pre else 1.))
                down = args[3][e].float() @ value
                total += down if pre else down * weight
                put("activate", value)
                put("down_product", down)
                put("weight_and_sum", total)
    else:
        for i, q in enumerate(x):
            if name.startswith("paged_attention"):
                block = options[0]
                pos = torch.arange(int(args[4][i]))
                ids = args[3][i, pos // block].long() * block + pos % block
                put("resolve_page", ids)
                key, value = args[1][ids], args[2][ids]
                bias = args[5][i, ids] if len(args) > 5 else torch.zeros(len(ids))
            elif name == "dual_attn_pool_sink":
                key = value = torch.cat([args[1], args[3]])
                bias = torch.cat([args[2][i], args[4][i]])
            else:
                assert name == "attn_pool_sink"
                key, value, bias = args[1], args[2], args[3][i]
            live = ~torch.isneginf(bias)
            for h, query in enumerate(q):
                head = h * key.shape[1] // len(q)
                score = (key[live, head].float() @ query) * (query.numel()**-.5)
                put("scaled_dot", score)
                score += bias[live]
                if name != "paged_attention":
                    put("apply_mask", score)
                if name.endswith("_sink"):
                    score = torch.cat([score, args[-1][h:h+1]])
                    put("include_sink", score[-1])
                prob = score.softmax(0)[:int(live.sum())]
                put("normalize", prob)
                put("value_product", prob @ value[live, head].float())
    return rows


def same(expected, actual, tolerant):
    if expected == actual:
        return True
    if expected[0] != actual[0] or not tolerant or expected[1]["dtype"] != "float32":
        return False
    if actual[1].get("shape") != expected[1]["shape"] or actual[1].get("dtype") != "float32":
        return False
    x, y = [np.frombuffer(bytes.fromhex(v[1]["bytes"]), np.float32) for v in (expected, actual)]
    return np.allclose(x, y, rtol=2.e-5, atol=2.e-6)


def trial(case, name, fmt, call, inputs):
    expected = stages(name, call.scalars, inputs)
    if fmt == "export":
        data = archive(torch.export.export(call, inputs, strict=False))
    else:
        specs = [(f"a{i}", list(t.shape), fx.DT[t.dtype], "runtime") for i, t in enumerate(inputs)]
        data = fx.module(call, specs, inputs).replace("opentsp.", case.split("/")[0] + ".").encode()
    data = subprocess.check_output([args.driver, "--format=" + fmt], input=data)
    data = subprocess.check_output([args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"], input=data)
    row = dict(id=case, expected=expected, matched=True)
    loose = name == "moe_ffn" or "attn_pool" in name or "attention" in name
    with tempfile.TemporaryDirectory() as root:
        feed = Path(root) / "args.json"
        feed.write_text(json.dumps([tensor(x.numpy()) for x in inputs]))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            result = subprocess.run([args.evaluator, feed, root], input=data, env=env, capture_output=True, check=True)
            observed = json.loads(result.stdout)
            assert observed["level"] == 1 and observed["mode"] == mode
            stages_seen = observed["dispatch"][:-1]
            parent = observed["dispatch"][-1]
            assert parent["opcode"] == name and all(t["node"] == parent["node"] for t in stages_seen)
            assert mode != "mandatory" or all(not d["optional"] and d["provider"] == "mandatory"
                                               for d in observed["dispatch"])
            actual = [[t["opcode"], t["results"][0]] for t in stages_seen]
            bad = [i for i, (a, b) in enumerate(zip(expected, actual)) if not same(a, b, loose)]
            row[mode] = dict(actual=actual, wrong=bad, dispatch=digest(observed["dispatch"]))
            row["matched"] &= len(actual) == len(expected) and not bad
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    rows = [trial(*case) for case in cases()]
    assert len(rows) == len({r["id"] for r in rows}) == 90
    args.report.write_text(json.dumps(rows) + "\n")
    failures = [r["id"] for r in rows if not r["matched"]]
    assert not failures, f"wrong or absent serving stage values in {len(failures)} invocations {failures[:3]}"
