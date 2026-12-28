"""Execute all 52 upstream ONNX random/distribution graphs against an independent Philox4x32-10 oracle on the ISS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct

import numpy as np
from onnx import AttributeProto, TensorProto, helper as h

import compiler_device_execution as d
from compiler_device_upstream import bindings
from compiler_ir_evaluation import tensor
from compiler_upstream_execution import equal, fingerprint, inventory, numerical, pack
from worker_pool import available_jobs

NONCE = 1153


def philox4x32(key_lo, key_hi, ctr_lo, ctr_hi=0):
    w0, w1, w2, w3 = ctr_lo & 0xFFFFFFFF, (ctr_lo >> 32) & 0xFFFFFFFF, ctr_hi & 0xFFFFFFFF, (ctr_hi >> 32) & 0xFFFFFFFF
    k0, k1 = key_lo & 0xFFFFFFFF, key_hi & 0xFFFFFFFF
    for _ in range(10):
        hi0, lo0 = (0xD2511F53 * w0) >> 32, (0xD2511F53 * w0) & 0xFFFFFFFF
        hi1, lo1 = (0xCD9E8D57 * w2) >> 32, (0xCD9E8D57 * w2) & 0xFFFFFFFF
        w0, w1, w2, w3 = hi1 ^ w1 ^ k0, lo1, hi0 ^ w3 ^ k1, lo0
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return w0, w1, w2, w3


def uniform_f32(seed, count):
    out = np.empty(count, dtype=np.float32)
    scale = np.float32(2.0 ** -24)
    for i in range(count):
        w0, _, _, _ = philox4x32(seed, 0, i, 0)
        out[i] = np.float32(w0 >> 8) * scale
    return out


def uniform_f64(seed, count):
    out = np.empty(count, dtype=np.float64)
    for i in range(count):
        w0, w1, _, _ = philox4x32(seed, 0, i, 0)
        out[i] = struct.unpack("<d", struct.pack("<II", w1, 0x3FF00000 | (w0 >> 12)))[0] - 1.0
    return out


def node_seed(node):
    for a in node.attribute:
        if a.name == "seed":
            if a.type == AttributeProto.INT:
                return int(a.i) & 0xFFFFFFFF, True
            val = float(h.get_attribute_value(a))
            return int(math.fmod(val, 4294967296.0)) & 0xFFFFFFFF, True
    return NONCE, False


def expected_outputs(group, graph, inputs, frozen_expected):
    n0 = graph.graph.node[0]
    seed, has_seed = node_seed(n0)
    x = list(inputs.values())[0]
    outs = list(graph.graph.output)
    opset = next(op.version for op in graph.opset_import if op.domain == "")

    if n0.op_type == "Bernoulli":
        u = uniform_f64(seed, x.size) if x.dtype == np.float64 else uniform_f32(seed, x.size)
        x_cmp = x.reshape(-1) if x.dtype == np.float64 else x.astype(np.float32).reshape(-1)
        flags = (x_cmp > u).reshape(x.shape)
        out_dt = h.tensor_dtype_to_np_dtype(outs[0].type.tensor_type.elem_type)
        y = flags.astype(out_dt)
        codes = {"success": 0, "invalid_shape": 2}
        return {outs[0].name: y}, True, (None if has_seed else NONCE), codes

    if group == "expanded":
        assert [n.op_type for n in graph.graph.node] == ["RandomUniformLike", "Greater", "Cast"]
        dt_attr = next((a.i for a in n0.attribute if a.name == "dtype"), TensorProto.FLOAT)
        u = uniform_f64(seed, x.size) if dt_attr == TensorProto.DOUBLE else uniform_f32(seed, x.size)
        u = u.reshape(x.shape)
        flags = np.greater(u, x.astype(u.dtype))
        out_dt = h.tensor_dtype_to_np_dtype(outs[0].type.tensor_type.elem_type)
        y = flags.astype(out_dt)
        return {outs[0].name: y}, True, (None if has_seed else NONCE), None

    assert n0.op_type == "Dropout"
    vals = list(inputs.values())
    has_ratio = len(vals) >= 2
    has_train = len(vals) >= 3
    if has_ratio:
        ratio = float(vals[1].item())
    else:
        ratio = next((float(h.get_attribute_value(a)) for a in n0.attribute if a.name == "ratio"), 0.5)
    is_test = next((int(h.get_attribute_value(a)) for a in n0.attribute if a.name == "is_test"), 1)
    active_region = has_train or (opset < 7 and not is_test)
    active = ratio != 0.0 and (bool(vals[2].item()) if has_train else (opset < 7 and not is_test))
    codes = {"success": 0, "invalid_shape": 2} if has_ratio else None
    r_seed = (None if (has_seed or not active_region) else NONCE)
    if not active:
        y = x.copy()
        mask = np.ones(x.shape, dtype=np.bool_)
        res = [y, mask][: len(outs)]
        encoded = [pack(v.type, a) for v, a in zip(outs, frozen_expected, strict=True)]
        assert equal(encoded, list(map(tensor, res)), True)
        return {o.name: v for o, v in zip(outs, res, strict=True)}, True, r_seed, codes

    use_f64 = x.dtype == np.float64 or (has_ratio and vals[1].dtype == np.float64)
    u = (uniform_f64(seed, x.size) if use_f64 else uniform_f32(seed, x.size)).reshape(x.shape)
    r_cmp = np.float64(vals[1].item()) if use_f64 else np.float32(vals[1].item())
    keep = u >= r_cmp
    if use_f64:
        scale = np.float64(1.0) / (np.float64(1.0) - np.float64(r_cmp))
        y = np.where(keep, x.astype(np.float64) * scale, np.float64(0.0)).astype(x.dtype)
    else:
        scale = np.float32(1.0) / (np.float32(1.0) - np.float32(r_cmp))
        y = np.where(keep, (x.astype(np.float32) * scale).astype(x.dtype), np.zeros_like(x))
    res = [y, keep][: len(outs)]
    return {o.name: v for o, v in zip(outs, res, strict=True)}, False, r_seed, codes


def check(case):
    key, group, graph, (xs, ys) = case
    source = graph.SerializeToString(deterministic=True)
    inputs = bindings(graph.graph.input, xs)
    expected, exact, r_seed, codes = expected_outputs(group, graph, inputs, ys)
    rows = []
    for profile in d.PROFILES:
        for mode in ("mandatory", "selected"):
            row = dict(
                id=f"{key}/{profile}/{mode}",
                source=d.digest(source),
                comparison=exact,
                feeds=[d.digest(x.tobytes()) for x in inputs.values()],
                expected={k: tensor(x) for k, x in expected.items()},
                observed={},
            )

            def compare(port, actual, ref, row=row):
                value = tensor(actual)
                row["observed"][port] = value
                assert numerical(row["expected"][port], value, exact), (port, actual, ref)

            try:
                elf, manifest, info = d.compile_program(args, profile, mode, source)
                row.update(info)
                status = 0 if codes else None
                result = d.execute(
                    profile,
                    elf,
                    manifest,
                    inputs,
                    expected,
                    status,
                    codes,
                    comparator=compare,
                    random_seed=r_seed,
                )
                row.update(cycles=result["cycles"], status=result["status"])
                assert row["observed"].keys() == row["expected"].keys() and row["cycles"] > 0
            except (AssertionError, KeyError, TypeError, ValueError, RuntimeError, StopIteration) as exc:
                row["failure"] = str(exc)[:700]
            rows.append(row)
    if all("failure" not in r for r in rows):
        ref_obs = rows[0]["observed"]
        for r in rows[1:]:
            assert r["observed"] == ref_obs, (key, r["id"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    population = inventory()
    assert (
        len(population) == 4816
        and fingerprint(population) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    )
    cases = [
        c
        for c in population
        if c[1] == "distribution"
        or (c[1] == "expanded" and any(n.op_type == "RandomUniformLike" for n in c[2].graph.node))
    ]
    assert len(cases) == 52
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as pool:
        rows = [row for group in pool.map(check, cases) for row in group]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    assert {r["id"] for r in rows} == {
        f"{c[0]}/{p}/{m}" for c in cases for p in d.PROFILES for m in ("mandatory", "selected")
    }
    assert len(rows) == 52 * d.VARIANTS_PER_CASE
    failed = [r for r in rows if "failure" in r]
    assert not failed, (len(failed), failed[0]["id"], failed[0]["failure"])
