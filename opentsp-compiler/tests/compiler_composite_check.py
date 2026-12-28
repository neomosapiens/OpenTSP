"""Historical torch.export serving signatures and their StableHLO decomposition bodies."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from mlir import ir
from mlir.dialects import stablehlo

from compiler_export_check import archive, replace_json
from compiler_stablehlo_import_check import SERVING

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tspc import fx, ops


class Call(torch.nn.Module):
    def __init__(self, op, scalars):
        super().__init__()
        self.op, self.scalars = op, scalars

    def forward(self, *inputs):
        return self.op(*inputs, *self.scalars)


def fixtures():
    q = torch.tensor([[[0.5, 1.0, -1.0, 2.0]]])
    pool = (torch.arange(32).reshape(8, 1, 4) / 32).half()
    slots = torch.tensor([2], dtype=torch.int32)
    page = torch.tensor([[1]], dtype=torch.int32)
    lens = torch.tensor([4], dtype=torch.int32)
    mask = torch.zeros(1, 8)
    sink = torch.tensor([0.5])
    x = q.reshape(1, 4)
    weight = torch.tensor([[2, -2, 1, 4], [-1, 3, 0, -4]], dtype=torch.int8)
    scales = torch.full((2, 2), 0.125)
    return {
        "read_rows": (pool.reshape(8, 4).float(), slots),
        "quantized_linear": (x, weight, scales, torch.tensor([0.25, 4.0]), 2),
        "quantized_linear_dynamic": (x, weight, scales, 2),
        "quantized_linear_groupwise": (x, weight, scales, 2),
        "kv_write": (pool, q, slots), "paged_attention": (q, pool, pool, page, lens, 4),
        "paged_attention_masked": (q, pool, pool, page, lens, mask, 4),
        "attn_pool_sink": (q, pool, pool, mask, sink),
        "dual_attn_pool_sink": (q, pool, mask, pool, mask, sink),
        "state_read": (pool.float(), slots), "state_write": (pool.float(), slots, q),
        "rope": (q, q, q), "rope_partial": (q, q, q, 2), "rope_interleaved": (q, q, q, 2),
        "topk_mask": (x, 2), "vocab_argmax": (x,),
        "moe_ffn": (x, torch.tensor([[0.25, 0.75]]), torch.full((2, 4, 4), 0.25).half(),
                    torch.ones(2, 4, 2).half()),
    }


def capture(symbol, name, values):
    inputs = tuple(v.clone() for v in values if isinstance(v, torch.Tensor))
    scalars = tuple(v for v in values if not isinstance(v, torch.Tensor))
    op = getattr(getattr(torch.ops, symbol), name).default
    return Call(op, scalars), inputs


def expected_reads(name):
    if name in ("kv_write", "state_read", "state_write"):
        return [0]
    if name == "dual_attn_pool_sink":
        return [1, 3]
    if name in ("paged_attention", "paged_attention_masked", "attn_pool_sink"):
        return [1, 2]
    return []


def array(values):
    return "array<i64" + (": " + ", ".join(map(str, values)) if values else "") + ">"


def expected_effect(name):
    update = [0, 0] if name in ("kv_write", "state_write") else []
    return ("tsp_source.effects = {reads = " + array(expected_reads(name)) +
            ", updates = " + array(update) + "}")


def interpret(source, inputs):
    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(source)
        if not module.operation.verify():
            raise AssertionError("invalid StableHLO")
        tensors = [ir.DenseElementsAttr.get(a.numpy()) for a in inputs]
        result, = stablehlo.eval_module(module, tensors)
        return np.array(result)


def wrong_signature(name):
    # Syntactically valid StableHLO. The decomposition agrees with the call,
    # but the rank-zero integer ports contradict the named serving contract.
    ty = "tensor<i32>"
    args = [f"%x{i}" for i in range(SERVING[name])]
    decl = ", ".join(v + ": " + ty for v in args)
    types = ", ".join([ty] * len(args))
    return f"""module {{
      func.func private @impl({decl}) -> {ty} {{ return %x0 : {ty} }}
      func.func @main({decl}) -> {ty} {{
        %r = "stablehlo.composite"({", ".join(args)}) {{
          name = "opentsp.{name}", version = 1 : i32,
          composite_attributes = {{}}, decomposition = @impl
        }} : ({types}) -> {ty}
        return %r : {ty}
      }}
    }}"""


def check_export(domain, name, step, inputs, driver, opt, rows, failures):
    case = domain + "." + name
    program = torch.export.export(step, inputs, strict=False)
    source = archive(program)
    p = subprocess.run([driver, "--format=export"], input=source, capture_output=True)
    observed = p.stdout.decode()
    effect = expected_effect(name)
    canonical = f'name = "opentsp.{name}", version = 1 : i32'
    target = f'target = "torch.ops.{case}.default"'
    matched = all(key in observed for key in (canonical, target, effect))
    rows.append({"case": case, "import": "export", "sha256": hashlib.sha256(source).hexdigest(),
                 "expected_effect": effect, "matched": matched, "code": p.returncode})
    if p.returncode or not matched:
        failures.append((case, "export " + (p.stderr.decode()[:200] or "missing composite contract or effect")))
    else:
        for old, new, diagnostic in [
            (effect, "tsp_source.effects = {}", "composite effects"),
            (canonical, canonical.replace("1 : i32", "2 : i32"), "composite"),
        ]:
            q = subprocess.run([opt], input=observed.replace(old, new, 1).encode(), capture_output=True)
            if q.returncode != 1 or diagnostic.encode() not in q.stderr:
                failures.append((case, f"forged export {old} escaped verification"))
    if name in ("topk_mask", "quantized_linear", "rope_partial", "paged_attention"):
        key, value = {"topk_mask": ("k", 5), "quantized_linear": ("group_size", 0),
                      "rope_partial": ("rd", 3), "paged_attention": ("page", 3)}[name]

        def replace_scalar(model):
            args = model["graph_module"]["graph"]["nodes"][0]["inputs"]
            next(a for a in args if a["name"] == key)["arg"] = {"as_int": value}

        p = subprocess.run([driver, "--format=export"], input=replace_json(source, replace_scalar),
                           capture_output=True)
        if p.returncode != 1 or name.encode() not in p.stderr or b"invalid port" not in p.stderr:
            failures.append((case, "incorrect acceptance or diagnosis of " + key))


def run(driver, opt):
    cases = fixtures()
    if cases.keys() != SERVING.keys() or ops.SERVING_OPS != {
            f"{domain}.{name}.default" for name in cases for domain in ("opentsp", "porbeagle")}:
        raise AssertionError("serving operator census mismatch")
    rows, failures = [], []
    for name, values in cases.items():
        for domain in ("opentsp", "porbeagle"):
            case = domain + "." + name
            step, inputs = capture(domain, name, values)
            check_export(domain, name, step, inputs, driver, opt, rows, failures)
            specs = [(f"a{i}", list(t.shape), fx.DT[t.dtype], "runtime") for i, t in enumerate(inputs)]
            source = fx.module(step, specs, inputs).replace("opentsp.", domain + ".")
            expected = step(*inputs).numpy()
            proc = subprocess.run([driver, "--format=stablehlo"], input=source.encode(), capture_output=True)
            observed = proc.stdout.decode()
            effect = expected_effect(name)
            rows.append({"case": case, "import": "stablehlo", "sha256": hashlib.sha256(source.encode()).hexdigest(),
                         "expected_effect": effect, "matched": effect in observed, "code": proc.returncode})
            if proc.returncode:
                failures.append((case, proc.stderr.decode()[:200]))
                continue
            actual = interpret(observed, inputs)
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
            if effect not in observed:
                failures.append((case, "missing or wrong effects"))
                continue
            edited = observed.replace(effect, "tsp_source.effects = {}", 1)
            p = subprocess.run([opt], input=edited.encode(), capture_output=True)
            if p.returncode != 1 or b"composite effects" not in p.stderr:
                failures.append((case, "missing effect escaped verification"))
        p = subprocess.run([driver, "--format=stablehlo"], input=wrong_signature(name).encode(), capture_output=True)
        if p.returncode != 1 or name.encode() not in p.stderr:
            failures.append((name, "accepted invalid ports or wrong rejection"))
    return rows, failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, failures = run(args.driver, args.opt)
    args.report.write_text(json.dumps({"observations": rows, "failed": failures}, indent=2) + "\n")
    if failures:
        raise AssertionError(f"{len(failures)} serving source mismatches, including {failures[:3]}")
