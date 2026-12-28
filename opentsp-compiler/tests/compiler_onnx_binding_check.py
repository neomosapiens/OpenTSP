"""Historical source promises and positional ONNX type-variable binding."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

import onnx
from onnx import TensorProto as T, defs, helper as h

from compiler_onnx_import_check import clipped, tensor, model
from onnx_breadth_cases import models
from onnx_contract_cases import corpus
import onnx_generated_dags as dags

# Independent binding qualification. Freeze independently of both the old signature table and
# the native driver. In particular, ArgMin and Clip have no old table row.
PROMISED = frozenset("""
Abs Add ArgMax ArgMin AveragePool BatchNormalization Cast CastLike Ceil Clip Concat Constant
ConstantOfShape Conv ConvTranspose Cos CumSum DequantizeLinear Div Einsum Equal Erf Exp Expand
Flatten Gather GatherElements Gemm GlobalAveragePool Greater GreaterOrEqual Identity Less LessOrEqual
Log MatMul Max MaxPool Min Mul Neg Pad Pow QuantizeLinear Range Reciprocal ReduceMax ReduceMean
ReduceMin ReduceSum Relu Reshape Resize ScatterElements Shape Sigmoid Sin Size Slice Softmax
Split Sqrt Squeeze Sub Sum Tanh TopK Transpose Unsqueeze Where
""".split())


def port(name, kind):
    def convert(ty):
        tag, content = ty[:-1].split("(", 1)
        if tag == "optional":
            return h.make_optional_type_proto(convert(content))
        if tag == "seq":
            return h.make_sequence_type_proto(convert(content))
        if tag != "tensor":
            raise ValueError(tag)
        return h.make_tensor_type_proto(T.DataType.Value(content.upper()), ["batch", 2])
    return h.make_value_info(name, convert(kind))


def carried_types(version):
    effective = {s.name: defs.get_schema(s.name, version) for s in defs.get_all_schemas_with_history()
                 if not s.domain and s.since_version <= version}
    kinds = {t for s in effective.values() for p in (*s.inputs, *s.outputs) for t in p.types}
    if kinds != set(effective["Loop"].inputs[-1].types):
        raise ValueError("Loop does not cover the full logical type population")
    return sorted(kinds)


def loop(version, kinds):
    inputs = [port(f"x{i}", k) for i, k in enumerate(kinds)]
    carries = [port(f"in{i}", k) for i, k in enumerate(kinds)]
    outputs = [port(f"out{i}", k) for i, k in enumerate(kinds)]
    cond = tensor("keep", [], T.BOOL)
    body = h.make_graph([], "pass", [tensor("i", [], T.INT64), cond, *carries], [cond, *carries])
    op = h.make_node("Loop", ["m", "", *(x.name for x in inputs)], [x.name for x in outputs], body=body)
    return model([op], [tensor("m", [], T.INT64), *inputs], outputs, version=version)


def cases():
    for row in corpus():
        yield "legacy/" + row.identity, row.model
    for name, g, _, _ in models():
        yield "breadth/" + name, g
    for row in [*dags.corpus(), dags.preserved_case()]:
        yield "composition/" + row.identity, row.model
    # Retain the historical integer Sum extension separately from ONNX.
    for version in (6, 8, 11, 13, 18, 21, 28):
        for kind in (T.BOOL, T.INT8, T.INT32, T.INT64):
            yield f"extension/{version}/{kind}", model(
                [h.make_node("Sum", ["x", "x", "x"], ["y"])], [tensor("x", [2], kind)],
                [tensor("y", [2], kind)], version=version)
    for v in (18, 21):
        g = clipped()
        g.opset_import[0].version = v
        yield f"missing/{v}", g
        kinds = carried_types(v)
        yield f"heterogeneous/{v}", loop(v, kinds)
        for k in kinds:
            yield f"carry/{v}/{k}", loop(v, [k])


def source_type(info):
    if info.HasField("optional_type"):
        return "optional(" + source_type(info.optional_type.elem_type) + ")"
    if info.HasField("sequence_type"):
        return "seq(" + source_type(info.sequence_type.elem_type) + ")"
    return "tensor(" + T.DataType.Name(info.tensor_type.elem_type).lower() + ")"


def bindings(g):
    extended_sum = any(n.op_type == "Sum" for n in g.graph.node) and (
        g.graph.input[0].type.tensor_type.elem_type in (T.BOOL, T.INT8, T.INT32, T.INT64))
    typed = onnx.shape_inference.infer_shapes(g, check_type=not extended_sum, strict_mode=True, data_prop=True)
    graph = typed.graph
    types = {v.name: source_type(v.type) for v in (*graph.input, *graph.value_info, *graph.output)}
    types.update({t.name: "tensor(" + T.DataType.Name(t.data_type).lower() + ")" for t in graph.initializer})
    result = []
    for node in graph.node:
        schema = defs.get_schema(node.op_type, g.opset_import[0].version)
        for params, names in ((schema.inputs, node.input), (schema.outputs, node.output)):
            for i, name in enumerate(names):
                j = min(i, len(params) - 1)
                p = params[j]
                result.append((j, i, types[name] if name else "", p.type_str))
    return result


BINDING = re.compile(r'\{formal = (\d+) : i64, position = (\d+) : i64, type = "([^"]*)", variable = "([^"]*)"\}')


def check(item):
    name, blob, expected = item
    p = subprocess.run([args.driver, "--format=onnx"], input=blob, capture_output=True)
    observed = [(int(i), int(j), ty, var) for i, j, ty, var in BINDING.findall(p.stdout.decode())]
    extension = b'compatibility = "opentsp.integer_sum.v1"' in p.stdout
    if extension != (name.startswith("extension/") or name == "legacy/Sum/int32"):
        observed = ["incorrect extension identity", *observed]
    return dict(id=name, source=hashlib.sha256(blob).hexdigest(), expected=expected, actual=observed,
                code=p.returncode, diagnostic=p.stderr.decode(errors="replace")[:300])


def mutate():
    for other in (T.UINT8, T.FLOAT, T.INT8):
        left = T.UINT8 if other == T.UINT8 else T.INT32
        g = model([h.make_node("Sum", ["x", "y"], ["z"])],
                  [tensor("x", [2], left), tensor("y", [2], other)], [tensor("z", [2], left)])
        p = subprocess.run([args.driver, "--format=onnx"], input=g.SerializeToString(), capture_output=True)
        if p.returncode != 1 or b"type" not in p.stderr.lower():
            raise AssertionError(f"unexpected integer compatibility behavior: {p.stderr[:250]}")
    g = clipped()
    blob = g.SerializeToString()
    text = subprocess.check_output([args.driver, "--format=onnx"], input=blob)
    for field, replacement in [(b'type = "tensor(float)"', b'type = "tensor(double)"'),
                               (b'position = 0 :', b'position = 1 :')]:
        if field not in text:
            raise AssertionError("missing binding for mutation")
        p = subprocess.run([args.opt], input=text.replace(field, replacement, 1), capture_output=True)
        if p.returncode != 1 or b"source type bindings" not in p.stderr:
            raise AssertionError(f"altered formal accepted or wrong rejection: {p.stderr[:250]}")


def main():
    graph_cases = list(cases())
    found = {node.op_type for n, g in graph_cases for node in g.graph.node if not n.startswith(("carry/", "heterogeneous/"))}
    if PROMISED - found or len(PROMISED) != 70:
        raise AssertionError(f"missing historical cases: {PROMISED - found}")
    frozen = []
    for name, g in graph_cases:
        onnx.checker.check_model(g)
        frozen.append((name, g.SerializeToString(), bindings(g)))
    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(check, frozen))
    bad = [row for row in rows if row["expected"] != row["actual"] or row["code"]]
    counts = Counter(r["id"].split("/")[0] for r in rows)
    if len(set(r["id"] for r in rows)) != len(rows):
        raise AssertionError("duplicate case")
    args.report.write_text(json.dumps({"population": counts, "observations": rows}, indent=2) + "\n")
    if bad:
        raise AssertionError(f"{len(bad)}/{len(rows)} unreconciled source bindings, "
                             f"first {bad[0]['id']}: {bad[0]['diagnostic'] or bad[0]['actual'][:3]}")
    mutate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    main()
