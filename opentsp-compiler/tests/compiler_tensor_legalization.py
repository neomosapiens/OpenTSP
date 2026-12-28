"""Derive typed use lists and reference iteration classes from historical graphs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import onnx

from compiler_map_legalization import digest, extract_graph, ids
from compiler_operator_execution import inputs
from compiler_onnx_binding_check import PROMISED


FAMILIES = {
    "generate": "Constant ConstantOfShape Range Shape Size",
    "map": """Abs Add Cast CastLike Ceil Clip Cos Div Equal Erf Exp Greater GreaterOrEqual Identity
              Less LessOrEqual Log Max Min Mul Neg Pow Reciprocal Relu Sigmoid Sin Sqrt Sub Sum Tanh Where""",
    "reindex": "Concat Expand Flatten Pad Reshape Resize Slice Split Squeeze Transpose Unsqueeze",
    "fold": "ArgMax ArgMin CumSum ReduceMax ReduceMean ReduceMin ReduceSum Softmax",
    "indexed": "Gather GatherElements ScatterElements TopK",
    "contract": "Einsum Gemm MatMul",
    "window": "AveragePool Conv ConvTranspose GlobalAveragePool MaxPool",
    "normalize": "BatchNormalization",
    "quantize": "DequantizeLinear QuantizeLinear",
}
FAMILY = {kind: family for family, operations in FAMILIES.items() for kind in operations.split()}


def inspect(row, graph, text):
    src = graph.graph
    labels = [v.name for v in [*src.input, *src.initializer]]
    edges = [[] for _ in src.initializer]
    origins = [[0, i, 0, 0] for i, _ in enumerate(src.initializer)]
    for node in src.node:
        out = 0
        for pos, result in enumerate(node.output):
            if result:
                origins.append([0, len(edges), pos, out])
                out += 1
                labels.append(result)
        edges.append([labels.index(k) for k in node.input if k])
    origins.append([0, len(edges), -1, -1])
    edges.append([labels.index(v.name) for v in src.output])
    witness = extract_graph(text)
    uses = re.search(r"uses = \[(.*?)\]", witness) if witness is not None else None
    actual = ids(uses[1]) if uses else []
    found = [item for r in re.findall(r"origins = \[(.*?)\]", text) for item in ids(r)]
    kinds = [n.op_type for n in src.node]
    expected = ["literal"] * len(src.initializer) + [FAMILY[k] for k in kinds]
    lowered = re.findall(r'= "tsp_struct\.(\w+)"\(', text)
    lines = [line for line in text.splitlines() if re.search(r'= "tsp_struct\.\w+"\(', line)]
    checks = []
    for kind, line in zip(kinds, lines[len(src.initializer):]):
        if 'guard = "all"' not in line or "steps = [" not in line or "opcode =" not in line:
            checks.append("missing-step/"+kind)
        if FAMILY[kind] != "map":
            if 'parameters = {' not in line or 'domain = "' not in line or 'progress = "' not in line:
                checks.append("unbound-iteration/"+kind)
        if kind == "Range" and 'opcode = "rounded_recurrence"' not in line:
            checks.append("unordered-range")
        if kind == "TopK" and ('opcode = "rank_pair"' not in line or 'index_type = i64' not in line):
            checks.append("unbound-index")
        if kind == "Softmax":
            parts = re.findall(r'opcode = "([^"]+)"', line)
            if parts != ["maximum", "subtract_exp", "sum", "divide"]:
                checks.append("incomplete-softmax")
    row.update(kinds=kinds, expected=expected, actual=lowered, edges=edges, uses=actual,
               origins=origins, observed_origins=found, errors=checks)
    row.update(matched=row["code"] == 0 and not checks and actual == edges and expected == lowered
               and origins == found and not re.search(r'= "tsp_source\.\w+"\(', text))


def legalize(args, graph):
    onnx.checker.check_model(graph)
    try:
        onnx.checker.check_model(graph, full_check=True)
    except onnx.shape_inference.InferenceError as e:
        # Historical integer Sum is a published OpenTSP extension. Keep it
        # and its exact source byte identity in the same comparison.
        if "(op_type:Sum," not in str(e) or "unsupported type: tensor(int32)" not in str(e):
            raise
        assert any(node.op_type == "Sum" for node in graph.graph.node)
    payload = graph.SerializeToString(deterministic=True)
    ir = subprocess.check_output([args.driver, "--format=onnx"], input=payload)
    result = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=ir, capture_output=True)
    return dict(source=digest(payload), code=result.returncode, error=result.stderr.decode()[:240],
                lowered=digest(result.stdout)), result.stdout.decode()


def run(item):
    key, graph, *_ = item
    row, text = legalize(args, graph)
    row.update(id=key)
    inspect(row, graph, text)
    if row["matched"] and key in ("breadth/Softmax", "breadth/TopK", "breadth/Resize"):
        # Keep the signature and all input/output edges intact.
        probes = {"breadth/Softmax": ('opcode = "maximum"', 'opcode = "sum"'),
                  "breadth/TopK": ('index_type = i64', 'index_type = i32'),
                  "breadth/Resize": ('progress = "', 'progress = "missing-')}
        old, new = probes[key]
        assert old in text
        bad = subprocess.run([args.opt], input=text.replace(old, new, 1), capture_output=True, text=True)
        row.update(control=bad.stderr[:210])
        row["matched"] &= bad.returncode == 1 and "structured" in bad.stderr and not bad.stdout
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    assert FAMILY.keys() == PROMISED, (FAMILY.keys() - PROMISED, PROMISED-FAMILY.keys())
    with ThreadPoolExecutor(max_workers=6) as workers:
        rows = list(workers.map(run, inputs()))
    args.report.write_text(json.dumps(rows, indent=2)+"\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if len(rows)!=219 or bad or sum("control" in r for r in rows)!=3:
        raise AssertionError(f"{len(bad)}/219 broken family, step, origin or dependency observations: {bad[:5]}")
