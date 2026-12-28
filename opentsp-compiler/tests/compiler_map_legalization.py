"""Check native structured SSA and scalar expression closure without compiler tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from compiler_onnx_import_check import model, tensor


def bindings():
    for version in (18, 21):
        for dt in (np.float16, np.float32, np.int32, np.int64):
            ty = h.np_dtype_to_tensor_dtype(np.dtype(dt))
            fields = (("flag", np.array([[True], [False]])), ("x", np.array([[4, -2, 3]], dtype=dt)),
                      ("y", np.array([[1, -3, 2], [-4, 7, 9]], dtype=dt)))
            for mask in range(8):
                inputs, constants = [], []
                for i, (name, data) in enumerate(fields):
                    if mask & 1 << i:
                        constants.append(nh.from_array(data, name))
                    else:
                        inputs.append(tensor(name, list(data.shape), T.BOOL if i == 0 else ty))
                nodes = [h.make_node("Where", ["flag", "x", "y"], ["s"]),
                         h.make_node("Sub", ["y", "s"], ["a"]),
                         h.make_node("Mul", ["a", "a"], ["b"]),
                         h.make_node("Add", ["s", "b"], ["c"]),
                         h.make_node("Less", ["a", "b"], ["p"]),
                         h.make_node("Where", ["p", "a", "c"], ["out"]),
                         h.make_node("Identity", ["c"], ["unused"])]
                graph = model(nodes, inputs, [tensor(k, [2, 3], ty) for k in ("out", "s", "a")], constants, version)
                yield f"{version}/{np.dtype(dt).name}/{mask:03b}", graph


def digest(data):
    return sha256(data).hexdigest()


def legalize(args, graph, options=()):
    onnx.checker.check_model(graph, full_check=True)
    payload = graph.SerializeToString(deterministic=True)
    ir = subprocess.check_output([args.driver, "--format=onnx"], input=payload)
    result = subprocess.run([args.opt, *(options or ["--tsp-semantics"]), "--tsp-structure"],
                            input=ir, capture_output=True)
    return dict(source=digest(payload), code=result.returncode, error=result.stderr.decode()[:240],
                lowered=digest(result.stdout)), result.stdout.decode()


def ids(text):
    return [list(map(int, row.split(", "))) if row else [] for row in
            re.findall(r"array<i64(?:: ([^>]*))?>", text)]


def extract_graph(text):
    """Return the balanced body of the top-level `tsp.graph = { ... }` attribute."""
    marker = "tsp.graph = {"
    start = text.find(marker)
    if start < 0:
        return None
    i = start + len(marker)
    depth = 1
    in_str = False
    esc = False
    while i < len(text):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start + len(marker):i]
        i += 1
    return None


def verify(name, graph):
    row, text = legalize(args, graph)
    src = graph.graph
    labels = [v.name for v in [*src.input, *src.initializer]]
    calls = {"Where": "select", "Sub": "sub", "Mul": "mul", "Add": "add", "Less": "lt", "Identity": "copy"}
    expected = [[] for _ in src.initializer]
    expressions = []
    for node in src.node:
        expected.append([labels.index(k) for k in node.input])
        labels.extend(node.output)
        expressions.append([calls[node.op_type], list(range(len(node.input))), "i1" if node.op_type == "Less"
                            else {"int64": "i64", "int32": "i32", "float16": "f16", "float32": "f32"}[name.split("/")[1]]])
    expected.append([labels.index(v.name) for v in src.output])
    witness = extract_graph(text)
    uses = re.search(r"uses = \[(.*?)\]", witness) if witness is not None else None
    actual = ids(uses[1]) if uses else []
    maps = [line for line in text.splitlines() if re.search(r'= "tsp_struct\.map"\(', line)]
    observed = []
    for line in maps:
        ops = re.findall(r'args = (array<i64[^>]*>), opcode = "([^"]+)", type = ([^, }]+)', line)
        if len(ops) == 1 and 'domain = "broadcast"' in line and 'guard = "all"' in line:
            indices, op, ty = ops[0]
            observed.append([op, ids(indices)[0], ty])
    live = [line for line in text.splitlines() if re.search(r'= "tsp_struct\.literal"\(', line)]
    valid = (row["code"] == 0 and actual == expected and observed == expressions and len(live) == len(src.initializer)
             and "tsp.lowering =" in text and "level = 1 : i64" in text and "revision = 1 : i64" in text
             and not re.search(r'= "tsp_source\.[a-z_]+"\(', text))
    row.update(id=name, expected=expected, actual=actual, expressions=expressions, steps=observed, matched=valid)
    if valid and name in ("18/float32/000", "21/int64/111"):
        data = subprocess.check_output([args.opt, "--emit-bytecode"], input=text.encode())
        second = subprocess.check_output([args.opt, "--verify-roundtrip"], input=data).decode()
        assert all(k in second for k in ('opcode = "select"', 'opcode = "sub"', 'opcode = "copy"'))
        # Corrupt the live structured program independently of the source witness.
        for key, old, new in [
                ("operator", 'opcode = "sub"', 'opcode = "add"'),
                ("missing-helper", 'opcode = "mul"', 'opcode = "removed"'),
                ("guard-complement", 'guard = "all"', 'guard = "nonempty"'),
                ("self-cycle", 'args = array<i64: 0, 1>, opcode = "sub"', 'args = array<i64: 0, 2>, opcode = "sub"'),
                ("swapped-child", 'args = array<i64: 0, 1>, opcode = "sub"', 'args = array<i64: 1, 0>, opcode = "sub"'),
                ("wrong-code-type", 'opcode = "lt", type = i1}', 'opcode = "lt", type = i32}')]:
            assert old in second, (key, old)
            bad = second.replace(old, new, 1)
            proc = subprocess.run([args.opt], input=bad, capture_output=True, text=True)
            row.setdefault("controls", {})[key] = dict(exit=proc.returncode, diagnostic=proc.stderr[:180])
            row["matched"] &= proc.returncode == 1 and "structured" in proc.stderr and not proc.stdout
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = [verify(k, graph) for k, graph in bindings()]
    args.report.write_text(json.dumps(rows, indent=2)+"\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    if bad or len(rows) != 64 or sum(len(r.get("controls", {})) for r in rows) != 12:
        raise AssertionError(f"{len(bad)}/64 missing or incorrect structured maps and use lists, including {bad[:4]}")
