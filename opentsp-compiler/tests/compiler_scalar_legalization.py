"""Independent scalar maps, helper expansion and ordered variable arity."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from onnx import helper as h, TensorProto as T

from compiler_map_legalization import ids, legalize
from compiler_onnx_import_check import model, tensor

# Explicitly chosen source programs and required scalar data dependencies.
unary = """Abs Acos Acosh Asin Asinh Atan Atanh Ceil Cos Cosh Erf Exp Floor Log Neg Relu
Round Sign Sigmoid Sin Sinh Softplus Sqrt Tan Tanh""".split()
binary = "Add Sub Mul Div Mod Pow PRelu".split()
compare = {"Equal": "eq", "Greater": "gt", "GreaterOrEqual": "ge", "Less": "lt", "LessOrEqual": "le"}


def chain():
    cases = []
    def test(kind, inputs, output, terms, attrs=None, slot_names=None, tag=""):
        name = kind + tag
        ports = [tensor(f"x{i}", [None, 4], t) for i, t in enumerate(inputs)]
        node = h.make_node(kind, slot_names or [p.name for p in ports], ["y"], **(attrs or {}))
        cases.append((name, model([node], ports, [tensor("y", [None, 4], output)]), terms))
    for op in unary:
        test(op, [T.FLOAT], T.FLOAT, [(op.lower(), [0])])
    for op in binary:
        test(op, [T.FLOAT, T.FLOAT], T.FLOAT, [(op.lower(), [0, 1])], {"fmod": 1} if op == "Mod" else {})
    for op in ("BitwiseNot", "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitShift", "Not", "And", "Or", "Xor"):
        dt = T.UINT32 if op.startswith("Bit") else T.BOOL
        refs = [0] if op.endswith("Not") else [0, 1]
        test(op, [dt]*len(refs), dt, [(op.lower(), refs)], {"direction": "RIGHT"} if op == "BitShift" else {})
    for op, name in compare.items():
        test(op, [T.DOUBLE, T.DOUBLE], T.BOOL, [(name, [0, 1])])
    for op in ("IsNaN", "IsInf"):
        test(op, [T.FLOAT16], T.BOOL, [(op.lower(), [0])])
    for op in ("Elu", "Celu", "HardSigmoid", "Gelu", "LeakyRelu", "Selu", "Shrink", "ThresholdedRelu"):
        test(op, [T.FLOAT], T.FLOAT, [(op.lower(), [0])])
    test("HardSwish", [T.FLOAT], T.FLOAT, [("hardsigmoid", [0]), ("mul", [0, 1])])
    test("Mish", [T.FLOAT], T.FLOAT, [("softplus", [0]), ("tanh", [1]), ("mul", [0, 2])])
    test("Softsign", [T.FLOAT], T.FLOAT, [("abs", [0]), ("one", []), ("add", [2, 1]), ("div", [0, 3])])
    test("Reciprocal", [T.FLOAT], T.FLOAT, [("one", []), ("div", [1, 0])])
    test("CastLike", [T.FLOAT, T.INT32], T.INT32, [("cast", [0])])
    test("Cast", [T.FLOAT], T.INT64, [("cast", [0])], {"to": T.INT64})
    for count in (1, 2, 3, 7, 129):
        for op in ("Sum", "Min", "Max", "Mean"):
            leaf = "add" if op in ("Sum", "Mean") else op.lower()
            terms = [(leaf, [0 if i == 1 else count+i-2, i]) for i in range(1, count)]
            if not terms:
                terms = [("copy", [0])]
            elif op == "Mean":
                terms.append(("div_count", [count+len(terms)-1]))
            test(op, [T.FLOAT]*count, T.FLOAT, terms, tag=f"/{count}")
    for mask in range(4):
        names = ["x", "lo" if mask & 1 else "", "hi" if mask & 2 else ""]
        ports = [tensor("x", [None, 4])] + [tensor(k, []) for k in names[1:] if k]
        terms = []
        if mask & 1:
            terms.append(("max", [0, 1]))
        if mask & 2:
            terms.append(("min", [3 if mask & 1 else 0, 2 if mask & 1 else 1]))
        cases.append((f"Clip/{mask}", model([h.make_node("Clip", names, ["y"])], ports, [tensor("y", [None, 4])]),
                      terms or [("copy", [0])]))
    return cases


def check(name, graph, terms):
    row, text = legalize(args, graph)
    lines = [line for line in text.splitlines() if '= "tsp_struct.map"(' in line]
    program = lines[0] if len(lines)==1 else ""
    actual = [(op, ids(uses)[0]) for uses, op in re.findall(r'args = (array<i64[^>]*>), opcode = "([^"]+)"', program)]
    result = re.search(r'result = (\d+) : i64', program)
    n = len(graph.graph.input)
    complete = (result and int(result[1]) == n+len(terms)-1 and 'guard = "all"' in program
                and all(0 <= r < n+i for i, (_, refs) in enumerate(actual) for r in refs))
    controls = {}
    if name in ("Mish", "Softsign", "HardSwish") and actual == terms:
        # Remove a generated step, leaving a valid MLIR dictionary and source graph.
        bad, count = re.subn(r'(steps = \[)\{args = array<i64[^>]*>, opcode = "[^"]+", type = [^}]+\}, ', r'\1',
                             text, count=1)
        assert count == 1
        p = subprocess.run([args.opt], input=bad, capture_output=True, text=True)
        controls["drop"] = (p.returncode == 1 and "structured" in p.stderr and not p.stdout)
    row.update(id=name, expected=terms, actual=actual, controls=controls,
               matched=bool(row["code"] == 0 and actual == terms and complete and all(controls.values())))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    cases = chain()
    rows = [check(*item) for item in cases]
    args.report.write_text(json.dumps(rows, indent=2)+"\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    if failed or len(set(r["id"] for r in rows))!=len(rows) or sum(len(v["controls"]) for v in rows)!=3:
        raise AssertionError(f"{len(failed)}/{len(rows)} broken scalar routes or helper expansions, including {failed[:6]}")
