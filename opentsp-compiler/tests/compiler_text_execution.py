"""String-valued edges with repeated operands, dynamic lengths and ordinary tensor users."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from compiler_onnx_import_check import model, tensor as port
from compiler_ir_evaluation import tensor, digest


def text(value):
    return np.asarray(value, object)


def examples():
    words, suffix = text(["dog", "🦊", "a\0b", ""]), text("🐾")
    index = np.array([-2, 1, 1, 0, 3], np.int64)
    selected = words[index]
    same = selected == "🦊"
    pair = np.where(same, selected + suffix, selected)
    for form in ("argument", "literal", "attribute", "tensor"):
        constants, feeds, live, nodes = [], {"i": index}, {}, []
        if form == "argument":
            feeds["w"] = words
        elif form == "literal":
            constants = [nh.from_array(words, "w")]
        else:
            attr = dict(value_strings=words.tolist()) if form == "attribute" else dict(value=nh.from_array(words))
            nodes.append(h.make_node("Constant", [], ["w"], **attr))
            live["w"] = words
        nodes.extend([h.make_node("Gather", ["w", "i"], ["take"]),
                      h.make_node("Constant", [], ["key"], value_string="🦊"),
                      h.make_node("Equal", ["take", "key"], ["same"]),
                      h.make_node("Constant", [], ["suffix"], value_string="🐾"),
                      h.make_node("StringConcat", ["take", "suffix"], ["join"]),
                      h.make_node("Where", ["same", "join", "take"], ["choice"]),
                      h.make_node("StringConcat", ["choice", "choice"], ["twice"])])
        live.update(take=selected, key=text("🦊"), same=same, suffix=suffix,
                    join=selected + suffix, choice=pair, twice=pair + pair)
        yield form, nodes, constants, feeds, live, ["twice", "same", "take", "choice"]

    words = text([["istanbul", "İZMİR", "çağ", "izmir"]])
    yield "locale", [h.make_node("StringNormalizer", ["x"], ["out"], locale="tr_TR",
                                case_change_action="UPPER", stopwords=["izmir"])], [], {"x": words}, {
                                    "out": text([["İSTANBUL", "ÇAĞ"]])}, ["out"]
    x = text(["中", "abc", "青山", "a山", ""])
    yield "unicode", [h.make_node("RegexFullMatch", ["x"], ["out"], pattern=r"\p{Han}+")], [], {"x": x}, {
        "out": np.array([True, False, True, False, False])}, ["out"]
    for lim in (0, 1, 3):
        x = text(["  a\u2003b   c  ", "a", "", "   "])
        fields = [s.split(None, lim) for s in x]
        length = np.array([len(row) for row in fields], np.int64)
        data = text([row + [""] * (max(length) - len(row)) for row in fields])
        yield f"space/{lim}", [h.make_node("StringSplit", ["x"], ["fields", "n"], maxsplit=lim),
                              h.make_node("Transpose", ["fields"], ["out"], perm=[1, 0])], [], {"x": x}, {
            "fields": data, "n": length, "out": data.T}, ["n", "out"]
    for dtype, t, strings in [(np.int64, T.INT64, ["-9223372036854775808", "0", "9223372036854775807"]),
                              (np.uint64, T.UINT64, ["0", "18446744073709551615", "9007199254740993"])]:
        values = np.array(strings, dtype)
        yield f"cast/{t}", [h.make_node("Cast", ["x"], ["n"], to=t),
                           h.make_node("Cast", ["n"], ["y"], to=T.STRING)], [], {"x": text(strings)}, {
                               "n": values, "y": text(strings)}, ["y", "n"]


def descriptor(k, x):
    t = T.STRING if x.dtype == object else h.np_dtype_to_tensor_dtype(x.dtype)
    return port(k, list(x.shape), t)


def check(key, nodes, constants, feeds, live, outputs):
    graph = model(nodes, [descriptor(k, x) for k, x in feeds.items()],
                  [descriptor(k, live[k]) for k in outputs], constants)
    onnx.checker.check_model(graph, full_check=True)
    code = graph.SerializeToString(deterministic=True)
    expected = [[n.op_type, [tensor(live[t]) for t in n.output]] for n in nodes]
    values = [tensor(live[k]) for k in outputs]
    row = dict(id=key, expected=digest([expected, values]), matched=True)
    for command in ([args.driver, "--format=onnx"], [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        proc = subprocess.run(command, input=code, capture_output=True)
        if proc.returncode:
            return dict(row, matched=False, stage=command[1], error=proc.stderr.decode()[:260])
        code = proc.stdout
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "feed.json"
        inputs = [tensor(x) for x in feeds.values()]
        path.write_text(json.dumps(inputs))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, str(path), "."], input=code, capture_output=True, env=env)
            if proc.returncode:
                row[mode] = dict(exit=proc.returncode, error=proc.stderr.decode()[:240])
                row["matched"] = False
                continue
            data = json.loads(proc.stdout)
            history = [[r["op"], r["results"]] for r in data["trace"]]
            row[mode] = dict(observed=digest([history, data["outputs"]]), dispatch=digest(data["dispatch"]))
            row["matched"] &= (data["level"] == 1 and data["mode"] == mode and history == expected
                               and data["outputs"] == values and len(data["dispatch"]) >= len(nodes)
                               and all(mode == "selected" or r["provider"] == "mandatory" and not r["optional"]
                                       for r in data["dispatch"]))
        if key == "argument":
            row["controls"] = {}
            for case, payload in [("short", ["ff"]), ("invalid", ["xx"] * 4), ("odd", ["0"] * 4)]:
                path.write_text(json.dumps([inputs[0], dict(inputs[1], strings=payload)]))
                bad = subprocess.run([args.evaluator, str(path), "."], input=code, capture_output=True)
                ok = bad.returncode == 1 and b"invalid tensor string representation" in bad.stderr and not bad.stdout
                row["controls"][case] = ok
                row["matched"] &= ok
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + k, required=True)
    args = p.parse_args()
    rows = [check(*example) for example in examples()]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 11 and not failed, f"incorrect string composition {failed}"
