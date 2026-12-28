"""Independent tensor and typed map expectations for registered ONNX feature operators."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

from compiler_ir_evaluation import tensor


def value(name, item):
    def ty(x):
        return T.STRING if x.dtype.kind in "OUS" else h.np_dtype_to_tensor_dtype(x.dtype)
    if isinstance(item, dict):
        keys, values = item["map"]
        dtype = h.make_map_type_proto(ty(keys), h.make_tensor_type_proto(ty(values), []))
    elif isinstance(item, list):
        dtype = h.make_sequence_type_proto(value("v", item[0]).type)
    else:
        dtype = h.make_tensor_type_proto(ty(item), list(item.shape))
    return h.make_value_info(name, dtype)


def encode(x):
    if isinstance(x, dict):
        return {"map": [tensor(v) for v in x["map"]]}
    if isinstance(x, list):
        return {"sequence": [encode(v) for v in x]}
    return tensor(x)


def run(args, key, inputs, steps, version=3, *, precise=True):
    names = [f"x{i}" for i in range(len(inputs))]
    nodes, results, traces = [], [], []
    for i, (op, uses, attrs, outputs) in enumerate(steps):
        ports = [f"v{i}_{j}" for j in range(len(outputs))]
        nodes.append(h.make_node(op, uses, ports, domain="ai.onnx.ml", **attrs))
        results.extend(value(n, x) for n, x in zip(ports, outputs))
        traces.append([encode(x) for x in outputs])
    model = h.make_model(h.make_graph(nodes, "features", [value(n, x) for n, x in zip(names, inputs)], results),
                         opset_imports=[h.make_opsetid("", 21), h.make_opsetid("ai.onnx.ml", version)])
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString(deterministic=True)
    row = dict(id=key, source=sha256(data).hexdigest(), operators=[n.op_type for n in nodes],
               inputs=list(map(encode, inputs)), expected=traces, matched=False)
    for phase, cmd in [("import", [args.driver, "--format=onnx"]),
                       ("structure", [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"])]:
        proc = subprocess.run(cmd, input=data, capture_output=True)
        if proc.returncode:
            return dict(row, phase=phase, error=proc.stderr.decode()[:300])
        data = proc.stdout
    row["structured"] = sha256(data).hexdigest()

    def equal(a, b):
        if a == b:
            return True
        if precise or a.get("dtype") != "float32" or b.get("dtype") != "float32" or a["shape"] != b["shape"]:
            return False
        x, y = [np.frombuffer(bytes.fromhex(z["bytes"]), np.float32) for z in (a, b)]
        return bool(np.allclose(x, y, rtol=2.e-6, atol=1.e-7, equal_nan=True))

    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "inputs.json"
        path.write_text(json.dumps(row["inputs"]))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, path, root], input=data, capture_output=True, env=env, timeout=15)
            if proc.returncode:
                return dict(row, phase=mode, error=proc.stderr.decode()[:300])
            d = json.loads(proc.stdout)
            observed = [n["results"] for n in d["trace"]]
            row[mode] = observed
            valid = (d["level"] == 1 and d["mode"] == mode and row["operators"] == [n["op"] for n in d["trace"]]
                     and [n["results"] for n in d["dispatch"]] == observed
                     and d["outputs"] == [v for slot in observed for v in slot]
                     and all(mode == "selected" or not s["optional"] for s in d["dispatch"]))
            if not valid or not all(len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
                                    for a, b in zip(traces, observed, strict=True)):
                return dict(row, phase=mode, error="wrong result or stage")
    return dict(row, matched=row["mandatory"] == row["selected"])


def fixtures():
    words = np.array([["l", "z", "r"], ["r", "l", ""]], object)
    codes = np.array([[2, -1, 8], [8, 2, -1]], np.int64)
    attrs = dict(cats_strings=["l", "r"], cats_int64s=[2, 8])
    yield "categories", [words], [
        ("CategoryMapper", ["x0"], dict(attrs, default_int64=-1), [codes]),
        ("CategoryMapper", ["v0_0"], dict(attrs, default_string="?"), [np.where(codes == -1, "?", words)]),
        ("OneHotEncoder", ["v0_0"], dict(cats_int64s=[8, 2]), [(codes[..., None] == [8, 2]).astype("f")]),
        ("OneHotEncoder", ["x0"], dict(cats_strings=["r", "l"]), [(codes[..., None] == [8, 2]).astype("f")])]
    x = np.array([[3., -4., 0.], [0., 0., 0.]], "f")
    for name, den in [("MAX", 4), ("L1", 7), ("L2", 5)]:
        yield name, [x], [("Normalizer", ["x0"], dict(norm=name), [x / den])]
    bad = x.copy()
    bad[0, 1] = bad[1, 2] = np.nan
    fixed = np.array([[3., 1., 0.], [0., 0., 2.]], "f")
    scaled = (fixed - np.array([1., 2., 3.], "f")) * np.float32(.5)
    yield "impute_scale", [bad, x], [
        ("Imputer", ["x0"], dict(replaced_value_float=float("nan"), imputed_value_floats=[0., 1., 2.]), [fixed]),
        ("Scaler", ["v0_0"], dict(offset=[1., 2., 3.], scale=[.5, .5, .5]), [scaled]),
        ("FeatureVectorizer", ["v1_0", "x1"], dict(inputdimensions=[4, 2]),
         [np.column_stack([scaled, np.zeros(2, "f"), x[:, :2]])])]
    yield "integers", [codes], [("Imputer", ["x0"], dict(replaced_value_int64=-1, imputed_value_int64s=[7]),
                                  [np.where(codes == -1, 7, codes)])]
    table = {"map": [np.array([4, 1]), np.array([2., 3.], "f")]}
    yield "maps", [table], [
        ("CastMap", ["x0"], {}, [np.array([3., 2.], "f")]),
        ("CastMap", ["x0"], dict(map_form="SPARSE", max_map=6, cast_to="TO_INT64"),
         [np.array([0, 3, 0, 0, 2, 0], np.int64)]),
        ("DictVectorizer", ["x0"], dict(int64_vocabulary=[1, 2, 4]), [np.array([3., 0., 2.], "f")])]
    yield "strings", [{"map": [np.array(["b", "a"], object), np.array([8, 2], np.int64)]}], [
        ("DictVectorizer", ["x0"], dict(string_vocabulary=["a", "b", "c"]), [np.array([2, 8, 0], np.int64)])]
    for key, labels in [("strings", np.array(["L", "M", "R"], object)), ("int64s", np.array([7, 3, 8]))]:
        attr = {"classlabels_" + key: labels.tolist()}
        yield "zip_" + key, [x], [("ZipMap", ["x0"], attr, [[{"map": [labels, row]} for row in x]])]


def arguments():
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        p.add_argument("--" + key, required=True, type=Path)
    return p.parse_args()


if __name__ == "__main__":
    args = arguments()
    records = [run(args, *item) for item in fixtures()]
    assert len(records) == len(set(r["id"] for r in records)) == 10
    args.report.write_text(json.dumps(records) + "\n")
    failures = [r["id"] for r in records if not r["matched"]]
    assert not failures, f"missing feature or map observations {failures}"
