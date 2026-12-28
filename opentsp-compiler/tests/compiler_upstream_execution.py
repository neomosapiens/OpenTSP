"""Numerical replay for pinned upstream ONNX node data. Freeze cases before running a compiler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np
import onnx
from onnx.backend.test.case.node import collect_testcases
from onnx.reference import ReferenceEvaluator

from compiler_ir_evaluation import digest, tensor

# These classifications separate source oracles. Keep every observation, including
# those requiring a different oracle than pointwise numeric equality.
def classify(model):
    calls = model.graph.node
    if any(n.domain == "ai.onnx.preview.training" for n in calls):
        return "training"
    if any(n.domain for n in calls):
        return "registered-domain"
    def strings(t):
        if t.HasField("sequence_type"):
            return strings(t.sequence_type.elem_type)
        if t.HasField("optional_type"):
            return strings(t.optional_type.elem_type)
        return t.tensor_type.elem_type == onnx.TensorProto.STRING
    if any(strings(v.type) for v in [*model.graph.input, *model.graph.output]):
        return "string"
    if len(calls) > 1:
        return "expanded"
    if calls[0].op_type in ("RandomUniform", "RandomNormal", "RandomUniformLike", "RandomNormalLike", "Bernoulli",
                             "Multinomial", "Dropout"):
        return "distribution"
    return "numeric"


def inventory():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cases = list(collect_testcases())
    entries = []
    for case in cases:
        assert len(case.data_sets) == 1
        for version in (None, 18, 21):
            graph = case.model
            key = ("original" if version is None else f"opset{version}") + "/" + case.name
            if version:
                graph = copy.deepcopy(graph)
                if not any(not d.domain for d in graph.opset_import):
                    continue
                for decl in graph.opset_import:
                    if not decl.domain:
                        decl.version = version
                try:
                    onnx.checker.check_model(graph, full_check=True)
                except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError):
                    continue
            entries.append((key, classify(graph), graph, case.data_sets[0]))
    return sorted(entries, key=lambda x: x[0])


def pack(t, value):
    if t.HasField("sequence_type"):
        return {"sequence": [pack(t.sequence_type.elem_type, v) for v in value]}
    if t.HasField("optional_type"):
        return {"optional": None if value is None else pack(t.optional_type.elem_type, value)}
    return tensor(onnx.numpy_helper.to_array(value) if isinstance(value, onnx.TensorProto) else value)


RECORD = Path(__file__).with_name("fixtures") / "upstream_population.npz"


def packed(entry, column):
    _, _, graph, dataset = entry
    ports = graph.graph.input if column == 1 else graph.graph.output
    return [pack(port.type, v) for port, v in zip(ports, dataset[column - 1], strict=True)]


def values(entry, column):
    """The tensors of the feeds (1) or the expected results (2), without the structure around them."""
    def walk(item):
        if item is None:
            return
        if "sequence" in item:
            for member in item["sequence"]:
                yield from walk(member)
        elif "optional" in item:
            yield from walk(item["optional"])
        elif "bytes" in item:
            yield np.frombuffer(bytes.fromhex(item["bytes"]), np.dtype(item["dtype"])).reshape(item["shape"])
    return [v for item in packed(entry, column) for v in walk(item)]


def contents(entry):
    """Digests of the graph, the feeds and the expected results."""
    return [sha256(data).digest()[:12] for data in (
        entry[2].SerializeToString(deterministic=True),
        *(json.dumps(packed(entry, column), sort_keys=True).encode() for column in (1, 2)))]


@lru_cache(maxsize=None)
def _record():
    with np.load(RECORD) as data:
        table = {str(n): [bytes(d) for d in row] for n, row in zip(data["names"], data["digests"], strict=True)}
        stored = {}
        for name in data.files:
            if "/" in name:
                key, index = name.split("/")
                stored.setdefault(bytes.fromhex(key), {})[int(index)] = data[name]
    return table, {k: [v[i] for i in range(len(v))] for k, v in stored.items()}


def _close(want, got):
    if want.dtype != got.dtype or want.shape != got.shape:
        return False
    if want.dtype.kind != "f":
        return want.tobytes() == got.tobytes()
    rtol, atol = _float_tolerances(want.dtype.name)
    return np.allclose(want, got, rtol=rtol, atol=atol, equal_nan=True)


def altered(entry):
    """Whatever differs from the record. NumPy computes some of the data here, which may differ in its last bits."""
    table, stored = _record()
    out = []
    for column, (got, want) in enumerate(zip(contents(entry), table.get(entry[0], [b""] * 3), strict=True)):
        if got == want:
            continue
        old, new = stored.get(want), values(entry, column) if column else None
        if old is None or len(old) != len(new) or not all(map(_close, old, new)):
            out.append([column, got.hex()])
    return out


def fingerprint(entries):
    """Names, groups, operators, and the contents of every entry that is not the recorded one."""
    return digest([(e[0], e[1], [n.op_type for n in e[2].graph.node], *altered(e)) for e in entries])


def _float_tolerances(dtype_name):
    # Dtype-aware tolerances: never allow 1e-3 on float32/float64 (which would hide f32->f16 narrowing).
    if dtype_name == "float64":
        return 1e-12, 1e-12
    if dtype_name == "float32":
        return 1e-5, 1e-6
    if dtype_name == "float16":
        return 1e-3, 1e-4
    return 1e-2, 1e-3


def numerical(expected, got, exact):
    """Compare declared tensor types, shapes and non-arithmetic payloads exactly."""
    if not isinstance(got, dict) or got.keys() != expected.keys():
        return False
    if "sequence" in expected:
        return equal(expected["sequence"], got["sequence"], exact)
    if "optional" in expected:
        if expected["optional"] is None:
            return got["optional"] is None
        return numerical(expected["optional"], got["optional"], exact)
    if expected == got:
        return True
    if got["dtype"] != expected["dtype"] or got["shape"] != expected["shape"]:
        return False
    if expected["dtype"] == "string":
        return False  # The exact payload check above already failed.
    dtype = np.dtype(expected["dtype"])
    if not (dtype.name.startswith("float") or dtype.name == "bfloat16"):
        return False
    a, b = [np.frombuffer(bytes.fromhex(v["bytes"]), dtype).astype(np.float64) for v in (expected, got)]
    if a.shape != b.shape:
        return False
    if exact:
        # The schema permits any NaN encoding after a floating conversion.
        return exact == "cast" and np.array_equal(a, b, equal_nan=True) and np.array_equal(
            np.signbit(a[a == 0]), np.signbit(b[b == 0]))
    rtol, atol = _float_tolerances(dtype.name)
    return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def equal(expected, got, exact):
    return (isinstance(got, list) and len(expected) == len(got) and
            all(numerical(x, y, exact) for x, y in zip(expected, got)))


def comparison(name):
    if name in ("Cast", "CastLike"):
        return "cast"
    return name in """BitCast Identity Transpose Reshape Expand Slice Concat Unsqueeze Squeeze Split
                      Gather GatherElements GatherND TopK ArgMax ArgMin Where Max Min Flatten Shape Size
                      Compress ReverseSequence DepthToSpace SpaceToDepth OneHot Tile Trilu NonZero
                      Unique MaxPool GlobalMaxPool ReduceMax ReduceMin QuantizeLinear""".split()


# These four upstream ONNX node fixtures store hand-rounded 4-decimal float32
# literals in their .pb goldens (differing from ONNX 1.23.2 ReferenceEvaluator
# by 5e-5..8.4e-5, so no correct result can meet them at 1e-5). For these 10 opset
# variants only, compare against ONNX ReferenceEvaluator at full float32 precision
# (rtol=1e-5, atol=1e-6) AND verify agreement with the stored golden within one unit
# of its last decimal. Half a unit is too strict: some literals were not rounded to
# nearest (0.97278404 is stored as 0.9727). test_cumulative_ctest_regressions checks both facts.
FOUR_DECIMAL_GOLDEN_CASES = {
    "test_gridsample_bicubic",
    "test_roialign_aligned_false",
    "test_roialign_aligned_true",
    "test_averagepool_2d_ceil_last_window_starts_on_pad",
}


FOUR_DECIMAL_UNIT = 1e-4


def _matches_4dec_stored(expected_list, got_list):
    if not isinstance(got_list, list) or len(expected_list) != len(got_list):
        return False
    for exp, got in zip(expected_list, got_list):
        if not isinstance(got, dict) or got.keys() != exp.keys():
            return False
        if got.get("dtype") != exp.get("dtype") or got.get("shape") != exp.get("shape"):
            return False
        dtype = np.dtype(exp["dtype"])
        a, b = [np.frombuffer(bytes.fromhex(v["bytes"]), dtype).astype(np.float64) for v in (exp, got)]
        if a.shape != b.shape or not bool(np.allclose(a, b, rtol=0, atol=FOUR_DECIMAL_UNIT, equal_nan=True)):
            return False
    return True


def check(case):
    key, group, graph, dataset = case
    payload = graph.SerializeToString(deterministic=True)
    x, y = [[pack(port.type, v) for port, v in zip(ports, data, strict=True)]
            for ports, data in zip((graph.graph.input, graph.graph.output), dataset, strict=True)]
    kind = graph.graph.node[0].op_type
    exact = comparison(kind)
    case_name = key.split("/", 1)[1] if "/" in key else key
    use_ref = case_name in FOUR_DECIMAL_GOLDEN_CASES
    if use_ref:
        feed = {
            port.name: (onnx.numpy_helper.to_array(v) if isinstance(v, onnx.TensorProto) else np.asarray(v))
            for port, v in zip(graph.graph.input, dataset[0], strict=True)
        }
        ref_raw = ReferenceEvaluator(graph).run(None, feed)
        oracle_y = [pack(port.type, v) for port, v in zip(graph.graph.output, ref_raw, strict=True)]
    else:
        oracle_y = y
    row = dict(id=key, kind=kind, source=sha256(payload).hexdigest(), feeds=digest(x),
               expected=digest(y), comparison=exact, matched=False)
    if use_ref:
        row["oracle"] = "onnx-reference-1e-5+stored-4dec"
    for command in ([args.driver, "--format=onnx"],
                    [args.opt, "--tsp-semantics", "--tsp-structure", "--emit-bytecode"]):
        p = subprocess.run(command, input=payload, capture_output=True)
        if p.returncode:
            row.update(stage=command[1], error=p.stderr.decode(errors="replace")[:320], exit=p.returncode)
            return row
        payload = p.stdout
    row["structured"] = sha256(payload).hexdigest()
    matched = True
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "inputs.json"
        path.write_text(json.dumps(x))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_MODE=mode, TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            p = subprocess.run([args.evaluator, str(path), "."], input=payload, capture_output=True, env=env)
            if p.returncode:
                row[mode] = dict(exit=p.returncode, error=p.stderr.decode(errors="replace")[:300])
                matched = False
                continue
            d = json.loads(p.stdout)
            trace, outputs, dispatch = d["trace"], d["outputs"], d["dispatch"]
            values_match = (
                equal(oracle_y, outputs, exact) and _matches_4dec_stored(y, outputs)
                if use_ref
                else equal(y, outputs, exact)
            )
            good = (d.get("level") == 1 and d.get("mode") == mode and trace and trace[-1]["op"] == kind
                    and values_match and trace[-1]["results"] == outputs and dispatch and
                    all(mode == "selected" or (r["provider"] == "mandatory" and not r["optional"]) for r in dispatch))
            row[mode] = dict(exit=0, observed=digest(outputs), intermediate=digest(trace), actions=digest(dispatch),
                             nodes=len(trace), instructions=len(dispatch), matched=bool(good))
            if not good:
                row[mode]["disagreement"] = [i for i, (a, b) in enumerate(zip(oracle_y, outputs))
                                            if not numerical(a, b, exact)]
                row[mode]["sample"] = [str(t)[:160] for t in outputs[:3]]
                row["reference_sample"] = [str(t)[:160] for t in oracle_y[:3]]
            matched &= bool(good)
        if matched:
            matched &= all(row["mandatory"][k] == row["selected"][k] for k in ("intermediate", "observed"))
    row["matched"] = matched
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--operators", nargs="+", help="Local diagnostic subset. Qualification always omits this option.")
    args = parser.parse_args()
    entries = inventory()
    assert len(entries) == 4816 and fingerprint(entries) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    frozen = [c for c in entries if c[1] == "numeric"]
    assert len(frozen) == len(set(c[0] for c in frozen)) == 3485
    selection = [c for c in frozen if not args.operators or c[2].graph.node[0].op_type in args.operators]
    assert selection
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(check, selection))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    assert [r["id"] for r in rows] == [f[0] for f in selection]
    bad = [r for r in rows if not r["matched"]]
    if bad:
        raise AssertionError(f"{len(bad)}/{len(rows)} numerical node mismatches, including {[r['id'] for r in bad[:5]]}")
