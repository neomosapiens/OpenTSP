"""Require implicit StableHLO streams, while preserving explicit state as ordinary SSA."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from compiler_ir_evaluation import tensor, digest
from compiler_map_legalization import ids
from compiler_upstream_execution import equal


def implicit():
    for kind, dtype, t, a, b in [
        ("NORMAL", "float32", "f32", 3., 1.5), ("UNIFORM", "float64", "f64", -4., 3.),
        ("UNIFORM", "int32", "i32", -9, 5)]:
        code = f"""module {{
  func.func @main(%a: tensor<{t}>, %b: tensor<{t}>) -> (tensor<3x7x{t}>, tensor<3x7x{t}>) {{
    %s = stablehlo.constant dense<[3, 7]> : tensor<2xi64>
    %x = stablehlo.rng %a, %b, %s, distribution = {kind} : (tensor<{t}>, tensor<{t}>, tensor<2xi64>) -> tensor<3x7x{t}>
    %y = stablehlo.rng %a, %b, %s, distribution = {kind} : (tensor<{t}>, tensor<{t}>, tensor<2xi64>) -> tensor<3x7x{t}>
    return %x, %y : tensor<3x7x{t}>, tensor<3x7x{t}>
  }}
}}"""
        for nonce in (1, 87):
            expected = []
            for site in (1, 2):
                gen = np.random.RandomState(nonce + site)
                if kind == "NORMAL":
                    v = gen.normal(a, b, size=(3, 7))
                elif t == "i32":
                    v = gen.randint(a, b, size=(3, 7), dtype=np.int32)
                else:
                    v = gen.uniform(a, b, size=(3, 7))
                expected.append(tensor(v.astype(dtype)))
            yield f"{kind}/{t}/{nonce}", code, nonce, [tensor(np.array(x, dtype)) for x in (a, b)], expected


def explicit():
    # StableHLO 1d03e52c spec.md (Threefry key 1, counter 2) and testdata
    # rng_bit_generator_uint64_2.mlir. Other known answers were generated
    # independently with Random123 1.14.0, Threefry2x32 and Philox4x32.
    three = [9236835810183407956, 16087790271692313299, 18212823393184779219, 2658481902456610144]
    philox = [1713891541, 3781805453, 3159862348, 2600524760, 4175744164, 1555169499, 2980410603, 159317863]
    carry = [4090393677, 3753482255, 1518119633, 634470994, 2219120097, 4035800746, 253345875, 2214098416]
    for algo, raw, after, shape, ty, payload in [
        ("THREE_FRY", [1, 2], [1, 6], [2, 2], "ui64", np.array(three, np.uint64)),
        ("THREE_FRY", [3, 3], [3, 4], [], "ui64", np.array(3349939604322698703, np.uint64)),
        ("THREE_FRY", [1, 2], [1, 5], [5], "ui32", np.array(three, np.uint64).view(np.uint32)[:5]),
        ("THREE_FRY", [3, 3], [3, 3], [0, 2], "ui64", np.zeros(0, np.uint64)),
        ("PHILOX", [0, 0], [0, 2], [7], "ui32", np.array(philox[:7], np.uint32)),
        ("PHILOX", [0, 2**64 - 1, 0], [0, 1, 1], [8], "ui32", np.array(carry, np.uint32)),
        ("PHILOX", [0, 0, 0], [0, 2, 0], [4], "ui64", np.array(philox, np.uint32).view(np.uint64)),
        ("DEFAULT", [0, 0], [0, 2], [6], "f32", np.array(philox[:6], np.uint32).view(np.float32)),
        ("DEFAULT", [0, 0], [0, 1], [13], "ui8", np.array(philox, np.uint32).view(np.uint8)[:13]),
    ]:
        state = f"tensor<{len(raw)}xui64>"
        value = "tensor<" + "".join(str(k) + "x" for k in shape) + ty + ">"
        text = f"""module {{
  func.func @main(%k: {state}) -> ({value}, {state}, {state}) {{
    %s, %b = stablehlo.rng_bit_generator %k, algorithm = {algo} : ({state}) -> ({state}, {value})
    return %b, %s, %k : {value}, {state}, {state}
  }}
}}"""
        old = tensor(np.array(raw, np.uint64))
        expected = [tensor(payload.reshape(shape)), tensor(np.array(after, np.uint64)), old]
        yield f"{algo}/{value}", text, 3, [old], expected


def check(key, text, nonce, feeds, expected):
    source = subprocess.check_output([args.driver, "--format=stablehlo"], input=text.encode())
    checked = subprocess.check_output([args.opt, "--tsp-semantics"], input=source)
    streams = re.search(r"random_streams = \[(.*?)\]", checked.decode())
    pairs = ids(streams[1]) if streams else []
    pure = "rng_bit_generator" in text
    planned = [] if pure else [[1, 1], [2, 2]]
    row = dict(id=key, semantic=pairs, expected=digest(expected), matched=pairs == planned)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "x.json"
        path.write_text(json.dumps(feeds))
        for mode in ("mandatory", "selected"):
            opt = ["--tsp-merge"] if mode == "selected" else []
            structured = subprocess.check_output([args.opt, "--tsp-structure", *opt], input=checked)
            rules = structured.decode().split("tsp.rules = [", 1)[-1].split("\n", 1)[0]
            tokens = [[i, *item] for i, t in enumerate(re.findall(r'tokens = \[(.*?)\]', rules)) for item in ids(t)]
            bc = subprocess.check_output([args.opt, "--emit-bytecode"], input=structured)
            env = dict(os.environ, TSPC_CHECK_SEED=str(nonce), TSPC_CHECK_MODE=mode,
                       TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            proc = subprocess.run([args.evaluator, str(path), "."], input=bc, capture_output=True, env=env)
            if proc.returncode:
                row[mode] = dict(exit=proc.returncode, tokens=tokens, error=proc.stderr.decode()[:200])
                row["matched"] = False
                continue
            d = json.loads(proc.stdout)
            trace = d["trace"]
            events = [e["stream"] for e in d["events"]]
            row[mode] = dict(tokens=tokens, observed=digest(d["outputs"]), events=events)
            if pure:
                row["matched"] &= (d["level"] == 1 and d["mode"] == mode and not tokens and not events
                                   and expected == d["outputs"] and len(trace) == 1
                                   and trace[0]["results"] == [expected[1], expected[0]])
                continue
            row["matched"] &= (d["level"] == 1 and d["mode"] == mode and tokens == planned and
                               events == [[n, nonce + n, 0, 21] for n in (1, 2)] and
                               equal(expected, d["outputs"], False) and len(trace) == 3 and
                               [trace[i]["results"][0] for i in (1, 2)] == d["outputs"])
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("driver", "opt", "report", "evaluator"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    rows = [check(*case) for case in [*implicit(), *explicit()]]
    Path(args.report).write_text(json.dumps(rows) + "\n")
    failed = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 15 and not failed, f"missing or incorrect StableHLO draws or stream ownership {failed}"
