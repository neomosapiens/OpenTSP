"""Source-ordered random streams, replay and live effect witnesses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto as T

from compiler_ir_evaluation import digest, tensor
from compiler_map_legalization import ids
from compiler_onnx_import_check import model, tensor as port
from compiler_upstream_execution import equal, fingerprint, inventory, pack


# Deterministic invocation keys make unseeded draws replayable. Each operation
# has its own stream, which advances on repeated execution inside a region.
NONCE = 1153


def upstream():
    cases = inventory()
    assert len(cases) == 4816 and fingerprint(cases) == "514f7f0c49a2e50ead4bc909b5be76de67d61d7848deed78672590533c4d1e2c"
    cases = [c for c in cases if c[1] == "distribution" or
             (c[1] == "expanded" and any(n.op_type == "RandomUniformLike" for n in c[2].graph.node))]
    assert len(cases) == 52
    for key, group, m, (feeds, expected) in cases:
        node = m.graph.node[0]
        explicit = next((int(h.get_attribute_value(a)) for a in node.attribute if a.name == "seed"), None)
        seed = NONCE if explicit is None else explicit
        source = np.random.RandomState(seed)
        x = feeds[0]
        n = x.size
        trace = []
        if node.op_type == "Dropout":
            active = len(feeds) == 3 and feeds[2].item() and feeds[1].item() != 0
            draws = n if active else 0
            mask = source.uniform(size=x.shape) >= feeds[1] if active else np.ones(x.shape, bool)
            y = x * mask * (1 / (1 - feeds[1])) if active else x
            values = [y, mask][:len(expected)]
            encoded = [pack(v.type, a) for v, a in zip(m.graph.output, expected, strict=True)]
            assert equal(encoded, list(map(tensor, values)), False)
        else:
            # The schema requires P(1)=p. The independent expanded graph
            # in ONNX 1.23.2 serializes Greater(random, p), which has the
            # opposite distribution. Judge each by its actual source.
            raw = source.uniform(size=x.shape)
            flags = x > raw
            if group == "expanded":
                assert [n.op_type for n in m.graph.node] == ["RandomUniformLike", "Greater", "Cast"]
                draw, compare, cast = m.graph.node
                assert list(compare.input) == [draw.output[0], m.graph.input[0].name]
                assert list(cast.input) == [compare.output[0]]
                u = raw.astype(x.dtype)
                flags = np.greater(u, x)
                trace = [[u], [flags]]
            values = [flags.astype(expected[0].dtype)]
            assert expected[0].shape == x.shape and np.isin(expected[0], [0, 1]).all()
            draws = n
        yield key, m, feeds, trace + [values], values, [(0, seed, 0, draws)]


def generated():
    size = 4096
    p = np.arange(size, dtype=np.float32) / (size - 1)
    for seed in (19, 171):
        nodes, ports, expected, events = [], [], [], []
        for i, (kind, attrs) in enumerate([
            ("RandomNormal", dict(mean=2., scale=.5)),
            ("RandomNormalLike", dict(mean=2., scale=.5)),
            ("RandomUniform", dict(low=-3., high=2.)),
            ("RandomUniformLike", dict(low=-3., high=2.)),
            ("Bernoulli", {}), ("RandomUniformLike", {}), ("RandomUniformLike", {})]):
            random_seed = seed if i < 5 else NONCE + i
            generator = np.random.RandomState(random_seed)
            if i < 5:
                attrs["seed"] = float(seed)
            inputs = ["p"]
            if kind in ("RandomNormal", "RandomUniform"):
                attrs["shape"] = [size]
                inputs.clear()
            name = "out_" + str(i)
            nodes.append(h.make_node(kind, inputs, [name], **attrs))
            ports.append(port(name, [size]))
            if kind.startswith("RandomNormal"):
                y = .5 * generator.normal(size=size).astype(np.float32) + 2
                assert abs(y.mean() - 2) < .04 and abs(y.std() - .5) < .04
            else:
                u = generator.uniform(size=size).astype(np.float32)
                assert abs(u.mean() - .5) < .025
                if kind == "Bernoulli":
                    y = (p > np.random.RandomState(seed).uniform(size=size)).astype(np.float32)
                    assert y[0] == 0 and y[-1] == 1 and abs(y.mean() - .5) < .025
                else:
                    y = u * (attrs.get("high", 1) - attrs.get("low", 0)) + attrs.get("low", 0)
            expected.append(y)
            events.append((i, random_seed, 0, size))
        yield f"streams/{seed}", model(nodes, [port("p", [size])], ports), [p], [[r] for r in expected], expected, events

    # A uniform just below one may round to exactly one in binary16.
    # The probabilities 0 and 1 are deterministic even on that boundary.
    for endpoint in (0, 1):
        m = model([h.make_node("Bernoulli", ["p"], ["y"], seed=33.)],
                  [port("p", [8192], T.FLOAT16)], [port("y", [8192], T.FLOAT16)])
        point = np.full(8192, endpoint, np.float16)
        assert np.any(np.random.RandomState(33).uniform(size=8192).astype(np.float16) == 1)
        yield f"end/{endpoint}", m, [point], [[point]], [point], [(0, 33, 0, 8192)]

    logits = np.array([[1., 0., -1.], [0., -np.inf, 1.]], np.float32)
    sample_size = 1024
    node = h.make_node("Multinomial", ["x"], ["y"], sample_size=sample_size, seed=77., dtype=T.INT64)
    m = model([node], [port("x", [2, 3])], [port("y", [2, sample_size], T.INT64)])
    rng = np.random.RandomState(77)
    probs = np.exp(logits.astype(np.float64) - np.max(logits, 1, keepdims=True))
    draws = np.stack([rng.choice(3, sample_size, p=row / row.sum()) for row in probs])
    assert not (draws[1] == 1).any()
    yield "categorical", m, [logits], [[draws]], [draws], [(0, 77, 0, draws.size)]

    body = h.make_graph([h.make_node("RandomUniform", [], ["row"], shape=[5], seed=31.),
                         h.make_node("Identity", ["go"], ["again"])], "draw",
                        [port("i", [], T.INT64), port("go", [], T.BOOL)],
                        [port("again", [], T.BOOL), port("row", [5])])
    m = model([h.make_node("Loop", ["n", "run"], ["out"], body=body)],
              [port("n", [], T.INT64), port("run", [], T.BOOL)], [port("out", [None, 5])])
    for count in (1, 4):
        go = np.array(True)
        draws = np.random.RandomState(31).uniform(size=(count, 5)).astype(np.float32)
        trace = [v for row in draws for v in ([row], [go])] + [[draws]]
        events = [(1, 31, i * 5, i * 5 + 5) for i in range(count)]
        yield f"loop/{count}", m, [np.array(count, np.int64), go], trace, [draws], events


    def branch(output):
        draw = h.make_node("RandomUniform", [], [output], shape=[8])
        return h.make_graph([draw], output, [], [port(output, [8])])

    node = h.make_node("If", ["pick"], ["out"], then_branch=branch("yes"), else_branch=branch("no"))
    m = model([node], [port("pick", [], T.BOOL)], [port("out", [8])])
    # Regions are ordered by attribute name. Only the selected stream advances.
    for choice, stream in [(False, 1), (True, 3)]:
        seed = NONCE + stream
        y = np.random.RandomState(seed).uniform(size=8).astype(np.float32)
        yield f"branch/{choice}", m, [np.array(choice)], [[y], [y]], [y], [(stream, seed, 0, 8)]

    # The two pure producers may merge. The draw retains its logical key.
    m = model([h.make_node("Add", ["x", "x"], ["a"]), h.make_node("Add", ["x", "x"], ["b"]),
               h.make_node("RandomUniformLike", ["b"], ["r"])], [port("x", [4])],
              [port(s, [4]) for s in ("a", "b", "r")])
    x = np.arange(4, dtype=np.float32)
    y = np.random.RandomState(NONCE + 2).uniform(size=4).astype(np.float32)
    for merge in (False, True):
        trace = [[x + x]] * (2 - merge) + [[y]]
        yield f"remap/{merge}", m, [x], trace, [x + x, x + x, y], [(2, NONCE + 2, 0, 4)]


def check(case):
    key, m, x, history, output, events = case
    onnx.checker.check_model(m, full_check=True)
    raw = m.SerializeToString(deterministic=True)
    source = subprocess.check_output([args.driver, "--format=onnx"], input=raw)
    check = subprocess.check_output([args.opt, "--tsp-semantics"], input=source)
    merge = key == "remap/True"
    lowering = subprocess.check_output([args.opt, "--tsp-structure"] + ["--tsp-merge"] * merge, input=check)
    stream_ids = sorted(set(t[0] for t in events))
    if key.startswith("branch/"):
        stream_ids = [1, 3]
    pattern = r"random_streams = \[(.*?)\]"
    observed = re.search(pattern, check.decode())
    actual = ids(observed[1]) if observed else []
    wanted = [[n, n] for n in stream_ids]
    planned = [[1, 2]] if merge else wanted
    text = lowering.decode()
    rules = text.split("tsp.rules = [", 1)[-1].split("\n", 1)[0]
    tokens = [[i, *item] for i, t in enumerate(re.findall(r'tokens = \[(.*?)\]', rules)) for item in ids(t)]
    controls = {}
    if key == "streams/19" and actual == tokens == wanted:
        for tag, before, after, diagnostic, payload in (
            ("semantic", "random_streams = [array<i64: 0, 0>", "random_streams = [array<i64: 0, 1>",
             "stale semantic facts", check.decode()),
            ("lowered", "tokens = [array<i64: 0>]", "tokens = []", "token", text)):
            assert before in payload
            r = subprocess.run([args.opt], input=payload.replace(before, after, 1), capture_output=True, text=True)
            controls[tag] = r.stderr[:252]
            assert r.returncode == 1 and not r.stdout and diagnostic in r.stderr
    expected = [[tensor(v) for v in step] for step in history]
    y = list(map(tensor, output))
    row = dict(id=key, semantic=actual, tokens=tokens, requested=wanted, planned=planned, expected=digest(expected),
               events=events, controls=controls, matched=actual == wanted and planned == tokens)
    code = subprocess.check_output([args.opt, "--emit-bytecode"], input=lowering)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "x.json"
        path.write_text(json.dumps([tensor(v) for v in x]))
        for mode in ("mandatory", "selected"):
            env = dict(os.environ, TSPC_CHECK_SEED=str(NONCE), TSPC_CHECK_MODE=mode,
                       TSPC_CHECK_TRAP=str(int(mode == "mandatory")))
            p = subprocess.run([args.evaluator, str(path), "."], input=code, capture_output=True, env=env)
            if p.returncode:
                row[mode] = dict(exit=p.returncode, error=p.stderr.decode()[:200])
                row["matched"] = False
                continue
            d = json.loads(p.stdout)
            got = [t["results"] for t in d["trace"]]
            seen = [r["stream"] for r in d["events"]]
            valid = (len(expected) == len(got) and all(equal(a, b, False) for a, b in zip(expected, got))
                     and equal(y, d["outputs"], False))
            permitted = all(not r["optional"] and r["provider"] == "mandatory"
                            for r in d["dispatch"] if mode == "mandatory")
            row[mode] = dict(exit=0, observed=digest(got), events=seen, valid=valid, permitted=permitted)
            row["matched"] &= (d["mode"] == mode and d["level"] == 1 and valid and permitted
                               and seen == [list(e) for e in events])
    row["matched"] &= row["mandatory"] == row["selected"]
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + k, required=True)
    args = parser.parse_args()
    cases = list(upstream()) + list(generated())
    assert len(cases) == len({c[0] for c in cases}) == 63
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(check, cases))
    Path(args.report).write_text(json.dumps(rows) + "\n")
    lost = [r["id"] for r in rows if r["tokens"] != r["planned"] or r["semantic"] != r["requested"]]
    bad = [r["id"] for r in rows if not r["matched"]]
    assert not bad, f"{len(bad)}/63 random execution failures, {len(lost)} missing stream identities"
    assert sum(len(r["controls"]) for r in rows) == 2
