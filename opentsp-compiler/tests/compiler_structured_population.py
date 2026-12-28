"""Check every lexical operand, omitted position and nested scope from source bytes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import onnx

from compiler_map_legalization import digest, extract_graph, ids
from compiler_onnx_population import verify_ir0_lineage
from compiler_semantic_population import inputs


def expected(graph, upgrade_map=None):
    edges, captures, source_inputs, origins, kinds = [], [], [], [], []
    definitions, scopes = [], []
    src_node_idx = [0]

    def region(graph, parent, path):
        scope = len(scopes)
        scopes.append(path)
        names = parent.copy()

        def bind(name):
            names[name] = len(definitions)
            definitions.append(len(path))

        def append(kind, args, results):
            consumer = len(edges)
            kinds.append(kind)
            used = [names[x] for x in args if x]
            edges.append(used)
            for i, value in enumerate(used):
                for node, arm in reversed(path[definitions[value]:]):
                    captures.append([node, arm, consumer, i, value])
            if kind not in ("literal", "yield", "return"):
                j = iter(range(len(args)))
                source_inputs.append([consumer, *(next(j) if k else -1 for k in args)])
            actual = 0
            for pos, result in enumerate(results):
                if result:
                    bind(result)
                    origins.append([scope, consumer, pos, actual])
                    actual += 1
            if not actual:
                origins.append([scope, consumer, -1, -1])
            return consumer

        for value in graph.input:
            bind(value.name)
        for name in [*(v.name for v in graph.initializer), *(v.values.name for v in graph.sparse_initializer)]:
            if name not in names:
                append("literal", [], [name])
        for node in graph.node:
            idx = src_node_idx[0]
            src_node_idx[0] += 1
            before = names.copy()
            entry = upgrade_map.get(idx) if upgrade_map else None
            kind = node.domain + "::" + node.op_type if node.domain else node.op_type
            node_ins = list(node.input)
            if entry:
                helpers = entry["helpers"]
                max_slot = max((s for s, _, _, _ in helpers), default=-1)
                while len(node_ins) <= max_slot:
                    node_ins.append("")
                for h_slot, h_kind, _, h_name in helpers:
                    if h_kind == "lifted_attr":
                        append("literal", [], [h_name])
                    elif h_kind == "inserted_op":
                        append("Unsqueeze", [node.input[h_slot]], [h_name])
                    node_ins[h_slot] = h_name
            parent_id = append(kind, node_ins, node.output)
            graphs = sorted((a.name, a.g) for a in node.attribute if a.HasField("g"))
            for arm, (_, sub) in enumerate(graphs):
                region(sub, before, [*path, (parent_id, arm)])
        append("yield" if path else "return", [x.name for x in graph.output], [])

    region(graph, {}, [])
    return dict(uses=edges, captures=captures, source_inputs=source_inputs, origins=origins), kinds


def inspect(text, kinds):
    witness = extract_graph(text)
    actual = {}
    for field in ("uses", "captures", "source_inputs"):
        value = re.search(field + r" = \[(.*?)\]", witness) if witness is not None else None
        actual[field] = ids(value[1]) if value else []
    actual["origins"] = [x for group in re.findall(r"origins = \[(.*?)\]", text) for x in ids(group)]
    names = re.search(r'operations = \[(.*?)\]', witness) if witness is not None else None
    names = json.loads("[" + names[1] + "]") if names else []
    errors = []
    if len(kinds) != len(names):
        errors.append("count")
    for kind, op in zip(kinds, names):
        target = {"return": "func.return", "yield": "tsp_struct.yield", "literal": "tsp_struct.literal",
                  "If": "tsp_struct.branch", "Loop": "tsp_struct.loop", "Scan": "tsp_struct.scan",
                  "SequenceMap": "tsp_struct.sequence_map"}.get(kind)
        if target and op != target or not target and not op.startswith("tsp_struct."):
            errors.append([kind, op])
    body = "\n".join(text.splitlines()[1:])
    count = sum(k not in ("literal", "yield", "return") for k in kinds)
    if body.count('guard = "all"') != count or body.count("steps = [") != count:
        errors.append("guard or program")
    if re.search(r'"tsp_source\.\w+"\(', body):
        errors.append("residual")
    return actual, names, errors


def check(item):
    key, blob = item
    raw_blob = blob
    required, kinds = expected(onnx.load_model_from_string(raw_blob).graph)
    seal = lambda value: digest(json.dumps(value, sort_keys=True).encode())
    row = dict(id=key, source=digest(raw_blob), expected=seal(required), kinds=kinds,
               nodes=len(kinds), edges=sum(map(len, required["uses"])),
               captures=len(required["captures"]))
    ir0_res = subprocess.run([args.driver, "--format=onnx"], input=raw_blob, capture_output=True)
    if ir0_res.returncode:
        return dict(row, matched=False, error=ir0_res.stderr.decode(errors="replace")[:340], code=ir0_res.returncode)
    ir0_text = ir0_res.stdout.decode()
    _, _, upgrade_map, lineage_errors = verify_ir0_lineage(raw_blob, ir0_text)
    if lineage_errors:
        return dict(row, matched=False, errors=[["lineage", lineage_errors[:4]]])
    if upgrade_map:
        required, kinds = expected(onnx.load_model_from_string(raw_blob).graph, upgrade_map=upgrade_map)
        row.update(expanded_expected=seal(required), expanded_kinds=kinds,
                   expanded_nodes=len(kinds), expanded_edges=sum(map(len, required["uses"])),
                   expanded_captures=len(required["captures"]))
    result = subprocess.run([args.opt, "--tsp-semantics", "--tsp-structure"], input=ir0_res.stdout, capture_output=True)
    if result.returncode:
        return dict(row, matched=False, error=result.stderr.decode(errors="replace")[:340], code=result.returncode)
    blob = result.stdout
    observed, names, errors = inspect(blob.decode(), kinds)
    for field in required:
        if required[field] != observed[field]:
            errors.append([field, required[field][:6], observed[field][:6]])
    return dict(row, matched=not errors, actual=seal(observed), lowered=digest(blob), ops=names, errors=errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    sources = list(inputs())
    cases = Counter(k for k, _ in sources)
    assert len(cases) == len(sources) == 8784
    with ThreadPoolExecutor(max_workers=20) as workers:
        results = list(workers.map(check, sources))
    args.report.write_text(json.dumps(results) + "\n")
    assert Counter(row["id"] for row in results) == cases
    assert len(set(kind for r in results for kind in r["kinds"]) - {"yield", "literal", "return"}) == 212
    failed = [row["id"] for row in results if not row["matched"]]
    if failed:
        raise AssertionError(f"{len(failed)}/8784 source graphs missing structured semantics or edges {failed[:5]}")
