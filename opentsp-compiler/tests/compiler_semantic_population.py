"""Reconcile every ONNX definition and declared shape against checked IR-0."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import threading

import numpy as np
import onnx
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

from compiler_onnx_binding_check import cases
from compiler_onnx_composition_check import selection
from compiler_onnx_population import fingerprint, population, verify_ir0_lineage
from compiler_shape_check import get_shapes
from compiler_upstream_execution import inventory
from worker_pool import available_jobs


def definitions(graph):
    # Source order includes a parent result before each nested scope.
    # Initializers with a matching formal are defaults, never extra values.
    info = {v.name: v.type for v in (*graph.input, *graph.output, *graph.value_info)}
    seen = set()
    for arg in graph.input:
        seen.add(arg.name)
        yield arg.type
    for t in graph.initializer:
        if t.name not in seen:
            yield h.make_tensor_type_proto(t.data_type, list(t.dims))
    for t in graph.sparse_initializer:
        if t.values.name not in seen:
            yield h.make_sparse_tensor_type_proto(t.values.data_type, list(t.dims))
    for op in graph.node:
        for name in op.output:
            if name:
                yield info.get(name)
        for attr in sorted(op.attribute, key=lambda a: a.name):
            if attr.HasField("g"):
                yield from definitions(attr.g)


def inputs():
    sources, _, _ = population()
    chained, _, _ = selection()
    for group, data in (("source", sources), ("chained", chained)):
        for name, (raw, _) in data.items():
            yield f"{group}/{name}", raw
    for name, g in cases():
        yield "prior/" + name, g.SerializeToString(deterministic=True)


def positions(graph):
    """The scope and name of each value, in the order of `definitions`."""
    scope = graph.SerializeToString(deterministic=True)
    seen = {arg.name for arg in graph.input}
    yield from ((scope, arg.name) for arg in graph.input)
    names = [t.name for t in graph.initializer] + [t.values.name for t in graph.sparse_initializer]
    yield from ((scope, name) for name in names if name not in seen)
    for op in graph.node:
        yield from ((scope, name) for name in op.output if name)
        for attr in sorted(op.attribute, key=lambda a: a.name):
            if attr.HasField("g"):
                yield from positions(attr.g)


RECORDS = threading.local()


def schema_types(model, decls):
    """The types that operator schemas give to values without a declared one, by the position of the value."""
    versions = {o.domain: o.version for o in model.opset_import}
    ops = trace_ir_values(model.graph, versions.get("", 1), decls, None)[0]
    out, known, before = {}, list(decls), -1
    while before != len(out):  # A body precedes its operator in this list, but can use types from outside.
        before = len(out)
        for value, kind in _schema_types(ops, versions, known):
            out[value], known[value] = kind, h.make_tensor_type_proto(kind, None)
    return out


def _schema_types(ops, versions, decls):
    for rec in ops:
        node = rec["node"]
        schema = onnx.defs.get_schema(node.op_type, versions[node.domain], node.domain)
        formal = lambda ports, i: ports[min(i, len(ports) - 1)]
        bound = {}
        for i, value in enumerate(rec["slot_inputs"]):
            if value is not None and schema.inputs:
                bound[formal(schema.inputs, i).type_str] = decls[value]
        for i, value in enumerate(rec["slot_outputs"]):
            if value is None or decls[value] is not None:
                continue
            # Output i of Gradient is the derivative with respect to input i, and has its type.
            ty = decls[rec["slot_inputs"][i]] if node.op_type == "Gradient" else bound.get(
                formal(schema.outputs, i).type_str)
            if ty is not None and ty.HasField("tensor_type"):
                yield value, ty.tensor_type.elem_type


class Recorder(ReferenceEvaluator):
    """ONNX's own evaluator, which also records the type and shape of every value of every scope."""
    def run(self, output_names, feed_inputs, *args, **kwargs):
        wanted = self.output_names if output_names is None else output_names
        kwargs.pop("intermediate", None)
        results = super().run(None, feed_inputs, *args, intermediate=True, **kwargs)
        graph = self.proto_.graph if isinstance(self.proto_, onnx.ModelProto) else self.proto_
        if isinstance(graph, onnx.GraphProto):
            scope = graph.SerializeToString(deterministic=True)
            for name, value in results.items():
                if isinstance(value, (np.ndarray, np.generic)):
                    RECORDS.seen[scope, name].add((np.asarray(value).dtype, np.shape(value)))
        return [results[name] for name in wanted]


@lru_cache(maxsize=None)
def upstream():
    return {name: data[0] for name, _, _, data in inventory()}


def feeds(name, graph):
    """The upstream inputs of this case, or else ones for each declared type, with 2 for an open extent."""
    ports = [p for p in graph.input if p.name not in {t.name for t in graph.initializer}]
    data = upstream().get(name.split("/", 1)[1])
    if data is not None and len(data) == len(ports):
        return {p.name: onnx.numpy_helper.to_array(v) if isinstance(v, onnx.TensorProto) else v
                for p, v in zip(ports, data, strict=True)}
    out = {}
    for p in ports:
        if not p.type.HasField("tensor_type"):
            return None
        t = p.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") else 2 for d in t.shape.dim]
        out[p.name] = np.ones(shape, h.tensor_dtype_to_np_dtype(t.elem_type))
    return out


def observed(name, model):
    RECORDS.seen = defaultdict(set)
    data = feeds(name, model.graph)
    problem = None if data is not None else "no inputs"
    if not problem:
        try:
            Recorder(model).run(None, data)
        except Exception as e:  # The values before the operator that cannot be evaluated remain.
            problem = f"{type(e).__name__}: {e}"[:200]
    return RECORDS.seen, problem


def proto_mode(ty):
    if ty is None:
        return None
    if ty.HasField("tensor_type"):
        kind = onnx.TensorProto.DataType.Name(ty.tensor_type.elem_type)
        return "exact" if kind.startswith(("INT", "UINT", "BOOL")) else "strict"
    if ty.HasField("sparse_tensor_type"):
        kind = onnx.TensorProto.DataType.Name(ty.sparse_tensor_type.elem_type)
        return "exact" if kind.startswith(("INT", "UINT", "BOOL")) else "strict"
    return "strict"


def trace_ir_values(graph, opset, decls, expected_modes):
    """Mirror Import.cpp / GraphIndex::numberRegion value numbering & subgraph edges."""
    ops = []
    block_arg_to_op = {}
    vid = 0

    def visit(g, outer_scope, outer_info):
        nonlocal vid
        scope = dict(outer_scope)
        info = dict(outer_info)
        for v in (*g.input, *g.value_info, *g.output):
            if v.HasField("type"):
                info[v.name] = v.type
        seen = set()
        block_args = []
        for arg in g.input:
            seen.add(arg.name)
            scope[arg.name] = vid
            block_args.append(vid)
            vid += 1
        for t in g.initializer:
            if t.name not in seen:
                scope[t.name] = vid
                vid += 1
        for t in g.sparse_initializer:
            if t.values.name not in seen:
                scope[t.values.name] = vid
                vid += 1
        for node in g.node:
            operands = []
            slot_inputs = []
            for name in node.input:
                if name:
                    arg_id = scope[name]
                    operands.append(arg_id)
                    slot_inputs.append(arg_id)
                else:
                    slot_inputs.append(None)
            outputs = []
            slot_outputs = []
            for name in node.output:
                if name:
                    outputs.append(vid)
                    slot_outputs.append(vid)
                    vid += 1
                else:
                    slot_outputs.append(None)
            subgraphs = []
            for attr in sorted(node.attribute, key=lambda a: a.name):
                if attr.HasField("g"):
                    sub_info = visit(attr.g, scope, info)
                    subgraphs.append(sub_info)
            for name, out_id in zip((n for n in node.output if n), outputs):
                scope[name] = out_id
            op_rec = dict(node=node, operands=operands, slot_inputs=slot_inputs,
                          outputs=outputs, slot_outputs=slot_outputs, subgraphs=subgraphs)
            op_idx = len(ops)
            ops.append(op_rec)
            for sub in subgraphs:
                for b_arg in sub["inputs"]:
                    block_arg_to_op[b_arg] = (op_idx, sub)
        return dict(inputs=block_args, outputs=[scope[o.name] for o in g.output])

    visit(graph, {}, {})
    assert vid == len(decls)
    return ops, block_arg_to_op


ALL_IO_SENSITIVE = frozenset({
    "QuantizeLinear", "DynamicQuantizeLinear", "TopK", "ArgMax", "ArgMin", "Hardmax",
    "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "NonZero", "NonMaxSuppression",
    "Unique", "Round", "Floor", "Ceil", "Sign", "IsNaN", "IsInf", "Bernoulli", "Multinomial",
})


def expected_sensitivity(g, expected_modes, op_opsets=None):
    opset = next((o.version for o in g.opset_import if not o.domain), 18)
    ops, block_arg_to_op = trace_ir_values(g.graph, opset, expected_modes, expected_modes)
    result_to_op = {}
    for op_idx, rec in enumerate(ops):
        for ordinal, res_id in enumerate(rec["outputs"]):
            result_to_op[res_id] = (op_idx, ordinal)

    sensitive = [False] * len(expected_modes)
    pending = []

    def mark(vid):
        if vid is not None and not sensitive[vid]:
            sensitive[vid] = True
            pending.append(vid)

    for rec in ops:
        node = rec["node"]
        if node.domain:
            continue
        kind = node.op_type
        n_opset = (op_opsets or {}).get(node.name, opset) if node.name else opset
        ins = rec["slot_inputs"]
        outs = rec["slot_outputs"]
        if kind in ("Cast", "CastLike"):
            if rec["outputs"] and expected_modes[rec["outputs"][0]] == "exact":
                mark(rec["outputs"][0])
        elif kind in ALL_IO_SENSITIVE:
            for v in rec["operands"]:
                mark(v)
            for v in rec["outputs"]:
                mark(v)
        elif kind == "MaxPool":
            if len(outs) >= 2 and outs[1] is not None:
                mark(ins[0])
                mark(outs[1])
        elif kind in ("Gather", "GatherElements", "GatherND", "Scatter", "ScatterElements",
                      "ScatterND", "SequenceAt", "Compress", "GridSample", "MaxRoiPool", "Upsample"):
            if len(ins) > 1:
                mark(ins[1])
        elif kind == "SequenceErase":
            if len(rec["operands"]) == 2:
                mark(ins[1])
        elif kind in ("Where", "If", "ConstantOfShape"):
            if ins:
                mark(ins[0])
        elif kind == "OneHot":
            for pos in (0, 1):
                if pos < len(ins):
                    mark(ins[pos])
        elif kind == "Range":
            for v in rec["operands"]:
                mark(v)
        elif kind in ("Reshape", "Expand", "Tile", "Trilu", "CenterCropPad", "Resize") or (
                kind == "Slice" and n_opset >= 10) or (kind == "Split" and n_opset >= 13):
            for v in ins[1:]:
                mark(v)
        elif kind == "Pad" and n_opset >= 11:
            for pos in (1, 3):
                if pos < len(ins):
                    mark(ins[pos])
        elif kind in ("RoiAlign", "MaxUnpool"):
            for pos in (1, 2):
                if pos < len(ins):
                    mark(ins[pos])
        elif kind == "Loop":
            for pos in (0, 1):
                if pos < len(ins):
                    mark(ins[pos])
            if rec["subgraphs"] and rec["subgraphs"][0]["outputs"]:
                mark(rec["subgraphs"][0]["outputs"][0])

    while pending:
        v = pending.pop()
        if v in block_arg_to_op:
            op_idx, sub = block_arg_to_op[v]
            for inp in ops[op_idx]["operands"]:
                mark(inp)
            for yld in sub["outputs"]:
                mark(yld)
            continue
        if v in result_to_op:
            op_idx, ordinal = result_to_op[v]
            rec = ops[op_idx]
            for inp in rec["operands"]:
                mark(inp)
            sub_ord = ordinal + (1 if not rec["node"].domain and rec["node"].op_type == "Loop" else 0)
            for sub in rec["subgraphs"]:
                if sub_ord < len(sub["outputs"]):
                    mark(sub["outputs"][sub_ord])
    return sensitive


def expand_source_model_with_verified_lineage(blob, ir0_text):
    """Verify IR-0 lineage against original ONNX bytes and return an expanded ModelProto if legacy upgrades occurred.

    Derived strictly from the original ModelProto and verified 1-to-1 against IR-0 tsp_source.origin records.
    Returns (effective_model, upgrade_map, lineage_errors).
    """
    _, _, upgrade_map, errors = verify_ir0_lineage(blob, ir0_text)
    if errors:
        return None, {}, {}, errors
    model = onnx.load_model_from_string(blob)
    if not upgrade_map:
        return model, {}, {}, []
    # Build expanded ModelProto from verified source-derived legacy upgrade specs (never blind compiler output).
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    versions = {op.domain: op.version for op in model.opset_import}
    if model.ir_version < 3:
        versions.setdefault("", 1)
    node_cursor = [0]

    def rewrite_graph(g, outer_types):
        info = dict(outer_types)
        for v in (*g.input, *g.value_info, *g.output):
            if v.HasField("type"):
                info[v.name] = v.type
        for t in g.initializer:
            info[t.name] = h.make_tensor_type_proto(t.data_type, list(t.dims))
        new_nodes = []
        for node in g.node:
            idx = node_cursor[0]
            node_cursor[0] += 1
            entry = upgrade_map.get(idx)
            if entry is None:
                new_nodes.append(node)
                continue
            orig = entry["origin"]
            helpers = entry["helpers"]
            rewritten = onnx.NodeProto()
            rewritten.CopyFrom(node)
            rewritten.ClearField("attribute")
            lifted_attr_names = {h_attr for _, h_kind, h_attr, _ in helpers if h_kind == "lifted_attr"}
            for a in node.attribute:
                if a.name == "consumed_inputs" or a.name in lifted_attr_names:
                    continue
                if a.HasField("g"):
                    sub = onnx.AttributeProto()
                    sub.CopyFrom(a)
                    sub.g.CopyFrom(rewrite_graph(a.g, info))
                    rewritten.attribute.append(sub)
                else:
                    rewritten.attribute.append(a)
            # Ensure target input slot list covers all lifted slots
            max_slot = max((s for s, _, _, _ in helpers), default=-1)
            while len(rewritten.input) <= max_slot:
                rewritten.input.append("")
            for h_slot, h_kind, h_attr, h_name in helpers:
                if h_kind == "lifted_attr":
                    src_attr = next((a for a in node.attribute if a.name == h_attr), None)
                    t_proto = onnx.TensorProto(name=h_name)
                    if h_attr == "value":
                        elem_code = info[node.input[0]].tensor_type.elem_type
                        fill_val = src_attr.f if src_attr is not None else 0.0
                        t_proto.data_type = elem_code
                        if elem_code == onnx.TensorProto.DOUBLE:
                            t_proto.double_data.append(fill_val)
                        elif elem_code == onnx.TensorProto.FLOAT:
                            t_proto.float_data.append(fill_val)
                        elif elem_code == onnx.TensorProto.FLOAT16:
                            t_proto.int32_data.append(int(np.float16(fill_val).view(np.uint16)))
                    elif h_attr == "scales":
                        t_proto.data_type = onnx.TensorProto.FLOAT
                        t_proto.dims.append(len(src_attr.floats))
                        t_proto.float_data.extend(src_attr.floats)
                    else:
                        t_proto.data_type = onnx.TensorProto.INT64
                        t_proto.dims.append(len(src_attr.ints))
                        t_proto.int64_data.extend(src_attr.ints)
                    vi = h.make_tensor_value_info(h_name, t_proto.data_type, list(t_proto.dims))
                    new_nodes.append(h.make_node("Constant", [], [h_name], value=t_proto))
                    g.value_info.append(vi)
                    info[h_name] = vi.type
                    rewritten.input[h_slot] = h_name
                elif h_kind == "inserted_op":
                    data_ty = info[node.input[0]].tensor_type
                    slope_ty = info[node.input[1]].tensor_type
                    axes = list(range(1, len(data_ty.shape.dim) - 1))
                    unsq = h.make_node("Unsqueeze", [node.input[1]], [h_name], axes=axes)
                    new_nodes.append(unsq)
                    unsq_dims = [slope_ty.shape.dim[0].dim_value if slope_ty.shape.dim[0].HasField("dim_value") else None]
                    unsq_dims.extend([1] * len(axes))
                    vi = h.make_tensor_value_info(h_name, slope_ty.elem_type, unsq_dims)
                    g.value_info.append(vi)
                    info[h_name] = vi.type
                    rewritten.input[h_slot] = h_name
            rewritten.name = f"__tspc_upgraded_{idx}"
            op_opsets[rewritten.name] = orig["target_opset"]
            new_nodes.append(rewritten)
        del g.node[:]
        g.node.extend(new_nodes)
        return g

    op_opsets = {}
    rewrite_graph(inferred.graph, {})
    return inferred, upgrade_map, op_opsets, []


def compare_precision_and_shapes(name, blob, text, ir0_text=None):
    """Compare every type, mode and extent with ONNX. Whatever IR-0 states has to be confirmed there.

    Strict inference over the source gives what ONNX itself knows. A statement beyond that has to agree with every
    value that ONNX's evaluator computes, and there has to be such a value. Without a statement on either side the
    extent is really open.
    """
    op_opsets = None
    if ir0_text is not None:
        g, _, op_opsets, lineage_errors = expand_source_model_with_verified_lineage(blob, ir0_text)
        if lineage_errors:
            return dict(id=name, source=fingerprint(blob), expected=0,
                        problems=[["lineage", lineage_errors[:4]]], ir=fingerprint(text.encode()),
                        dimensions=0, inferred=0, observed=0, open=0)
    else:
        g = onnx.load_model_from_string(blob)
    ig = onnx.shape_inference.infer_shapes(g, data_prop=True)
    decls, places = list(definitions(ig.graph)), list(positions(g.graph))
    assert len(decls) == len(places)
    row = dict(id=name, source=fingerprint(blob), expected=len(decls), problems=[], ir=fingerprint(text.encode()),
               dimensions=0, inferred=0, observed=0, open=0)
    modes = [(int(i), mode, sens == "true") for mode, sens, i in re.findall(
        r'\{mode = "(strict|exact)", sensitive = (true|false), value = (\d+) : i64\}', text)]
    row["actual"] = len(modes)
    if [i for i, _, _ in modes] != list(range(len(decls))):
        row["problems"].append(["definitions", len(decls), len(modes)])
        return row
    try:
        shapes = get_shapes(text)
    except AssertionError as e:
        row["problems"].append(str(e))
        return row

    seen = None

    def values(i):
        nonlocal seen
        if seen is None:
            seen, row["evaluation"] = observed(name, g)
        return seen.get(places[i], ())

    expected_modes = []
    declared = schema_types(g, decls) if None in decls else {}
    for i, ty in enumerate(decls):
        if ty is None:
            kinds = {declared[i]} if i in declared else {h.np_dtype_to_tensor_dtype(t) for t, _ in values(i)}
            if len(kinds) != 1:
                row["problems"].append(["type", i, places[i][1], sorted(kinds)])
                kinds = {onnx.TensorProto.FLOAT}
            ty = decls[i] = h.make_tensor_type_proto(kinds.pop(), None)
        expected_modes.append(proto_mode(ty))

    want_sensitive = expected_sensitivity(g, expected_modes, op_opsets=op_opsets)
    for i, ty in enumerate(decls):
        if modes[i][1] != expected_modes[i]:
            row["problems"].append(["mode", i, expected_modes[i], modes[i]])
        if modes[i][2] != want_sensitive[i]:
            row["problems"].append(["sensitive", i, want_sensitive[i], modes[i]])
        if not ty.HasField("tensor_type"):
            continue
        t, actual = ty.tensor_type, shapes.get(i)
        dims = [d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim] if t.HasField("shape") else None
        if actual is None:
            row["open"] += dims is None
            if dims is not None:
                row["problems"].append(["shape", i, dims, actual])
            continue
        row["dimensions"] += len(actual)
        if dims is None and (not actual or min(actual) < 0) and not values(i):
            row["problems"].append(["unconfirmed rank", i, places[i][1], actual])
        if (dims is not None and len(dims) != len(actual)) or (dims is None and any(
                len(shape) != len(actual) for _, shape in values(i))):
            row["problems"].append(["rank", i, dims, actual])
            continue
        for axis, got in enumerate(actual):
            want = dims and dims[axis]
            if want is not None:
                row["inferred"] += 1
                if got != want:
                    row["problems"].append(["shape", i, dims, actual])
            elif got < 0:
                row["open"] += 1
            else:
                row["observed"] += 1
                sizes = {shape[axis] for _, shape in values(i)}
                if sizes != {got}:
                    row["problems"].append(["shape" if sizes else "unconfirmed", i, axis, actual, sorted(sizes)])
    return row


def check(item):
    name, blob = item
    raw_blob = blob
    ir0_text = None
    for idx, cmd in enumerate(([args.driver, "--format=onnx"], [args.opt, "--tsp-semantics"])):
        p = subprocess.run(cmd, input=blob, capture_output=True)
        if p.returncode:
            return dict(id=name, source=fingerprint(raw_blob), expected=0,
                        problems=[[cmd[1], p.returncode, p.stderr.decode(errors="replace")[:440]]])
        blob = p.stdout
        if idx == 0:
            ir0_text = blob.decode()
    return compare_precision_and_shapes(name, raw_blob, blob.decode(), ir0_text=ir0_text)


def reconcile(expected, rows):
    ids = Counter(row["id"] for row in rows)
    missing = list((expected - ids).elements())
    extra = list((ids - expected).elements())
    return missing, extra, [r["id"] for r in rows if r["problems"]]


def unconfirmed_facts_are_found(data, rows):
    """Change what ONNX's inference does not know: a mode without a declared type, and an extent."""
    found = Counter()
    for row in rows:
        if found["mode"] and found["extent"]:
            return
        if not row["observed"]:
            continue
        blob = data[row["id"]]
        ir0 = subprocess.check_output([args.driver, "--format=onnx"], input=blob)
        text = subprocess.check_output([args.opt, "--tsp-semantics"], input=ir0).decode()
        decls = list(definitions(onnx.shape_inference.infer_shapes(
            onnx.load_model_from_string(blob), data_prop=True).graph))
        shapes = get_shapes(text)
        for i, ty in enumerate(decls):
            if ty is None and not found["mode"]:
                changed = re.sub(r'mode = "(strict|exact)"(, sensitive = \w+, value = %d : i64)' % i,
                                 lambda m: f'mode = "{dict(strict="exact", exact="strict")[m[1]]}"{m[2]}', text)
                kind = "mode"
            elif (ty is not None and ty.HasField("tensor_type") and not ty.tensor_type.HasField("shape")
                  and shapes.get(i) and min(shapes[i]) > 0 and not found["extent"]):
                old = "array<i64: " + ", ".join(map(str, [i, *shapes[i]])) + ">"
                changed = text.replace(old, "array<i64: " + ", ".join(map(str, [i, shapes[i][0] + 1, *shapes[i][1:]])) + ">")
                kind = "extent"
            else:
                continue
            assert changed != text
            if not compare_precision_and_shapes(row["id"], blob, changed)["problems"]:
                raise AssertionError(f"changed {kind} of value {i} of {row['id']} was accepted")
            found[kind] += 1
    raise AssertionError(f"no case for a control: {found}")


def main():
    data = list(inputs())
    expected = Counter(k for k, _ in data)
    if len(expected) != len(data) or Counter(k.split("/", 1)[0] for k in expected) != dict(
            prior=395, source=5209, chained=3180):
        raise AssertionError("source identity change")
    upstream()  # Collected once, before the workers start.
    with ProcessPoolExecutor(max_workers=available_jobs(args.jobs)) as workers:
        rows = list(workers.map(check, data, chunksize=20))
    missing, extra, bad = reconcile(expected, rows)
    args.report.write_text(json.dumps(dict(missing=missing, extra=extra, failed=bad, rows=rows)) + "\n")
    assert reconcile(expected, rows[1:])[0] == [rows[0]["id"]]
    assert reconcile(expected, [*rows, rows[-1]])[1] == [rows[-1]["id"]]
    if missing or extra or bad:
        for r in [r for r in rows if r["problems"]][:6]:
            print(r["id"], r["problems"][:2])
        raise AssertionError(f"{len(missing)} missing, {len(extra)} extra and {len(bad)} wrong IR-0 signatures")
    # Negative control: flipping sensitive = true <-> false must be caught by compare_precision_and_shapes.
    sample_id, sample_blob = data[0]
    ir0 = subprocess.check_output([args.driver, "--format=onnx"], input=sample_blob)
    sem_txt = subprocess.check_output([args.opt, "--tsp-semantics"], input=ir0).decode()
    if "sensitive = false" in sem_txt:
        mutated = sem_txt.replace("sensitive = false", "sensitive = true", 1)
    else:
        mutated = sem_txt.replace("sensitive = true", "sensitive = false", 1)
    neg = compare_precision_and_shapes(sample_id, sample_blob, mutated)
    if not any(p[0] == "sensitive" for p in neg["problems"]):
        raise AssertionError("flipped sensitive flag escaped semantic population verification")
    unconfirmed_facts_are_found(dict(data), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--opt", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    main()
