"""Independent import census over pinned upstream graphs and schema revisions.

The population is frozen before invoking the driver. Original upstream cases
are mandatory. An attempted opset projection that fails upstream validation
is recorded separately and never removes the corresponding original.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import warnings

import onnx
from onnx import TensorProto as T, defs, helper as h
from onnx.backend.test.case.node import collect_testcases

from compiler_onnx_import_check import model, tensor
from worker_pool import available_jobs

ORIGINAL_NAMES = "838f658177b33ef9bdfdbcc4fab345851ca2d3ddabd645555af54d864c4dca54"


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def originals():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        source = [(c.name, c.model) for c in collect_testcases()]
    root = Path(onnx.__file__).parent / "backend/test/data"
    source.extend((str(p.relative_to(root)), onnx.load(p)) for p in sorted(root.rglob("*.onnx")))
    names = sorted(n for n, _ in source)
    if len(set(names)) != 2033 or fingerprint("\n".join(names).encode()) != ORIGINAL_NAMES:
        raise ValueError("changed upstream ONNX population")
    return source


def supplement(version):
    def graph(kind, ports, shape, dtype=T.FLOAT, **attrs):
        return model([h.make_node(kind, [p.name for p in ports], ["y"], **attrs)],
                     ports, [tensor("y", shape, dtype)], version=version)

    x = tensor("x", [1, 2, 3, 4])
    yield graph("GlobalLpPool", [x], [1, 2, 1, 1])
    yield graph("MaxRoiPool", [x, tensor("rois", [2, 5])], [2, 2, 1, 1], pooled_shape=[1, 1])
    yield graph("MeanVarianceNormalization", [x], [1, 2, 3, 4])
    yield graph("Multinomial", [tensor("x", [3, 8])], [3, 1], T.INT32)
    yield model(
        [h.make_node("RandomNormal", [], ["y"], shape=[7])], [], [tensor("y", [7])], version=version)
    yield graph("RandomNormalLike", [x], [1, 2, 3, 4])
    yield model([h.make_node("RandomUniform", [], ["y"], shape=[7])],
                [], [tensor("y", [7])], version=version)
    yield model([h.make_node("Optional", ["x"], ["o"]),
                 h.make_node("OptionalGetElement", ["o"], ["y"])],
                [x], [tensor("y", [1, 2, 3, 4])], version=version)


def expected_nodes(graph, versions):
    for node in graph.node:
        opset = versions[node.domain]
        schema = defs.get_schema(node.op_type, opset, node.domain)
        yield (node.domain, node.op_type, opset, schema.since_version)
        for a in sorted(node.attribute, key=lambda a: a.name):
            if a.HasField("g"):
                yield from expected_nodes(a.g, versions)


def declaration_set(version):
    effective = {s.name: defs.get_schema(s.name, version)
                 for s in defs.get_all_schemas_with_history() if not s.domain and s.since_version <= version}
    return {n: ("deprecated" if s.deprecated else "active") for n, s in sorted(effective.items())}


def population():
    if onnx.__version__ != "1.23.2":
        raise ValueError("expected ONNX 1.23.2")
    original = originals()
    invalid = []
    eligible = {}

    def add(name, g):
        if name in eligible:
            raise ValueError("duplicate " + name)
        versions = {op.domain: op.version for op in g.opset_import}
        if g.ir_version < 3:
            versions.setdefault("", 1)
        eligible[name] = (g.SerializeToString(deterministic=True), list(expected_nodes(g.graph, versions)))

    for name, g in original:
        onnx.checker.check_model(g)
        add("original/" + name, g)
    inventory = {}
    for version in (18, 21):
        prefix = f"opset{version}/"
        for name, source in original:
            if not any(not op.domain for op in source.opset_import):
                continue
            g = onnx.ModelProto()
            g.CopyFrom(source)
            for op in g.opset_import:
                if not op.domain:
                    op.version = version
            try:
                onnx.checker.check_model(g, full_check=True)
            except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as e:
                invalid.append({"id": prefix + name, "source_error": str(e)})
                continue
            add(prefix + name, g)
        for g in supplement(version):
            onnx.checker.check_model(g)
            kind = g.graph.node[0].op_type
            if kind == "MeanVarianceNormalization":
                # ONNX 1.23.2 forgets the default on a Constant inside this
                # schema function. Check the explicitly equivalent source too.
                explicit = onnx.ModelProto()
                explicit.CopyFrom(g)
                axes = defs.get_schema(kind, version).attributes["axes"].default_value
                if list(axes.ints) != [0, 2, 3]:
                    raise ValueError("changed default axes")
                explicit.graph.node[0].attribute.append(axes)
                onnx.checker.check_model(explicit, full_check=True)
                add(prefix + "supplement/explicit/" + kind, explicit)
            else:
                onnx.checker.check_model(g, full_check=True)
            add(prefix + "supplement/" + kind, g)
        inventory[version] = declaration_set(version)
    return eligible, invalid, inventory


# Only the registered application records carry these properties. Graph-index
# entries are names, so cannot be counted as additional imported operators.
APPLICATION = re.compile(r'\bdomain = "([^"]*)", input_names = .*?, kind = "(\w+)", opset = (\d+) : i64,'
                         r' output_names = .*?, since = (\d+) : i64}>')

LEGACY_UPGRADE_FORMS = (
    ("Slice", 1, 10, 10, (("starts", "ints"), ("ends", "ints"), ("axes", "ints"))),
    ("Pad", 1, 2, 11, (("paddings", "ints"), ("value", "fill"))),
    ("Pad", 2, 11, 11, (("pads", "ints"), ("value", "fill"))),
    ("Upsample", 7, 9, 9, (("scales", "floats"),)),
    ("Reshape", 1, 5, 5, (("shape", "ints"),)),
    ("Concat", 1, 4, 4, ()),
    ("PRelu", 1, 7, 7, ()),
)


def _match_legacy_form(op_type, domain, opset):
    if domain:
        return None
    for op, first, before, target, operands in LEGACY_UPGRADE_FORMS:
        if op_type == op and first <= opset < before:
            return target, operands
    return None


def _collect_user_names(graph, out=None):
    if out is None:
        out = set()
    for seq in (graph.input, graph.output, graph.value_info, graph.initializer):
        for v in seq:
            if v.name:
                out.add(v.name)
    for t in graph.sparse_initializer:
        if t.values.name:
            out.add(t.values.name)
    for node in graph.node:
        for s in (*node.input, *node.output):
            if s:
                out.add(s)
        for attr in node.attribute:
            if attr.HasField("g"):
                _collect_user_names(attr.g, out)
            for g in attr.graphs:
                _collect_user_names(g, out)
    return out


def _expected_lifted_spec(node, opset, ranks, types):
    form = _match_legacy_form(node.op_type, node.domain, opset)
    if form is None:
        return None
    target_opset, operands = form
    attr_names = {a.name for a in node.attribute}
    slot = len(node.input)
    lifted = []
    for attr_name, kind in operands:
        if kind == "fill" or attr_name in attr_names:
            lifted.append((slot, "lifted_attr", attr_name))
        slot += 1
    if node.op_type == "PRelu" and len(node.input) >= 2:
        data_rank = ranks.get(node.input[0])
        slope_rank = ranks.get(node.input[1])
        if slope_rank == 1 and data_rank is not None and data_rank > 2:
            lifted.append((1, "inserted_op", ""))
    expected_helpers = {}
    attr_map = {a.name: a for a in node.attribute}
    for h_slot, h_kind, h_attr in lifted:
        if h_kind == "lifted_attr":
            if h_attr == "value":
                code = types.get(node.input[0]) if node.input else None
                val = float(attr_map["value"].f) if "value" in attr_map else 0.0
                expected_helpers[h_slot] = {"kind": "lifted_attr", "attr": h_attr, "data_type": code, "dims": [], "fill": val}
            elif h_attr == "scales":
                vals = list(attr_map["scales"].floats)
                expected_helpers[h_slot] = {"kind": "lifted_attr", "attr": h_attr, "data_type": T.FLOAT, "dims": [len(vals)], "floats": vals}
            else:
                vals = list(attr_map[h_attr].ints)
                expected_helpers[h_slot] = {"kind": "lifted_attr", "attr": h_attr, "data_type": T.INT64, "dims": [len(vals)], "ints": vals}
        elif h_kind == "inserted_op":
            d_rank = ranks.get(node.input[0])
            expected_helpers[h_slot] = {"kind": "inserted_op", "attr": "", "axes": list(range(1, d_rank - 1)), "input_name": node.input[1]}
    return {
        "source_domain": node.domain,
        "source_op": node.op_type,
        "source_opset": opset,
        "source_since": defs.get_schema(node.op_type, opset, node.domain).since_version,
        "target_opset": target_opset,
        "target_since": defs.get_schema(node.op_type, target_opset, node.domain).since_version,
        "source_inputs": list(node.input),
        "source_outputs": list(node.output),
        "lifted_spec": lifted,
        "expected_helpers": expected_helpers,
        "slope_elem": types.get(node.input[1]) if node.op_type == "PRelu" and len(node.input) >= 2 else None,
        "data_rank": ranks.get(node.input[0]) if node.op_type == "PRelu" and node.input else None,
        "input0_elem": types.get(node.input[0]) if node.input else None,
    }


def _collect_type_info(graph, ranks, types):
    for v in (*graph.input, *graph.value_info, *graph.output):
        if v.type.HasField("tensor_type"):
            tt = v.type.tensor_type
            if tt.elem_type:
                types[v.name] = tt.elem_type
            if tt.HasField("shape"):
                ranks[v.name] = len(tt.shape.dim)
    for t in graph.initializer:
        types[t.name] = t.data_type
        ranks[t.name] = len(t.dims)


def expected_legacy_plan(model):
    """Derive expected legacy-upgrade lineage strictly from original ONNX bytes."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:
        inferred = model
    versions = {op.domain: op.version for op in model.opset_import}
    if model.ir_version < 3:
        versions.setdefault("", 1)
    nodes = []
    ports_seq = []

    def visit(graph, outer_ranks, outer_types):
        ranks, types = dict(outer_ranks), dict(outer_types)
        _collect_type_info(graph, ranks, types)
        for node in graph.node:
            opset = versions[node.domain]
            schema = defs.get_schema(node.op_type, opset, node.domain)
            bodies = sorted((a.name, a.g) for a in node.attribute if a.HasField("g"))
            nodes.append(((node.domain, node.op_type, opset, schema.since_version),
                          _expected_lifted_spec(node, opset, ranks, types)))
            ports_seq.append(("call", list(node.input), list(node.output), [k for k, _ in bodies]))
            for _, body in bodies:
                visit(body, ranks, types)
                ports_seq.append(("yield", [o.name for o in body.output]))

    visit(inferred.graph, {}, {})
    return nodes, ports_seq, _collect_user_names(model.graph)


def _extract_braced(text, start):
    depth = 0
    in_str = False
    i = start
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1], i + 1
        i += 1
    return None, start


def _parse_origin_dict(raw):
    """Parse MLIR DictionaryAttr emitted for tsp_source.origin."""
    inner = raw[1:-1].strip()
    out = {}
    i = 0
    while i < len(inner):
        while i < len(inner) and inner[i] in " ,\t\n":
            i += 1
        if i >= len(inner):
            break
        m = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*", inner[i:])
        if not m:
            raise ValueError(f"bad origin key near {inner[i:i+32]!r}")
        key = m.group(1)
        i += m.end()
        if inner[i] == '"':
            j = i + 1
            while j < len(inner):
                if inner[j] == "\\":
                    j += 2
                    continue
                if inner[j] == '"':
                    break
                j += 1
            out[key] = strings(f"[{inner[i:j+1]}]")[0]
            i = j + 1
        elif inner.startswith("array<i64:", i):
            end = inner.index(">", i)
            vals = inner[i + 10:end].strip()
            out[key] = [int(x.strip()) for x in vals.split(",") if x.strip()] if vals else []
            i = end + 1
        elif inner[i] == "[":
            depth = 0
            in_str = False
            j = i
            while j < len(inner):
                ch = inner[j]
                if in_str:
                    if ch == "\\":
                        j += 2
                        continue
                    if ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            out[key] = strings(inner[i:j + 1])
            i = j + 1
        else:
            m_int = re.match(r"(-?\d+)\s*:\s*i64", inner[i:])
            if not m_int:
                raise ValueError(f"bad origin value for {key} near {inner[i:i+32]!r}")
            out[key] = int(m_int.group(1))
            i += m_int.end()
    return out


def _mlir_str_bytes(escaped):
    def unescape(m):
        val = m[1]
        if len(val) == 2:
            return bytes([int(val, 16)])
        return {b"n": b"\n", b"t": b"\t", b"r": b"\r"}.get(val, val)
    return re.sub(rb"\\([0-9a-fA-F]{2}|.)", unescape, escaped.encode("latin1"))


def _parse_ssa_list(raw):
    raw = raw.strip()
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _verify_literal_proto(value_raw, expected):
    if value_raw is None:
        return "missing literal value protobuf"
    tp = onnx.TensorProto()
    try:
        tp.ParseFromString(value_raw)
    except Exception as e:
        return f"invalid literal TensorProto: {e}"
    if tp.data_type != expected["data_type"]:
        return f"literal data_type mismatch: {tp.data_type} vs {expected['data_type']}"
    if list(tp.dims) != expected["dims"]:
        return f"literal dims mismatch: {list(tp.dims)} vs {expected['dims']}"
    if "ints" in expected:
        if list(tp.int64_data) != expected["ints"]:
            return f"literal int64_data mismatch: {list(tp.int64_data)} vs {expected['ints']}"
    elif "floats" in expected:
        if list(tp.float_data) != [float(x) for x in expected["floats"]]:
            return f"literal float_data mismatch: {list(tp.float_data)} vs {expected['floats']}"
    elif "fill" in expected:
        dt = expected["data_type"]
        want = expected["fill"]
        if dt == T.DOUBLE:
            got = list(tp.double_data)
            if len(got) != 1 or got[0] != want:
                return f"literal double fill mismatch: {got} vs {[want]}"
        elif dt == T.FLOAT:
            got = list(tp.float_data)
            import struct
            wf = struct.unpack("<f", struct.pack("<f", want))[0]
            if len(got) != 1 or got[0] != wf:
                return f"literal float fill mismatch: {got} vs {[wf]}"
        elif dt == T.FLOAT16:
            import numpy as _np
            got = list(tp.int32_data)
            wf = int(_np.float16(want).view(_np.uint16))
            if len(got) != 1 or got[0] != wf:
                return f"literal f16 fill mismatch: {got} vs {[wf]}"
    return None


def _verify_unsqueeze_axes(attrs_raw, expected_axes):
    m = re.search(r'\baxes = "((?:[^"\\]|\\.)*)"', attrs_raw or "")
    if not m:
        return "missing axes attribute on inserted Unsqueeze"
    ap = onnx.AttributeProto()
    try:
        ap.ParseFromString(_mlir_str_bytes(m.group(1)))
    except Exception as e:
        return f"invalid Unsqueeze axes AttributeProto: {e}"
    if ap.name != "axes" or list(ap.ints) != expected_axes:
        return f"inserted Unsqueeze axes mismatch: {list(ap.ints)} vs {expected_axes}"
    return None


def parse_ir0_origins(text):
    """Extract ordered IR-0 literal/onnx/yield records with actual SSA operands, results, attrs, and origins."""
    literals = []
    onnx_ops = []
    all_ssa_uses = []
    for line in text.splitlines():
        origin = None
        if "tsp_source.origin = {" in line:
            pos = line.index("tsp_source.origin = {") + len("tsp_source.origin = ")
            raw, _ = _extract_braced(line, pos)
            if raw is None:
                return None, None, None, ["unterminated tsp_source.origin"]
            try:
                origin = _parse_origin_dict(raw)
            except ValueError as e:
                return None, None, None, [str(e)]
        if '"tsp_source.literal"(' in line:
            m_res = re.match(r'\s*(%[^=\s]+)\s*=\s*"tsp_source\.literal"\(', line)
            ssa_res = m_res.group(1) if m_res else None
            m_name = re.search(r'\bidentifier = (' + NAME + r')', line)
            lit_name = strings(f"[{m_name.group(1)}]")[0] if m_name else None
            m_val = re.search(r'\bvalue = "((?:[^"\\]|\\.)*)"', line)
            val_bytes = _mlir_str_bytes(m_val.group(1)) if m_val else None
            literals.append((lit_name, origin, ssa_res, val_bytes))
        elif '"tsp_source.onnx"(' in line:
            m_res = re.match(r'\s*([^=\n]+?)\s*=\s*"tsp_source\.onnx"\(([^)]*)\)', line)
            if m_res:
                ssa_outs = _parse_ssa_list(m_res.group(1))
                ssa_ins = _parse_ssa_list(m_res.group(2))
            else:
                m_op = re.search(r'"tsp_source\.onnx"\(([^)]*)\)', line)
                ssa_outs, ssa_ins = [], (_parse_ssa_list(m_op.group(1)) if m_op else [])
            all_ssa_uses.extend(ssa_ins)
            m_app = APPLICATION.search(line)
            app = (m_app.group(1), m_app.group(2), int(m_app.group(3)), int(m_app.group(4))) if m_app else None
            port = ("call", *[strings(values) for _, values in NAMES.findall(line)])
            attrs_raw = ""
            if "attrs = {" in line:
                apos = line.index("attrs = {") + len("attrs = ")
                extracted, _ = _extract_braced(line, apos)
                if extracted is not None:
                    attrs_raw = extracted
            onnx_ops.append((app, port, origin, ssa_ins, ssa_outs, attrs_raw))
        elif '"tsp_source.yield"(' in line:
            m_op = re.search(r'"tsp_source\.yield"\(([^)]*)\)', line)
            if m_op:
                all_ssa_uses.extend(_parse_ssa_list(m_op.group(1)))
            port = ("yield", *[strings(values) for _, values in NAMES.findall(line)])
            onnx_ops.append((None, port, None, [], [], ""))
        elif '"func.return"(' in line or 'func.return ' in line:
            m_ret = re.search(r'func\.return\s+([^:]+):', line)
            if m_ret:
                all_ssa_uses.extend(_parse_ssa_list(m_ret.group(1)))
    return literals, onnx_ops, Counter(all_ssa_uses), []


def verify_ir0_lineage(blob, text):
    """Verify closed bijective lineage between original ONNX bytes and actual IR-0 fields (never trusts origin alone).

    Returns (reconciled_nodes, reconciled_ports, upgrade_map, errors).
    """
    model_proto = onnx.load_model_from_string(blob)
    plan_nodes, plan_ports, user_names = expected_legacy_plan(model_proto)
    literals, ops, use_counts, parse_errs = parse_ir0_origins(text)
    if parse_errs:
        return [], [], {}, parse_errs
    errors = []
    helper_map = {}
    name_to_ssa = {}
    for lit_name, origin, ssa_res, val_bytes in literals:
        if lit_name and ssa_res:
            name_to_ssa[lit_name] = ssa_res
        if origin is None:
            continue
        if origin.get("kind") != "lifted_attr":
            errors.append(f"unexpected literal origin kind: {origin.get('kind')}")
            continue
        if lit_name in user_names:
            errors.append(f"name collision: lifted literal {lit_name!r} collides with user name")
        key = (origin.get("parent_path"), origin.get("slot"), "lifted_attr", origin.get("attr"))
        if key in helper_map:
            errors.append(f"duplicate lifted_attr helper {key}")
        helper_map[key] = ("literal", lit_name, origin, ssa_res, val_bytes)

    reconciled_nodes = []
    reconciled_ports = []
    matched_helpers = set()
    upgrade_map = {}
    src_node_idx = 0

    for app, port, origin, ssa_ins, ssa_outs, attrs_raw in ops:
        if port[0] == "yield":
            reconciled_ports.append(port)
            continue
        if origin is not None and origin.get("kind") == "inserted_op":
            outs = port[2]
            if len(outs) != 1 or len(ssa_outs) != 1:
                errors.append(f"inserted_op must have 1 output, got {outs}/{ssa_outs}")
                continue
            h_name = outs[0]
            if h_name in user_names:
                errors.append(f"name collision: inserted op {h_name!r} collides with user name")
            key = (origin.get("parent_path"), origin.get("slot"), "inserted_op", origin.get("attr", ""))
            if key in helper_map:
                errors.append(f"duplicate inserted_op helper {key}")
            helper_map[key] = ("onnx", h_name, origin, ssa_outs[0], app, port, ssa_ins, attrs_raw)
            name_to_ssa[h_name] = ssa_outs[0]
            continue
        if src_node_idx >= len(plan_nodes):
            errors.append("extra IR-0 op beyond source plan")
            reconciled_nodes.append(app)
            reconciled_ports.append(port)
            src_node_idx += 1
            continue
        expected_app, spec = plan_nodes[src_node_idx]
        if spec is None:
            if origin is not None:
                errors.append(f"unexpected tsp_source.origin on non-upgraded node {app}")
            for nm, sv in zip((x for x in port[2] if x), ssa_outs):
                name_to_ssa[nm] = sv
            reconciled_nodes.append(app)
            reconciled_ports.append(port)
        else:
            if origin is None or origin.get("kind") != "legacy_upgrade":
                errors.append(f"missing legacy_upgrade origin on node {src_node_idx}: {expected_app}")
                reconciled_nodes.append(app)
                reconciled_ports.append(port)
                src_node_idx += 1
                continue
            # 1. Check origin metadata against independent source plan
            for field in ("source_domain", "source_op", "source_opset", "source_since",
                          "target_opset", "source_inputs", "source_outputs"):
                if origin.get(field) != spec[field]:
                    errors.append(f"node {src_node_idx} {field}: expected {spec[field]!r}, got {origin.get(field)!r}")
            # 2. Check ACTUAL upgraded op tuple (including target schema since_version!)
            want_app = (spec["source_domain"], spec["source_op"], spec["target_opset"], spec["target_since"])
            if app != want_app:
                errors.append(f"node {src_node_idx} actual upgraded app mismatch: {app} vs {want_app}")
            # 3. Check ACTUAL output_names verbatim (never trust origin alone!)
            actual_ins, actual_outs = list(port[1]), list(port[2])
            if actual_outs != spec["source_outputs"]:
                errors.append(f"node {src_node_idx} actual output_names mismatch: {actual_outs} vs {spec['source_outputs']}")
            l_names = origin.get("lifted_names", [])
            l_kinds = origin.get("lifted_kinds", [])
            l_attrs = origin.get("lifted_attrs", [])
            l_slots = origin.get("lifted_slots", [])
            if not (len(l_names) == len(l_kinds) == len(l_attrs) == len(l_slots)):
                errors.append(f"node {src_node_idx} mismatched lifted origin array lengths")
            if list(zip(l_slots, l_kinds, l_attrs)) != spec["lifted_spec"]:
                errors.append(f"node {src_node_idx} lifted_spec mismatch: {list(zip(l_slots, l_kinds, l_attrs))} vs {spec['lifted_spec']}")
            # 4. Build exact expected actual input slot map (verifying non-lifted names AND blank/tail positions!)
            helper_by_slot = {s: (nm, kd, at) for nm, kd, at, s in zip(l_names, l_kinds, l_attrs, l_slots)}
            form = _match_legacy_form(spec["source_op"], spec["source_domain"], spec["source_opset"])
            expected_len = len(spec["source_inputs"]) + (len(form[1]) if form else 0)
            if len(actual_ins) != expected_len:
                errors.append(f"node {src_node_idx} actual input arity mismatch: {len(actual_ins)} vs {expected_len}")
            for slot_i in range(min(len(actual_ins), expected_len)):
                if slot_i in helper_by_slot:
                    if actual_ins[slot_i] != helper_by_slot[slot_i][0]:
                        errors.append(f"node {src_node_idx} slot {slot_i} lifted input mismatch: {actual_ins[slot_i]!r} vs {helper_by_slot[slot_i][0]!r}")
                elif slot_i < len(spec["source_inputs"]):
                    if actual_ins[slot_i] != spec["source_inputs"][slot_i]:
                        errors.append(f"node {src_node_idx} non-lifted input[{slot_i}] mismatch: {actual_ins[slot_i]!r} vs {spec['source_inputs'][slot_i]!r}")
                else:
                    if actual_ins[slot_i] != "":
                        errors.append(f"node {src_node_idx} optional absent slot[{slot_i}] not blank: {actual_ins[slot_i]!r}")
            # 5. Map slot -> compacted SSA operand index (skipping "" entries)
            slot_to_ssa = {}
            ssa_cursor = 0
            for slot_i, nm in enumerate(actual_ins):
                if nm:
                    if ssa_cursor < len(ssa_ins):
                        slot_to_ssa[slot_i] = ssa_ins[ssa_cursor]
                    ssa_cursor += 1
            if ssa_cursor != len(ssa_ins):
                errors.append(f"node {src_node_idx} SSA operand count mismatch: {len(ssa_ins)} vs {ssa_cursor}")
            # 6. Verify every helper op's ACTUAL protobuf bytes / attrs / SSA ref / single-use!
            p_path = origin.get("source_path")
            helper_entries = []
            for h_name, h_kind, h_attr, h_slot in zip(l_names, l_kinds, l_attrs, l_slots):
                if h_name in user_names:
                    errors.append(f"name collision: lifted_name {h_name!r} collides with user name")
                key = (p_path, h_slot, h_kind, h_attr)
                if key not in helper_map:
                    errors.append(f"missing helper op for {key}")
                    continue
                rec = helper_map[key]
                if rec[1] != h_name:
                    errors.append(f"helper name mismatch for {key}: {rec[1]!r} vs {h_name!r}")
                h_orig, h_ssa = rec[2], rec[3]
                if h_orig.get("source_op") != spec["source_op"] or h_orig.get("source_opset") != spec["source_opset"]:
                    errors.append(f"helper source mismatch for {key}")
                # Verify parent node actually binds helper's SSA result at exact slot AND helper is used exactly once!
                if slot_to_ssa.get(h_slot) != h_ssa:
                    errors.append(f"node {src_node_idx} slot {h_slot} SSA mismatch: {slot_to_ssa.get(h_slot)!r} vs {h_ssa!r}")
                if use_counts.get(h_ssa, 0) != 1:
                    errors.append(f"helper {h_name!r} ({h_ssa}) used {use_counts.get(h_ssa, 0)} times (expected exactly 1)")
                exp_h = spec["expected_helpers"].get(h_slot)
                if h_kind == "lifted_attr":
                    if rec[0] != "literal":
                        errors.append(f"lifted_attr helper must be literal for {key}")
                    elif exp_h:
                        pb_err = _verify_literal_proto(rec[4], exp_h)
                        if pb_err:
                            errors.append(f"node {src_node_idx} slot {h_slot} {pb_err}")
                elif h_kind == "inserted_op":
                    if rec[0] != "onnx" or rec[4] is None or rec[4][1] != "Unsqueeze":
                        errors.append(f"inserted_op must be Unsqueeze onnx op for {key}")
                    else:
                        if rec[4][2] != spec["source_opset"] or rec[4][3] != 1:
                            errors.append(f"inserted_op Unsqueeze version mismatch: {rec[4]} vs opset={spec['source_opset']} since=1")
                        if rec[5][1] != [spec["source_inputs"][h_slot]]:
                            errors.append(f"inserted_op operand mismatch for {key}: {rec[5][1]} vs {[spec['source_inputs'][h_slot]]}")
                        if exp_h:
                            ax_err = _verify_unsqueeze_axes(rec[7], exp_h["axes"])
                            if ax_err:
                                errors.append(f"node {src_node_idx} {ax_err}")
                matched_helpers.add(key)
                helper_entries.append((h_slot, h_kind, h_attr, h_name))
            for nm, sv in zip((x for x in actual_outs if x), ssa_outs):
                name_to_ssa[nm] = sv
            # Return verified actual non-lifted ports (not blind origin labels; for inserted_op use its verified actual input)
            reconciled_ins = []
            for i in range(min(len(actual_ins), len(spec["source_inputs"]))):
                if i in helper_by_slot and helper_by_slot[i][1] == "inserted_op":
                    h_key = (p_path, i, "inserted_op", helper_by_slot[i][2])
                    if h_key in helper_map and helper_map[h_key][0] == "onnx" and len(helper_map[h_key][5][1]) == 1:
                        reconciled_ins.append(helper_map[h_key][5][1][0])
                    else:
                        reconciled_ins.append(actual_ins[i])
                else:
                    reconciled_ins.append(actual_ins[i])
            reconciled_nodes.append((spec["source_domain"], spec["source_op"], spec["source_opset"], spec["source_since"]))
            reconciled_ports.append(("call", reconciled_ins, actual_outs, port[3]))
            upgrade_map[src_node_idx] = {"origin": origin, "helpers": helper_entries}
        src_node_idx += 1

    orphans = set(helper_map.keys()) - matched_helpers
    if orphans:
        errors.append(f"orphan helper origins: {sorted(orphans)[:4]}")
    if src_node_idx != len(plan_nodes):
        errors.append(f"source node count mismatch: matched {src_node_idx} vs {len(plan_nodes)}")
    return reconciled_nodes, reconciled_ports, upgrade_map, errors


# The text format has attributes on the parent before each named graph body.
# Recover just the ordered source names and yield boundaries independently of
# SSA numbering. Reject changes to arm assignment even for equal-typed arms.
def ports(graph):
    for node in graph.node:
        bodies = sorted((a.name, a.g) for a in node.attribute if a.HasField("g"))
        yield ("call", list(node.input), list(node.output), [key for key, _ in bodies])
        for _, body in bodies:
            yield from ports(body)
            yield ("yield", [o.name for o in body.output])


NAME = r'"(?:[^"\\]|\\(?:[0-9a-fA-F]{2}|.))*"'
NAMES = re.compile(r'\b(input_names|output_names|region_names) = (\[(?:' + NAME + r'(?:, ' + NAME + r')*)?\])')


def strings(array):
    def unescape(m):
        value = m[1]
        return bytes([int(value, 16)]) if len(value) == 2 else {b'n': b'\n', b't': b'\t'}.get(value, value)
    return [re.sub(rb'\\([0-9a-fA-F]{2}|.)', unescape, s[1:-1].encode()).decode()
            for s in re.findall(NAME, array)]


def observed_ports(text):
    for line in text.splitlines():
        if '"tsp_source.yield"(' in line:
            yield ("yield", *[strings(values) for _, values in NAMES.findall(line)])
        elif '"tsp_source.onnx"(' in line:
            yield ("call", *[strings(values) for _, values in NAMES.findall(line)])


def observe(driver, item):
    name, (blob, expected) = item
    row = {"id": name, "source": fingerprint(blob), "expected": expected}
    p = subprocess.run([driver, "--format=onnx", "-"], input=blob, capture_output=True)
    if p.returncode:
        row.update(status="rejected", code=p.returncode, diagnostic=p.stderr.decode(errors="replace")[:2048])
    else:
        text = p.stdout.decode()
        got, actual_ports, _, lineage_errors = verify_ir0_lineage(blob, text)
        row.update(status="accepted", observed=got, ir=fingerprint(p.stdout))
        expected_ports = list(ports(onnx.load_model_from_string(blob).graph))
        row.update(expected_ports=fingerprint(json.dumps(expected_ports).encode()),
                   observed_ports=fingerprint(json.dumps(actual_ports).encode()))
        if lineage_errors:
            row["lineage_errors"] = lineage_errors[:6]
        if (lineage_errors or got != expected or actual_ports != expected_ports
                or row["source"] not in text or "tsp.signature" not in text):
            row["status"] = "unreconciled"
    return row


def reconcile(rows, eligible, inventory):
    problems = []
    ids = Counter(row["id"] for row in rows)
    expected = Counter(eligible.keys())
    for label, delta in [("missing", expected - ids), ("extra", ids - expected)]:
        problems.extend((label, name) for name in delta.elements())
    for version, declarations in inventory.items():
        seen = {n for row in rows if row["id"].startswith(f"opset{version}/")
                for d, n, _, _ in row["expected"] if not d}
        problems.extend(("no source case", f"{version}/{n}") for n, state in declarations.items()
                        if state == "active" and n not in seen)
    problems.extend((r["status"], r["id"]) for r in rows if r["status"] != "accepted")
    return problems


def verify_lineage_negative_controls(driver, eligible, rows):
    """Run all 12 durable collision and lineage negative controls on authentic IR-0 dumps."""
    def _assert_rejected(label, blob, orig_txt, mut_txt):
        if mut_txt == orig_txt:
            raise AssertionError(f"negative control {label} did not mutate IR")
        _, _, _, errs = verify_ir0_lineage(blob, mut_txt)
        if not errs:
            raise AssertionError(f"negative control {label} survived")
        return errs[0]

    verdicts = {}
    legacy_id = next((r["id"] for r in rows if "test_operator_index/model.onnx" in r["id"]), None)
    if legacy_id is None:
        raise AssertionError("missing test_operator_index/model.onnx for lineage negative controls")
    l_blob = eligible[legacy_id][0]
    l_txt = subprocess.check_output([driver, "--format=onnx", "-"], input=l_blob).decode()

    # 1. Missing legacy_upgrade origin proof must fail
    verdicts["1_broken_kind"] = _assert_rejected(
        "1_broken_kind", l_blob, l_txt, l_txt.replace("legacy_upgrade", "broken_kind", 1))
    # 2. Wrong lifted slot must fail
    verdicts["2_wrong_slot"] = _assert_rejected(
        "2_wrong_slot", l_blob, l_txt,
        re.sub(r"slot = (\d+) : i64", lambda m: f"slot = {int(m.group(1)) + 1} : i64", l_txt, count=1))
    # 3. Swapped/mutated source_inputs inside tsp_source.origin (not module tsp.graph) must fail
    verdicts["3_origin_source_inputs"] = _assert_rejected(
        "3_origin_source_inputs", l_blob, l_txt,
        re.sub(r'(tsp_source\.origin = \{[^}]*source_inputs = \[)', r'\1"__wrong__", ', l_txt, count=1))
    # 4. Extra orphan lifted_attr literal must fail
    orphan_lit = (
        '    %orphan = "tsp_source.literal"() <{identifier = "orphan/0", sparse = false, value = ""}>'
        ' {tsp_source.origin = {attr = "axes", kind = "lifted_attr", parent_path = "orphan",'
        ' slot = 0 : i64, source_op = "Slice", source_opset = 6 : i64,'
        ' target_op = "Slice", target_opset = 10 : i64}} : () -> tensor<0xi64>\n'
    )
    verdicts["4_orphan_literal"] = _assert_rejected("4_orphan_literal", l_blob, l_txt, orphan_lit + l_txt)
    # 5. Name collision: lifted_name matching a user input must fail
    user_names = _collect_user_names(onnx.load_model_from_string(l_blob).graph)
    if not user_names:
        raise AssertionError("expected user names for name collision negative control")
    clash = sorted(user_names)[0]
    m_ln = re.search(r'lifted_names = \[(' + NAME + r')', l_txt)
    if not m_ln:
        raise AssertionError("missing lifted_names for name collision negative control")
    lifted_first = strings(f"[{m_ln.group(1)}]")[0]
    verdicts["5_c02_collision"] = _assert_rejected(
        "5_c02_collision", l_blob, l_txt, l_txt.replace(lifted_first, clash))
    # 6-10 & 12. Actual-field-only negative controls leaving tsp_source.origin unchanged (lineage4):
    # 6. Non-lifted input_names edit
    m_ni = re.search(r'(input_names = \[)("[^"]*")', l_txt)
    if not m_ni:
        raise AssertionError("missing input_names for negative control 6")
    verdicts["6_actual_input_names"] = _assert_rejected(
        "6_actual_input_names", l_blob, l_txt,
        l_txt[:m_ni.start(2)] + '"__tampered_in__"' + l_txt[m_ni.end(2):])
    # 7. output_names edit
    m_no = re.search(r'(output_names = \[)("[^"]*")', l_txt)
    if not m_no:
        raise AssertionError("missing output_names for negative control 7")
    verdicts["7_actual_output_names"] = _assert_rejected(
        "7_actual_output_names", l_blob, l_txt,
        l_txt[:m_no.start(2)] + '"__tampered_out__"' + l_txt[m_no.end(2):])
    # 8. Actual SSA operand swap on upgraded tsp_source.onnx
    def _swap_ssa(m):
        args_list = [x.strip() for x in m.group(2).split(",") if x.strip()]
        if len(args_list) < 2:
            return m.group(0)
        args_list[0], args_list[1] = args_list[1], args_list[0]
        return m.group(1) + ", ".join(args_list) + m.group(3)
    verdicts["8_actual_ssa_swap"] = _assert_rejected(
        "8_actual_ssa_swap", l_blob, l_txt,
        re.sub(r'("tsp_source\.onnx"\()([^)]*)(\)[^\n]*kind = "legacy_upgrade")', _swap_ssa, l_txt, count=1))
    # 9. LiteralOp corrupt serialized protobuf value bytes tamper with intact origin
    m_lv = re.search(r'("tsp_source\.literal"\(\)[^\n]*value = ")((?:[^"\\]|\\.)*)("[^\n]*kind = "lifted_attr")', l_txt)
    if not m_lv:
        raise AssertionError("missing lifted_attr literal value for negative control 9")
    verdicts["9_actual_literal_pb_corrupt"] = _assert_rejected(
        "9_actual_literal_pb_corrupt", l_blob, l_txt,
        l_txt[:m_lv.start(2)] + m_lv.group(2) + r"\00" + l_txt[m_lv.end(2):])
    # 10. Duplicate helper SSA reference (use_count == 2) with intact origin
    m_hl = re.search(r'(%[^=\s]+)\s*=\s*"tsp_source\.literal"\(\)[^\n]*kind = "lifted_attr"', l_txt)
    if not m_hl:
        raise AssertionError("missing lifted_attr literal SSA for negative control 10")
    h_ssa = m_hl.group(1)
    dup_line = (
        f'    %dup_sink = "tsp_source.onnx"({h_ssa}) '
        '<{{domain = "", input_names = ["d"], kind = "Identity", opset = 10 : i64, output_names = ["d_out"], since = 1 : i64}}> '
        ': (tensor<1xi64>) -> tensor<1xi64>\n'
    ).replace("{{", "{").replace("}}", "}")
    verdicts["10_actual_helper_use_twice"] = _assert_rejected(
        "10_actual_helper_use_twice", l_blob, l_txt, l_txt + dup_line)
    # 11. Inserted Unsqueeze axes attribute tamper with intact origin (legacy PRelu opset < 7)
    prelu_id = next((r["id"] for r in rows
                     if r["id"].startswith("original/") and "prelu" in r["id"].lower()
                     and any(sp is not None and sp.get("expected_helpers")
                             for _, sp in expected_legacy_plan(onnx.load_model_from_string(eligible[r["id"]][0]))[0])),
                    None)
    if prelu_id is None:
        raise AssertionError("missing PRelu legacy model for negative control 11")
    p_blob = eligible[prelu_id][0]
    p_txt = subprocess.check_output([driver, "--format=onnx", "-"], input=p_blob).decode()
    m_ax = re.search(r'(\baxes = ")((?:[^"\\]|\\.)*)("[^\n]*kind = "Unsqueeze")', p_txt)
    if not m_ax:
        raise AssertionError("missing Unsqueeze axes attribute for negative control 11")
    verdicts["11_actual_unsqueeze_axes"] = _assert_rejected(
        "11_actual_unsqueeze_axes", p_blob, p_txt,
        p_txt[:m_ax.start(2)] + r"\0a\04axes\28\02\38\07" + p_txt[m_ax.end(2):])
    # 12. Valid TensorProto replacement: SAME name, dims, data_type, and ALL origin fields unchanged; ONLY value differs!
    orig_tp = onnx.TensorProto()
    orig_tp.ParseFromString(_mlir_str_bytes(m_lv.group(2)))
    if not orig_tp.int64_data:
        raise AssertionError("expected non-empty int64_data for valid TensorProto value tamper")
    alt_tp = onnx.TensorProto()
    alt_tp.CopyFrom(orig_tp)
    alt_tp.int64_data[0] = alt_tp.int64_data[0] + 1
    assert alt_tp.name == orig_tp.name and list(alt_tp.dims) == list(orig_tp.dims) and alt_tp.data_type == orig_tp.data_type
    alt_escaped = "".join(f"\\{b:02X}" for b in alt_tp.SerializeToString())
    verdicts["12_actual_literal_pb_valid_diff_value"] = _assert_rejected(
        "12_actual_literal_pb_valid_diff_value", l_blob, l_txt,
        l_txt[:m_lv.start(2)] + alt_escaped + l_txt[m_lv.end(2):])
    return verdicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    eligible, invalid, inventory = population()
    with ThreadPoolExecutor(max_workers=available_jobs(args.jobs)) as workers:
        rows = list(workers.map(lambda item: observe(args.driver, item), eligible.items()))
    problems = reconcile(rows, eligible, inventory)
    args.report.write_text(json.dumps({"version": onnx.__version__, "original_ids": ORIGINAL_NAMES,
        "declarations": inventory, "invalid_projections": invalid, "rows": rows, "problems": problems},
        indent=2) + "\n")
    print(f"ONNX import {len(rows)} rows, {len(invalid)} invalid projections, {len(problems)} problems")
    if problems:
        for row in rows:
            if row["status"] != "accepted":
                print(row["id"], row.get("diagnostic", str(row.get("observed")))[:240])
        raise AssertionError(f"{len(problems)} ONNX source census failures including {problems[:5]}")
    # Reconcile against the independent source list again after suppressing a
    # row at both the candidate and test-generation boundaries.
    mutant = rows[1:]
    if ("missing", rows[0]["id"]) not in reconcile(mutant, eligible, inventory):
        raise AssertionError("missing observation survived")
    if ("extra", rows[0]["id"]) not in reconcile([*rows, rows[0]], eligible, inventory):
        raise AssertionError("duplicate observation survived")
    # Durable collision and lineage negative controls (12/12).
    verify_lineage_negative_controls(args.driver, eligible, rows)


if __name__ == "__main__":
    main()
