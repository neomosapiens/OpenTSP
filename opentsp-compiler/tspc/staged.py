"""Per-stage outlined compilation and execution helper for L0 StableHLO step programs.

Model-independent: extracts each `tsp_part.stage` from a partitioned L0 module via `tspc-opt --tspc-extract-stage`,
optionally deduplicates structurally identical stage templates, compiles each unique stage through
`tspc-opt --tspc-lower-general` and `tspc-sched --system`, and executes stages sequentially on `tile_interp` (L1) or
`tspc.runtime.Runtime` (multi-chip ISS) while forwarding inter-stage activations and preserving mutable pool state.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

from tspc import machine, runtime, step_args, tile_interp
from tspc import topology as fabric
from tspc.loader import _write_json_atomic


@dataclass
class CompiledStage:
    stage_id: int
    stage_io: dict
    l0_text: str
    template_id: int
    sym_remap: dict          # canonical_name -> original_name
    l1_text: str
    manifest: dict
    canon_arg_specs: list


@dataclass
class StagedProgram:
    stages: list = field(default_factory=list)
    arg_specs: list = field(default_factory=list)
    out_specs: list = field(default_factory=list)
    profile: str = "ref"
    work_dir: str = ""
    unique_compiles: int = 0
    total_stages: int = 0


def _mlir_type_shape_dt(ty):
    from mlir import ir
    rt = ir.RankedTensorType(ty)
    return [int(d) for d in rt.shape], str(rt.element_type)


def _parse_func_specs(module_text, func_name="main"):
    """Parse (arg_specs, out_specs, stage_io_or_None) from `@func_name` in an L0 MLIR module."""
    try:
        from mlir import ir
        from mlir.dialects import stablehlo
        with ir.Context() as ctx:
            stablehlo.register_dialect(ctx)
            ctx.allow_unregistered_dialects = True
            mod = ir.Module.parse(module_text)
            for op in mod.body.operations:
                if op.operation.name != "func.func":
                    continue
                if str(op.attributes["sym_name"]).strip('"') != func_name:
                    continue
                ft = ir.FunctionType(ir.TypeAttr(op.attributes["function_type"]).value)
                arg_attrs = ir.ArrayAttr(op.attributes["arg_attrs"]) if "arg_attrs" in op.attributes else None
                arg_specs = []
                for i, ty in enumerate(ft.inputs):
                    sh, dt = _mlir_type_shape_dt(ty)
                    name, role = f"arg_{i}", "runtime"
                    if arg_attrs is not None and i < len(arg_attrs):
                        d = ir.DictAttr(arg_attrs[i])
                        for key in ("opentsp.name", "porbeagle.name"):
                            if key in d:
                                name = str(ir.StringAttr(d[key]).value)
                                break
                        for key in ("opentsp.role", "porbeagle.role"):
                            if key in d:
                                role = str(ir.StringAttr(d[key]).value)
                                break
                    if role == "weight" and arg_attrs is not None:
                        metadata = ir.DictAttr(arg_attrs[i])
                        if "opentsp.dtype" in metadata:
                            storage = ir.StringAttr(metadata["opentsp.dtype"]).value
                            dt = "f8E4M3FN" if storage == "e4m3" else storage
                    arg_specs.append((name, sh, dt, role))
                out_specs = [_mlir_type_shape_dt(ty) for ty in ft.results]
                stage_io = None
                if "tsp_part.stage_io" in op.attributes:
                    sio = ir.DictAttr(op.attributes["tsp_part.stage_io"])
                    stage_io = {
                        "stage": int(ir.IntegerAttr(sio["stage"]).value),
                        "in_keys": [str(ir.StringAttr(x).value) for x in ir.ArrayAttr(sio["in_keys"])],
                        "out_keys": [str(ir.StringAttr(x).value) for x in ir.ArrayAttr(sio["out_keys"])],
                        "out_returns": [int(x) for x in ir.DenseI64ArrayAttr(sio["out_returns"])],
                    }
                return arg_specs, out_specs, stage_io
            raise ValueError(f"func @{func_name} not found")
    except ModuleNotFoundError as exc:
        if exc.name not in ("mlir", "mlir.ir", "mlir.dialects", "mlir.dialects.stablehlo"):
            raise
    return _parse_func_specs_regex(module_text, func_name)


_DYNAMIC_DIM = -(1 << 63)


def _split_tensor_type(tstr):
    tstr = tstr.strip()
    m = re.match(r'^tensor<(.+)>$', tstr)
    if not m:
        return [], tstr
    parts = m.group(1).split("x")
    dt = parts[-1]
    dims = [_DYNAMIC_DIM if d == "?" else int(d) for d in parts[:-1] if d]
    return dims, dt


def _split_top_level(text, sep=","):
    out, cur = [], []
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and in_str:
            cur.append(ch)
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
            continue
        if not in_str:
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == sep and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _extract_balanced_block(text, open_idx, open_ch="{", close_ch="}"):
    depth = 0
    in_str = False
    esc = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
    raise ValueError("unbalanced delimiters in MLIR text")


def _unescape_mlir_string(raw):
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            if nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            elif nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            elif nxt == "r":
                out.append("\r")
            else:
                out.append(ch)
                out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_attr_string(text, keys):
    for key in keys:
        m = re.search(rf'{re.escape(key)}\s*=\s*"((?:\\.|[^"\\])*)"', text)
        if m:
            return _unescape_mlir_string(m.group(1))
    return None


def _parse_string_array(text, key):
    m = re.search(rf'\b{re.escape(key)}\s*=\s*\[', text)
    if not m:
        return []
    ob = m.end() - 1
    cb = _extract_balanced_block(text, ob, "[", "]")
    return [_unescape_mlir_string(s) for s in re.findall(r'"((?:\\.|[^"\\])*)"', text[ob + 1:cb])]


def _parse_stage_io_dict(attr_block):
    sio_m = re.search(r'tsp_part\.stage_io\s*=\s*\{', attr_block)
    if not sio_m:
        return None
    sb = sio_m.end() - 1
    eb = _extract_balanced_block(attr_block, sb, "{", "}")
    body = attr_block[sb + 1:eb]
    st_m = re.search(r'\bstage\s*=\s*(\d+)', body)
    or_m = re.search(r'\bout_returns\s*=\s*array<i64(?::\s*([^>]*))?>', body)
    out_returns = [int(x.strip()) for x in or_m.group(1).split(",") if x.strip()] if (or_m and or_m.group(1)) else []
    return {
        "stage": int(st_m.group(1)) if st_m else 0,
        "in_keys": _parse_string_array(body, "in_keys"),
        "out_keys": _parse_string_array(body, "out_keys"),
        "out_returns": out_returns,
    }


def _parse_func_specs_regex_generic(module_text, func_name):
    for gm in re.finditer(r'"func\.func"\s*\(\s*\)\s*<\{', module_text):
        pb = gm.end() - 1
        pe = _extract_balanced_block(module_text, pb, "{", "}")
        props = module_text[pb + 1:pe]
        if _parse_attr_string(props, ("sym_name",)) != func_name:
            continue
        ft_m = re.search(r'\bfunction_type\s*=\s*\(', props)
        if not ft_m:
            raise ValueError(f"generic func @{func_name} missing function_type")
        lp = ft_m.end() - 1
        rp = _extract_balanced_block(props, lp, "(", ")")
        in_types = [t.strip() for t in _split_top_level(props[lp + 1:rp]) if t.strip()]
        arg_attr_dicts = []
        aa_m = re.search(r'\barg_attrs\s*=\s*\[', props)
        if aa_m:
            ab = aa_m.end() - 1
            ae = _extract_balanced_block(props, ab, "[", "]")
            arg_attr_dicts = _split_top_level(props[ab + 1:ae])
        arg_specs = []
        for idx, tstr in enumerate(in_types):
            sh, dt = _split_tensor_type(tstr)
            ad = arg_attr_dicts[idx] if idx < len(arg_attr_dicts) else ""
            name = _parse_attr_string(ad, ("opentsp.name", "porbeagle.name")) or f"arg_{idx}"
            role = _parse_attr_string(ad, ("opentsp.role", "porbeagle.role")) or "runtime"
            storage = _parse_attr_string(ad, ("opentsp.dtype",))
            if storage and role == "weight":
                dt = "f8E4M3FN" if storage == "e4m3" else storage
            arg_specs.append((name, sh, dt, role))
        rest = props[rp + 1:]
        out_specs = []
        arrow = rest.find("->")
        if arrow >= 0:
            pos = arrow + 2
            while pos < len(rest) and rest[pos].isspace():
                pos += 1
            if pos < len(rest) and rest[pos] == "(":
                orp = _extract_balanced_block(rest, pos, "(", ")")
                ret_str = rest[pos + 1:orp]
            else:
                tm = re.match(r'(tensor<[^>]+>)', rest[pos:])
                ret_str = tm.group(1) if tm else ""
            for entry in _split_top_level(ret_str):
                tm = re.search(r'(tensor<[^>]+>)', entry)
                if tm:
                    out_specs.append(_split_tensor_type(tm.group(1)))
        # Skip optional closing `>` and region list `({...})` to locate discardable attr dict.
        tail = module_text[pe + 1:]
        gt = tail.find(">")
        stage_io = None
        if gt >= 0:
            after = tail[gt + 1:].lstrip()
            if after.startswith("("):
                reg_end = _extract_balanced_block(after, 0, "(", ")")
                after = after[reg_end + 1:].lstrip()
            if after.startswith("{"):
                da_end = _extract_balanced_block(after, 0, "{", "}")
                stage_io = _parse_stage_io_dict(after[1:da_end])
        return arg_specs, out_specs, stage_io
    return None


def _find_top_level_token(text, token, stop_chars):
    in_str = False
    esc = False
    depth = 0
    for i in range(len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch in "([{<":
                if depth == 0 and ch in stop_chars:
                    return -1
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif depth == 0 and text.startswith(token, i):
                return i
    return -1


def _parse_func_specs_regex(module_text, func_name="main"):
    m = re.search(rf'func\.func\s+(?:public\s+|private\s+)?@{re.escape(func_name)}\s*\(', module_text)
    if not m:
        generic = _parse_func_specs_regex_generic(module_text, func_name)
        if generic is not None:
            return generic
        raise ValueError(f"func @{func_name} not found")
    lp = m.end() - 1
    rp = _extract_balanced_block(module_text, lp, "(", ")")
    args_str = module_text[lp + 1:rp]
    arg_specs = []
    for idx, entry in enumerate(_split_top_level(args_str)):
        tm = re.search(r':\s*(tensor<[^>]+>)', entry)
        sh, dt = _split_tensor_type(tm.group(1)) if tm else ([], "f32")
        name = _parse_attr_string(entry, ("opentsp.name", "porbeagle.name")) or f"arg_{idx}"
        role = _parse_attr_string(entry, ("opentsp.role", "porbeagle.role")) or "runtime"
        storage = _parse_attr_string(entry, ("opentsp.dtype",))
        if storage and role == "weight":
            dt = "f8E4M3FN" if storage == "e4m3" else storage
        arg_specs.append((name, sh, dt, role))

    rest = module_text[rp + 1:]
    out_specs = []
    pos = 0
    arrow = _find_top_level_token(rest, "->", ("{",))
    if arrow >= 0:
        pos = arrow + 2
        while pos < len(rest) and rest[pos].isspace():
            pos += 1
        if pos < len(rest) and rest[pos] == "(":
            out_rp = _extract_balanced_block(rest, pos, "(", ")")
            ret_str = rest[pos + 1:out_rp]
            pos = out_rp + 1
        else:
            tm = re.match(r'(tensor<[^>]+>)', rest[pos:])
            ret_str = tm.group(1) if tm else ""
            if tm:
                pos += tm.end()
        for entry in _split_top_level(ret_str):
            tm = re.search(r'(tensor<[^>]+>)', entry)
            if tm:
                out_specs.append(_split_tensor_type(tm.group(1)))

    attr_tail = rest[pos:]
    attr_m = re.match(r'\s*attributes\s*\{', attr_tail)
    stage_io = None
    if attr_m:
        ab_start = attr_m.end() - 1
        ab_end = _extract_balanced_block(attr_tail, ab_start, "{", "}")
        stage_io = _parse_stage_io_dict(attr_tail[ab_start + 1:ab_end])
    return arg_specs, out_specs, stage_io


def parse_stage_io(l0_stage_text):
    """Parse `tsp_part.stage_io`, `arg_specs`, and `out_specs` from an extracted stage L0 module."""
    arg_specs, out_specs, stage_io = _parse_func_specs(l0_stage_text, "main")
    if stage_io is None:
        raise ValueError("extracted stage @main lacks tsp_part.stage_io")
    stage_io["arg_specs"] = arg_specs
    stage_io["out_specs"] = out_specs
    return stage_io


def _discover_stage_ids(l0_text):
    try:
        from mlir import ir
        from mlir.dialects import stablehlo
        with ir.Context() as ctx:
            stablehlo.register_dialect(ctx)
            ctx.allow_unregistered_dialects = True
            mod = ir.Module.parse(l0_text)
            ids = set()
            if "tsp_part.stages" in mod.operation.attributes:
                for el in ir.ArrayAttr(mod.operation.attributes["tsp_part.stages"]):
                    d = ir.DictAttr(el)
                    if "id" in d:
                        ids.add(int(ir.IntegerAttr(d["id"]).value))
            for op in mod.body.operations:
                if op.operation.name == "func.func" and str(op.attributes["sym_name"]).strip('"') == "main":
                    for inner in op.regions[0].blocks[0].operations:
                        if "tsp_part.stage" in inner.attributes:
                            ids.add(int(ir.IntegerAttr(inner.attributes["tsp_part.stage"]).value))
            if ids:
                return sorted(ids)
    except ModuleNotFoundError as exc:
        if exc.name not in ("mlir", "mlir.ir", "mlir.dialects", "mlir.dialects.stablehlo"):
            raise
    ids = {int(x) for x in re.findall(r'tsp_part\.stage\s*=\s*(\d+)', l0_text)}
    if not ids:
        st_m = re.search(r'tsp_part\.stages\s*=\s*\[', l0_text)
        if st_m:
            eb = _extract_balanced_block(l0_text, st_m.end() - 1, "[", "]")
            ids = {int(x) for x in re.findall(r'\bid\s*=\s*(\d+)', l0_text[st_m.end() - 1:eb + 1])}
    return sorted(ids) if ids else [0]


def extract_stages(l0_text, tspc_opt, num_stages=None, plan_json=None):
    """Discover stage IDs (or use `num_stages` / `plan_json`) and run `tspc-opt --tspc-extract-stage` per stage."""
    if num_stages is not None:
        stage_ids = list(range(int(num_stages)))
    elif plan_json is not None:
        plan = json.load(open(plan_json)) if isinstance(plan_json, str) else plan_json
        stage_ids = sorted(int(st["id"]) for st in plan["stages"])
    else:
        stage_ids = _discover_stage_ids(l0_text)

    out = {}
    for k in stage_ids:
        p = subprocess.run(
            [tspc_opt, f"--tspc-extract-stage=stage={k}", "--mlir-print-op-generic"],
            input=l0_text, text=True, capture_output=True, check=False,
        )
        if p.returncode != 0:
            raise RuntimeError(f"tspc-opt --tspc-extract-stage=stage={k} failed:\n{p.stderr}")
        out[k] = p.stdout
    return out


def _strip_stage_io_attr(mlir_text):
    """Remove `tsp_part.stage_io = {...}` from `@main`'s attributes so template hashes ignore stage/SSA ids."""
    m = re.search(r'tsp_part\.stage_io\s*=\s*\{', mlir_text)
    if not m:
        return mlir_text
    start = m.start()
    end = _extract_balanced_block(mlir_text, m.end() - 1, "{", "}") + 1
    before = mlir_text[:start]
    after = mlir_text[end:]
    if before.rstrip().endswith(","):
        before = before.rstrip()[:-1]
        return before + after
    if after.lstrip().startswith(","):
        after = after.lstrip()[1:]
        return before + after
    # Empty attributes `{ ... }` around `tsp_part.stage_io` (with or without space before `{`)
    before_s = before.rstrip()
    after_s = after.lstrip()
    empty_attr = re.search(r'attributes\s*\{$', before_s)
    if empty_attr and after_s.startswith("}"):
        before = before_s[:empty_attr.start()].rstrip() + " "
        after = after_s[1:].lstrip()
        return before + after
    return before + after


def _mesh_properties_dict(ir, op):
    """Parse inherent `<{...}>` properties from a generic `tsp_part.mesh` op via MLIR's DictAttr parser."""
    asm = op.operation.get_asm(print_generic_op_form=True)
    prefix = '"tsp_part.mesh"()'
    if not asm.startswith(prefix):
        return None
    rest = asm[len(prefix):].lstrip()
    if not rest.startswith("<{"):
        return None
    depth = 0
    in_str = False
    esc = False
    end = None
    for idx in range(1, len(rest)):
        ch = rest[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end is None or end >= len(rest) or rest[end] != ">":
        return None
    attr = ir.Attribute.parse(rest[1:end])
    return attr if isinstance(attr, ir.DictAttr) else None


def _rewrite_mesh_symbol_attr(ir, attr, orig_mesh, target_mesh):
    """Rewrite only typed SymbolRef/FlatSymbolRef attributes referencing `orig_mesh`."""
    if isinstance(attr, ir.FlatSymbolRefAttr):
        if attr.value == orig_mesh:
            return ir.FlatSymbolRefAttr.get(target_mesh)
        return None
    if isinstance(attr, ir.SymbolRefAttr):
        parts = list(attr.value)
        if parts and parts[0] == orig_mesh:
            return ir.SymbolRefAttr.get([target_mesh, *parts[1:]])
        return None
    if isinstance(attr, ir.DictAttr):
        updated = {}
        changed = False
        for na in attr:
            repl = _rewrite_mesh_symbol_attr(ir, na.attr, orig_mesh, target_mesh)
            if repl is not None:
                updated[na.name] = repl
                changed = True
            else:
                updated[na.name] = na.attr
        return ir.DictAttr.get(updated) if changed else None
    if isinstance(attr, ir.ArrayAttr):
        updated = []
        changed = False
        for el in attr:
            repl = _rewrite_mesh_symbol_attr(ir, el, orig_mesh, target_mesh)
            if repl is not None:
                updated.append(repl)
                changed = True
            else:
                updated.append(el)
        return ir.ArrayAttr.get(updated) if changed else None
    return None


def _canonicalize_mesh_symbol(text):
    """Rename a single generic `tsp_part.mesh` symbol and its typed symbol refs without collisions.

    Uses parsed MLIR IR attributes only (never regex/string replacement across quoted names or bytes).
    """
    from mlir import ir
    from mlir.dialects import stablehlo

    with ir.Context() as ctx, ir.Location.unknown():
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        try:
            module = ir.Module.parse(text)
        except ir.MLIRError:
            # Custom pretty `tsp_part.mesh @name` syntax requires native --mlir-print-op-generic.
            return text
        meshes = []
        other_symbols = set()
        for op in module.body.operations:
            if op.operation.name == "tsp_part.mesh":
                props = _mesh_properties_dict(ir, op)
                if props is not None and "sym_name" in props and isinstance(props["sym_name"], ir.StringAttr):
                    meshes.append((op, props, props["sym_name"].value))
                elif "sym_name" in op.attributes and isinstance(op.attributes["sym_name"], ir.StringAttr):
                    meshes.append((op, None, op.attributes["sym_name"].value))
            elif "sym_name" in op.attributes and isinstance(op.attributes["sym_name"], ir.StringAttr):
                other_symbols.add(op.attributes["sym_name"].value)
        if len(meshes) != 1:
            return text
        mesh_op, props, orig_mesh = meshes[0]
        target_mesh = "m_tmpl"
        suffix = 0
        while target_mesh in other_symbols:
            target_mesh = f"m_tmpl_{suffix}"
            suffix += 1
        if target_mesh == orig_mesh:
            return text
        if props is not None:
            new_fields = {na.name: na.attr for na in props}
            new_fields["sym_name"] = ir.StringAttr.get(target_mesh)
            new_props = ir.DictAttr.get(new_fields)
            new_mesh = ir.Operation.parse(f'"tsp_part.mesh"() <{new_props}> : () -> ()')
            for k in list(mesh_op.attributes):
                new_mesh.attributes[k] = mesh_op.attributes[k]
            ir.InsertionPoint(mesh_op).insert(new_mesh)
            mesh_op.erase()
        else:
            mesh_op.attributes["sym_name"] = ir.StringAttr.get(target_mesh)

        def walk_attrs(op):
            for k in list(op.attributes):
                repl = _rewrite_mesh_symbol_attr(ir, op.attributes[k], orig_mesh, target_mesh)
                if repl is not None:
                    op.attributes[k] = repl
            for region in op.regions:
                for block in region.blocks:
                    for inner in block.operations:
                        walk_attrs(inner)

        walk_attrs(module.operation)
        return str(module)


def canonical_stage_signature(stage_l0_text, arg_specs):
    """Canonicalize `l<digit>+_` prefixes on weight/state `porbeagle.name` and SSA names (per-stage relative layer
    index, matching shapes preserved in IR) plus mesh symbol names and `tsp_part.stage_io`, so identical layer
    templates share compiled L1 + scheduled manifests + `.ots`.

    Returns `(canon_text, sym_remap)` where `sym_remap` maps `canonical_name -> original_name`.
    """
    layer_map = {}
    orig_to_canon = {}
    shape_by_canon = {}

    existing_names = {name for name, _sh, _dt, _role in arg_specs}
    if arg_specs and arg_specs[0][3] == "runtime" and arg_specs[0][0] == "x" and "stage_in_0" not in existing_names:
        orig_to_canon["x"] = "stage_in_0"

    for name, shape, dt, role in arg_specs:
        if role not in ("weight", "state"):
            continue
        m = re.match(r'^l(\d+)_(.+)$', name)
        if not m:
            continue
        orig_layer, suffix = m.group(1), m.group(2)
        if orig_layer not in layer_map:
            layer_map[orig_layer] = len(layer_map)
        canon_name = f"l{layer_map[orig_layer]}_{suffix}"
        sig = (role, tuple(shape), dt)
        if canon_name in shape_by_canon and shape_by_canon[canon_name] != sig:
            continue
        shape_by_canon[canon_name] = sig
        orig_to_canon[name] = canon_name

    sym_remap = {canon: orig for orig, canon in orig_to_canon.items() if canon != orig}
    canon_text = _strip_stage_io_attr(stage_l0_text)

    # Normalize module name if present.
    canon_text = re.sub(r'\bmodule\s+@\S+\s*', 'module ', canon_text, count=1)

    # Normalize the single stage mesh symbol name using parsed MLIR IR attributes so m0/m1/...
    # share a collision-free canonical template without mutating quoted strings or byte data.
    if "tsp_part.mesh" in canon_text:
        canon_text = _canonicalize_mesh_symbol(canon_text)

    # Rewrite porbeagle.name and SSA references for weight/state arguments.
    # Sort longest names first to avoid partial prefix collisions.
    for orig in sorted(orig_to_canon, key=len, reverse=True):
        canon = orig_to_canon[orig]
        if orig == canon:
            continue
        for prefix in ("opentsp", "porbeagle"):
            canon_text = canon_text.replace(f'{prefix}.name = "{orig}"', f'{prefix}.name = "{canon}"')
        canon_text = re.sub(rf'(?<![A-Za-z0-9_$.-])%{re.escape(orig)}(?![A-Za-z0-9_$.-])',
                            f'%{canon}', canon_text)

    return canon_text, sym_remap


def _run_checked(cmd, stdin_text=None):
    log_dir = os.environ.get('TSPC_NATIVE_LOG_DIR')
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        # Native diagnostics remain inspectable during long compilation. Keep
        # stdout separate: optimizer output is the next stage's source program.
        with tempfile.NamedTemporaryFile(mode='w+', encoding='utf-8', errors='replace', dir=log_dir,
                prefix=Path(cmd[0]).name+'-', suffix='.stderr.log', delete=False) as diagnostic:
            p = subprocess.run(cmd, input=stdin_text, text=True, encoding='utf-8', errors='replace',
                               stdout=subprocess.PIPE, stderr=diagnostic, check=False)
            diagnostic.seek(0)
            p.stderr = diagnostic.read()
    else:
        p = subprocess.run(cmd, input=stdin_text, text=True, encoding='utf-8', errors='replace',
                           capture_output=True, check=False)
    if p.returncode != 0:
        from tspc.compilation import NativeCompilationError
        raise NativeCompilationError(cmd, p.returncode, p.stdout, p.stderr)
    return p


def _run_stage_checked(cmd, plan, stage, layers):
    from tspc.compilation import NativeCompilationError, StageCompilationError, plan_stage_key
    try:
        return _run_checked(cmd)
    except NativeCompilationError as error:
        index = next(i for i, item in enumerate(plan['stages']) if item is stage)
        raise StageCompilationError(stage.get('id', index), plan_stage_key(plan, stage, layers), error) from error


def compile_staged(l0_text, tspc_opt, tspc_sched, ots_asm, profile="ref", work_dir=None,
                   weight_banks=1, dedup=False, extra_opt_flags=(), extra_sched_flags=(), *, emit_plans=False, tile_plan=None):
    """Extract all stages from `l0_text`, lower each (deduplicated if `dedup=True`) stage to L1, and schedule each
    into a standalone multi-chip manifest + `.ots` set via `tspc-sched --system`.
    """
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="tspc_staged_")
    else:
        os.makedirs(work_dir, exist_ok=True)

    # Python bindings do not register tsp_part's custom assembly parser. Let
    # the native driver verify and normalize it before typed metadata parsing.
    l0_text = _run_checked([tspc_opt, '--mlir-print-op-generic'], l0_text).stdout
    arg_specs, out_specs, _ = _parse_func_specs(l0_text, "main")
    stage_l0s = extract_stages(l0_text, tspc_opt)

    extra_opt = list(extra_opt_flags)
    has_lower = any(f.startswith("--tspc-lower-general") for f in extra_opt)
    has_machine = any(f.startswith("--tspc-machine") for f in extra_opt)
    opt_cmd = [tspc_opt]
    if not has_machine:
        opt_cmd.append(f"--tspc-machine={profile}")
    if not has_lower:
        opt_cmd.append(f"--tspc-lower-general=machine={profile}")
    opt_cmd += extra_opt
    if "--mlir-print-op-generic" not in opt_cmd:
        opt_cmd.append("--mlir-print-op-generic")

    extra_sched = list(extra_sched_flags)
    has_wb = any(f.startswith("--weight-banks") for f in extra_sched)
    has_sched_machine = any(f.startswith("--machine") for f in extra_sched)

    compiled_templates = {}
    stages = []
    for stage_id, stage_l0 in stage_l0s.items():
        sio = parse_stage_io(stage_l0)
        if dedup:
            canon_l0, sym_remap = canonical_stage_signature(stage_l0, sio["arg_specs"])
            canon_arg_specs, _, _ = _parse_func_specs(canon_l0, "main")
        else:
            canon_l0, sym_remap = stage_l0, {}
            canon_arg_specs = sio["arg_specs"]

        tmpl_key = hashlib.sha256(canon_l0.encode("utf-8")).hexdigest() if dedup else f"stage_{stage_id}"
        if tmpl_key not in compiled_templates:
            tmpl_id = len(compiled_templates)
            tdir = os.path.join(work_dir, f"tmpl_{tmpl_id}")
            os.makedirs(tdir, exist_ok=True)
            l0_path = os.path.join(tdir, "stage.l0.mlir")
            l1_path = os.path.join(tdir, "stage.l1.mlir")
            ots_prefix = os.path.join(tdir, "stage")
            man_path = os.path.join(tdir, "stage.json")
            with open(l0_path, "w") as f:
                f.write(canon_l0)

            source = tile_plan.annotate(canon_l0) if tile_plan else canon_l0
            l1_text = _run_checked(opt_cmd, stdin_text=source).stdout
            if tile_plan:
                l1_text = tile_plan.bind(l1_text)
            with open(l1_path, "w") as f:
                f.write(l1_text)

            sched_cmd = [
                tspc_sched, "--system", l1_path, "-o", ots_prefix, "--manifest", man_path,
                "--ots-asm", ots_asm,
            ]
            if not has_sched_machine:
                sched_cmd.append(f"--machine={profile}")
            if not has_wb:
                sched_cmd.append(f"--weight-banks={weight_banks}")
            if emit_plans:
                sched_cmd.append(f"--emit-plan={os.path.join(tdir, 'stage_plan.json')}")
            sched_cmd += extra_sched
            _run_checked(sched_cmd)

            with open(man_path) as f:
                manifest = json.load(f)
            compiled_templates[tmpl_key] = (tmpl_id, l1_text, manifest, canon_arg_specs)

        tmpl_id, l1_text, manifest, tmpl_arg_specs = compiled_templates[tmpl_key]
        stages.append(CompiledStage(
            stage_id=stage_id,
            stage_io=sio,
            l0_text=stage_l0,
            template_id=tmpl_id,
            sym_remap=sym_remap,
            l1_text=l1_text,
            manifest=manifest,
            canon_arg_specs=tmpl_arg_specs,
        ))

    return StagedProgram(
        stages=stages,
        arg_specs=arg_specs,
        out_specs=out_specs,
        profile=profile,
        work_dir=work_dir,
        unique_compiles=len(compiled_templates),
        total_stages=len(stages),
    )



def compile_deployment(l0_text, plan, tspc_opt, tspc_sched, ots_asm, *, work_dir, model_id, vocab_size, layers,
                       topology_path=None, tile_plan=None):
    """Compile an engine-supplied StableHLO step graph into a portable deployment."""
    from copy import deepcopy

    from tspc.compilation import realized_chips

    plan = deepcopy(plan)
    meshes = {mesh['name']: mesh for mesh in plan['meshes']}
    for stage in plan['stages']:
        if not stage.get('chips') and meshes[stage['mesh']].get('chips'):
            # The native cutter enforces stage chip lists, not mesh membership.
            stage['chips'] = list(meshes[stage['mesh']]['chips'])
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix="artifacts-", dir=root))
    plan_path = build / "plan.json"
    plan_path.write_text(json.dumps(plan))
    profile = plan["profile"]
    topology_flags = ()
    if topology_path is not None:
        topology_path = str(Path(topology_path).resolve())
        fabric.load_topology(topology_path)
        topology_flags = (f"--topology={topology_path}",)
    groups = plan.get("groups", 1)
    window = plan.get("window", 0)
    outlined = _run_checked([tspc_opt, f"--tspc-partition=plan={plan_path} machine={profile}", "-"], l0_text).stdout
    program = compile_staged(
        outlined, tspc_opt, tspc_sched, ots_asm, profile=profile, work_dir=str(build),
        weight_banks=plan.get("weight_banks", 1), dedup=True,
        extra_opt_flags=(f"--tspc-lower-general=machine={profile} window={window}",),
        extra_sched_flags=(f"--groups={groups}",) + topology_flags, emit_plans=True,
        **({"tile_plan": tile_plan} if tile_plan else {}),
    )
    locations = {stage["id"]: stage for stage in plan["stages"]}
    templates, stages = {}, []
    next_chip = 0
    for stage in program.stages:
        directory = build / f"tmpl_{stage.template_id}"
        digest = hashlib.sha256((directory / "stage.l0.mlir").read_bytes()).hexdigest()
        key = digest[:16]
        templates.setdefault(key, {
            "tmpl_id": stage.template_id, "sha256": digest, "directory": directory,
            "manifest": stage.manifest, "arg_specs": stage.canon_arg_specs,
            "out_specs": stage.stage_io["out_specs"], "compile_s": 0,
        })
        location = locations[stage.stage_id]
        mesh = meshes[location["mesh"]]
        chips = location.get("chips") or mesh.get("chips")
        chips = realized_chips(stage.manifest['chips'],chips,location.get('mode','cutter'),
                               stage.stage_id,next_chip=next_chip)
        next_chip = max(next_chip, max(chips) + 1)
        stage_io = {key: stage.stage_io[key] for key in ("in_keys", "out_keys", "out_returns")}
        if plan.get("execution_kind") != "tensor":
            stage_io["out_returns"] = [0 if index == 0 else -1 for index in stage_io["out_returns"]]
        stages.append({
            "stage_id": stage.stage_id, "tmpl_key": key, "tmpl_id": stage.template_id,
            "axes": mesh["axes"], "mode": location.get("mode", "cutter"), "phys_chips": chips,
            "stage_io": stage_io, "sym_remap": stage.sym_remap,
            "state_addressing": location.get("state_addressing", {}),
        })
    return write_deployment(
        {"work_dir": root, "artifact_dir": build, "profile": profile, "templates": templates, "stages": stages}, plan,
        model_id=model_id, vocab_size=vocab_size, layers=layers, rows=plan.get("rows", 1), groups=groups,
        slots=plan["slots"], state_slots=plan.get("state_slots", 0) + 1, window=window,
        weight_dtype=plan.get("weight_dtype", "f16"), output_mode=plan.get("output_mode", "full_logits"),
        topology_path=topology_path,
    )


def _default_visible_fn(args, page_size=16):
    def visible(r):
        if "tables" in args and "lens" in args:
            tab = args["tables"][r]
            ln = int(args["lens"][r])
            return [int(tab[c // page_size]) * page_size + c % page_size for c in range(ln)]
        if "lens" in args:
            return list(range(int(args["lens"][r])))
        return []
    return visible


def _prepare_stage_inputs(st, args, pool_state, ssa_values, VL, vis):
    stage_args_orig = {}
    for (name, _sh, _dt, _role), key in zip(st.stage_io["arg_specs"], st.stage_io["in_keys"]):
        if key.startswith("arg:"):
            orig_name = key[4:]
            stage_args_orig[name] = pool_state[orig_name] if orig_name in pool_state else args[orig_name]
        elif key.startswith("state:"):
            orig_name = key[6:]
            stage_args_orig[name] = pool_state[orig_name]
        elif key.startswith("ssa:"):
            if key not in ssa_values:
                raise KeyError(f"stage {st.stage_id} requires missing inter-stage value '{key}'")
            stage_args_orig[name] = ssa_values[key]
        else:
            raise ValueError(f"unsupported stage_io in_key '{key}'")

    canon_args = {}
    for canon_name, _sh, _dt, _role in st.canon_arg_specs:
        orig_name = st.sym_remap.get(canon_name, canon_name)
        canon_args[canon_name] = stage_args_orig[orig_name]

    res = step_args.residents(st.canon_arg_specs, canon_args, VL, l1_text=st.l1_text)
    desc = step_args.arg_listing(st.l1_text)
    la = step_args.l1_args(desc, canon_args, VL, vis)
    R_stage = st.canon_arg_specs[0][1][0]
    return res, la, R_stage


def _unpack_stage_outputs(st, raw_outs, R_stage, VL, ssa_values, final_returns):
    import numpy as np
    offset = 0
    for (out_shape, out_dt), out_key, ret_idx in zip(
        st.stage_io["out_specs"], st.stage_io["out_keys"], st.stage_io["out_returns"]
    ):
        if len(out_shape) == 2 and out_dt == "f32" and out_shape[0] == R_stage:
            cols = out_shape[1]
            ch = (cols + VL - 1) // VL
            vecs = raw_outs[offset:offset + R_stage * ch]
            if len(vecs) != R_stage * ch:
                raise RuntimeError(
                    f"stage {st.stage_id} output '{out_key}' expected {R_stage * ch} vectors, got {len(vecs)}"
                )
            offset += R_stage * ch
            arr = np.stack([np.concatenate(vecs[r * ch:(r + 1) * ch])[:cols] for r in range(R_stage)]).astype(np.float32)
            ssa_values[out_key] = arr
            if ret_idx >= 0:
                final_returns[ret_idx] = arr
    if offset != len(raw_outs):
        raise RuntimeError(f"stage {st.stage_id} consumed {offset} output vectors, got {len(raw_outs)}")


def _run_staged_impl(prog, specs, args, visible_fn, run_stage_fn):
    import numpy as np
    machine.use(prog.profile)
    VL = machine.get().vlanes
    vis = visible_fn if visible_fn is not None else _default_visible_fn(args)

    pool_state = {name: np.asarray(args[name]).copy() for name, _sh, _dt, role in specs if role == "state"}
    ssa_values = {}
    final_returns = {}
    total_cycles = 0

    for st in prog.stages:
        res, la, R_stage = _prepare_stage_inputs(st, args, pool_state, ssa_values, VL, vis)
        raw_outs, res_after, cyc = run_stage_fn(st, res, la, R_stage)
        total_cycles += cyc

        merged_res = dict(res)
        merged_res.update(res_after)
        state_updates = step_args.state_back(st.canon_arg_specs, merged_res, VL, l1_text=st.l1_text)
        for canon_state, arr in state_updates.items():
            orig_state = st.sym_remap.get(canon_state, canon_state)
            pool_state[orig_state] = arr

        _unpack_stage_outputs(st, raw_outs, R_stage, VL, ssa_values, final_returns)

    final_outputs = [final_returns[k] for k in sorted(final_returns)]
    return final_outputs, pool_state, total_cycles


def run_staged_l1(prog, specs, args, visible_fn=None):
    """Execute a `StagedProgram` stage-by-stage on the L1 interpreter (`tile_interp.run`)."""
    def run_stage(st, res, la, _R_stage):
        outs = tile_interp.run(st.l1_text, res, la)
        return outs, res, 0

    return _run_staged_impl(prog, specs, args, visible_fn, run_stage)


def _synthesize_stage_args(arg_specs, seed=42, page_size=16):
    """Synthesize valid deterministic inputs/weights/state pools from a stage's L0 `arg_specs`."""
    rng = np.random.default_rng(seed)
    R = arg_specs[0][1][0] if arg_specs and arg_specs[0][1] else 1
    s_kv = 32
    s_state = 8
    pages = 1
    for name, sh, _dt, role in arg_specs:
        if role == "state" and sh:
            if "pool" in name:
                s_kv = max(s_kv, int(sh[0]))
            else:
                s_state = max(s_state, int(sh[0]))
        elif name == "tables" and len(sh) == 2:
            pages = max(pages, int(sh[1]))

    syn = {}
    for name, sh, dt, role in arg_specs:
        if name == "slots":
            syn[name] = (np.arange(R, dtype=np.int32) % max(1, s_kv))
        elif name in ("sslots", "gslots"):
            syn[name] = (np.arange(R, dtype=np.int32) % max(1, s_state))
        elif name == "pos":
            syn[name] = np.arange(R, dtype=np.int32)
        elif name == "tables" and len(sh) == 2:
            P = int(sh[1])
            syn[name] = np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (R, P)).copy()
        elif name == "lens":
            syn[name] = np.full(R, max(1, min(page_size, s_kv, pages * page_size)), dtype=np.int32)
        elif name.startswith("clive"):
            syn[name] = np.ones(sh, dtype=np.float32)
        elif name.startswith("ring_oh"):
            arr = np.zeros(sh, dtype=np.float32)
            if len(sh) >= 2 and sh[1] > 0:
                arr[:, 0] = 1.0
            syn[name] = arr
        elif dt == "f8E4M3FN":
            sign = rng.integers(0, 2, size=sh, dtype=np.uint8) << 7
            mag = rng.integers(0x18, 0x39, size=sh, dtype=np.uint8)
            syn[name] = sign | mag
        elif dt == "f16":
            scale = 0.25 if role == "weight" else 0.15
            syn[name] = rng.normal(0.0, scale, size=sh).astype(np.float16)
        elif dt == "i32":
            syn[name] = np.zeros(sh, dtype=np.int32)
        else:
            if role == "weight" and any(k in name for k in ("ln", "norm")):
                syn[name] = rng.uniform(0.8, 1.2, size=sh).astype(np.float32)
            elif "bias" in name and role == "weight":
                syn[name] = np.zeros(sh, dtype=np.float32)
            else:
                syn[name] = rng.normal(0.0, 0.25, size=sh).astype(np.float32)
    return syn


def compile_plan_compositional(
    model_layers,
    plan_obj,
    tspc_opt,
    tspc_sched,
    ots_asm,
    rows=1,
    slots=32,
    state_slots=4,
    window=0,
    groups=1,
    vocab_argmax=False,
    work_dir=None,
    topology_path=None,
    cost_only=False,
):
    """Compile each unique pipeline stage of `plan_obj` independently (local chip IDs `0..k-1`) and deduplicate."""
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="tspc_comp_")
    else:
        work_dir = str(Path(work_dir).resolve())
        os.makedirs(work_dir, exist_ok=True)
    artifact_dir = Path(tempfile.mkdtemp(prefix="artifacts-", dir=work_dir))

    from copy import deepcopy
    from tspc.compilation import allocation_budget, realized_chips
    from math import prod

    plan_obj = deepcopy(plan_obj)
    profile = plan_obj["profile"]
    declared_input = getattr(model_layers, 'input_mode', None)
    if declared_input is not None and plan_obj.get('input_mode', declared_input) != declared_input:
        raise ValueError("plan and model source input_mode differ")
    declared_dtype = getattr(model_layers, 'weight_dtype', None)
    if declared_dtype is not None and plan_obj.get('weight_dtype', declared_dtype) != declared_dtype:
        raise ValueError('plan and model source precision differ')
    if plan_obj.get('weight_dtype') == 'w4a8':
        from tspc.quantization import QuantizationSpec
        descriptor = QuantizationSpec.from_json(plan_obj.get('quantization'))
        declared_quantization = getattr(model_layers, 'quantization', None)
        if declared_quantization is not None and descriptor != declared_quantization:
            raise ValueError('plan and model source quantization differ')
    if vocab_argmax and plan_obj.get("output_mode", "greedy_id") != "greedy_id":
        raise ValueError("vocab_argmax conflicts with output_mode")
    vocab_argmax = vocab_argmax or plan_obj.get("output_mode") == "greedy_id"
    wb = int(plan_obj.get("weight_banks", 1))
    page_size = int(plan_obj.get("page_size", 16))
    if page_size < 1 or page_size & (page_size - 1):
        raise ValueError("page_size must be a positive power of two")
    if page_size != 16:
        from copy import copy

        model_layers = copy(model_layers)
        model_layers.page_size = page_size
        model_layers._l0_cache = {}
    pages = max(1, (slots + page_size - 1) // page_size)
    global_topology = fabric.load_topology(topology_path) if topology_path else None
    meshes_by_name = {m["name"]: m for m in plan_obj.get("meshes", [])}
    stage_specs = list(plan_obj.get("stages", []))
    if not stage_specs:
        raise ValueError("plan_obj has no stages")
    has_explicit_head = any(st.get("template") == "head" for st in stage_specs)

    templates = {}
    stages = []
    next_chip = 0
    for idx, st in enumerate(stage_specs):
        mesh = meshes_by_name[st["mesh"]]
        allocation = st.get("chips") or mesh.get("chips")
        chip_limit = allocation_budget(allocation)
        phys_chips = list(allocation or [])
        if not phys_chips and st.get("mode") == "cutter":
            phys_chips = [0]
        is_head = st.get("template") == "head"
        is_cutter_all = st.get("mode") == "cutter" and "first_layer" not in st and not is_head
        if is_cutter_all:
            first_layer, end_layer = 0, model_layers.layers
            shared_head = True
        elif is_head:
            first_layer, end_layer = model_layers.layers, model_layers.layers
            shared_head = False
        else:
            first_layer = int(st["first_layer"])
            end_layer = int(st["end_layer"])
            if not 0 <= first_layer <= end_layer <= model_layers.layers:
                raise ValueError(f"stage {idx} of the plan has the layers [{first_layer}, {end_layer}), "
                                 f"and the model has {model_layers.layers}")
            shared_head = (
                st.get("template") == "shared_head"
                or (idx == len(stage_specs) - 1 and end_layer == model_layers.layers and not has_explicit_head)
            )

        stage_l0 = model_layers.make_stage_l0(
            first_layer, end_layer, rows, pages, slots, state_slots,
            include_head=(is_head or shared_head), vocab_argmax=vocab_argmax,
        )
        local_chips = list(range(len(phys_chips)))
        axes = list(mesh.get("axes", [{"name": "tp", "size": len(phys_chips)}]))
        stage_entry = {
            "id": 0,
            "mesh": "m0",
            "mode": st.get("mode", "explicit"),
        }
        local_mesh = {"name": "m0", "axes": axes}
        if allocation:
            # A cutter budget is independent of the logical mesh dimensions.
            # Absent allocations must remain unforced for automatic cutting.
            stage_entry["chips"] = local_chips
            mesh_width = prod(axis["size"] for axis in axes)
            local_mesh["chips"] = list(range(mesh_width))
        if "ep" in st:
            stage_entry["ep"] = st["ep"]
        if st.get("template") and st["template"] != "shared_head":
            stage_entry["template"] = st["template"]
        stage_plan = {
            "version": 1,
            "profile": profile,
            "objective": plan_obj.get("objective", "latency"),
            "rows": rows,
            "groups": groups,
            "budget": 1.0,
            "identity_order": False,
            "meshes": [local_mesh],
            "stages": [stage_entry],
        }
        if wb != 1:
            stage_plan["weight_banks"] = wb

        for option in ("weight_dtype", "quantization", "executes", "input_mode", "output_mode", "page_size"):
            if option in plan_obj:
                stage_plan[option] = plan_obj[option]
        if stage_plan.get('input_mode') == 'token_ids' and (first_layer != 0 or is_head):
            stage_plan['input_mode'] = 'hidden_states'
        local_topology = None
        if global_topology is not None:
            local_ids = {chip: index for index, chip in enumerate(phys_chips)}
            links = []
            for edge in global_topology["links"]:
                a, b = edge["a"], edge["b"]
                if a[0] in local_ids and b[0] in local_ids:
                    links.append(dict(edge, a=[local_ids[a[0]], a[1]], b=[local_ids[b[0]], b[1]]))
            local_topology = {"chips": len(phys_chips), "links": links}
        tmpl_sig = stage_l0 + "\n" + json.dumps([stage_plan, local_topology], sort_keys=True)
        digest = hashlib.sha256(tmpl_sig.encode("utf-8")).hexdigest()
        tmpl_key = digest[:16]
        if tmpl_key not in templates:
            tmpl_id = len(templates)
            tdir = os.path.join(artifact_dir, f"tmpl_{tmpl_id}_{tmpl_key}")
            os.makedirs(tdir, exist_ok=True)
            l0_path = os.path.join(tdir, "stage.l0.mlir")
            plan_path = os.path.join(tdir, "stage_plan.json")
            l1_path = os.path.join(tdir, "stage.l1.mlir")
            ots_prefix = os.path.join(tdir, "stage")
            man_path = os.path.join(tdir, "stage.json")
            with open(l0_path, "w") as f:
                f.write(stage_l0)
            with open(plan_path, "w") as f:
                json.dump(stage_plan, f, indent=2)

            t0 = time.time()
            lower_opt = f"--tspc-lower-general=machine={profile}" + (f" window={window}" if window else "")
            opt_cmd = [
                tspc_opt, f"--tspc-machine={profile}",
                f"--tspc-partition=plan={plan_path} machine={profile}",
                lower_opt, "--mlir-print-op-generic", l0_path,
            ]
            l1_text = _run_stage_checked(opt_cmd, plan_obj, st, model_layers.layers).stdout
            with open(l1_path, "w") as f:
                f.write(l1_text)

            sched_cmd = [
                tspc_sched, "--system", l1_path,
                f"--machine={profile}", f"--weight-banks={wb}",
                f"--groups={groups}", f"--max-chips={chip_limit}",
            ]
            sched_cmd += (["--cost-only"] if cost_only else
                          ["-o", ots_prefix, "--manifest", man_path, "--ots-asm", ots_asm])
            if local_topology:
                local_path = os.path.join(tdir, "topology.json")
                Path(local_path).write_text(json.dumps(local_topology))
                sched_cmd.append(f"--topology={local_path}")
            scheduled = _run_stage_checked(sched_cmd, plan_obj, st, model_layers.layers)
            compile_s = round(time.time() - t0, 3)

            if cost_only:
                cost = json.loads(scheduled.stdout)
                manifest = {"chips": cost["chips"]}
            else:
                with open(man_path) as f:
                    manifest = json.load(f)
            arg_specs, out_specs, _ = _parse_func_specs(stage_l0, "main")
            templates[tmpl_key] = {
                "tmpl_id": tmpl_id,
                "sha256": digest,
                "tmpl_key": tmpl_key,
                "l0_text": stage_l0,
                "l1_text": l1_text,
                "manifest": manifest,
                "arg_specs": arg_specs,
                "out_specs": out_specs,
                "stage_plan": stage_plan,
                "directory": Path(tdir),
                "compile_s": compile_s,
            }
            if cost_only:
                templates[tmpl_key]["cost"] = cost

        phys_chips = realized_chips(templates[tmpl_key]["manifest"]["chips"],allocation,
                                    st.get("mode","explicit"),st.get("id",idx),next_chip=next_chip)
        next_chip = max(next_chip,max(phys_chips)+1)
        stages.append({
            "stage_id": int(st.get("id", idx)),
            "state_addressing": st.get("state_addressing", {}),
            "tmpl_key": tmpl_key,
            "tmpl_id": templates[tmpl_key]["tmpl_id"],
            "phys_chips": phys_chips,
            "first_layer": first_layer,
            "end_layer": end_layer,
            "is_head": is_head,
            "shared_head": shared_head,
            "mode": st.get("mode", "explicit"),
            "axes": axes,
        })

    result = {
        "profile": profile,
        "work_dir": work_dir,
        "artifact_dir": artifact_dir,
        "total_stages": len(stages),
        "unique_compiles": len(templates),
        "templates": templates,
        "stages": stages,
    }
    if cost_only:
        return result
    result["deployment_manifest"] = str(write_deployment(
        result, plan_obj, model_id=str(getattr(model_layers, "model_dir", "model")).rstrip("/").rsplit("/", 1)[-1],
        vocab_size=int(model_layers.vocab), layers=model_layers.layers,
        rows=rows, groups=groups, slots=slots, state_slots=state_slots, window=window,
        weight_dtype=plan_obj.get('weight_dtype', getattr(model_layers, "weight_dtype", "f16")),
        output_mode="greedy_id" if vocab_argmax else plan_obj.get("output_mode", "full_logits"),
        topology_path=topology_path,
    ))
    if callable(getattr(getattr(model_layers, 'cfg', None), 'to_json', None)):
        from tspc.model_binding import write_binding
        path = Path(result["deployment_manifest"])
        write_binding(path.parent, json.loads(path.read_text()), model_layers.cfg)
    return result


def verify_compositional(
    comp_result,
    plan_obj,
    ots_asm,
    topology=None,
    run_iss=True,
    max_iss_chips=64,
    max_iss_l1_mb=0,
    link_latency=209,
    seed=42,
):
    """Compositional correctness obligations over globally disjoint stages plus per-template L1 == ISS checks."""
    from tspc import search

    stages = comp_result["stages"]
    templates = comp_result["templates"]
    profile = comp_result["profile"]
    mcfg = machine.load(profile)

    max_chip = max([0] + [int(c) for st in stages for c in st["phys_chips"]])
    if topology is None:
        topology = search.dragonfly_topology(max(1, max_chip + 1), links=mcfg.c2c["links"])
    topo_chips = int(topology["chips"])

    # 1. Global physical chip disjointness & bounds
    used_chips = set()
    state_claims = {}
    for st in stages:
        chips = [int(c) for c in st["phys_chips"]]
        if not chips:
            raise AssertionError(f"stage {st['stage_id']} has empty phys_chips")
        for lc, pc in enumerate(chips):
            if not (0 <= pc < topo_chips):
                raise AssertionError(f"stage {st['stage_id']} chip {pc} out of topology bounds 0..{topo_chips - 1}")
            if pc in used_chips:
                raise AssertionError(f"duplicate physical chip {pc} across stages (re-seen in stage {st['stage_id']})")
            used_chips.add(pc)

        # 2. Global state_layout ownership disjointness mapped to physical chips
        man = templates[st["tmpl_key"]]["manifest"]
        sl = man.get("state_layout") or {}
        for ten in sl.get("tensors", []):
            tname = ten.get("name", "?")
            for pl in ten.get("placements", []):
                lc = int(pl["chip"])
                if not (0 <= lc < len(chips)):
                    raise AssertionError(
                        f"stage {st['stage_id']} state_layout '{tname}' references local chip {lc} >= {len(chips)}"
                    )
                pc = chips[lc]
                claim = (st["stage_id"], tname)
                if pc in state_claims:
                    for prev_st, prev_name in state_claims[pc]:
                        if prev_st != st["stage_id"]:
                            raise AssertionError(
                                f"physical chip {pc} state_layout conflict between stage {prev_st} ({prev_name}) "
                                f"and stage {st['stage_id']} ({tname})"
                            )
                state_claims.setdefault(pc, set()).add(claim)

    # 3 & 4. Inter-stage activation boundary & multi-rack topology routing checks
    adj = search._topology_adj(topology)
    boundary_checks = []
    max_handoff_hops = 0
    rack_crossings = 0
    for i in range(len(stages) - 1):
        s_cur, s_nxt = stages[i], stages[i + 1]
        t_cur, t_nxt = templates[s_cur["tmpl_key"]], templates[s_nxt["tmpl_key"]]
        out0 = t_cur["out_specs"][0]
        in0 = t_nxt["arg_specs"][0]
        if out0[1] != in0[2]:
            raise AssertionError(
                f"stage {s_cur['stage_id']}->{s_nxt['stage_id']} boundary dtype mismatch: {out0[1]} vs {in0[2]}"
            )
        if out0[0] != in0[1]:
            raise AssertionError(
                f"stage {s_cur['stage_id']}->{s_nxt['stage_id']} boundary shape mismatch: {out0[0]} vs {in0[1]}"
            )
        src_c = int(s_cur["phys_chips"][0])
        dst_c = int(s_nxt["phys_chips"][0])
        path = search.topology_route_hops(topology, src_c, dst_c, adj=adj) if src_c != dst_c else [src_c]
        if not path:
            raise AssertionError(f"no topology route from stage {s_cur['stage_id']} chip {src_c} to chip {dst_c}")
        hops = len(path) - 1
        max_handoff_hops = max(max_handoff_hops, hops)
        crossed = (src_c // 256) != (dst_c // 256)
        if crossed:
            rack_crossings += 1
        boundary_checks.append({
            "src_stage": s_cur["stage_id"],
            "dst_stage": s_nxt["stage_id"],
            "shape": out0[0],
            "dtype": out0[1],
            "src_chip": src_c,
            "dst_chip": dst_c,
            "hops": hops,
            "inter_rack": crossed,
        })

    # 5. Per-unique-template L1 == ISS verification
    template_reports = {}
    machine.use(profile)
    VL = machine.get().vlanes
    for tkey, tmpl in templates.items():
        man = tmpl["manifest"]
        n_chips = int(man["chips"])
        chip_list = man.get("chip", [])
        l1_bytes = len(tmpl["l1_text"])
        l1_ok = (max_iss_l1_mb <= 0) or (l1_bytes <= max_iss_l1_mb * 1024 * 1024)
        rep = {
            "tmpl_id": tmpl["tmpl_id"],
            "chips": n_chips,
            "l1_mb": round(l1_bytes / (1024 * 1024), 2),
            "compile_s": tmpl["compile_s"],
            "schedule_end": max([int(c.get("last", 0)) for c in chip_list] or [0]),
            "fp8_pair": sum(int(c.get("stats", {}).get("fp8_pair", 0)) for c in chip_list),
            "iss_checked": False,
        }
        if run_iss and n_chips <= max_iss_chips and l1_ok:
            page_size = plan_obj.get("page_size", 16)
            syn_args = _synthesize_stage_args(tmpl["arg_specs"], seed=seed + tmpl["tmpl_id"], page_size=page_size)
            vis = _default_visible_fn(syn_args, page_size)
            l1_res = step_args.residents(tmpl["arg_specs"], syn_args, VL, l1_text=tmpl["l1_text"])
            iss_res = {k: v.copy() for k, v in l1_res.items()}
            la = step_args.l1_args(step_args.arg_listing(tmpl["l1_text"]), syn_args, VL, vis)

            l1_outs = tile_interp.run(tmpl["l1_text"], l1_res, la)
            rt = runtime.Runtime(man, iss_res, ots_asm, link_latency=link_latency)
            R_stage = tmpl["arg_specs"][0][1][0]
            slot = [int(x) for x in syn_args["slots"]] if "slots" in syn_args else [0] * R_stage
            iss_outs, cyc = rt.step(la, slot)

            if len(iss_outs) != len(l1_outs):
                raise AssertionError(f"tmpl {tkey}: output count {len(iss_outs)} != {len(l1_outs)}")
            for oi, (a, b) in enumerate(zip(iss_outs, l1_outs)):
                if not np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32)):
                    diff = float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
                    raise AssertionError(f"tmpl {tkey} out[{oi}] L1 != ISS (max_abs={diff})")
            iss_pools = rt.pools()
            for sym, p_iss in iss_pools.items():
                p_l1 = l1_res[sym]
                if not np.array_equal(np.asarray(p_iss).view(np.uint8), np.asarray(p_l1).view(np.uint8)):
                    raise AssertionError(f"tmpl {tkey} state pool '{sym}' L1 != ISS")
            rep["iss_checked"] = True
            rep["iss_cycles"] = cyc
        elif run_iss:
            rep["iss_skip_reason"] = (
                f"chips={n_chips}>{max_iss_chips}" if n_chips > max_iss_chips else f"l1_mb={rep['l1_mb']}>{max_iss_l1_mb}"
            )
        template_reports[tkey] = rep

    return {
        "profile": profile,
        "total_stages": comp_result["total_stages"],
        "unique_compiles": comp_result["unique_compiles"],
        "dedup_ratio": round(comp_result["total_stages"] / max(1, comp_result["unique_compiles"]), 2),
        "total_phys_chips": len(used_chips),
        "max_chip": max_chip,
        "racks_used": sorted({c // 256 for c in used_chips}),
        "max_handoff_hops": max_handoff_hops,
        "rack_crossings": rack_crossings,
        "boundary_checks": boundary_checks,
        "templates": template_reports,
        "all_iss_checked": all(r["iss_checked"] for r in template_reports.values()) if run_iss else False,
        "passed": True,
    }


def run_staged_iss(prog, specs, args, ots_asm, visible_fn=None, link_latency=209, link_jitter_seed=None):
    """Execute a `StagedProgram` stage-by-stage on OpenTSP's ISS (`tspc.runtime.Runtime`)."""
    sys_opts = {"link_jitter_seed": link_jitter_seed} if link_jitter_seed is not None else {"link_latency": link_latency}

    def run_stage(st, res, la, R_stage):
        rt = runtime.Runtime(st.manifest, res, ots_asm, **sys_opts)
        slot = [int(x) for x in args["slots"]] if "slots" in args else [0] * R_stage
        outs, cyc = rt.step(la, slot)
        return outs, rt.pools(), cyc

    return _run_staged_impl(prog, specs, args, visible_fn, run_stage)



def _deployment_boundary(rank, source, destination, out_key, in_key, shape, dtype):
    return {
        "dp_rank": rank, "src_stage": source["stage_id"], "dst_stage": destination["stage_id"],
        "out_key": out_key, "in_key": in_key, "shape": shape, "dtype": dtype,
        "src_chip": source["phys_chips"][0], "dst_chip": destination["phys_chips"][0],
    }


def write_deployment(compiled, plan, *, model_id, vocab_size, layers, rows, groups, slots, state_slots,
                     window=0, weight_dtype="f16", output_mode="full_logits", topology_path=None,
                     publish=True):
    """Prepare deployment artifacts. Defer index publication for extended admission."""
    from copy import deepcopy

    root = Path(compiled["work_dir"]).resolve()
    artifact_dir = compiled["artifact_dir"]
    templates = {}
    artifacts = {}

    def record(path):
        relative = path.relative_to(root).as_posix()
        if relative not in artifacts:
            artifacts[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return relative

    for key, template in compiled["templates"].items():
        manifest = deepcopy(template["manifest"])
        manifest["version"] = 1
        directory = template["directory"]
        for chip in manifest["chip"]:
            source = Path(chip["ots"]).resolve()
            record(source)
            chip["ots"] = os.path.relpath(source, directory)
        (directory / "stage.json").write_text(json.dumps(manifest, indent=2))
        timing = manifest["timing_table"]
        templates[key] = {
            "tmpl_id": template["tmpl_id"], "sha256": template["sha256"], "chips": manifest["chips"],
            "system_manifest": record(directory / "stage.json"),
            "l1_mlir": record(directory / "stage.l1.mlir"),
            "stage_plan": record(directory / "stage_plan.json"),
            "arg_specs": template["arg_specs"], "out_specs": template["out_specs"],
            "schedule_end": timing["schedule_end"], "run_cycles": timing.get("run_cycles"),
            "compile_s": template["compile_s"],
        }

    source_stages = compiled["stages"]
    has_sequence_state = any(name == "sslots" for template in templates.values()
                             for name, _, _, role in template["arg_specs"] if role == "runtime")
    usable_state_slots = state_slots - 1 if has_sequence_state else 0
    count = 1 + max(c for stage in source_stages for c in stage["phys_chips"])
    ranks = int(plan.get("dp_replicas", plan.get("capacity", {}).get("dp_replicas", 1)))
    stride = ((count + 7) // 8) * 8
    stages = []
    boundaries = []
    required_links = {}
    for rank in range(ranks):
        previous = None
        producers = {}
        for sid, source in enumerate(source_stages):
            stage = dict(source, dp_rank=rank, stage_id=sid, template_id=source["tmpl_id"])
            stage["phys_chips"] = [rank * stride + chip for chip in source["phys_chips"]]
            stage["rack_ids"] = sorted({chip // 256 for chip in stage["phys_chips"]})
            key = stage["tmpl_key"]
            template = templates[key]
            if "stage_io" in source:
                io = source["stage_io"]
                for in_key in io["in_keys"]:
                    if in_key.startswith("ssa:"):
                        src, out_index = producers[in_key]
                        shape, dtype = templates[src["tmpl_key"]]["out_specs"][out_index]
                        boundaries.append(_deployment_boundary(rank, src, stage, in_key, in_key, shape, dtype))
                for index, out_key in enumerate(io["out_keys"]):
                    if out_key.startswith("ssa:"):
                        producers[out_key] = (stage, index)
            else:
                stage["sym_remap"] = {}
                for name, _shape, _dtype, _role in template["arg_specs"]:
                    local = re.fullmatch(r"l(\d+)_(.+)", name)
                    if local:
                        stage["sym_remap"][name] = f"l{int(local[1]) + stage['first_layer']}_{local[2]}"
                states = [(name, shape, dtype) for name, shape, dtype, role in template["arg_specs"] if role == "state"]
                first_state = len(template["out_specs"]) - len(states)
                state_keys = {index: f"state:{name}" for index, (name, shape, dtype) in enumerate(states, first_state)
                              if index > 0 and template["out_specs"][index] == (shape, dtype)}
                stage["stage_io"] = {
                    "in_keys": [f"{role if role != 'runtime' else 'arg'}:{name}"
                                for name, _, _, role in template["arg_specs"]],
                    "out_keys": [state_keys.get(index, f"out:{index}") for index in range(len(template["out_specs"]))],
                    "out_returns": [0 if sid == len(source_stages) - 1 and index == 0 else -1
                                    for index in range(len(template["out_specs"]))],
                }
                if previous is not None:
                    shape, dtype = templates[previous["tmpl_key"]]["out_specs"][0]
                    boundaries.append(_deployment_boundary(
                        rank, previous, stage, previous["stage_io"]["out_keys"][0],
                        stage["stage_io"]["in_keys"][0], shape, dtype,
                    ))
            for a, b in compiled["templates"][key]["manifest"]["topology"]:
                if a == b:
                    continue
                a = (stage["phys_chips"][a[0]], a[1])
                b = (stage["phys_chips"][b[0]], b[1])
                required_links[a], required_links[b] = b, a
            stages.append(stage)
            previous = stage

    if topology_path:
        topology = fabric.load_topology(topology_path)
    else:
        # Reserve the endpoints encoded by stage programs before wiring inter-stage routes.
        ports = machine.load(compiled["profile"]).c2c["links"]
        topology = fabric.dragonfly_topology(stride * (ranks - 1) + count, links=ports)
        topology["links"] = [link for link in topology["links"]
                             if tuple(link["a"]) not in required_links and tuple(link["b"]) not in required_links]
        topology["links"].extend({"a": list(a), "b": list(b)} for a, b in required_links.items() if a <= b)
    if boundaries:
        adj = fabric._topology_adj(topology)
        for boundary in boundaries:
            src, dst = boundary["src_chip"], boundary["dst_chip"]
            route = fabric.topology_route_hops(topology, src, dst, adj=adj)
            boundary["hops"] = len(route) - 1
            boundary["inter_rack"] = src // 256 != dst // 256

    wave = [templates[stage["tmpl_key"]] for stage in stages if stage["dp_rank"] == 0]
    predicted = [template["run_cycles"] or template["schedule_end"] for template in wave]
    topo_file = artifact_dir / "topology.json"
    topo_file.write_text(json.dumps(topology))
    data = {
        "version": 1,
        "contract_version": "0.2" if plan.get('execution_kind') == 'tensor' or plan.get('required_capabilities') else "0.1",
        "profile": compiled["profile"], "topology": record(topo_file),
        "artifacts": artifacts,
        "model_id": model_id, "vocab_size": vocab_size, "layers": layers, "dp_replicas": ranks,
        "executes": plan.get("executes", ["decoder_layer", "final_norm", "vocab_argmax" if output_mode == "greedy_id"
                                        else "lm_head"]),
        "input_mode": plan.get("input_mode", "hidden_states"), "output_mode": output_mode,
        "top_k": plan.get("top_k", 0), "page_size": plan.get("page_size", 16),
        "slots": slots, "state_slots": usable_state_slots, "window": window, "rows": rows, "groups": groups,
        "weight_dtype": weight_dtype, "capacity": plan.get("capacity", {}),
        "templates": templates, "stages": stages, "boundaries": boundaries,
        "timing_summary": {"predicted_cycles": sum(predicted), "bottleneck_cycles": max(predicted),
                           "handoff_cycles": 0, "calibrated": all(template["run_cycles"] for template in wave)},
        "sram_summary": {"total_phys_chips": sum(len(stage["phys_chips"]) for stage in stages),
                         "dp_chips": topology["chips"], "racks_used": sorted({r for s in stages for r in s["rack_ids"]}),
                         "dedup_ratio": len(stages) / len(templates)},
    }
    if plan.get("execution_kind") == "tensor":
        data.update(execution_kind="tensor", tensor_signature=plan["tensor_signature"])
    if "required_capabilities" in plan:
        data['required_capabilities'] = list(plan['required_capabilities'])
    if 'checkpoint_identity' in plan:
        identity = plan['checkpoint_identity']
        if not isinstance(identity, str) or not re.fullmatch('[0-9a-f]{64}', identity):
            raise ValueError('checkpoint_identity must be a SHA-256 digest')
        data['checkpoint_identity'] = identity
    if weight_dtype == 'w4a8':
        from tspc.quantization import QuantizationSpec
        descriptor = QuantizationSpec.from_json(plan.get('quantization'))
        data['quantization'] = descriptor.to_json()
        data['contract_version'] = '0.2'
        capability = f'quantized_w4a8_v{descriptor.version}'
        data['required_capabilities'] = sorted(set(data.get('required_capabilities', [])) | {capability})
    if data.get('execution_kind') == 'tensor':
        # Catch missing arguments or return positions while auto compilation
        # can still choose the graph ABI, before publishing a deployment.
        from tspc._tensor_contract import validate_tensor_ports
        for rank in range(ranks):
            validate_tensor_ports(data, rank)
    if not publish:
        return data
    path = root / "deployment.json"
    _write_json_atomic(path, data)
    return path
