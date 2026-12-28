"""Standalone native vector_abi v1..v4 runtime codec and signature validator.

This module MUST NOT import onnx, mlir, torch, or compiler frontend/search modules so
runtime processes (`import tspc.deployment, tspc.session, tspc.variants`) remain isolated.
"""

import base64
from hashlib import sha256
import math

import numpy as np

STANDARD_DTYPES = {
    "f32": np.float32,
    "f16": np.float16,
    "f64": np.float64,
    "i32": np.int32,
    "i64": np.int64,
    "i1": np.bool_,
    "i8": np.int8,
    "i16": np.int16,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
}

COMPACT = {
    "i2": ("int2", 2),
    "u2": ("uint2", 2),
    "i4": ("int4", 4),
    "u4": ("uint4", 4),
    "f4E2M1FN": ("float4_e2m1fn", 4),
    "f8E4M3FN": ("float8_e4m3fn", 8),
    "f8E4M3FNUZ": ("float8_e4m3fnuz", 8),
    "f8E5M2": ("float8_e5m2", 8),
    "f8E5M2FNUZ": ("float8_e5m2fnuz", 8),
    "f8E8M0FNU": ("float8_e8m0fnu", 8),
}

SMALL = (np.int8, np.uint8, np.int16, np.uint16, np.bool_)
WIDE = (np.int64, np.uint64, np.float64)


def _ml_dtypes_dtype(name):
    import importlib
    importlib.import_module("ml_dtypes")  # registers custom numpy dtypes lazily

    return np.dtype(name)


def abi_dtype_to_np(code):
    """Map an ABI element dtype string to a NumPy dtype (or None/object)."""
    if code == "none":
        return None
    if code == "string":
        return np.dtype(object)
    if code in STANDARD_DTYPES:
        return np.dtype(STANDARD_DTYPES[code])
    if code == "bf16":
        return _ml_dtypes_dtype("bfloat16")
    if code in COMPACT:
        return _ml_dtypes_dtype(COMPACT[code][0])
    raise ValueError(f"unsupported vector_abi dtype {code!r}")


def abi_dtype_to_public_name(code):
    """Map an ABI element dtype string to the public deployment dtype name."""
    if code in ("none", "string"):
        return code
    if code in STANDARD_DTYPES:
        return np.dtype(STANDARD_DTYPES[code]).name
    if code == "bf16":
        return "bfloat16"
    if code in COMPACT:
        return COMPACT[code][0]
    raise ValueError(f"unsupported vector_abi dtype {code!r}")


def _walk_tree_node(tree_nodes, pos, total, n_ports, seen_slots, allow_empty_optional=False):
    if pos >= total:
        raise ValueError("truncated vector_abi container tree")
    entry = tree_nodes[pos]
    pos += 1
    if not (isinstance(entry, (list, tuple)) and len(entry) == 3):
        raise ValueError(f"invalid vector_abi tree node: {entry!r}")
    kind, slot, count = entry
    if (
        type(kind) is not int
        or type(slot) is not int
        or not 0 <= slot < n_ports
        or type(count) is not int
        or count < 0
    ):
        raise ValueError(f"invalid vector_abi tree bounds: {entry!r}")
    if slot in seen_slots:
        raise ValueError(f"duplicate vector_abi tree slot {slot}")
    seen_slots.add(slot)
    if kind == 0:
        if count != 0:
            raise ValueError(f"leaf tree node expects zero children: {entry!r}")
        return ("leaf", slot, ()), pos
    if kind == 1:
        children = []
        for _ in range(count):
            child, pos = _walk_tree_node(
                tree_nodes, pos, total, n_ports, seen_slots, allow_empty_optional=allow_empty_optional
            )
            children.append(child)
        return ("sequence", slot, tuple(children)), pos
    if kind == 2:
        if allow_empty_optional:
            if count == 0:
                return ("optional", slot, ()), pos
            if count != 1:
                raise ValueError(f"optional tree node expects zero or one child: {entry!r}")
        elif count != 1:
            raise ValueError(f"optional tree node expects one child: {entry!r}")
        child, pos = _walk_tree_node(
            tree_nodes, pos, total, n_ports, seen_slots, allow_empty_optional=allow_empty_optional
        )
        return ("optional", slot, (child,)), pos
    raise ValueError(f"unknown vector_abi tree node kind {kind!r}")


def parse_tree(tree_nodes, port_types, *, allow_empty_optional=False):
    """Parse pre-order ABI container trees into nested `(kind, slot, children)` nodes."""
    n_ports = len(port_types)
    if tree_nodes is None:
        return [("leaf", i, ()) for i in range(n_ports)]
    if not isinstance(tree_nodes, (list, tuple)):
        raise ValueError(f"invalid vector_abi container tree: {tree_nodes!r}")
    pos = 0
    total = len(tree_nodes)
    roots = []
    seen_slots = set()
    while pos < total:
        node, pos = _walk_tree_node(
            tree_nodes, pos, total, n_ports, seen_slots, allow_empty_optional=allow_empty_optional
        )
        roots.append(node)
    if pos != total:
        raise ValueError("trailing nodes in vector_abi container tree")
    if len(seen_slots) != n_ports:
        missing = sorted(set(range(n_ports)) - seen_slots)
        raise ValueError(f"vector_abi container tree missing ports: {missing}")
    return roots


def _validate_explicit_names(names, expected_count, direction, *, label=None):
    """Validate a caller-supplied complete list of unique nonempty port names."""
    tag = direction if label is None else label
    if isinstance(names, (str, bytes, bytearray)):
        raise ValueError(f"invalid {tag} names")
    try:
        items = list(names)
    except TypeError as exc:
        raise ValueError(f"invalid {tag} names") from exc
    if len(items) != expected_count:
        raise ValueError(f"{tag} name count {len(items)} != {expected_count}")
    seen = set()
    for name in items:
        if type(name) is not str or not name:
            raise ValueError(f"invalid {tag} port name {name!r}")
        if name in seen:
            raise ValueError(f"duplicate {tag} port name {name!r}")
        seen.add(name)
    return tuple(items)


def _resolve_root_names(roots, port_types, direction):
    """Resolve unique public root names with all explicit root names reserved up front."""
    prefix = "input" if direction == "inputs" else "output"
    reserved = set()
    explicit = []
    for node in roots:
        port = port_types[node[1]]
        if "name" in port and port["name"] is not None:
            raw = port["name"]
            if type(raw) is not str or not raw:
                raise ValueError(f"invalid {direction} port name {raw!r}")
            if raw in reserved:
                raise ValueError(f"duplicate {direction} port name {raw!r}")
            reserved.add(raw)
            explicit.append(raw)
        else:
            explicit.append(None)
    resolved = []
    for root_idx, raw in enumerate(explicit):
        if raw is not None:
            resolved.append(raw)
            continue
        base = f"{prefix}_{root_idx}"
        candidate = base
        suffix = 1
        while candidate in reserved:
            candidate = f"{base}_{suffix}"
            suffix += 1
        reserved.add(candidate)
        resolved.append(candidate)
    return resolved


def _public_root_nodes(abi, direction, *, include_weights=False, hidden=None):
    types_key = "input_types" if direction == "inputs" else "output_types"
    tree_key = "input_tree" if direction == "inputs" else "output_tree"
    port_types = abi[types_key]
    roots = parse_tree(abi.get(tree_key), port_types, allow_empty_optional=(direction == "outputs"))
    resolved_names = _resolve_root_names(roots, port_types, direction)
    visible = []
    for root_idx, (name, node) in enumerate(zip(resolved_names, roots, strict=True)):
        slot = node[1]
        port = port_types[slot]
        if direction == "inputs":
            role = port.get("role", "data")
            if role == "weight" and not include_weights:
                continue
            if hidden is not None and name in hidden:
                continue
        visible.append((root_idx, name, port, node))
    return visible


def public_ports(abi, direction, *, names=None, include_weights=False, hidden=None):
    """Build canonical public input or output port descriptors from `vector_abi`."""
    if direction not in ("inputs", "outputs"):
        raise ValueError(f"invalid port direction {direction!r}")
    visible = _public_root_nodes(abi, direction, include_weights=include_weights, hidden=hidden)
    override_names = (
        _validate_explicit_names(names, len(visible), direction) if names is not None else None
    )
    ports = []
    for vis_idx, (_, default_name, port, node) in enumerate(visible):
        kind = node[0]
        name = override_names[vis_idx] if override_names is not None else default_name
        if kind == "leaf":
            item = {
                "name": name,
                "shape": list(port["shape"]),
                "dtype": abi_dtype_to_public_name(port["dtype"]),
            }
            if "extents" in port or "capacity" in port:
                item["dynamic"] = True
                if "capacity" in port:
                    item["capacity"] = port["capacity"]
                if any(ax == -1 for ax, _, _ in port.get("extents", ())):
                    item["unranked"] = True
            if "string_capacity" in port:
                item["string_capacity"] = port["string_capacity"]
            ports.append(item)
        else:
            item = {
                "name": name,
                "shape": [],
                "dtype": kind,
                "container": kind,
            }
            if kind == "sequence":
                item["capacity"] = len(node[2])
            ports.append(item)
    return ports


def _validate_leaf_value(name, val, port, port_types):
    code = port["dtype"]
    if code == "none":
        if val is not None:
            raise ValueError(f"invalid input {name}: expected None")
        return None
    if code == "string":
        arr = np.asarray(val, dtype=object)
    else:
        if not isinstance(val, np.ndarray):
            raise ValueError(f"invalid input {name}")
        expected_dt = abi_dtype_to_np(code)
        if val.dtype != expected_dt:
            raise ValueError(f"invalid input {name}: expected {expected_dt}, got {val.dtype}")
        arr = val.copy(order="C")

    extents = port.get("extents", ())
    unranked = any(ax == -1 for ax, _, _ in extents)
    if unranked:
        max_rank = sum(1 for ax, _, _ in extents if ax >= 0)
        if arr.ndim > max_rank:
            raise ValueError(f"invalid input {name}: rank {arr.ndim} exceeds {max_rank}")
    else:
        expected_shape = port["shape"]
        if arr.ndim != len(expected_shape):
            raise ValueError(f"invalid input {name}: shape {arr.shape} vs {expected_shape}")
        for actual_dim, spec_dim in zip(arr.shape, expected_shape, strict=True):
            if spec_dim != -1 and actual_dim != spec_dim:
                raise ValueError(f"invalid input {name}: shape {arr.shape} vs {expected_shape}")

    if "capacity" in port and arr.size > port["capacity"]:
        raise ValueError(
            f"invalid input {name}: size {arr.size} exceeds capacity {port['capacity']}; "
            "compile with a larger element_capacity"
        )

    if code == "string":
        str_cap = port["string_capacity"]
        # Snapshot into a fresh C-contiguous object array of immutable cells so caller
        # mutations to the outer ndarray or inner bytearray cells cannot change the
        # admitted value, capacity check, journal key, or encoded payload.
        snapshot = np.empty(arr.shape, dtype=object)
        for idx, item in enumerate(arr.ravel(order="C")):
            if isinstance(item, (bytes, bytearray, np.bytes_)):
                cell = bytes(item)
                raw = cell
            else:
                cell = str(item)
                raw = cell.encode("utf-8")
            if len(raw) > str_cap:
                raise ValueError(
                    f"invalid input {name}: string length {len(raw)} exceeds capacity {str_cap}"
                )
            snapshot.flat[idx] = cell
        return snapshot
    return arr


def _validate_node(name, val, node, port_types):
    kind, slot, children = node
    port = port_types[slot]
    if kind == "leaf":
        return _validate_leaf_value(name, val, port, port_types)
    if kind == "optional":
        if val is None:
            return None
        return _validate_node(name, val, children[0], port_types)
    if kind == "sequence":
        if not isinstance(val, (list, tuple)):
            raise ValueError(f"invalid sequence input {name}")
        if len(val) > len(children):
            raise ValueError(
                f"invalid sequence input {name}: length {len(val)} exceeds capacity {len(children)}; "
                "compile with a larger sequence_capacity"
            )
        return [_validate_node(name, item, child, port_types) for item, child in zip(val, children)]
    raise ValueError(f"unknown input kind {kind}")


def validate_feeds(abi, feed, *, hidden=None):
    """Validate public runtime feeds against `vector_abi` and return isolated copies."""
    if not isinstance(feed, dict):
        raise ValueError("inputs must be a dictionary")
    port_types = abi["input_types"]
    visible = _public_root_nodes(abi, "inputs", include_weights=False, hidden=hidden)
    expected_names = {name for _, name, _, _ in visible}
    if set(feed) != expected_names:
        raise ValueError("input names differ from deployment")
    out = {}
    for _, name, _, node in visible:
        out[name] = _validate_node(name, feed[name], node, port_types)
    return out


def _zero_leaf(port):
    code = port["dtype"]
    if code == "none":
        return None
    extents = port.get("extents", ())
    if any(ax == -1 for ax, _, _ in extents):
        shape = (0,)
    else:
        shape = tuple(0 if d == -1 else d for d in port["shape"])
    if code == "string":
        return np.full(shape, "", dtype=object)
    return np.zeros(shape, abi_dtype_to_np(code))


def zeros_feeds(abi, *, hidden=None):
    """Generate structurally valid zero/empty public runtime feeds for `vector_abi`."""
    port_types = abi["input_types"]
    visible = _public_root_nodes(abi, "inputs", include_weights=False, hidden=hidden)
    feeds = {}
    for _, name, _, node in visible:
        kind, slot, _ = node
        if kind == "optional":
            feeds[name] = None
        elif kind == "sequence":
            feeds[name] = []
        else:
            feeds[name] = _zero_leaf(port_types[slot])
    return feeds


def _placeholder_leaf(port):
    code = port["dtype"]
    if code == "none":
        return None, (0, ())
    extents = port.get("extents", ())
    unranked = any(ax == -1 for ax, _, _ in extents)
    shape = (0,) if unranked else tuple(0 if d == -1 else d for d in port["shape"])
    if code == "string":
        return np.full(shape, "", dtype=object), (0 if unranked else len(shape), () if unranked else shape)
    arr = np.zeros(shape, abi_dtype_to_np(code))
    return arr, (0 if unranked else arr.ndim, () if unranked else arr.shape)


def _to_utf8_bytes(item):
    return bytes(item) if isinstance(item, (bytes, bytearray, np.bytes_)) else str(item).encode("utf-8")


def _flatten_input_node(node, val, active, input_types, slot_vals, overrides):
    kind, slot, children = node
    port = input_types[slot]
    if kind == "optional":
        present = active and (val is not None)
        slot_vals[slot] = np.array([int(present)], dtype=np.int64)
        _flatten_input_node(
            children[0], val if present else None, present, input_types, slot_vals, overrides
        )
        return
    if kind == "sequence":
        seq_len = len(val) if (active and val is not None) else 0
        slot_vals[slot] = np.array([seq_len], dtype=np.int64)
        for idx, child in enumerate(children):
            item_active = active and (idx < seq_len)
            _flatten_input_node(
                child,
                val[idx] if item_active else None,
                item_active,
                input_types,
                slot_vals,
                overrides,
            )
        return
    if port["dtype"] == "none":
        slot_vals[slot] = None
        return
    if active and val is not None:
        arr = np.asarray(
            val, dtype=object if port["dtype"] == "string" else abi_dtype_to_np(port["dtype"])
        )
        slot_vals[slot] = arr
        if port.get("extents"):
            overrides[slot] = (arr.ndim, arr.shape)
    else:
        arr, ext = _placeholder_leaf(port)
        slot_vals[slot] = arr
        if port.get("extents"):
            overrides[slot] = ext


def encode_inputs(abi, runtime_feeds, *, embedded_weights=None, hidden_values=None, random_seed=None,
                  resident=None, initialize=False):
    """Pack validated public feeds + embedded weights into 1D `lanes`-element argument vectors.

    The inputs named in `resident` stay on the device. They get no vectors, or, to `initialize` them, only they do.
    """
    lanes = abi["lanes"]
    input_types = abi["input_types"]
    _slot_uses(abi, "inputs")
    roots = parse_tree(abi.get("input_tree"), input_types)
    root_names = _resolve_root_names(roots, input_types, "inputs")
    weights = embedded_weights or {}
    hidden = hidden_values or {}

    slot_vals = {}
    overrides = {}
    root_name_map = {}
    for name, node in zip(root_names, roots, strict=True):
        slot = node[1]
        port = input_types[slot]
        root_name_map[slot] = (name, port.get("role", "data"))

    def _collect_slots(n, out):
        out.add(n[1])
        for child in n[2]:
            _collect_slots(child, out)

    absent = set()
    for node in roots:
        slot = node[1]
        name, role = root_name_map[slot]
        if resident is not None and (name in resident) != initialize:
            _collect_slots(node, absent)
            continue
        if role == "weight":
            if name not in weights:
                raise ValueError(f"missing embedded weight {name!r}")
            val = weights[name]
        elif name in hidden:
            val = hidden[name]
        else:
            if name not in runtime_feeds:
                raise ValueError(f"missing runtime input {name!r}")
            val = runtime_feeds[name]
        _flatten_input_node(node, val, True, input_types, slot_vals, overrides)

    str_bufs = {}
    for slot, port in enumerate(input_types):
        if port.get("dtype") == "string" and slot in slot_vals:
            str_cap = port["string_capacity"]
            arr = np.asarray(slot_vals[slot], dtype=object)
            cap = port.get("capacity", arr.size)
            byte_buf = np.zeros(cap * str_cap, dtype=np.int32)
            len_buf = np.zeros(cap, dtype=np.int32)
            for idx, item in enumerate(arr.reshape(-1)):
                raw = _to_utf8_bytes(item)
                if len(raw) > str_cap:
                    raise ValueError(f"string length {len(raw)} exceeds capacity {str_cap}")
                if raw:
                    byte_buf[idx * str_cap : idx * str_cap + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
                len_buf[idx] = len(raw)
            str_bufs[slot] = (byte_buf, len_buf)

    arg_vectors = {}
    for i, binding in enumerate(abi["inputs"]):
        slot, start, valid = binding[:3]
        if slot in absent:
            continue
        if slot in str_bufs:
            value = str_bufs[slot][binding[3]]
        else:
            value = slot_vals[slot]
            if value.dtype.name in (v[0] for v in COMPACT.values()):
                value = value.astype(np.int32) if value.dtype.name.startswith("int") else value.view(np.uint8)
            if value.dtype.name == "bfloat16":
                value = value.view(np.uint16)
            if value.dtype in SMALL:
                value = value.astype(np.int32)
            elif value.dtype == np.uint32:
                value = value.view(np.int32)
            elif value.dtype in WIDE:
                value = np.ascontiguousarray(value).reshape(-1).view(np.int32).reshape(-1, 2)[:, binding[3]]
        data = np.zeros(lanes, dtype=value.dtype)
        flat = np.ascontiguousarray(value).reshape(-1)
        if start < flat.size:
            part = flat[start : start + valid]
            data[: part.size] = part
        arg_vectors[i] = data

    for slot, port in enumerate(input_types):
        extents = port.get("extents")
        if not extents or slot not in overrides:
            continue
        actual_rank, actual_dims = overrides[slot]
        for axis, lo_idx, hi_idx in extents:
            val = actual_rank if axis == -1 else (actual_dims[axis] if 0 <= axis < len(actual_dims) else 0)
            u64 = int(val) & 0xFFFFFFFFFFFFFFFF
            for word_idx, w_val in ((lo_idx, u64 & 0xFFFFFFFF), (hi_idx, u64 >> 32)):
                vec = np.zeros(lanes, dtype=np.int32)
                vec[0] = np.uint32(w_val).view(np.int32)
                arg_vectors[word_idx] = vec

    if "random_seed" in abi and not initialize:
        seed_idx = abi["random_seed"]["arg"]
        lane = abi["random_seed"].get("lane", 0)
        seed_val = 0 if random_seed is None else int(random_seed)
        vec = np.zeros(lanes, dtype=np.int32)
        vec[lane] = np.uint32(seed_val).view(np.int32)
        arg_vectors[seed_idx] = vec

    return arg_vectors


def _read_i64_extent(read_slot_fn, lo_idx, hi_idx):
    lo_val = int(read_slot_fn(lo_idx, np.uint32)[0])
    hi_val = int(read_slot_fn(hi_idx, np.uint32)[0])
    raw = lo_val + (hi_val << 32)
    return raw - (1 << 64) if raw >= (1 << 63) else raw


def _read_output_dimensions(port, read_slot_fn):
    ext_list = port.get("extents", ())
    if any(ax == -1 for ax, _, _ in ext_list):
        rank_pair = next((lo, hi) for ax, lo, hi in ext_list if ax == -1)
        out_rank = _read_i64_extent(read_slot_fn, *rank_pair)
        dim_map = {ax: (lo, hi) for ax, lo, hi in ext_list if ax >= 0}
        if out_rank < 0 or out_rank > len(dim_map):
            raise RuntimeError(f"out-of-range unranked output rank {out_rank}")
        return [_read_i64_extent(read_slot_fn, *dim_map[ax]) for ax in range(out_rank)]
    sizes = list(port["shape"])
    for ax, lo, hi in ext_list:
        sizes[ax] = _read_i64_extent(read_slot_fn, lo, hi)
    return sizes


def _build_output_value(node, output_types, bufs, read_slot_fn):
    kind, slot, children = node
    port = output_types[slot]
    if kind == "optional":
        tag = int(bufs[slot].reshape(-1)[0])
        if tag not in (0, 1):
            raise RuntimeError(f"optional output tag {tag} out of bounds {{0, 1}}")
        if tag == 1:
            if not children:
                raise RuntimeError(
                    f"optional output slot {slot} has tag 1 with zero allocated children"
                )
            return _build_output_value(children[0], output_types, bufs, read_slot_fn)
        return None
    if kind == "sequence":
        length = int(bufs[slot].reshape(-1)[0])
        if not 0 <= length <= len(children):
            raise RuntimeError(f"sequence output length {length} out of bounds [0, {len(children)}]")
        return [
            _build_output_value(children[i], output_types, bufs, read_slot_fn)
            for i in range(length)
        ]
    if port["dtype"] == "none":
        return None
    dims = _read_output_dimensions(port, read_slot_fn)
    if any(d < 0 for d in dims):
        raise RuntimeError(f"negative runtime dimension {dims} on output slot {slot}")
    need = math.prod(dims)
    if port["dtype"] == "string":
        str_cap = port["string_capacity"]
        byte_buf, len_buf = bufs[slot]
        if need > len_buf.size:
            raise RuntimeError(f"output string size {need} exceeds capacity {len_buf.size}")
        decoded = []
        for idx in range(need):
            slen = int(len_buf[idx])
            if not 0 <= slen <= str_cap:
                raise RuntimeError(f"string length {slen} out of bounds [0, {str_cap}]")
            row = byte_buf[idx * str_cap : (idx + 1) * str_cap]
            if not np.all((row >= 0) & (row <= 255)):
                raise RuntimeError("noncanonical string byte")
            raw = bytes(row[:slen].astype(np.uint8))
            try:
                decoded.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                decoded.append(raw)
        return np.asarray(decoded, dtype=object).reshape(dims)
    arr = bufs[slot]
    if need > arr.size:
        raise RuntimeError(f"output element count {need} exceeds capacity {arr.size}")
    return arr[:need].reshape(dims).copy()


def decode_outputs(abi, read_slot_fn, *, output_names=None, check_status=True):
    """Decode native result buffers using `vector_abi` and reconstruct public outputs.

    A status that is not zero is a fault of the request, for example an index that is out of range. The program ran to
    its end, so the device can take the next request. Resident state keeps its old value, because the program commits new
    state only with a status of zero.
    """
    from .faults import DeviceFault

    output_types = abi["output_types"]
    _slot_uses(abi, "outputs")
    roots = parse_tree(abi.get("output_tree"), output_types, allow_empty_optional=True)
    resolved_names = _resolve_root_names(roots, output_types, "outputs")
    final_names = (
        _validate_explicit_names(output_names, len(roots), "outputs", label="output")
        if output_names is not None
        else resolved_names
    )
    if "status" in abi:
        st_spec = abi["status"]
        st_vec = read_slot_fn(st_spec["result"], np.int32)
        status = int(st_vec[st_spec.get("lane", 0)])
        if status != 0:
            if check_status:
                rev_codes = {v: k for k, v in st_spec.get("codes", {}).items()}
                label = rev_codes.get(status, str(status))
                raise DeviceFault(
                    "EXECUTION_FAILED",
                    f"native execution status {status} ({label})",
                    scope="request",
                    recoverable=True,
                    pre_side_effect=True,
                )
            return {}, status
    else:
        status = 0

    bufs = []
    for port in output_types:
        code = port["dtype"]
        if code == "none":
            bufs.append(None)
            continue
        cap = port["capacity"] if "capacity" in port else math.prod(port["shape"])
        if code == "string":
            str_cap = port["string_capacity"]
            bufs.append((np.zeros(cap * str_cap, dtype=np.int32), np.zeros(cap, dtype=np.int32)))
        else:
            bufs.append(np.zeros(cap, dtype=abi_dtype_to_np(code)))

    for out_idx, binding in enumerate(abi["outputs"]):
        slot, start, valid = binding[:3]
        port = output_types[slot]
        code = port["dtype"]
        if code == "string":
            data = read_slot_fn(out_idx, np.int32)[:valid]
            bufs[slot][binding[3]][start : start + valid] = data
            continue
        target = bufs[slot][start : start + valid]
        if code in COMPACT:
            width = COMPACT[code][1]
            lo = -(1 << (width - 1)) if COMPACT[code][0].startswith("int") else 0
            data = read_slot_fn(out_idx, np.int32)[:valid]
            if not np.all((data >= lo) & (data < lo + (1 << width))):
                raise RuntimeError(f"noncanonical compact word on output slot {slot}")
            target.view(np.uint8)[:] = data & ((1 << width) - 1)
            continue
        if code == "bf16":
            data = read_slot_fn(out_idx, np.int32)[:valid]
            if not np.all((data >= 0) & (data <= 0xFFFF)):
                raise RuntimeError(f"noncanonical bfloat16 word on output slot {slot}")
            target.view(np.uint16)[:] = data
            continue
        if target.dtype == np.uint32:
            target.view(np.int32)[:] = read_slot_fn(out_idx, np.int32)[:valid]
            continue
        if target.dtype in WIDE:
            target.view(np.int32).reshape(-1, 2)[:, binding[3]] = read_slot_fn(out_idx, np.int32)[:valid]
            continue
        read_dt = np.int32 if target.dtype in SMALL else target.dtype
        data = read_slot_fn(out_idx, read_dt)[:valid]
        if target.dtype == np.bool_ and not np.all((data == 0) | (data == 1)):
            raise RuntimeError(f"invalid Boolean encoding on output slot {slot}")
        if target.dtype in SMALL and not np.array_equal(data, data.astype(target.dtype).astype(np.int32)):
            raise RuntimeError(f"noncanonical narrow word on output slot {slot}")
        target[:] = data

    outputs = {}
    for name, node in zip(final_names, roots, strict=True):
        outputs[name] = _build_output_value(node, output_types, bufs, read_slot_fn)
    return outputs, status


def encode_embedded_weights(weights):
    """Serialize explicit runtime weight arrays into canonical deployment payload fields."""
    if not weights:
        return {}, {}
    encoded = {}
    digests = {}
    for name in sorted(weights):
        arr = np.asarray(weights[name], order="C")  # ascontiguousarray would make a scalar one-dimensional
        raw = arr.tobytes(order="C")
        encoded[name] = {
            "shape": list(arr.shape),
            "dtype": arr.dtype.name,
            "data": base64.b64encode(raw).decode("ascii"),
        }
        digests[name] = sha256(raw).hexdigest()
    return encoded, digests


def decode_embedded_weights(record):
    """Decode validated embedded weight tensors from a deployment record."""
    weights_meta = record.get("weights") or {}
    out = {}
    for name, item in weights_meta.items():
        raw = base64.b64decode(item["data"], validate=True)
        arr = np.frombuffer(raw, dtype=np.dtype(item["dtype"])).reshape(item["shape"]).copy()
        out[name] = arr
    return out


def defaults_value_digest(items):
    """Canonical SHA-256 over deployment default payloads (name, dtype, shape, raw/string digest)."""
    h = sha256(b"opentsp.default-values.v1")

    def feed(s):
        b = str(s).encode("utf-8")
        h.update(f"{len(b)}:".encode("ascii"))
        h.update(b)

    for name in sorted(items):
        item = items[name]
        feed(name)
        feed(item["dtype"])
        feed(",".join(str(d) for d in item["shape"]))
        if item["dtype"] == "string":
            sh = sha256(b"opentsp.strings.v1")
            for sv in item["strings"]:
                sb = sv.encode("utf-8")
                sh.update(f"{len(sb)}:".encode("ascii"))
                sh.update(sb)
            feed(sh.hexdigest())
        else:
            feed(sha256(base64.b64decode(item["data"], validate=True)).hexdigest())
    return h.hexdigest()


def _is_hex64(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def decode_defaults(record):
    """Decode and strictly verify input default values against ports, vector_abi, and plan digest."""
    ports = {port["name"]: port for port in record["inputs"]}
    plan = record.get("plan")
    is_plan_dict = isinstance(plan, dict)
    has_digest_key = is_plan_dict and "defaults_digest" in plan
    expected_digest = plan.get("defaults_digest") if has_digest_key else None
    if has_digest_key and not _is_hex64(expected_digest):
        raise ValueError("invalid plan defaults_digest")
    has_key = "defaults" in record
    if not has_key:
        if has_digest_key:
            raise ValueError("missing defaults for plan defaults_digest")
        return {}
    items = record["defaults"]
    if not isinstance(items, dict) or not items:
        raise ValueError("invalid input defaults")
    is_extracted_program = isinstance(record.get("program"), dict) and is_plan_dict and "kind" not in plan
    if not has_digest_key and (
        (is_plan_dict and plan.get("kind") == "native-ir0-ir4")
        or is_extracted_program
        or record.get("route") in ("kernel", "compatibility", "linked")
    ):
        raise ValueError("unexpected input defaults without plan defaults_digest")
    abi_by_name = {}
    if isinstance(record.get("vector_abi"), dict):
        vabi = record["vector_abi"]
        in_types = vabi.get("input_types", ())
        if isinstance(in_types, (list, tuple)):
            in_roots = parse_tree(vabi.get("input_tree"), in_types)
            in_names = _resolve_root_names(in_roots, in_types, "inputs")
            for name, node in zip(in_names, in_roots, strict=True):
                abi_by_name[name] = in_types[node[1]]
    out = {}
    for name, item in items.items():
        port = ports.get(name)
        if port is None or not isinstance(item, dict) or item.get("dtype") != port.get("dtype"):
            raise ValueError(f"input default without a port: {name}")
        abi_port = abi_by_name.get(name)
        if abi_port is not None:
            if abi_port.get("role") == "weight":
                raise ValueError(f"input default targets weight port: {name}")
            if abi_port.get("role") not in (None, "data", "state"):
                raise ValueError(f"input default targets invalid port role: {name}")
            if abi_dtype_to_public_name(abi_port["dtype"]) != item["dtype"]:
                raise ValueError(f"input default dtype disagrees with vector_abi: {name}")
        shape = item.get("shape")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"input default has an invalid shape: {name}")
        if len(shape) != len(port["shape"]) or any(d not in (-1, n) for d, n in zip(port["shape"], shape)):
            raise ValueError(f"input default has another shape than its port: {name}")
        if "capacity" in port and math.prod(shape) > port["capacity"]:
            raise ValueError(f"input default exceeds port capacity: {name}")
        if item["dtype"] == "string":
            if set(item) != {"shape", "dtype", "strings"}:
                raise ValueError(f"invalid input default fields: {name}")
            strings = item["strings"]
            if not isinstance(strings, list) or not all(isinstance(x, str) for x in strings):
                raise ValueError(f"input default has invalid string payload: {name}")
            if len(strings) != math.prod(shape):
                raise ValueError(f"input default has another size than its port: {name}")
            str_cap = port.get("string_capacity")
            if str_cap is not None and any(len(s.encode("utf-8")) > str_cap for s in strings):
                raise ValueError(f"input default string exceeds capacity: {name}")
            out[name] = np.asarray(strings, dtype=object).reshape(shape).copy()
        else:
            if set(item) != {"shape", "dtype", "data"}:
                raise ValueError(f"invalid input default fields: {name}")
            data = item["data"]
            if not isinstance(data, str):
                raise ValueError(f"input default has invalid payload: {name}")
            raw = base64.b64decode(data, validate=True)
            item_size = 2 if item["dtype"] == "bfloat16" else (1 if item["dtype"].startswith("float8_") else np.dtype(item["dtype"]).itemsize)
            if len(raw) != math.prod(shape) * item_size:
                raise ValueError(f"input default has another size than its port: {name}")
            out[name] = np.frombuffer(raw, dtype=abi_dtype_to_np(abi_port["dtype"]) if abi_port else np.dtype(item["dtype"])).reshape(shape).copy()
    if has_digest_key and defaults_value_digest(items) != expected_digest:
        raise ValueError("input default payload disagrees with plan defaults_digest")
    return out


def verify_embedded_weights(record, abi):
    """Verify embedded weight payloads and digests match weight ports in `vector_abi`."""
    input_types = abi["input_types"]
    in_roots = parse_tree(abi.get("input_tree"), input_types)
    in_names = _resolve_root_names(in_roots, input_types, "inputs")
    expected_ports = {
        name: input_types[node[1]]
        for name, node in zip(in_names, in_roots, strict=True)
        if input_types[node[1]].get("role") == "weight"
    }
    weights_meta = record.get("weights")
    weight_digests = record.get("weight_digests")
    if not expected_ports:
        if weights_meta or weight_digests:
            raise ValueError("unexpected embedded weights")
        return
    if not isinstance(weights_meta, dict) or not isinstance(weight_digests, dict):
        raise ValueError("missing embedded weights metadata")
    if set(weights_meta) != set(expected_ports) or set(weight_digests) != set(expected_ports):
        raise ValueError("embedded weights differ from ABI weight ports")
    for name, port in expected_ports.items():
        item = weights_meta[name]
        exp_shape = list(port["shape"])
        exp_dt_name = abi_dtype_to_public_name(port["dtype"])
        if item.get("shape") != exp_shape or item.get("dtype") != exp_dt_name:
            raise ValueError(f"embedded weight signature mismatch for {name}")
        raw = base64.b64decode(item["data"], validate=True)
        np_dt = abi_dtype_to_np(port["dtype"])
        expected_len = math.prod(exp_shape) * np_dt.itemsize
        if len(raw) != expected_len:
            raise ValueError(f"embedded weight byte size mismatch for {name}")
        if sha256(raw).hexdigest() != weight_digests[name]:
            raise ValueError(f"embedded weight digest mismatch for {name}")


def _port_word_sizes(port, *, split=False):
    code = port["dtype"]
    if code == "none":
        return ()
    cap = port["capacity"] if "capacity" in port else math.prod(port["shape"])
    if type(cap) is not int or cap < 0:
        raise ValueError("vector_abi port capacity must be a nonnegative int")
    if code == "string":
        str_cap = port["string_capacity"]
        if type(str_cap) is not int or str_cap < 0:
            raise ValueError("vector_abi string_capacity must be a nonnegative int")
        return ((0, cap * str_cap), (1, cap))
    np_dt = abi_dtype_to_np(code)
    if np_dt in WIDE:
        return ((0, cap), (1, cap))
    return ((0, cap),) if split else ((None, cap),)


def _validate_lane_intervals(abi, direction):
    """Ensure vector bindings partition every nonempty port/word exactly once within `lanes`."""
    kinds, vectors = ("input_types", "inputs") if direction == "inputs" else ("output_types", "outputs")
    lanes = abi.get("lanes")
    if type(lanes) is not int or lanes <= 0:
        raise ValueError("vector_abi lanes must be a positive int")
    version = abi.get("version")
    split = type(version) is int and version in (2, 3, 4)
    port_types = abi[kinds]
    expected_words = {}
    intervals = {}
    for port_idx, spec in enumerate(port_types):
        for word_key, size in _port_word_sizes(spec, split=split):
            expected_words[(port_idx, word_key)] = size
            intervals[(port_idx, word_key)] = []
    for binding in abi[vectors]:
        if not isinstance(binding, (list, tuple)) or len(binding) not in (3, 4):
            raise ValueError("vector_abi binding must have 3 or 4 entries")
        if any(type(v) is not int for v in binding):
            raise ValueError("vector_abi binding entries must be exact ints")
        slot, start, count = binding[:3]
        if not 0 <= slot < len(port_types):
            raise ValueError("vector_abi binding references invalid port")
        word_key = binding[3] if len(binding) == 4 else None
        if (slot, word_key) not in expected_words:
            raise ValueError("vector_abi binding word does not match port dtype")
        size = expected_words[(slot, word_key)]
        if count <= 0 or count > lanes or start < 0 or start + count > size:
            raise ValueError("vector_abi binding lane interval out of bounds")
        intervals[(slot, word_key)].append((start, start + count))
    for key, size in expected_words.items():
        spans = sorted(intervals[key])
        cursor = 0
        for lo, hi in spans:
            if lo != cursor:
                raise ValueError("vector_abi binding intervals have a gap or overlap")
            cursor = hi
        if cursor != size:
            raise ValueError("vector_abi binding intervals do not cover port")


def _slot_uses(abi, direction):
    """Name what every argument or result vector of the program holds, in the order of the compiled signature."""
    kinds, vectors = ("input_types", "inputs") if direction == "inputs" else ("output_types", "outputs")
    _validate_lane_intervals(abi, direction)
    slots = {
        i: dict(port=binding[0], start=binding[1], count=binding[2], word=list(binding[3:]))
        for i, binding in enumerate(abi[vectors])
    }

    def claim(index, use):
        if type(index) is not int or index in slots:
            raise ValueError("vector_abi names one vector twice")
        slots[index] = use

    for port, spec in enumerate(abi[kinds]):
        for axis, *words in spec.get("extents", ()):
            for word, index in enumerate(words):
                claim(index, dict(port=port, extent=axis, word=[word]))
    if direction == "inputs" and "random_seed" in abi:
        claim(abi["random_seed"]["arg"], dict(seed=True))
    if direction == "outputs" and "status" in abi:
        claim(abi["status"]["result"], dict(status=True))
    if sorted(slots) != list(range(len(slots))):
        raise ValueError("vector_abi leaves a vector without a meaning")
    return [slots[i] for i in range(len(slots))]


def _slot_homes(manifest, direction, count):
    """List where each argument or result vector lives, as [image or chip, address, slices, type]."""
    homes = [[] for _ in range(count)]

    def add(index, where, entry):
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("manifest names a vector outside the compiled signature")
        home = entry.get("home", entry)
        homes[index].append([where, home["addr"], list(home["slices"]), home["dtype"]])

    if "launches" in manifest:
        key = ("arg_indices", "args") if direction == "inputs" else ("result_indices", "results")
        # A demand-loaded launch can reuse an input home in a later
        # image. Bind these streams by absolute image ordinal. Earlier
        # streams with input-only entry frames use the launch ordinal.
        by_image = any(launch.get("demand_args") for launch in manifest["launches"])
        offset = 0
        for i, launch in enumerate(manifest["launches"]):
            frames = launch.get("images", ())
            span = max(1, len(frames))
            if direction == "inputs" and launch.get("demand_args"):
                for j, frame in enumerate(frames):
                    for arg in frame["args"]:
                        add(launch["arg_indices"][arg["index"]], offset + j, arg)
            else:
                where = offset + (span - 1 if direction == "outputs" else 0) if by_image else i
                for index, entry in zip(launch[key[0]], launch[key[1]], strict=True):
                    add(index, where, entry)
            offset += span
    elif direction == "outputs":
        for index, entry in enumerate(manifest["results"]):
            add(index, entry.get("chip", 0), entry)
    else:
        if "chip" in manifest:
            groups = [(i, chip.get("args", ())) for i, chip in enumerate(manifest["chip"])]
        elif manifest.get("demand_args"):
            groups = [(i, image["args"]) for i, image in enumerate(manifest["images"])]
        else:
            groups = [(0, manifest["args"])]
        for where, entries in groups:
            for entry in entries:
                add(entry["index"], where, entry)
    return homes


def bind_ports(abi, manifest, inputs, outputs):
    """Tie every named public port to the device words that hold it.

    The compiler stores this next to the manifest and admission derives it again, so an exchanged, repeated or
    moved home no longer matches the port that it was compiled for.
    """
    bound = {"inputs": [dict(p) for p in inputs], "outputs": [dict(p) for p in outputs]}
    for direction, kinds in (("inputs", "input_types"), ("outputs", "output_types")):
        uses = _slot_uses(abi, direction)
        homes = _slot_homes(manifest, direction, len(uses))
        vectors = []
        for index, (use, places) in enumerate(zip(uses, homes, strict=True)):
            port = abi[kinds][use["port"]] if "port" in use else {}
            vectors.append(dict(use, index=index, name=port.get("name"), type=port.get("dtype"), homes=places))
        bound[direction + "_vectors"] = vectors
    return bound


def check_argument_homes(bound):
    """Refuse two argument vectors in one device word: the later one would replace the earlier one."""
    owner = {}
    for vector in bound["inputs_vectors"]:
        for where, addr, slices, _ in vector["homes"]:
            for word in ((where, addr, s) for s in slices):
                if owner.setdefault(word, vector["index"]) != vector["index"]:
                    raise ValueError("two arguments share a device home")
