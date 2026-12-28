"""Source import and specialization. No physical rank or instruction choices."""

import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from ._shapes import bind_dimensions
from .contracts import CompilationError, Operation, SemanticProgram, Tensor, digest


def unsupported(reason, **details):
    raise CompilationError("UnsupportedSignature", "import", reason, **details)


@dataclass(frozen=True)
class Region:
    path: Path
    offset: int
    length: int
    shape: tuple
    dtype: str

    def identity(self):
        result = sha256()
        with self.path.open("rb") as f:
            f.seek(self.offset)
            size = self.length
            while size:
                data = f.read(min(1048576, size))
                if not data:
                    raise ValueError("truncated external tensor")
                result.update(data)
                size -= len(data)
        return result.hexdigest()


class TensorStore:
    def __init__(self, root):
        self.root = root
        self._values = {}
        self.hashes = {}
        self._ranges = {}

    def add(self, tensor):
        name = tensor.name
        if not name or name in self._values:
            raise ValueError("missing or duplicate tensor name")
        dt = np.dtype(helper.tensor_dtype_to_np_dtype(tensor.data_type)).newbyteorder("<")
        if tensor.data_type not in (
            T.BOOL,
            T.INT4,
            T.INT8,
            T.UINT8,
            T.INT16,
            T.UINT16,
            T.INT32,
            T.UINT32,
            T.INT64,
            T.UINT64,
            T.FLOAT16,
            T.FLOAT,
            T.DOUBLE,
        ):
            unsupported("non-numeric or packed data", value=name)
        shape = tuple(tensor.dims)
        if tensor.data_location == T.EXTERNAL:
            if self.root is None:
                raise ValueError("external data requires a model path")
            fields = {x.key: x.value for x in tensor.external_data}
            if len(fields) != len(tensor.external_data):
                raise ValueError("duplicate external entry")
            location = fields["location"]
            file = (self.root / location).resolve()
            if Path(location).is_absolute() or not file.is_relative_to(self.root):
                raise ValueError("external tensor outside the model directory")
            offset = int(fields.get("offset", 0))
            length = int(fields.get("length", file.stat().st_size - offset))
            if (
                offset < 0
                or length
                != (
                    (math.prod(shape) + 1) // 2
                    if tensor.data_type == T.INT4
                    else math.prod(shape) * dt.itemsize
                )
                or offset + length > file.stat().st_size
            ):
                raise ValueError("invalid external data range")
            region = Region(
                file, offset, length, shape, "int4" if tensor.data_type == T.INT4 else dt.str
            )
            key = file, offset, length
            if key not in self._ranges:
                self._ranges[key] = region.identity()
            self.hashes[name] = self._ranges[key]
            self._values[name] = region
        else:
            a = numpy_helper.to_array(tensor)
            a.flags.writeable = False
            self._values[name] = a
            self.hashes[name] = sha256(a.tobytes()).hexdigest()

    @property
    def external(self):
        return bool(self._ranges)

    def __contains__(self, name):
        return name in self._values

    def __getitem__(self, name):
        value = self._values[name]
        if isinstance(value, Region):
            if not value.length:
                return np.empty(value.shape, dtype=value.dtype)
            if value.dtype == "int4":
                packed = np.memmap(
                    value.path, dtype=np.uint8, mode="r", offset=value.offset, shape=(value.length,)
                )
                decoded = np.empty(2 * value.length, np.int8)
                decoded[::2] = ((packed & 15).astype(np.int8) ^ 8) - 8
                decoded[1::2] = ((packed >> 4).astype(np.int8) ^ 8) - 8
                return decoded[: math.prod(value.shape)].reshape(value.shape)
            return np.memmap(
                value.path, dtype=value.dtype, mode="r", offset=value.offset, shape=value.shape
            )
        return value

    def read_slice(self, name, offset, size):
        """Read a bounded byte range. External data uses the physical file encoding."""
        value = self._values[name]
        if (
            type(offset) is not int
            or type(size) is not int
            or min(offset, size) < 0
            or offset + size > (value.length if isinstance(value, Region) else value.nbytes)
        ):
            raise ValueError("tensor slice out of range")
        if isinstance(value, Region):
            with value.path.open("rb") as f:
                f.seek(value.offset + offset)
                data = f.read(size)
            if len(data) != size:
                raise ValueError("truncated external tensor")
            return data
        return bytes(memoryview(value).cast("B")[offset : offset + size])

    def verify(self):
        verified = {}
        for name, item in self._values.items():
            if isinstance(item, Region):
                key = (item.path, item.offset, item.length)
                if key not in verified:
                    verified[key] = item.identity()
                actual = verified[key]
            else:
                actual = sha256(item.tobytes()).hexdigest()
            if actual != self.hashes[name]:
                raise ValueError(f"changed tensor {name}")


def _attribute(a):
    x = helper.get_attribute_value(a)
    if (
        isinstance(x, T)
        and a.name == "value"
        and math.prod(x.dims) == 1
        and x.data_location != T.EXTERNAL
    ):
        return numpy_helper.to_array(x).item()
    if isinstance(x, list):
        return tuple(x)
    if isinstance(x, bytes):
        return x.decode()
    if type(x) in (int, float):
        return x
    unsupported("attribute requires a region or tensor rule", attribute=a.name)


_COLLECTIVE_OPS = {
    "AllReduce": "all_reduce",
    "ReduceScatter": "reduce_scatter",
    "AllGather": "all_gather",
    "AllToAll": "all_to_all",
}
_COLLECTIVE_ATTRS = frozenset(("ranks", "counts", "kind", "tree", "algorithm", "vectors"))
_COLLECTIVE_REDUCE_TYPES = frozenset((T.FLOAT16, T.FLOAT, T.INT32))
_COLLECTIVE_TRANSPORT_TYPES = frozenset((T.FLOAT16, T.FLOAT, T.INT32, T.INT8, T.UINT8))


def _static_tensor_spec(vi):
    if vi.type.WhichOneof("value") != "tensor_type":
        return None
    tt = vi.type.tensor_type
    if not tt.HasField("elem_type") or not tt.HasField("shape"):
        return None
    dims = []
    for d in tt.shape.dim:
        if not d.HasField("dim_value") or d.dim_value < 0:
            return None
        dims.append(int(d.dim_value))
    return int(tt.elem_type), tuple(dims)


def _derive_collective_outputs(node, specs):
    """Derive exact per-output `(elem_type, shape)` for an `org.opentsp` opset-1 collective."""
    if not node.input or not node.output or any(not x for x in node.input) or any(not x for x in node.output):
        return None
    attrs = {}
    for a in node.attribute:
        if a.name not in _COLLECTIVE_ATTRS or a.name in attrs:
            return None
        attrs[a.name] = a
    ranks_attr = attrs.get("ranks")
    if ranks_attr is None or ranks_attr.type != onnx.AttributeProto.INTS:
        return None
    ranks = list(ranks_attr.ints)
    size = len(ranks)
    if size == 0 or any(r < 0 for r in ranks) or len(set(ranks)) != size:
        return None
    counts = None
    if "counts" in attrs:
        ca = attrs["counts"]
        if ca.type != onnx.AttributeProto.INTS:
            return None
        counts = list(ca.ints)
    in_specs = []
    for name in node.input:
        sp = specs.get(name)
        if sp is None:
            return None
        in_specs.append(sp)
    kind = node.op_type
    allowed = _COLLECTIVE_REDUCE_TYPES if kind in ("AllReduce", "ReduceScatter") else _COLLECTIVE_TRANSPORT_TYPES
    if any(dt not in allowed for dt, _ in in_specs):
        return None
    n_in, n_out = len(in_specs), len(node.output)
    if kind == "AllReduce":
        if counts is not None or n_in != n_out or n_in % size != 0:
            return None
        vectors = n_in // size
        if any(in_specs[i] != in_specs[i % vectors] for i in range(n_in)):
            return None
        return [in_specs[i % vectors] for i in range(n_out)]
    if kind == "ReduceScatter":
        if n_out == 0 or n_in != n_out * size:
            return None
        vectors = n_out
        if counts is not None and (len(counts) != size or any(c < 0 for c in counts) or sum(counts) != vectors):
            return None
        if any(in_specs[i] != in_specs[i % vectors] for i in range(n_in)):
            return None
        return [in_specs[i % vectors] for i in range(n_out)]
    if kind == "AllGather":
        if n_in == 0 or n_out != n_in * size:
            return None
        vectors = n_in
        if counts is not None and (len(counts) != size or any(c < 0 for c in counts) or sum(counts) != vectors):
            return None
        return [in_specs[i % vectors] for i in range(n_out)]
    # AllToAll
    if counts is not None:
        if len(counts) != size * size or any(c < 0 for c in counts):
            return None
        total = sum(counts)
        if total <= 0 or n_in != total or n_out != total:
            return None
        in_off = [0] * (size * size)
        out_off = [0] * (size * size)
        ic = oc = 0
        for src in range(size):
            for dst in range(size):
                in_off[src * size + dst] = ic
                ic += counts[src * size + dst]
        for dst in range(size):
            for src in range(size):
                out_off[dst * size + src] = oc
                oc += counts[src * size + dst]
        out_specs = [None] * n_out
        for src in range(size):
            for dst in range(size):
                c = counts[src * size + dst]
                for k in range(c):
                    out_specs[out_off[dst * size + src] + k] = in_specs[in_off[src * size + dst] + k]
        return out_specs
    if n_in != n_out or n_in % (size * size) != 0:
        return None
    vectors = n_in // (size * size)
    out_specs = []
    for i in range(n_out):
        pair = i // vectors
        src = (i % vectors) + ((pair % size) * size + (pair // size)) * vectors
        out_specs.append(in_specs[src])
    return out_specs


def _merge_type_proto(existing_tp, new_tp, name):
    """Merge inferred tensor TypeProto into existing_tp, refusing any concrete contradiction."""
    if existing_tp.WhichOneof("value") is None:
        existing_tp.CopyFrom(new_tp)
        return True
    if existing_tp.WhichOneof("value") != "tensor_type" or new_tp.WhichOneof("value") != "tensor_type":
        return False
    et = existing_tp.tensor_type
    nt = new_tp.tensor_type
    changed = False
    if nt.HasField("elem_type"):
        if et.HasField("elem_type") and et.elem_type != nt.elem_type:
            raise ValueError(f"inferred element type for {name!r} contradicts declared value_info")
        if not et.HasField("elem_type"):
            et.elem_type = nt.elem_type
            changed = True
    if nt.HasField("shape"):
        if not et.HasField("shape"):
            et.shape.CopyFrom(nt.shape)
            changed = True
        else:
            if len(et.shape.dim) != len(nt.shape.dim):
                raise ValueError(f"inferred rank for {name!r} contradicts declared value_info")
            for ed, nd in zip(et.shape.dim, nt.shape.dim, strict=True):
                if nd.HasField("dim_value"):
                    if ed.HasField("dim_value") and ed.dim_value != nd.dim_value:
                        raise ValueError(f"inferred dim for {name!r} contradicts declared value_info")
                    if not ed.HasField("dim_value"):
                        ed.ClearField("dim_param")
                        ed.dim_value = nd.dim_value
                        changed = True
    return changed


def _validate_overridable_initializer(init, vi):
    """Mirror ONNX ProcessInitializer/CheckTensorShapesAndTypes for a top-level default."""
    if vi.type.WhichOneof("value") is None:
        return
    if vi.type.WhichOneof("value") != "tensor_type":
        raise onnx.shape_inference.InferenceError(
            f"Overridable initializer {init.name!r} conflicts with non-tensor input declaration"
        )
    et = vi.type.tensor_type
    if init.data_type != T.UNDEFINED and et.elem_type != T.UNDEFINED and et.elem_type != init.data_type:
        raise onnx.shape_inference.InferenceError(
            f"Inferred elem type differs from existing elem type for {init.name!r}: "
            f"({init.data_type}) vs ({et.elem_type})"
        )
    if not et.HasField("shape"):
        return
    if len(et.shape.dim) != len(init.dims):
        raise onnx.shape_inference.InferenceError(
            f"Inferred shape and existing shape differ in rank for {init.name!r}: "
            f"({len(init.dims)}) vs ({len(et.shape.dim)})"
        )
    for i, (idim, ed) in enumerate(zip(init.dims, et.shape.dim, strict=True)):
        if ed.HasField("dim_value") and ed.dim_value != idim:
            raise onnx.shape_inference.InferenceError(
                f"Inferred shape and existing shape differ in dimension {i} for {init.name!r}: "
                f"({idim}) vs ({ed.dim_value})"
            )


def _strip_overridable_initializers(graph, *, recurse=True):
    """Strip initializers also listed in `graph.input` (overridable defaults)."""
    input_names = {v.name for v in graph.input}
    removed = []
    if input_names and graph.initializer:
        kept = []
        for idx, init in enumerate(graph.initializer):
            if init.name in input_names:
                saved_init = T()
                saved_init.CopyFrom(init)
                removed.append((idx, saved_init))
            else:
                kept.append(init)
        if removed:
            del graph.initializer[:]
            graph.initializer.extend(kept)
    children = []
    if recurse:
        for n_idx, node in enumerate(graph.node):
            for a_idx, attr in enumerate(node.attribute):
                if attr.HasField("g"):
                    sub = _strip_overridable_initializers(attr.g, recurse=True)
                    if sub is not None:
                        children.append((n_idx, a_idx, None, sub))
                for g_idx, sub_g in enumerate(attr.graphs):
                    sub = _strip_overridable_initializers(sub_g, recurse=True)
                    if sub is not None:
                        children.append((n_idx, a_idx, g_idx, sub))
    return (removed, children) if (removed or children) else None


def _restore_overridable_initializers(graph, saved):
    """Restore stripped overridable initializers to their original positions."""
    removed, children = saved
    for n_idx, a_idx, g_idx, sub_saved in children:
        attr = graph.node[n_idx].attribute[a_idx]
        sub_g = attr.g if g_idx is None else attr.graphs[g_idx]
        _restore_overridable_initializers(sub_g, sub_saved)
    if removed:
        merged = list(graph.initializer)
        for idx, init in removed:
            merged.insert(idx, init)
        del graph.initializer[:]
        graph.initializer.extend(merged)


def _infer_shapes_with_collectives(model, versions, *, strict_mode=True, data_prop=True):
    """Propagate legal `org.opentsp` collective types with full ONNX `infer_shapes` closure."""
    # Only top-level overridable defaults are stripped; subgraph bodies keep ONNX rules.
    inputs_by_name = {}
    for vi in model.graph.input:
        inputs_by_name.setdefault(vi.name, []).append(vi)
    overridable = [init for init in model.graph.initializer if init.name in inputs_by_name]
    if overridable:
        for init in overridable:
            for vi in inputs_by_name[init.name]:
                _validate_overridable_initializer(init, vi)
        work = onnx.ModelProto()
        work.CopyFrom(model)
        saved_defaults = _strip_overridable_initializers(work.graph, recurse=False)
    else:
        work = model
        saved_defaults = None
    cur = onnx.shape_inference.infer_shapes(work, strict_mode=strict_mode, data_prop=data_prop)
    if versions.get("org.opentsp") != 1 or not any(
        n.domain == "org.opentsp" and n.op_type in _COLLECTIVE_OPS for n in cur.graph.node
    ):
        if saved_defaults is not None:
            _restore_overridable_initializers(cur.graph, saved_defaults)
        return cur

    # Monotone fixed-point: each outer iteration terminates unless it derives at least
    # one new static collective output type (bounded by #collective outputs, no fixed cap).
    while True:
        g = cur.graph
        specs = {}
        type_protos = {}
        vi_lists = {}
        for vi in (*g.input, *g.value_info, *g.output):
            vi_lists.setdefault(vi.name, []).append(vi)
            if vi.type.WhichOneof("value") is not None:
                type_protos[vi.name] = vi.type
            sp = _static_tensor_spec(vi)
            if sp is not None:
                specs[vi.name] = sp
        input_data = {}
        for init in g.initializer:
            input_data[init.name] = init
            tp = onnx.TypeProto()
            tp.tensor_type.elem_type = init.data_type
            tp.tensor_type.shape.SetInParent()
            for dim in init.dims:
                tp.tensor_type.shape.dim.add().dim_value = int(dim)
            type_protos[init.name] = tp
            if init.data_type in _COLLECTIVE_TRANSPORT_TYPES:
                specs[init.name] = (int(init.data_type), tuple(int(d) for d in init.dims))

        opset_imports = list(cur.opset_import)
        default_opset = versions.get("", 1)
        ir_version = cur.ir_version or onnx.IR_VERSION
        new_collectives = 0
        updated_values = set()

        for node in g.node:
            if node.domain == "org.opentsp" and node.op_type in _COLLECTIVE_OPS:
                derived = _derive_collective_outputs(node, specs)
                if derived is None:
                    continue
                for out_name, (dt, sh) in zip(node.output, derived, strict=True):
                    new_vi = helper.make_tensor_value_info(out_name, dt, list(sh))
                    was_static = out_name in specs
                    if out_name in vi_lists:
                        changed = False
                        for evi in vi_lists[out_name]:
                            if _merge_type_proto(evi.type, new_vi.type, out_name):
                                changed = True
                        type_protos[out_name] = vi_lists[out_name][0].type
                        if not was_static or changed:
                            updated_values.add(out_name)
                    else:
                        g.value_info.append(new_vi)
                        vi_lists[out_name] = [new_vi]
                        type_protos[out_name] = new_vi.type
                        updated_values.add(out_name)
                    specs[out_name] = (dt, sh)
                    if not was_static:
                        new_collectives += 1
                continue
            if node.domain not in ("", "ai.onnx") or getattr(node, "overload", ""):
                continue
            if node.op_type == "Constant" and data_prop and len(node.attribute) == 1 and node.output and node.output[0]:
                attr = node.attribute[0]
                if attr.name == "value":
                    t_const = T()
                    t_const.CopyFrom(attr.t)
                    input_data[node.output[0]] = t_const
                elif attr.name in ("value_float", "value_floats", "value_int", "value_ints"):
                    val = helper.get_attribute_value(attr)
                    dt_np = np.float32 if "float" in attr.name else np.int64
                    input_data[node.output[0]] = numpy_helper.from_array(np.asarray(val, dt_np))
            needs_infer = any(o and o not in specs for o in node.output) or any(
                i in updated_values for i in node.input
            )
            if not needs_infer:
                continue
            if any(i and i not in type_protos for i in node.input):
                continue
            node_types = (
                type_protos
                if node.op_type in ("If", "Loop", "Scan")
                else {k: type_protos[k] for k in node.input if k}
            )
            domain = "" if node.domain == "ai.onnx" else node.domain
            try:
                schema = onnx.defs.get_schema(node.op_type, default_opset, domain)
                inferred_outs = onnx.shape_inference.infer_node_outputs(
                    schema,
                    node,
                    node_types,
                    input_data=input_data if data_prop else None,
                    opset_imports=opset_imports,
                    ir_version=ir_version,
                )
            except Exception:
                if strict_mode:
                    raise
                continue
            for out_name, tp in inferred_outs.items():
                if not out_name:
                    continue
                if out_name in vi_lists:
                    changed = False
                    for evi in vi_lists[out_name]:
                        if _merge_type_proto(evi.type, tp, out_name):
                            changed = True
                    type_protos[out_name] = vi_lists[out_name][0].type
                    sp = _static_tensor_spec(vi_lists[out_name][0])
                    if changed:
                        updated_values.add(out_name)
                else:
                    nvi = helper.make_value_info(out_name, tp)
                    g.value_info.append(nvi)
                    vi_lists[out_name] = [nvi]
                    type_protos[out_name] = nvi.type
                    sp = _static_tensor_spec(nvi)
                    updated_values.add(out_name)
                if sp is not None:
                    specs[out_name] = sp

        if new_collectives == 0:
            if saved_defaults is not None:
                _restore_overridable_initializers(cur.graph, saved_defaults)
            return cur
        # Run one full native ONNX closure pass so computed `data_prop` (`Shape`/`Gather`/`Concat`/`Reshape`)
        # and any partial/stale declarations converge cleanly before checking if more collectives unlocked.
        cur = onnx.shape_inference.infer_shapes(cur, strict_mode=strict_mode, data_prop=data_prop)


def _type(value):
    t = value.type.tensor_type
    if not t.HasField("shape") or any(not d.HasField("dim_value") for d in t.shape.dim):
        unsupported("unbound shape", value=value.name)
    return Tensor(
        value.name,
        tuple(d.dim_value for d in t.shape.dim),
        np.dtype(helper.tensor_dtype_to_np_dtype(t.elem_type)).name,
    )


def import_program(source, *, input_shapes=None):
    """Return the immutable semantic program and externally backed constant store."""
    if isinstance(source, (str, Path)):
        path = Path(source).resolve()
        model = onnx.load(path, load_external_data=False)
        root = path.parent
    else:
        model = onnx.ModelProto()
        model.CopyFrom(source)
        root = None
    original = sha256(model.SerializeToString(deterministic=True)).hexdigest()
    if model.functions:
        from onnx.inliner import inline_local_functions

        model = inline_local_functions(model)
    graph = model.graph
    if graph.sparse_initializer or model.training_info:
        unsupported("sparse initializer or training graph")
    bind_dimensions(model, input_shapes)
    store = TensorStore(root)
    versions = {}
    for x in model.opset_import:
        domain = "" if x.domain == "ai.onnx" else x.domain
        if domain in versions:
            raise ValueError(f"duplicate opset_import for domain {x.domain!r}")
        versions[domain] = x.version
    if "" not in versions:
        unsupported("missing default domain version")
    # Check external metadata separately. The in-memory checker resolves
    # relative paths against the working directory, not the model root.
    if root is not None:
        onnx.checker.check_model(str(path))
    else:
        onnx.checker.check_model(model)
    inputs_by_name = {}
    for v in graph.input:
        inputs_by_name.setdefault(v.name, []).append(v)
    inputs = set(inputs_by_name)
    for init in graph.initializer:
        if init.name in inputs:
            for vi in inputs_by_name[init.name]:
                _validate_overridable_initializer(init, vi)
            continue
        store.add(init)
        if (
            init.data_location == T.EXTERNAL
            and init.data_type != T.INT4
            and store[init.name].nbytes <= 65536
        ):
            init.CopyFrom(numpy_helper.from_array(np.asarray(store[init.name]), init.name))
    # A legacy default is overridable, hence a runtime port during inference.
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in inputs:
            del graph.initializer[i]
    from .regions import expand

    expand(model)
    graph = _infer_shapes_with_collectives(model, versions, strict_mode=True, data_prop=True).graph
    tensors = {v.name: _type(v) for v in (*graph.input, *graph.value_info, *graph.output)}
    known = set(inputs)
    for t in graph.initializer:
        tensors[t.name] = Tensor(
            t.name, tuple(t.dims), np.dtype(helper.tensor_dtype_to_np_dtype(t.data_type)).name
        )
        known.add(t.name)
    ops = []
    for i, node in enumerate(graph.node):
        collective = (
            node.domain == "org.opentsp"
            and versions.get(node.domain) == 1
            and node.op_type in ("AllReduce", "ReduceScatter", "AllGather", "AllToAll")
        )
        if (node.domain and not collective) or getattr(node, "overload", ""):
            unsupported("unregistered operation", op=node.op_type, origin=i)
        if any(v and v not in known for v in node.input) or any(
            v and v in known for v in node.output
        ):
            raise ValueError(f"invalid use or definition at {i}")
        known.update(v for v in node.output if v)
        if node.op_type == "Constant":
            if len(node.attribute) != 1:
                unsupported("constant form", origin=i)
            attr = node.attribute[0]
            if attr.name == "value":
                c = T()
                c.CopyFrom(attr.t)
            elif attr.name in ("value_float", "value_floats", "value_int", "value_ints"):
                value = helper.get_attribute_value(attr)
                dtype = np.float32 if "float" in attr.name else np.int64
                c = numpy_helper.from_array(np.asarray(value, dtype))
            else:
                unsupported("constant form", origin=i)
            c.name = node.output[0]
            store.add(c)
            continue
        if any(v and v not in tensors for v in node.output):
            unsupported("result inference unavailable", origin=i)
        kind = _COLLECTIVE_OPS[node.op_type] if collective else node.op_type
        ops.append(
            Operation(
                kind,
                tuple(node.input),
                tuple(node.output),
                tuple((a.name, _attribute(a)) for a in node.attribute),
                i,
            )
        )
    hashes = tuple(sorted(store.hashes.items()))
    revision = digest([original, hashes, [_type(v) for v in graph.input]])
    return SemanticProgram(
        revision,
        versions[""],
        tuple(_type(v) for v in graph.input),
        tuple(_type(v) for v in graph.output),
        tuple(tensors.values()),
        tuple(ops),
        hashes,
    ), store
