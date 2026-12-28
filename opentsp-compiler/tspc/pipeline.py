"""Opt-in OpenTSP deployment compiler. All routes return a caller-pinnable deployment identity."""

import base64
from copy import copy
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
from shutil import which
import tempfile
import warnings

import numpy as np

from . import _native_abi, machine
from .compilation import file_digest, python_identity
from .contracts import (
    NATIVE,
    CompilationError,
    CompiledDeployment,
    DeploymentConfig,
    Operation,
    SemanticProgram,
    Tensor,
    build_seal,
    canonical,
    config_dict,
    departure,
    digest,
)
from .coordinator import compile_group, invoke_tool, qualify, qualify_native
from .distribution import COLLECTIVES, candidates, partition, verify_plan
from .evaluation import evaluate as _evaluate

evaluate = _evaluate


@lru_cache(maxsize=32)
def _fingerprint(path, identity):
    return file_digest(path)


def _tool_digest(tool):
    resolved = which(str(tool)) or str(tool)
    path = Path(resolved).resolve()
    st = path.stat()
    return _fingerprint(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def _publish(record, directory, tools, *, native_ir_sha256=None):
    prov = dict(
        compiler=python_identity(),
        tools=[_tool_digest(tool) for tool in tools if tool is not None],
    )
    if native_ir_sha256 is not None:
        prov["ir_sha256"] = native_ir_sha256
    prov["pipeline"] = NATIVE if native_ir_sha256 is not None else record["route"]
    prov["departure"] = departure(DeploymentConfig(**record["config"]), prov["pipeline"])
    if record["config"].get("optimize") and prov["pipeline"] != NATIVE:
        raise CompilationError(
            "ConflictingConstraints", "native", f"optimize needs the native pipeline, and this program uses {record['route']}"
        )
    record["provenance"] = prov
    if record["route"] == "indexed-dma-v1":
        from ._indexed_io import publish

        dest, identity = publish(record, directory)
    else:
        prov["build"] = build_seal(record)
        dest, identity = _write(record, directory)
    return CompiledDeployment(
        dest, identity, record["source"], digest(record["plan"]), record["cycles"], record["route"],
        pipeline=prov["pipeline"], departure=prov["departure"],
    )


def _write(record, directory):
    payload = canonical(record)
    identity = sha256(payload).hexdigest()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (identity + ".json")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, dest)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return dest, identity


def _interface(program, config):
    inputs = {v.name: v for v in program.inputs}
    outputs = {v.name: v for v in program.outputs}
    for src, dst in config.state:
        if (
            src not in inputs
            or dst not in outputs
            or (inputs[src].dtype, inputs[src].shape) != (outputs[dst].dtype, outputs[dst].shape)
        ):
            raise CompilationError("ConflictingConstraints", "state", "incompatible state ports")
    return dict(
        inputs=list(map(asdict, program.inputs)), outputs=list(map(asdict, program.outputs))
    )


def _check_state_ports(inputs_sig, outputs_sig, config):
    in_map = {v["name"]: v for v in inputs_sig}
    out_map = {v["name"]: v for v in outputs_sig}
    for src, dst in config.state:
        if (
            src not in in_map
            or dst not in out_map
            or (in_map[src]["dtype"], in_map[src]["shape"])
            != (out_map[dst]["dtype"], out_map[dst]["shape"])
        ):
            raise CompilationError("ConflictingConstraints", "state", "incompatible state ports")
        if config.policy == "device-resident" and (in_map[src].get("dynamic") or in_map[src].get("container")):
            raise CompilationError(
                "ConflictingConstraints", "state", f"{src} stays on the device, so it needs a fixed shape"
            )


def _tools(config):
    if config.route == "reference" or config.scratch_slots:
        return None, None, os.environ["OTS_ASM"]
    return os.getenv("TSPC_OPT"), os.getenv("TSPC_SCHED"), os.environ["OTS_ASM"]


def _resolve_importer(tools):
    env_imp = os.getenv("TSPC_IMPORT")
    if env_imp:
        return env_imp
    if tools and tools[0]:
        candidate = Path(tools[0]).with_name("tspc-import")
        if candidate.exists():
            return str(candidate)
    return "tspc-import"


def _target(config):
    target = machine.load(config.profile)
    if target.profile != config.profile:
        raise CompilationError("ConflictingConstraints", "target", "use a registered profile name")
    if target.planes_per_hemisphere < 2 or not machine.supports_placement(target.slices_per_hemisphere):
        raise CompilationError(
            "UnsupportedSignature",
            "target",
            f"{config.profile} is below the native profile floor",
            machine=target.sha256,
            planes=target.planes_per_hemisphere,
            slices=target.slices_per_hemisphere,
        )
    return target


def compile_program(program, store, *, config=DeploymentConfig(), tools=None, work_dir):
    from . import reference

    if tools is None:
        tools = _tools(config)
    _, _, asm = tools
    target = _target(config)
    if config.image_limit is not None or config.sram_words is not None:
        raise CompilationError(
            "ConflictingConstraints",
            "config",
            "image_limit and sram_words are only enforced on the native-ir0-ir4 route",
        )
    if tuple(sorted(store.hashes.items())) != program.weights:
        raise CompilationError(
            "InvariantViolation", "import", "tensor store belongs to another revision"
        )
    store.verify()
    plan = partition(program, config)
    verify_plan(program, config, plan)
    common = dict(
        version=2,
        program=asdict(program),
        source=program.revision,
        semantics=digest(program),
        plan=asdict(plan),
        config=config_dict(config),
        machine=target.sha256,
        profile=target.profile,
        envelope=dict(max_inflight=1, group="synchronous", issue="serial"),
        **_interface(program, config),
    )
    attempts = []
    best = None

    def attempt(route, binding, build):
        nonlocal best
        try:
            raw = build()
            if isinstance(raw, dict):
                result = raw
            else:
                texts, system, layout = raw
                result = qualify(common, texts, system, layout, binding, config, target, asm)
        except CompilationError as exc:
            if exc.verdict == "InvariantViolation":
                raise
            attempts.append(
                dict(
                    route=route,
                    binding=binding,
                    reason=exc.reason if hasattr(exc, "reason") else str(exc),
                    verdict=exc.verdict,
                    phase=exc.phase,
                    evidence=exc.evidence,
                )
            )
            return
        attempts.append(
            dict(
                route=route,
                binding=binding,
                cycles=result["cycles"],
                image_bytes=result["image_bytes"],
                transfers=len(result["receives"]),
            )
        )
        if best is None or result["cycles"] < best["cycles"]:
            best = result

    if config.route in ("reference", "auto") and config.ranks == 1:

        def direct():
            text, layout = reference.emit(program, config, target)
            return [text], None, layout

        attempt("reference", (0,), direct)

    if not best:
        verdict = (
            "UnsupportedSignature"
            if attempts and all(a["verdict"] == "UnsupportedSignature" for a in attempts)
            else "PlanningUnresolved"
        )
        raise CompilationError(
            verdict,
            "compile",
            attempts[-1]["reason"] if attempts else "no eligible route",
            attempts=attempts,
        )
    store.verify()
    best["attempts"] = attempts
    return _publish(best, work_dir, tools)


def _forms(config):
    """The forms to compile. The functional form comes first and wins a tie."""
    return (False, True) if config.optimize else (False,)


def _split_input_shapes(graph, input_shapes):
    """Separate the inputs with fixed shapes from those with a bounded axis, given as a pair (min, max).

    The bounds become importer options. Axes with one ONNX symbol are one extent and must agree.
    """
    if not isinstance(input_shapes, dict):
        return input_shapes, []

    def bad(name, why):
        return CompilationError("ConflictingConstraints", "import", f"invalid shape for {name}: {why}")

    fixed, extents = {}, {}
    ports = {v.name: (i, v.type.tensor_type.shape.dim) for i, v in enumerate(graph.input)}
    bounded = {n for n, dims in input_shapes.items()
               if n in ports and isinstance(dims, (tuple, list)) and any(isinstance(d, (tuple, list)) for d in dims)}
    # Fixed-point transitive closure over declared symbolic dimensions so multi-hop
    # chains join in any input order before splitting fixed vs bounded extents.
    active = set(bounded)
    symbols = {d.dim_param for n in active for d in ports[n][1] if d.dim_param}
    changed = True
    while changed:
        changed = False
        for n in input_shapes:
            if n in active or n not in ports:
                continue
            axes = ports[n][1]
            if any(d.dim_param in symbols for d in axes if d.dim_param):
                active.add(n)
                symbols.update(d.dim_param for d in axes if d.dim_param)
                changed = True
    for name, dims in input_shapes.items():
        if name not in active:
            fixed[name] = dims
            continue
        if isinstance(dims, (str, bytes)) or not hasattr(dims, "__iter__"):
            raise bad(name, "expected a sequence of extents")
        dims_list = list(dims)
        index, axes = ports[name]
        if len(dims_list) != len(axes):
            raise bad(name, f"{len(dims_list)} axes given, {len(axes)} declared")
        for axis, (given, declared) in enumerate(zip(dims_list, axes)):
            pair = tuple(given) if isinstance(given, (tuple, list)) else (given, given)
            if len(pair) != 2 or any(type(d) is not int for d in pair) or not 0 <= pair[0] <= pair[1]:
                raise bad(name, f"axis {axis} needs an extent or a pair (min, max)")
            if declared.HasField("dim_value"):
                if pair != (declared.dim_value,) * 2:
                    raise bad(name, f"axis {axis} is declared as {declared.dim_value}")
                continue
            key = ("sym", declared.dim_param) if declared.dim_param else ("anon", index, axis)
            label = declared.dim_param or f"input {index} axis {axis}"
            known, members = extents.setdefault(key, (pair, []))
            if known != pair:
                raise bad(name, f"{label} has the bounds {known} and {pair}")
            members.append(f"{index}.{axis}")
    # A symbol is one extent wherever it occurs, also on inputs that the caller did not name.
    for name, (index, axes) in ports.items():
        for axis, declared in enumerate(axes):
            if name not in input_shapes and declared.dim_param and ("sym", declared.dim_param) in extents:
                extents[("sym", declared.dim_param)][1].append(f"{index}.{axis}")
    # Reserve every declared ONNX symbol name so synthetic anonymous labels can never collide.
    reserved = {d.dim_param for _, axes in ports.values() for d in axes if d.dim_param}
    options = []
    for key, ((lo, hi), axes) in extents.items():
        if key[0] == "sym":
            label = key[1]
        else:
            _, index, axis = key
            base = f"input {index} axis {axis}"
            label = base
            suffix = 1
            while label in reserved:
                label = f"{base} #{suffix}"
                suffix += 1
            reserved.add(label)
        options.append(f"--extent={lo}:{hi}:{','.join(axes)}:{label}")
    return fixed, options


def _project_onnx_output_names(raw_outputs):
    """Project ordered ONNX graph output names using Import.cpp first-occurrence naming."""
    if isinstance(raw_outputs, (str, bytes, bytearray)):
        raise ValueError("invalid outputs names")
    try:
        items = list(raw_outputs)
    except TypeError as exc:
        raise ValueError("invalid outputs names") from exc
    seen = set()
    port_types = []
    for name in items:
        if type(name) is not str or not name:
            raise ValueError(f"invalid outputs port name {name!r}")
        if name in seen:
            port_types.append({})
        else:
            seen.add(name)
            port_types.append({"name": name})
    roots = _native_abi.parse_tree(None, port_types)
    return _native_abi._resolve_root_names(roots, port_types, "outputs")


def _onnx_state_options(config, inputs, outputs):
    """Build importer --state options using ONNX first-occurrence public output ordinals."""
    if config.policy != "device-resident" or not config.state:
        return []
    if (
        isinstance(inputs, (str, bytes, bytearray))
        or any(type(name) is not str or not name for name in inputs)
        or len(set(inputs)) != len(inputs)
    ):
        raise CompilationError("ConflictingConstraints", "state", "duplicate or invalid input ports")
    return _state_options(config, inputs, _project_onnx_output_names(outputs))


def _state_options(config, inputs, outputs):
    """The importer options that keep state on the device: the program writes each new value over its input."""
    if config.policy != "device-resident":
        return []
    if any(src not in inputs or dst not in outputs for src, dst in config.state):
        raise CompilationError("ConflictingConstraints", "state", "incompatible state ports")
    return [f"--state={inputs.index(src)}:{outputs.index(dst)}" for src, dst in config.state]


def _onnx_bind_spec(graph, input_shapes):
    if not input_shapes:
        return None
    if not isinstance(input_shapes, dict):
        raise CompilationError("ConflictingConstraints", "import", "input_shapes must be a dict")
    port_map = {v.name: v for v in graph.input}
    port_names = list(port_map)
    unknown = set(input_shapes) - set(port_names)
    if unknown:
        raise CompilationError("ConflictingConstraints", "import", f"unknown input {sorted(unknown)[0]}")
    symbols = {}
    parts = []
    for idx, name in enumerate(port_names):
        if name not in input_shapes:
            continue
        dims = input_shapes[name]
        if isinstance(dims, (str, bytes)) or not hasattr(dims, "__iter__"):
            raise CompilationError("ConflictingConstraints", "import", f"invalid shape for {name}")
        dims_list = list(dims)
        if any(type(d) is not int or d < 0 for d in dims_list):
            raise CompilationError("ConflictingConstraints", "import", f"invalid shape for {name}")
        value = port_map[name]
        if value.type.HasField("tensor_type") and value.type.tensor_type.HasField("shape"):
            declared = value.type.tensor_type.shape.dim
            if len(dims_list) != len(declared):
                raise CompilationError(
                    "ConflictingConstraints",
                    "import",
                    f"invalid shape for {name}: {len(dims_list)} axes given, {len(declared)} declared",
                )
            for axis, (dim, old) in enumerate(zip(dims_list, declared)):
                if old.HasField("dim_value") and old.dim_value != dim:
                    raise CompilationError(
                        "ConflictingConstraints",
                        "import",
                        f"invalid shape for {name}: axis {axis} is declared as {old.dim_value}",
                    )
                if old.dim_param and symbols.setdefault(old.dim_param, dim) != dim:
                    raise CompilationError(
                        "ConflictingConstraints",
                        "import",
                        f"conflicting ONNX shape bindings for {old.dim_param!r}",
                    )
        parts.append(f"{idx}:" + "x".join(map(str, dims_list)))
    return ";".join(parts) if parts else None


def _check_value_info_consistency(graph):
    """Reject conflicting type/shape/rank declarations for the same logical ONNX value name.

    ONNX's shape_inference maps each name to only the last mutable ValueInfoProto, so earlier
    contradictory declarations (including repeated direct inputs, initializers, and earlier
    repeated outputs) can otherwise slip into SemanticProgram unvalidated.
    """
    seen = {}

    def merge(name, kind, elem_type=0, rank=None, dims=None):
        if not name:
            return
        cur = seen.get(name)
        if cur is None:
            seen[name] = [kind, elem_type, rank, dict(dims) if dims else {}]
            return
        cur_kind, cur_et, cur_rank, cur_dims = cur
        if kind and cur_kind and kind != cur_kind:
            raise ValueError(f"conflicting ONNX value kind for {name!r}")
        if kind and not cur_kind:
            cur[0] = kind
        if elem_type:
            if cur_et and cur_et != elem_type:
                raise ValueError(f"conflicting ONNX elem_type for {name!r}: {cur_et} vs {elem_type}")
            cur[1] = elem_type
        if rank is not None:
            if cur_rank is not None and cur_rank != rank:
                raise ValueError(f"conflicting ONNX rank for {name!r}: {cur_rank} vs {rank}")
            cur[2] = rank
        if dims:
            for axis, val in dims.items():
                if axis in cur_dims and cur_dims[axis] != val:
                    raise ValueError(
                        f"conflicting ONNX dimension {axis} for {name!r}: {cur_dims[axis]} vs {val}"
                    )
                cur_dims[axis] = val

    for init in graph.initializer:
        merge(
            init.name,
            "tensor_type",
            int(init.data_type),
            len(init.dims),
            {i: int(d) for i, d in enumerate(init.dims)},
        )
    for value in (*graph.input, *graph.value_info, *graph.output):
        kind = value.type.WhichOneof("value")
        if kind != "tensor_type":
            merge(value.name, kind)
            continue
        tt = value.type.tensor_type
        elem_type = int(tt.elem_type)
        if tt.HasField("shape"):
            rank = len(tt.shape.dim)
            dims = {
                i: int(d.dim_value)
                for i, d in enumerate(tt.shape.dim)
                if d.HasField("dim_value")
            }
        else:
            rank = None
            dims = None
        merge(value.name, kind, elem_type, rank, dims)


def _try_extract_static_program(model_proto, input_shapes=None):
    """Extract lightweight SemanticProgram metadata for pure static in-memory ONNX graphs.

    Returns None for external weights, dynamic/unranked dims, containers, subgraphs, or
    unsupported constructs so callers rely purely on native C++ IR-0..IR-4 compilation.
    """
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper
    from ._shapes import bind_dimensions

    try:
        model = onnx.ModelProto()
        model.CopyFrom(model_proto)
        original = sha256(model.SerializeToString(deterministic=True)).hexdigest()
        if model.functions or model.training_info or model.graph.sparse_initializer:
            return None
        graph = model.graph
        if any(init.data_location == T.EXTERNAL for init in graph.initializer):
            return None
        if any(
            any(a.HasField("g") or a.graphs for a in node.attribute)
            for node in graph.node
        ):
            return None
        if input_shapes:
            bind_dimensions(model, input_shapes)
        versions = {x.domain: x.version for x in model.opset_import}
        if "" not in versions:
            return None
        inputs_set = {v.name for v in graph.input}
        if len(inputs_set) != len(graph.input):
            return None
        if any(init.name in inputs_set for init in graph.initializer):
            return None

        supported_types = {
            T.BOOL, T.INT4, T.INT8, T.UINT8, T.INT16, T.UINT16,
            T.INT32, T.UINT32, T.INT64, T.UINT64, T.FLOAT16, T.FLOAT, T.DOUBLE,
        }
        hashes = {}
        values = {}
        for init in graph.initializer:
            if not init.name or init.name in hashes or init.data_type not in supported_types:
                return None
            arr = numpy_helper.to_array(init)
            hashes[init.name] = sha256(arr.tobytes()).hexdigest()

        _check_value_info_consistency(graph)
        from .semantic import _infer_shapes_with_collectives

        inferred = _infer_shapes_with_collectives(model, versions, strict_mode=True, data_prop=True)
        igraph = inferred.graph
        _check_value_info_consistency(igraph)

        def to_tensor(v):
            if v.type.WhichOneof("value") != "tensor_type":
                raise ValueError("non-tensor port")
            tt = v.type.tensor_type
            if not tt.HasField("shape") or any(not d.HasField("dim_value") for d in tt.shape.dim):
                raise ValueError("unbound shape")
            if tt.elem_type not in supported_types:
                raise ValueError("unsupported elem_type")
            dt_name = "int4" if tt.elem_type == T.INT4 else np.dtype(helper.tensor_dtype_to_np_dtype(tt.elem_type)).name
            return Tensor(v.name, tuple(int(d.dim_value) for d in tt.shape.dim), dt_name)

        for v in (*igraph.input, *igraph.value_info, *igraph.output):
            values[v.name] = to_tensor(v)
        for init in igraph.initializer:
            if init.data_type not in supported_types:
                return None
            dt_name = "int4" if init.data_type == T.INT4 else np.dtype(helper.tensor_dtype_to_np_dtype(init.data_type)).name
            values[init.name] = Tensor(init.name, tuple(int(d) for d in init.dims), dt_name)

        def _reject_non_finite_attr(x):
            if isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
                raise ValueError("non-finite float attr")
            if isinstance(x, (tuple, list)):
                for item in x:
                    _reject_non_finite_attr(item)
            return x

        def convert_attr(a):
            val = helper.get_attribute_value(a)
            if isinstance(val, onnx.TensorProto):
                if val.data_location == T.EXTERNAL or val.data_type not in supported_types:
                    raise ValueError("unsupported attr tensor")
                arr = numpy_helper.to_array(val)
                if arr.ndim == 0:
                    return _reject_non_finite_attr(arr.item())
                if arr.ndim == 1:
                    return _reject_non_finite_attr(tuple(arr.tolist()))
                raise ValueError("nd tensor attr")
            if isinstance(val, np.ndarray):
                if val.ndim == 0:
                    return _reject_non_finite_attr(val.item())
                if val.ndim == 1:
                    return _reject_non_finite_attr(tuple(val.tolist()))
                raise ValueError("nd array attr")
            if isinstance(val, list):
                return _reject_non_finite_attr(tuple(val))
            if isinstance(val, bytes):
                return val.decode()
            if type(val) in (int, float, str, bool):
                return _reject_non_finite_attr(val)
            if isinstance(val, np.floating):
                return _reject_non_finite_attr(float(val))
            raise ValueError("unsupported attr")

        ops = []
        known = set(inputs_set) | set(hashes)
        for i, node in enumerate(igraph.node):
            collective = (
                node.domain == "org.opentsp"
                and versions.get(node.domain) == 1
                and node.op_type in ("AllReduce", "ReduceScatter", "AllGather", "AllToAll")
            )
            if (node.domain and not collective) or getattr(node, "overload", ""):
                return None
            node_outputs = [x for x in node.output if x]
            if len(set(node_outputs)) != len(node_outputs):
                return None
            if any(x and x not in known for x in node.input) or any(x and x in known for x in node.output):
                return None
            known.update(node_outputs)
            if node.op_type == "Constant":
                if len(node.attribute) != 1:
                    return None
                attr = node.attribute[0]
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                elif attr.name in ("value_float", "value_floats", "value_int", "value_ints"):
                    raw_val = helper.get_attribute_value(attr)
                    arr = np.asarray(raw_val, np.float32 if "float" in attr.name else np.int64)
                else:
                    return None
                cname = node.output[0]
                hashes[cname] = sha256(arr.tobytes()).hexdigest()
                ctensor = Tensor(cname, tuple(arr.shape), arr.dtype.name)
                if cname in values and (values[cname].shape, values[cname].dtype) != (ctensor.shape, ctensor.dtype):
                    return None
                values.setdefault(cname, ctensor)
                continue
            if any(x and x not in values for x in node.output):
                return None
            kind = (
                {
                    "AllReduce": "all_reduce",
                    "ReduceScatter": "reduce_scatter",
                    "AllGather": "all_gather",
                    "AllToAll": "all_to_all",
                }[node.op_type]
                if collective
                else node.op_type
            )
            ops.append(
                Operation(
                    kind,
                    tuple(node.input),
                    tuple(node.output),
                    tuple((a.name, convert_attr(a)) for a in node.attribute),
                    i,
                )
            )
        weight_hashes = tuple(sorted(hashes.items()))
        in_specs = tuple(to_tensor(v) for v in igraph.input)
        out_specs = tuple(to_tensor(v) for v in igraph.output)
        if any(
            (t.shape, t.dtype) != (values[t.name].shape, values[t.name].dtype)
            for t in (*in_specs, *out_specs)
        ):
            return None
        revision = digest([original, weight_hashes, in_specs])
        prog = SemanticProgram(
            revision,
            versions[""],
            in_specs,
            out_specs,
            tuple(values.values()),
            tuple(ops),
            weight_hashes,
        )
        canonical(prog)
        return prog
    except (ValueError, onnx.shape_inference.InferenceError):
        return None  # outside the subset above
    except Exception as exc:
        warnings.warn(f"the placement search does not see this program: {type(exc).__name__}: {exc}", RuntimeWarning)
        return None


def _build_layout_ports(abi, inputs_sig, outputs_sig):
    simple_dtypes = ("float16", "float32", "int8", "int32", "bool")
    if (
        "status" in abi
        or "input_tree" in abi
        or "output_tree" in abi
        or not abi.get("inputs")
        or any(
            p.get("dynamic") or p.get("dtype") not in simple_dtypes
            for p in (*inputs_sig, *outputs_sig)
        )
    ):
        return None
    ports = []
    for binding in abi["inputs"]:
        if len(binding) != 3:
            return None
        slot, start, count = binding
        if slot >= len(inputs_sig):
            return None
        spec = inputs_sig[slot]
        phys_dt = {"float32": "f32", "float16": "f16"}.get(spec["dtype"], "i32")
        ports.append(dict(dtype=phys_dt, input=spec["name"], start=start, count=count))
    return ports


def _candidate_io_ranks(program, candidate, config):
    if config.ranks <= 1:
        return None, None
    first_use = {}
    producer = {}
    for node_idx, node in enumerate(program.nodes):
        in_ranks = candidate.operand_ranks[node_idx]
        out_ranks = candidate.result_ranks[node_idx]
        for slot, name in enumerate(node.operands):
            if name and name not in first_use:
                first_use[name] = in_ranks[slot]
        for slot, name in enumerate(node.results):
            if name:
                producer[name] = out_ranks[slot]
    in_ranks = [first_use.get(inp.name, 0) for inp in program.inputs]
    in_map = {inp.name: r for inp, r in zip(program.inputs, in_ranks, strict=True)}
    weight_names = {name for name, _ in program.weights}
    out_ranks = []
    for out in program.outputs:
        if out.name in producer:
            out_ranks.append(producer[out.name])
        elif out.name in in_map:
            out_ranks.append(in_map[out.name])
        elif out.name in weight_names:
            out_ranks.append(first_use.get(out.name, 0))
        else:
            raise KeyError(out.name)
    return in_ranks, out_ranks


def _is_hex64(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _compute_defaults_manifest_digest(defaults_list, skipped_list, by_ord):
    h = sha256(b"opentsp.defaults.v1")
    rows = []
    for e in defaults_list:
        shape_s = ",".join(str(d) for d in e["shape"])
        rows.append((
            e["ordinal"],
            e["name"],
            e["role"],
            "sparse" if e["sparse"] else "dense",
            e["dtype"],
            shape_s,
            e["sha256"],
            e["proto_sha256"],
        ))
    for s in skipped_list:
        ord_i = s["ordinal"]
        rows.append((ord_i, s["name"], by_ord[ord_i]["role"], "skipped", s["reason"], "", "", ""))
    rows.sort(key=lambda r: r[0])
    for row in rows:
        for field in row:
            raw = str(field).encode("utf-8")
            h.update(f"{len(raw)}:".encode("ascii"))
            h.update(raw)
    return h.hexdigest()


def _load_defaults_manifest_full(manifest_path, *, expected_model_sha256=None, expected_input_names=None, expected_default_ordinals=None):
    """Load and strictly reconcile the closed-schema native typed defaults manifest."""
    raw_bytes = Path(manifest_path).read_bytes()
    doc = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("format") != "opentsp.input-defaults.v1":
        raise CompilationError("InvariantViolation", "import", "invalid native defaults manifest format")
    allowed_top = {"format", "source", "model", "entry", "inputs", "default_ordinals", "defaults", "skipped", "defaults_digest"}
    required_top = allowed_top - {"model"}
    if not required_top.issubset(doc) or not set(doc).issubset(allowed_top):
        raise CompilationError("InvariantViolation", "import", "unexpected or missing keys in defaults manifest")
    if not _is_hex64(doc.get("source")) or ("model" in doc and not _is_hex64(doc["model"])):
        raise CompilationError("InvariantViolation", "import", "invalid source/model digest in defaults manifest")
    if expected_model_sha256 is not None:
        actual_id = doc["model"] if "model" in doc else doc["source"]
        if actual_id != expected_model_sha256:
            raise CompilationError("InvariantViolation", "import", "defaults manifest model identity mismatch")
    inputs_list = doc["inputs"]
    default_ords = doc["default_ordinals"]
    defaults_list = doc["defaults"]
    skipped_list = doc["skipped"]
    if (
        not isinstance(inputs_list, list)
        or not isinstance(default_ords, list)
        or not isinstance(defaults_list, list)
        or not isinstance(skipped_list, list)
        or not all(type(o) is int and o >= 0 for o in default_ords)
        or len(set(default_ords)) != len(default_ords)
    ):
        raise CompilationError("InvariantViolation", "import", "malformed native defaults manifest entries")
    by_ord = {}
    seen_in_names = set()
    in_keys = {"ordinal", "name", "role", "type"}
    for item in inputs_list:
        if (
            not isinstance(item, dict)
            or set(item) != in_keys
            or type(item["ordinal"]) is not int
            or item["ordinal"] < 0
            or not isinstance(item["name"], str)
            or not item["name"]
            or item["role"] not in ("data", "state", "weight")
            or not isinstance(item["type"], str)
            or not item["type"]
        ):
            raise CompilationError("InvariantViolation", "import", "invalid input descriptor in defaults manifest")
        if item["ordinal"] in by_ord:
            raise CompilationError("InvariantViolation", "import", "duplicate input ordinal in defaults manifest")
        if item["name"] in seen_in_names:
            raise CompilationError("InvariantViolation", "import", "duplicate input name in defaults manifest")
        by_ord[item["ordinal"]] = item
        seen_in_names.add(item["name"])
    if set(by_ord) != set(range(len(inputs_list))):
        raise CompilationError("InvariantViolation", "import", "non-contiguous input ordinals in defaults manifest")
    if expected_input_names is not None:
        actual_names = [by_ord[i]["name"] for i in range(len(inputs_list))]
        if actual_names != list(expected_input_names):
            raise CompilationError("InvariantViolation", "import", "defaults manifest input inventory mismatch")
    if not all(o in by_ord for o in default_ords):
        raise CompilationError("InvariantViolation", "import", "default_ordinals reference unknown input ordinal")
    if expected_default_ordinals is not None and set(default_ords) != set(expected_default_ordinals):
        raise CompilationError("InvariantViolation", "import", "defaults manifest default_ordinals mismatch")
    seen_ords = set()
    seen_names = set()
    defaults_by_name = {}
    num_keys = {"ordinal", "name", "role", "sparse", "dtype", "shape", "data", "sha256", "proto_sha256"}
    str_keys = {"ordinal", "name", "role", "sparse", "dtype", "shape", "strings", "sha256", "proto_sha256"}
    for entry in defaults_list:
        if not isinstance(entry, dict):
            raise CompilationError("InvariantViolation", "import", "invalid default entry in defaults manifest")
        ord_i = entry.get("ordinal")
        name = entry.get("name")
        role = entry.get("role")
        sparse = entry.get("sparse")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        sha = entry.get("sha256")
        proto_sha = entry.get("proto_sha256")
        if (
            type(ord_i) is not int
            or ord_i not in by_ord
            or ord_i in seen_ords
            or not isinstance(name, str)
            or name != by_ord[ord_i]["name"]
            or name in seen_names
            or role != by_ord[ord_i]["role"]
            or type(sparse) is not bool
            or not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(type(d) is int and d >= 0 for d in shape)
            or not _is_hex64(sha)
            or not _is_hex64(proto_sha)
        ):
            raise CompilationError("InvariantViolation", "import", f"inconsistent default entry for {name!r}")
        if dtype == "string":
            if set(entry) != str_keys or not isinstance(entry["strings"], list) or not all(isinstance(x, str) for x in entry["strings"]):
                raise CompilationError("InvariantViolation", "import", f"invalid string default entry for {name!r}")
            if len(entry["strings"]) != math.prod(shape):
                raise CompilationError("InvariantViolation", "import", f"string default element count mismatch for {name!r}")
            sh = sha256(b"opentsp.strings.v1")
            for sv in entry["strings"]:
                raw_s = sv.encode("utf-8")
                sh.update(f"{len(raw_s)}:".encode("ascii"))
                sh.update(raw_s)
            if sh.hexdigest() != sha:
                raise CompilationError("InvariantViolation", "import", f"default string digest mismatch for {name!r}")
            payload_field = {"strings": list(entry["strings"])}
        else:
            if set(entry) != num_keys or not isinstance(entry["data"], str):
                raise CompilationError("InvariantViolation", "import", f"invalid numeric default entry for {name!r}")
            raw = base64.b64decode(entry["data"], validate=True)
            if sha256(raw).hexdigest() != sha:
                raise CompilationError("InvariantViolation", "import", f"default byte digest mismatch for {name!r}")
            item_size = 2 if dtype == "bfloat16" else (1 if dtype.startswith("float8_") else np.dtype(dtype).itemsize)
            if len(raw) != math.prod(shape) * item_size:
                raise CompilationError("InvariantViolation", "import", f"default byte length mismatch for {name!r}")
            payload_field = {"data": entry["data"]}
        seen_ords.add(ord_i)
        seen_names.add(name)
        defaults_by_name[name] = {
            "ordinal": ord_i,
            "role": role,
            "sparse": sparse,
            "shape": shape,
            "dtype": dtype,
            "sha256": sha,
            "proto_sha256": proto_sha,
            **payload_field,
        }
    skipped_keys = {"ordinal", "name", "reason"}
    skipped_by_name = {}
    for sk in skipped_list:
        if (
            not isinstance(sk, dict)
            or set(sk) != skipped_keys
            or type(sk["ordinal"]) is not int
            or sk["ordinal"] not in by_ord
            or sk["ordinal"] in seen_ords
            or not isinstance(sk["name"], str)
            or sk["name"] != by_ord[sk["ordinal"]]["name"]
            or not isinstance(sk["reason"], str)
            or not sk["reason"]
        ):
            raise CompilationError("InvariantViolation", "import", "invalid skipped default entry in defaults manifest")
        seen_ords.add(sk["ordinal"])
        skipped_by_name[sk["name"]] = sk
    if seen_ords != set(default_ords):
        raise CompilationError("InvariantViolation", "import", "defaults manifest ordinal coverage mismatch")
    if not _is_hex64(doc["defaults_digest"]):
        raise CompilationError("InvariantViolation", "import", "invalid defaults_digest in defaults manifest")
    expected_digest = _compute_defaults_manifest_digest(defaults_list, skipped_list, by_ord)
    if expected_digest != doc["defaults_digest"]:
        raise CompilationError("InvariantViolation", "import", "defaults manifest digest mismatch")
    return defaults_by_name, skipped_by_name


def _load_defaults_manifest(manifest_path, *, expected_model_sha256=None):
    defaults_by_name, _ = _load_defaults_manifest_full(manifest_path, expected_model_sha256=expected_model_sha256)
    return defaults_by_name


def _filter_input_defaults(cached_defaults, inputs, *, skipped_defaults=None):
    """Strictly reconcile native default entries against a compiled candidate's public input ports."""
    ports = {port["name"]: port for port in inputs}
    if skipped_defaults:
        for name, sk in skipped_defaults.items():
            if name in ports:
                raise CompilationError(
                    "InvariantViolation",
                    "import",
                    f"default for port {name!r} was skipped ({sk['reason']})",
                )
    if not cached_defaults:
        return {}
    matched = {}
    for name, entry in cached_defaults.items():
        port = ports.get(name)
        if port is None:
            if entry.get("role") == "weight":
                continue
            raise CompilationError(
                "InvariantViolation",
                "import",
                f"default for input {name!r} is unclaimed by candidate ports",
            )
        if entry["dtype"] != port.get("dtype"):
            raise CompilationError(
                "InvariantViolation",
                "import",
                f"default dtype {entry['dtype']!r} disagrees with port {name!r} dtype {port.get('dtype')!r}",
            )
        shape = entry["shape"]
        port_shape = port.get("shape", ())
        if len(shape) != len(port_shape) or any(d not in (-1, n) for d, n in zip(port_shape, shape)):
            raise CompilationError(
                "InvariantViolation",
                "import",
                f"default shape {shape!r} disagrees with port {name!r} shape {port_shape!r}",
            )
        if "capacity" in port and math.prod(shape) > port["capacity"]:
            raise CompilationError(
                "InvariantViolation",
                "import",
                f"default size {math.prod(shape)} exceeds port {name!r} capacity {port['capacity']}",
            )
        item = {"shape": list(shape), "dtype": entry["dtype"]}
        if entry["dtype"] == "string":
            item["strings"] = list(entry["strings"])
        else:
            item["data"] = entry["data"]
        matched[name] = item
    return {"defaults": matched} if matched else {}


def _input_defaults(model, inputs, *, base_dir=None, defaults_manifest=None):
    """Compatibility helper; prefer native --defaults-manifest sidecar from tspc-import."""
    if defaults_manifest is not None:
        return _filter_input_defaults(defaults_manifest, inputs)
    from onnx import TensorProto, external_data_helper, numpy_helper

    ports = {port["name"]: port for port in inputs}
    values = {}
    for item in model.graph.initializer:
        if item.name not in ports:
            continue
        if item.data_location == TensorProto.EXTERNAL:
            if base_dir is None:
                continue
            tensor = TensorProto()
            tensor.CopyFrom(item)
            external_data_helper.load_external_data_for_tensor(tensor, str(base_dir))
        else:
            tensor = item
        value = numpy_helper.to_array(tensor)
        if value.dtype.name == ports[item.name].get("dtype") and value.dtype.kind not in ("U", "S", "O"):
            values[item.name] = value
    return {"defaults": _native_abi.encode_embedded_weights(values)[0]} if values else {}


def _select_native_onnx_program(model_proto, *, input_shapes, config, target, extents, state):
    """Select the static Python source program for native ONNX placement, or None to defer to native."""
    program = None if extents or state else _try_extract_static_program(model_proto, input_shapes=input_shapes)
    if config.sram_words is not None and config.sram_words > target.words:
        raise CompilationError("UnsupportedSignature", "config", "sram_words exceeds physical chip SRAM")
    if (
        program is not None
        and config.ranks > 1
        and not config.owners
        and config.stages == 1
        and len(program.nodes) < config.ranks
        and not any(op.kind in COLLECTIVES for op in program.nodes)
    ):
        # Defer to native C++ Distribution (inferred tensor-parallel sharding) instead of rejecting in Python.
        return None
    return program


def _build_candidate_plan_doc(candidate, config, cand_defs):
    """Attach optional resource ceilings and defaults digest onto a fresh candidate plan dict."""
    plan_doc = asdict(candidate)
    if config.image_limit is not None:
        plan_doc["image_limit"] = config.image_limit
    if config.sram_words is not None:
        plan_doc["sram_words"] = config.sram_words
    if "defaults" in cand_defs:
        plan_doc["defaults_digest"] = _native_abi.defaults_value_digest(cand_defs["defaults"])
    return plan_doc


def _compile_onnx_native(
    source,
    *,
    work_dir,
    config,
    input_shapes,
    tools,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
    stop_index=None,
):
    import onnx

    target = _target(config)
    importer = _resolve_importer(tools)
    is_file = isinstance(source, (str, Path))
    if is_file:
        src_path = Path(source).resolve()
        payload = src_path.read_bytes()
        model_proto = onnx.load_model_from_string(payload)
        imp_cmd = [importer, "--format=onnx", "--expand-estimators", "--materialize-external", str(src_path)]
    else:
        model_proto = onnx.ModelProto()
        if isinstance(source, (bytes, bytearray, memoryview)):
            model_proto.ParseFromString(bytes(source))
        else:
            model_proto.CopyFrom(source)
        imp_cmd = None

    input_shapes, extents = _split_input_shapes(model_proto.graph, input_shapes)
    bind_spec = _onnx_bind_spec(model_proto.graph, input_shapes)
    state = _onnx_state_options(
        config,
        [v.name for v in model_proto.graph.input],
        [v.name for v in model_proto.graph.output],
    )
    with tempfile.TemporaryDirectory() as td:
        manifest_path = Path(td) / "input_defaults.json"
        def_flag = f"--defaults-manifest={manifest_path}"
        expected_input_names = [v.name for v in model_proto.graph.input]
        init_names = {t.name for t in model_proto.graph.initializer} | {t.values.name for t in model_proto.graph.sparse_initializer}
        expected_default_ordinals = [i for i, n in enumerate(expected_input_names) if n in init_names]
        if is_file:
            model_sha = sha256(payload).hexdigest()
            ir0 = invoke_tool([*imp_cmd, def_flag, *extents, *state])
            # The importer opens the file again, because weights are found relative to it.
            if not re.search(rf'\b(source|tsp_source\.model) = "{model_sha}"', ir0):
                raise CompilationError("InvariantViolation", "import", "the model file changed during compilation")
            cached_defaults, skipped_defaults = _load_defaults_manifest_full(
                manifest_path,
                expected_model_sha256=model_sha,
                expected_input_names=expected_input_names,
                expected_default_ordinals=expected_default_ordinals,
            )
        else:
            tmp_bytes = model_proto.SerializeToString()
            tmp_sha = sha256(tmp_bytes).hexdigest()
            tmp_onnx = Path(td) / "model.onnx"
            tmp_onnx.write_bytes(tmp_bytes)
            ir0 = invoke_tool([importer, "--format=onnx", "--expand-estimators", def_flag, str(tmp_onnx), *extents, *state])
            if not re.search(rf'\b(source|tsp_source\.model) = "{tmp_sha}"', ir0):
                raise CompilationError("InvariantViolation", "import", "the serialized model changed during compilation")
            cached_defaults, skipped_defaults = _load_defaults_manifest_full(
                manifest_path,
                expected_model_sha256=tmp_sha,
                expected_input_names=expected_input_names,
                expected_default_ordinals=expected_default_ordinals,
            )

    program = _select_native_onnx_program(
        model_proto,
        input_shapes=input_shapes,
        config=config,
        target=target,
        extents=extents,
        state=state,
    )
    attempts = []
    best = None
    best_ir_sha256 = None

    def record_failure(binding, plan_id, exc):
        verdict = exc.verdict if exc.verdict in ("UnsupportedSignature", "PlanningUnresolved") else "PlanningUnresolved"
        attempts.append(
            dict(
                route="static",
                binding=binding,
                plan=plan_id,
                reason=exc.reason if hasattr(exc, "reason") else str(exc),
                verdict=verdict,
                phase=exc.phase,
                evidence=exc.evidence,
            )
        )

    def qualify_indexed(texts, manifest, ir_sha256, optimized):
        from ._indexed_io import qualify

        if cached_defaults or skipped_defaults:
            raise CompilationError("UnsupportedSignature", "indexed-io", "overridable input defaults")
        _check_state_ports(manifest["inputs"], manifest["outputs"], config)
        return qualify(texts, manifest, ir_sha256, target, config, optimized, stop_index)

    def successful_attempt(result, binding, ir_sha256):
        fields = dict(binding=binding, plan=digest(result["plan"]), image_bytes=result["image_bytes"])
        if result["route"] == "indexed-dma-v1":
            return dict(fields, route=result["route"], schedule_span=result["cycles"],
                        ir_sha256=ir_sha256, optimized=result["plan"]["optimized"])
        return dict(fields, route="static", cycles=result["cycles"], transfers=len(result["receives"]))

    if program is not None:
        plan = partition(program, config)
        verify_plan(program, config, plan)
        base_common = dict(
            version=2,
            program=asdict(program),
            source=program.revision,
            semantics=digest(program),
            plan=asdict(plan),
            config=config_dict(config),
            machine=target.sha256,
            profile=target.profile,
            envelope=dict(max_inflight=1, group="synchronous", issue="serial"),
        )
        for candidate, binding in candidates(program, config):
            verify_plan(program, config, candidate)
            cand_id = digest(candidate)
            in_ranks, out_ranks = _candidate_io_ranks(program, candidate, config)
            native_opts = dict(
                bind=bind_spec,
                sequence_capacity=sequence_capacity,
                element_capacity=element_capacity,
                string_capacity=string_capacity,
                approximate_f32_matmul=config.approximate_f32_matmul,
                image_limit=config.image_limit,
                sram_words=config.sram_words,
            )
            if config.ranks > 1:
                native_opts.update(
                    ranks=list(range(config.ranks)),
                    binding=list(binding),
                    inputs=in_ranks,
                    outputs=out_ranks,
                    placement=list(candidate.owners),
                    stages=config.stages,
                )
            try:
                texts, manifest, ir_sha256 = compile_group(ir0, config.profile, tools, native_opts)
                if manifest.get("format") == "indexed-dma-v1":
                    result = qualify_indexed(texts, manifest, ir_sha256, False)
                else:
                    if stop_index is not None:
                        raise CompilationError("ConflictingConstraints", "config", "a stop index needs indexed device I/O")
                    abi = manifest["vector_abi"]
                    inputs_sig = _native_abi.public_ports(abi, "inputs", include_weights=False)
                    outputs_sig = _native_abi.public_ports(abi, "outputs")
                    _check_state_ports(inputs_sig, outputs_sig, config)
                    cand_defs = _filter_input_defaults(cached_defaults, inputs_sig, skipped_defaults=skipped_defaults)
                    plan_doc = _build_candidate_plan_doc(candidate, config, cand_defs)
                    common_cand = dict(
                        base_common,
                        plan=plan_doc,
                        inputs=inputs_sig,
                        outputs=outputs_sig,
                    )
                    layout_ports = _build_layout_ports(abi, inputs_sig, outputs_sig)
                    result = qualify_native(
                        dict(common_cand, **cand_defs),
                        texts,
                        manifest,
                        ir_sha256,
                        binding,
                        config,
                        target,
                        tools[2],
                        layout_ports=layout_ports,
                    )
            except CompilationError as exc:
                if exc.verdict == "InvariantViolation":
                    raise
                record_failure(binding, cand_id, exc)
                if "PlanningUnresolved: program memory:" in exc.reason:
                    break  # too large for all chips together, so no other placement can hold it
                continue
            attempts.append(successful_attempt(result, binding, ir_sha256))
            if best is None or result["cycles"] < best["cycles"]:
                best = result
                best_ir_sha256 = ir_sha256
            if config.objective == "first-feasible":
                break
    # The search above places source operations, so it gives the functional form only.
    forms = [optimize for optimize in _forms(config) if optimize or program is None]
    if forms:
        binding = tuple(config.binding) if config.binding else tuple(range(config.ranks))
        native_opts = dict(
            bind=bind_spec,
            sequence_capacity=sequence_capacity,
            element_capacity=element_capacity,
            string_capacity=string_capacity,
            approximate_f32_matmul=config.approximate_f32_matmul,
            image_limit=config.image_limit,
            sram_words=config.sram_words,
        )
        if config.ranks > 1:
            native_opts.update(
                ranks=list(range(config.ranks)),
                binding=list(binding),
                placement=list(config.owners) if config.owners else None,
                mode="explicit" if config.owners else "automatic",
                stages=config.stages,
            )
        for optimize in forms:
            try:
                texts, manifest, ir_sha256 = compile_group(ir0, config.profile, tools, dict(native_opts, optimize=optimize))
                if manifest.get("format") == "indexed-dma-v1":
                    result = qualify_indexed(texts, manifest, ir_sha256, optimize)
                else:
                    if stop_index is not None:
                        raise CompilationError("ConflictingConstraints", "config", "a stop index needs indexed device I/O")
                    abi = manifest["vector_abi"]
                    inputs_sig = _native_abi.public_ports(abi, "inputs", include_weights=False)
                    outputs_sig = _native_abi.public_ports(abi, "outputs")
                    _check_state_ports(inputs_sig, outputs_sig, config)
                    source_rev = manifest["source_sha256"]
                    plan_doc = dict(
                        kind="native-ir0-ir4",
                        source=source_rev,
                        config=digest(config),
                        ranks=config.ranks,
                        stages=config.stages,
                        owners=list(config.owners),
                        optimized=optimize,
                    )
                    if config.image_limit is not None:
                        plan_doc["image_limit"] = config.image_limit
                    if config.sram_words is not None:
                        plan_doc["sram_words"] = config.sram_words
                    cand_defs = _filter_input_defaults(cached_defaults, inputs_sig, skipped_defaults=skipped_defaults)
                    if "defaults" in cand_defs:
                        plan_doc["defaults_digest"] = _native_abi.defaults_value_digest(cand_defs["defaults"])
                    common_doc = dict(
                        version=2,
                        source=source_rev,
                        semantics=ir_sha256,
                        plan=plan_doc,
                        config=config_dict(config),
                        machine=target.sha256,
                        profile=target.profile,
                        envelope=dict(max_inflight=1, group="synchronous", issue="serial"),
                        inputs=inputs_sig,
                        outputs=outputs_sig,
                    )
                    layout_ports = _build_layout_ports(abi, inputs_sig, outputs_sig)
                    result = qualify_native(
                        dict(common_doc, **cand_defs),
                        texts,
                        manifest,
                        ir_sha256,
                        binding,
                        config,
                        target,
                        tools[2],
                        layout_ports=layout_ports,
                    )
                attempts.append(successful_attempt(result, binding, ir_sha256))
                if best is None or result["cycles"] < best["cycles"]:
                    best = result
                    best_ir_sha256 = ir_sha256
            except CompilationError as exc:
                if exc.verdict == "InvariantViolation":
                    raise
                record_failure(binding, "native-ir0-ir4", exc)

    if not best:
        verdict = (
            "UnsupportedSignature"
            if attempts and all(a["verdict"] == "UnsupportedSignature" for a in attempts)
            else "PlanningUnresolved"
        )
        phase = (
            attempts[-1]["phase"]
            if attempts and all(a["phase"] == attempts[-1]["phase"] for a in attempts)
            else "native"
        )
        raise CompilationError(
            verdict,
            phase,
            attempts[-1]["reason"] if attempts else "no eligible route",
            attempts=attempts,
        )
    best["attempts"] = attempts
    return _publish(best, work_dir, [importer, *tools], native_ir_sha256=best_ir_sha256)


def _validate_stablehlo_ir0(ir0, weights_copy, output_names):
    from mlir import ir
    from mlir.dialects import stablehlo

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(ir0)
        prog_attr = ir.DictAttr(module.operation.attributes["tsp.program"])
        entry_sym = ir.FlatSymbolRefAttr(prog_attr["entry"]).value
        (main,) = [
            op
            for op in module.body.operations
            if op.operation.name == "func.func"
            and ir.StringAttr(op.attributes["sym_name"]).value == entry_sym
        ]
        sig = ir.DictAttr(main.attributes["tsp.signature"])
        in_ports = [ir.DictAttr(port) for port in ir.ArrayAttr(sig["inputs"])]
        out_ports = [ir.DictAttr(port) for port in ir.ArrayAttr(sig["outputs"])]

        def _resolve_port_names(ports, direction):
            port_types = []
            for port in ports:
                if "name" not in port:
                    port_types.append({})
                else:
                    raw = port["name"]
                    try:
                        val = ir.StringAttr(raw).value
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"invalid {direction} port name {raw!r}") from exc
                    port_types.append({"name": val})
            roots = _native_abi.parse_tree(None, port_types)
            return _native_abi._resolve_root_names(roots, port_types, direction)

        resolved_inputs = _resolve_port_names(in_ports, "inputs")
        resolved_outputs = _resolve_port_names(out_ports, "outputs")
        explicit_outputs = (
            list(_native_abi._validate_explicit_names(output_names, len(out_ports), "outputs"))
            if output_names is not None
            else None
        )

        arg_attrs = (
            ir.ArrayAttr(main.attributes["arg_attrs"])
            if "arg_attrs" in main.attributes
            else []
        )
        used_weights = set()
        type_map = {
            "i1": "bool",
            "i8": "int8",
            "i16": "int16",
            "i32": "int32",
            "i64": "int64",
            "ui8": "uint8",
            "ui16": "uint16",
            "ui32": "uint32",
            "ui64": "uint64",
            "f16": "float16",
            "f32": "float32",
            "f64": "float64",
            "bf16": "bfloat16",
            "e4m3": "uint8",
            "f8E4M3FN": "uint8",
        }
        override_map = {
            "f16": "float16",
            "f32": "float32",
            "e4m3": "uint8",
            "i8": "int8",
        }
        for idx, port in enumerate(in_ports):
            role = ir.StringAttr(port["role"]).value
            name = resolved_inputs[idx]
            storage = None
            if idx < len(arg_attrs):
                meta = ir.DictAttr(arg_attrs[idx])
                dtype_vals = []
                for prefix in ("opentsp.", "porbeagle."):
                    full = prefix + "dtype"
                    if full in meta:
                        attr = meta[full]
                        if not isinstance(attr, ir.StringAttr):
                            raise ValueError(f"invalid {full} metadata")
                        dtype_vals.append(attr.value)
                if len(set(dtype_vals)) > 1:
                    raise ValueError("conflicting dtype metadata across opentsp./porbeagle.")
                if dtype_vals:
                    if not dtype_vals[0]:
                        raise ValueError("invalid dtype metadata: empty string")
                    if "porbeagle.dtype" in meta:
                        raise ValueError("unsupported porbeagle.dtype metadata; use opentsp.dtype")
                    if role != "weight":
                        raise ValueError("invalid opentsp.dtype metadata: requires weight role")
                    if dtype_vals[0] not in override_map:
                        raise ValueError(f"unsupported opentsp.dtype metadata: {dtype_vals[0]}")
                    storage = dtype_vals[0]
            if role == "data":
                continue
            if role != "weight":
                raise CompilationError(
                    "UnsupportedSignature", "stablehlo", "native tensor routes require stateless arguments"
                )
            tensor_ty = ir.RankedTensorType(ir.TypeAttr(port["type"]).value)
            inferred_fp8 = storage is None and str(tensor_ty.element_type) == "f8E4M3FN"
            if storage is None:
                storage = str(tensor_ty.element_type)
                dtype_name = type_map.get(storage)
            else:
                dtype_name = override_map[storage]
            val = weights_copy.get(name)
            if inferred_fp8:
                expected_dt = _native_abi.abi_dtype_to_np("f8E4M3FN")
                if (
                    val is None
                    or val.shape != tuple(tensor_ty.shape)
                    or val.dtype not in (expected_dt, np.uint8)
                ):
                    raise ValueError(f"weight signature mismatch for {name}")
                if val.dtype == np.uint8:
                    # Reinterpret raw FP8 payload bytes without numeric cast or caller mutation.
                    weights_copy[name] = np.array(val, copy=True, order="C").view(expected_dt)
            else:
                if dtype_name == "bfloat16":
                    expected_dt = _native_abi.abi_dtype_to_np("bf16")
                else:
                    expected_dt = np.dtype(dtype_name) if dtype_name else None
                if (
                    val is None
                    or val.shape != tuple(tensor_ty.shape)
                    or expected_dt is None
                    or val.dtype != expected_dt
                ):
                    raise ValueError(f"weight signature mismatch for {name}")
            used_weights.add(name)
        if used_weights != set(weights_copy):
            raise ValueError("weight bindings differ from native signature")
        return (
            resolved_inputs,
            explicit_outputs if explicit_outputs is not None else resolved_outputs,
        )


def _stablehlo_shapes(input_shapes):
    """The importer option for one static shape, or None, for each argument in order."""
    if input_shapes is None:
        return []
    texts = []
    for shape in input_shapes if isinstance(input_shapes, (tuple, list)) else [input_shapes]:
        if shape is not None and not (
            isinstance(shape, (tuple, list)) and all(type(d) is int and d >= 0 for d in shape)
        ):
            raise CompilationError(
                "ConflictingConstraints", "import", "input_shapes needs one static shape or None for each argument"
            )
        texts.append("-" if shape is None else "x".join(map(str, shape)))
    return ["--shapes=" + "".join(text + ";" for text in texts)]


def _compile_stablehlo_native(
    text,
    *,
    weights=None,
    output_names=None,
    work_dir,
    config=DeploymentConfig(),
    tools=None,
    input_shapes=None,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
):
    if output_names is not None and (
        isinstance(output_names, (str, bytes, bytearray))
        or any(type(k) is not str or not k for k in output_names)
        or len(set(output_names)) != len(output_names)
    ):
        raise ValueError("invalid output names")
    if tools is None:
        tools = _tools(config)
    target = _target(config)
    importer = _resolve_importer(tools)
    weights_copy = {k: np.array(v, copy=True, order="C") for k, v in (weights or {}).items()}

    with tempfile.TemporaryDirectory() as td:
        hlo_path = Path(td) / "module.mlir"
        if isinstance(text, (bytes, bytearray)):
            hlo_path.write_bytes(text)
        else:
            hlo_path.write_text(text)
        command = [importer, "--format=stablehlo", *_stablehlo_shapes(input_shapes), str(hlo_path)]
        ir0 = invoke_tool(command)
        names = _validate_stablehlo_ir0(ir0, weights_copy, output_names)
        state = _state_options(config, *names)
        if state:
            ir0 = invoke_tool([*command, *state])

    return _compile_native_ir0(
        ir0,
        weights=weights_copy,
        output_names=output_names,
        work_dir=work_dir,
        config=config,
        tools=tools,
        target=target,
        importer=importer,
        sequence_capacity=sequence_capacity,
        element_capacity=element_capacity,
        string_capacity=string_capacity,
    )


def _compile_native_ir0(
    ir0,
    *,
    weights,
    output_names,
    work_dir,
    config,
    tools,
    target,
    importer,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
    input_alias_map=None,
    state_alias_map=None,
    initial_defaults=None,
):
    """Compile imported IR-0 on the native route and publish the bundle."""
    binding = tuple(config.binding) if config.binding else tuple(range(config.ranks))
    native_opts = dict(
        sequence_capacity=sequence_capacity,
        element_capacity=element_capacity,
        string_capacity=string_capacity,
        approximate_f32_matmul=config.approximate_f32_matmul,
        image_limit=config.image_limit,
        sram_words=config.sram_words,
    )
    if config.ranks > 1:
        native_opts.update(
            ranks=list(range(config.ranks)),
            binding=list(binding),
            placement=list(config.owners) if config.owners else None,
            mode="explicit" if config.owners else "automatic",
            stages=config.stages,
        )

    def build(optimize):
        texts, manifest, ir_sha256 = compile_group(ir0, config.profile, tools, dict(native_opts, optimize=optimize))
        if manifest.get("format") == "indexed-dma-v1":
            from ._indexed_io import qualify as qualify_indexed

            if weights or input_alias_map or state_alias_map or initial_defaults or output_names:
                raise CompilationError("UnsupportedSignature", "indexed-io", "requires self-contained physical ports")
            result = qualify_indexed(texts, manifest, ir_sha256, target, config, optimize, None)
            return result, dict(route=result["route"], binding=binding, plan=digest(result["plan"]),
                                optimized=optimize, ir_sha256=ir_sha256, schedule_span=result["cycles"],
                                image_bytes=result["image_bytes"]), ir_sha256
        abi = manifest["vector_abi"]
        src_ins = _native_abi.public_ports(abi, "inputs", include_weights=False)
        input_aliases = {}
        state_aliases = {}
        final_names = None
        by_name = {p.get("name"): p for p in abi["input_types"]}
        src_in_names = {p["name"] for p in src_ins}
        if input_alias_map:
            if not isinstance(input_alias_map, dict):
                raise ValueError("input aliases must be a mapping")
            reserved = {p.get("name") for p in abi["input_types"] if p.get("role") in ("weight", "state")}
            for src_name, pub_name in input_alias_map.items():
                if type(src_name) is not str or not src_name or type(pub_name) is not str or not pub_name:
                    raise ValueError("input aliases must be non-empty strings")
                if src_name == pub_name:
                    continue
                if src_name not in src_in_names or by_name.get(src_name, {}).get("role") != "data":
                    raise ValueError(f"cannot alias non-data or unknown port {src_name!r} -> {pub_name!r}")
                if pub_name in reserved:
                    raise ValueError(f"cannot alias data port {src_name!r} to reserved port {pub_name!r}")
                input_aliases[src_name] = pub_name
        if state_alias_map:
            if not isinstance(state_alias_map, dict):
                raise ValueError("state aliases must be a mapping")
            init_def_keys = set(initial_defaults or ())
            for src_name, pub_name in state_alias_map.items():
                if type(src_name) is not str or not src_name or type(pub_name) is not str or not pub_name:
                    raise ValueError("state aliases must be non-empty strings")
                if src_name == pub_name:
                    continue
                if src_name not in src_in_names or by_name.get(src_name, {}).get("role") != "state":
                    continue  # immutable weight or non-mutated buffer; no state port to rename
                if src_name not in init_def_keys:
                    raise ValueError(f"state alias {src_name!r} -> {pub_name!r} lacks initial supplied default")
                state_aliases[src_name] = pub_name
        if input_aliases or state_aliases:
            all_aliases = {**input_aliases, **state_aliases}
            final_names = tuple(all_aliases.get(p["name"], p["name"]) for p in src_ins)
            if len(set(final_names)) != len(final_names):
                raise ValueError("input/state aliases must be bijective with visible input ports")
        inputs_sig = _native_abi.public_ports(abi, "inputs", include_weights=False, names=final_names)
        outputs_sig = _native_abi.public_ports(
            abi, "outputs", names=None if output_names is None else tuple(output_names)
        )
        _check_state_ports(inputs_sig, outputs_sig, config)
        _, w_digests = _native_abi.encode_embedded_weights(weights)
        source_items = [
            manifest["source_sha256"],
            None if output_names is None else tuple(output_names),
            sorted(w_digests.items()),
        ]
        if input_aliases:
            source_items.append(("input_aliases", [list(pair) for pair in sorted(input_aliases.items())]))
        if state_aliases:
            source_items.append(("state_aliases", [list(pair) for pair in sorted(state_aliases.items())]))
        source_rev = digest(source_items)
        plan_doc = dict(
            kind="native-ir0-ir4",
            source=source_rev,
            config=digest(config),
            ranks=config.ranks,
            stages=config.stages,
            owners=list(config.owners),
            optimized=optimize,
        )
        if input_aliases:
            plan_doc["input_aliases"] = [list(pair) for pair in sorted(input_aliases.items())]
        if state_aliases:
            plan_doc["state_aliases"] = [list(pair) for pair in sorted(state_aliases.items())]
        if config.image_limit is not None:
            plan_doc["image_limit"] = config.image_limit
        if config.sram_words is not None:
            plan_doc["sram_words"] = config.sram_words
        cand_defaults = {}
        if initial_defaults:
            for dname, ditem in initial_defaults.items():
                if dname in src_in_names and by_name.get(dname, {}).get("role") == "state":
                    pub_dname = state_aliases.get(dname, dname)
                    cand_defaults[pub_dname] = ditem
        if cand_defaults:
            plan_doc["defaults_digest"] = _native_abi.defaults_value_digest(cand_defaults)
        common_doc = dict(
            version=2,
            source=source_rev,
            semantics=ir_sha256,
            plan=plan_doc,
            config=config_dict(config),
            machine=target.sha256,
            profile=target.profile,
            envelope=dict(max_inflight=1, group="synchronous", issue="serial"),
            inputs=inputs_sig,
            outputs=outputs_sig,
        )
        if cand_defaults:
            common_doc["defaults"] = cand_defaults
        if input_aliases:
            common_doc["input_aliases"] = dict(sorted(input_aliases.items()))
        if state_aliases:
            common_doc["state_aliases"] = dict(sorted(state_aliases.items()))
        layout_ports = None if weights else _build_layout_ports(abi, inputs_sig, outputs_sig)
        result = qualify_native(
            common_doc,
            texts,
            manifest,
            ir_sha256,
            binding,
            config,
            target,
            tools[2],
            layout_ports=layout_ports,
            embedded_weights=weights,
        )
        attempt = dict(
            route="static",
            binding=binding,
            plan=digest(result["plan"]),
            cycles=result["cycles"],
            image_bytes=result["image_bytes"],
            transfers=len(result["receives"]),
        )
        return result, attempt, ir_sha256

    built, attempts, failure = [], [], None
    for optimize in _forms(config):
        try:
            result, attempt, ir_sha256 = build(optimize)
        except CompilationError as exc:
            if exc.verdict == "InvariantViolation" or not config.optimize:
                raise
            failure = failure or exc
            attempts.append(dict(route="static", binding=binding, plan="native-ir0-ir4", reason=exc.reason,
                                 verdict=exc.verdict, phase=exc.phase, evidence=exc.evidence))
            continue
        attempts.append(attempt)
        built.append((result, ir_sha256))
    if not built:
        raise failure
    result, ir_sha256 = min(built, key=lambda item: item[0]["cycles"])
    result["attempts"] = attempts
    return _publish(result, work_dir, [importer, *tools], native_ir_sha256=ir_sha256)


@lru_cache(maxsize=None)
def _export_operators(importer, tool_digest):
    """Names of the PyTorch operators that the native compiler lowers or defines itself."""
    inventory = json.loads(invoke_tool([importer, "--structured-inventory"]))
    return frozenset(name for name, strategy in inventory["export"].items() if strategy).union(inventory["defined"])


def _expand_export(program, native):
    """Replace operators without a native form by PyTorch's own definition of them, and leave all others."""
    import torch
    from torch._decomp import decomposition_table

    # Definitions in terms of other ATen operators. Those in torch._refs lead to PyTorch's internal primitives.
    table = {op: f for op, f in decomposition_table.items()
             if inspect.unwrap(f).__module__ == "torch._decomp.decompositions"}
    table |= torch.export.default_decompositions()

    table = {op: f for op, f in table.items() if "torch.ops." + str(op) not in native}

    def definitions(graph_module):
        found = {}
        for part in graph_module.modules():
            for node in part.graph.nodes if isinstance(part, torch.fx.GraphModule) else ():
                op = node.target
                if node.op != "call_function" or not isinstance(op, torch._ops.OpOverload) or op in found:
                    continue
                if op in table:
                    found[op] = table[op]
                elif "torch.ops." + str(op) not in native and op._can_decompose():
                    found[op] = op.decompose
        return found

    # This call inlines gradient and autocast scopes, and turns updates in place into results of the program.
    scopes = ("wrap_with_set_grad_enabled", "wrap_with_autocast")
    if any(
        node.op == "call_function"
        and (str(node.target) in scopes or getattr(getattr(node.target, "_schema", None), "is_mutable", False))
        for part in program.graph_module.modules() if isinstance(part, torch.fx.GraphModule)
        for node in part.graph.nodes
    ):
        program = program.run_decompositions({})
    done = set()
    while pending := {op: f for op, f in definitions(program.graph_module).items() if op not in done}:
        done.update(pending)
        # One definition can use another, so all of them are present.
        program = program.run_decompositions(table | pending)
    return program


def _flat_results(program):
    """The archive cannot name PyTorch's own result types, such as that of `max`. Its results are flat anyway."""
    from torch.utils import _pytree

    entry = program.module_call_graph[0]
    try:
        _pytree.treespec_dumps(entry.signature.out_spec)
        return program
    except NotImplementedError:
        plain = _pytree.tree_structure((0,) * entry.signature.out_spec.num_leaves)
        signature = replace(entry.signature, out_spec=plain)
        program = copy(program)
        program._module_call_graph = [replace(entry, signature=signature), *program.module_call_graph[1:]]
        return program


def _export_weights(program):
    """Parameters, constants and the buffers that the program only reads, under their public names."""
    import torch

    updated = set(program.graph_signature.buffers_to_mutate.values())
    raw = {torch.bfloat16: ("bf16", torch.int16), torch.float8_e4m3fn: ("f8E4M3FN", torch.uint8)}
    kinds = {"PARAMETER": program.state_dict, "BUFFER": program.state_dict, "CONSTANT_TENSOR": program.constants}
    weights = {}
    for item in program.graph_signature.input_specs:
        store = kinds.get(item.kind.name)
        if store is not None and item.target not in updated:
            value = store.get(item.target, program.constants.get(item.target)).detach().cpu().contiguous()
            if value.dtype in raw:
                name, bits = raw[value.dtype]
                weights[item.target] = value.view(bits).numpy().view(_native_abi.abi_dtype_to_np(name))
            else:
                weights[item.target] = value.numpy()
    return weights


def _export_mutated_weight_defaults(program, mutated_weight_targets):
    """Extract initial supplied values of mutated declared role='weight' buffers as defaults."""
    import torch

    if not mutated_weight_targets:
        return {}
    updated = set(program.graph_signature.buffers_to_mutate.values()) & set(mutated_weight_targets)
    if not updated:
        return {}
    raw = {torch.bfloat16: ("bf16", torch.int16), torch.float8_e4m3fn: ("f8E4M3FN", torch.uint8)}
    kinds = {"PARAMETER": program.state_dict, "BUFFER": program.state_dict, "CONSTANT_TENSOR": program.constants}
    values = {}
    for item in program.graph_signature.input_specs:
        store = kinds.get(item.kind.name)
        if store is not None and item.target in updated:
            value = store.get(item.target, program.constants.get(item.target)).detach().cpu().contiguous()
            if value.dtype in raw:
                name, bits = raw[value.dtype]
                values[item.target] = value.view(bits).numpy().view(_native_abi.abi_dtype_to_np(name))
            else:
                values[item.target] = value.numpy()
    if not values:
        return {}
    encoded, _ = _native_abi.encode_embedded_weights(values)
    return encoded


def _default_fx_output_names(program, input_alias_map=None):
    """Derive backward-compatible default output names after final functionalization.

    User outputs are named output_0, output_1, ...; mutation outputs keep their public target name.
    """
    names = []
    used = set()
    user_idx = 0
    for spec in program.graph_signature.output_specs:
        kind = getattr(getattr(spec, "kind", None), "name", "")
        if kind == "USER_OUTPUT":
            cand = f"output_{user_idx}"
            user_idx += 1
        elif kind in ("BUFFER_MUTATION", "USER_INPUT_MUTATION") and getattr(spec, "target", None):
            target = spec.target
            cand = input_alias_map.get(target, target) if input_alias_map else target
        else:
            cand = f"output_{user_idx}"
            user_idx += 1
        name = cand
        suffix = 1
        while name in used:
            name = f"{cand}_{suffix}"
            suffix += 1
        used.add(name)
        names.append(name)
    return names


def _compile_export_program(
    program,
    *,
    output_names=None,
    work_dir,
    config=DeploymentConfig(),
    tools=None,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
    input_alias_map=None,
    state_alias_map=None,
    default_fx_outputs=False,
    mutated_weight_targets=None,
):
    import torch

    if config.route in ("compatibility", "kernel", "linked", "reference") or config.policy == "host-transfer":
        raise CompilationError("ConflictingConstraints", "export", "an exported program needs the native tensor route")
    if isinstance(program, (bytes, bytearray, memoryview)):
        program = torch.export.load(io.BytesIO(program))
    elif isinstance(program, (str, os.PathLike)):
        program = torch.export.load(program)
    elif not isinstance(program, torch.export.ExportedProgram):
        raise TypeError("expected a torch.export.ExportedProgram or a PT2 archive")
    if output_names is not None and (
        isinstance(output_names, str)
        or any(type(k) is not str or not k for k in output_names)
        or len(set(output_names)) != len(output_names)
    ):
        raise ValueError("invalid output names")
    if tools is None:
        tools = _tools(config)
    target = _target(config)
    importer = _resolve_importer(tools)
    program = _expand_export(program, _export_operators(importer, _tool_digest(importer)))
    if output_names is None and default_fx_outputs:
        out_alias_map = {**(input_alias_map or {}), **(state_alias_map or {})} or None
        output_names = _default_fx_output_names(program, input_alias_map=out_alias_map)
    with tempfile.TemporaryDirectory(prefix="tspc-export-") as folder:
        path = str(Path(folder) / "program.pt2")
        torch.export.save(_flat_results(program), path)
        ir0 = invoke_tool([
            importer,
            "--format=export",
            "--constant-buffers",
            f"--unique-dim-order={config.unique_dim_order}",
            path,
        ])
    return _compile_native_ir0(
        ir0,
        weights=_export_weights(program),
        output_names=output_names,
        work_dir=work_dir,
        config=config,
        tools=tools,
        target=target,
        importer=importer,
        sequence_capacity=sequence_capacity,
        element_capacity=element_capacity,
        string_capacity=string_capacity,
        input_alias_map=input_alias_map,
        state_alias_map=state_alias_map,
        initial_defaults=_export_mutated_weight_defaults(program, mutated_weight_targets),
    )


def compile_export(
    program,
    *,
    output_names=None,
    work_dir,
    config=DeploymentConfig(),
    tools=None,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
):
    """Compile a torch.export.ExportedProgram, or the bytes or path of a PT2 archive.

    Parameters, buffers and constants of the program become part of the bundle. Inputs keep the names of the
    exported arguments. An operator without a native form is replaced by PyTorch's own definition of it.
    """
    return _compile_export_program(
        program,
        output_names=output_names,
        work_dir=work_dir,
        config=config,
        tools=tools,
        sequence_capacity=sequence_capacity,
        element_capacity=element_capacity,
        string_capacity=string_capacity,
    )


def compile_stablehlo(
    text, *, weights=None, output_names=None, quantization=None, decoder=None, **kwargs
):
    if decoder is not None:
        from .decoder import compile_decoder

        if output_names is not None or quantization is not None:
            raise ValueError("decoder outputs and precision come from the ABI and checkpoint")
        return compile_decoder(text, decoder=decoder, checkpoint=weights, **kwargs)

    config = kwargs.get("config", DeploymentConfig())
    if (
        quantization is not None
        or config.route in ("compatibility", "kernel", "linked")
        or (config.policy == "host-transfer" and config.route == "auto")
    ):
        from .hlo_adapter import adapt

        return _compile_legacy_hlo(adapt(text, weights, output_names, quantization), **kwargs)

    return _compile_stablehlo_native(
        text, weights=weights, output_names=output_names, **kwargs
    )


def _export_weight_tensor(name, value, shape, dtype, torch, dt_map):
    """Convert a caller-supplied weight array or tensor to a CPU contiguous torch.Tensor with exact checks."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
    else:
        arr = np.array(value, copy=True, order="C")
        if arr.dtype.name == "bfloat16":
            tensor = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        elif arr.dtype.name == "float8_e4m3fn":
            tensor = torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e4m3fn)
        else:
            tensor = torch.from_numpy(arr)
    if list(tensor.shape) != list(shape) or dt_map.get(tensor.dtype) != dtype:
        raise ValueError(f"weight {name}: declared {dtype}{list(shape)}, got {tensor.dtype}{list(tensor.shape)}")
    return tensor


def _exported_step(step, arg_specs, examples, weights=None):
    """Export a step under its declared argument names, registering role='weight' inputs as buffers.

    Returns (program, runtime_names) or (None, None) if only the serving emitter in `fx` can take it.
    """
    import keyword
    from collections.abc import Mapping

    import torch

    from .fx import DT

    names = [name for name, *_ in arg_specs]
    if any(type(n) is not str or not n for n in names):
        raise ValueError("invalid argument names")
    if len(set(names)) != len(names):
        raise ValueError("duplicate argument names")
    if len(examples) != len(names):
        raise ValueError(f"{len(examples)} example arguments for {len(names)} declared arguments")
    for (name, shape, dtype, _), example in zip(arg_specs, examples):
        if list(example.shape) != list(shape) or DT.get(example.dtype) != dtype:
            raise ValueError(f"argument {name}: declared {dtype}{list(shape)}, got {example.dtype}{list(example.shape)}")

    weight_specs = [(i, name, shape, dtype) for i, (name, shape, dtype, role) in enumerate(arg_specs) if role == "weight"]
    weight_names = {name for _, name, _, _ in weight_specs}
    if weights is not None:
        if not isinstance(weights, Mapping):
            raise TypeError("weights must be a mapping")
        missing = sorted(weight_names - set(weights))
        if missing:
            raise ValueError(f"missing weights: {missing}")
        extra = sorted(set(weights) - weight_names)
        if extra:
            raise ValueError(f"unexpected weights: {extra}")

    # Build safe forward parameter names for runtime inputs while preserving logical names in ABI metadata.
    # Two-pass allocation reserves all caller-visible names before generating synthetic names.
    all_user_names = set(names)
    runtime_slots = [(i, name) for i, (name, *_, role) in enumerate(arg_specs) if role != "weight"]
    runtime_names = [name for _, name in runtime_slots]
    used_params = {"self"}
    param_by_slot = {}
    for slot, name in runtime_slots:
        if name.isidentifier() and not keyword.iskeyword(name) and not name.startswith("__tspc_") and name not in used_params:
            used_params.add(name)
            param_by_slot[slot] = name
    used_params |= all_user_names
    forward_params = []
    for slot, name in runtime_slots:
        if slot in param_by_slot:
            forward_params.append(param_by_slot[slot])
        else:
            param = f"__tspc_arg_{slot}"
            while param in used_params:
                param += "_"
            used_params.add(param)
            forward_params.append(param)

    # Register supplied weights (never examples) as buffers on the wrapper module.
    weight_tensors = {}
    if weights is not None:
        for slot, name, shape, dtype in weight_specs:
            weight_tensors[slot] = _export_weight_tensor(name, weights[name], shape, dtype, torch, DT)
    elif weight_specs:
        # Defer raising until after checking for custom serving ops below.
        for slot, _, _, _ in weight_specs:
            weight_tensors[slot] = examples[slot].detach().cpu().contiguous()

    reserved_attrs = set(dir(torch.nn.Module)) | set(torch.nn.Module().__dict__) | {"step"}
    buf_names = {}
    used_bufs = set(reserved_attrs)
    for slot, name, _, _ in weight_specs:
        if name and "." not in name and not name.startswith("__tspc_") and name not in used_bufs:
            used_bufs.add(name)
            buf_names[slot] = name
    used_bufs |= all_user_names
    for slot, name, _, _ in weight_specs:
        if slot not in buf_names:
            bname = f"__tspc_weight_{slot}"
            while bname in used_bufs:
                bname += "_"
            used_bufs.add(bname)
            buf_names[slot] = bname

    weight_slot_set = {slot for slot, *_ in weight_specs}
    total_args = len(arg_specs)
    runtime_pos = {slot: pos for pos, (slot, _) in enumerate(runtime_slots)}

    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.step = step
            for slot, bname in buf_names.items():
                self.register_buffer(bname, weight_tensors[slot].clone())

        def forward(self, *runtime_args):
            full = [
                getattr(self, buf_names[i]) if i in weight_slot_set else runtime_args[runtime_pos[i]]
                for i in range(total_args)
            ]
            return self.step(*full)

    kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
    Step.forward.__signature__ = inspect.Signature([inspect.Parameter(p, kind) for p in ("self", *forward_params)])
    runtime_examples = tuple(examples[slot].clone() for slot, _ in runtime_slots)
    with torch.no_grad():
        # Of two examples with common storage, PyTorch would give one a symbolic shape.
        program = torch.export.export(Step(), runtime_examples, strict=False)
    if any(str(node.target).startswith(("opentsp.", "porbeagle.")) for node in program.graph.nodes):
        return None, None, None, None
    if weight_specs and weights is None:
        raise ValueError(f"missing weights: {sorted(weight_names)}")
    alias_map = {param: orig for param, orig in zip(forward_params, runtime_names, strict=True) if param != orig}
    state_alias_map = {buf_names[slot]: name for slot, name, _, _ in weight_specs if buf_names[slot] != name}
    return program, alias_map or None, state_alias_map or None, frozenset(buf_names.values()) or None


def compile_fx(step, arg_specs, examples, **kwargs):
    """Compile a PyTorch step. Serving operators of `tspc.ops` and kernel routes use the emitter in `fx`."""
    from .fx import module

    config = kwargs.get("config", DeploymentConfig())
    native = config.route in ("auto", "native", "static") and config.policy != "host-transfer"
    if native and all(kwargs.get(k) is None for k in ("decoder", "quantization")):
        program, input_alias_map, state_alias_map, mutated_weight_targets = _exported_step(step, arg_specs, examples, weights=kwargs.get("weights"))
        if program is not None:
            names = kwargs.pop("output_names", None)
            options = {k: v for k, v in kwargs.items() if k not in ("decoder", "weights", "quantization")}
            return _compile_export_program(
                program,
                output_names=names,
                input_alias_map=input_alias_map,
                state_alias_map=state_alias_map,
                default_fx_outputs=(names is None),
                mutated_weight_targets=mutated_weight_targets,
                **options,
            )
    page_size = getattr(kwargs.get("decoder"), "page_size", None)
    return compile_stablehlo(module(step, arg_specs, examples, page_size=page_size), **kwargs)


def compile_onnx(
    source,
    *,
    work_dir,
    config=DeploymentConfig(),
    input_shapes=None,
    tools=None,
    sequence_capacity=None,
    element_capacity=None,
    string_capacity=None,
    stop_index=None,
):
    if tools is None:
        tools = _tools(config)
    if stop_index is not None and (config.policy != "device-resident" or config.route not in ("auto", "static")
                                   or config.scratch_slots is not None):
        raise CompilationError("ConflictingConstraints", "config", "a stop index needs indexed device I/O")
    _target(config)
    if config.route in ("compatibility", "kernel", "linked") or (
        config.policy == "host-transfer" and config.route == "auto"
    ):
        from .compatibility import build

        if config.image_limit is not None or config.sram_words is not None:
            raise CompilationError(
                "ConflictingConstraints",
                "config",
                "image_limit and sram_words are only enforced on the native-ir0-ir4 route",
            )
        if not all(tools):
            raise CompilationError(
                "PlanningUnresolved", "native", "requires TSPC_OPT and TSPC_SCHED"
            )
        if (config.route == "linked" and config.ranks < 2) or (
            config.route == "kernel" and config.ranks != 1
        ):
            raise CompilationError("ConflictingConstraints", "native", "incorrect rank count")
        return _publish(
            build(source, config, tools, input_shapes, kernel=config.route in ("kernel", "linked")),
            work_dir,
            tools,
        )
    if (
        config.route == "reference"
        or config.scratch_slots is not None
    ):
        if config.image_limit is not None or config.sram_words is not None:
            raise CompilationError(
                "ConflictingConstraints",
                "config",
                "image_limit and sram_words are only enforced on the native-ir0-ir4 route",
            )
        from .semantic import import_program

        program, store = import_program(source, input_shapes=input_shapes)
        return compile_program(program, store, work_dir=work_dir, config=config, tools=tools)
    return _compile_onnx_native(
        source,
        work_dir=work_dir,
        config=config,
        input_shapes=input_shapes,
        tools=tools,
        sequence_capacity=sequence_capacity,
        element_capacity=element_capacity,
        stop_index=stop_index,
        string_capacity=string_capacity,
    )


def _compile_legacy_hlo(source, *, work_dir, config=DeploymentConfig(), tools=None):
    if tools is None:
        tools = _tools(config)
    _target(config)
    from .compatibility import build
    from .hlo_adapter import import_module

    if not all(tools):
        raise CompilationError(
            "PlanningUnresolved", "native", "requires TSPC_OPT and TSPC_SCHED"
        )
    if (config.route == "linked" and config.ranks < 2) or (
        config.route == "kernel" and config.ranks != 1
    ):
        raise CompilationError("ConflictingConstraints", "native", "incorrect rank count")
    if config.route in ("compatibility", "kernel", "linked") or (
        config.policy == "host-transfer" and config.route == "auto"
    ):
        return _publish(
            build(source, config, tools, None, kernel=config.route in ("kernel", "linked")),
            work_dir,
            tools,
        )
    try:
        program, store = import_module(source)
        return compile_program(program, store, work_dir=work_dir, config=config, tools=tools)
    except CompilationError as exc:
        if (
            config.route != "auto"
            or config.scratch_slots
            or config.owners
            or config.binding
            or (config.ranks != 1 and config.stages != config.ranks)
            or config.state
            or exc.verdict not in ("UnsupportedSignature", "PlanningUnresolved")
        ):
            raise
        record = build(source, config, tools, None, kernel=True)
        record["attempts"][:0] = exc.evidence.get(
            "attempts", [dict(route="semantic", reason=str(exc))]
        )
        return _publish(record, work_dir, tools)
