"""Portable deployment bundles and fail-closed cluster admission."""

from collections import defaultdict, deque
from copy import deepcopy
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import re
import tempfile
from pathlib import Path

from tspc import machine, topology as fabric
from tspc.faults import AdmissionError, DeviceFault
from tspc._tensor_contract import TensorTransportRequired, validate_tensor_ports
from tspc.driver import supported_capabilities
from tspc.quantization import QuantizationSpec


@dataclass(frozen=True)
class DeploymentManifest:
    root: Path
    data: dict

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        try:
            return cls(path.parent, json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            raise AdmissionError(f"cannot read deployment {path}: {exc}") from exc

    def artifact(self, relative, *, parent=None):
        base = self.root if parent is None else parent
        path = (base / relative).resolve()
        _require(not Path(relative).is_absolute() and path.is_relative_to(self.root),
                 f"artifact path escapes bundle: {relative}")
        _require(path.is_file(), f"missing artifact: {relative}")
        return path

    def tensor_signature(self):
        """Logical tensor ports, independent of native launch granularity."""
        if self.data.get('execution_kind') == 'tensor':
            return deepcopy(self.data['tensor_signature'])
        if self.data.get('execution_kind') != 'tensor_graph':
            raise AdmissionError('expected a named tensor program')
        inputs = [{field: deepcopy(arg[field]) for field in ('name', 'shape', 'dtype')}
                  for arg in self.data['arguments'] if arg['role'] == 'runtime']
        outputs = [{'name': name, 'shape': list(spec['shape']),
                    'dtype': 'i64' if name in self.data['index_outputs'] else spec['dtype']}
                   for name, spec in zip(self.data['output_names'], self.data['output_specs'], strict=True)]
        return {'inputs': inputs, 'outputs': outputs}

    def topology(self):
        try:
            return json.loads(self.artifact(self.data["topology"]).read_text())
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise AdmissionError(f"invalid bundle topology: {exc}") from exc


@dataclass(frozen=True)
class LoadedTemplate:
    manifest: dict
    arg_specs: list
    out_specs: list
    l1_text: str
    assembly: tuple[tuple[Path, str], ...]


@dataclass(frozen=True)
class Admission:
    _manifest: DeploymentManifest
    _templates: dict[str, LoadedTemplate]
    _machine_digest: str
    reservation: object = None

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    @property
    def templates(self):
        return deepcopy(self._templates)


def _require(condition, message):
    if not condition:
        raise AdmissionError(message)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _topology_links(topology, ports):
    count = topology["chips"]
    _require(_integer(count, 1), "topology must declare a positive chip count")
    peers = {}
    adjacent = defaultdict(set)
    for link in topology["links"]:
        a, b = tuple(link["a"]), tuple(link["b"])
        for chip, port in (a, b):
            _require(_integer(chip) and chip < count and _integer(port) and port < ports,
                     f"invalid topology endpoint {(chip, port)}")
        _require(a not in peers and b not in peers, f"duplicate link endpoint: {a} or {b}")
        if count > 264 and a[0] // 256 != b[0] // 256:
            _require(a[1] >= 11 and b[1] >= 11, f"invalid inter-rack link {a} -> {b}")
        peers[a], peers[b] = b, a
        adjacent[a[0]].add(b[0])
        adjacent[b[0]].add(a[0])
    return peers, adjacent


def _connected_component(adjacency, start, components):
    if start not in components:
        queue = deque([start])
        components[start] = start
        while queue:
            for chip in adjacency[queue.popleft()]:
                if chip not in components:
                    components[chip] = start
                    queue.append(chip)
    return components[start]


def _artifact_bytes(bundle, path, expected=None):
    relative = path.relative_to(bundle.root).as_posix()
    contents = path.read_bytes()
    indexed = bundle.data.get("artifacts")
    if indexed is not None and expected is None:
        expected = indexed[relative]
        _require(isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", expected),
                 f"invalid artifact digest: {relative}")
    if expected is not None:
        _require(sha256(contents).hexdigest() == expected, f"artifact digest mismatch: {relative}")
    return contents


def _load_template(bundle, template, config, *, quantization, runtime_dtypes=("f32", "i32")):
    """Load shared native metadata under the caller's validated precision policy."""
    _require(quantization is None or isinstance(quantization, QuantizationSpec),
             'template precision requires a validated quantization descriptor')
    def precision_matches(value):
        try:
            return QuantizationSpec.from_json(value) == quantization
        except ValueError:
            return False
    profile = config.profile
    path = bundle.artifact(template["system_manifest"])
    system = json.loads(_artifact_bytes(bundle, path))
    chips = template["chips"]
    _require(_integer(chips, 1) and chips <= 512, "stage chip count must be 1..512")
    _require(type(system.get("version", 1)) is int and system.get("version", 1) == 1,
             "unsupported SystemManifest version")
    _require(_integer(system["chips"], 1) and system["chips"] == chips == len(system["chip"]),
             "inconsistent template chip count")
    _require(system["machine"]["profile"] == profile, "stage machine profile mismatch")
    if quantization is not None:
        _require(precision_matches(system.get('quantization')),
                 'compiled precision disagrees with the quantization descriptor')
        projections, integer_mxm = system.get('quantized_projection_count'), system.get('quantized_integer_mxm_count')
        _require(_integer(projections) and _integer(integer_mxm) and (not projections or integer_mxm > 0),
                 'compiled quantization lacks integer projection evidence')
    else:
        _require('quantization' not in system, 'unexpected compiled precision without a quantization policy')
    _require(system["machine"].get("sha256", config.sha256) == config.sha256,
             "stage machine description digest mismatch")
    layout = system["state_layout"]
    _require(type(layout["version"]) is int and layout["version"] == 1 and layout["machine_profile"] == profile,
             "incompatible stage state layout")
    lanes = layout.get("vl", config.vlanes)
    _require(_integer(lanes, 1) and lanes == config.vlanes, "compiled machine lane width mismatch")
    for tensor in layout["tensors"]:
        for placement in tensor["placements"]:
            chip = placement["chip"]
            _require(_integer(chip) and chip < chips, f"invalid state placement chip {chip}")
    assembly = []
    for chip in system["chip"]:
        source = bundle.artifact(chip["ots"], parent=path.parent)
        assembly.append((source, sha256(_artifact_bytes(bundle, source)).hexdigest()))
        chip["ots"] = str(source)
    plan = json.loads(_artifact_bytes(bundle, bundle.artifact(template["stage_plan"])))
    _require(type(plan["version"]) is int and plan["version"] == 1 and plan["profile"] == profile,
             "incompatible stage PlanSpec")
    if quantization is not None:
        _require(plan.get('weight_dtype') == 'w4a8' and precision_matches(plan.get('quantization')),
                 'compiled stage PlanSpec precision disagrees with deployment')
    else:
        _require('quantization' not in plan and plan.get('weight_dtype') != 'w4a8',
                 'unexpected stage PlanSpec precision without a quantization policy')
    _require(bool(plan["meshes"]) and bool(plan["stages"]), "stage PlanSpec needs a mesh and a stage")
    for field in ("rows", "page_size"):
        value = plan.get(field, bundle.data[field])
        _require(_integer(value, 1) and value == bundle.data[field], f"compiled stage {field} mismatch")
    l1 = _artifact_bytes(bundle, bundle.artifact(template["l1_mlir"])).decode()
    args, outs = template["arg_specs"], template["out_specs"]
    role_dtypes = {"runtime": runtime_dtypes, "weight": ("f16", "f32", "f8E4M3FN", "i8"),
                   "state": ("f16", "f32")}
    _require(all(isinstance(name, str) and name and role in ("runtime", "weight", "state") and
                 dtype in role_dtypes[role] and all(_integer(dim, 1) for dim in shape)
                 for name, shape, dtype, role in args), "invalid template argument specification")
    _require(all(dtype in ("f16", "f32", "i32") and all(_integer(dim, 1) for dim in shape) for shape, dtype in outs),
             "invalid template output specification")
    if "decoder_pipeline" in bundle.data:
        from tspc.decoder import verify
        verify(bundle, template, system, config, l1)
    return LoadedTemplate(system, args, outs, l1, tuple(assembly))


def admit_collective(artifact, *, allocated_chips=None, topology=None, expected_execution_sha256=None):
    """Admit a typed collective without creating or writing a device."""
    from tspc._collective_admission import admit
    return admit(artifact, allocated_chips=allocated_chips, topology=topology,
                 expected_execution_sha256=expected_execution_sha256)


def _covers_slots(placements, capacity):
    """Verify every compiled head has a contiguous address span in each local DP group."""
    groups = defaultdict(list)
    for p in placements:
        groups[p.get("dp_rank", 0)].append(p)
    for group in groups.values():
        heads = group[0]["total_heads"]
        edges = sorted({0, heads, *(p["head_start"] for p in group),
                        *(p["head_start"] + p["head_count"] for p in group)})
        for head in edges[:-1]:
            end = 0
            for start, count in sorted((p["slot_start"], p["slot_count"]) for p in group
                                       if p["head_start"] <= head < p["head_start"] + p["head_count"]):
                if start > end:
                    break
                end = max(end, start + count)
            if end < capacity:
                return False
    return bool(groups)


def _validate_state_addressing(data, stage, system):
    chips = system["chip"]
    descriptors = system.get("arg_listing", [])
    declared = stage.setdefault("state_addressing", {})
    tensors = {tensor["origin"]: tensor for tensor in system["state_layout"]["tensors"]}
    _require(declared.keys() <= tensors.keys(), "unknown state addressing declaration")
    for name, tensor in tensors.items():
        placements = tensor["placements"]
        if not placements:
            _require(name not in declared, "declared state has no compiled placement")
            continue
        storage = placements[0]["storage"]
        _require(all(p["storage"] == storage for p in placements), "mixed state storage kinds")
        semantic = tensor.get('kind', '')
        _require(semantic in ('', 'kv_pool', 'state_dim', 'state_segmented'),
                 'state layout has an unknown semantic kind')
        if semantic in ('state_dim', 'state_segmented'):
            _require(storage == 'spool', 'state layout sequence semantics require spool storage')
        if semantic == 'kv_pool':
            _require(storage == 'kv_pool', 'state layout KV semantics require KV storage')
        if storage == 'spool':
            import math
            vl = system['state_layout'].get('vl')
            if vl is None:
                vl = machine.load(data['profile']).vlanes
            _require(_integer(vl, 1), 'state layout requires a positive vector width')
            for placement in placements:
                local = list(tensor['logical_shape'])
                _require(len(local) >= 2 and all(_integer(dim, 1) for dim in local),
                         'state layout requires positive sequence dimensions')
                axis = placement.get('axis', 0)
                _require(_integer(axis) and axis < len(local), 'state layout has an invalid sequence axis')
                if 'sizes' in placement:
                    sizes = placement['sizes']
                    _require(isinstance(sizes, list) and sizes and all(_integer(n, 1) for n in sizes),
                             'state layout has invalid sequence segment sizes')
                    local[axis] = sum(sizes)
                elif 'size' in placement:
                    local[axis] = placement['size']
                    _require(_integer(local[axis], 1), 'state layout has an invalid local sequence size')
                inner = local[1:]
                while len(inner) > 1 and inner[-1] == 1:
                    inner.pop()
                stride = math.prod(inner[:-1]) * ((inner[-1] + vl - 1) // vl)
                _require(placement['stride'] == stride and placement['rows'] == local[0] * stride and
                         placement['cols'] == min(vl, inner[-1]),
                         'state layout sequence stride/rows/columns disagree with logical geometry')
        address = declared.get(name)
        maps = [m for p in placements for m in chips[p["chip"]].get("runtime", [])
                if m["kind"] in ("vmap", "kmap") and m["sym"] == p["sym"]]
        bound = [descriptors[m["arg"]][0] for m in maps if "arg" in m and descriptors]
        paged = "slots" in bound or ("arg_listing" not in system and bool(maps))
        if address is None:
            kind = "explicit"
            if storage == "kv_pool" and (paged or (not bound and tensor["logical_shape"][0] == data["slots"])):
                kind = "token"
            if storage == "spool" and tensor["logical_shape"][0] == data["state_slots"] + 1:
                kind = "sequence"
            address = declared[name] = {"granularity": kind}
        kind = address["granularity"]
        group = address.get("tokens_per_entry", 1)
        _require(kind in ("token", "group", "sequence", "explicit") and _integer(group, 1),
                 "invalid state addressing declaration")
        if paged:
            _require(kind == "token", f"compiled state {name} uses token slot addressing; recompile legacy auxiliary pools")
        if kind in ("token", "group"):
            _require(storage == "kv_pool" and data["page_size"] % group == 0 and (kind != "token" or group == 1),
                     "invalid paged state storage or group width")
            capacity = (data["slots"] + group - 1) // group
            _require(tensor["logical_shape"][0] >= capacity and _covers_slots(placements, capacity),
                     f"compiled state {name} does not cover declared slot capacity")
        if kind == "sequence":
            _require(storage == "spool" and tensor["logical_shape"][0] == data["state_slots"] + 1 and
                     all(p["rows"] == (data["state_slots"] + 1) * p["stride"] for p in placements),
                     "sequence state needs a spool with a padding sink")
        if storage == "kv_pool":
            for p in placements:
                pool = next((pool for pool in chips[p["chip"]]["pools"] if pool["sym"] == p["sym"]), None)
                _require(pool is not None and pool["rows"] == p["rows"] == p["slot_count"] and
                         pool["cols"] == p["cols"] == p["head_count"] * p["head_dim"] and
                         0 <= p["slot_start"] <= p["total_slots"] - p["slot_count"] and
                         0 <= p["head_start"] <= p["total_heads"] - p["head_count"],
                         f"invalid compiled placement for state {name}")


def admit_cluster(
    manifest,
    allocated_chips,
    topology,
    *,
    profile=None,
    expected_execution_sha256=None,
    expected_source_sha256=None,
    expected_machine_sha256=None,
    registry=None,
):
    """Validate all deployment instances without creating or mutating any device."""
    reservation = None
    try:
        allocated_chips = tuple(allocated_chips)
        _require(bool(allocated_chips) and all(_integer(chip) for chip in allocated_chips) and
                 len(set(allocated_chips)) == len(allocated_chips),
                 'allocated chip IDs must be unique nonnegative integers')
        snapshot = DeploymentManifest(manifest.root, deepcopy(manifest.data))
        if expected_execution_sha256 is not None:
            from tspc.artifact_cache import artifact_key
            _require(artifact_key(snapshot.data) == expected_execution_sha256, 'unexpected deployment identity')
        if snapshot.data.get('execution_kind') == 'tensor_graph':
            from tspc._graph_runtime import admit_graph
            adm = admit_graph(snapshot, allocated_chips, topology, profile)
        else:
            adm = _admit(snapshot, allocated_chips, topology, profile)
        if expected_machine_sha256 is not None:
            _require(adm._machine_digest == expected_machine_sha256, "unexpected machine digest")
        if expected_source_sha256 is not None and hasattr(adm, "templates"):
            for tmpl in adm.templates.values():
                src = tmpl.manifest.get("source_sha256")
                _require(src == expected_source_sha256, "unexpected source digest")
        if registry is not None:
            reservation = registry.reserve(snapshot.data["profile"], allocated_chips)
            adm = replace(adm, reservation=reservation)
        return adm
    except AdmissionError:
        if reservation is not None:
            reservation.release(force=True)
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError, DeviceFault) as exc:
        if reservation is not None:
            reservation.release(force=True)
        raise AdmissionError(f"invalid deployment: {exc}") from exc


def _admit(bundle, allocated_chips, topology, profile):
    data = bundle.data
    kind = data.get("execution_kind", "decoder")
    _require(kind in ("decoder", "tensor"), "unsupported execution kind")
    required = data.get("required_capabilities", [])
    _require(isinstance(required, list) and all(isinstance(name, str) for name in required),
             "required_capabilities must be a list of feature names")
    _require(len(required) == len(set(required)), "required capabilities must be unique")
    _require(set(required) <= supported_capabilities(kind), "unsupported required capabilities")
    _require(("decoder_pipeline" in data) == ("synchronous_decoder_pipeline_v2" in required),
             "missing decoder pipeline or required capability")
    _require(type(data["version"]) is int and data["version"] == 1 and data["contract_version"] in ("0.1", "0.2"),
             "unsupported deployment or contract version")
    if data['contract_version'] == '0.1':
        _require(kind == 'decoder' and not required, 'tensor execution and required capabilities need contract 0.2')
    if data.get("variants"):
        raise DeviceFault("UNSUPPORTED_FEATURE", "sealed program variants require a variant-aware loader",
                          scope="cluster", recoverable=True, pre_side_effect=True)
    target = data["profile"]
    _require(profile is None or target == profile, "allocated machine profile mismatch")
    _require(re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", target), "invalid profile name")
    config = machine.load(target)
    _require(config.planes_per_hemisphere >= 2,
             f"profile {target} is below supported floor (requires mxm.planes_per_hemisphere >= 2, got {config.planes_per_hemisphere})")
    _require(machine.supports_placement(config.slices_per_hemisphere),
             f"profile {target} is below supported floor (requires 12 compact slices or slices_per_hemisphere >= 16, got {config.slices_per_hemisphere})")
    for field, minimum in (("dp_replicas", 1), ("rows", 1), ("groups", 1), ("slots", 0), ("state_slots", 0)):
        _require(_integer(data[field], minimum), f"invalid {field}")
    page = data["page_size"]
    _require(_integer(page, 1) and not page & (page - 1), "page_size must be a positive power of two")
    _require(data["weight_dtype"] in ("f16", "fp8", "w4a8"), "invalid weight_dtype")
    if data['weight_dtype'] == 'w4a8':
        from tspc.quantization import QuantizationSpec
        descriptor = QuantizationSpec.from_json(data.get('quantization'))
        capability = f'quantized_w4a8_v{descriptor.version}'
        _require(capability in required and data['contract_version'] == '0.2',
                 f'quantization capability {capability} requires contract 0.2')
    else:
        _require('quantization' not in data, 'quantization descriptor requires weight_dtype w4a8')
    _require(data["input_mode"] in ("hidden_states", "token_ids"), "invalid input_mode")
    _require(data["output_mode"] in ("full_logits", "top_k", "greedy_id"), "invalid output_mode")
    if data["output_mode"] == "top_k":
        _require(_integer(data["top_k"], 1) and data["top_k"] <= data["vocab_size"], "invalid top_k")
    executes = data["executes"]
    _require(isinstance(executes, list) and all(isinstance(op, str) and op for op in executes),
             "invalid executes entries")
    _require(_integer(data["vocab_size"], 1) and _integer(data["layers"], 1) and
             _integer(data.get("window", 0)) and isinstance(data["model_id"], str) and bool(data["model_id"]),
             "invalid model metadata")
    cap = data.get("capacity", {})
    context = cap.get("context", data["slots"])
    _require(_integer(context) and context <= data["slots"], "invalid context capacity")

    ports = config.c2c["links"]
    peers, adjacency = _topology_links(topology, ports)
    expected, _ = _topology_links(json.loads(_artifact_bytes(bundle, bundle.artifact(data["topology"]))), ports)
    _require(all(peers.get(a) == b for a, b in expected.items()), "required topology link is missing")

    templates = {key: _load_template(bundle, template, config,
                 runtime_dtypes=("f32", "i32", "f16") if kind == "tensor" else ("f32", "i32"),
                 quantization=descriptor if data['weight_dtype'] == 'w4a8' else None)
                 for key, template in data["templates"].items()}
    if data['weight_dtype'] == 'w4a8':
        _require(sum(t.manifest['quantized_projection_count'] for t in templates.values()) > 0,
                 'compiled quantization contains no quantized projections')
    template_ids = [template["tmpl_id"] for template in data["templates"].values()]
    _require(len(template_ids) == len(set(template_ids)), "duplicate template ID")
    allocation = set(allocated_chips)
    instances = {}
    ranks = defaultdict(set)
    used_chips = set()
    for stage in data["stages"]:
        rank, sid = stage["dp_rank"], stage["stage_id"]
        _require(_integer(rank) and rank < data["dp_replicas"] and _integer(sid), "invalid stage instance key")
        _require((rank, sid) not in instances, f"duplicate stage instance {(rank, sid)}")
        key = stage["tmpl_key"]
        template = templates[key]
        _require(data["templates"][key]["tmpl_id"] == stage["template_id"], "inconsistent template ID")
        chips = stage["phys_chips"]
        _require(len(chips) == template.manifest["chips"], "stage allocation has wrong chip count")
        for chip in chips:
            _require(_integer(chip) and chip < topology["chips"] and chip in allocation,
                     f"chip {chip} is outside the allocation")
            _require(chip not in used_chips, f"duplicate physical chip {chip}")
            used_chips.add(chip)
        local = template.manifest["topology"]
        local_links = local["links"] if isinstance(local, dict) else ({"a": a, "b": b} for a, b in local)
        for edge in local_links:
            a, b = edge["a"], edge["b"]
            if a == b:
                continue
            _require(_integer(a[0]) and a[0] < len(chips) and _integer(b[0]) and b[0] < len(chips),
                     "invalid local topology chip")
            _require(peers.get((chips[a[0]], a[1])) == (chips[b[0]], b[1]),
                     "missing physical link for a stage's compiled topology")
        _validate_state_addressing(data, stage, template.manifest)
        io = stage["stage_io"]
        _require(len(io["in_keys"]) == len(template.arg_specs) and
                 len(io["out_keys"]) == len(io["out_returns"]) == len(template.out_specs),
                 f"stage {(rank, sid)} has inconsistent I/O metadata")
        _require(len(set(io["in_keys"])) == len(io["in_keys"]) and
                 len(set(io["out_keys"])) == len(io["out_keys"]), "duplicate stage I/O key")
        ranks[rank].add(sid)
        instances[(rank, sid)] = (stage, template)
    _require(bool(ranks[0]) and ranks[0] == set(range(len(ranks[0]))) and
             all(ranks[rank] == ranks[0] for rank in range(data["dp_replicas"])),
             "replicas must have identical contiguous stage IDs")

    destinations = set()
    components = {}
    for edge in data["boundaries"]:
        rank, src, dst = edge["dp_rank"], edge["src_stage"], edge["dst_stage"]
        source, source_template = instances[(rank, src)]
        dest, dest_template = instances[(rank, dst)]
        _require(src < dst, "boundary must point forward")
        key = (rank, dst, edge["in_key"])
        _require(key not in destinations, f"duplicate producer for {key}")
        destinations.add(key)
        src_index = source["stage_io"]["out_keys"].index(edge["out_key"])
        dst_index = dest["stage_io"]["in_keys"].index(edge["in_key"])
        expected_spec = [edge["shape"], edge["dtype"]]
        _require(source_template.out_specs[src_index] == expected_spec and
                 dest_template.arg_specs[dst_index][1:3] == expected_spec and
                 dest_template.arg_specs[dst_index][3] == "runtime" and
                 not edge["out_key"].startswith("state:") and edge["dtype"] == "f32",
                 "boundary shape, dtype, or role mismatch")
        a, b = edge["src_chip"], edge["dst_chip"]
        _require(a in source["phys_chips"] and b in dest["phys_chips"], "boundary chip ownership mismatch")
        _require(_connected_component(adjacency, a, components) == _connected_component(adjacency, b, components),
                 "missing inter-stage route")
    width = 2 if data["output_mode"] == "greedy_id" else data["vocab_size"]
    for rank in range(data["dp_replicas"]):
        outputs = []
        for sid in sorted(ranks[rank]):
            stage, template = instances[(rank, sid)]
            for key in stage["stage_io"]["in_keys"]:
                _require(not key.startswith("ssa:") or (rank, sid, key) in destinations,
                         f"stage {(rank, sid)} lacks a producer for {key}")
            for index, ret in enumerate(stage["stage_io"]["out_returns"]):
                _require(type(ret) is int and ret >= -1, "invalid result ordinal")
                if ret < 0:
                    continue
                _require(not stage["stage_io"]["out_keys"][index].startswith("state:"),
                         "state output cannot be the serving result")
                outputs.append((ret, template.out_specs[index]))
        if kind == "tensor":
            try:
                validate_tensor_ports(data, rank)
            except TensorTransportRequired as error:
                raise AdmissionError(str(error)) from error
        else:
            _require(outputs == [(0, [[data["rows"], width], "f32"])],
                     "replica final output disagrees with output_mode, rows, or vocab_size")
        stage, template = instances[(rank, 0)]
        inputs = {item[0]: item[2] for item in template.arg_specs if item[3] == "runtime"}
        if data["input_mode"] == "token_ids":
            _require(any(inputs.get(name) == "i32" for name in ("token_ids", "tokens")),
                     "token_ids input mode needs a compiled token input")
    return Admission(bundle, templates, config.sha256)


def _default_iss_topology(template, port_count):
    topology = template.manifest["topology"]
    expected, _ = _topology_links(fabric.dragonfly_topology(template.manifest["chips"], links=port_count),
                                  port_count)
    links = topology["links"] if isinstance(topology, dict) else ({"a": a, "b": b} for a, b in topology)
    return all(tuple(link["a"]) == tuple(link["b"]) or
               expected.get(tuple(link["a"])) == tuple(link["b"]) for link in links)


@dataclass
class LoadedStage:
    stage: dict
    template: LoadedTemplate
    runtime: object
    arg_listing: list
    run_cycles: int
    address_limits: dict[int, int]
    padding_slots: dict[str, int]


def _address_contract(template, descriptors, state_slots, rows):
    limits = {}
    padding = {}
    bounds = template.manifest["state_layout"].get("argument_bounds", [])
    for site in bounds:
        index = site["arg"]
        _require(_integer(index) and index < len(descriptors), "invalid physical argument index")
        name = descriptors[index][0]
        limit = site["limit"]
        _require(_integer(limit, 1), f"missing physical address bounds for argument {name}")
        limits[index] = min(limits.get(index, limit), limit)
        if name == "sslots":
            _require(state_slots < limit, "sequence padding sink exceeds compiled state pool")
        elif site["write"]:
            sink = limit - 1
            _require(padding.get(name, sink) == sink, f"inconsistent sink for {name}")
            padding[name] = sink
    placements = {(p["chip"], p["sym"]): p for tensor in template.manifest["state_layout"]["tensors"]
                  for p in tensor["placements"]}
    for chip_id, chip in enumerate(template.manifest["chip"]):
        patches = chip.get("patches", [])
        maps = [m for m in chip.get("runtime", []) if m["kind"] == "gmap"]
        for site in (*patches, *maps):
            index = site["arg"]
            _require(index in limits, "bundle needs compiled bounds for every physical address argument")
        for site in chip.get("runtime", []):
            if site["kind"] not in ("vmap", "kmap"):
                continue
            row = site.get("row", 0)
            _require(_integer(row) and row < rows, "invalid compiled KV write row; recompile the stage")
            if "arg" not in site:
                continue
            index = site["arg"]
            _require(_integer(index) and index < len(descriptors), "invalid compiled KV write argument")
            name = descriptors[index][0]
            _require(len(descriptors[index]) == 2 and int(descriptors[index][1]) == row,
                     "compiled KV write argument refers to a different wave row")
            if name == "slots":
                continue
            slots = placements[chip_id, site["sym"]]["total_slots"]
            # The exclusive end of an auxiliary pool represents an intentional no-write.
            # Other consumers of this argument may have a stricter limit than the scatter.
            limits[index] = min(limits.get(index, slots + 1), slots + 1)
    return limits, padding


class BundleLoader:
    """Assemble each template once, bind resident tensors, and provision stage instances."""

    def __init__(self, ots_asm, **system_options):
        self.ots_asm = ots_asm
        self.system_options = system_options

    def _assemble(self, bundle, template):
        from tspc import iss

        def assemble(item):
            path, digest = item
            return iss.assemble(_artifact_bytes(bundle, path, digest).decode(), self.ots_asm)

        if "decoder_pipeline" in bundle.data and len(template.assembly) > 1:
            # Each assembler invocation owns a private temporary directory.
            # map preserves physical chip order even if workers finish out of order.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, len(template.assembly))) as workers:
                return list(workers.map(assemble, template.assembly))
        return list(map(assemble, template.assembly))

    def load(self, admission, weight_provider, device_driver=None, *, dp_rank=None, record_timing=None):
        """Provision admitted stages. The driver factory returns a local-indexed device system."""
        from tspc._graph_runtime import GraphAdmission, load_graph
        if dp_rank is not None:
            from tspc.executor import _index
            _require(_index(dp_rank) and dp_rank >= 0, 'invalid replica rank')
            dp_rank = int(dp_rank)
        if isinstance(admission, GraphAdmission):
            return load_graph(self, admission, weight_provider, device_driver,
                              dp_rank=dp_rank, record_timing=record_timing)
        import numpy as np

        from tspc import iss, runtime, step_args, timing
        from tspc.runtime_authority import FencedDevice

        bundle = admission.manifest
        data = bundle.data
        templates = admission.templates
        reservation = getattr(admission, "reservation", None)
        config = machine.load(data["profile"])
        _require(config.sha256 == admission._machine_digest, "machine description digest changed after admission")
        used = [stage for stage in data["stages"] if dp_rank is None or stage["dp_rank"] == dp_rank]
        if not used:
            raise AdmissionError(f"unallocated replica rank {dp_rank}")
        if record_timing is not None:
            target = Path(record_timing).resolve()
            if target.parent != bundle.root or target.is_dir():
                raise AdmissionError("calibrated manifest must be written beside the bundle artifacts")
        objects, descriptors, addresses = {}, {}, {}
        prepared = []
        types = {"f16": np.float16, "f32": np.float32, "i8": np.int8, "i32": np.int32, "f8E4M3FN": np.uint8}
        fenced_devices = []
        wrapped_ids = set()
        devices = []
        last_stage = {"stage_id": 0, "phys_chips": list(data.get("stages", [{}])[0].get("phys_chips", []))}
        claim = _claim(reservation, None if dp_rank is None else [c for s in used for c in s["phys_chips"]])
        try:
            for stage in used:
                key = stage["tmpl_key"]
                template = templates[key]
                if key not in objects:
                    _require(device_driver is not None or _default_iss_topology(template, config.c2c["links"]),
                             "custom stage topology requires a topology-aware driver")
                    objects[key] = self._assemble(bundle, template)
                    descriptors[key] = template.manifest.get("arg_listing")
                    if descriptors[key] is None:
                        descriptors[key] = step_args.arg_listing(template.l1_text)
                    addresses[key] = _address_contract(template, descriptors[key], data["state_slots"], data["rows"])
                args = {}
                for name, shape, dtype, role in template.arg_specs:
                    if role == "weight":
                        original = stage["sym_remap"].get(name, name)
                        value = weight_provider(original)
                        value = step_args._as_resident_weight(value).reshape(shape)
                        if dtype == "f8E4M3FN" and value.dtype != np.uint8:
                            raise AdmissionError(f"FP8 weight {original} must supply e4m3 bytes")
                        if dtype == "i8" and value.dtype != np.int8:
                            raise AdmissionError(f"integer weight {original} must supply signed int8 values")
                        args[name] = np.asarray(value, dtype=types[dtype])
                    elif role == "state":
                        args[name] = np.zeros(shape, types[dtype])
                residents = step_args.residents(template.arg_specs, args, config.vlanes, l1_text=template.l1_text)
                prepared.append((stage, template, residents))

            calibrated = {}
            provisioned = []
            for stage, template, residents in prepared:
                last_stage = stage
                key = stage["tmpl_key"]
                if device_driver is None:
                    device = iss.create_system(config.asm_name, template.manifest["chips"],
                                               **self.system_options)
                else:
                    device = device_driver(config.asm_name, tuple(stage["phys_chips"]),
                                           deepcopy(template.manifest["topology"]), **self.system_options)
                devices.append(device)
                if "decoder_pipeline" in data:
                    _require(all(callable(getattr(device, name, None)) for name in
                                 ("observe_link_receives", "drain_link_receives")),
                             "decoder pipeline needs a driver with receive observation")
                fenced = FencedDevice(device, chips=template.manifest["chips"])
                wrapped_ids.add(id(device))
                fenced_devices.append(fenced)
                fenced.arm(1)
                rt = runtime.Runtime(deepcopy(template.manifest), residents, self.ots_asm,
                                     objects=objects[key], device=fenced.device_view(1),
                                     machine_config=config, **self.system_options)
                if key not in calibrated:
                    table = rt.m.get("timing_table", {})
                    cycles = table.get("run_cycles") or data["templates"][key].get("run_cycles")
                    if cycles is None:
                        calibration_args = timing.zero_args(rt.m)
                        limits, padding = addresses[key]
                        for index in limits:
                            name = descriptors[key][index][0]
                            calibration_args[index] = data["state_slots"] if name == "sslots" else padding.get(name, 0)
                        cycles = timing.calibrate(rt, args=calibration_args, rows=data["rows"])
                        # Calibration can touch padding sinks and stage-specific mutable slots.
                        for chip, view in enumerate(rt.views):
                            for sym, pool in view.pools.items():
                                rt.write_pool(chip, pool, residents[sym])
                            for sym, spool in view.spools.items():
                                rt.write_spool(chip, spool, residents[sym])
                    calibrated[key] = cycles
                provisioned.append(LoadedStage(stage, template, rt, descriptors[key], calibrated[key], *addresses[key]))

            from tspc.executor import ClusterExecutor

            calibrated_data = with_calibrated_timing(data, provisioned)
            cluster = ClusterExecutor(
                calibrated_data,
                provisioned,
                reservation=reservation,
                claim=claim,
                fenced_devices=tuple(fenced_devices),
            )
            if reservation is not None and reservation.status == "provisioning":
                reservation.transition("ready")
            if record_timing is not None:
                _write_json_atomic(target, calibrated_data)
            return cluster
        except Exception as exc:
            for fenced in reversed(fenced_devices):
                with suppress(Exception):
                    fenced.close()
            for device in reversed(devices):
                close = getattr(device, "close", None)
                if close and id(device) not in wrapped_ids:
                    with suppress(Exception):
                        close()
            if reservation is not None:
                with suppress(ValueError, DeviceFault):
                    reservation.transition("fenced")
            raise DeviceFault("CHIP_EXECUTION_ERROR", f"failed provisioning stage {last_stage['stage_id']}: {exc}",
                              scope="replica", recoverable=False, pre_side_effect=False,
                              failing_chips=last_stage["phys_chips"]) from exc


def _claim(reservation, chips=None):
    """Claim an admission's chips before any device exists. An admission without a registry has none."""
    if reservation is None:
        return ()
    try:
        return reservation.claim(chips)
    except (DeviceFault, ValueError) as exc:
        raise AdmissionError(f"admission cannot be loaded: {exc}") from exc


def _write_json_atomic(target, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as file:
        path = Path(file.name)
        try:
            json.dump(data, file, indent=2)
            file.close()
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)


def with_calibrated_timing(data, stages):
    """Return manifest metadata carrying the measured static timings."""
    calibrated = deepcopy(data)
    for stage in stages:
        calibrated["templates"][stage.stage["tmpl_key"]]["run_cycles"] = stage.run_cycles
    for template in calibrated["templates"].values():
        if not template.get("run_cycles"):
            return calibrated
    rank_zero = [calibrated["templates"][stage["tmpl_key"]]["run_cycles"]
                 for stage in calibrated["stages"] if stage["dp_rank"] == 0]
    calibrated["timing_summary"] = {
        "predicted_cycles": sum(rank_zero), "bottleneck_cycles": max(rank_zero),
        "handoff_cycles": 0, "calibrated": True,
    }
    return calibrated
