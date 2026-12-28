"""Independent admission checks on version 2 schedules and portable images."""

import base64
from hashlib import sha256
from math import prod

from .contracts import NATIVE, build_seal, departure, digest, positive


def _present_slice(q, target):
    """MEM queue numbering reserves 44 entries per hemisphere, including absent slices."""
    return type(q) is int and 0 <= q < 88 and q % 44 < target.slices_per_hemisphere


_NATIVE_PORT_DTYPES = frozenset(
    {
        "float16",
        "float32",
        "bfloat16",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
        "int2",
        "uint2",
        "int4",
        "uint4",
        "float4_e2m1fn",
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "string",
        "none",
        "optional",
        "sequence",
    }
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _is_digest(value):
    """Tell whether this is the SHA-256 of something. No content has the all-zero digest."""
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
        and value != "0" * 64
    )


def ports(entries, *, native=False):
    names = {}
    for spec in entries:
        name = spec["name"]
        require(type(name) is str and name and name not in names, "invalid tensor names")
        if native:
            require(spec["dtype"] in _NATIVE_PORT_DTYPES, "tensor dtype")
            shape = spec["shape"]
            require(isinstance(shape, list), "tensor extent")
            # A tensor may be empty. -1 stands for an extent that is known only at run time.
            least = -1 if spec.get("dynamic") else 0
            require(all(type(n) is int and n >= least for n in shape), "tensor extent")
        else:
            require(
                spec["dtype"] in ("float16", "float32", "int8", "int32", "int64", "bool"),
                "tensor dtype",
            )
            require(
                type(spec["shape"]) is list and all(positive(n) for n in spec["shape"]),
                "tensor extent",
            )
        names[name] = spec
    return names


def _replay(doc, schedule, target):
    from ._collective_proof import verify_collective_participation
    from ._links import verify_links

    if schedule.get("link_dispatch") is not None:
        receives, peak = verify_links(
            [""] * len(doc["binding"]), schedule["topology"], target.c2c, schedule["link_dispatch"]
        )
        require(
            digest(receives) == digest(doc["receives"]) and peak == doc["peak_fifo"], "link replay"
        )
    native_man = doc.get("native_manifest") if isinstance(doc.get("native_manifest"), dict) else {}
    plan_doc = doc.get("plan") if isinstance(doc.get("plan"), dict) else {}
    if "collective_ops" in plan_doc or "collective_digest" in plan_doc:
        p_ops = plan_doc.get("collective_ops")
        p_dig = plan_doc.get("collective_digest")
        require(
            type(p_ops) is int and p_ops > 0 and isinstance(p_dig, str) and len(p_dig) == 64,
            "invalid plan collective binding",
        )
        require(
            schedule.get("collective_ops") == p_ops
            and "collective_participation" in schedule
            and schedule["collective_participation"] is not None
            and digest(schedule["collective_participation"]) == p_dig
            and native_man.get("collective_ops") == p_ops
            and native_man.get("collective_digest") == p_dig,
            "collective proof disagrees with trusted plan binding",
        )
    if "collective_ops" in native_man or "collective_digest" in native_man:
        nm_ops = native_man.get("collective_ops")
        nm_dig = native_man.get("collective_digest")
        require(
            type(nm_ops) is int and nm_ops > 0 and isinstance(nm_dig, str) and len(nm_dig) == 64,
            "invalid native collective binding",
        )
        require(
            schedule.get("collective_ops") == nm_ops
            and "collective_participation" in schedule
            and schedule["collective_participation"] is not None
            and digest(schedule["collective_participation"]) == nm_dig,
            "collective proof disagrees with native_manifest binding",
        )
    if (
        "collective_participation" in schedule
        or schedule.get("collective_ops")
        or any(
            isinstance(n, dict) and n.get("kind") in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")
            for n in (doc.get("program") or {}).get("nodes", ())
        )
    ):
        verify_collective_participation(
            schedule,
            len(doc["binding"]),
            doc["receives"],
            doc=doc,
            vlanes=target.vlanes,
            send_skew=int(target.c2c.get("send_skew", 0)),
        )


def _system(m, count, profile, signature):
    table = m["timing_table"]
    require(
        m["machine"] == {"profile": profile, "sha256": signature}
        and m["chips"] == count
        and len(m["chip"]) == count
        and len(table["chip_end"]) == count
        and table["profile"] == profile
        and all(positive(t) for t in table["chip_end"])
        and max(table["chip_end"]) == table["schedule_end"],
        "native target or timing mismatch",
    )
    if "chip_roles" in m:
        roles = m["chip_roles"]
        require(
            isinstance(roles, list)
            and len(roles) == count
            and all(role in ("compute", "relay_only", "idle") for role in roles),
            "invalid chip roles",
        )
        if "active_compute_chips" in m:
            expected_compute = [idx for idx, role in enumerate(roles) if role == "compute"]
            require(
                sorted(m["active_compute_chips"]) == expected_compute,
                "active compute chips disagree with chip roles",
            )


def _plan(doc, c):
    p = doc["plan"]
    program = doc["program"]
    require(
        digest(program) == doc["semantics"]
        and program["revision"] == doc["source"]
        and program["inputs"] == doc["inputs"]
        and program["outputs"] == doc["outputs"],
        "semantic record",
    )
    nodes = program["nodes"]
    origins = {x["name"]: None for x in program["inputs"]}
    origins.update(dict.fromkeys(k for k, _ in program["weights"]))
    if c.owners:
        require(list(c.owners) == p["owners"], "changed logical pin")
    crossings = []
    for i, (node, owner, stage, inputs, outputs) in enumerate(
        zip(nodes, p["owners"], p["stage"], p["operand_ranks"], p["result_ranks"], strict=True)
    ):
        require(
            type(owner) is int and 0 <= owner < c.ranks and owner * c.stages // c.ranks == stage,
            "owner or stage",
        )
        for r in (*inputs, *outputs):
            require(
                type(r) is int and 0 <= r < c.ranks and r * c.stages // c.ranks == stage,
                "invalid port rank",
            )
        if node["kind"] not in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            require(all(r == owner for r in (*inputs, *outputs)), "nonlocal operation")
        for j, (v, rank) in enumerate(zip(node["operands"], inputs, strict=True)):
            if v:
                src = origins[v]
                if src and rank != src[1]:
                    require(p["stage"][src[0]] <= stage, "backward transfer")
                    crossings.append([src[0], i, j, rank, v])
        for v, rank in zip(node["results"], outputs, strict=True):
            if v:  # An empty name is an optional result that the graph leaves out.
                require(v not in origins, "duplicate producer")
                origins[v] = (i, rank)
    require(
        digest(crossings) == digest(p["transfers"])
        and all(t["name"] in origins for t in doc["outputs"]),
        "logical transfers or returns differ from program",
    )


def _physical(dtype):
    return {"float32": "f32", "float16": "f16"}.get(dtype, "i32")


def _storage(system, target, inputs, ports, types):
    width = target.vlanes

    def fragment(part, dtype, limit):
        require(part["dtype"] == dtype, "lane type")
        if "input" in part:
            tensor = inputs[part["input"]]
            i, n = part["start"], part["count"]
            require(
                type(i) is int
                and i >= 0
                and positive(n)
                and n <= limit
                and i + n <= prod(tensor["shape"])
                and dtype == _physical(tensor["dtype"])
                and "literal" not in part
                and "lanes" not in part,
                "source interval",
            )
            if tensor["dtype"] == "int64":
                require(
                    type(part["word"]) is int and part["word"] in (0, 1) and n == 1, "word index"
                )
            else:
                require("word" not in part, "unexpected word index")
        else:
            size = len(bytes.fromhex(part["literal"]))
            unit = 2 if dtype == "f16" else 4
            require(
                0 < size <= limit * unit and size % unit == 0 and "lanes" not in part,
                "literal interval",
            )

    for p in ports:
        dtype = p["dtype"]
        require(dtype in ("f32", "i32", "f16"), "port type")
        if "lanes" in p:
            require(0 < len(p["lanes"]) <= width and set(p) == {"dtype", "lanes"}, "lane count")
            for lane in p["lanes"]:
                fragment(lane, dtype, 1)
        else:
            fragment(p, dtype, width)

    def home(slot, expected):
        h = slot["home"]
        require(
            type(h["addr"]) is int
            and 0 <= h["addr"] < target.words
            and h["dtype"] == expected
            and len(h["slices"]) == (2 if expected == "f16" else 4)
            and len(set(h["slices"])) == len(h["slices"])
            and all(
                _present_slice(s, target) for s in h["slices"]
            ),
            "invalid device home",
        )

    for chip in system["chip"]:
        for arg in chip["args"]:
            i = arg["index"]
            require(type(i) is int and 0 <= i < len(ports), "source port")
            home(arg, ports[i]["dtype"])
    for result, dtype in zip(system["results"], types, strict=True):
        require(
            type(result["chip"]) is int and 0 <= result["chip"] < len(system["chip"]), "result chip"
        )
        home(result, dtype)


def _reference(doc, config, target):
    layout = doc["layout"]
    resident = bool(config.state and config.policy == "device-resident")
    slots = layout["slots"]
    vectors = layout["vectors"]
    shape = doc["outputs"][0]["shape"]
    program = doc["program"]
    nodes = program["nodes"]
    require(
        config.ranks == 1
        and doc["system"] is None
        and not program["weights"]
        and len(doc["objects"]) == 1
        and not doc["receives"]
        and positive(slots)
        and slots == (config.scratch_slots or 4)
        and len(doc["inputs"]) + 1 <= target.slices_per_hemisphere // 4
        and len(doc["inputs"]) + slots <= 2 * (target.slices_per_hemisphere // 4)
        and positive(vectors)
        and vectors <= config.max_vectors
        and vectors == (prod(shape) + target.vlanes - 1) // target.vlanes
        and (vectors if resident else 1) * len(doc["outputs"]) + 4 <= target.words
        and resident == ("resident" in layout)
        and (
            not resident
            or (
                len(doc["outputs"]) > 1
                and type(layout["state_quad"]) is int
                and 0 <= layout["state_quad"] < len(doc["inputs"])
            )
        )
        and all(v["shape"] == shape and v["dtype"] == "float32" for v in program["values"]),
        "reference geometry",
    )
    # Replay with names from the semantic graph. The emitter's liveness
    # implementation and temporary node numbering are absent at load time.
    inputs = {t["name"] for t in doc["inputs"]}
    for port, steps in zip(doc["outputs"], layout["steps"], strict=True):
        live = {}
        result = None
        for op, i, slot in steps:
            require(
                type(slot) is int and 0 <= slot < slots and type(i) is int and 0 <= i < len(nodes),
                "reference allocation",
            )
            node = nodes[i]
            (name,) = node["results"]
            if op == "drop":
                require(live.pop(slot, None) == name, "release of absent value")
                continue
            require(
                op == "emit"
                and node["kind"] in ("Add", "Sub", "Mul")
                and not node["attrs"]
                and len(node["operands"]) == 2
                and slot not in live
                and name not in live.values()
                and all(k in inputs or k in live.values() for k in node["operands"])
                and result != port["name"],
                "invalid reference operation",
            )
            live[slot] = result = name
        require(result == port["name"] and result in live.values(), "wrong reference return")


def _check_home(slot, target, expected_dtype=None):
    h = slot["home"] if "home" in slot else slot
    if expected_dtype is not None:
        require(h["dtype"] == expected_dtype, "invalid device home")
    expected_slices = {"f16": 2, "bf16": 2, "u16": 2, "i16": 2}.get(
        h["dtype"], 1 if h["dtype"] in ("e4m3", "u8", "i8", "i1") else 4
    )
    require(
        type(h["addr"]) is int
        and 0 <= h["addr"] < target.words
        and isinstance(h["slices"], list)
        and len(h["slices"]) in (1, 2, 4)
        and (expected_dtype is None or len(h["slices"]) == expected_slices)
        and len(set(h["slices"])) == len(h["slices"])
        and all(_present_slice(s, target) for s in h["slices"]),
        "invalid device home",
    )


def _validate_native(doc, c, target):
    from . import _native_abi, iss

    ins = ports(doc["inputs"], native=True)
    outs = ports(doc["outputs"], native=True)
    for src, dst in c.state:
        require(all(ins[src][k] == outs[dst][k] for k in ("dtype", "shape")), "state declaration")
    require(outs and positive(doc["image_bytes"]), "empty deployment")

    prov = doc.get("provenance")
    nm = doc.get("native_manifest")
    abi = doc.get("vector_abi")
    require(
        isinstance(prov, dict)
        and prov.get("pipeline") == "native-ir0-ir4"
        and isinstance(prov.get("tools"), list)
        and len(prov["tools"]) >= 4
        and all(map(_is_digest, (prov.get("ir_sha256"), prov.get("compiler"), prov.get("build"), *prov["tools"]))),
        "missing native IR-0..IR-4 provenance",
    )
    require(
        isinstance(nm, dict)
        and nm.get("ir_sha256") == prov["ir_sha256"]
        and isinstance(abi, dict)
        and abi.get("rank") == 0
        and abi.get("lanes") == target.vlanes
        and abi == nm.get("vector_abi"),
        "native manifest or vector_abi mismatch",
    )

    exp_ins = _native_abi.public_ports(abi, "inputs", include_weights=False)
    exp_outs = _native_abi.public_ports(abi, "outputs")
    p_plan = doc.get("plan")
    by_src = {p.get("name"): p for p in abi["input_types"]}
    exp_in_names = {p["name"] for p in exp_ins}
    reserved_weight_names = {p.get("name") for p in abi["input_types"] if p.get("role") == "weight"}
    reserved_state_names = {p.get("name") for p in abi["input_types"] if p.get("role") == "state"}
    reserved_names = reserved_weight_names | reserved_state_names
    state_names = {s for pair in c.state for s in pair}
    data_aliases = {}
    if "input_aliases" not in doc:
        require(
            not (isinstance(p_plan, dict) and "input_aliases" in p_plan),
            "plan input_aliases without top-level input_aliases",
        )
    else:
        aliases = doc["input_aliases"]
        require(
            isinstance(aliases, dict)
            and bool(aliases)
            and all(type(k) is str and k and type(v) is str and v and k != v for k, v in aliases.items())
            and len(set(aliases.values())) == len(aliases),
            "invalid native input_aliases",
        )
        require(
            isinstance(p_plan, dict)
            and p_plan.get("kind") == "native-ir0-ir4"
            and p_plan.get("input_aliases") == [list(pair) for pair in sorted(aliases.items())],
            "native input_aliases differ from authenticated plan",
        )
        require(
            set(aliases).issubset(exp_in_names)
            and all(by_src.get(k, {}).get("role") == "data" and k not in state_names for k in aliases)
            and not (set(aliases.values()) & (reserved_names | state_names)),
            "native input_aliases may only rename non-state data inputs",
        )
        data_aliases = aliases

    mut_state_aliases = {}
    if "state_aliases" not in doc:
        require(
            not (isinstance(p_plan, dict) and "state_aliases" in p_plan),
            "plan state_aliases without top-level state_aliases",
        )
    else:
        saliases = doc["state_aliases"]
        require(
            isinstance(saliases, dict)
            and bool(saliases)
            and all(type(k) is str and k and type(v) is str and v and k != v for k, v in saliases.items())
            and len(set(saliases.values())) == len(saliases),
            "invalid native state_aliases",
        )
        require(
            isinstance(p_plan, dict)
            and p_plan.get("kind") == "native-ir0-ir4"
            and p_plan.get("state_aliases") == [list(pair) for pair in sorted(saliases.items())],
            "native state_aliases differ from authenticated plan",
        )
        unaliased_state = reserved_state_names - set(saliases)
        require(
            set(saliases).issubset(exp_in_names)
            and all(by_src.get(k, {}).get("role") == "state" and k not in state_names for k in saliases)
            and not (set(saliases) & set(data_aliases))
            and not (set(saliases.values()) & (reserved_weight_names | unaliased_state | state_names | set(data_aliases.values()))),
            "native state_aliases may only rename declared mutated weight state inputs",
        )
        defaults_doc = doc.get("defaults")
        require(
            isinstance(defaults_doc, dict)
            and isinstance(p_plan.get("defaults_digest"), str)
            and set(saliases.values()).issubset(defaults_doc),
            "native state_aliases require sealed initial defaults",
        )
        mut_state_aliases = saliases

    if not data_aliases and not mut_state_aliases:
        require(doc["inputs"] == exp_ins, "native input ports differ from vector_abi")
    else:
        all_aliases = {**data_aliases, **mut_state_aliases}
        aliased_exp = [dict(p, name=all_aliases.get(p["name"], p["name"])) for p in exp_ins]
        require(
            len({p["name"] for p in aliased_exp}) == len(aliased_exp) and doc["inputs"] == aliased_exp,
            "native input ports differ from vector_abi",
        )
    require(len(doc["outputs"]) == len(exp_outs), "native output arity differs from vector_abi")
    for got_out, exp_out in zip(doc["outputs"], exp_outs, strict=True):
        require(
            {k: v for k, v in got_out.items() if k != "name"}
            == {k: v for k, v in exp_out.items() if k != "name"},
            "native output ports differ from vector_abi",
        )
    if c.state and c.policy == "device-resident":
        # Only the ports that the program itself updates may keep their value on the device.
        sources = {p.get("name") for p in abi["input_types"] if p.get("role") == "state"}
        out_roots = _native_abi.parse_tree(
            abi.get("output_tree"), abi["output_types"], allow_empty_optional=True
        )
        root_out_slots = {node[1] for node in out_roots}
        require(
            all(p.get("role") != "state" for i, p in enumerate(abi["output_types"]) if i not in root_out_slots),
            "state role on nested output slot",
        )
        targets = {
            port["name"]
            for port, node in zip(doc["outputs"], out_roots, strict=True)
            if abi["output_types"][node[1]].get("role") == "state"
        }
        require((sources, targets) == tuple(map(set, zip(*c.state))), "state ports differ from vector_abi")
        require(
            len(abi.get("state", ())) == len(c.state)
            and not nm.get("demand_args")
            and nm.get("format") != "opentsp.stream-sequence.v1",
            "state without a fixed home",
        )
    _native_abi.verify_embedded_weights(doc, abi)
    _native_abi.decode_defaults(doc)

    p = doc["plan"]
    if "program" in doc:
        _plan(doc, c)
    else:
        require(
            isinstance(p, dict)
            and p.get("kind") == "native-ir0-ir4"
            and p.get("source") == doc["source"]
            and p.get("config") == digest(c)
            and p.get("ranks") == c.ranks
            and p.get("stages") == c.stages
            and (not c.owners or p.get("owners") == list(c.owners)),
            "native plan mismatch",
        )
    require(
        isinstance(p, dict)
        and (
            (c.image_limit is None and "image_limit" not in p)
            or (c.image_limit is not None and type(p.get("image_limit")) is int and p.get("image_limit") == c.image_limit)
        ),
        "plan image_limit differs from config",
    )
    require(
        isinstance(p, dict)
        and (
            (c.sram_words is None and "sram_words" not in p)
            or (c.sram_words is not None and type(p.get("sram_words")) is int and p.get("sram_words") == c.sram_words)
        ),
        "plan sram_words differs from config",
    )

    width = doc["layout"]["width"]
    require(width == target.vlanes and doc["layout"].get("packed") is True, "lane mismatch")
    raw_objs = [base64.b64decode(i, validate=True) for i in doc["objects"]]
    require(sum(map(len, raw_objs)) == doc["image_bytes"], "object size")
    require(
        isinstance(doc.get("object_digests"), list)
        and len(doc["object_digests"]) == len(raw_objs)
        and all(
            isinstance(exp, str) and len(exp) == 64 and sha256(obj).hexdigest() == exp
            for obj, exp in zip(raw_objs, doc["object_digests"], strict=True)
        ),
        "missing or mismatched object digests",
    )
    require(
        isinstance(doc.get("assembly"), list)
        and len(doc["assembly"]) == len(raw_objs)
        and all(map(_is_digest, doc["assembly"])),
        "invalid assembly digests",
    )

    exp_args = len(abi["inputs"]) + sum(2 * len(p.get("extents", ())) for p in abi["input_types"]) + (
        1 if "random_seed" in abi else 0
    )
    exp_res = len(abi["outputs"]) + sum(2 * len(p.get("extents", ())) for p in abi["output_types"]) + (
        1 if "status" in abi else 0
    )

    if doc.get("system") is not None:
        m = doc["system"]
        require(len(raw_objs) == c.ranks and abi == m.get("vector_abi"), "system rank or abi mismatch")
        _replay(doc, m, target)
        _system(m, c.ranks, c.profile, target.sha256)
        require(len(doc["receives"]) == m["plane_hops"], "native transfers mismatch")
        for chip in m["chip"]:
            for arg in chip["args"]:
                require(type(arg["index"]) is int and 0 <= arg["index"] < exp_args, "source port")
                _check_home(arg, target)
        require(len(m["results"]) == exp_res, "native system result arity")
        for result in m["results"]:
            require(type(result["chip"]) is int and 0 <= result["chip"] < len(m["chip"]), "result chip")
            _check_home(result, target)
        if "ports" in doc["layout"]:
            slot_types = []
            for p in exp_outs:
                words = prod(p["shape"]) * (2 if p["dtype"] in ("int64", "uint64", "float64") else 1)
                slot_types.extend([_physical(p["dtype"])] * ((words + width - 1) // width))
            _storage(m, target, ins, doc["layout"]["ports"], slot_types)
        endpoints = {tuple(pair) for edge in m["topology"] for pair in edge}
        for chip, t, port in doc["receives"]:
            require(
                type(chip) is int
                and 0 <= chip < c.ranks
                and type(port) is int
                and (chip, port) in endpoints
                and positive(t)
                and t <= doc["cycles"],
                "receive endpoint",
            )
        require(0 <= doc["peak_fifo"] <= target.c2c["rx_depth"], "fifo bound")
    elif nm.get("format") == "opentsp.image-sequence.v1":
        require(not doc["receives"], "unexpected single-chip receives")
        img_limit = nm.get("image_limit")
        require(
            nm.get("machine") == {"profile": c.profile, "sha256": target.sha256}
            and (img_limit is None or (type(img_limit) is int and img_limit > 0))
            and (c.image_limit is None or (type(img_limit) is int and img_limit == c.image_limit))
            and (
                img_limit is None
                or all(
                    type(frame.get("begin_op")) is int
                    and type(frame.get("end_op")) is int
                    and frame["end_op"] - frame["begin_op"] <= img_limit
                    for frame in nm.get("images", ())
                )
            ),
            "image-sequence image_limit differs from config",
        )
        iss.image_transfers(nm, c.profile, len(raw_objs), max_words=target.words)
        require(len(nm["results"]) == exp_res, "image-sequence result arity")
        for result in nm["results"]:
            _check_home(result, target)
    elif nm.get("format") == "opentsp.stream-sequence.v1":
        require(
            not doc["receives"]
            and nm.get("machine") == {"profile": c.profile, "sha256": target.sha256}
            and isinstance(nm.get("launches"), list)
            and bool(nm["launches"]),
            "invalid stream-sequence manifest",
        )
        stream_limit = nm.get("image_limit")
        require(
            stream_limit is None or (type(stream_limit) is int and stream_limit > 0),
            "invalid stream-sequence image_limit",
        )
        require(
            c.image_limit is None or stream_limit == c.image_limit,
            "stream image_limit differs from config",
        )
        total_frames = 0
        seen_results = set()
        for ordinal, launch in enumerate(nm["launches"]):
            require(
                isinstance(launch, dict)
                and type(launch.get("ordinal")) is int
                and launch.get("ordinal") == ordinal
                and isinstance(launch.get("arg_indices"), list)
                and isinstance(launch.get("op_indices"), list)
                and all(type(op_i) is int and op_i >= 0 for op_i in launch["op_indices"])
                and len(set(launch["op_indices"])) == len(launch["op_indices"])
                and isinstance(launch.get("result_indices"), list)
                and bool(launch["result_indices"])
                and bool(launch["op_indices"]),
                "invalid stream launch metadata",
            )
            args = launch["args"]
            if launch.get("demand_args"):
                require(
                    launch["demand_args"] is True
                    and launch.get("format") == "opentsp.image-sequence.v1"
                    and args == []
                    and isinstance(launch.get("images"), list)
                    and len(set(launch["arg_indices"])) == len(launch["arg_indices"]),
                    "invalid demand-loaded stream launch",
                )
                args = [arg for frame in launch["images"] for arg in frame["args"]]
                require(len(args) == len(launch["arg_indices"]), "incomplete stream arguments")
                args.sort(key=lambda arg: arg["index"])
            for local_i, (idx, arg) in enumerate(zip(launch["arg_indices"], args, strict=True)):
                require(
                    type(idx) is int
                    and 0 <= idx < exp_args
                    and type(arg.get("index")) is int
                    and arg.get("index") == local_i,
                    "stream arg index",
                )
                _check_home(arg, target)
            for idx, res in zip(launch["result_indices"], launch["results"], strict=True):
                require(type(idx) is int and 0 <= idx < exp_res, "stream result index")
                _check_home(res, target)
            require(
                len(set(launch["result_indices"])) == len(launch["result_indices"])
                and all(idx not in seen_results for idx in launch["result_indices"]),
                "duplicate stream result index",
            )
            seen_results.update(launch["result_indices"])
            if launch.get("format") == "opentsp.image-sequence.v1":
                require(
                    stream_limit is not None
                    and type(launch.get("image_limit")) is int
                    and launch.get("image_limit") == stream_limit
                    and launch.get("machine") == {"profile": c.profile, "sha256": target.sha256}
                    and isinstance(launch.get("vector_abi"), dict)
                    and launch["vector_abi"].get("lanes") == target.vlanes
                    and isinstance(launch.get("images"), list)
                    and bool(launch["images"]),
                    "invalid nested stream image-sequence",
                )
                n_frames = len(launch["images"])
                iss.image_transfers(launch, c.profile, n_frames, max_words=target.words)
                require(
                    all(frame["end_op"] - frame["begin_op"] <= stream_limit for frame in launch["images"])
                    and launch["images"][-1]["end_op"] == len(launch["op_indices"]),
                    "nested stream image exceeds cap",
                )
                total_frames += n_frames
            else:
                require(
                    "images" not in launch
                    and launch.get("format") in (None, "single")
                    and (stream_limit is None or len(launch["op_indices"]) <= stream_limit),
                    "stream launch exceeds image_limit",
                )
                total_frames += 1
        require(total_frames == len(raw_objs), "stream frame object count mismatch")
        require(seen_results == set(range(exp_res)), "incomplete stream result coverage")
    else:
        require(not doc["receives"] and len(raw_objs) == 1, "single-chip native image mismatch")
        require(len(nm["args"]) == exp_args, "native arg arity")
        for i, arg in enumerate(nm["args"]):
            require(arg["index"] == i, "native arg index order")
            _check_home(arg, target)
        require(len(nm["results"]) == exp_res, "native result arity")
        for res in nm["results"]:
            _check_home(res, target)

    bound = _native_abi.bind_ports(
        abi, doc["system"] if doc.get("system") is not None else nm, doc["inputs"], doc["outputs"]
    )
    require(digest(bound) == digest(doc["port_binding"]), "port homes differ from the compiled ports")
    _native_abi.check_argument_homes(bound)


def validate_payload(doc, c, target):
    _validate_route(doc, c, target)
    prov = doc["provenance"]
    native = "ir_sha256" in prov
    require(
        prov["pipeline"] == (NATIVE if native else doc["route"]) and prov["departure"] == departure(c, prov["pipeline"]),
        "unrecorded compilation route",
    )
    require(build_seal(doc) == doc["provenance"]["build"], "deployment parts come from different builds")


def _validate_route(doc, c, target):
    if doc["route"] == "static" and ("native_manifest" in doc or "vector_abi" in doc):
        _validate_native(doc, c, target)
        return
    ins = ports(doc["inputs"])
    outs = ports(doc["outputs"])
    for src, dst in c.state:
        require(all(ins[src][k] == outs[dst][k] for k in ("dtype", "shape")), "state declaration")
    require(outs and positive(doc["image_bytes"]), "empty deployment")

    def size(images):
        return sum(len(base64.b64decode(i, validate=True)) for i in images)

    if doc["route"] in ("kernel", "compatibility", "linked"):
        require(size(doc["objects"].values()) == doc["image_bytes"], "v1 object size")
        if doc["route"] == "linked":
            plan = doc["plan"]
            require(
                "defaults" not in doc and "defaults_digest" not in plan,
                "linked route does not support input defaults",
            )
            require(
                plan["kind"] == "tensor"
                and c.ranks == c.stages
                and c.ranks > 1
                and len(doc["objects"]) == c.ranks
                and plan["receives"] == doc["receives"]
                and plan["receives"]
                and positive(plan["schedule"])
                and plan["schedule"] <= doc["cycles"]
                and plan["peak_fifo"] == doc["peak_fifo"] <= target.c2c["rx_depth"],
                "linked envelope",
            )
            _replay(doc, plan, target)
            owners = plan["owners"]
            live = set()
            for i, (op, r, n) in enumerate(
                zip(plan["operations"], owners, plan["lowered"], strict=True)
            ):
                require(
                    type(r) is int
                    and 0 <= r < c.ranks
                    and (i == 0 or owners[i - 1] <= r)
                    and type(n) is int
                    and n >= 0
                    and all(type(j) is int and -1 <= j < i for j in op["parents"]),
                    "native graph",
                )
                if n and op["op"] != "stablehlo.constant":
                    live.add(r)
            require(
                live == set(range(c.ranks))
                and all(type(j) is int and -1 <= j < len(owners) for j in plan["returns"]),
                "missing native stage",
            )
            for chip, t, port in doc["receives"]:
                require(
                    type(chip) is int
                    and 0 <= chip < c.ranks
                    and type(port) is int
                    and port >= 0
                    and positive(t)
                    and t <= doc["cycles"],
                    "receive endpoint",
                )
        from . import _native_abi

        _native_abi.decode_defaults(doc)
        return
    _plan(doc, c)
    width = doc["layout"]["width"]
    require(width == target.vlanes, "lane mismatch")
    if "launches" in doc:
        (table,) = doc["objects"]
        cost = 0
        offset = dict.fromkeys(outs, 0)
        total = 0
        for frame in table.values():
            require(len(frame["objects"]) == 1 and positive(frame["cycles"]), "invalid frame")
            total += size(frame["objects"])
            _system(frame["system"], 1, c.profile, target.sha256)
        for row in doc["launches"]:
            k = row["output"]
            lengths = row["lengths"]
            require(
                lengths
                and all(positive(x) and x <= width for x in lengths)
                and offset[k] == row["offset"],
                "invalid frame interval",
            )
            offset[k] += sum(lengths)
            frame = table[row["image"]]
            require(len(frame["system"]["results"]) == len(lengths), "frame returns")
            _storage(
                frame["system"],
                target,
                ins,
                row["ports"],
                [_physical(outs[k]["dtype"])] * len(lengths),
            )
            cost += frame["cycles"]
        for k, s in outs.items():
            require(
                offset[k] == prod(s["shape"]) * (2 if s["dtype"] == "int64" else 1),
                "missing output words",
            )
        require(total == doc["image_bytes"] and cost == doc["cycles"], "frame calibration")
        return
    require(size(doc["objects"]) == doc["image_bytes"], "object size")
    from hashlib import sha256 as _sha256

    raw_objs = [base64.b64decode(x, validate=True) for x in doc["objects"]]
    require(
        isinstance(doc.get("object_digests"), list)
        and len(doc["object_digests"]) == len(raw_objs)
        and all(
            isinstance(exp, str)
            and len(exp) == 64
            and _sha256(obj).hexdigest() == exp
            for obj, exp in zip(raw_objs, doc["object_digests"])
        ),
        "missing or mismatched object digests",
    )
    if "assembly" in doc and doc["route"] in ("static", "reference"):
        require(
            isinstance(doc["assembly"], list)
            and len(doc["assembly"]) == len(doc["objects"])
            and all(isinstance(h, str) and len(h) == 64 for h in doc["assembly"]),
            "invalid assembly digests",
        )
    if doc["route"] == "reference":
        _reference(doc, c, target)
        return
    layout = doc["layout"]
    if "selection_bound" in layout:
        last = doc["program"]["nodes"][-1]
        src = next(v for v in doc["program"]["values"] if v["name"] == last["operands"][0])
        require(
            last["kind"] == "TopK"
            and positive(layout["selection_bound"])
            and layout["selection_bound"] == src["shape"][-1] <= width
            and set(outs) <= set(last["results"]),
            "invalid bounded selection",
        )
    lengths = layout["lengths"]
    if lengths is not None:
        require(len(lengths) == len(outs), "result layouts")
    for i, (v, count) in enumerate(zip(doc["outputs"], layout["counts"], strict=True)):
        words = prod(v["shape"]) * (
            2 if v["dtype"] == "int64" and "selection_bound" not in layout else 1
        )
        require(
            positive(count)
            and (
                count == (words + width - 1) // width
                if lengths is None
                else (
                    len(lengths[i]) == count
                    and all(positive(n) and n <= width for n in lengths[i])
                    and sum(lengths[i]) == words
                )
            ),
            "invalid result intervals",
        )
    m = doc["system"]
    _replay(doc, m, target)
    _system(m, c.ranks, c.profile, target.sha256)
    require(
        len(doc["receives"]) == m["plane_hops"]
        and len(m["results"]) == sum(doc["layout"]["counts"]),
        "native transfers or results",
    )
    require(layout["packed"] is True, "unsupported port layout")
    _storage(
        m,
        target,
        ins,
        layout["ports"],
        (
            _physical(v["dtype"])
            for v, n in zip(doc["outputs"], layout["counts"], strict=True)
            for _ in range(n)
        ),
    )
    endpoints = {tuple(pair) for edge in m["topology"] for pair in edge}
    for chip, t, port in doc["receives"]:
        require(
            type(chip) is int
            and 0 <= chip < c.ranks
            and type(port) is int
            and (chip, port) in endpoints
            and positive(t)
            and t <= doc["cycles"],
            "receive endpoint",
        )
    require(0 <= doc["peak_fifo"] <= target.c2c["rx_depth"], "fifo bound")
