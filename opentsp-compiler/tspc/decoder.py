"""Compile one effectful decoder graph into a synchronous, device-resident pipeline.

The persistent-session runtime owns the persistent buffers, slots and step protocol. A launch is a
scheduling unit. Its ordered physical partitions are the PP stages.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .compilation import executable_path, file_digest
from .contracts import CompilationError, DeploymentConfig, digest, positive


@dataclass(frozen=True)
class DecoderSpec:
    layers: int
    vocab_size: int
    slots: int
    sequence_slots: int  # physical extent including the padding sink
    context: int
    page_size: int = 16
    rows: int = 1
    output_mode: str = "greedy_id"
    derived_weights: tuple[str, ...] = ()

    def __post_init__(self):
        if not all(
            positive(n)
            for n in (
                self.layers,
                self.vocab_size,
                self.slots,
                self.sequence_slots,
                self.context,
                self.page_size,
                self.rows,
            )
        ):
            raise ValueError("invalid decoder shape")
        if (
            self.page_size & (self.page_size - 1)
            or self.slots % self.page_size
            or self.context > self.slots - 2 * self.page_size
            or self.sequence_slots <= self.rows
        ):
            raise ValueError("invalid decoder capacity or missing sink")
        if self.output_mode not in ("greedy_id", "full_logits"):
            raise ValueError("unsupported decoder result")
        if len(set(self.derived_weights)) != len(self.derived_weights):
            raise ValueError("duplicate derived weight")


def require(ok, reason):
    if not ok:
        raise CompilationError("InvariantViolation", "decoder", reason)


def interface(text, spec, checkpoint):
    from .staged import _parse_func_specs

    args, outs, _ = _parse_func_specs(text, "main")
    require(len(args) == len({a[0] for a in args}), "duplicate input")
    runtime = {n: (s, t) for n, s, t, r in args if r == "runtime"}
    require(
        runtime.get("token_ids") == ([spec.rows], "i32")
        and runtime.get("sslots") == ([spec.rows], "i32"),
        "decoder token or sequence address",
    )
    weights = {n: (s, t) for n, s, t, r in args if r == "weight"}
    bindings = checkpoint.manifest["bindings"]
    require(
        not (set(bindings) & set(spec.derived_weights))
        and weights.keys() == bindings.keys() | set(spec.derived_weights),
        "checkpoint binding set",
    )
    for name, item in bindings.items():
        dtype = "i8" if item["kind"] == "packed_w4" else item["kind"]
        require(weights[name] == (item["shape"], dtype), "checkpoint type mismatch " + name)
    states = [(n, s, t) for n, s, t, r in args if r == "state"]
    width = 2 if spec.output_mode == "greedy_id" else spec.vocab_size
    require(
        states and outs == [([spec.rows, width], "f32")] + [(s, t) for _, s, t in states],
        "decoder must return the decision followed by each updated state",
    )
    return args, outs


def _program_record(text):
    """The compiler's own record on a checked module: what it was read from and which level it reached."""
    found = re.search(r"\btsp\.program = \{([^{}]*)\}", text.partition("\n")[0])
    require(found, "module carries no checked program record")
    fields = dict(re.findall(r"(\w+) = (\"[^\"]*\"|@\w+|-?\d+)", found[1]))
    return {k: v.strip('"') if v[0] in '"@' else int(v) for k, v in fields.items()}


def check_programs(source, ir0, ir1, l1, importer):
    """Follow the one program from its source through IR-0 and IR-1 to the module that was scheduled.

    IR-0 is what gets lowered, IR-1 is its checked successor, and the scheduled L1 names both and the importer.
    """
    semantic, structured = _program_record(ir0.decode()), _program_record(ir1.decode())
    origin = sha256(source).hexdigest()
    require(
        semantic.get("source") == structured.get("source") == origin
        and semantic.get("entry") == structured.get("entry") == "@main"
        and (semantic.get("level"), structured.get("level")) == (0, 1)
        and structured.get("revision") == semantic.get("revision", 0) + 1,
        "checked IR does not descend from the decoder source",
    )
    stamps = re.findall(r'\btsp_tile\.checked_ir = "([^"]*)"', l1)
    require(
        stamps == [_stamp(importer, sha256(ir0).hexdigest(), sha256(ir1).hexdigest())],
        "scheduled program was not lowered from the checked IR",
    )


def _stamp(importer, ir0, ir1):
    return f"{importer}:{ir0}:{ir1}"


def native_plan(config, spec, checkpoint):
    require(
        config.ranks == config.stages
        and not (config.state or config.owners or config.scratch_slots)
        and config.route in ("auto", "linked")
        and config.policy == "device-resident"
        and config.objective == "first-feasible",
        "requires automatic device-resident PP with TP1",
    )
    return dict(
        version=1,
        profile=config.profile,
        objective="latency",
        rows=spec.rows,
        groups=1,
        budget=1.0,
        identity_order=False,
        weight_banks=2,
        weight_dtype="w4a8",
        quantization=checkpoint.spec.to_json(),
        input_mode="token_ids",
        output_mode=spec.output_mode,
        meshes=[dict(name="m0", axes=[dict(name="tp", size=1)], chips=[0])],
        stages=[
            dict(id=0, mesh="m0", mode="cutter", chips=list(config.binding or range(config.ranks)))
        ],
    )


def replay(system, args, lines, limits):
    """Reconstruct operation coverage, mutable owners and physical receives."""
    from ._links import verify_links

    chips = system["chips"]
    binding = system["stage_chips"]
    cuts = system["cuts"]
    require(
        positive(chips) and len(cuts) == chips and sorted(binding) == list(range(chips)),
        "wrong PP width",
    )
    states = {n: (i, s) for i, (n, s, t, r) in enumerate(args) if r == "state"}
    symbols = {}
    ranks = []
    start = 0
    for chip, (end, planes) in zip(binding, cuts, strict=True):
        require(
            positive(end) and end > start and type(planes) is int and planes >= 0,
            "empty or reversed stage",
        )
        ranks.append(
            dict(
                chip=chip,
                first=start,
                end=end,
                live_planes=planes,
                compute=0,
                weights=set(),
                reads=set(),
                writes=set(),
            )
        )
        start = end
    # The native printer is explicitly in generic mode. A single block
    # contains all scheduled ops, including its final return. Resident
    # declarations can appear after that block.
    accesses = set()
    index = rank = blocks = 0
    for line in lines:
        if line.startswith('  "tsp_tile.resident"'):
            arg = int(re.search(r"arg = (\d+)", line)[1])
            name = re.search(r'sym_name = "([^"]+)"', line)[1]
            require(name not in symbols and arg < len(args), "invalid resident")
            symbols[name] = args[arg][0]
        elif line.startswith("  ^bb"):
            blocks += 1
        elif line.startswith("    "):
            match = re.match(r'    (?:%\d+ = )?"([^"]+)"', line)
            require(match and blocks == 1 and rank < chips, "unknown Tile operation")
            kind = match[1]
            if kind not in ("arith.constant", "tsp_tile.load", "func.return"):
                ranks[rank]["compute"] += 1
            if "@" in line:
                for sym in re.findall(r"@([A-Za-z0-9_.$-]+)", line):
                    accesses.add((rank, kind, sym))
            index += 1
            if index == cuts[rank][0]:
                rank += 1
    require(blocks == 1 and rank == chips and index == cuts[-1][0], "incomplete Tile coverage")
    for rank, kind, sym in accesses:
        name = symbols[sym]
        field = (
            "weights"
            if name not in states
            else ("writes" if kind in ("tsp_tile.write_row", "tsp_tile.state_store") else "reads")
        )
        ranks[rank][field].add(name)
    owners = {}
    for rank in ranks:
        require(rank["compute"] > 0, "relay-only rank")
        require(
            rank["reads"] == rank["writes"] and not (owners.keys() & rank["writes"]),
            "split or unordered pool",
        )
        owners.update(dict.fromkeys(rank["writes"], rank["chip"]))
        for key in ("reads", "writes", "weights"):
            rank[key] = sorted(rank[key])
    require(owners.keys() == states.keys(), "missing mutable effect")
    layout = system["state_layout"]["tensors"]
    require(
        len(layout) == len(states) and {x["origin"] for x in layout} == states.keys(),
        "state layout coverage",
    )
    for tensor in layout:
        name = tensor["origin"]
        require(
            tensor["logical_shape"] == states[name][1]
            and {p["chip"] for p in tensor["placements"]} == {owners[name]},
            "state home disagrees with effects",
        )
    texts = [Path(c["ots"]).read_text() for c in system["chip"]]
    dispatch = system.get("link_dispatch", [])
    receipts, peak = verify_links(texts, system["topology"], limits, dispatch)
    require(
        len(receipts) == system["plane_hops"]
        and (chips == 1 or set(binding[1:]) <= {e[0] for e in receipts}),
        "missing inter-stage transport",
    )
    return dict(
        ranks=ranks,
        receive_count=len(receipts),
        receive_sha256=digest(sorted(receipts)),
        peak_fifo=peak,
    ), receipts


def publish(directory, spec, checkpoint, config, tools, elapsed, *, importer=None):
    from . import machine
    from .loader import DeploymentManifest, admit_cluster, _write_json_atomic
    from .staged import write_deployment

    directory = Path(directory).resolve()
    plan = json.loads((directory / "plan.json").read_text())
    require(plan == native_plan(config, spec, checkpoint), "changed placement request")
    source = directory / "stage.l0.mlir"
    ir0 = directory / "stage.ir0.mlir"
    ir1 = directory / "stage.ir1.mlir"
    require(ir0.is_file() and ir1.is_file(), "missing checked native IR artifacts")
    if importer is None:
        importer = str(executable_path(os.environ.get("TSPC_IMPORT") or Path(tools[0]).with_name("tspc-import")))
    args, outs = interface(source.read_text(), spec, checkpoint)
    key = file_digest(source)
    ir0_digest = file_digest(ir0)
    ir1_digest = file_digest(ir1)
    m = json.loads((directory / "stage.json").read_text())
    for chip in m["chip"]:
        chip["ots"] = str(directory / chip["ots"])
    require(m["stage_chips"] == plan["stages"][0]["chips"], "rank binding")
    with (directory / "stage.l1.mlir").open() as f:
        trace, _ = replay(m, args, f, machine.load(config.profile).c2c)
    _write_json_atomic(directory / "stage_plan.json", plan)
    plan.update(
        capacity={"context": spec.context},
        page_size=spec.page_size,
        checkpoint_identity=checkpoint.identity,
    )
    launch = dict(
        stage_id=0,
        tmpl_key=key,
        tmpl_id=0,
        phys_chips=list(range(config.ranks)),
        first_layer=0,
        end_layer=spec.layers,
        is_head=False,
        shared_head=True,
        mode="cutter",
        axes=plan["meshes"][0]["axes"],
    )
    template = dict(
        tmpl_id=0,
        sha256=key,
        directory=directory,
        manifest=m,
        arg_specs=args,
        out_specs=outs,
        compile_s=elapsed,
    )
    payload = dict(
        work_dir=directory,
        artifact_dir=directory,
        profile=config.profile,
        templates={key: template},
        stages=[launch],
    )
    data = write_deployment(
        payload,
        plan,
        model_id="custom",
        vocab_size=spec.vocab_size,
        layers=spec.layers,
        rows=spec.rows,
        groups=1,
        slots=spec.slots,
        state_slots=spec.sequence_slots,
        weight_dtype="w4a8",
        output_mode=spec.output_mode,
        publish=False,
    )
    path = directory / "deployment.json"
    data["required_capabilities"].append("synchronous_decoder_pipeline_v2")
    data["artifacts"][source.name] = key
    data["artifacts"][ir0.name] = ir0_digest
    data["artifacts"][ir1.name] = ir1_digest
    data["decoder_pipeline"] = dict(
        version=2,
        source=key,
        config=asdict(config),
        spec=asdict(spec),
        tools=[file_digest(t) for t in tools],
        checked_ir={
            "importer": file_digest(importer),
            "ir0_sha256": ir0_digest,
            "ir1_sha256": ir1_digest,
        },
        trace=trace,
    )
    # Validate the public representation. The native ABI uses tuples
    # for ports, while the persistent-session wire contract specifies JSON arrays.
    data = json.loads(json.dumps(data, allow_nan=False))
    bundle = DeploymentManifest(directory, data)
    admit_cluster(bundle, range(config.ranks), bundle.topology())
    _write_json_atomic(path, data)
    return path


def compile_decoder(text, *, decoder, checkpoint, config, work_dir, tools=None):
    from .pipeline import _target, _tools

    _target(config)
    plan = native_plan(config, decoder, checkpoint)
    tools = tools or _tools(config)
    require(len(tools) == 3 and all(tools), "decoder requires the native compiler and assembler")
    tools = tuple(str(executable_path(p)) for p in tools)
    opt, sched, assembler = tools
    importer = str(executable_path(os.environ.get("TSPC_IMPORT") or Path(opt).with_name("tspc-import")))
    interface(text, decoder, checkpoint)
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    require(not any(root.iterdir()), "output directory must be empty")
    (root / "stage.l0.mlir").write_text(text)
    (root / "plan.json").write_text(json.dumps(plan))
    start = time.monotonic()

    ir0_path = root / "stage.ir0.mlir"
    ir0_log = root / "import_ir0.log"
    with ir0_path.open("wb") as out, ir0_log.open("wb") as err:
        completed = subprocess.run(
            [importer, "--format=stablehlo", "stage.l0.mlir"],
            cwd=root,
            stdout=out,
            stderr=err,
        )
    if completed.returncode or not ir0_path.is_file() or ir0_path.stat().st_size == 0:
        raise CompilationError("ImplementationGap", "import_ir0", f"native decoder IR-0 import failed, see {ir0_log}")

    def run(phase, *command):
        log = root / (phase + ".log")
        with log.open("wb") as out:
            completed = subprocess.run(command, cwd=root, stdout=out, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise CompilationError(
                "ImplementationGap", phase, f"native decoder compilation failed, see {log}"
            )

    target = f"--tspc-machine={config.profile}"
    run("check_ir1", opt, target, "--tsp-semantics", "--tsp-structure", "stage.ir0.mlir", "-o", "stage.ir1.mlir")
    # The checked program is the one that is lowered and scheduled.
    checked = _stamp(*map(file_digest, (importer, ir0_path, root / "stage.ir1.mlir")))
    run(
        "lower",
        opt,
        target,
        f"--tspc-partition=plan=plan.json machine={config.profile}",
        f"--tspc-lower-general=machine={config.profile} checked-ir={checked}",
        "--mlir-print-op-generic",
        "stage.ir0.mlir",
        "-o",
        "stage.l1.mlir",
    )
    run(
        "schedule",
        sched,
        "--system",
        "stage.l1.mlir",
        f"--machine={config.profile}",
        "--weight-banks=2",
        "--groups=1",
        f"--pipeline-stages={config.stages}",
        f"--max-chips={config.ranks}",
        "-o",
        "stage",
        "--manifest",
        "stage.json",
        "--ots-asm",
        assembler,
    )
    return publish(root, decoder, checkpoint, config, tools, time.monotonic() - start, importer=importer)


def verify(bundle, template, system, config, l1):
    from .staged import _parse_func_specs
    from .loader import _artifact_bytes

    data = bundle.data
    pipeline = data["decoder_pipeline"]
    plan = pipeline["config"]
    spec = pipeline["spec"]
    declared = DecoderSpec(**{**spec, "derived_weights": tuple(spec["derived_weights"])})
    typed = DeploymentConfig(
        **{**plan, **{k: tuple(plan[k]) for k in ("owners", "binding", "state")}}
    )
    require(
        not (typed.owners or typed.state or typed.scratch_slots)
        and typed.objective == "first-feasible"
        and typed.route in ("auto", "linked")
        and len(pipeline["tools"]) == 3
        and all(re.fullmatch(r"[0-9a-f]{64}", t) for t in pipeline["tools"]),
        "invalid compiler configuration",
    )
    require(
        pipeline["version"] == 2
        and plan["policy"] == "device-resident"
        and plan["profile"] == data["profile"]
        and plan["ranks"] == plan["stages"] == system["chips"]
        and (plan["binding"] or list(range(system["chips"]))) == system["stage_chips"]
        and data["dp_replicas"] == 1
        and data.get("execution_kind", "decoder") == "decoder"
        and data["weight_dtype"] == "w4a8"
        and data["groups"] == 1
        and data["stages"][0]["axes"] == [{"name": "tp", "size": 1}]
        and all(k == v for k, v in data["stages"][0]["sym_remap"].items())
        and len(data["stages"]) == len(data["templates"]) == 1
        and data["stages"][0]["phys_chips"] == list(range(system["chips"]))
        and not data["boundaries"]
        and data["input_mode"] == "token_ids"
        and data["output_mode"] == spec["output_mode"]
        and all(spec[k] == data[k] for k in ("vocab_size", "rows", "slots", "layers", "page_size"))
        and data["capacity"]["context"] == spec["context"]
        and data["state_slots"] + 1 == spec["sequence_slots"],
        "invalid decoder envelope",
    )
    source = _artifact_bytes(bundle, bundle.artifact("stage.l0.mlir"))
    require(
        sha256(source).hexdigest() == pipeline["source"] == template["sha256"], "source identity"
    )
    checked = pipeline.get("checked_ir")
    require(
        isinstance(checked, dict)
        and all(
            isinstance(checked.get(k), str) and re.fullmatch(r"[0-9a-f]{64}", checked[k])
            for k in ("importer", "ir0_sha256", "ir1_sha256")
        ),
        "missing checked IR provenance",
    )
    ir0 = _artifact_bytes(bundle, bundle.artifact("stage.ir0.mlir"))
    ir1 = _artifact_bytes(bundle, bundle.artifact("stage.ir1.mlir"))
    require(
        sha256(ir0).hexdigest() == checked["ir0_sha256"]
        and sha256(ir1).hexdigest() == checked["ir1_sha256"],
        "checked IR artifact digest mismatch",
    )
    check_programs(source, ir0, ir1, l1, checked["importer"])
    args, outs, _ = _parse_func_specs(source.decode(), "main")
    require(
        digest([args, outs]) == digest([template["arg_specs"], template["out_specs"]]), "source ABI"
    )
    states = [(n, s, t) for n, s, t, r in args if r == "state"]
    width = 2 if declared.output_mode == "greedy_id" else declared.vocab_size
    require(
        states and outs == [([declared.rows, width], "f32")] + [(s, t) for _, s, t in states],
        "return type mismatch",
    )
    stage_io = data["stages"][0]["stage_io"]
    require(
        stage_io["out_returns"] == [0] + [-1] * len(states)
        and stage_io["out_keys"] == ["out:0"] + ["state:" + n for n, _, _ in states]
        and stage_io["in_keys"] == [f"{r if r!='runtime' else 'arg'}:{n}" for n, _, _, r in args],
        "invalid decoder wiring",
    )
    trace, receipts = replay(system, args, io.StringIO(l1), config.c2c)
    require(digest(trace) == digest(pipeline["trace"]), "invalid pipeline trace")
    system["expected_receives"] = receipts
