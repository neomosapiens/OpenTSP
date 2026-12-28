"""Physical binding, link replay and ISS qualification of actual assembled images."""

import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import os
import subprocess
import tempfile

from . import _native_abi, iss
from ._execution import Static, prepare, resident_state, zero_call, zeros
from ._links import check, verify_links
from .contracts import CompilationError, digest


_STDERR_IR_DUMP_MARKERS = (
    "\nmodule attributes {",
    '\n"builtin.module"(',
    "\nnote: see current operation:",
)


def _format_tool_stderr(stderr_text: str, *, head_chars: int = 1200, max_chars: int = 1500) -> str:
    cleaned = stderr_text.replace("\x00", "")
    cut = len(cleaned)
    for marker in _STDERR_IR_DUMP_MARKERS:
        pos = cleaned.find(marker)
        if pos > 0 and ("error:" in cleaned[:pos] or "<stdin>:" in cleaned[:pos]):
            cut = min(cut, pos)
    cleaned = cleaned[:cut]

    kept_lines: list[str] = []
    has_diag = False
    saw_bytecode = False
    for line in cleaned.splitlines():
        magic_hit = False
        for magic in ("MLIR\\EF", "MLIR\\ef", "MLIR\xef"):
            if magic in line:
                saw_bytecode = True
                magic_hit = True
                prefix = line.split(magic, 1)[0].rstrip()
                if any(tok in prefix for tok in ("error:", "warning:", "note:", "<stdin>:")):
                    kept_lines.append(prefix)
                    if "error:" in prefix or "<stdin>:" in prefix:
                        has_diag = True
                break
        if magic_hit:
            if has_diag:
                break
            continue
        if "\\00" in line:
            is_diag_line = any(tok in line for tok in ("error:", "warning:", "note:", "<stdin>:"))
            is_bytecode_soup = bool(re.search(r"\\[0-9A-Fa-f]{2}.*\\00.*\\00", line)) and not (
                "'" in line or '"' in line
            )
            if is_diag_line and not is_bytecode_soup:
                kept_lines.append(line)
                if "error:" in line or "<stdin>:" in line:
                    has_diag = True
                continue
            saw_bytecode = True
            if is_diag_line:
                prefix = line.split("\\00", 1)[0].rstrip()
                if prefix:
                    kept_lines.append(prefix)
                    if "error:" in prefix or "<stdin>:" in prefix:
                        has_diag = True
            if has_diag:
                break
            continue
        if "error:" in line or "<stdin>:" in line:
            has_diag = True
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()
    if not cleaned:
        cleaned = (
            "(tool stderr omitted binary bytecode dump)"
            if saw_bytecode
            else stderr_text.replace("\x00", "").strip()
        )
    if len(cleaned) <= max_chars:
        return cleaned
    ellipsis = "\n...\n"
    tail_chars = max(0, max_chars - head_chars - len(ellipsis))
    if tail_chars <= 0:
        return cleaned[:max_chars]
    return f"{cleaned[:head_chars].rstrip()}{ellipsis}{cleaned[-tail_chars:].lstrip()}"


def invoke_tool(args, source=None, *, binary=False):
    """Run a compiler tool. A program that it refuses is `PlanningUnresolved`. A crash is `InvariantViolation`,
    because it is a defect of the compiler and not a property of the program.

    `TSPC_TOOL_SECONDS` limits the time of one tool run. The default is one hour, and 0 is no limit.
    """
    src_bytes = source.encode("utf-8") if isinstance(source, str) else source
    name = os.path.basename(str(args[0]))
    seconds = float(os.environ.get("TSPC_TOOL_SECONDS") or 3600)
    try:
        proc = subprocess.run(args, input=src_bytes, capture_output=True, text=False, timeout=seconds or None)
    except subprocess.TimeoutExpired as exc:
        raise CompilationError(
            "PlanningUnresolved", "native", f"{name} did not finish in {seconds:g} s (TSPC_TOOL_SECONDS)"
        ) from exc
    except OSError as exc:
        raise CompilationError("PlanningUnresolved", "native", str(exc)) from exc
    if proc.returncode:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode < 0:
            raise CompilationError(
                "InvariantViolation", "native",
                f"defect in {name}, stopped by signal {-proc.returncode}: {_format_tool_stderr(stderr)}",
            )
        raise CompilationError("PlanningUnresolved", "native", _format_tool_stderr(stderr))
    return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")


def _compile_native_group(mlir, profile, tools, native_opts):
    opt, sched, asm = tools
    if not (opt and sched and asm):
        raise CompilationError(
            "PlanningUnresolved", "native", "requires TSPC_OPT, TSPC_SCHED, and OTS_ASM"
        )
    opts = dict(native_opts or {})
    bind_spec = opts.get("bind")
    sem_flag = f"--tsp-semantics=bind={bind_spec}" if bind_spec else "--tsp-semantics"
    flags = [opt, f"--tspc-machine={profile}", sem_flag, "--tsp-structure"]
    if opts.get("optimize"):
        flags.append("--tsp-optimize=passes=all")
    if opts.get("merge"):
        flags.append("--tsp-merge")

    dist_parts = []
    if opts.get("ranks"):
        dist_parts.append("ranks=" + ",".join(map(str, opts["ranks"])))
    if opts.get("mode") and opts["mode"] != "explicit":
        dist_parts.append(f"mode={opts['mode']}")
    if opts.get("binding"):
        dist_parts.append("binding=" + ",".join(map(str, opts["binding"])))
    if opts.get("inputs"):
        dist_parts.append("inputs=" + ",".join(map(str, opts["inputs"])))
    if opts.get("placement"):
        dist_parts.append("placement=" + ",".join(map(str, opts["placement"])))
    if opts.get("outputs"):
        dist_parts.append("outputs=" + ",".join(map(str, opts["outputs"])))
    if opts.get("stages") and int(opts["stages"]) > 1:
        dist_parts.append(f"stages={int(opts['stages'])}")
    flags.append("--tsp-distribute" + ("=" + " ".join(dist_parts) if dist_parts else ""))

    tile_parts = []
    if opts.get("sequence_capacity") is not None:
        tile_parts.append(f"sequence-capacity={int(opts['sequence_capacity'])}")
    if opts.get("element_capacity") is not None:
        tile_parts.append(f"element-capacity={int(opts['element_capacity'])}")
    if opts.get("string_capacity") is not None:
        tile_parts.append(f"string-capacity={int(opts['string_capacity'])}")
    if opts.get("approximate_f32_matmul"):
        tile_parts.append("approximate-f32-matmul=true")
    flags.append("--tsp-tile" + ("=" + " ".join(tile_parts) if tile_parts else ""))
    sched_parts = []
    if opts.get("image_limit") is not None:
        sched_parts.append(f"image-limit={int(opts['image_limit'])}")
    if opts.get("sram_words") is not None:
        sched_parts.append(f"sram-words={int(opts['sram_words'])}")
    flags.extend(["--tsp-schedule" + ("=" + " ".join(sched_parts) if sched_parts else ""), "--emit-bytecode"])

    src_bytes = mlir if isinstance(mlir, (bytes, bytearray)) else mlir.encode("utf-8")
    bc = invoke_tool(flags, src_bytes, binary=True)
    ir_sha256 = sha256(bc).hexdigest()

    with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as directory:
        root = Path(directory)
        ir4_path = root / "program.mlirbc"
        ir4_path.write_bytes(bc)
        man_path = root / "manifest.json"
        ots_out = root / "program.ots"
        invoke_tool(
            [
                sched,
                str(ir4_path),
                f"--machine={profile}",
                "-o",
                str(ots_out),
                "--ots-asm",
                asm,
                "--manifest",
                str(man_path),
            ]
        )
        manifest = json.loads(man_path.read_text())
        if manifest.get("format") == "indexed-dma-v1":
            return [ots_out.read_bytes()], manifest, ir_sha256
        if "chip" in manifest:
            texts = [Path(c.pop("ots")).read_text() for c in manifest["chip"]]
            manifest.pop("timing", None)
            manifest["machine"].pop("path", None)
        elif "images" in manifest:
            texts = [img["assembly"] for img in manifest["images"]]
        elif "launches" in manifest:
            texts = []
            for launch in manifest["launches"]:
                if launch.get("format") == "opentsp.image-sequence.v1":
                    texts.extend(img["assembly"] for img in launch["images"])
                else:
                    texts.append(launch["assembly"])
        else:
            texts = [ots_out.read_text()]
            manifest.pop("timing", None)
        return texts, manifest, ir_sha256


def compile_group(mlir, profile, tools, native_opts=None):
    if native_opts is not None or (isinstance(mlir, str) and "tsp.program" in mlir):
        return _compile_native_group(mlir, profile, tools, native_opts)
    opt, sched, asm = tools
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "tile.mlir"
        path.write_text(
            invoke_tool([opt, f"--tspc-machine={profile}", "--mlir-print-op-generic"], mlir)
        )
        invoke_tool(
            [
                sched,
                "--system",
                path,
                "-o",
                root / "image",
                "--manifest",
                root / "system.json",
                "--ots-asm",
                asm,
                f"--machine={profile}",
            ]
        )
        m = json.loads((root / "system.json").read_text())
        texts = [Path(c.pop("ots")).read_text() for c in m["chip"]]
        m.pop("timing", None)
        m["machine"].pop("path", None)
        return texts, m


def _assemble_all(texts, asm):
    if len(texts) <= 8:
        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as folder:
            return [iss.assemble(t, asm, folder) for t in texts]

    def assemble_batch(batch):
        with tempfile.TemporaryDirectory(dir=iss.fast_temp_root()) as folder:
            return [iss.assemble(t, asm, folder) for t in batch]

    workers = min(8, len(texts))
    chunk = (len(texts) + workers - 1) // workers
    batches = [texts[i : i + chunk] for i in range(0, len(texts), chunk)]
    with ThreadPoolExecutor(max_workers=len(batches)) as pool:
        return [elf for group in pool.map(assemble_batch, batches) for elf in group]


from ._collective_proof import verify_collective_participation


def _require_productive_ranks(manifest, config, receives, texts, send_skew=0):
    if config.ranks <= 1:
        return
    coll_ranks = verify_collective_participation(
        manifest, config.ranks, receives, texts, send_skew=send_skew
    )
    for stage in range(config.ranks):
        has_compute = bool(re.search(r"VXM\[|MXM\[|SXM\[", texts[stage]))
        if not has_compute and stage not in coll_ranks:
            raise CompilationError(
                "PlanningUnresolved", "placement", "rank contains no computation"
            )


def qualify(common, texts, system, layout, binding, config, target, asm):
    if len(texts) != config.ranks:
        raise CompilationError(
            "PlanningUnresolved", "placement", "incomplete physical rank coverage"
        )
    if system:
        check(system["machine"]["sha256"] == target.sha256, "machine hash")
        receives, peak = verify_links(
            texts, system["topology"], target.c2c, system.get("link_dispatch")
        )
        check(len(receives) == system["plane_hops"], "lost transfer")
        check(len(system["results"]) == sum(layout["counts"]), "output arity")
        _require_productive_ranks(
            system, config, receives, texts, send_skew=int(target.c2c.get("send_skew", 0))
        )
    else:
        receives, peak = [], 0
    objects = _assemble_all(texts, asm)
    required = ["static-system", "quiescent-run"]
    if "resident" in layout:
        required.append("persistent-sram")
    if len(objects) > 1:
        required.append("observe-c2c")
    record = dict(
        common,
        system=system,
        layout=dict(layout, width=target.vlanes),
        binding=binding,
        route="static" if system else "reference",
        requires=required,
        receives=receives,
        peak_fifo=peak,
        objects=[base64.b64encode(x).decode() for x in objects],
        object_digests=[sha256(x).hexdigest() for x in objects],
        image_bytes=sum(map(len, objects)),
        assembly=[sha256(t.encode()).hexdigest() for t in texts],
    )
    opts = [{}]
    if len(objects) > 1:
        opts = [
            dict(link_latency=target.c2c[key]) for key in ("link_latency_min", "link_latency_max")
        ]
    times = []
    for options in opts:
        device = iss.create_system(target.asm_name, len(objects), **options)
        engine = None
        try:
            engine = Static(record, device)
            result = engine.invoke(prepare(record["inputs"], zeros(record)))
            times.append(result.cycles)
        finally:
            if engine is not None:
                engine.close()
                engine = None
            if hasattr(device, "close"):
                device.close()
            device = None
    check(min(times) > 0 and len(set(times)) == 1, "unstable calibration")
    record["cycles"] = times[0]
    return record


@iss.calibration()
def qualify_native(
    common,
    texts,
    manifest,
    ir_sha256,
    binding,
    config,
    target,
    asm,
    *,
    layout_ports=None,
    embedded_weights=None,
):
    """Assemble and ISS-calibrate a native IR-0..IR-4 manifest into a v2 deployment record."""
    if "chip" in manifest:
        if len(texts) != config.ranks:
            raise CompilationError(
                "PlanningUnresolved", "placement", "incomplete physical rank coverage"
            )
        check(manifest["machine"]["sha256"] == target.sha256, "machine hash")
        receives, peak = verify_links(
            texts, manifest["topology"], target.c2c, manifest.get("link_dispatch")
        )
        check(len(receives) == manifest["plane_hops"], "lost transfer")
        _require_productive_ranks(
            manifest, config, receives, texts, send_skew=int(target.c2c.get("send_skew", 0))
        )
        system = manifest
        native_manifest = {
            "format": "opentsp.system.v1",
            "ir_sha256": ir_sha256,
            "vector_abi": deepcopy(manifest["vector_abi"]),
        }
        if manifest.get("collective_ops"):
            coll_ops = manifest["collective_ops"]
            coll_dig = digest(manifest["collective_participation"])
            native_manifest["collective_ops"] = coll_ops
            native_manifest["collective_digest"] = coll_dig
            plan_doc = dict(common["plan"])
            plan_doc["collective_ops"] = coll_ops
            plan_doc["collective_digest"] = coll_dig
            common = dict(common, plan=plan_doc)
    else:
        if config.ranks != 1:
            raise CompilationError(
                "PlanningUnresolved", "placement", "expected single-chip manifest for ranks=1"
            )
        receives, peak = [], 0
        system = None
        native_manifest = deepcopy(manifest)
        native_manifest["ir_sha256"] = ir_sha256
        if native_manifest.get("format") == "opentsp.image-sequence.v1":
            if config.image_limit is None:
                if "image_limit" in native_manifest:
                    img_lim = native_manifest["image_limit"]
                    if type(img_lim) is int and img_lim == 0:
                        native_manifest.pop("image_limit")
                    else:
                        raise CompilationError(
                            "PlanningUnresolved",
                            "schedule",
                            f"uncapped image-sequence emitted invalid image_limit {img_lim!r}",
                        )
            else:
                img_lim = native_manifest.get("image_limit")
                if type(img_lim) is not int or img_lim != config.image_limit:
                    raise CompilationError(
                        "PlanningUnresolved",
                        "schedule",
                        f"image-sequence image_limit {img_lim!r} differs from config {config.image_limit!r}",
                    )
        if "images" in native_manifest:
            for img in native_manifest["images"]:
                img.pop("assembly", None)
        if "launches" in native_manifest:
            for launch in native_manifest["launches"]:
                if launch.get("format") == "opentsp.image-sequence.v1":
                    for img in launch["images"]:
                        img.pop("assembly", None)
                else:
                    launch.pop("assembly", None)

    objects = _assemble_all(texts, asm)
    required = ["static-system", "quiescent-run"]
    if config.ranks > 1:
        required.append("observe-c2c")
    if resident_state(common):
        required.append("persistent-sram")
    if native_manifest.get("format") in (
        "opentsp.image-sequence.v1",
        "opentsp.stream-sequence.v1",
    ):
        required.append("replace-objects")

    layout = dict(width=target.vlanes, packed=True)
    if layout_ports is not None:
        layout["ports"] = layout_ports

    weights_enc, weight_digests = _native_abi.encode_embedded_weights(embedded_weights or {})
    record = dict(
        common,
        vector_abi=deepcopy(manifest["vector_abi"]),
        native_manifest=native_manifest,
        system=system,
        layout=layout,
        binding=binding,
        route="static",
        requires=required,
        receives=receives,
        peak_fifo=peak,
        objects=[base64.b64encode(x).decode() for x in objects],
        object_digests=[sha256(x).hexdigest() for x in objects],
        image_bytes=sum(map(len, objects)),
        assembly=[sha256(t.encode()).hexdigest() for t in texts],
    )
    record["port_binding"] = _native_abi.bind_ports(
        record["vector_abi"], manifest, record["inputs"], record["outputs"]
    )
    _native_abi.check_argument_homes(record["port_binding"])
    if weights_enc:
        record["weights"] = weights_enc
        record["weight_digests"] = weight_digests

    opts = (
        [dict(link_latency=target.c2c[key]) for key in ("link_latency_min", "link_latency_max")]
        if config.ranks > 1
        else [{}]
    )
    times = []
    for options in opts:
        device = iss.create_system(target.asm_name, config.ranks, **options)
        engine = None
        try:
            engine = Static(record, device)
            result = engine.invoke(zero_call(engine), check_status=False)
            times.append(result.cycles)
        finally:
            if engine is not None:
                engine.close()
                engine = None
            if hasattr(device, "close"):
                device.close()
            device = None
    check(min(times) > 0 and len(set(times)) == 1, "unstable calibration")
    record["cycles"] = times[0]
    return record
