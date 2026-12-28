"""Compile v1 tensor artifacts under an explicit transport policy."""

from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _native_abi, machine
from ._compatibility import admission, linked_invoke
from ._execution import zeros
from .contracts import CompilationError, config_dict, digest
from .loader import BundleLoader, DeploymentManifest


def _encode(data):
    return b64encode(data).decode()


def _seal_input_defaults(defaults, inputs):
    """Validate, encode, and digest ONNX overridable input defaults against public input ports."""
    if not defaults:
        return {}, None
    if not isinstance(defaults, dict):
        raise ValueError("input defaults must be a mapping")
    ports = {port["name"]: port for port in inputs}
    checked = {}
    for name in sorted(defaults):
        port = ports.get(name)
        if port is None:
            raise ValueError(f"input default {name!r} does not match any public input port")
        if port.get("role") == "weight":
            raise ValueError(f"input default {name!r} cannot target a weight port")
        arr = np.array(defaults[name], copy=True, order="C")
        if arr.dtype.kind in ("U", "S", "O"):
            raise ValueError(f"input default {name!r} has unsupported dtype {arr.dtype.name!r}")
        if arr.dtype.name != port.get("dtype"):
            raise ValueError(
                f"input default {name!r} dtype {arr.dtype.name!r} disagrees with port dtype {port.get('dtype')!r}"
            )
        if list(arr.shape) != list(port.get("shape", ())):
            raise ValueError(
                f"input default {name!r} shape {list(arr.shape)!r} disagrees with port shape {list(port.get('shape', ()))!r}"
            )
        checked[name] = arr
    encoded, _ = _native_abi.encode_embedded_weights(checked)
    return {"defaults": encoded}, _native_abi.defaults_value_digest(encoded)


class Capture(BundleLoader):
    def __init__(self, asm):
        super().__init__(asm)
        self.objects = {}
        self.link = None

    def _assemble(self, bundle, template):
        if self.link is not None:
            from .loader import _artifact_bytes

            texts = [_artifact_bytes(bundle, p, h).decode() for p, h in template.assembly]
            self.link.inspect(template, texts, machine.load(self.link.config.profile))
        images = super()._assemble(bundle, template)
        for (_, key), image in zip(template.assembly, images, strict=True):
            self.objects[key] = image
        return images


def build(source, config, tools, input_shapes, *, kernel=False):
    from .hlo_adapter import Source, validate_native_inputs
    from .onnx import OnnxProgram, import_onnx

    linked = kernel and config.ranks > 1
    if (
        (not kernel and config.policy != "host-transfer")
        or (linked and (config.ranks != config.stages or not isinstance(source, Source)))
        or config.owners
        or config.binding
        or (not linked and config.stages != 1)
        or config.state
        or config.scratch_slots
        or config.image_limit is not None
        or config.sram_words is not None
    ):
        raise CompilationError(
            "ConflictingConstraints",
            "compatibility",
            "requires unpinned host transfer, a singleton kernel or an ordered native tensor pipeline without native resource ceilings",
        )
    route = "linked" if linked else "kernel" if kernel else "compatibility"
    program = (
        source if isinstance(source, Source) else import_onnx(source, input_shapes=input_shapes)
    )
    if isinstance(program, Source):
        validate_native_inputs(program)
    revision = digest(program.identity)
    with TemporaryDirectory() as directory:
        link = None
        if linked:
            from .native_pipeline import TilePlan
            from .tensor import _compile_tensor_program

            link = TilePlan(config)

            def compile_source(*tools, compilation_mode, **kwargs):
                return _compile_tensor_program(
                    program.text,
                    *tools,
                    output_names=program.outputs,
                    quantization=program.quantization,
                    tile_plan=link,
                    **kwargs,
                )
        else:
            compile_source = program.compile

        path = Path(
            compile_source(
                *tools,
                work_dir=directory,
                profile=config.profile,
                chip_budget=config.ranks,
                compilation_mode="optimized" if kernel else "functional",
            )
        ).resolve()
        manifest = DeploymentManifest.read(path)
        if kernel and (
            manifest.data["execution_kind"] != "tensor" or len(manifest.data["stages"]) != 1
        ):
            raise CompilationError("InvariantViolation", "native", "expected a single tensor image")
        reader = Capture(tools[2])
        reader.link = link
        types = dict(f16="float16", f32="float32", i32="int32", i64="int64", i1="bool", i8="int8")
        signature = {
            key: [dict(v, dtype=types[v["dtype"]]) for v in fields]
            for key, fields in manifest.tensor_signature().items()
        }
        cluster = reader.load(admission(manifest, config), program.weights.__getitem__)
        try:
            cycles = (
                linked_invoke(cluster, link.plan, zeros(signature))
                if link
                else cluster.invoke_replica(0, zeros(signature))
            ).cycles
        finally:
            cluster.close()
        root = path.parent
        files = {
            p.relative_to(root).as_posix(): _encode(p.read_bytes())
            for p in root.rglob("*")
            if p.is_file() and p.resolve().is_relative_to(root)
        }
    size = sum(map(len, reader.objects.values()))
    if not size or cycles <= 0:
        raise CompilationError("InvariantViolation", "compatibility", "missing execution")
    defaults_fields, defaults_digest = (
        _seal_input_defaults(program.defaults, signature["inputs"])
        if isinstance(program, OnnxProgram) and program.defaults
        else ({}, None)
    )
    binding = tuple(range(config.ranks))
    return dict(
        version=2,
        config=config_dict(config),
        source=revision,
        profile=config.profile,
        machine=machine.load(config.profile).sha256,
        requires=["private-iss-v1", "quiescent-run"] + (["observe-c2c"] if link else []),
        plan=dict(
            source=revision,
            config=digest(config),
            kind=manifest.data["execution_kind"],
            **(dict(defaults_digest=defaults_digest) if defaults_digest is not None else {}),
            **(link.plan if link else {}),
        ),
        **(dict(receives=link.plan["receives"], peak_fifo=link.plan["peak_fifo"]) if link else {}),
        envelope=dict(group="synchronous", issue="serial", max_inflight=1),
        files=files,
        manifest=path.name,
        route=route,
        binding=binding,
        weights={
            k: dict(dtype=v.dtype.str, shape=v.shape, data=_encode(v.tobytes()))
            for k, v in program.weights.items()
        },
        objects={k: _encode(v) for k, v in reader.objects.items()},
        cycles=cycles,
        image_bytes=size,
        attempts=[dict(route=route, cycles=cycles, binding=binding, image_bytes=size)],
        **defaults_fields,
        **signature,
    )
