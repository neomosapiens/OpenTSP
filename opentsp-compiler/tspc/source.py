"""Public syntax adapters for the native OpenTSP semantic importer.

Each entry point returns checked IR-0 text as emitted by tspc-import. Supply
a pathlib.Path to keep the file's location (required by external ONNX data).
No decomposition, typing or graph transformation takes place here.
"""
import os
from pathlib import Path
import subprocess
import tempfile


class ImportError(ValueError):
    """The native importer rejected a source artifact."""


def _import(fmt, payload, *, entry=None):
    command = [os.environ.get("TSPC_IMPORT") or "tspc-import", "--format=" + fmt]
    if entry is not None:
        command.append("--entry=" + entry)
    if isinstance(payload, (str, os.PathLike)):
        command.append(os.path.abspath(os.fspath(payload)))
        data = None
    elif isinstance(payload, (bytes, memoryview, bytearray)):
        data = payload
    else:
        raise TypeError(f"expected {fmt} source bytes or path")
    result = subprocess.run(command, input=data, capture_output=True)
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        if result.returncode < 0:
            raise RuntimeError(f"tspc-import terminated by signal {-result.returncode} {message}")
        raise ImportError(message or f"tspc-import exited with status {result.returncode}")
    return result.stdout.decode("utf-8")


def import_onnx(model):
    """Import an ONNX ModelProto, serialized protobuf or model path."""
    if hasattr(model, "SerializeToString"):
        model = model.SerializeToString()
    return _import("onnx", model)


def import_stablehlo(module, *, entry=None):
    """Import MLIR text, bytecode, a portable artifact or a file (Path)."""
    if isinstance(module, str):
        module = module.encode()
    return _import("stablehlo", module, entry=entry)


def import_export(program):
    """Import an exported program, PT2 archive bytes or archive path."""
    if isinstance(program, (str, os.PathLike, bytes, memoryview, bytearray)):
        return _import("export", program)
    import torch
    if not isinstance(program, torch.export.ExportedProgram):
        raise TypeError("expected a torch.export.ExportedProgram or PT2 archive")
    # Write directly to disk so serialization does not make another full
    # in-memory copy of a large state dictionary.
    with tempfile.TemporaryDirectory(prefix="tspc-export-") as root:
        path = Path(root) / "source.pt2"
        torch.export.save(program, path)
        return _import("export", path)


def import_fx(module, args, *, kwargs=None, dynamic_shapes=None, strict=False):
    """Capture a GraphModule or nn.Module using the public exporter."""
    import torch
    program = torch.export.export(module, tuple(args), kwargs, dynamic_shapes=dynamic_shapes, strict=strict)
    return import_export(program)
