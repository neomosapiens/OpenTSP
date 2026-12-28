"""Prepare the research demo for static hosting, keeping the checkpoint and the packed weights off the site.

Run from the repository root with the toolchain environment. Only --download contacts the model host.
The regular TinyStories generator produces a private oracle. Build the site with --tinystories-online
target/tinystories-online to include just the program, the example data sheet and the binding layout.
"""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path

import tinystories as ts
from opentsp_vllm.models.tinystories import layout

MODEL = "calum/tinystories-gpt2-3M"
# The Safetensors conversion in the author's repository (refs/pr/1). Never load a remote pickle.
REVISION = "e417318f6fe8533d87dc9ac1baae2df5e739931a"
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
FILES = {
    "model.safetensors": "f69b09d679d3c93d61e149d9dc29ce3d01aaae07aa1243414faf51f421482aab",
    "vocab.json": "3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7",
}


def check_files(directory, download):
    for name, digest in FILES.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        elif download:
            with urllib.request.urlopen(URL + name, timeout=90) as r:
                data = r.read(16 << 20)
        else:
            raise SystemExit(f"Missing {path}. Supply the pinned files or pass --download.")
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Unexpected SHA-256 for {name}. Expected {digest}.")
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def offsets(data):
    """Absolute byte offsets of the named arrays in a Safetensors file."""
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    del header["__metadata__"]
    return start, {name: (start + a, start + b) for name, item in header.items() for a, b in [item["data_offsets"]]}


def bindings(checkpoint, package, host):
    """A row binds [source byte, stride in bytes, count, destination byte planes...].

    The checkpoint stores f32 in GPT-2 Conv1D order. Each matrix row goes to two f16 byte
    planes, and each bias or normalization vector goes to four f32 planes. The browser checks
    the completed package against the reference packer's digest before calling the simulator.
    """
    _, src = offsets(checkpoint)
    start, dst = offsets(package)
    blank = bytearray(len(package))
    blank[:start] = package[:start]
    # Copy only instructions, routing tables, masks and fixed arithmetic constants.
    # Even an unrecognized future tensor must never be included by default.
    static = r"tx\d+b\d+[ab]?|m\d+|(?:eps|gc[01]|half|hf|hm|invn|oh|one|seg\d+|zero)p\d"
    used = set()
    for name, (a, b) in dst.items():
        if re.fullmatch(static, name):
            blank[a:b] = package[a:b]
            used.add(name)
    rows = []
    cfg = ts.CFG
    h, half = cfg.hidden, cfg.half
    lanes = ts.tprofile.load(ts.PROFILE).vlanes

    def bind(source, first, stride, count, tensors, word=0):
        a, b = src["transformer." + source]
        if a + 4 * (first + stride * (count - 1)) >= b:
            raise ValueError(source)
        targets = []
        for name in tensors:
            start, end = dst[name]
            at = start + word * lanes
            if at + count > end:
                raise ValueError(name)
            targets.append(at)
            used.add(name)
        rows.append([a + 4 * first, 4 * stride, count, *targets])

    def vector(name, source, count=h, first=0):
        bind(source, first, 1, count, [f"{name}p{i}" for i in range(4)])

    # name -> checkpoint tensor, first input element, stride between input channels
    matrices = {
        "wq": ("attn.c_attn", 0, 3 * h), "wk": ("attn.c_attn", h, 3 * h), "wv": ("attn.c_attn", 2 * h, 3 * h),
        "wo": ("attn.c_proj", 0, h), "up0": ("mlp.c_fc", 0, cfg.ffn), "up1": ("mlp.c_fc", half, cfg.ffn),
        "dn0": ("mlp.c_proj", 0, h), "dn1": ("mlp.c_proj", half * h, h),
    }
    for layer in range(cfg.layers):
        prefix = f"h.{layer}."
        for hemi, group in (("west", layout.WEST_W), ("east", layout.EAST_W)):
            for name, height, width in layout.matrices(cfg, hemi):
                matrix, first, stride = matrices[name]
                for i in range(height):
                    pair = group[2 * (i % 8):2 * (i % 8) + 2]
                    bind(prefix + matrix + ".weight", first + i, stride, width,
                         [f"w{layer}s{s:02d}" for s in pair], layout.matrix_offset(cfg, name) + i // 8)
        for i, kind in enumerate("qkv"):
            vector(f"b{kind}_{layer}", prefix + "attn.c_attn.bias", h, i * h)
        vector(f"bo_{layer}", prefix + "attn.c_proj.bias")
        for i in range(2):
            vector(f"upb{i}_{layer}", prefix + "mlp.c_fc.bias", half, i * half)
        vector(f"dnb_{layer}", prefix + "mlp.c_proj.bias")
        for n in (1, 2):
            vector(f"ln{n}g_{layer}", prefix + f"ln_{n}.weight")
            vector(f"ln{n}b_{layer}", prefix + f"ln_{n}.bias")
    vector("lnfg_f", "ln_f.weight")
    vector("lnfb_f", "ln_f.bias")
    for i, token in enumerate(host["ids"]):
        chunk, row = divmod(i, host["rows"])
        group = (layout.WEST_W, layout.EAST_W)[chunk % 2]
        pair = group[2 * (row % 8):2 * (row % 8) + 2]
        bind("wte.weight", token * h, 1, h, [f"hd{s}" for s in pair], ((chunk // 2) * host["rows"] + row) // 8)
    if used != set(dst):
        raise ValueError(f"Unmapped tensors: {set(dst) - used}")
    return {
        "rows": rows,
        "tokens": src["transformer.wte.weight"][0], "positions": src["transformer.wpe.weight"][0],
        "sha256": hashlib.sha256(package).hexdigest(),
    }, blank


def prepare(directory, private, public):
    package = gzip.decompress((private / "tinystories.safetensors.gz").read_bytes())
    record = json.loads(gzip.decompress((private / "tinystories.json.gz").read_bytes()))
    # Only dimensions, token indices and memory locations. No embeddings or reference answers.
    host = {k: record[k] for k in (
        "source", "prompt", "position", "slots", "layers", "hidden", "vocabulary", "end", "ids",
        "x", "mask", "outputs", "keys", "values", "scores", "rows",
    )}
    plan, template = bindings((directory / "model.safetensors").read_bytes(), package, host)
    data = {"url": URL, "files": FILES, "host": host, "plan": plan}
    public.mkdir(parents=True, exist_ok=True)
    for name in ("tinystories.ots", "tinystories.txt"):
        shutil.copyfile(private / name, public / name)
    # One line of JSON followed by the blank binary package, see site/js/checkpoint.js.
    raw = json.dumps(data, separators=(",", ":")).encode() + b"\n" + template
    (public / "tinystories.layout.gz").write_bytes(gzip.compress(raw, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("target/checkpoint"))
    parser.add_argument("--download", action="store_true", help="fetch missing files from the pinned model revision")
    args = parser.parse_args()
    check_files(args.checkpoint, args.download)
    private = Path("target/tinystories")
    ts.make(ts.read_checkpoint(args.checkpoint), ts.read_words(args.checkpoint / "vocab.json"), MODEL, private)
    prepare(args.checkpoint, private, Path("target/tinystories-online"))


if __name__ == "__main__":
    main()
