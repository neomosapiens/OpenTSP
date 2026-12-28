#!/usr/bin/env python3
"""Reproduce the weight-free Tang playground fixture from the qualified TSPC package.

The board binary interleaves constants, KV space, refill pages, queue text and launch
descriptors. Keep only the fixed suffix after the final learned tensor. The browser
fills the other slots from the original checkpoint and checks the entire binary.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "opentsp-web/tests/data/tang138k"
BOARD = ROOT / "docs/tang138k-run.json"
SOURCE = "https://huggingface.co/roneneldan/TinyStories-8M/resolve/8612e3b15c66ffa94eaa6ee0de5c96edd2d630af/"
FILES = {
    "pytorch_model.bin": (112405309, "22c355bfabebc1f6c861b3f5d7a801e96c7f6da4af4bb0f7780096ab82ea6716"),
    "tokenizer.json": (2107652, "f6ed3d307010c244c22aeffbde05f419cf277c23e64cf98b673cac5449cfeff5"),
}
# Before this boundary only six broadcast f32 constants survive removal of all
# learned tensors. The suffix contains the remaining tables and the linked code.
SUFFIX = 40766208
CODE_SHA = "9edae91b768ee0e6f9f1907f4a42725d1b0bbf992e91e0e8f23c21878e95cb2f"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        dest = directory / name
        if not dest.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(SOURCE + name, timeout=120) as r:
                        data = r.read(size + 1)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            require(sha(data) == digest, f"unexpected {name}")
            dest.write_bytes(data)
        require(sha(dest.read_bytes()) == digest, f"unexpected {dest}")


def extract(checkpoint, package, dest):
    """Use only verified, uncompressed float storages. Never unpickle a checkpoint."""
    import numpy as np

    board = json.loads(BOARD.read_bytes())["compiler"]
    report = json.loads((package / "lowering.json").read_bytes())
    image = bytearray((package / "image.bin").read_bytes())
    require(report["plan"]["kind"] == "native-ir0-ir4" and report["route"] == board["route"], "wrong pipeline")
    require(report["semantics"] == board["ir4_sha256"], "wrong schedule")
    require(sha(image) == board["image_sha256"] == report["artifacts"]["image.bin"], "wrong image")
    data = checkpoint.read_bytes()
    require(sha(data) == FILES["pytorch_model.bin"][1], "wrong checkpoint")
    slots = []
    # Storage 0 is the tied table, 1 is the position table, then eight groups
    # of 15 tensors and the final normalization pair. See opentsp_models/tinystories.py.
    with zipfile.ZipFile(checkpoint) as archive:
        for i in range(124):
            part = (i - 2) % 15 if 2 <= i < 122 else -1
            if part in (2, 3):  # Mask buffers are not learned parameters.
                continue
            info = archive.getinfo(f"pytorch_model/data/{i}")
            require(info.compress_type == zipfile.ZIP_STORED, "compressed tensor")
            start = info.header_offset
            start += 30 + sum(struct.unpack_from("<HH", data, start + 26))
            n = 256 * 256 if i == 1 else info.file_size // 4
            raw = np.frombuffer(data, "<f4", n, start)
            columns = 0
            if i == 0 or part in (4, 5, 6, 7, 11, 13):
                columns = 1024 if part == 13 else 256
                rows = raw.astype("<f2").reshape(-1, columns)
                pad = -len(rows) % 32
                rows = np.concatenate((rows, np.repeat(rows[-1:], pad, axis=0)))
                raw = rows.reshape(-1, 32, columns // 32, 32).transpose(0, 2, 1, 3).copy()
            packed = raw.view("u1").reshape(-1, 32, raw.itemsize).transpose(0, 2, 1).tobytes()
            at = image.find(packed)
            require(at >= 0 and at + len(packed) <= SUFFIX, f"missing tensor {i}")
            slots.append([start, at, n, columns])
            image[at:at + len(packed)] = bytes(len(packed))
    constants = []
    for at in range(0, SUFFIX, 128):
        block = image[at:at + 128]
        if any(block):
            require(all(block[k:k + 32] == block[k:k + 1] * 32 for k in range(0, 128, 32)), "unmapped tensor")
            constants.append([at, *block[::32]])
    code = image[SUFFIX:]
    require(len(constants) == 6 and len(slots) == 108 and sha(code) == CODE_SHA, "unexpected layout")
    native = report["native_manifest"]
    roles = [s["role"] for s in native["stages"][:-1]]
    require(roles == [r[0] for r in json.loads(BOARD.read_bytes())["stage_profile"]["rows"]], "different launches")
    layout = dict(slots=slots, constants=constants, kv=[native["state_begin"], native["state_end"]])
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "layout.json").write_text(json.dumps(layout, separators=(",", ":")) + "\n")
    with (dest / "tspc.code.gz").open("wb") as f:
        with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
            stream.write(code)


def publish(dest):
    """Copy only the verified, non-executable test fixture and public identities."""
    run = json.loads(BOARD.read_bytes())
    board, example = run["compiler"], run["example"]
    profile = ROOT / "opentsp-fpga/config/tang138k.json"
    require(sha(profile.read_bytes()) == board["profile_sha256"], "different FPGA profile")
    layout = json.loads((FIXTURE / "layout.json").read_bytes())
    code = (FIXTURE / "tspc.code.gz").read_bytes()
    raw = gzip.decompress(code)
    require(sha(raw) == CODE_SHA and SUFFIX + len(raw) == board["image_bytes"], "different code fixture")
    # Only the digest is needed to compare generated IDs. No continuation or clock trace is an input to the runner.
    ids = json.dumps(example["output_ids"], separators=(",", ":")).encode()
    encoding = ROOT / "opentsp-arch-spec/isa-db/generated/encoding.json"
    queues = {n: label for label, n in json.loads(encoding.read_bytes())["queues"]["names"].items()
              if n < 12 or 44 <= n < 56 or 88 <= n < 144}
    default = dict(prompt=example["prompt"], inputs=example["input_ids"], count=len(example["output_ids"]), ids_sha256=sha(ids),
                   cycles=example["architectural_cycles"], kv_sha256=example["kv_sha256"])
    manifest = dict(layout, source=SOURCE, files=FILES, default=default, image=board["image_sha256"], queues=queues,
                    bytes=board["image_bytes"], ir4=board["ir4_sha256"], profile=board["profile_sha256"],
                    code=CODE_SHA, roles=[r[0] for r in run["stage_profile"]["rows"]])
    (dest / "tspc.code.gz").write_bytes(code)
    (dest / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "target/tang8m")
    parser.add_argument("--download", action="store_true", help="get the pinned files under target/tang8m")
    parser.add_argument("--package", type=Path, help="regenerate the test fixture from the board package")
    parser.add_argument("--out", type=Path, default=ROOT / "target/tang8m-fixture")
    args = parser.parse_args()
    if not (args.download or args.package):
        parser.error("choose --download or --package")
    if args.download:
        fetch(args.checkpoint)
    if args.package:
        extract(args.checkpoint / "pytorch_model.bin", args.package, args.out)


if __name__ == "__main__":
    main()
