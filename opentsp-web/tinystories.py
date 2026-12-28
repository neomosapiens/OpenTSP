#!/usr/bin/env python3
"""Make the playground's whole-model example: one decode step of a GPT-2 trained on TinyStories, as one program.

  python3 opentsp-web/tinystories.py --checkpoint DIR [--out DIR]
  python3 opentsp-web/tinystories.py --synthetic SEED [--out DIR]

DIR of `--checkpoint` holds `vocab.json` and `pytorch_model.bin` or `model.safetensors` of calum/tinystories-gpt2-3M. Synthetic weights
have the same shapes and write no words. The files go to `--out` (default target/tinystories), from where `build.py --tinystories DIR`
takes them into the site. They hold the weights of the checkpoint, so its terms apply to them: do not commit them.

  tinystories.ots             the program: eight layers, the final normalization and the output head (`emit_step.py`)
  tinystories.txt             the data sheet of the first run: the token's vector, the mask, the cache of the prompt, and what the
                              numerical reference expects of every layer and of the head, bit for bit
  tinystories.safetensors.gz  the weight package
  tinystories.json.gz         what a host needs to go on after a run: tokens, embedding and where the program keeps its inputs and results

The head scores 7,680 of the 50,257 tokens. A token that never occurs in the training text keeps an embedding close to that of every
other such token, so the 7,680 embeddings farthest from the median are the vocabulary the model learned first.

Needs the toolchain environment (numpy, safetensors). It takes about a minute."""
import argparse
import base64
import dataclasses
import gzip
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np

from opentsp_tools import profile as tprofile
from opentsp_tools import refasm
from opentsp_vllm.models.tinystories import emit_block
from opentsp_vllm.models.tinystories import emit_step
from opentsp_vllm.models.tinystories import reference
from opentsp_vllm.models.tinystories import weights as W
from opentsp_vllm.models.tinystories.config import PROMPT, PROMPT_IDS, TINYSTORIES as CFG

ROOT = Path(__file__).resolve().parent.parent
NAME = "tinystories"
PROFILE = "ref"
POSITION = len(PROMPT_IDS) - 1            # the first run reads the last token of the prompt
CHUNK, CHUNKS = emit_step.CHUNK, emit_step.MAX_HEAD_CHUNKS
END = "<|endoftext|>"
# an opening for the tests, and its ids as the tokenizers package makes them from the files of GPT-2
OPENING = "A little dragon wanted a friend. One day"
OPENING_IDS = (32, 1310, 10441, 2227, 257, 1545, 13, 1881, 1110)
# the tensors a host rewrites for every token: the vector, the mask, the keys and the values
INPUTS = ("x0p", "maskp", "kc", "vc")


def read_torch(path):
    """The f32 tensors of a PyTorch file. Only tensors are built: the pickle can name nothing else."""
    kinds = {"FloatStorage": np.float32, "HalfStorage": np.float16, "ByteStorage": np.uint8, "BoolStorage": np.bool_, "LongStorage": np.int64}

    def tensor(storage, offset, size, stride, *_):
        part = storage[offset:]
        if size and offset + sum((n - 1) * s for n, s in zip(size, stride)) >= len(storage):
            raise pickle.UnpicklingError("a tensor is larger than its storage")
        return np.lib.stride_tricks.as_strided(part, size, [s * part.itemsize for s in stride]).copy()

    with zipfile.ZipFile(path) as z:
        root = next(n for n in z.namelist() if n.endswith("/data.pkl")).removesuffix("/data.pkl")

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return tensor
                if (module, name) == ("collections", "OrderedDict"):
                    return dict
                if module == "torch" and name in kinds:
                    return kinds[name]
                raise pickle.UnpicklingError(f"{module}.{name} is no part of a table of tensors")

            def persistent_load(self, pid):
                _, kind, key, *_ = pid
                return np.frombuffer(z.read(f"{root}/data/{key}"), kind)

        with z.open(f"{root}/data.pkl") as f:
            return {k: v for k, v in Reader(f).load().items() if v.dtype == np.float32}


def read_checkpoint(directory):
    from safetensors.numpy import load_file
    packed = directory / "model.safetensors"
    state = load_file(packed) if packed.exists() else read_torch(directory / "pytorch_model.bin")
    return W.from_gpt2_state_dict(CFG, state)


def read_words(path):
    """Token id -> its bytes, one character per byte. `vocab.json` writes a byte that is no printable character as one above 255."""
    plain = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    others = [b for b in range(256) if b not in plain]
    byte = {chr(b): chr(b) for b in plain} | {chr(256 + k): chr(b) for k, b in enumerate(others)}
    return {i: t if t == END else "".join(byte[c] for c in t) for t, i in json.loads(path.read_text()).items()}


def learned(wte, count):
    """The ids of the `count` embeddings farthest from the median one, in order."""
    table = wte.astype(np.float64)
    distance = np.linalg.norm(table - np.median(table, axis=0), axis=1)
    return np.sort(np.argsort(-distance, kind="stable")[:count])


def story(w, ids, prompt):
    """The tokens the reference chooses after the ids of `prompt`, as indices of `ids`, and the first position where the whole vocabulary has a
    likelier one (None: nowhere)."""
    cache, tokens, chosen, other = reference.HostKV(CFG), list(prompt), [], None
    for pos in range(CFG.slots):
        hidden = reference.decode_step(w, cache, tokens[pos], pos, logits=False).hidden
        if pos < len(prompt) - 1:
            continue
        logits = emit_step.head_logits(w, hidden)
        k = int(np.argmax(logits[ids]))
        if other is None and int(np.argmax(logits)) != ids[k]:
            other = pos
        chosen.append(k)
        tokens.append(int(ids[k]))
    return chosen, other


def stage_names(marks):
    """The comments that name the stages to the page."""
    return emit_block.stage_comments(marks, lambda layer, stage: stage if layer == CFG.layers else f"Layer {layer + 1} / {stage}", "Output head")


def number(x):
    return "0" if x == 0 and not np.signbit(x) else str(x)


def sheet(title, tensors, externs, views):
    """The data sheet: the inputs as bytes (the lanes left out are zero), and what the reference expects."""
    lines = [f"; {title}", "; The attached weight package fills the rest of the memory. Lanes not given are zero."]
    for name, words in tensors:
        for k, word in enumerate(words):
            word = word.rstrip(b"\0")
            if word:
                at, base = externs[name]
                lines.append(f"{at}:{base + k:#x} = hex {word.hex()}")
    for note, places, kind, values in views:
        lines += [f"; {note}"] if note else []
        lines.append(f"expect {' '.join(f'{s}:{a:#x}' for s, a in places)} = {kind} {' '.join(map(number, values))}")
    return "\n".join(lines) + "\n"


def make(w, names, source, out):
    ids = learned(w.wte, CHUNKS * CHUNK)
    inp = emit_step.step_inputs(POSITION, w=w, head_chunks=CHUNKS)
    # the head takes consecutive rows of the embedding: give it a table that holds the chosen ones
    inp = dataclasses.replace(inp, w=dataclasses.replace(w, wte=w.wte[ids]), head_lo=0)
    profile = tprofile.load(PROFILE)
    step = emit_step.Step(profile, inp)
    step.run()
    program, case = step.k.done("step")

    externs = {n: (int(s), int(a, 16)) for n, s, a in re.findall(r"^\.extern (\w+), slice=(\d+), addr=0x([0-9a-f]+)", program, re.M)}
    assert set(externs) == set(case["weights"]) and case["dump"] == list(case["expect"]["words"])
    size = profile.vlanes
    tensors = {n: [bytes.fromhex(t["hex"][k : k + 2 * size]) for k in range(0, len(t["hex"]), 2 * size)] for n, t in case["weights"].items()}
    inputs = [n for n in tensors if n.startswith(INPUTS)]

    # the words come in the order the program was written in: per layer the value, the key and the output, then the hidden state and the logits
    places = iter([tuple(map(int, p.split(":"))) for p in case["dump"]])
    want = emit_step.expected_words(inp)
    views, where = [], {}

    def view(name, kind, note=None):
        at = [next(places) for _ in want[name]]
        planes = [bytes(p) for p in want[name]]
        assert planes == [bytes.fromhex(case["expect"]["words"][f"{s}:{a}"]) for s, a in at], name
        vector = np.frombuffer(np.frombuffer(b"".join(planes), np.uint8).reshape(len(planes), -1).T.tobytes(), {"f16": "<f2", "f32": "<f4"}[kind])
        views.append((note, at, kind, vector))
        where[name] = at

    for layer in range(CFG.layers):
        view(f"v{layer}", "f32", f"layer {layer + 1}: the token's value and key for the cache, and the output")
        view(f"k{layer}", "f16")
        view(f"x{layer + 1}", "f32")
    view("hidden", "f32", "after the final normalization")
    for c in range(CHUNKS):
        view(f"logits{c}", "f32", None if c else f"the score of each token, {CHUNK} at a time")
    assert next(places, None) is None

    chosen, other = story(w, ids, PROMPT_IDS)
    # the same for an opening that a reader could type; the made-up weights know other tokens
    place = {int(i): k for k, i in enumerate(ids)}
    opening = OPENING_IDS if all(i in place for i in OPENING_IDS) else [int(i) for i in ids[:: len(ids) // len(OPENING_IDS)][: len(OPENING_IDS)]]
    assert int(np.argmax(np.concatenate([v[3][:CHUNK] for v in views[-CHUNKS:]]))) == chosen[0]

    host = {
        "source": source,
        "prompt": PROMPT,
        "position": POSITION,
        "slots": CFG.slots,
        "layers": CFG.layers,
        "hidden": CFG.hidden,
        "vocabulary": CFG.vocab,
        "tokens": [names.get(int(i), f" [{i}]") for i in ids],
        "end": END,
        # for the openings that readers type: the vocabulary in the order of its ids, and the ids of `tokens`
        "words": [names[i] for i in range(CFG.vocab)] if names else [],
        "ids": [int(i) for i in ids],
        # little-endian f16, one row per token and one per position
        "embedding": base64.b64encode(inp.w.wte.astype("<f2").tobytes()).decode(),
        "positions": base64.b64encode(w.wpe[: CFG.slots].astype("<f2").tobytes()).decode(),
        # [slice, address] of the byte planes of each vector
        "x": [externs[f"x0p{k}"] for k in range(4)],
        "mask": [externs[f"maskp{k}"] for k in range(4)],
        "outputs": [where[f"x{n + 1}"] for n in range(CFG.layers)] + [where["hidden"]],
        "keys": [where[f"k{n}"] for n in range(CFG.layers)],
        "values": [where[f"v{n}"] for n in range(CFG.layers)],
        "scores": [where[f"logits{c}"] for c in range(CHUNKS)],
        "rows": CHUNK,
        # what the numerical reference writes, as indices of `tokens`: for tests
        "reference": chosen,
        "opening": {"text": OPENING if names else None, "tokens": [place[i] for i in opening], "reference": story(w, ids, opening)[0]},
    }
    package = refasm.load().write_weights(PROFILE, [(n, None, words) for n, words in tensors.items() if n not in inputs])
    title = f'After "{PROMPT}": what the model needs to choose the next token, and what every layer must give.'
    out.mkdir(parents=True, exist_ok=True)
    body = "\n".join(line for line in program.split("\n") if not line.startswith(";"))
    head = f"; A GPT-2 decode step: {CFG.layers} layers, the final normalization and the output head, for one token.\n; Generated by opentsp-web/tinystories.py.\n"
    (out / f"{NAME}.ots").write_text(head + stage_names(step.blk.marks) + body)
    (out / f"{NAME}.txt").write_text(sheet(title, [(n, tensors[n]) for n in inputs], externs, views))
    (out / f"{NAME}.safetensors.gz").write_bytes(gzip.compress(package, mtime=0))
    (out / f"{NAME}.json.gz").write_bytes(gzip.compress(json.dumps(host).encode(), mtime=0))
    words = "".join(host["tokens"][k] for k in chosen).encode("latin-1").decode(errors="replace")
    print(f"{out}: {sum(p.stat().st_size for p in out.glob(NAME + '.*')) / 1e6:.1f} MB. {PROMPT!r} goes on with {words!r}.")
    print("The whole vocabulary gives the same words." if other is None else f"The whole vocabulary has a likelier token at position {other}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--checkpoint", type=Path, metavar="DIR")
    kind.add_argument("--synthetic", type=int, metavar="SEED")
    parser.add_argument("--out", type=Path, default=ROOT / "target/tinystories")
    args = parser.parse_args()
    if args.checkpoint:
        make(read_checkpoint(args.checkpoint), read_words(args.checkpoint / "vocab.json"), "calum/tinystories-gpt2-3M", args.out)
    else:
        make(W.synthetic(CFG, args.synthetic), {}, None, args.out)


if __name__ == "__main__":
    main()
