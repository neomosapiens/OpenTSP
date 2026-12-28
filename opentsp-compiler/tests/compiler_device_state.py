"""Persistent physical state. Only the first invocation uploads the initial value."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from compiler_device_execution import PROFILES, VARIANTS_PER_CASE, compile_program, digest, iss
from compiler_state_check import Aliased, Counter, InputCounter


def histories():
    for kind in (Counter, InputCounter, Aliased):
        for functional in ((False,) if kind is Aliased else (False, True)):
            eager = kind()
            if kind is InputCounter:
                eager.acc = torch.tensor([3., -2.])
            initial = eager.acc.clone().numpy()
            values = torch.arange(initial.size, dtype=torch.float32)
            example = (eager.acc.clone(), values) if kind is InputCounter else (values,)
            program = torch.export.export(kind(), example)
            if functional:
                program = program.run_decompositions({})
            buf = io.BytesIO()
            torch.export.save(program, buf)
            steps = []
            for x in (values + 5, -values, values * 7 - 3):
                args = (eager.acc, x) if kind is InputCounter else (x,)
                result = list(eager(*args))
                if functional:
                    result.insert(0, eager.acc)
                steps.append((x.numpy(), [v.clone().numpy() for v in result], eager.acc.clone().numpy()))
            version = 1 if functional or kind is Aliased else 2
            yield kind.__name__ + ("-functional" if functional else ""), buf.getvalue(), initial, steps, version


def replay(profile, elf, manifest, initial, steps, version):
    abi = manifest["vector_abi"]
    assert abi["state"] == [[0, version]], abi
    width = abi["lanes"]
    windows = [(start, min(width, initial.size - start)) for start in range(0, initial.size, width)]
    assert abi["inputs"] == [[i, start, size] for i in (0, 1) for start, size in windows]
    assert abi["outputs"] == [[i, start, size] for i in range(len(steps[0][1])) for start, size in windows]
    chip = iss.Machine(profile)
    if "images" not in manifest:
        for item in manifest["text_words"]:
            chip.write_words(item["slice"], item["addr"], bytes.fromhex(item["hex"]))
        for item in manifest["preload"]:
            h = item["home"]
            if item["kind"] == "const":
                chip.write_vec(h["slices"], h["addr"], np.frombuffer(bytes.fromhex(item["hex"]), np.int32))
            elif item["kind"] == "bytes":
                for s, data in zip(h["slices"], item["planes"], strict=True):
                    chip.write_words(s, h["addr"], bytes.fromhex(data))
            else:
                assert item["kind"] == "arg"
    count = len(windows)
    args = [part["home"] for part in manifest["args"]]
    state, data = args[:count], args[count:]
    assert len(manifest["results"]) == len(abi["outputs"])
    outputs = [manifest["results"][i:i+count] for i in range(0, len(abi["outputs"]), count)]

    def upload(homes, v):
        for h, (start, size) in zip(homes, windows, strict=True):
            x = np.full(width, -991., np.float32)
            x[:size] = v.ravel()[start:start+size]
            chip.write_vec(h["slices"], h["addr"], x)

    def read(homes, v):
        x = b"".join(chip.read_vec(h["slices"], h["addr"], np.float32)[:size].tobytes()
                     for h, (_, size) in zip(homes, windows, strict=True))
        assert x == v.tobytes(), (homes, x.hex(), v.tobytes().hex())
        return digest(x)

    upload(state, initial)
    observations = []
    for x, expected, updated in steps:
        upload(data, x)
        runs = chip.run_images(elf, manifest) if "images" in manifest else [chip.run(elf)]
        assert all(not isinstance(r, tuple) or len(r) <= 2 or not r[2] for r in runs), runs
        cycles = [int(r[1] if isinstance(r, tuple) else r) for r in runs]
        assert min(cycles) > 0
        values = [read(h, y) for h, y in zip(outputs, expected, strict=True)]
        observations.append(dict(results=values, state=read(state, updated), cycles=cycles))
    return observations


def compare(options, population, limit=0):
    rows = []
    for name, source, initial, steps, version in population:
        for profile in PROFILES:
            for mode in ("mandatory", "selected"):
                row = dict(id=f"{name}/{profile}/{mode}", archive=digest(source), initial=digest(initial.tobytes()),
                           version=version, inputs=[digest(x.tobytes()) for x, _, _ in steps],
                           expected=[dict(results=[digest(y.tobytes()) for y in ys], state=digest(s.tobytes()))
                                     for _, ys, s in steps])
                try:
                    elf, manifest, info = compile_program(options, profile, mode, source, format_name="export",
                                                          image_limit=limit)
                    row.update(info)
                    if limit:
                        assert len(manifest.get("images", [])) > 1
                    row["observed"] = replay(profile, elf, manifest, initial, steps, version)
                except (AssertionError, KeyError, RuntimeError, ValueError) as error:
                    row["failure"] = repr(error)[:700]
                rows.append(row)
    options.report.write_text(json.dumps(rows, indent=2) + "\n")
    bad = [row for row in rows if "failure" in row]
    assert not bad, (len(bad), bad[0]["id"], bad[0]["failure"])
    return rows


def options():
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    successful = compare(options(), histories())
    assert len({row["id"] for row in successful}) == len(successful) == 5 * VARIANTS_PER_CASE
    assert sum(len(row["observed"]) for row in successful) == 15 * VARIANTS_PER_CASE
