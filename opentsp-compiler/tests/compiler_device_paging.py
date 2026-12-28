"""Check complete IR-4 fetch records and corrupt individual encoded page obligations."""
import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
from onnx import helper as h, numpy_helper as nh

import compiler_device_execution as device
from compiler_onnx_import_check import model, tensor


def paging_case():
    calls = [
        h.make_node("Shape", ["x"], ["b0"], end=1),
        h.make_node("Concat", ["b0", "rest"], ["s0"], axis=0),
        h.make_node("Reshape", ["x", "s0"], ["y0"]),
        h.make_node("Shape", ["y0"], ["b1"], start=1, end=2),
        h.make_node("Concat", ["b1", "rest"], ["s1"], axis=0),
        h.make_node("Reshape", ["y0", "s1"], ["y"]),
    ]
    graph = model(calls, [tensor("x", ["B", "R", "D"])], [tensor("y", [None, None])],
                  [nh.from_array(np.array([-1], np.int64), "rest")])
    return "computed-(2, 3, 5)", graph, [(2, 3, 5)]


def compare(args, profile, mode):
    name, graph, shapes = paging_case()
    source = graph.SerializeToString(deterministic=True)
    root = device.invoke(args.driver, ["--format=onnx"], source)
    pipeline = ["--tspc-machine=" + profile, "--tsp-semantics=bind=0:2x3x5", "--tsp-structure"]
    if mode == "selected":
        pipeline.append("--tsp-merge")
    schedule_flag = "--tsp-schedule=mandatory-only=true" if mode == "mandatory" else "--tsp-schedule"
    physical = device.invoke(args.opt, pipeline + ["--tsp-distribute", "--tsp-tile", schedule_flag], root)
    blocks = int(re.search(rb"pages = (\d+) : i64", physical)[1])
    count = len(re.findall(rb'text = "ifetchm? ', physical))
    assert blocks > 0 and count == blocks, ("missing IR-4 fetch instructions", blocks, count)

    def compile_image():
        return device.compile_program(args, profile, mode, source, shapes)

    _, manifest, record = compile_image()
    assert manifest["text_blocks"] == blocks
    assert record["dispatch"]["verified_blocks"] == blocks
    assert record["dispatch"]["decoded_units"] > 0
    issues = {}
    original = device.invoke
    for fault, reason in (("delete", "missing page load"), ("bit", "instruction page bytes"),
                          ("alias", "overlapping text words"), ("fetch", "initial queue")):
        def corrupt(tool, flags, data):
            result = original(tool, flags, data)
            if tool != args.sched:
                return result
            path = Path(flags[flags.index("--manifest") + 1])
            meta = json.loads(path.read_text())
            words = meta["text_words"]
            if fault == "delete":
                words.pop()
            elif fault == "alias":
                words.append(words[0])
            elif fault == "bit":
                raw = bytearray.fromhex(words[-1]["hex"])
                raw[0] ^= 1
                words[-1]["hex"] = raw.hex()
            else:
                assembly = Path(flags[flags.index("-o") + 1])
                lines = assembly.read_text().splitlines(keepends=True)
                last_for_q = {}
                for idx, line in enumerate(lines):
                    if line.startswith("  ") and ": " in line:
                        last_for_q[line.strip().split(": ", 1)[0]] = idx
                drop = next(
                    (idx for idx, line in enumerate(lines)
                     if re.match(r"^  [^:]+: ifetchm? ", line) and idx < last_for_q[line.strip().split(": ", 1)[0]]),
                    next((idx for idx, line in enumerate(lines) if re.match(r"^  [^:]+: ifetchm? ", line)), None),
                )
                assert drop is not None
                text = "".join(lines[:drop] + lines[drop + 1:])
                assembly.write_text(re.sub(r"^bundle @cycle=\d+ \{\n}\n", "", text, flags=re.M))
            path.write_text(json.dumps(meta))
            return result

        with patch.object(device, "invoke", side_effect=corrupt):
            try:
                compile_image()
            except AssertionError as error:
                assert reason in str(error), (fault, str(error)[:200])
                issues[fault] = reason
        assert fault in issues, ("accepted corruption", fault)
    return dict(id=f"{name}/{profile}/{mode}", blocks=blocks, rejected=issues, **record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("driver", "opt", "sched", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    rows = [compare(args, p, m) for p in ("ref", "mini") for m in ("mandatory", "selected")]
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
