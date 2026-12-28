"""A source evaluator may return a view, including a backwards strided one."""
import argparse
import json
from pathlib import Path

import numpy as np
from onnx import helper as h

from compiler_onnx_import_check import model, tensor
import compiler_device_execution as device


def compare(args, profile, mode):
    graph = model([h.make_node("Neg", ["source"], ["out"])],
                  [tensor("source", [19])], [tensor("out", [19])])
    values = np.arange(38, dtype=np.float32)
    values[17] = -0.
    view = values[::-2]
    assert not view.flags.c_contiguous and np.signbit(view[10])
    raw = graph.SerializeToString(deterministic=True)
    image, manifest, code = device.compile_program(args, profile, mode, raw)
    observed = device.execute(profile, image, manifest, {"source": -view}, {"out": view})
    assert observed["observed"] == [device.digest(view.tobytes())]
    mutated = values.copy()
    mutated[17] = 0
    try:
        device.execute(profile, image, manifest, {"source": -view}, {"out": mutated[::-2]})
    except AssertionError as err:
        assert "out" in str(err)
    else:
        raise AssertionError("failed to compare the sign bit of a strided source value")
    return dict(id=profile + "/" + mode, rejected="zero sign bit", **code, **observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("driver", "opt", "sched", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    try:
        records = [compare(args, profile, mode) for profile in ("mini", "ref") for mode in ("selected", "mandatory")]
    except ValueError as error:
        raise AssertionError("strided reference rejected", str(error)) from error
    args.report.write_text(json.dumps(records, indent=2) + "\n")
