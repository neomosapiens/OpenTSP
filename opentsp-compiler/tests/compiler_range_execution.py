"""The pinned Range function rounds the count and every loop carry independently."""
import argparse
import json
from pathlib import Path

import numpy as np
from onnx import defs, helper as h, TensorProto as T

from compiler_ir_evaluation import tensor
from compiler_onnx_import_check import model, tensor as port
from compiler_structured_execution import lower, execute


def reference(version, feeds):
    body = defs.get_schema("Range", version).function_body
    assert [n.op_type for n in body.node] == ["Sub", "Cast", "Cast", "Div", "Ceil", "Relu", "Cast", "Cast", "Loop"]
    assert [n.op_type for n in body.node[-1].attribute[0].g.node] == ["Identity", "Add", "Identity"]
    start, limit, step = feeds
    count = max(int(np.ceil(np.float32(limit - start) / np.float32(step))), 0)
    output = np.empty(count, start.dtype)
    carry = start.copy()
    for i in range(count):
        output[i] = carry
        np.add(carry, step, out=carry)
    return output


def cases():
    for version in (18, 21):
        for dt, seeds in (
            (np.float32, [(0., 0.3, 0.1), (1., -0.7, -0.1), (0., 1., 0.1), (4., 0., 1.)]),
            (np.float64, [(0., 0.3, 0.01), (1.1, -0.8, -0.03)]),
            (np.int64, [(2**46, 2**46+12, 2), (-2**35, -2**35-21, -3)]),
        ):
            ty = h.np_dtype_to_tensor_dtype(np.dtype(dt))
            graph = model([h.make_node("Range", ["start", "stop", "delta"], ["r"]),
                           h.make_node("Sub", ["r", "start"], ["d"]),
                           h.make_node("Shape", ["r"], ["s"])],
                          [port(n, [], ty) for n in ("start", "stop", "delta")],
                          [port("s", [1], T.INT64), port("d", [None], ty), port("r", [None], ty)], version=version)
            code = lower(args, graph.SerializeToString(deterministic=True))
            for seed in seeds:
                feeds = [np.array(x, dtype=dt) for x in seed]
                sequence = reference(version, feeds)
                direct = feeds[0] + np.arange(sequence.size, dtype=dt) * feeds[2]
                trace = [tensor(t) for t in (sequence, sequence - feeds[0], np.array(sequence.shape, np.int64))]
                row = dict(id=f"{version}/{np.dtype(dt).name}/{seed}", direct=tensor(direct), expected=trace, matched=True)
                for mode in ("mandatory", "selected"):
                    p, d = execute(args, code, feeds, mode)
                    row[mode] = dict(code=p.returncode, error=p.stderr.decode()[:200], data=d)
                    row["matched"] &= (d.get("mode") == mode and [s["results"] for s in d["trace"]] == [[v] for v in trace]
                                       and d["outputs"] == trace[::-1] and
                                       [s["opcode"] for s in d["dispatch"]] == ["rounded_recurrence", "sub", "extents"])
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("driver", "opt", "evaluator", "report"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    rows = list(cases())
    Path(args.report).write_text(json.dumps(rows) + "\n")
    bad = [r["id"] for r in rows if not r["matched"]]
    assert len(rows) == 16 and sum(r["direct"] != r["expected"][0] for r in rows) >= 8
    if bad:
        raise AssertionError(f"{len(bad)}/16 rounded recurrence errors, including {bad[:3]}")
