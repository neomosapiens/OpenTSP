"""Execute computed and external tables with checked, full-width runtime indices."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

from compiler_external_source_check import external, write_file
from compiler_memory_gate import MEMORY_LIMIT_BYTES, _snapshot_external_fixtures, run_with_memory_gate
from compiler_onnx_import_check import model, tensor
from compiler_ir_evaluation import binary, digest, evidence, invoke, tensor as pack


def compare(
    name, bc, feeds, steps, outputs, root=".", issue=None, *,
    cwd=None, external_fixtures=None, external_root_dir=None,
    expected_root_token=None, root_arg_index=None, expected_dir_files=None,
):
    mg = []

    def _check_eval(proc):
        if issue:
            assert proc.returncode == 1, f"{name}: expected rc=1, got {proc.returncode}: {proc.stderr[:200]!r}"
            assert not proc.stdout, f"{name}: expected empty stdout on error, got {len(proc.stdout)}B"
            assert issue.encode() in proc.stderr, f"{name}: missing {issue!r} in {proc.stderr[:240]!r}"

    p = invoke(
        args, bc, feeds, root,
        runner=lambda cmd, input=None: run_with_memory_gate(
            cmd, input=input, cwd=cwd, limit_bytes=MEMORY_LIMIT_BYTES, record_list=mg, label=name, case_id=name,
            external_fixtures=external_fixtures, external_root_dir=external_root_dir,
            expected_root_token=expected_root_token, root_arg_index=root_arg_index,
            expected_dir_files=expected_dir_files, validate=_check_eval
        ),
    )
    row = dict(id=name, **evidence(p, bc, feeds), exit=p.returncode, memory_gate=mg)
    if issue:
        row.update(expected=issue, observed=p.stderr.decode()[:400],
                   matched=p.returncode == 1 and not p.stdout and issue.encode() in p.stderr)
    else:
        expected = dict(outputs=[pack(t) for t in outputs],
                        trace=[(op, [pack(v) for v in values]) for op, values in steps])
        if p.returncode != 0:
            row.update(expected=digest(expected), observed=p.stderr.decode()[:400], matched=False)
        else:
            d = json.loads(p.stdout)
            actual = dict(outputs=d["outputs"], trace=[(t["op"], t["results"]) for t in d["trace"]])
            row.update(expected=digest(expected), observed=digest(actual), matched=expected == actual)
    rows.append(row)


def computed():
    for dims, axis in [((3, 4), 0), ((2, 3, 4), -2), ((2, 3, 4), -1)]:
        data = np.arange(np.prod(dims), dtype=np.float32).reshape(dims)
        bias = np.arange(dims[-1], dtype=np.float32) + np.float32(1.5)
        n = dims[axis]
        for dtype, code in [(np.int64, T.INT64), (np.int32, T.INT32)]:
            for indices in (np.asarray(-1, dtype), np.array([0, -n, -1, 0], dtype),
                            np.array([[1, -1], [1, 0]], dtype), np.empty((1, 0), dtype)):
                key = f"axis-{axis}-{np.dtype(dtype).name}-{indices.ndim}-{indices.size}"
                table = data - bias
                picked = np.take(table, indices, axis=axis)
                source = model([h.make_node("Sub", ["x", "bias"], ["t"]),
                                h.make_node("Gather", ["t", "idx"], ["y"], axis=axis),
                                h.make_node("Add", ["y", "y"], ["d"])],
                               [tensor("x", dims), tensor("bias", bias.shape), tensor("idx", indices.shape, code)],
                               [tensor("d", picked.shape), tensor("t", dims), tensor("y", picked.shape)])
                onnx.checker.check_model(source, full_check=True)
                inputs = dict(x=data, bias=bias, idx=indices)
                expected = [picked + picked, table, picked]
                for ref, v in zip(ReferenceEvaluator(source).run(None, inputs), expected, strict=True):
                    np.testing.assert_array_equal(ref, v, strict=True)
                _, bc = binary(args, source.SerializeToString(deterministic=True))
                steps = [("Sub", [table]), ("Gather", [picked]), ("Add", [picked + picked])]
                compare(key, bc, inputs.values(), steps, expected)
                if dtype == np.int64 and indices.ndim == 0:
                    for bad in [n, -n - 1, 2**32, -(2**63)]:
                        compare(key + f"-bad-{bad}", bc, [data, bias, np.asarray(bad, dtype)], [], [],
                                issue="Gather index outside axis")


def large():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "payload"
        root.mkdir()
        last = 2**29
        blob = root / "w.bin"
        write_file(blob, (last + 1) * 4)
        source = model([h.make_node("Add", ["a", "b"], ["twice"]),
                        h.make_node("Gather", ["payload", "index"], ["picked"]),
                        h.make_node("Add", ["twice", "picked"], ["z"])],
                       [tensor("index", [1], T.INT64)], [tensor("z", [1]), tensor("picked", [1])],
                       [external("a", "w.bin", last * 4, 1), external("b", "w.bin", last * 4, 1),
                        external("payload", "w.bin", 0, last + 1)], version=18)
        path = root / "graph.onnx"
        path.write_bytes(source.SerializeToString(deterministic=True))
        onnx.checker.check_model(str(path))
        ir, bc = binary(args, path)
        if len(bc) > 65536 or len(ir) > 65536:
            raise AssertionError("external value materialized in IR")
        with blob.open("rb") as f:
            f.seek(last * 4)
            tail = np.frombuffer(f.read(4), "<f4")
        assert tail.tolist() == [7.0] and blob.stat().st_size == 2147483652
        root = root.rename(Path(tmp) / "moved")
        orig_snaps = _snapshot_external_fixtures(
            [
                {"path": root / "w.bin", "name": "w.bin:payload", "manifest_offset": 0, "manifest_length": (last + 1) * 4},
                {"path": root / "w.bin", "name": "w.bin:tail", "manifest_offset": last * 4, "manifest_length": 4},
            ],
            root_dir=root,
        )
        ext_fix = [
            {
                "path": root / "w.bin",
                "name": "w.bin:payload",
                "manifest_offset": 0,
                "manifest_length": (last + 1) * 4,
                "original_snapshot": {
                    "whole_sha256": orig_snaps[0]["whole_sha256"],
                    "manifest_span_sha256": orig_snaps[0]["manifest_span_sha256"],
                },
            },
            {
                "path": root / "w.bin",
                "name": "w.bin:tail",
                "manifest_offset": last * 4,
                "manifest_length": 4,
                "original_snapshot": {
                    "whole_sha256": orig_snaps[1]["whole_sha256"],
                    "manifest_span_sha256": orig_snaps[1]["manifest_span_sha256"],
                },
            },
        ]
        feeds = [np.array([last], dtype=np.int64)]
        twice = tail + tail
        steps = [("Add", [twice]), ("Gather", [tail]), ("Add", [twice + tail])]
        compare("last-after-relocation", bc, feeds, steps, [twice + tail, tail], "moved",
                cwd=root.parent, external_fixtures=ext_fix, external_root_dir=root,
                expected_root_token="moved", root_arg_index=1, expected_dir_files=("graph.onnx", "w.bin"))
        rows[-1].update(file_bytes=2147483652, offset=last*4, expected_values=[21, 7], bytecode_bytes=len(bc))
        with (root / "w.bin").open("r+b") as f:
            f.seek(81)
            f.write(b"\x7f")
        compare("changed-before-last", bc, feeds, [], [], "moved", "external content changed",
                cwd=root.parent, external_fixtures=ext_fix, external_root_dir=root,
                expected_root_token="moved", root_arg_index=1, expected_dir_files=("graph.onnx", "w.bin"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--driver", required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    rows = []
    computed()
    large()
    args.report.write_text(json.dumps(rows, indent=2) + "\n")
    failures = [r for r in rows if not r["matched"]]
    if failures or len(rows) != 38 or len({r["id"] for r in rows}) != 38:
        raise AssertionError(f"{len(failures)} incorrect IR-0 index observations out of {len(rows)}: "
                             f"{[(r['id'], r['observed']) for r in failures[:1] + failures[-1:]]}")
