"""Feasibility of retaining a structured selection and lazily reading its input.
The scanner below is a semantic oracle. It never supplies a deployment result.
"""

import json
import resource
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx.reference import ReferenceEvaluator

from planner import check


@dataclass(frozen=True)
class Select:
    length: int
    k: int
    largest: bool
    outputs: tuple

    @classmethod
    def from_graph(cls, m):
        onnx.checker.check_model(m, full_check=True)
        g = m.graph
        (node,) = g.node
        (x,) = g.input
        (k,) = g.initializer
        check(
            node.op_type == "TopK"
            and not node.domain
            and [(o.domain, o.version) for o in m.opset_import] == [("", 18)]
            and list(node.input) == [x.name, k.name],
            "unsupported source",
        )
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        check(
            attrs.keys() <= {"largest", "sorted", "axis"}
            and attrs.get("axis", -1) in (-1, 1)
            and attrs.get("largest", 1) in (0, 1)
            and attrs.get("sorted", 1) == 1,
            "policy",
        )
        ty = x.type.tensor_type
        rows, n = [d.dim_value for d in ty.shape.dim]
        width = int(nh.to_array(k).item())
        check(
            rows == 1
            and ty.elem_type == T.FLOAT
            and list(k.dims) == [1]
            and k.data_type == T.INT64
            and 0 < width <= n < 2**31,
            "signature",
        )
        ports = tuple(list(node.output).index(o.name) for o in g.output)
        check(len(set(ports)) == len(ports) and ports, "returns")
        return cls(n, width, bool(attrs.get("largest", 1)), ports)

    def execute(self, row):
        check(len(row) == self.length and np.isfinite(row).all(), "finite row")
        # Keep only the previous pair and current best while scanning.
        last = None
        selected = []
        for _ in range(self.k):
            best = None
            for j, x in enumerate(row):
                pair = (-float(x) if self.largest else float(x), j)
                if (last is None or pair > last) and (best is None or pair < best):
                    best = pair
            last = best
            selected.append(last[1])
        ids = np.array(selected, np.int64)[None, :]
        return [(row[ids], ids)[p] for p in self.outputs]


def ranking():
    rows = []
    for n in (16, 32, 64, 128, 256):
        for k in (2, n // 2):
            for largest in (0, 1):
                for ports in (("v",), ("i", "v")):
                    graph = h.make_graph(
                        [h.make_node("TopK", ["x", "k"], ["v", "i"], largest=largest)],
                        "selection",
                        [h.make_tensor_value_info("x", T.FLOAT, [1, n])],
                        [
                            h.make_tensor_value_info(p, T.INT64 if p == "i" else T.FLOAT, [1, k])
                            for p in ports
                        ],
                        [nh.from_array(np.array([k], np.int64), "k")],
                    )
                    m = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)])
                    op = Select.from_graph(m)
                    x = np.random.default_rng(n + k).integers(-4, 5, (1, n)).astype(np.float32)
                    got = op.execute(x[0])
                    ref = ReferenceEvaluator(m).run(None, {"x": x})
                    for a, b in zip(got, ref, strict=True):
                        np.testing.assert_array_equal(a, b, strict=True)
                    rows.append(len(json.dumps(vars(op)).encode()))
    return dict(checked=len(rows), largest_record=max(rows))


def read(path):
    m = onnx.load(path, load_external_data=False)
    meta = m.SerializeToString(deterministic=True)
    check(len(meta) < 4096, "materialized weights")
    digest = sha256(meta)
    ranges = {}
    count = 0
    for t in m.graph.initializer:
        external = {e.key: e.value for e in t.external_data}
        check(t.data_type == T.FLOAT and external["location"] == "table.bin", "external data")
        offset, size = int(external["offset"]), int(external["length"])
        file = path.parent / external["location"]
        check(
            0 <= offset
            and size == 4 * int(np.prod(t.dims))
            and offset + size <= file.stat().st_size,
            "range",
        )
        key = (offset, size)
        if key not in ranges:
            hasher = sha256()
            with file.open("rb") as f:
                f.seek(offset)
                remaining = size
                while remaining:
                    b = f.read(min(remaining, 1 << 20))
                    check(b, "truncated")
                    hasher.update(b)
                    remaining -= len(b)
                    count += len(b)
            ranges[key] = hasher.digest()
        digest.update(ranges[key])
    return digest.hexdigest(), count, len(meta)


def payload():
    # Sparse backing keeps storage needs small. The hash still reads every
    # byte in the referenced ranges, including holes and the high endpoint.
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "a"
        root.mkdir()
        n = 2**29
        blob = root / "table.bin"
        with blob.open("wb") as f:
            f.seek(4 * n - 4)
            f.write(np.array([3, 7], "<f4").tobytes())

        def tensor(name, offset, count):
            t = T(name=name, data_type=T.FLOAT, dims=[count], data_location=T.EXTERNAL)
            for k, v in dict(location=blob.name, offset=offset, length=count * 4).items():
                t.external_data.add(key=k, value=str(v))
            return t

        graph = h.make_graph(
            [
                h.make_node("Add", ["a", "b"], ["twice"]),
                h.make_node("Gather", ["payload", "index"], ["picked"]),
                h.make_node("Add", ["twice", "picked"], ["z"]),
            ],
            "slices",
            [h.make_tensor_value_info("index", T.INT64, [1])],
            [h.make_tensor_value_info("z", T.FLOAT, [1])],
            [tensor("a", 4 * n, 1), tensor("b", 4 * n, 1), tensor("payload", 0, n)],
        )
        path = root / "source.onnx"
        path.write_bytes(
            h.make_model(graph, opset_imports=[h.make_opsetid("", 18)]).SerializeToString()
        )
        onnx.checker.check_model(str(path))
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        original = read(path)
        with blob.open("rb") as f:
            f.seek(4 * n - 4)
            pair = np.frombuffer(f.read(8), "<f4")
            check(pair.tolist() == [3, 7], "high slice")
        moved = root.rename(root.parent / "b")
        path = moved / path.name
        check(read(path) == original, "relocation")
        blob = moved / blob.name
        with blob.open("r+b") as f:
            f.seek(4 * n + 1)
            f.write(b"\x01")
        check(read(path)[0] != original[0], "changed slice")
        with blob.open("r+b") as f:
            f.truncate(4 * n + 3)
        try:
            read(path)
        except ValueError as e:
            check(str(e) == "range", e)
        else:
            raise ValueError("missed truncation")
        return dict(
            identity=original[0],
            unique_bytes_read_per_hash=original[1],
            metadata_bytes=original[2],
            before_peak_kib=before,
            after_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )


if __name__ == "__main__":
    print(json.dumps(dict(ranking=ranking(), payload=payload()), indent=2, sort_keys=True))
