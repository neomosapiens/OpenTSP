"""Content identity and bounded I/O for ordinary external ONNX initializers."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import struct
import sys
import tempfile
import unittest

from onnx import TensorProto as T, helper as h
from compiler_memory_gate import (
    MEMORY_LIMIT_BYTES,
    _snapshot_external_fixtures,
    publish_record,
    run_with_memory_gate,
    verify_gate_records,
)
from compiler_onnx_import_check import model, tensor

gate_records = []


def external(name, location, offset, count, length=None, **kwargs):
    t = T(name=name, data_type=T.FLOAT, dims=[count], data_location=T.EXTERNAL)
    data = dict(location=location, offset=offset, length=count * 4 if length is None else length, **kwargs)
    for key, value in data.items():
        t.external_data.add(key=key, value=str(value))
    return t


def single(t):
    return model([h.make_node("Identity", [t.name], ["y"])], [], [tensor("y", t.dims)], [t], version=18)


def identity(ir):
    return re.search(r'source = "([a-f0-9]{64})"', ir)[1]


def write_file(path, length):
    with path.open("wb") as f:
        f.seek(length - 8)
        f.write(struct.pack("<ff", 3, 7))


def limit_memory():
    # Every child is measured independently of Python and upstream references.
    limit = 512 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


class External(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name, "a")
        self.root.mkdir()
        self.file = self.root / "table.bin"
        self.source = self.root / "source.onnx"

    def run_model(self, graph, *, bad=None, slice_offset=None, slice_length=None, external_descriptors=None):
        self.source.write_bytes(graph.SerializeToString())

        def _check(proc):
            diag = proc.stderr.decode("utf-8", errors="strict")
            self.assertEqual(1 if bad else 0, proc.returncode, diag[:512])
            if bad:
                self.assertEqual(proc.stdout, b"")
                self.assertRegex(diag, bad)
                return
            out_text = proc.stdout.decode("utf-8", errors="strict")
            self.assertIn("tsp_source.storage", out_text)
            self.assertNotIn(str(self.root), out_text)
            self.assertLess(len(proc.stdout), 1024**2)

        ext_fix = None
        if external_descriptors is not None:
            ext_fix = external_descriptors
        elif self.file.exists():
            entry = {"path": self.file}
            if slice_offset is not None and slice_length is not None:
                entry.update(manifest_offset=slice_offset, manifest_length=slice_length)
            ext_fix = [entry]

        p = run_with_memory_gate([args.driver, "--format=onnx", self.source],
                                 limit_bytes=MEMORY_LIMIT_BYTES,
                                 record_list=gate_records,
                                 label=self._testMethodName,
                                 case_id=self._testMethodName,
                                 external_fixtures=ext_fix,
                                 external_root_dir=self.root,
                                 expected_model_arg_index=1,
                                 expected_dir_files=("source.onnx", "table.bin") if self.file.exists() else ("source.onnx",),
                                 validate=_check)
        if bad:
            return
        return p.stdout.decode("utf-8", errors="strict")

    def test_shared_high_slice_and_lazy_tail(self):
        n = 2**29
        write_file(self.file, 4 * n + 4)
        graph = model([h.make_node("Add", ["a", "b"], ["twice"]),
                       h.make_node("Gather", ["payload", "index"], ["picked"]),
                       h.make_node("Add", ["twice", "picked"], ["z"])],
                      [tensor("index", [1], T.INT64)], [tensor("z", [1])],
                      [external("a", "table.bin", 4 * n, 1), external("b", "table.bin", 4 * n, 1),
                       external("payload", "table.bin", 0, n)], version=18)
        text = self.run_model(
            graph,
            external_descriptors=[
                {"path": self.file, "name": "table.bin:payload", "manifest_offset": 0, "manifest_length": 4 * n, "semantic_tag": "high_alias_payload"},
                {"path": self.file, "name": "table.bin:tail", "manifest_offset": 4 * n, "manifest_length": 4, "semantic_tag": "high_alias_tail"},
            ],
        )
        self.assertEqual(text.count('location = "table.bin"'), 2)
        self.assertEqual(text.count("slice = 0 : i64"), 2)
        self.assertIn("offset = 2147483648 : i64", text)
        self.assertIn("length = 2147483648 : i64", text)
        self.assertIn('endian = "little"', text)
        with self.file.open("rb") as file:
            reference = hashlib.sha256()
            for _ in range(2048):
                reference.update(file.read(1024**2))
            self.assertIn(reference.hexdigest(), text)
            self.assertIn(hashlib.sha256(file.read()).hexdigest(), text)
        observations["alias"] = dict(logical_bytes=4 * n + 8, unique_bytes=4 * n + 4,
                                     source=identity(text), ir_bytes=len(text))

    def test_relocation_ranges_and_contents(self):
        write_file(self.file, 20)
        graph = single(external("w", "table.bin", 12, 2))
        orig_snap = _snapshot_external_fixtures(
            [{"path": self.file, "manifest_offset": 12, "manifest_length": 8}],
            root_dir=self.root,
        )[0]
        orig_ref = {
            "whole_sha256": orig_snap["whole_sha256"],
            "manifest_span_sha256": orig_snap["manifest_span_sha256"],
        }

        def _reloc_desc(ordinal, tag):
            return [{
                "path": self.file,
                "manifest_offset": 12,
                "manifest_length": 8,
                "source_ordinal": ordinal,
                "semantic_tag": tag,
                "original_snapshot": dict(orig_ref),
            }]

        before = self.run_model(graph, external_descriptors=_reloc_desc(0, "before_rename"))
        self.root = self.root.rename(self.root.parent / "b")
        self.file = self.root / self.file.name
        self.source = self.root / self.source.name
        self.assertEqual(before, self.run_model(graph, external_descriptors=_reloc_desc(1, "after_rename")))
        with self.file.open("r+b") as file:
            file.write(b"outside")
        self.assertEqual(before, self.run_model(graph, external_descriptors=_reloc_desc(2, "mutate_outside_slice")))
        with self.file.open("r+b") as file:
            file.seek(19)
            file.write(b"\x7f")
        self.assertNotEqual(identity(before), identity(self.run_model(graph, external_descriptors=_reloc_desc(3, "mutate_interior_byte"))))
        with self.file.open("r+b") as file:
            file.truncate(19)
        self.run_model(graph, bad="truncated external", external_descriptors=_reloc_desc(4, "truncated_slice"))

    def test_span_validation_and_checksum(self):
        write_file(self.file, 8)
        cases = [
            (0, "offset_-1", "-1", 1, 4, "external offset", "invalid_offset_syntax_or_negative"),
            (1, "offset_3x", "3x", 1, 4, "external offset", "invalid_offset_syntax_or_negative"),
            (2, "span_overflow_i63", 2**63 - 2, 1, 4, "external span", "invalid_span_overflow_i64"),
            (3, "size_overflow_2e62", 0, 2**62, 0, "external size", "invalid_size_overflow"),
            (4, "length_7_odd", 0, 2, 7, "external length", "invalid_length_mismatch"),
            (5, "length_8_mismatch", 0, 1, 8, "external length", "invalid_length_mismatch"),
        ]
        for ordinal, tag, offset, n, length, reason, status in cases:
            with self.subTest(offset=offset, n=n):
                desc = [{
                    "path": self.file,
                    "source_ordinal": ordinal,
                    "semantic_tag": tag,
                    "manifest_offset": offset,
                    "manifest_length": length,
                    "descriptor_status": status,
                    "descriptor_raw": {"offset": str(offset), "count": str(n), "length": str(length)},
                }]
                self.run_model(single(external("w", "table.bin", offset, n, length)), bad=reason, external_descriptors=desc)
        t = external("w", "table.bin", 4, 1)
        t.external_data.add(key="offset", value="0")
        dup_desc = [{
            "path": self.file,
            "source_ordinal": 6,
            "semantic_tag": "duplicate_offset_key",
            "manifest_offset": 4,
            "manifest_length": 4,
            "descriptor_status": "duplicate_external_key",
            "descriptor_raw": {"entries": [[kv.key, kv.value] for kv in t.external_data]},
        }]
        self.run_model(single(t), bad="duplicate external", external_descriptors=dup_desc)
        digest = hashlib.sha1(self.file.read_bytes()).hexdigest()
        self.run_model(
            single(external("w", "table.bin", 4, 1, checksum=digest)),
            external_descriptors=[{
                "path": self.file,
                "source_ordinal": 7,
                "semantic_tag": "valid_sha1_checksum",
                "manifest_offset": 4,
                "manifest_length": 4,
                "descriptor_status": "valid",
                "descriptor_raw": {"offset": "4", "count": "1", "length": "4", "checksum": digest},
            }],
        )
        self.run_model(
            single(external("w", "table.bin", 4, 1, checksum="0" * 40)),
            bad="checksum",
            external_descriptors=[{
                "path": self.file,
                "source_ordinal": 8,
                "semantic_tag": "bad_sha1_checksum",
                "manifest_offset": 4,
                "manifest_length": 4,
                "descriptor_status": "invalid_checksum_mismatch",
                "descriptor_raw": {"offset": "4", "count": "1", "length": "4", "checksum": "0" * 40},
            }],
        )

    def test_external_graph_attribute_and_override(self):
        write_file(self.file, 12)
        body = h.make_node("Constant", [], ["y"], value=external("inside", "table.bin", 4, 2))
        g = model([body, h.make_node("Add", ["y", "w"], ["sum"])],
                  [tensor("w", [2])], [tensor("sum", [2])], [external("w", "table.bin", 4, 2)])
        text = self.run_model(
            g,
            external_descriptors=[{
                "path": self.file,
                "manifest_offset": 4,
                "manifest_length": 8,
                "semantic_tag": "graph_attr_override",
            }],
        )
        self.assertEqual(text.count('location = "table.bin"'), 1)
        self.assertEqual(text.count("slice = 0 : i64"), 2)
        self.assertIn("tsp_source.initializers", text)

    def test_packed_non_byte_width(self):
        self.file.write_bytes(b"\x12\x03")
        t = external("w", "table.bin", 0, 3, 2)
        t.data_type = T.INT4
        g = model([h.make_node("Identity", ["w"], ["y"])], [], [tensor("y", [3], T.INT4)], [t])
        self.assertIn("length = 2 : i64", self.run_model(
            g,
            external_descriptors=[{
                "path": self.file,
                "manifest_offset": 0,
                "manifest_length": 2,
                "semantic_tag": "packed_int4_len3",
            }],
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    observations = {}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(External)
    observations["expected"] = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    gate_summary = verify_gate_records(gate_records, expected_count=17) if result.wasSuccessful() else None
    observations.update(ran=result.testsRun, failures=[case.id() for case, _ in result.failures + result.errors],
                        peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                        memory_gate=gate_records,
                        memory_gate_published=[publish_record(r) for r in gate_records],
                        memory_gate_summary=gate_summary)
    args.report.write_text(json.dumps(observations, indent=2) + "\n")
    sys.exit(not result.wasSuccessful())
