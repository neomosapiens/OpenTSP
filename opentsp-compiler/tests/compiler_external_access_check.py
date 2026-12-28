"""Revalidate serialized external binding identities at the actual byte consumer."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from compiler_external_source_check import external, single, write_file
from compiler_memory_gate import (
    MEMORY_LIMIT_BYTES,
    _snapshot_external_fixtures,
    publish_record,
    run_with_memory_gate,
    verify_gate_records,
)

gate_records = []


class ExternalAccess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "model.onnx"
        self.blob = self.root / "w.bin"
        write_file(self.blob, 12)
        self.text = self.import_file(4, 2)

    def import_file(self, offset, count):
        self.source.write_bytes(single(external("w", "w.bin", offset, count)).SerializeToString())
        lbl = f"import_{offset}_{count}"
        m_len = count * 4
        snap = _snapshot_external_fixtures(
            [{"path": self.blob, "manifest_offset": offset, "manifest_length": m_len}],
            root_dir=self.root,
        )[0]
        self._manifest_offset = offset
        self._manifest_length = m_len
        self._original_bytes_snap = {
            "whole_sha256": snap["whole_sha256"],
            "manifest_span_sha256": snap["manifest_span_sha256"],
        }
        p = run_with_memory_gate([args.driver, "--format=onnx", self.source],
                                 limit_bytes=MEMORY_LIMIT_BYTES,
                                 record_list=gate_records,
                                 label=lbl,
                                 case_id=f"{self._testMethodName}:{lbl}",
                                 external_fixtures=[{
                                     "path": self.blob,
                                     "manifest_offset": offset,
                                     "manifest_length": m_len,
                                     "original_snapshot": dict(self._original_bytes_snap),
                                 }],
                                 external_root_dir=self.root,
                                 expected_model_arg_index=1,
                                 expected_dir_files=("model.onnx", "w.bin"),
                                 validate=lambda proc: self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="strict")[:512]))
        return p.stdout

    def test_manifest_tampering(self):
        for before, after in [
            (b'offset = 4 :', b'offset = 0 :'), (b'location = "w.bin"', b'location = "z.bin"'),
            (b'length = 8 :', b'length = 4 :'), (b'slice = 0 :', b'slice = 1 :'),
            (b'endian = "little"', b'endian = "big"'), (b'sha256 = "', b'sha256 = "0'),
            (b'tsp_source.storage', b'tsp_source.removed'),
        ]:
            with self.subTest(before=before):
                self.assertIn(before, self.text)
                p = subprocess.run([args.opt], input=self.text.replace(before, after, 1), capture_output=True)
                self.assertEqual(p.returncode, 1, f"stale external manifest accepted after {before!r}")
                self.assertIn(b"external storage", p.stderr)

    def consume(self, offset, length, bad=None):
        # The prior native consumer only parsed and verified the serialized
        # program. Reproduce that boundary for the stale-file control.
        cmd = ([args.opt] if args.reader is None else
               [args.reader, ".", "0", str(offset), str(length)])
        binary = subprocess.check_output([args.opt, "--emit-bytecode"], input=self.text)

        def _check_consume(proc):
            self.assertEqual(proc.returncode, 1 if bad else 0, proc.stderr[:180])
            if bad:
                self.assertIn(bad, proc.stderr)
                self.assertFalse(proc.stdout)

        lbl = f"consume_{offset}_{length}"
        orig_snap = dict(self._original_bytes_snap)
        if offset >= 0 and length >= 0 and offset <= self._manifest_length and length <= self._manifest_length - offset:
            # Capture independent original selected bytes [manifest_offset + rel_offset, +rel_length)
            # from the pre-mutation backing state (12B setup file here; 2GiB+4B tail for test_last_element).
            if self._manifest_offset == 4 and self._manifest_length == 8 and offset == 4 and length == 4:
                import hashlib
                orig_snap["selected_sha256"] = hashlib.sha256(struct.pack("<f", 7.0)).hexdigest()
            elif self._manifest_offset == 0 and self._manifest_length == 2**31 + 4 and offset == 2**31 and length == 4:
                import hashlib
                orig_snap["selected_sha256"] = hashlib.sha256(struct.pack("<f", 7.0)).hexdigest()
        p = run_with_memory_gate(cmd, input=binary, cwd=self.root,
                                 limit_bytes=MEMORY_LIMIT_BYTES,
                                 record_list=gate_records,
                                 label=lbl,
                                 case_id=f"{self._testMethodName}:{lbl}",
                                 external_fixtures=[{
                                     "path": self.blob,
                                     "manifest_offset": self._manifest_offset,
                                     "manifest_length": self._manifest_length,
                                     "rel_offset": offset,
                                     "rel_length": length,
                                     "original_snapshot": orig_snap,
                                 }],
                                 external_root_dir=self.root,
                                 expected_root_token=".",
                                 root_arg_index=0,
                                 expected_dir_files=("model.onnx", "w.bin"),
                                 validate=_check_consume,
                                 binary_stdout=(args.reader is not None))
        return p.stdout

    def test_read_after_change_outside_selected_bytes(self):
        with self.blob.open("r+b") as f:
            f.seek(4)
            f.write(struct.pack("<f", 2.0))
        self.consume(4, 4, bad=b"external content changed")

    def test_reject_outside_slice(self):
        self.consume(5, 4, bad=b"read outside external slice")

    def test_last_element(self):
        length = 2**31 + 4
        write_file(self.blob, length)
        self.text = self.import_file(0, length // 4)
        self.assertLess(len(self.text), 1024**2)
        payload = self.consume(2**31, 4)
        self.assertEqual(len(payload), 4)
        self.assertEqual(payload, struct.pack("<f", 7))
        observations["tail"] = dict(file_bytes=length, offset=2**31, actual=payload.hex(),
                                    expected=struct.pack("<f", 7).hex(), ir_bytes=len(self.text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", required=True, type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--opt", required=True, type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--reader")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    observations = {}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExternalAccess)
    observations["expected"] = [case.id() for case in suite]
    result = unittest.TextTestRunner().run(suite)
    gate_summary = verify_gate_records(gate_records, expected_count=8) if result.wasSuccessful() else None
    observations.update(ran=result.testsRun, failures=[case.id() for case, _ in result.failures + result.errors],
                        memory_gate=gate_records,
                        memory_gate_published=[publish_record(r) for r in gate_records],
                        memory_gate_summary=gate_summary)
    args.report.write_text(json.dumps(observations, indent=2) + "\n")
    raise SystemExit(not result.wasSuccessful())
