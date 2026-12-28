"""Regression tests for strict dtype, JSON, symlink, and shared-payload validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tspc.quantization import (
    QuantizationSpec,
    dynamic_activation_parameters,
    quantize_activations,
    quantize_weights,
)
from tspc.quantized_checkpoint import (
    QuantizedCheckpoint,
    package_checkpoint,
    package_metadata,
    prepare_checkpoint,
)


class TestQuant32Regressions(unittest.TestCase):
    def test_bool_and_complex_rejected_in_quantization_helpers(self):
        with self.assertRaises(ValueError):
            quantize_activations(np.array([2.0], np.float32), True)
        with self.assertRaises(ValueError):
            quantize_activations(np.array([True, False]), 1.0)
        with self.assertRaises(ValueError):
            quantize_activations(np.array([1.0 + 999.0j], np.complex64), 1.0)
        with self.assertRaises(ValueError):
            quantize_weights(np.array([[True, False]]), QuantizationSpec())
        with self.assertRaises(ValueError):
            quantize_weights(np.array([[1.0 + 999.0j]], np.complex64), QuantizationSpec())
        with self.assertRaises(ValueError):
            dynamic_activation_parameters(np.array([[1.0 + 999.0j]], np.complex64))
        with self.assertRaises(ValueError):
            dynamic_activation_parameters(np.array([[True, False]]))

    def test_prepare_checkpoint_rejects_complex_and_broken_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                prepare_checkpoint(
                    Path(td) / "c1",
                    {"w": np.array([[1.0 + 999.0j]], np.complex64)},
                    {"w": 1.0},
                    QuantizationSpec(),
                    provenance={"src": "gen"},
                )
            dest = Path(td) / "broken"
            dest.symlink_to(Path(td) / "does-not-exist")
            with self.assertRaises(ValueError):
                prepare_checkpoint(
                    dest,
                    {"w": np.ones((2, 4), np.float32)},
                    {"w": 1.0},
                    QuantizationSpec(group_size=2),
                    provenance={"src": "gen"},
                )

    def test_checkpoint_rejects_dup_keys_nan_symlink_and_shared_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ckpt"
            prepare_checkpoint(
                dest,
                {"a": np.ones((2,), np.float32), "b": np.full((2,), 2.0, np.float32)},
                {},
                QuantizationSpec(group_size=2),
                provenance={"src": "gen"},
            )
            mp = dest / "quantization.json"
            orig = mp.read_text()
            m = json.loads(orig)

            # Duplicate JSON key
            old_sha = m["bindings"]["a"]["sha256"]
            mp.write_text(orig.replace(f'"sha256": "{old_sha}"', f'"sha256": "{"0"*64}", "sha256": "{old_sha}"', 1))
            with self.assertRaises(ValueError):
                QuantizedCheckpoint(dest)

            # Non-standard NaN in provenance
            mp.write_text(orig.replace('"src": "gen"', '"src": NaN', 1))
            with self.assertRaises(ValueError):
                QuantizedCheckpoint(dest)

            # Conflicting shared payload file
            m_conf = json.loads(orig)
            m_conf["bindings"]["a"]["file"] = m_conf["bindings"]["b"]["file"]
            mp.write_text(json.dumps(m_conf))
            with self.assertRaises(ValueError):
                QuantizedCheckpoint(dest)

            # In-root symlink payload
            fa = dest / m["bindings"]["a"]["file"]
            fb = dest / m["bindings"]["b"]["file"]
            fa.unlink()
            fa.symlink_to(fb.name)
            m_sym = json.loads(orig)
            m_sym["bindings"]["a"]["sha256"] = m_sym["bindings"]["b"]["sha256"]
            mp.write_text(json.dumps(m_sym))
            with self.assertRaises(ValueError):
                QuantizedCheckpoint(dest)

    def test_package_metadata_rejects_dup_keys_and_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ckpt"
            pkg = Path(td) / "pkg"
            prepare_checkpoint(
                dest,
                {"w": np.ones((2, 4), np.float32)},
                {"w": 1.0},
                QuantizationSpec(group_size=2),
                provenance={"src": "gen"},
            )
            package_checkpoint(QuantizedCheckpoint(dest), pkg, {"cfg.json": b"{}"})
            sp = pkg / "serving-package.json"
            orig = sp.read_text()
            sm = json.loads(orig)
            old = sm["metadata_sha256"]["cfg.json"]

            # Duplicate JSON key
            sp.write_text(orig.replace(f'"cfg.json": "{old}"', f'"cfg.json": "{"0"*64}", "cfg.json": "{old}"', 1))
            with self.assertRaises(ValueError):
                package_metadata(pkg)

            # In-root symlink metadata
            cp = pkg / "cfg.json"
            cp.unlink()
            cp.symlink_to("quantization.json")
            sm["metadata_sha256"]["cfg.json"] = hashlib.sha256((pkg / "quantization.json").read_bytes()).hexdigest()
            sp.write_text(json.dumps(sm))
            with self.assertRaises(ValueError):
                package_metadata(pkg)

    def test_exact_ties_clip_and_f16_negzero_preserved(self):
        vals = np.array([-200.0, -127.5, -126.5, -2.5, -1.5, -0.5, -0.0, +0.0, 0.5, 1.5, 2.5, 126.5, 127.5, 200.0], np.float32)
        q = quantize_activations(vals, 1.0)
        want = np.array([-127, -127, -126, -2, -2, 0, 0, 0, 0, 2, 2, 126, 127, 127], np.int8)
        np.testing.assert_array_equal(q, want)
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "ckpt"
            arr = np.array([-0.0, +0.0, 6.0e-8], np.float32)
            prepare_checkpoint(dest, {"e": arr}, {}, QuantizationSpec(group_size=2), provenance={"src": "gen"}, exception_dtypes={"e": "f16"})
            got = QuantizedCheckpoint(dest).resident("e")
            self.assertEqual([got[i].tobytes().hex() for i in range(3)], ["0080", "0000", "0100"])


if __name__ == "__main__":
    unittest.main()
