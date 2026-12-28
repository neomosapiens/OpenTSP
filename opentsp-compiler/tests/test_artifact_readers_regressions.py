"""Focused regression tests for checkpoint index and campaign reader correctness on generated fixtures only.

No real model checkpoints or protected archives are accessed.
"""
from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import warnings
import zipfile

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_model_spec import GPT, LLAMA, _tensors  # noqa: E402


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()


def _inject_dup_safetensors_key(path: Path, dup_key: str) -> None:
    """Rewrite a safetensors header so dup_key appears twice physically."""
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header_text = raw[8 : 8 + hlen].decode("utf-8")
    body = raw[8 + hlen :]
    header_obj = json.loads(header_text)
    entry_json = json.dumps(header_obj[dup_key], separators=(",", ":"))
    dup_pair = f"{json.dumps(dup_key)}:{entry_json},"
    new_header = ("{" + dup_pair + header_text[1:]).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(new_header)) + new_header + body)


def _rewrite_zip_reordered(path: Path) -> None:
    data = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data), "r") as src:
        names = list(reversed(src.namelist()))
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as dst:
            for name in names:
                dst.writestr(name, src.read(name))


def _rewrite_zip_with_extra(path: Path, member_name: str, payload: bytes, *, prepend: bool) -> None:
    data = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data), "r") as src:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as dst:
                if prepend:
                    dst.writestr(member_name, payload)
                for info in src.infolist():
                    dst.writestr(info.filename, src.read(info))
                if not prepend:
                    dst.writestr(member_name, payload)


class CheckpointIndexTests(unittest.TestCase):
    def _load(self, config: dict, files: dict, index_text: str | None = None, *, mutate_file=None):
        from safetensors.numpy import save_file
        from opentsp_models.spec import from_hf
        from opentsp_models.weights import residents

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "config.json").write_text(json.dumps(config))
            for fname, tensors in files.items():
                save_file(tensors, root / fname)
            if mutate_file is not None:
                mutate_file(root)
            if index_text is not None:
                (root / "model.safetensors.index.json").write_text(index_text)
            return residents(str(root), from_hf(str(root)), 8)[0]

    def test_two_shard_gpt2_and_llama_shard_map_joins(self):
        for kind, cfg in (("gpt2", GPT), ("llama", LLAMA)):
            tensors = _tensors(kind)
            names = sorted(tensors)
            a, b = "a.safetensors", "b.safetensors"
            files = {
                a: {k: tensors[k] for k in names[:9]},
                b: {k: tensors[k] for k in names[9:]},
            }
            index = {k: f for f, d in files.items() for k in d}
            with self.subTest(kind=kind, case="valid"):
                baseline = self._load(cfg, files, json.dumps({"weight_map": index}))
                base_bytes = {k: v.tobytes() for k, v in baseline.items()}
            with self.subTest(kind=kind, case="valid_reordered_index"):
                reordered = dict(reversed(list(index.items())))
                again = self._load(cfg, files, json.dumps({"weight_map": reordered}))
                self.assertEqual({k: v.tobytes() for k, v in again.items()}, base_bytes)
            with self.subTest(kind=kind, case="one_wrong"):
                with self.assertRaisesRegex(ValueError, "wrong shards"):
                    self._load(cfg, files, json.dumps({"weight_map": {**index, names[0]: b}}))
            with self.subTest(kind=kind, case="all_wrong"):
                swapped = {k: (b if s == a else a) for k, s in index.items()}
                with self.assertRaisesRegex(ValueError, "wrong shards"):
                    self._load(cfg, files, json.dumps({"weight_map": swapped}))
            with self.subTest(kind=kind, case="missing_key"):
                missing = {k: s for k, s in index.items() if k != names[0]}
                with self.assertRaisesRegex(ValueError, "different tensors"):
                    self._load(cfg, files, json.dumps({"weight_map": missing}))
            with self.subTest(kind=kind, case="extra_key"):
                with self.assertRaisesRegex(ValueError, "different tensors"):
                    self._load(cfg, files, json.dumps({"weight_map": {**index, "unused.proj.weight": a}}))
            with self.subTest(kind=kind, case="dup_physical_header_entry"):
                with self.assertRaisesRegex(ValueError, "duplicate key"):
                    self._load(
                        cfg,
                        files,
                        json.dumps({"weight_map": index}),
                        mutate_file=lambda root, k=names[0]: _inject_dup_safetensors_key(root / a, k),
                    )
            with self.subTest(kind=kind, case="dup_index_json_key"):
                raw_index = '{"weight_map":{"' + names[0] + '":"' + a + '",' + json.dumps(index)[1:] + "}"
                with self.assertRaisesRegex(ValueError, "duplicate key"):
                    self._load(cfg, files, raw_index)
            with self.subTest(kind=kind, case="path_traversal_shard"):
                with self.assertRaisesRegex(ValueError, "outside the checkpoint"):
                    self._load(cfg, files, json.dumps({"weight_map": {**index, names[0]: "../a.safetensors"}}))

    def test_gpt2_duplicate_stripped_index_keys_refused(self):
        tensors = _tensors("gpt2")
        prefixed = {"transformer." + k: v for k, v in tensors.items()}
        index = {k: "model.safetensors" for k in prefixed}
        index["wte.weight"] = "model.safetensors"
        with self.assertRaisesRegex(ValueError, "more than once"):
            self._load(GPT, {"model.safetensors": prefixed}, json.dumps({"weight_map": index}))

    def test_cpu_header_and_raw_index_validation_without_torch(self):
        """Pure-CPU safetensors 0.8.0 checks covering bounds, symlinks, raw prefix mismatch, bf16/empty/scalar/neg."""
        import os
        import ml_dtypes
        from safetensors import safe_open
        from safetensors.numpy import save_file
        from opentsp_models.weights import (
            _check_safetensors_unique_keys,
            _validate_checkpoint_index_and_headers,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ckpt"
            root.mkdir()
            outside = Path(td) / "outside.safetensors"
            save_file({"w": np.zeros((2, 2), np.float32)}, outside)

            # 1. Bounded header length rejects gigantic header before reading.
            huge = root / "huge.safetensors"
            huge.write_bytes(struct.pack("<Q", 2**60) + b"{}")
            with self.assertRaisesRegex(ValueError, "invalid header length"):
                _check_safetensors_unique_keys(str(huge))

            # 2. Symlink escaping checkpoint root is refused even though basename is simple.
            esc = root / "esc.safetensors"
            os.symlink(outside, esc)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "esc.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "escapes the checkpoint"):
                _validate_checkpoint_index_and_headers(str(root), prefix="")
            esc.unlink()

            # 3. Bare index key vs transformer.-prefixed header key (and vice versa) must fail raw equality.
            a, b = "a.safetensors", "b.safetensors"
            save_file({"transformer.h.0.ln_1.weight": np.ones((4,), np.float32)}, root / a)
            save_file({"h.0.ln_1.bias": np.zeros((4,), np.float32)}, root / b)
            # Valid exact raw map passes (even reordered).
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"h.0.ln_1.bias": b, "transformer.h.0.ln_1.weight": a}
            }))
            files, raw_map = _validate_checkpoint_index_and_headers(str(root), prefix="transformer.")
            self.assertEqual(len(files), 2)
            self.assertEqual(raw_map, {"transformer.h.0.ln_1.weight": a, "h.0.ln_1.bias": b})
            # Bare index key for prefixed header must fail.
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"h.0.ln_1.weight": a, "h.0.ln_1.bias": b}
            }))
            with self.assertRaisesRegex(ValueError, "different tensors"):
                _validate_checkpoint_index_and_headers(str(root), prefix="transformer.")
            # Prefixed index key for bare header must fail.
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"transformer.h.0.ln_1.weight": a, "transformer.h.0.ln_1.bias": b}
            }))
            with self.assertRaisesRegex(ValueError, "different tensors"):
                _validate_checkpoint_index_and_headers(str(root), prefix="transformer.")
            # Swapped shard map must fail.
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"transformer.h.0.ln_1.weight": b, "h.0.ln_1.bias": a}
            }))
            with self.assertRaisesRegex(ValueError, "wrong shards"):
                _validate_checkpoint_index_and_headers(str(root), prefix="transformer.")

            # 4. Duplicate physical header entry refused on CPU.
            dup = root / "dup.safetensors"
            save_file({"x": np.zeros((2,), np.float32), "y": np.ones((2,), np.float32)}, dup)
            _inject_dup_safetensors_key(dup, "x")
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                _check_safetensors_unique_keys(str(dup))

            # 5. Negative shape refused both by header check and safetensors 0.8.0.
            neg = root / "neg.safetensors"
            nhdr = json.dumps({"x": {"dtype": "F32", "shape": [-1, 2], "data_offsets": [0, 0]}}).encode()
            neg.write_bytes(struct.pack("<Q", len(nhdr)) + nhdr)
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                _check_safetensors_unique_keys(str(neg))

            # 6. Legal bf16, zero-extent, and scalar tensors pass header check and safe_open("np").
            edge = root / "edge.safetensors"
            save_file({
                "bf16": np.array([1.0, -2.0], dtype=ml_dtypes.bfloat16),
                "empty": np.zeros((0, 2), np.float32),
                "scalar": np.array(3.0, np.float32),
            }, edge)
            hdr = _check_safetensors_unique_keys(str(edge))
            self.assertEqual(set(hdr), {"bf16", "empty", "scalar"})
            with safe_open(str(edge), framework="np") as handle:
                self.assertEqual(handle.get_slice("bf16").get_dtype(), "BF16")
                self.assertEqual(handle.get_tensor("empty").shape, (0, 2))
                self.assertEqual(handle.get_tensor("scalar").shape, ())


class CampaignReaderTests(unittest.TestCase):
    def test_reader_hardening_controls(self):
        """Immutable pins, trailing NPY payload, duplicate JSON keys, strict non-bool numbers, PP15 placement."""
        import gzip
        import opentsp_adapters.campaign_verify as cv
        from tspc.model_binding import execution_identity

        # 1. FROZEN_REFERENCE_SHA256 must be immutable.
        with self.assertRaises(TypeError):
            cv.FROZEN_REFERENCE_SHA256["quality.json"] = "0" * 64

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 2. Trailing second serialized NPY payload inside a single .npy member must be refused.
            concat = td_path / "concat.npz"
            p1 = _npy_bytes(np.zeros((2, 2), np.int32))
            p2 = _npy_bytes(np.full((2, 2), 7, np.int32))
            with zipfile.ZipFile(concat, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("arr.npy", p1 + p2)
            with self.assertRaisesRegex(AssertionError, "trailing bytes"):
                cv._load_npz_strict(concat, label="concat")

            # 3. Duplicate JSON keys rejected in both plain and compressed readers.
            dup_j = td_path / "dup.json"
            dup_j.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "duplicate JSON key"):
                cv._read_json(dup_j)
            dup_gz = td_path / "dup.json.gz"
            dup_gz.write_bytes(gzip.compress(b'{"a": 1, "a": 2}', mtime=0))
            with self.assertRaisesRegex(AssertionError, "duplicate JSON key"):
                cv._load_compressed_json(dup_gz)

            # 4. Raw-prefix strict non-bool recorded error check.
            states = {"l0_rec": ((1, 2), np.dtype(np.float32))}
            actual = {"l0_rec": np.zeros((1, 2), np.float32), "sampled_token_ids": np.array([0], np.int32)}
            wanted = {"l0_rec": np.zeros((1, 2), np.float32)}
            entry = {"states": {"l0_rec": {"max_abs_error": False, "relative_l2_error": 0.0}}, "reserved_ranges": {}}
            with self.assertRaisesRegex(AssertionError, "finite real number"):
                cv._verify_raw_prefix(
                    actual, wanted, np.array([1.0, 0.0], np.float32), 0, entry, (states, {}),
                    {"max_abs_error_max": {"rec": 0.01}, "relative_l2_error_max": 0.01}, 0.05,
                    logits=False, name="bool-probe",
                )

            # 5. Synthetic campaign: raw_prefixes_recomputed == 0, bools refused, PP15 dup phys_chips refused.
            r, b = cv.build_synthetic_campaign(td_path / "synth", src_root=ROOT, tests_root=TESTS)
            summary = cv.verify_campaign_directory(r, b, src_root=ROOT, tests_root=TESTS)
            self.assertEqual(summary["verification_mode"], "receipt_verified_without_raw_npz")
            self.assertEqual(summary["counts_from"], "receipt_claims")
            self.assertEqual(summary["raw_prefixes_recomputed"], 0)
            self.assertEqual(summary["prefixes"], 52)
            self.assertFalse(summary["frozen_reference"])

            for label, fname, mutate_fn, msg in (
                (
                    "bool_physical_chip", "native.json",
                    lambda d: d["prefixes"][0]["chips"][0].__setitem__("physical_chip", False),
                    "exact int",
                ),
                (
                    "bool_state_max_abs", "native.json",
                    lambda d: d["prefixes"][0]["states"]["l0_rec"].__setitem__("max_abs_error", False),
                    "finite real number",
                ),
                (
                    "bool_state_rel_l2", "native.json",
                    lambda d: d["prefixes"][0]["states"]["l0_rec"].__setitem__("relative_l2_error", False),
                    "finite real number",
                ),
                (
                    "bool_logit_err", "diagnostic.json",
                    lambda d: d["prefixes"][0]["logits"].__setitem__("max_abs_error", False),
                    "finite real number",
                ),
                (
                    "bool_alt_work", "alt.json",
                    lambda d: d["steps"][0].__setitem__("work", [True] * 15),
                    "PP15 step mismatch",
                ),
            ):
                p = r / fname
                saved = p.read_bytes()
                doc = json.loads(saved)
                mutate_fn(doc)
                p.write_text(json.dumps(doc))
                with self.subTest(label), self.assertRaisesRegex(AssertionError, msg):
                    cv.verify_campaign_directory(r, b, src_root=ROOT, tests_root=TESTS)
                p.write_bytes(saved)

            # PP15 duplicate phys_chips with rehashed digests must be refused.
            cp = r / "control.json"
            c_saved = cp.read_bytes()
            c_doc = json.loads(c_saved)
            c_doc["stages"][0]["phys_chips"] = [0] * 15
            cp.write_text(json.dumps(c_doc))
            ch = _sha256_file(cp)
            eh = execution_identity(c_doc)
            cv._mutate_json_file(r / "alt.json", lambda x: x.update(deployment_sha256=ch))
            cv._mutate_json_file(r / "control.binding.json", lambda x: x.update(execution_sha256=eh))
            cv._mutate_json_file(r / "rebuild.json", lambda x: x["control"].update(primary=ch))
            with self.assertRaisesRegex(AssertionError, "PP15 control placement"):
                cv.verify_campaign_directory(r, b, src_root=ROOT, tests_root=TESTS)
    def test_frozen_state_policy_pin_matches_tracked_evidence_indices(self):
        import opentsp_adapters.campaign_verify as cv

        expected_sha = "1c57c293e8d77ad906c62f85a747fc6b3241cc1e2da13a30580d92d5aa59f4a7"
        expected_bytes = 1432
        self.assertEqual(cv.FROZEN_STATE_POLICY_NAME, "2026-12-qwen35-state-fidelity-policy.json")
        self.assertEqual(cv.FROZEN_STATE_POLICY_BYTES, expected_bytes)
        self.assertEqual(cv.FROZEN_STATE_POLICY_SHA256, expected_sha)
        self.assertEqual(cv.FROZEN_REFERENCE_SHA256[cv.FROZEN_STATE_POLICY_NAME], expected_sha)
        self.assertEqual(
            set(cv.FROZEN_REFERENCE_SHA256),
            {"quality.json", "quantized.npz", cv.FROZEN_STATE_POLICY_NAME},
        )
        raw_paths = os.environ.get("OPENTSP_POLICY_INDEX_PATHS", "").strip()
        if not raw_paths:
            raise AssertionError(
                "external policy index files are not configured: set OPENTSP_POLICY_INDEX_PATHS "
                "to the two archived index.json paths separated by os.pathsep"
            )
        index_paths = [Path(entry) for entry in raw_paths.split(os.pathsep) if entry.strip()]
        if len(index_paths) != 2 or len({p.resolve() for p in index_paths}) != 2:
            raise AssertionError(
                f"OPENTSP_POLICY_INDEX_PATHS must list exactly two distinct index.json files, got {len(index_paths)}"
            )
        for index_path in index_paths:
            if not index_path.is_file():
                raise AssertionError(f"configured policy index file does not exist: {index_path}")
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            entry = idx["files"][cv.FROZEN_STATE_POLICY_NAME]
            self.assertEqual(entry["bytes"], expected_bytes)
            self.assertEqual(entry["sha256"], expected_sha)

    def test_independent_third_pin_rejects_relaxed_state_policy(self):
        import opentsp_adapters.campaign_verify as cv

        with tempfile.TemporaryDirectory() as td:
            receipts, base, ckpt = cv.build_raw_campaign_fixture(Path(td), src_root=ROOT, tests_root=TESTS)
            ref = base / "reference-v3-reporting-2a3472d"
            limits_path = base / cv.FROZEN_STATE_POLICY_NAME
            native_path = receipts / "native.json"
            diag_path = receipts / "diagnostic.json"

            # Independently supply all three expected digests from the immutable requirement prior to checks.
            orig_policy_bytes = limits_path.read_bytes()
            orig_policy_obj = json.loads(orig_policy_bytes)
            independent_policy_sha = sha256(orig_policy_bytes).hexdigest()
            # Sanity: fixture policy must have the expected strict maxima before tampering.
            self.assertEqual(orig_policy_obj["max_abs_error_max"]["rec"], 0.003)
            self.assertEqual(orig_policy_obj["relative_l2_error_max"], 0.005)
            three_pins = {
                "quality.json": _sha256_file(ref / "quality.json"),
                "quantized.npz": _sha256_file(ref / "quantized.npz"),
                cv.FROZEN_STATE_POLICY_NAME: independent_policy_sha,
            }
            two_pins = {
                "quality.json": three_pins["quality.json"],
                "quantized.npz": three_pins["quantized.npz"],
            }

            summary = cv.verify_campaign_directory(
                receipts, base, src_root=ROOT, tests_root=TESTS,
                require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=three_pins,
            )
            self.assertTrue(summary["passed"])
            self.assertFalse(summary["frozen_reference"])
            self.assertEqual(summary["raw_prefixes_recomputed"], 104)

            # Old two-pin shape must be rejected.
            with self.assertRaisesRegex(AssertionError, "incomplete reference digests"):
                cv.verify_campaign_directory(
                    receipts, base, src_root=ROOT, tests_root=TESTS,
                    require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=two_pins,
                )

            # Default production pins must refuse the generated fixture.
            with self.assertRaisesRegex(AssertionError, "not the frozen reference"):
                cv.verify_campaign_directory(
                    receipts, base, src_root=ROOT, tests_root=TESTS,
                    require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=None,
                )

            # Tamper raw l0_rec to 0.5 (error 0.25, rel L2 1.0), relax policy maxima, and update BOTH reports.
            native = json.loads(native_path.read_text())
            diag = json.loads(diag_path.read_text())
            fst = native["prefixes"][0]
            obs_path = receipts / "raw" / "native" / f"actual-{fst['phase']}-{fst['prompt']}-{fst['reference_step']}.npz"
            ref_state_path = ref / "states" / obs_path.name[7:]
            with np.load(obs_path, allow_pickle=False) as z:
                obs_arrs = {k: z[k].copy() for k in z.files}
            with np.load(ref_state_path, allow_pickle=False) as z:
                want_arrs = {k: z[k].copy() for k in z.files}
            obs_arrs["l0_rec"] = np.full_like(obs_arrs["l0_rec"], 0.5)
            np.savez_compressed(obs_path, **obs_arrs)
            fst["states"]["l0_rec"] = cv._state_error(obs_arrs["l0_rec"], want_arrs["l0_rec"])
            fst["actual_sha256"] = _sha256_file(obs_path)
            native_path.write_text(json.dumps(native))

            # Fails under original policy.
            with self.assertRaisesRegex(AssertionError, "exceeds bound"):
                cv.verify_campaign_directory(
                    receipts, base, src_root=ROOT, tests_root=TESTS,
                    require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=three_pins,
                )

            # Relax policy and update both reports' state_policy_sha256 while keeping independent three_pins.
            relaxed = dict(orig_policy_obj)
            relaxed["max_abs_error_max"] = {**orig_policy_obj["max_abs_error_max"], "rec": 1.0}
            relaxed["relative_l2_error_max"] = 2.0
            limits_path.write_text(json.dumps(relaxed))
            new_lsha = _sha256_file(limits_path)
            native["state_policy_sha256"] = new_lsha
            diag["state_policy_sha256"] = new_lsha
            native_path.write_text(json.dumps(native))
            diag_path.write_text(json.dumps(diag))

            with self.assertRaisesRegex(AssertionError, "state fidelity policy"):
                cv.verify_campaign_directory(
                    receipts, base, src_root=ROOT, tests_root=TESTS,
                    require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=three_pins,
                )

    def test_npz_member_census_and_reordered_controls(self):
        import opentsp_adapters.campaign_verify as cv

        with tempfile.TemporaryDirectory() as td:
            receipts, base, ckpt = cv.build_raw_campaign_fixture(Path(td), src_root=ROOT, tests_root=TESTS)
            ref = base / "reference-v3-reporting-2a3472d"
            limits_path = base / cv.FROZEN_STATE_POLICY_NAME
            qpath = ref / "quality.json"
            qnpz = ref / "quantized.npz"
            native_path = receipts / "native.json"
            diag_path = receipts / "diagnostic.json"
            public_path = receipts / "public.json"
            alt_path = receipts / "alt.json"
            faults_path = receipts / "faults.json"
            native = json.loads(native_path.read_text())
            fst = native["prefixes"][0]
            obs_path = receipts / "raw" / "native" / f"actual-{fst['phase']}-{fst['prompt']}-{fst['reference_step']}.npz"
            ref_state_path = ref / "states" / obs_path.name[7:]

            tracked = [obs_path, ref_state_path, qnpz, qpath, native_path, diag_path, public_path, alt_path, faults_path]
            saved = {p: p.read_bytes() for p in tracked}
            lsha = _sha256_file(limits_path)

            def restore() -> None:
                for p, blob in saved.items():
                    p.write_bytes(blob)

            def current_pins() -> dict[str, str]:
                return {
                    "quality.json": _sha256_file(qpath),
                    "quantized.npz": _sha256_file(qnpz),
                    cv.FROZEN_STATE_POLICY_NAME: lsha,
                }

            def rebind_obs() -> None:
                doc = json.loads(saved[native_path])
                doc["prefixes"][0]["actual_sha256"] = _sha256_file(obs_path)
                native_path.write_text(json.dumps(doc))

            def rebind_ref_state() -> None:
                qdoc = json.loads(saved[qpath])
                qdoc["state_references"][ref_state_path.name] = _sha256_file(ref_state_path)
                qpath.write_text(json.dumps(qdoc))
                qsha = _sha256_file(qpath)
                for p in (native_path, diag_path, public_path, alt_path):
                    obj = json.loads(saved[p])
                    obj["reference_report_sha256"] = qsha
                    p.write_text(json.dumps(obj))

            def rebind_qnpz() -> None:
                qnsha = _sha256_file(qnpz)
                qdoc = json.loads(saved[qpath])
                qdoc["references"]["quantized.npz"] = qnsha
                qpath.write_text(json.dumps(qdoc))
                qsha = _sha256_file(qpath)
                for p in (native_path, diag_path, public_path, alt_path):
                    obj = json.loads(saved[p])
                    obj["reference_report_sha256"] = qsha
                    p.write_text(json.dumps(obj))
                fobj = json.loads(saved[faults_path])
                fobj["reference"] = qnsha
                faults_path.write_text(json.dumps(fobj))

            def verify() -> dict:
                return cv.verify_campaign_directory(
                    receipts, base, src_root=ROOT, tests_root=TESTS,
                    require_raw_observations=True, checkpoint_dir=ckpt, reference_sha256=current_pins(),
                )

            with np.load(obs_path, allow_pickle=False) as z:
                bad_obs = _npy_bytes(np.full_like(z["l0_rec"], 7.0))
            with np.load(ref_state_path, allow_pickle=False) as z:
                bad_ref = _npy_bytes(np.full_like(z["l0_rec"], 7.0))
            with np.load(qnpz, allow_pickle=False) as z:
                bad_q = _npy_bytes(np.full_like(z["logits_0"], 9.0))

            # Valid reordered controls must pass.
            with self.subTest("obs_reordered_valid"):
                _rewrite_zip_reordered(obs_path)
                rebind_obs()
                self.assertEqual(verify()["raw_prefixes_recomputed"], 104)
                restore()
            with self.subTest("ref_state_reordered_valid"):
                _rewrite_zip_reordered(ref_state_path)
                rebind_ref_state()
                self.assertEqual(verify()["raw_prefixes_recomputed"], 104)
                restore()
            with self.subTest("ref_qnpz_reordered_valid"):
                _rewrite_zip_reordered(qnpz)
                rebind_qnpz()
                self.assertEqual(verify()["raw_prefixes_recomputed"], 104)
                restore()

            # Duplicate physical member (.npy twice) and duplicate logical name (l0_rec.npy + l0_rec, both orders).
            for label, target_path, member, payload, prepend, rebind, msg in (
                ("obs_dup_physical_prepend", obs_path, "l0_rec.npy", bad_obs, True, rebind_obs, "duplicate physical"),
                ("obs_dup_physical_append", obs_path, "l0_rec.npy", bad_obs, False, rebind_obs, "duplicate physical"),
                ("obs_dup_logical_prepend", obs_path, "l0_rec", bad_obs, True, rebind_obs, "invalid member name"),
                ("obs_dup_logical_append", obs_path, "l0_rec", bad_obs, False, rebind_obs, "invalid member name"),
                ("ref_state_dup_physical_prepend", ref_state_path, "l0_rec.npy", bad_ref, True, rebind_ref_state, "duplicate physical"),
                ("ref_state_dup_logical_prepend", ref_state_path, "l0_rec", bad_ref, True, rebind_ref_state, "invalid member name"),
                ("ref_qnpz_dup_physical_prepend", qnpz, "logits_0.npy", bad_q, True, rebind_qnpz, "duplicate physical"),
                ("ref_qnpz_dup_logical_prepend", qnpz, "logits_0", bad_q, True, rebind_qnpz, "invalid member name"),
            ):
                with self.subTest(label):
                    _rewrite_zip_with_extra(target_path, member, payload, prepend=prepend)
                    rebind()
                    with self.assertRaisesRegex(AssertionError, msg):
                        verify()
                    restore()


if __name__ == "__main__":
    unittest.main()
