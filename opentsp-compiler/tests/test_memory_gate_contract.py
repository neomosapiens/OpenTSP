"""Independent regression test for the dual-acceptance compiler memory gate.

Covers:
  1. Release-only isolation: Release tool runs under RLIMIT_AS = 512 MiB with no companion required.
  2. Dual acceptance on ASan/UBSan: Release companion (RLIMIT_AS = 512 MiB) AND ASan tool
     (wait4 ru_maxrss <= 512 MiB) both execute on identical input/args, recording distinct
     realpaths, SHA-256 digests, instrumentation flags, positive RSS, and hygiene fields.
  3. Boundary control: tight limit below real tool peak RSS fails closed (AssertionError).
  4. Larger-than-512MiB limit rejected (ValueError).
  5. Fail-closed missing companion: empty TSPC_RELEASE_BIN_DIR hard-fails on ASan tool.
  6. Fail-closed wrong companion: instrumented binary in TSPC_RELEASE_BIN_DIR hard-fails.
  7. Divergent negative stderr between real binaries (both rc=1) caught by validate().
  8. Failed instrumentation tool query fails loudly (RuntimeError).
  9. Strict hygiene rejects invalid UTF-8, NUL bytes, unexpected signals, and zero RSS.
 10. ASan LD_PRELOAD ordering: sanitizer runtime is placed first when preloading a shim.
 11. Non-zero exit agreement and independent stderr validation on real tspc-ir-check.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import compiler_memory_gate as gate
from compiler_memory_gate import (
    MEMORY_LIMIT_BYTES,
    MEMORY_LIMIT_KIB,
    build_ld_preload,
    find_asan_runtime,
    is_asan_instrumented,
    resolve_release_companion,
    run_with_memory_gate,
)


RELEASE_DRIVER_ENV = "TSPC_MEMORY_GATE_RELEASE_DRIVER"
SAN_DRIVER_ENV = "TSPC_MEMORY_GATE_SAN_DRIVER"
ARGS: argparse.Namespace | None = None


def _validate_driver_path(raw: str, source: str) -> Path:
    value = raw.strip()
    if not value:
        raise RuntimeError(f"missing memory-gate driver path from {source}")
    path = Path(value)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(
            f"memory-gate driver from {source} is not an executable file: {value}"
        )
    return path


def _resolve_driver_pair() -> tuple[Path, Path]:
    """Resolve paired Release and ASan/UBSan drivers at point of use.

    Direct CLI passes --release-driver and --san-driver (stored in ARGS).
    Unittest discovery reads TSPC_MEMORY_GATE_RELEASE_DRIVER and
    TSPC_MEMORY_GATE_SAN_DRIVER as an explicit pair; missing, non-executable,
    or identical paths fail closed without skipping or fabricating drivers.
    """
    if ARGS is not None:
        rel_raw, rel_src = str(ARGS.release_driver), "--release-driver"
        san_raw, san_src = str(ARGS.san_driver), "--san-driver"
    else:
        rel_raw = os.environ.get(RELEASE_DRIVER_ENV, "")
        san_raw = os.environ.get(SAN_DRIVER_ENV, "")
        rel_src = RELEASE_DRIVER_ENV
        san_src = SAN_DRIVER_ENV
        if not rel_raw.strip() or not san_raw.strip():
            raise RuntimeError(
                "MemoryGateContractTest requires paired Release and ASan/UBSan drivers; "
                f"set both {RELEASE_DRIVER_ENV} and {SAN_DRIVER_ENV} for unittest discovery "
                "or pass --release-driver and --san-driver directly"
            )
    rel_path = _validate_driver_path(rel_raw, rel_src)
    san_path = _validate_driver_path(san_raw, san_src)
    if os.path.realpath(rel_path) == os.path.realpath(san_path):
        raise RuntimeError(
            f"malformed memory-gate driver pair: {rel_src} and {san_src} "
            f"resolve to the same binary ({os.path.realpath(rel_path)})"
        )
    return rel_path, san_path


class MemoryGateContractTest(unittest.TestCase):
    def test_release_only_requires_no_companion_and_measures_wait4(self):
        release_driver, _ = _resolve_driver_pair()
        with tempfile.TemporaryDirectory() as td:
            empty_dir = Path(td)
            records = []
            env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(empty_dir)}
            p = run_with_memory_gate(
                [str(release_driver), "--help"],
                env=env,
                limit_bytes=MEMORY_LIMIT_BYTES,
                record_list=records,
                label="rel_only_help",
                validate=lambda proc: self.assertEqual(proc.returncode, 0),
            )
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", errors="strict")[:300])
            self.assertEqual(len(records), 1)
            r = records[0]
            self.assertEqual(r["mode"], "release")
            self.assertFalse(r["instrumented"])
            self.assertTrue(r["validated"])
            self.assertTrue(r["utf8_ok"])
            self.assertEqual(r["nul_bytes"], 0)
            self.assertEqual(r["rlimit_as_bytes"], MEMORY_LIMIT_BYTES)
            self.assertGreater(r["peak_rss_kib"], 0)
            self.assertLessEqual(r["peak_rss_kib"], MEMORY_LIMIT_KIB)
            self.assertEqual(r["tool_realpath"], os.path.realpath(release_driver))
            self.assertEqual(len(r["tool_sha256"]), 64)

    def test_dual_mode_runs_both_and_records_paired_identities(self):
        release_driver, san_driver = _resolve_driver_pair()
        self.assertTrue(is_asan_instrumented(san_driver))
        self.assertFalse(is_asan_instrumented(release_driver))
        records = []
        env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(Path(release_driver).resolve().parent)}
        p = run_with_memory_gate(
            [str(san_driver), "--help"],
            env=env,
            limit_bytes=MEMORY_LIMIT_BYTES,
            record_list=records,
            label="dual_help",
            validate=lambda proc: self.assertEqual(proc.returncode, 0),
        )
        self.assertEqual(p.returncode, 0)
        self.assertEqual(len(records), 1)
        r = records[0]
        self.assertEqual(r["mode"], "dual_asan_rss_and_release_rlimit_as")
        rel = r["release_companion"]
        san = r["asan_run"]
        self.assertFalse(rel["instrumented"])
        self.assertTrue(san["instrumented"])
        self.assertTrue(rel["validated"])
        self.assertTrue(san["validated"])
        self.assertTrue(rel["utf8_ok"])
        self.assertTrue(san["utf8_ok"])
        self.assertEqual(rel["nul_bytes"], 0)
        self.assertEqual(san["nul_bytes"], 0)
        self.assertNotEqual(rel["tool_realpath"], san["tool_realpath"])
        self.assertNotEqual(rel["tool_sha256"], san["tool_sha256"])
        self.assertEqual(rel["rlimit_as_bytes"], MEMORY_LIMIT_BYTES)
        self.assertIsNone(san["rlimit_as_bytes"])
        self.assertGreater(rel["peak_rss_kib"], 0)
        self.assertGreater(san["peak_rss_kib"], 0)
        self.assertLessEqual(san["peak_rss_kib"], MEMORY_LIMIT_KIB)
        self.assertTrue(san["rss_ok"])
        self.assertIsNone(san["sanitizer_fatal"])

    def test_auto_discovery_sibling_release_dir(self):
        release_driver, san_driver = _resolve_driver_pair()
        resolved = resolve_release_companion(san_driver, env={})
        self.assertEqual(resolved, Path(os.path.realpath(release_driver)))
        self.assertFalse(is_asan_instrumented(resolved))

    def test_rejects_limit_above_512mib(self):
        release_driver, _ = _resolve_driver_pair()
        with self.assertRaisesRegex(ValueError, "exceeds approved ceiling"):
            run_with_memory_gate([str(release_driver), "--help"], limit_bytes=MEMORY_LIMIT_BYTES + 1)

    def test_boundary_control_rejects_peak_rss_above_limit(self):
        release_driver, san_driver = _resolve_driver_pair()
        probe_records = []
        env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(Path(release_driver).resolve().parent)}
        run_with_memory_gate([str(san_driver), "--help"], env=env, limit_bytes=MEMORY_LIMIT_BYTES,
                             record_list=probe_records, label="probe")
        measured_kib = probe_records[0]["asan_run"]["peak_rss_kib"]
        self.assertGreater(measured_kib, 2048)
        tight_kib = max(1024, measured_kib // 2)
        with self.assertRaises(AssertionError) as ctx:
            run_with_memory_gate(
                [str(san_driver), "--help"],
                env=env,
                limit_bytes=tight_kib * 1024,
                label="tight_boundary",
            )
        self.assertIn("exceeded limit", str(ctx.exception))

    def test_divergent_negative_diagnostics_rejected_independently(self):
        release_driver, san_driver = _resolve_driver_pair()
        # Use real release tspc-opt symlinked under tspc-import name: both exit 1 on unknown flag
        # with distinct stderr diagnostics. validate() MUST run on release_companion and fail loudly.
        rel_opt = Path(release_driver).resolve().parent / "tspc-opt"
        self.assertTrue(rel_opt.is_file())
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            os.symlink(os.path.realpath(rel_opt), d / Path(san_driver).name)
            env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(d)}
            seen = []

            def _check(proc):
                err = proc.stderr.decode("utf-8", errors="strict")
                seen.append(err[:40])
                self.assertEqual(proc.returncode, 1)
                self.assertIn("tspc-import: Unknown command line argument", err)

            with self.assertRaisesRegex(AssertionError, "release_companion.*validation failed"):
                run_with_memory_gate(
                    [str(san_driver), "--bogus-flag-xyz"],
                    env=env,
                    label="divergent_neg",
                    validate=_check,
                )
            self.assertEqual(len(seen), 1, "release companion must be validated first and independently")

    def test_failed_tool_query_raises_loudly(self):
        _, san_driver = _resolve_driver_pair()
        with self.assertRaisesRegex(RuntimeError, "instrumentation query failed"):
            gate._run_tool_query(["/nonexistent/ldd-missing", str(san_driver)])

    def test_strict_hygiene_rejects_bad_utf8_nul_signal_and_zero_rss(self):
        bad_utf8 = subprocess.CompletedProcess(["x"], 0, stdout=b"", stderr=b"\xff\xfe")
        with self.assertRaisesRegex(AssertionError, "invalid UTF-8 on stderr"):
            gate._check_process_hygiene(bad_utf8, 1024, "t", "r")
        nul_out = subprocess.CompletedProcess(["x"], 0, stdout=b"a\x00b", stderr=b"")
        with self.assertRaisesRegex(AssertionError, "NUL bytes"):
            gate._check_process_hygiene(nul_out, 1024, "t", "r")
        sig_proc = subprocess.CompletedProcess(["x"], -9, stdout=b"", stderr=b"")
        with self.assertRaisesRegex(AssertionError, "unexpected signal"):
            gate._check_process_hygiene(sig_proc, 1024, "t", "r")
        ok_proc = subprocess.CompletedProcess(["x"], 0, stdout=b"ok", stderr=b"")
        with self.assertRaisesRegex(AssertionError, "non-positive wait4 ru_maxrss"):
            gate._check_process_hygiene(ok_proc, 0, "t", "r")

    def test_fail_closed_absent_release_companion(self):
        _, san_driver = _resolve_driver_pair()
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "TSPC_RELEASE_BIN_DIR": td}
            with self.assertRaisesRegex(RuntimeError, "missing or non-executable release companion"):
                run_with_memory_gate([str(san_driver), "--help"], env=env)

    def test_fail_closed_wrong_instrumented_companion(self):
        _, san_driver = _resolve_driver_pair()
        with tempfile.TemporaryDirectory() as td:
            wrong_dir = Path(td)
            os.symlink(os.path.realpath(san_driver), wrong_dir / Path(san_driver).name)
            env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(wrong_dir)}
            with self.assertRaisesRegex(RuntimeError, "resolves to the same binary"):
                run_with_memory_gate([str(san_driver), "--help"], env=env)
            other_san = Path(san_driver).resolve().parent / "tspc-opt"
            if other_san.is_file():
                os.unlink(wrong_dir / Path(san_driver).name)
                os.symlink(os.path.realpath(other_san), wrong_dir / Path(san_driver).name)
                with self.assertRaisesRegex(RuntimeError, "sanitizer-instrumented"):
                    run_with_memory_gate([str(san_driver), "--help"], env=env)

    def test_ld_preload_puts_asan_runtime_first_and_preserves_shim(self):
        release_driver, san_driver = _resolve_driver_pair()
        asan_lib = find_asan_runtime(san_driver)
        self.assertIsNotNone(asan_lib, f"expected libasan.so in ldd of {san_driver}")
        with tempfile.TemporaryDirectory() as td:
            shim = Path(td) / "dummy_shim.so"
            shim.write_bytes(b"")
            env_san = build_ld_preload(san_driver, shim, {})
            parts_san = env_san["LD_PRELOAD"].split(":")
            self.assertEqual(parts_san[0], asan_lib)
            self.assertEqual(parts_san[1], str(shim.resolve()))
            env_rel = build_ld_preload(release_driver, shim, {})
            self.assertEqual(env_rel["LD_PRELOAD"], str(shim.resolve()))

    def test_companion_nonzero_exit_and_stderr_validated_on_both(self):
        release_driver, san_driver = _resolve_driver_pair()
        # 1. Real tspc-ir-check --help exits 2 with empty stdout/stderr on both builds.
        san_ir = Path(san_driver).resolve().parent / "tspc-ir-check"
        rel_ir = Path(release_driver).resolve().parent / "tspc-ir-check"
        if san_ir.is_file() and rel_ir.is_file():
            records = []
            seen_rcs = []
            env = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(rel_ir.parent)}

            def _check_usage(proc):
                seen_rcs.append(proc.returncode)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(proc.stdout, b"")
                self.assertEqual(proc.stderr, b"")

            p = run_with_memory_gate(
                [str(san_ir), "--help"],
                env=env,
                record_list=records,
                label="ir_check_help",
                validate=_check_usage,
            )
            self.assertEqual(p.returncode, 2)
            self.assertEqual(seen_rcs, [2, 2])
            self.assertTrue(records[0]["release_companion"]["validated"])
            self.assertTrue(records[0]["asan_run"]["validated"])
            self.assertGreater(records[0]["release_companion"]["peak_rss_kib"], 0)
            self.assertLessEqual(records[0]["asan_run"]["peak_rss_kib"], MEMORY_LIMIT_KIB)

        # 2. Real tspc-import --bogus-flag-xyz exits 1 with real non-empty stderr on both builds.
        records2 = []
        seen2 = []
        env2 = {**os.environ, "TSPC_RELEASE_BIN_DIR": str(Path(release_driver).resolve().parent)}

        def _check_bogus(proc):
            err = proc.stderr.decode("utf-8", errors="strict")
            seen2.append(proc.returncode)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(proc.stdout, b"")
            self.assertIn("tspc-import: Unknown command line argument", err)

        p2 = run_with_memory_gate(
            [str(san_driver), "--bogus-flag-xyz"],
            env=env2,
            record_list=records2,
            label="import_bogus",
            validate=_check_bogus,
        )
        self.assertEqual(p2.returncode, 1)
        self.assertEqual(seen2, [1, 1])
        self.assertTrue(records2[0]["release_companion"]["validated"])
        self.assertTrue(records2[0]["asan_run"]["validated"])


class MemoryGateHardeningLocalTest(unittest.TestCase):
    """Self-contained stdlib regressions for memory-gate contract findings (no native drivers required)."""

    def test_sha256_file_detects_same_size_mtime_restored_replacement(self):
        import hashlib

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "same_size.bin"
            p.write_bytes(b"AAAA")
            st = p.stat()
            first = gate.sha256_file(p)
            p.write_bytes(b"BBBB")
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
            second = gate.sha256_file(p)
            self.assertNotEqual(first, second)
            self.assertEqual(second, hashlib.sha256(b"BBBB").hexdigest())

    def test_hygiene_rejects_case_insensitive_sanitizers_ubsan_stdout_and_unraisables(self):
        cases = [
            ("stdout_asan", b"ERROR: AddressSanitizer: heap-use-after-free", b"", False, "sanitizer fatal on stdout"),
            ("stderr_ASAN_upper", b"", b"ERROR: ADDRESSSANITIZER: stack-buffer-overflow", False, "sanitizer fatal on stderr"),
            ("stderr_UBSAN_deadly", b"", b"UndefinedBehaviorSanitizer:DEADLYSIGNAL", False, "sanitizer fatal on stderr"),
            ("stderr_ASAN_deadly", b"", b"ERROR: ASAN:DEADLYSIGNAL", False, "sanitizer fatal on stderr"),
            ("stderr_ubsan_lower", b"", b"summary: undefinedbehaviorsanitizer: foo", False, "sanitizer fatal on stderr"),
            ("stderr_runtime_err_upper", b"", b"file.cpp:12: RUNTIME ERROR: signed integer overflow", False, "sanitizer fatal on stderr"),
            ("stderr_unraisable", b"", b"Exception ignored in: <function foo>", False, "unraisable diagnostic on stderr"),
            ("stderr_atexit", b"", b"Exception ignored in atexit callback <function bad>:", False, "unraisable diagnostic on stderr"),
            ("stderr_while_calling", b"", b"Exception ignored while calling deallocator", False, "unraisable diagnostic on stderr"),
            ("stdout_unraisable", b"Exception ignored in: <X>", b"", False, "unraisable diagnostic on stdout"),
            ("bin_stdout_stderr_ASAN_upper", b"\x00\xff\xfe\x01", b"ERROR: ADDRESSSANITIZER", True, "sanitizer fatal on stderr"),
            ("bin_stdout_stderr_atexit", b"\x00\xff\xfe\x01", b"Exception ignored in atexit callback <f>:", True, "unraisable diagnostic on stderr"),
        ]
        for name, out, err, bin_out, expected in cases:
            with self.subTest(case=name):
                proc = subprocess.CompletedProcess(["t"], 0, stdout=out, stderr=err)
                with self.assertRaisesRegex(AssertionError, expected):
                    gate._check_process_hygiene(proc, 1024, name, "role", binary_stdout=bin_out)

    def test_hygiene_preserves_benign_prose_and_pure_binary_stdout(self):
        benign = subprocess.CompletedProcess(
            ["t"], 0,
            stdout=b"AddressSanitizer contract check passed\n",
            stderr=b"All sanitizer checks ok\n",
        )
        h_text = gate._check_process_hygiene(benign, 1024, "benign", "release", binary_stdout=False)
        self.assertTrue(h_text["utf8_ok"])
        self.assertIsNone(h_text["sanitizer_fatal"])
        self.assertIsNone(h_text["unraisable_detected"])
        self.assertTrue(h_text["wait4_authoritative"])

        raw_bin = b"\x00\x01\xff\xfeERROR: AddressSanitizer\x00"
        bin_proc = subprocess.CompletedProcess(["t"], 0, stdout=raw_bin, stderr=b"")
        h_bin = gate._check_process_hygiene(bin_proc, 1024, "bin", "release", binary_stdout=True)
        self.assertEqual(h_bin["stdout_mode"], "binary")
        self.assertEqual(h_bin["nul_bytes"], 0)

    def test_parse_ldd_rejects_unresolved_and_tracks_both_families(self):
        with self.assertRaisesRegex(RuntimeError, "unresolved shared library"):
            gate._parse_ldd("\tlibfoo.so.1 => not found\n", "/tmp/fake")
        empty = gate._parse_ldd("\tlinux-vdso.so.1 (0x00007fff)\n", "/tmp/fake")
        self.assertIsNone(empty["asan_runtime"])
        self.assertIsNone(empty["ubsan_runtime"])
        self.assertEqual(empty["unresolved_libs"], [])

    def test_resolve_companion_rejects_same_dir_override_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no_such_dir"
            with self.assertRaisesRegex(RuntimeError, "not a directory"):
                gate.resolve_release_companion(sys.executable, env={"TSPC_RELEASE_BIN_DIR": str(missing)})
            san_dir = Path(os.path.realpath(sys.executable)).parent
            with self.assertRaisesRegex(RuntimeError, "resolves to sanitizer binary directory"):
                gate.resolve_release_companion(sys.executable, env={"TSPC_RELEASE_BIN_DIR": str(san_dir)})

    def test_resolve_companion_rejects_equal_content_copy(self):
        import shutil

        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "san" / "bin"
            d2 = Path(td) / "rel" / "bin"
            d1.mkdir(parents=True)
            d2.mkdir(parents=True)
            p1 = d1 / "tool"
            p2 = d2 / "tool"
            shutil.copy2("/bin/true", p1)
            shutil.copy2("/bin/true", p2)
            with self.assertRaisesRegex(RuntimeError, "identical SHA-256"):
                gate.resolve_release_companion(p1, env={"TSPC_RELEASE_BIN_DIR": str(d2)})

    def test_run_with_memory_gate_local_non_instrumented_records_full_pairing_and_repetitions(self):
        with tempfile.TemporaryDirectory() as td:
            in_file = Path(td) / "arg.bin"
            in_file.write_bytes(b"hello")
            records = []
            for _ in range(2):
                p = run_with_memory_gate(
                    ["/bin/cat", str(in_file)],
                    cwd=td,
                    record_list=records,
                    label="dup_label",
                    validate=lambda proc: self.assertEqual(proc.stdout, b"hello"),
                )
                self.assertEqual(p.returncode, 0)
            res = gate.verify_gate_records(records, expected_count=2, require_dual=False)
            self.assertEqual(res["count"], 2)
            self.assertEqual(res["unique_invocation_ids"], 2)
            self.assertEqual(records[0]["repetition_index"], 0)
            self.assertEqual(records[1]["repetition_index"], 1)
            self.assertNotEqual(records[0]["invocation_id"], records[1]["invocation_id"])
            self.assertTrue(records[0]["tool_immutable"])
            self.assertTrue(records[0]["file_args_immutable"])
            self.assertTrue(records[0]["rlimit_as_enforced"])
            self.assertTrue(records[0]["wait4_authoritative"])
            self.assertEqual(records[0]["file_args"][0]["sha256"], gate.sha256_file(in_file))
            self.assertEqual(records[0]["rlimit_as_bytes"], MEMORY_LIMIT_BYTES)

            with self.assertRaisesRegex(AssertionError, "count mismatch"):
                gate.verify_gate_records(records, expected_count=1)
            with self.assertRaisesRegex(AssertionError, "duplicate invocation_id"):
                gate.verify_gate_records([records[0], records[0]])
            tampered = dict(records[0], rlimit_as_bytes=MEMORY_LIMIT_BYTES + 1)
            with self.assertRaisesRegex(AssertionError, "missing exact"):
                gate.verify_gate_records([tampered])

    def test_role_cache_memoizes_by_full_sha256_and_loader_env(self):
        import shutil

        gate.reset_role_cache()
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a"
            b = Path(td) / "b"
            shutil.copy2("/bin/true", a)
            shutil.copy2("/bin/true", b)
            info1 = gate.inspect_binary(a, env={"LD_LIBRARY_PATH": "", "LD_PRELOAD": ""})
            self.assertFalse(info1["role_cache_hit"])
            info2 = gate.inspect_binary(b, env={"LD_LIBRARY_PATH": "", "LD_PRELOAD": ""})
            self.assertTrue(info2["role_cache_hit"])
            self.assertEqual(info1["tool_sha256"], info2["tool_sha256"])
            self.assertNotEqual(info1["tool_realpath"], info2["tool_realpath"])
            info3 = gate.inspect_binary(a, env={"LD_LIBRARY_PATH": td, "LD_PRELOAD": ""})
            self.assertFalse(info3["role_cache_hit"])
            stats = gate.role_cache_stats()
            self.assertEqual(stats, {"entries": 2, "hits": 1, "misses": 2})

    def test_publish_record_strips_private_paths_and_keeps_deterministic_keys(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            in_file = Path(td) / "secret_input.bin"
            in_file.write_bytes(b"payload-123")
            records = []
            run_with_memory_gate(
                ["/bin/cat", str(in_file)],
                cwd=td,
                record_list=records,
                label="pub_check",
                case_id="pub_check",
                validate=lambda proc: self.assertEqual(proc.stdout, b"payload-123"),
            )
            pub = gate.publish_record(records[0])
            raw_json = json.dumps(pub, sort_keys=True)
            self.assertNotIn(td, raw_json)
            self.assertNotIn("/home/", raw_json)
            self.assertNotIn("/bin/cat", raw_json)
            self.assertEqual(len(pub["invocation_key"]), 64)
            self.assertEqual(len(pub["input_id"]), 64)
            self.assertEqual(pub["file_arg_ids"][0]["sha256"], gate.sha256_file(in_file))
            self.assertEqual(pub["stdout_sha256"], gate._sha256_bytes(b"payload-123"))

    def test_verify_gate_records_enforces_exact_invocation_keys_for_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            in_file = Path(td) / "dup.bin"
            in_file.write_bytes(b"same")
            records = []
            for _ in range(3):
                run_with_memory_gate(
                    ["/bin/cat", str(in_file)],
                    cwd=td,
                    record_list=records,
                    label="same_label",
                    case_id="same_label",
                    validate=lambda proc: self.assertEqual(proc.stdout, b"same"),
                )
            keys = [r["invocation_key"] for r in records]
            self.assertEqual(len(set(keys)), 3)
            ok = gate.verify_gate_records(records, expected_invocation_keys=keys)
            self.assertEqual(ok["count"], 3)
            with self.assertRaisesRegex(AssertionError, "invocation_key set mismatch"):
                gate.verify_gate_records(records[:2], expected_invocation_keys=keys)

    def test_external_fixture_sparse_outside_slice_and_oob_detection(self):
        import struct

        with tempfile.TemporaryDirectory() as td:
            blob = Path(td) / "w.bin"
            length = (1 << 31) + 4
            with blob.open("wb") as f:
                f.seek(length - 8)
                f.write(struct.pack("<ff", 3.0, 7.0))
            fix = [{"path": blob, "slice_offset": 1 << 31, "slice_length": 4}]
            s0 = gate._snapshot_external_fixtures(fix, root_dir=td)[0]
            self.assertEqual(s0["size_bytes"], length)
            self.assertEqual(s0["whole_digest_mode"], "seek_data_extents_v1")
            self.assertFalse(s0["slice_oob"])
            self.assertEqual(s0["slice_sha256"], gate._sha256_bytes(struct.pack("<f", 7.0)))

            # Mutate byte 81 outside selected slice [2^31, 2^31+4)
            with blob.open("r+b") as f:
                f.seek(81)
                f.write(b"\x7f")
            s1 = gate._snapshot_external_fixtures(fix, root_dir=td)[0]
            self.assertNotEqual(s0["whole_sha256"], s1["whole_sha256"])
            self.assertEqual(s0["slice_sha256"], s1["slice_sha256"])

            # Truncate inside selected slice -> explicit slice_oob=True
            with blob.open("r+b") as f:
                f.truncate(length - 1)
            s2 = gate._snapshot_external_fixtures(fix, root_dir=td)[0]
            self.assertTrue(s2["slice_oob"])
            self.assertIsNone(s2["slice_sha256"])

    def test_external_fixture_rejects_symlink_and_escape(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            root = Path(td1)
            outside = Path(td2) / "ext.bin"
            outside.write_bytes(b"secret")
            link = root / "link.bin"
            link.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                gate._snapshot_external_fixtures([{"path": link}], root_dir=root)
            with self.assertRaisesRegex(ValueError, "escapes"):
                gate._snapshot_external_fixtures([{"path": outside}], root_dir=root)

    def test_external_fixture_relative_root_and_publish_redaction(self):
        import json

        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1, r2 = Path(td1), Path(td2)
            (r1 / "w.bin").write_bytes(b"0123456789ab")
            (r2 / "w.bin").write_bytes(b"0123XXXX89ab")
            recs1, recs2 = [], []
            run_with_memory_gate(
                ["/bin/true", "."],
                cwd=r1,
                input=b"bc",
                record_list=recs1,
                label="rel_ext",
                case_id="rel_ext",
                external_fixtures=[{"path": r1 / "w.bin", "slice_offset": 8, "slice_length": 4}],
                external_root_dir=r1,
                expected_root_token=".",
                root_arg_index=0,
                expected_dir_files=("w.bin",),
            )
            # Simulate a separate process (Release vs ASan) with fresh repetition counter.
            saved_reps = dict(gate._REPETITION_COUNTS)
            gate._REPETITION_COUNTS.clear()
            try:
                run_with_memory_gate(
                    ["/bin/true", "."],
                    cwd=r2,
                    input=b"bc",
                    record_list=recs2,
                    label="rel_ext",
                    case_id="rel_ext",
                    external_fixtures=[{"path": r2 / "w.bin", "slice_offset": 8, "slice_length": 4}],
                    external_root_dir=r2,
                    expected_root_token=".",
                    root_arg_index=0,
                    expected_dir_files=("w.bin",),
                )
            finally:
                gate._REPETITION_COUNTS.clear()
                gate._REPETITION_COUNTS.update(saved_reps)
            # Identical logical relative token "." produces exact native key agreement
            self.assertEqual(recs1[0]["repetition_index"], 0)
            self.assertEqual(recs2[0]["repetition_index"], 0)
            self.assertEqual(recs1[0]["invocation_key"], recs2[0]["invocation_key"])
            self.assertEqual(recs1[0]["argv_logical"], ["."])
            # Relative traversal token escaping cwd must be rejected loudly
            with self.assertRaisesRegex(ValueError, "escapes cwd"):
                run_with_memory_gate(
                    ["/bin/true", "../escape"],
                    cwd=r1,
                    input=b"bc",
                    external_fixtures=[{"path": r1 / "w.bin", "slice_offset": 8, "slice_length": 4}],
                    external_root_dir=r1,
                )
            # External mutation outside selected slice is now cryptographically distinct
            self.assertNotEqual(recs1[0]["external_context_id"], recs2[0]["external_context_id"])
            self.assertEqual(
                recs1[0]["external_fixtures"][0]["slice_sha256"],
                recs2[0]["external_fixtures"][0]["slice_sha256"],
            )
            self.assertNotEqual(
                recs1[0]["external_fixtures"][0]["whole_sha256"],
                recs2[0]["external_fixtures"][0]["whole_sha256"],
            )
            pub = gate.publish_record(recs1[0])
            pub_json = json.dumps(pub, sort_keys=True)
            self.assertNotIn(td1, pub_json)
            self.assertNotIn("/home/", pub_json)
            self.assertEqual(pub["external_context_id"], recs1[0]["external_context_id"])
            bad = dict(recs1[0], external_fixtures_immutable=False)
            with self.assertRaisesRegex(AssertionError, "immutability"):
                gate.verify_gate_records([bad], require_validated=False)

    def test_slice_relative_request_matches_storage_cpp_and_preserves_invalid_descriptors(self):
        import struct

        with tempfile.TemporaryDirectory() as td:
            blob = Path(td) / "w.bin"
            orig = struct.pack("<fff", 0.0, 3.0, 7.0)
            blob.write_bytes(orig)
            orig_snap = gate._snapshot_external_fixtures(
                [{"path": blob, "manifest_offset": 4, "manifest_length": 8}], root_dir=td
            )[0]
            orig_ref = {
                "whole_sha256": orig_snap["whole_sha256"],
                "manifest_span_sha256": orig_snap["manifest_span_sha256"],
                "selected_sha256": gate._sha256_bytes(struct.pack("<f", 7.0)),
            }
            # Mutate file byte 4..7 (3.0 -> 2.0); selected relative [4, 8) = physical [8, 12) stays 7.0!
            with blob.open("r+b") as f:
                f.seek(4)
                f.write(struct.pack("<f", 2.0))
            c44 = gate._snapshot_external_fixtures(
                [{
                    "path": blob,
                    "manifest_offset": 4,
                    "manifest_length": 8,
                    "rel_offset": 4,
                    "rel_length": 4,
                    "original_snapshot": orig_ref,
                }],
                root_dir=td,
            )[0]
            self.assertTrue(c44["manifest_span_valid"])
            self.assertTrue(c44["request_valid"])
            self.assertEqual(c44["request_status"], "valid")
            self.assertEqual(c44["physical_offset"], 8)
            self.assertEqual(c44["physical_length"], 4)
            self.assertEqual(c44["selected_sha256"], gate._sha256_bytes(struct.pack("<f", 7.0)))
            self.assertTrue(c44["whole_changed_vs_original"])
            self.assertTrue(c44["manifest_span_changed_vs_original"])
            self.assertFalse(c44["selected_changed_vs_original"])

            # consume(5, 4): relative end 9 > manifest span 8 -> INVALID BEFORE FILE OPEN!
            c54 = gate._snapshot_external_fixtures(
                [{
                    "path": blob,
                    "manifest_offset": 4,
                    "manifest_length": 8,
                    "rel_offset": 5,
                    "rel_length": 4,
                }],
                root_dir=td,
            )[0]
            self.assertTrue(c54["manifest_span_valid"])
            self.assertFalse(c54["request_valid"])
            self.assertEqual(c54["request_status"], "invalid_outside_manifest_slice")
            self.assertIsNone(c54["physical_offset"])
            self.assertIsNone(c54["selected_sha256"])

            # Overflow-safe int64 & invalid syntax/duplicate descriptors preserved verbatim
            bad_off = gate._snapshot_external_fixtures(
                [{"path": blob, "manifest_offset": "3x", "manifest_length": 4, "source_ordinal": 1, "descriptor_raw": {"offset": "3x"}}],
                root_dir=td,
            )[0]
            self.assertFalse(bad_off["manifest_span_valid"])
            self.assertEqual(bad_off["descriptor_status"], "invalid_offset_syntax_or_negative")
            self.assertEqual(bad_off["descriptor_raw"], {"offset": "3x"})
            self.assertEqual(bad_off["source_ordinal"], 1)

            ovf = gate._snapshot_external_fixtures(
                [{"path": blob, "manifest_offset": (1 << 63) - 2, "manifest_length": 4, "source_ordinal": 2}],
                root_dir=td,
            )[0]
            self.assertFalse(ovf["manifest_span_valid"])
            self.assertEqual(ovf["descriptor_status"], "invalid_span_overflow_i64")

            dup = gate._snapshot_external_fixtures(
                [{"path": blob, "manifest_offset": 4, "manifest_length": 4, "source_ordinal": 6,
                  "descriptor_status": "duplicate_external_key",
                  "descriptor_raw": {"entries": [["offset", "4"], ["offset", "0"]]}}],
                root_dir=td,
            )[0]
            self.assertFalse(dup["manifest_span_valid"])
            self.assertEqual(dup["descriptor_status"], "duplicate_external_key")
            self.assertEqual(dup["descriptor_raw"]["entries"], [["offset", "4"], ["offset", "0"]])

    def test_verify_gate_records_rejects_san_only_external_context_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "w.bin"
            f.write_bytes(b"0123456789ab")
            s = gate._snapshot_external_fixtures(
                [{"path": f, "manifest_offset": 4, "manifest_length": 8}], root_dir=td
            )
            ctx_a = gate._canonical_sha256(s)
            s_tamper = [dict(s[0], manifest_span_sha256="0" * 64)]
            ctx_b = gate._canonical_sha256(s_tamper)
            fake_dual = {
                "invocation_id": "x#1",
                "invocation_key": "a" * 64,
                "mode": "dual_asan_rss_and_release_rlimit_as",
                "external_context_id": ctx_a,
                "release_companion": {
                    "instrumented": False,
                    "rlimit_as_bytes": gate.MEMORY_LIMIT_BYTES,
                    "rlimit_as_enforced": True,
                    "wait4_authoritative": True,
                    "validated": True,
                    "external_context_id": ctx_a,
                    "external_fixtures": s,
                    "external_fixtures_immutable": True,
                },
                "asan_run": {
                    "instrumented": True,
                    "dual_sanitizers_complete": True,
                    "rlimit_as_bytes": None,
                    "wait4_authoritative": True,
                    "rss_ok": True,
                    "peak_rss_kib": 100,
                    "validated": True,
                    "external_context_id": ctx_b,
                    "external_fixtures": s_tamper,
                    "external_fixtures_immutable": True,
                },
                "pairing": {
                    "paired_ok": True,
                    "distinct_tool_sha256": True,
                    "tool_immutable_both": True,
                    "external_fixtures_match": True,
                },
            }
            with self.assertRaisesRegex(AssertionError, "external_context_id mismatch"):
                gate.verify_gate_records([fake_dual], require_dual=True)

    def test_closed_dir_inventory_root_binding_hardlink_and_exec_guards(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            rA, rB = Path(td1), Path(td2)
            (rA / "w.bin").write_bytes(b"AAAAAAAAAAAA")
            (rB / "w.bin").write_bytes(b"BBBBBBBBBBBB")

            # 1. Swapped root: '.' in rB while snapshotting rA MUST FAIL
            with self.assertRaisesRegex(ValueError, "root binding mismatch"):
                run_with_memory_gate(
                    ["/bin/true", "."],
                    cwd=rB,
                    external_fixtures=[{"path": rA / "w.bin", "manifest_offset": 4, "manifest_length": 8}],
                    external_root_dir=rA,
                    expected_root_token=".",
                    root_arg_index=0,
                    expected_dir_files=("w.bin",),
                )

            # 2. Unbound optional root (no matching token and no expected_model_arg_index) MUST FAIL
            with self.assertRaisesRegex(ValueError, "without matching root token"):
                run_with_memory_gate(
                    ["/bin/true", "unrelated"],
                    cwd=rA,
                    external_fixtures=[{"path": rA / "w.bin"}],
                    external_root_dir=rA,
                )

            # 3. Relative executable path MUST FAIL
            with self.assertRaisesRegex(ValueError, "must be absolute"):
                run_with_memory_gate(["true"], cwd=rA)

            # 4. Duplicate fixture declaration MUST FAIL
            with self.assertRaisesRegex(ValueError, "duplicate external fixture declaration"):
                gate._snapshot_external_fixtures(
                    [
                        {"path": rA / "w.bin", "manifest_offset": 4, "manifest_length": 8},
                        {"path": rA / "w.bin", "manifest_offset": 4, "manifest_length": 8},
                    ],
                    root_dir=rA,
                )

            # 5. Legitimate multi-slice sharing of same declared file MUST SUCCEED
            shared = gate._snapshot_external_fixtures(
                [
                    {"path": rA / "w.bin", "name": "w.bin:p", "manifest_offset": 0, "manifest_length": 12},
                    {"path": rA / "w.bin", "name": "w.bin:t", "manifest_offset": 8, "manifest_length": 4},
                ],
                root_dir=rA,
            )
            self.assertEqual(len(shared), 2)
            self.assertEqual(shared[0]["inode_id"], shared[1]["inode_id"])

            # 6. Hardlink alias MUST FAIL (both closed dir inventory and fixture snapshot)
            hl = rA / "alias.bin"
            os.link(rA / "w.bin", hl)
            with self.assertRaisesRegex(ValueError, "hardlink alias"):
                gate._snapshot_closed_dir_inventory(rA, expected_dir_files=("w.bin", "alias.bin"))
            with self.assertRaisesRegex(ValueError, "hardlink alias"):
                gate._snapshot_external_fixtures([{"path": rA / "w.bin"}], root_dir=rA)
            hl.unlink()

            # 7. Unexpected extra file in closed root MUST FAIL
            extra = rA / "rogue.bin"
            extra.write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                gate._snapshot_closed_dir_inventory(rA, expected_dir_files=("w.bin",))
            extra.unlink()

            # 8. Model-parent mismatch MUST FAIL
            (rB / "model.onnx").write_bytes(b"M")
            with self.assertRaisesRegex(ValueError, "model parent directory inode"):
                gate._check_relative_root_tokens(
                    ["--format=onnx", str(rB / "model.onnx")],
                    str(rA),
                    rA,
                    expected_model_arg_index=1,
                )

            # 9. Valid model-parent + closed inventory MUST SUCCEED
            (rA / "model.onnx").write_bytes(b"M")
            recs = []
            run_with_memory_gate(
                ["/bin/true", "--format=onnx", str(rA / "model.onnx")],
                cwd=rA,
                record_list=recs,
                label="mp_ok",
                case_id="mp_ok",
                external_fixtures=[{"path": rA / "w.bin", "manifest_offset": 4, "manifest_length": 8}],
                external_root_dir=rA,
                expected_model_arg_index=1,
                expected_dir_files=("model.onnx", "w.bin"),
            )
            self.assertTrue(recs[0]["dir_inventory"]["closed_verified"])
            self.assertTrue(recs[0]["dir_inventory_immutable"])
            self.assertEqual(recs[0]["relative_root_checks"][0]["kind"], "model_parent")
            self.assertIn("TSPC_CHECK_TRAP", gate._RELEVANT_ENV_KEYS)
            self.assertIn("TSPC_CHECK_FAULT", gate._RELEVANT_ENV_KEYS)
            self.assertIn("TSPC_IR1_OBSERVATIONS", gate._RELEVANT_ENV_KEYS)

    def test_external_context_id_stable_across_inodes_and_sensitive_to_content(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1, r2 = Path(td1), Path(td2)
            (r1 / "w.bin").write_bytes(b"0123456789ab")
            (r2 / "w.bin").write_bytes(b"0123456789ab")
            s1 = gate._snapshot_external_fixtures(
                [{"path": r1 / "w.bin", "manifest_offset": 4, "manifest_length": 8}], root_dir=r1
            )
            s2 = gate._snapshot_external_fixtures(
                [{"path": r2 / "w.bin", "manifest_offset": 4, "manifest_length": 8}], root_dir=r2
            )
            self.assertNotEqual(s1[0]["inode_id"], s2[0]["inode_id"])
            self.assertEqual(gate._external_context_id(s1), gate._external_context_id(s2))
            self.assertNotEqual(gate._external_physical_id(s1), gate._external_physical_id(s2))

            # Single-byte content mutation MUST change external_context_id
            (r2 / "w.bin").write_bytes(b"0123456789ac")
            s2_mut = gate._snapshot_external_fixtures(
                [{"path": r2 / "w.bin", "manifest_offset": 4, "manifest_length": 8}], root_dir=r2
            )
            self.assertNotEqual(gate._external_context_id(s1), gate._external_context_id(s2_mut))

            # Missing inode_id or unknown key MUST fail loudly
            no_ino = dict(s1[0])
            del no_ino["inode_id"]
            with self.assertRaisesRegex(ValueError, "inode_id"):
                gate._external_context_id([no_ino])
            bad_extra = dict(s1[0], unexpected_field="x")
            with self.assertRaisesRegex(ValueError, "unknown keys"):
                gate._external_context_id([bad_extra])

    def test_verify_gate_records_rejects_inode_only_swap_within_dual_execution(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            r1, r2 = Path(td1), Path(td2)
            (r1 / "w.bin").write_bytes(b"0123456789ab")
            (r2 / "w.bin").write_bytes(b"0123456789ab")
            s1 = gate._snapshot_external_fixtures(
                [{"path": r1 / "w.bin", "manifest_offset": 4, "manifest_length": 8}], root_dir=r1
            )
            s2 = gate._snapshot_external_fixtures(
                [{"path": r2 / "w.bin", "manifest_offset": 4, "manifest_length": 8}], root_dir=r2
            )
            ctx_same = gate._external_context_id(s1)
            self.assertEqual(ctx_same, gate._external_context_id(s2))
            phys1 = gate._external_physical_id(s1)
            phys2 = gate._external_physical_id(s2)
            self.assertNotEqual(phys1, phys2)
            dual = {
                "invocation_id": "ino#1",
                "invocation_key": "b" * 64,
                "mode": "dual_asan_rss_and_release_rlimit_as",
                "external_context_id": ctx_same,
                "external_physical_id": phys2,
                "release_companion": {
                    "instrumented": False,
                    "rlimit_as_bytes": gate.MEMORY_LIMIT_BYTES,
                    "rlimit_as_enforced": True,
                    "wait4_authoritative": True,
                    "validated": True,
                    "external_context_id": ctx_same,
                    "external_physical_id": phys1,
                    "external_fixtures": s1,
                    "external_fixtures_immutable": True,
                },
                "asan_run": {
                    "instrumented": True,
                    "dual_sanitizers_complete": True,
                    "rlimit_as_bytes": None,
                    "wait4_authoritative": True,
                    "rss_ok": True,
                    "peak_rss_kib": 100,
                    "validated": True,
                    "external_context_id": ctx_same,
                    "external_physical_id": phys2,
                    "external_fixtures": s2,
                    "external_fixtures_immutable": True,
                },
                "pairing": {
                    "paired_ok": True,
                    "distinct_tool_sha256": True,
                    "tool_immutable_both": True,
                    "external_fixtures_match": True,
                },
            }
            with self.assertRaisesRegex(AssertionError, "external_physical_id mismatch"):
                gate.verify_gate_records([dual], require_dual=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-driver", required=True)
    parser.add_argument("--san-driver", required=True)
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest])
