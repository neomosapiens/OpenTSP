"""Regression tests for cumulative CTest compiler and runtime invariants."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from onnx import TensorProto as T, helper as h
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO = BASE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import compiler_device_execution as d
import compiler_device_extents
import compiler_device_order
import compiler_device_projection
import compiler_device_quotients
import compiler_device_upstream
import compiler_upstream_execution
from compiler_ir_evaluation import tensor as packed_tensor
from compiler_onnx_import_check import model, tensor


def _tool(env_name, name):
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for root in (REPO / "build" / "bin", BASE / "build" / "bin"):
        cand = root / name
        if cand.exists():
            return cand
    return REPO / "build" / "bin" / name


ARGS = argparse.Namespace(
    driver=_tool("TSPC_IMPORT", "tspc-import"),
    opt=_tool("TSPC_OPT", "tspc-opt"),
    sched=_tool("TSPC_SCHED", "tspc-sched"),
)


def assert_same_bits(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.dtype, actual.shape, actual.tobytes()) != (expected.dtype, expected.shape, expected.tobytes()):
        raise AssertionError(f"bits differ: {actual!r} != {expected!r}")


class CumulativeCtestRegressionTest(unittest.TestCase):
    def test_01_reuse_tamper_reports_inconsistent_reuse_values(self):
        _, graph, _ = next(row for row in compiler_device_order.cases() if row[0] == "truth/int64")
        raw = graph.SerializeToString(deterministic=True)
        root = d.invoke(ARGS.driver, ["--format=onnx"], raw)
        for mode in ("mandatory", "selected"):
            with self.subTest(mode=mode):
                flags = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"]
                if mode == "selected":
                    flags.append("--tsp-merge")
                sched_flag = "--tsp-schedule=mandatory-only=true" if mode == "mandatory" else "--tsp-schedule"
                code = d.invoke(ARGS.opt, flags + ["--tsp-distribute", "--tsp-tile", sched_flag], root)
                self.assertEqual(code.count(b"reuse_values = true"), 1)
                wrong = code.replace(b"reuse_values = true", b"reuse_values = false")
                rej = subprocess.run([str(ARGS.opt), "--tspc-machine=mini"], input=wrong, capture_output=True)
                self.assertEqual(rej.returncode, 1)
                self.assertIn(b"inconsistent schedule reuse_values", rej.stderr)

    def test_02_fetch_density_tamper_reports_inconsistent_fetch_density(self):
        _, graph, _ = next(compiler_device_extents.cases())
        raw = graph.SerializeToString(deterministic=True)
        root = d.invoke(ARGS.driver, ["--format=onnx"], raw)
        for mode in ("mandatory", "selected"):
            with self.subTest(mode=mode):
                flags = ["--tspc-machine=mini", "--tsp-semantics=bind=0:4x5", "--tsp-structure"]
                if mode == "selected":
                    flags.append("--tsp-merge")
                # The floor makes the program take dense fetches however short its code is.
                sched_flag = "--tsp-schedule=" + ("mandatory-only=true " if mode == "mandatory" else "") + "min-fetch-density=1"
                ir = d.invoke(ARGS.opt, flags + ["--tsp-distribute", "--tsp-tile", sched_flag], root)
                levels = re.search(rb"fetch_density = array<i64: ([\d, ]+)>", ir)
                self.assertIsNotNone(levels)
                self.assertTrue(any(map(int, levels[1].split(b","))))
                changed = ir[: levels.start(1)] + re.sub(rb"\d+", b"0", levels[1]) + ir[levels.end(1) :]
                rej = subprocess.run([str(ARGS.opt), "--tspc-machine=mini"], input=changed, capture_output=True)
                self.assertEqual(rej.returncode, 1)
                self.assertIn(b"inconsistent schedule fetch_density", rej.stderr)

    def test_03_projection_322_mandatory_bounded_compile_and_iss(self):
        _, graph, feeds = next(row for row in compiler_device_projection.cases() if row[0] == "broadcast/float32/322")
        raw = graph.SerializeToString(deterministic=True)
        root = d.invoke(ARGS.driver, ["--format=onnx"], raw)
        ir3 = d.invoke(
            ARGS.opt,
            ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
            root,
        )
        proc = subprocess.run(
            [str(ARGS.opt), "--tspc-machine=mini", "--tsp-schedule=mandatory-only=true"],
            input=ir3,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace")[:500])

        elf, manifest, _ = d.compile_program(ARGS, "mini", "mandatory", raw)
        ys = ReferenceEvaluator(graph).run(None, feeds)
        expected = {o.name: y for o, y in zip(graph.graph.output, ys, strict=True)}
        res = d.execute("mini", elf, manifest, feeds, expected)
        self.assertGreater(res["cycles"], 0)

    def test_04_quotients_uint32_bounded_compile_and_iss(self):
        _, graph, samples = next(row for row in compiler_device_quotients.cases() if row[0] == "uint32")
        raw = graph.SerializeToString(deterministic=True)
        root = d.invoke(ARGS.driver, ["--format=onnx"], raw)
        for mode in ("mandatory", "selected"):
            with self.subTest(mode=mode):
                flags = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"]
                if mode == "selected":
                    flags.append("--tsp-merge")
                ir3 = d.invoke(ARGS.opt, flags + ["--tsp-distribute", "--tsp-tile"], root)
                sched_flag = "--tsp-schedule=mandatory-only=true" if mode == "mandatory" else "--tsp-schedule"
                proc = subprocess.run(
                    [str(ARGS.opt), "--tspc-machine=mini", sched_flag],
                    input=ir3,
                    capture_output=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace")[:500])

                elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw)
                for feeds, expected, codes in samples[:2]:
                    observed = {}

                    def compare_exact(port, actual, ref, _obs=observed):
                        _obs[port] = np.asarray(actual)
                        assert_same_bits(_obs[port], ref)

                    res = d.execute("mini", elf, manifest, feeds, expected, codes=codes, comparator=compare_exact)
                    self.assertGreater(res["cycles"], 0)
                    self.assertEqual(observed.keys(), expected.keys())

    def test_05_averagepool_3d_pow2_divisor_compact_lowering(self):
        x3 = ((np.arange(64, dtype=np.float32) % 13) - 6.0).reshape(1, 1, 4, 4, 4) * np.float32(0.25)
        g3 = model(
            [h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2, 2])],
            [tensor("x", [1, 1, 4, 4, 4], T.FLOAT)],
            [tensor("y", [1, 1, 3, 3, 3], T.FLOAT)],
            version=19,
        )
        raw3 = g3.SerializeToString(deterministic=True)
        ir0 = d.invoke(ARGS.driver, ["--format=onnx"], raw3)
        ir3 = d.invoke(
            ARGS.opt,
            ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure", "--tsp-distribute", "--tsp-tile"],
            ir0,
        ).decode()
        op_lines = [ln for ln in ir3.splitlines() if " = arith." in ln or " = tsp_tile." in ln]
        cmpi_lines = [ln for ln in op_lines if "arith.cmpi" in ln]
        self.assertLess(len(op_lines), 250, f"expected compact pow2 AveragePool lowering, got {len(op_lines)} ops")
        self.assertEqual(len(cmpi_lines), 0, f"unexpected integer compare ops in pow2 AveragePool: {len(cmpi_lines)}")

        ref3 = np.asarray(ReferenceEvaluator(g3).run(None, {"x": x3})[0], dtype=np.float32)
        for mode in ("mandatory", "selected"):
            with self.subTest(case="3d_pow2", mode=mode):
                elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw3)
                seen = {}

                def compare_bit_exact(port, actual, ref, _seen=seen):
                    _seen[port] = np.asarray(actual)
                    assert_same_bits(actual, ref)

                res = d.execute("mini", elf, manifest, {"x": x3}, {"y": ref3}, comparator=compare_bit_exact)
                self.assertGreater(res["cycles"], 0)
                self.assertIn("y", seen)

        x2 = np.linspace(-2.0, 2.5, 25, dtype=np.float32).reshape(1, 1, 5, 5)
        g2 = model(
            [h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3])],
            [tensor("x", [1, 1, 5, 5], T.FLOAT)],
            [tensor("y", [1, 1, 3, 3], T.FLOAT)],
            version=19,
        )
        raw2 = g2.SerializeToString(deterministic=True)
        ref2 = np.asarray(ReferenceEvaluator(g2).run(None, {"x": x2})[0], dtype=np.float32)
        for mode in ("mandatory", "selected"):
            with self.subTest(case="2d_nonpow2", mode=mode):
                elf, manifest, _ = d.compile_program(ARGS, "mini", mode, raw2)
                seen = {}

                def compare_close(port, actual, ref, _seen=seen):
                    arr = np.asarray(actual, dtype=np.float32)
                    _seen[port] = arr
                    np.testing.assert_allclose(arr, np.asarray(ref, dtype=np.float32), rtol=1e-5, atol=1e-6)

                res = d.execute("mini", elf, manifest, {"x": x2}, {"y": ref2}, comparator=compare_close)
                self.assertGreater(res["cycles"], 0)
                self.assertIn("y", seen)

    def test_06_four_decimal_dual_oracle_strictness(self):
        population = compiler_device_upstream.inventory()
        targets = [
            c for c in population
            if c[0] in ("opset18/test_gridsample_bicubic", "opset18/test_roialign_aligned_false")
        ]
        self.assertEqual(len(targets), 2)
        for case in targets:
            case_status = {"success": 0, "index_out_of_range": 1} if "roialign" in case[0] else None
            case_args = argparse.Namespace(
                driver=ARGS.driver, opt=ARGS.opt, sched=ARGS.sched, status=case_status, runtime_axes=False
            )
            with patch.object(compiler_device_upstream, "args", case_args, create=True):
                rows = compiler_device_upstream.check(case)
                self.assertEqual(len(rows), d.VARIANTS_PER_CASE)
                for row in rows:
                    self.assertEqual(row.get("oracle"), "onnx-reference-1e-5+stored-4dec")
                    self.assertNotIn("failure", row, row.get("failure"))
                    self.assertTrue(row.get("observed"))
                    self.assertGreater(row.get("cycles", 0), 0)

        # Negative control: a 5e-4 perturbation must fail the dual oracle.
        _, _, graph, (xs, ys) = targets[0]
        inputs = compiler_device_upstream.bindings(graph.graph.input, xs)
        stored = compiler_device_upstream.bindings(graph.graph.output, ys)
        out_name = graph.graph.output[0].name
        ref_arr = np.asarray(ReferenceEvaluator(graph).run(None, inputs)[0], dtype=np.float32)
        bad_arr = ref_arr + np.float32(5e-4)
        self.assertFalse(
            compiler_device_upstream.numerical(packed_tensor(ref_arr), packed_tensor(bad_arr), False)
            and compiler_device_upstream._matches_4dec_stored([packed_tensor(stored[out_name])], [packed_tensor(bad_arr)])
        )

    def test_07_stored_goldens_justify_their_bound_and_reject_tampering(self):
        cases = [c for c in compiler_device_upstream.inventory()
                 if c[0].split("/", 1)[1] in compiler_upstream_execution.FOUR_DECIMAL_GOLDEN_CASES]
        self.assertEqual(len(cases), 10)
        stored_match = compiler_device_upstream._matches_4dec_stored
        for key, _, graph, (xs, ys) in cases:
            with self.subTest(key):
                feeds = compiler_device_upstream.bindings(graph.graph.input, xs)
                (golden,) = compiler_device_upstream.bindings(graph.graph.output, ys).values()
                ref = np.asarray(ReferenceEvaluator(graph).run(None, feeds)[0], np.float32)
                # The exemption exists only because the literal itself is too coarse.
                np.testing.assert_array_equal(np.round(golden.astype(np.float64), 4).astype(np.float32), golden)
                self.assertFalse(np.allclose(golden, ref, rtol=1e-5, atol=1e-6))
                self.assertTrue(stored_match([packed_tensor(golden)], [packed_tensor(ref)]))
                for index in np.ndindex(golden.shape):
                    away = 3e-4 if golden[index] >= ref[index] else -3e-4
                    tampered = golden.copy()
                    tampered[index] += np.float32(away)
                    self.assertFalse(stored_match([packed_tensor(tampered)], [packed_tensor(ref)]), index)
        # Accepted tamper case: a stored 0.9727 changed to 0.9730.
        _, _, graph, (xs, ys) = next(c for c in cases if c[0] == "opset18/test_roialign_aligned_false")
        feeds = compiler_device_upstream.bindings(graph.graph.input, xs)
        (golden,) = compiler_device_upstream.bindings(graph.graph.output, ys).values()
        ref = np.asarray(ReferenceEvaluator(graph).run(None, feeds)[0], np.float32)
        tampered = np.where(golden == np.float32(0.9727), np.float32(0.9730), golden)
        self.assertTrue((tampered != golden).any())
        self.assertFalse(stored_match([packed_tensor(tampered)], [packed_tensor(ref)]))

    def test_08_system_replay_regenerates_density_and_search_history(self):
        graph = model(
            [h.make_node("Neg", ["x"], ["a"]), h.make_node("Abs", ["a"], ["b"]), h.make_node("Add", ["b", "x"], ["y"])],
            [tensor("x", [1, 16], T.FLOAT)],
            [tensor("y", [1, 16], T.FLOAT)],
            version=19,
        )
        root = d.invoke(ARGS.driver, ["--format=onnx"], graph.SerializeToString(deterministic=True))
        verify = [str(ARGS.opt), "--tspc-machine=mini", "--verify-roundtrip"]
        for mode in ("mandatory", "selected"):
            with self.subTest(mode=mode):
                flags = ["--tspc-machine=mini", "--tsp-semantics", "--tsp-structure"]
                if mode == "selected":
                    flags.append("--tsp-merge")
                sched_flag = "--tsp-schedule=mandatory-only=true" if mode == "mandatory" else "--tsp-schedule"
                good = d.invoke(ARGS.opt, flags + ["--tsp-distribute=mode=auto ranks=0,1 stages=2", "--tsp-tile", sched_flag], root)
                self.assertIn(b'format = "system"', good)
                self.assertEqual(subprocess.run(verify, input=good, capture_output=True).returncode, 0)
                density = re.search(rb"fetch_density = \[array<i64: (\d+)", good)
                rounds = re.search(rb"repartition_rounds = (\d+)", good)
                self.assertEqual((density[1], rounds[1]), (b"0", b"0"))
                changes = [(density, v, b"fetch_density") for v in (b"1", b"256", b"1024", b"-256")]
                changes += [(rounds, v, b"repartition_rounds") for v in (b"1", b"52")]
                for field, value, name in changes:
                    bad = good[: field.start(1)] + value + good[field.end(1) :]
                    rej = subprocess.run(verify, input=bad, capture_output=True)
                    self.assertEqual(rej.returncode, 1, (name, value))
                    self.assertIn(b"inconsistent schedule " + name, rej.stderr)
                bad = good.replace(b"reuse_values = true", b"reuse_values = false")
                self.assertNotEqual(bad, good)
                self.assertEqual(subprocess.run(verify, input=bad, capture_output=True).returncode, 1)


    def test_09_fetch_floor_is_recorded_checked_and_refused_for_images(self):
        _, graph, feeds = next(compiler_device_extents.cases())
        root = d.invoke(ARGS.driver, ["--format=onnx"], graph.SerializeToString(deterministic=True))
        flags = ["--tspc-machine=mini", "--tsp-semantics=bind=0:4x5", "--tsp-structure", "--tsp-distribute", "--tsp-tile"]
        ir = d.invoke(ARGS.opt, flags + ["--tsp-schedule=min-fetch-density=2"], root)
        self.assertEqual(ir.count(b"min_fetch_density = 2 : i64"), 1)
        levels = re.search(rb"fetch_density = array<i64: ([\d, ]+)>", ir)
        self.assertTrue(all(int(v) >= 2 for v in levels[1].split(b",")))
        back = subprocess.run([str(ARGS.opt), "--tspc-machine=mini"], input=ir, capture_output=True)
        self.assertEqual(back.returncode, 0, back.stderr[:300])
        # Without the floor, verification recomputes a sparser schedule.
        dropped = re.sub(rb"min_fetch_density = 2 : i64, ?", b"", ir)
        self.assertNotEqual(dropped, ir)
        rej = subprocess.run([str(ARGS.opt), "--tspc-machine=mini"], input=dropped, capture_output=True)
        self.assertEqual(rej.returncode, 1)
        # Short images are placed without a density, so a program of several images cannot take the floor.
        nodes = [h.make_node("Neg" if i % 2 else "Abs", [f"v{i}"], [f"v{i + 1}"]) for i in range(200)]
        chain = model(nodes, [tensor("v0", [4, 16])], [tensor("v200", [4, 16])])
        root = d.invoke(ARGS.driver, ["--format=onnx"], chain.SerializeToString(deterministic=True))
        flags[1] = "--tsp-semantics"
        rej = subprocess.run([str(ARGS.opt)] + flags + ["--tsp-schedule=mandatory-only=true image-limit=64 min-fetch-density=1"],
                             input=root, capture_output=True)
        self.assertEqual(rej.returncode, 1)
        self.assertIn(b"min-fetch-density=1 does not apply to this program: it needs a schedule of several images",
                      rej.stderr)


if __name__ == "__main__":
    unittest.main()
