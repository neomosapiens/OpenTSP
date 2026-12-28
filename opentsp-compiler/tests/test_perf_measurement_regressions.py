#!/usr/bin/env python3
"""Regression tests for performance and measurement integrity."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
import unittest

import numpy as np

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import compiler_perf_comparison_check as q7c  # noqa: E402
from tspc import perf_metrics  # noqa: E402


def _cand_bins() -> dict[str, Path]:
    w = Path(os.environ.get("W", str(ROOT.parent.parent)))
    return {
        "driver": Path(os.environ.get("TSPC_IMPORT", str(w / "build/bin/tspc-import"))),
        "opt": Path(os.environ.get("TSPC_OPT", str(w / "build/bin/tspc-opt"))),
        "sched": Path(os.environ.get("TSPC_SCHED", str(w / "build/bin/tspc-sched"))),
    }


def _write_fake_deployment(td: Path, bundles: list[str], *, chips: int = 1, last: int = 9,
                           transferred_planes: int = 0, plane_hops: int = 0,
                           write_ots: bool = True) -> Path:
    ots_lines = [
        ".arch opentsp-tsa",
        ".profile ref",
        ".section text",
        *bundles,
    ]
    chip_objs = []
    for c in range(chips):
        ots_path = td / f"chip{c}.ots"
        if write_ots:
            ots_path.write_text("\n".join(ots_lines) + "\n")
        chip_objs.append({
            "chip": c,
            "last": last,
            "ots": str(ots_path),
            "preload": [],
            "pools": [],
            "spools": [],
            "runtime": [],
            "results": [],
        })
    man_path = td / "manifest.json"
    if chips == 1:
        man = chip_objs[0]
    else:
        man = {
            "version": 1,
            "chips": chips,
            "chip": chip_objs,
            "transferred_planes": transferred_planes,
            "plane_hops": plane_hops,
            "timing_table": {"profile": "ref", "schedule_end": last + 1},
        }
    man_path.write_text(json.dumps(man))
    return man_path


class PerfMeasurementRegressionTest(unittest.TestCase):
    def test_01_fail_closed_missing_ots_and_useful_compute_utilization(self):
        with TemporaryDirectory(prefix="tspc-perf-t1-") as td:
            tdp = Path(td)
            man_missing = _write_fake_deployment(tdp, [], last=9, write_ots=False)
            with self.assertRaises((FileNotFoundError, ValueError)):
                perf_metrics.analyze_emitted_deployment(man_missing, profile="ref")

            # 10 non-compute cycles (MEM + C2C only) -> useful_compute_utilization must be exactly 0.0
            mem_only = [
                f"bundle @cycle={c} {{\n  MEM[0]: write 0x40, E:0, 0x0\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n}}"
                for c in range(10)
            ]
            mem_dir = tdp / "mem"
            mem_dir.mkdir()
            man_mem = _write_fake_deployment(
                mem_dir,
                mem_only,
                chips=2,
                last=9,
                transferred_planes=20,
                plane_hops=20,
            )
            res_mem = perf_metrics.analyze_emitted_deployment(man_mem, profile="ref")
            self.assertEqual(res_mem["useful_compute_cycles"], 0)
            self.assertEqual(res_mem["useful_compute_utilization"], 0.0)
            self.assertGreater(res_mem["pipeline_utilization"], 0.0)

            # 4 compute bundles (MXM/VXM/SXM) + 6 MEM-only bundles on 1 chip (last=9 -> 10 cycles) -> 0.4
            mixed = [
                "bundle @cycle=0 {\n  MXM.E: mac 0x0, 0x0\n}",
                "bundle @cycle=1 {\n  VXM[0]: add.f32 0x0, 0x1, 0x2\n}",
                "bundle @cycle=2 {\n  SXM.E: exp 0x0, 0x1\n}",
                "bundle @cycle=3 {\n  MXM.W: mac 0x0, 0x0\n}",
                *[f"bundle @cycle={c} {{\n  MEM[0]: write 0x40, E:0, 0x0\n}}" for c in range(4, 10)],
            ]
            mix_dir = tdp / "mix"
            mix_dir.mkdir()
            man_mix = _write_fake_deployment(mix_dir, mixed, chips=1, last=9)
            res_mix = perf_metrics.analyze_emitted_deployment(man_mix, profile="ref")
            self.assertEqual(res_mix["useful_compute_cycles"], 4)
            self.assertAlmostEqual(res_mix["useful_compute_utilization"], 0.4, places=6)

    def test_02_decoded_ots_c2c_reconciliation_and_zero_traffic_regression(self):
        with TemporaryDirectory(prefix="tspc-perf-t2-") as td:
            tdp = Path(td)
            bundles = [
                "bundle @cycle=0 {\n  C2C.E.TX[0]: send 0x1, 0x0, E:0\n  C2C.E.RX[0]: receive E:0, 0x10\n}",
                "bundle @cycle=1 {\n  VXM[0]: add.f32 0x0, 0x1, 0x2\n}",
            ]
            # Manifest claims 5 transferred planes while decoded .ots only has 2 C2C sends -> fail closed.
            man_forged = _write_fake_deployment(tdp, bundles, chips=2, last=9, transferred_planes=5, plane_hops=5)
            with self.assertRaises(ValueError):
                perf_metrics.analyze_emitted_deployment(man_forged, profile="ref")

            man_ok = _write_fake_deployment(tdp, bundles, chips=2, last=9, transferred_planes=2, plane_hops=2)
            ok = perf_metrics.analyze_emitted_deployment(man_ok, profile="ref")
            self.assertEqual(ok["decoded_c2c_sends"], 2)

        with self.assertRaises(ValueError):
            perf_metrics.compute_traffic_ratio(0, 64)
        self.assertEqual(perf_metrics.compute_traffic_ratio(0, 0), 1.0)
        self.assertEqual(perf_metrics.compute_traffic_ratio(100, 0), 0.0)

        with self.assertRaises(ValueError):
            perf_metrics.check_regression_guard([("bad_nan", float("nan"), True)])
        with self.assertRaises(ValueError):
            perf_metrics.check_regression_guard([("ok_ratio", 1.0, True)], diffs=[("util:case", -0.06)], max_regression=0.05)

    def test_03_serving_no_clamp_no_rescale_crn_and_saturation(self):
        # 1. No 25ms clamp and no 0.96*window_ms rescaling + genuine CRN stream_seed identity across rates
        w_hi = perf_metrics.generate_arrival_windows(
            "steady_poisson", num_windows=2, arrivals_per_window=36, arrival_rate_rps=3000.0, seed_base=9001
        )
        w_lo = perf_metrics.generate_arrival_windows(
            "steady_poisson", num_windows=2, arrivals_per_window=36, arrival_rate_rps=1000.0, seed_base=9001
        )
        self.assertLess(w_hi[0]["window_ms"], 20.0)
        self.assertNotAlmostEqual(w_hi[0]["requests"][-1]["arrival_ms"], w_hi[0]["window_ms"] * 0.96, places=4)
        self.assertEqual(w_hi[0]["stream_seed"], w_lo[0]["stream_seed"])
        t_hi = [r["arrival_ms"] for r in w_hi[0]["requests"]]
        t_lo = [r["arrival_ms"] for r in w_lo[0]["requests"]]
        np.testing.assert_allclose(np.asarray(t_lo), np.asarray(t_hi) * 3.0, rtol=1e-9, atol=1e-9)

        # 2. Drain stability: excessive drain_ms > e2e_slo_ms must set backlog_drained=False
        slow = perf_metrics.DeviceServiceModel(
            "slow", single_pass_cycles=2_000_000, initiation_interval=2_000_000,
            initiation_interval_proved=False, chips=1, rows=1, clock_hz=1e9,
        )
        w_slow = perf_metrics.generate_arrival_windows(
            "steady_poisson", num_windows=1, arrivals_per_window=10, arrival_rate_rps=500.0, window_ms=20.0, seed_base=9050
        )[0]
        sim_slow = perf_metrics.simulate_serving_window(slow, w_slow, ttft_slo_ms=25.0, itl_slo_ms=3.5, e2e_slo_ms=60.0)
        self.assertGreater(sim_slow["drain_ms"], 60.0)
        self.assertFalse(sim_slow["backlog_drained"])

        # 3. Evaluate_load_grid deterministic extension through saturation + fail closed when inconclusive
        fast_inc = perf_metrics.DeviceServiceModel(
            "fast_inc", single_pass_cycles=100_000, initiation_interval=100_000,
            initiation_interval_proved=False, chips=1, rows=2, clock_hz=1e9,
        )
        fast_cand = perf_metrics.DeviceServiceModel(
            "fast_cand", single_pass_cycles=50_000, initiation_interval=50_000,
            initiation_interval_proved=False, chips=1, rows=2, clock_hz=1e9,
        )
        grid = perf_metrics.evaluate_load_grid(
            fast_inc, fast_cand, regime="steady_poisson", rates_rps=[80.0, 200.0],
            ttft_slo_ms=25.0, itl_slo_ms=3.5, e2e_slo_ms=60.0,
            num_windows=4, arrivals_per_window=20, seed_base=9100,
            extend_to_saturation=True, max_extension_steps=20,
        )
        self.assertGreater(max(grid["rates_rps"]), 200.0)
        self.assertTrue(grid["incumbent_saturated"] and grid["candidate_saturated"])

        with self.assertRaises(ValueError):
            perf_metrics.evaluate_load_grid(
                fast_inc, fast_cand, regime="steady_poisson", rates_rps=[80.0, 140.0],
                ttft_slo_ms=25.0, itl_slo_ms=3.5, e2e_slo_ms=60.0,
                num_windows=3, arrivals_per_window=20, seed_base=9100,
                extend_to_saturation=False,
            )

        # 4. CRN seed check & paired quantile bootstrap
        with self.assertRaises(ValueError):
            perf_metrics.paired_block_bootstrap(
                [(1.0, 2.0), (1.0, 2.0)], seed=7001, replicates=10000, stream_seeds=[(1, 2), (3, 4)]
            )
        qb = perf_metrics.paired_quantile_block_bootstrap(
            [([1.0, 2.0, 3.0], [0.5, 1.0, 1.5]), ([2.0, 4.0, 6.0], [1.0, 2.0, 3.0])],
            quantile=0.95, seed=7002, replicates=10000, lower_is_better=True,
        )
        self.assertLessEqual(qb["one_sided_bound"], 0.6)

    def test_04_expanded_perf_negative_controls(self):
        killed = perf_metrics.verify_q7_controls()
        expected = {
            "unproved_overlap",
            "failures_kept_in_denominator",
            "regression_guard_5pct",
            "iss_walltime_as_hardware",
            "missing_ots_fail_closed",
            "non_compute_cycles_excluded_from_useful_util",
            "forged_c2c_planes_rejected",
            "zero_to_positive_traffic_regression",
            "unresolved_saturation_rejected",
            "unmatched_stream_seeds_rejected",
        }
        self.assertTrue(expected.issubset(set(killed)), (expected - set(killed), killed))

    def test_05_compiler_optimizations_reorder_balance_adaptive_window(self):
        cohorts = json.loads((TESTS / "fixtures" / "perf_cohorts.json").read_text())
        cfgs = cohorts["model_configs"]
        dev = cohorts["development_cohorts"]
        all_cases = {}
        for bucket in ("latency_and_throughput", "memory_constrained", "traffic", "utilization"):
            for item in dev[bucket]:
                all_cases[item["id"]] = {**all_cases.get(item["id"], {}), **item}
        inc = q7c.resolve_incumbent(types.SimpleNamespace(incumbent_dir="", incumbent_site=""), cohorts)
        cand = _cand_bins()
        clock_hz = float(cohorts["clock_hz"])

        # 1. pipe_64_s4_heavy: pre-cut min-live reordering drops decoded C2C byte-hops >= 60%
        r_p64 = q7c._measure_case(all_cases["pipe_64_s4_heavy"], cfgs, inc, cand, {}, clock_hz)
        c_p64 = r_p64["candidate"]
        i_p64 = r_p64["incumbent"]
        self.assertLessEqual(c_p64["physical_byte_hops"], 1600, c_p64)
        self.assertLess(c_p64["physical_byte_hops"], i_p64["physical_byte_hops"] * 0.40)

        # 2. gpt2_8L_r1: multi-chip balance when stages=0 eliminates latency and SRAM regressions
        r_g8 = q7c._measure_case(all_cases["gpt2_8L_r1"], cfgs, inc, cand, {}, clock_hz)
        self.assertLessEqual(
            r_g8["candidate"]["schedule_end"],
            r_g8["incumbent"]["schedule_end"] * 1.00,
            (r_g8["incumbent"]["schedule_end"], r_g8["candidate"]["schedule_end"]),
        )
        self.assertLessEqual(
            r_g8["candidate"]["max_chip_peak_live_sram_bytes"],
            r_g8["incumbent"]["max_chip_peak_live_sram_bytes"] * 1.05,
            (r_g8["incumbent"]["max_chip_peak_live_sram_bytes"], r_g8["candidate"]["max_chip_peak_live_sram_bytes"]),
        )

        # 3. tinystories_8L_s4_g2: no traffic regression
        r_ts4 = q7c._measure_case(all_cases["tinystories_8L_s4_g2"], cfgs, inc, cand, {}, clock_hz)
        self.assertLessEqual(
            r_ts4["candidate"]["physical_byte_hops"],
            int(r_ts4["incumbent"]["physical_byte_hops"] * 1.02),
            (r_ts4["incumbent"]["physical_byte_hops"], r_ts4["candidate"]["physical_byte_hops"]),
        )

        # 4. hybrid_4L_pp2 and tinystories_8L_s2_g2 SRAM and compile-time improvements
        r_hyb = q7c._measure_case(all_cases["hybrid_4L_pp2"], cfgs, inc, cand, {}, clock_hz)
        self.assertLessEqual(
            r_hyb["candidate"]["max_chip_peak_live_sram_bytes"],
            r_hyb["incumbent"]["max_chip_peak_live_sram_bytes"] * 0.95,
            (r_hyb["incumbent"]["max_chip_peak_live_sram_bytes"], r_hyb["candidate"]["max_chip_peak_live_sram_bytes"]),
        )
        r_ts2 = q7c._measure_case(all_cases["tinystories_8L_s2_g2"], cfgs, inc, cand, {}, clock_hz)
        self.assertLessEqual(
            r_ts2["candidate"]["max_chip_peak_live_sram_bytes"],
            r_ts2["incumbent"]["max_chip_peak_live_sram_bytes"] * 1.00,
            (r_ts2["incumbent"]["max_chip_peak_live_sram_bytes"], r_ts2["candidate"]["max_chip_peak_live_sram_bytes"]),
        )
        self.assertLessEqual(
            r_ts2["candidate"]["cold_compile_s"],
            r_ts2["incumbent"]["cold_compile_s"] * 0.95,
            (r_ts2["incumbent"]["cold_compile_s"], r_ts2["candidate"]["cold_compile_s"]),
        )

        # 5. Explicit --search-window=0 contract preservation
        sw_lines = [
            "module {",
            "  func.func @tile(%a: vector<16xf32>, %b: vector<16xf32>) -> (vector<16xf32>, vector<16xf32>) {",
        ]
        for k in range(16):
            sw_lines.append(f"    %hold{k} = math.exp %a {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
        prev = "%a"
        for i in range(260):
            sw_lines.append(f"    %ch{i} = arith.addf {prev}, %b {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
            prev = f"%ch{i}"
        sw_lines.append("    %early = arith.mulf %a, %b {tsp_part.chip = 0 : i64} : vector<16xf32>")
        red = prev
        for k in range(16):
            sw_lines.append(f"    %mix{k} = arith.addf {red}, %hold{k} {{tsp_part.chip = 0 : i64}} : vector<16xf32>")
            red = f"%mix{k}"
        sw_lines.append(f"    return {red}, %early : vector<16xf32>, vector<16xf32>")
        sw_lines.append("  }")
        sw_lines.append("}")
        mlir_sw = "\n".join(sw_lines) + "\n"
        with TemporaryDirectory(prefix="tspc-perf-sw-") as tmp:
            man0 = Path(tmp) / "m0.json"
            out0 = Path(tmp) / "o0.ots"
            res0 = subprocess.run(
                [str(cand["sched"]), "--system", "--max-chips=1", "--search-window=0", "-o", str(out0), "--unpaged", "--manifest", str(man0)],
                input=mlir_sw, text=True, capture_output=True, timeout=20,
            )
            self.assertEqual(res0.returncode, 0, res0.stderr)
            asm0 = Path(json.loads(man0.read_text())["chip"][0]["ots"]).read_text()
            mul_cycles = []
            cur = None
            for ln in asm0.splitlines():
                m = re.match(r"^bundle @cycle=(\d+)", ln)
                if m:
                    cur = int(m.group(1))
                elif "mul.f32" in ln:
                    mul_cycles.append(cur)
            self.assertEqual(len(mul_cycles), 1, mul_cycles)
            self.assertLess(mul_cycles[0], 200, mul_cycles)

    def test_06_perf_harness_contract_invariants(self):
        cohorts = json.loads((TESTS / "fixtures" / "perf_cohorts.json").read_text())
        inc = q7c.resolve_incumbent(types.SimpleNamespace(incumbent_dir="", incumbent_site=""), cohorts)
        self.assertEqual(inc["tensor_py_sha256"], q7c.INCUMBENT_TENSOR_PY_SHA256)

        # Verify authentic 4aea5c1 subprocess + common physical SRAM on transpose_3x97
        cand = _cand_bins()
        all_cases = {item["id"]: item for item in cohorts["development_cohorts"]["latency_and_throughput"]}
        tr_res = q7c._measure_case(all_cases["transpose_3x97"], cohorts["model_configs"], inc, cand, {}, float(cohorts["clock_hz"]))
        self.assertGreater(tr_res["incumbent"]["max_chip_peak_live_sram_bytes"], 3 * 97 * 4)
        self.assertGreater(tr_res["candidate"]["useful_compute_utilization"], 0.0)
        self.assertLess(tr_res["candidate"]["useful_compute_utilization"], 1.0)

        chip_red = q7c.verify_chip_reduction_on_iss(
            all_cases[cohorts["development_cohorts"]["chip_reduction_witness"]["id"]],
            cohorts["model_configs"],
            inc,
            cand,
        )
        self.assertTrue(chip_red.get("incumbent_1chip_rejected"), chip_red)
        self.assertTrue(chip_red.get("reduced"), chip_red)
        self.assertTrue(chip_red.get("iss_output_parity"), chip_red)

        # Verify compiler_perf_comparison_check uses frozen grid/SLOs, individual deployments, and no --cost-only
        src = (TESTS / "compiler_perf_comparison_check.py").read_text()
        self.assertNotIn("--cost-only", src)
        self.assertNotIn("sum(measured[d_id][\"incumbent\"][\"schedule_end\"]", src)
        self.assertIn('srv["load_grid_rps"]', src)
        self.assertIn('srv["ttft_slo_ms"]', src)
        self.assertIn('srv["itl_slo_ms"]', src)
        self.assertIn('srv["e2e_slo_ms"]', src)
        self.assertIn("extend_to_saturation=True", src)
        self.assertIn("paired_quantile_block_bootstrap", src)

    def test_07_arrivals_streams_dependency_and_saturation(self):
        rates = (80.0, 400.0, 2000.0)
        for regime in ("steady_poisson", "bursty_mmpp", "long_context_short_gen"):
            by_rate = [
                perf_metrics.generate_arrival_windows(regime, num_windows=4, arrival_rate_rps=r, window_ms=450.0, seed_base=9300)
                for r in rates
            ]
            for window in (w for windows in by_rate for w in windows):
                self.assertTrue(all(0.0 <= r["arrival_ms"] < window["window_ms"] for r in window["requests"]))
            for low, high in zip(by_rate, by_rate[1:]):
                for a, b in zip(low, high):
                    # Request i is the same work at both rates.
                    work = [[(r["prefill_steps"], r["gen_tokens"]) for r in w["requests"]] for w in (a, b)]
                    self.assertGreater(len(work[1]), len(work[0]))
                    self.assertEqual(work[1][: len(work[0])], work[0])

        def service(latency_ms, ii_ms, **kw):
            return perf_metrics.DeviceServiceModel("m", single_pass_cycles=int(latency_ms * 1e6), initiation_interval=int(ii_ms * 1e6),
                                         initiation_interval_proved=ii_ms < latency_ms, chips=1, rows=1, clock_hz=1e9, **kw)

        def window(arrivals, length, gen):
            return {"window_id": 0, "stream_seed": 0, "regime": "steady_poisson", "window_ms": length, "requests": [
                {"req_id": i, "arrival_ms": t, "prefill_steps": 1, "gen_tokens": gen, "wrong_result": False}
                for i, t in enumerate(arrivals)]}

        slo = {"ttft_slo_ms": 25.0, "itl_slo_ms": 3.5, "e2e_slo_ms": 60.0}
        # A second token cannot start before the first is known, however short the initiation interval.
        got = perf_metrics.simulate_serving_window(service(4, 2, max_inflight=2), window([0.0], 100.0, 2), **slo)
        self.assertEqual((got["ttft_samples_ms"], got["itl_samples_ms"], got["compliant"]), ([4.0], [4.0], 0))
        # A request after the measured window cannot add to its goodput.
        with self.assertRaises(ValueError):
            perf_metrics.simulate_serving_window(service(1, 1), window([0.0, 30.0], 10.0, 1), **slo)

        # One bad load below a good one is not saturation: this side fails at the first rate only.
        real = perf_metrics.simulate_serving_window

        def flaky(model, win, **kw):
            result = real(model, win, **kw)
            if len(win["requests"]) < 60:
                result.update(joint_success_rate=0.0, backlog_drained=False)
            return result

        fast = service(0.05, 0.05)
        perf_metrics.simulate_serving_window = flaky
        try:
            grid = perf_metrics.evaluate_load_grid(fast, fast, regime="steady_poisson", rates_rps=[80.0, 1000.0], ttft_slo_ms=25.0,
                                         itl_slo_ms=3.5, e2e_slo_ms=60.0, num_windows=2, seed_base=9400)
        finally:
            perf_metrics.simulate_serving_window = real
        self.assertTrue(grid["grid"][1]["incumbent_compliant"])
        self.assertGreater(len(grid["grid"]), 3)
        self.assertFalse(any(row["incumbent_compliant"] for row in grid["grid"][-2:]))

    def _compile_system(self, folder: Path, case_id: str, *flags: str) -> Path:
        cohorts = json.loads((TESTS / "fixtures" / "perf_cohorts.json").read_text())
        dev = cohorts["development_cohorts"]
        case = next(c for bucket in ("latency_and_throughput", "memory_constrained") for c in dev[bucket]
                    if c["id"] == case_id and "kind" in c)
        source, cand = q7c._case_source(case, cohorts["model_configs"])["raw"], _cand_bins()
        if case["kind"] != "pipeline_mlir":
            source = subprocess.run([str(cand["opt"]), f"--tspc-machine={case['profile']}", "--tspc-lower-general",
                                     "--mlir-print-op-generic"], input=source, capture_output=True, check=True).stdout
        folder.mkdir()
        subprocess.run([str(cand["sched"]), "--system", "-", *q7c._system_flags(case), *flags, "-o", str(folder / "p.ots"),
                        "--manifest", str(folder / "m.json"), "--ots-asm", os.environ.get("OTS_ASM", "ots-asm")],
                       input=source, check=True, capture_output=True)
        return folder / "m.json"

    def test_08_reader_uses_the_programs_and_rejects_edited_manifests(self):
        with TemporaryDirectory(prefix="tspc-perf-t8-") as td:
            path = self._compile_system(Path(td) / "pipe", "pipe_64_s4_heavy", "--unpaged")
            good = perf_metrics.analyze_emitted_deployment(path, profile="mini")
            self.assertTrue(good["reconciled"])
            self.assertEqual(good["decoded_c2c_sends"], good["decoded_c2c_receives"])
            man = json.loads(path.read_text())

            def edited(change):
                copy = json.loads(json.dumps(man))
                change(copy)
                path.write_text(json.dumps(copy))
                try:
                    with self.assertRaises(ValueError):
                        perf_metrics.analyze_emitted_deployment(path, profile="mini")
                finally:
                    path.write_text(json.dumps(man))

            edited(lambda m: m.update(plane_hops=1))
            edited(lambda m: m["timing_table"].update(schedule_end=1))
            edited(lambda m: m.update(chips=1))
            edited(lambda m: m["chip"][0].update(last=m["chip"][0]["last"] + 1))
            edited(lambda m: m.update(transferred_planes=m["transferred_planes"] + 1))
            for chip in man["chip"]:
                program = Path(chip["ots"])
                text = program.read_text()
                if "receive " not in text:
                    continue
                program.write_text("\n".join(line for line in text.splitlines() if "receive " not in line) + "\n")
                with self.assertRaises(ValueError):
                    perf_metrics.analyze_emitted_deployment(path, profile="mini")
                program.write_text(text)

            # Most of this program is fetched from SRAM while it runs. The reader must see all of it.
            results = [perf_metrics.analyze_emitted_deployment(self._compile_system(Path(td) / name, "hybrid_4L_pp2", *flags),
                                                     profile="ref")
                       for name, flags in (("unpaged", ("--unpaged",)), ("paged", ()))]
            words = [len(c["text_words"]) for c in json.loads((Path(td) / "paged/m.json").read_text())["chip"]]
            self.assertTrue(all(words), words)
            for key in ("decoded_c2c_sends", "decoded_c2c_receives", "physical_byte_hops"):
                self.assertEqual(results[0][key], results[1][key], key)
            self.assertLess(abs(results[0]["useful_compute_utilization"] / results[1]["useful_compute_utilization"] - 1), 0.1)

    def test_09_reader_sram_stays_within_the_compiler_summary(self):
        with TemporaryDirectory(prefix="tspc-perf-t9-") as td:
            for case_id in ("pipe_64_s4_heavy", "pipe_128_s8_heavy"):
                path = self._compile_system(Path(td) / case_id, case_id)
                man = json.loads(path.read_text())
                read = perf_metrics.analyze_emitted_deployment(path, profile="mini")
                for key in ("max_chip_peak_live_sram_bytes", "total_peak_live_sram_bytes"):
                    self.assertLessEqual(read[key], man[key], (case_id, key))
                    self.assertLessEqual(man[key], read[key] * 1.1, (case_id, key))

    def test_10_bootstrap_uses_the_median_of_paired_ratios(self):
        # Pair by pair the candidate is slower in two of three; the ratio of the two medians says the opposite.
        trials = [[(1.0, 1.2), (10.0, 5.0), (100.0, 120.0)]] * 10
        got = perf_metrics.paired_ratio_median_bootstrap(trials, seed=7001)
        self.assertAlmostEqual(got["point"], 1.2)
        self.assertAlmostEqual(got["one_sided_bound"], 1.2)
        self.assertEqual(got["n_blocks"], 10)
        with self.assertRaises(ValueError):
            perf_metrics.paired_ratio_median_bootstrap([[(0.0, 1.0)]] * 10)

    def test_11_harness_inputs_refusals_and_isolation(self):
        cohorts = json.loads((TESTS / "fixtures" / "perf_cohorts.json").read_text())
        cfgs, dev = cohorts["model_configs"], cohorts["development_cohorts"]
        cases = {c["id"]: c for bucket in ("latency_and_throughput", "memory_constrained", "traffic") for c in dev[bucket] if "kind" in c}
        # Each row writes its own slot of its own page, and reads what it wrote.
        for case_id in ("tinystories_8L_s2_g2", "hybrid_4L_pp2", "qwen3_4L_r1"):
            specs = q7c._case_source(cases[case_id], cfgs)["specs"]
            size = next(shape[0] for name, shape, *_ in specs if name.endswith("_kpool"))
            for token in range(q7c.K_EXEC):
                args = q7c._token_args(specs, token)
                for row, slot in enumerate(args["slots"]):
                    pages, length = args["tables"][row], int(args["lens"][row])
                    visible = [16 * int(pages[k // 16]) + k % 16 for k in range(length)]
                    self.assertIn(int(slot), visible)
                    self.assertLess(max(visible), size)

        # Only the placer's refusal shows that a graph needs more chips.
        broken = dict(cases["pipe_16_s4_unif"], profile="no-such-machine")
        with self.assertRaises(AssertionError):
            q7c.minimum_chips(broken, cfgs, _cand_bins(), "candidate")

        # The measured package is the given site's, also when this process runs next to another one.
        with TemporaryDirectory(prefix="tspc-perf-t11-") as td:
            other = Path(td) / "cwd"
            (other / "tspc").mkdir(parents=True)
            (other / "tspc" / "__init__.py").write_text("raise ImportError('imported from the current directory')\n")
            work, before = Path(td) / "work", os.getcwd()
            work.mkdir()
            os.chdir(other)
            try:
                built = q7c._compile_case(cases["transpose_3x97"], q7c._case_source(cases["transpose_3x97"], cfgs),
                                          "candidate", _cand_bins(), work, os.environ.get("OTS_ASM", "ots-asm"))
            finally:
                os.chdir(before)
            self.assertTrue(built["manifest"].is_file())

        # A changed byte in any program or manifest changes the repeat-build digest; a path or a time does not.
        with TemporaryDirectory(prefix="tspc-perf-t11-") as td:
            digests = []
            for name, instruction, seconds in (("a", 1, 0.5), ("b", 1, 0.7), ("c", 2, 0.5)):
                folder = Path(td) / name
                folder.mkdir()
                (folder / "p.ots").write_text(f"bundle {instruction}\n")
                (folder / "m.json").write_text(json.dumps({"ots": str(folder / "p.ots"), "last": 3, "timing": {"schedule_s": seconds}}))
                digests.append(q7c._artifact_sha256(folder))
            self.assertEqual(digests[0], digests[1])
            self.assertNotEqual(digests[0], digests[2])


if __name__ == "__main__":
    unittest.main()
